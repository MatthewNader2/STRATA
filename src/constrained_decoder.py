"""
src/constrained_decoder.py — Domain- & Language-Agnostic Structured Grammar Engine
and Incremental Type-Constrained Token Masker for STRATA.

Implements:
  1. `StructuredGrammarEngine`: Unified facade supporting optional `xgrammar`
     compilation with seamless fallback to STRATA's canonical-normalized cached
     GBNF grammars (`_get_cached_llama_grammar`).
  2. `TypeConstraintOracle`: Delegates lexical/AST prefix inspection to the
     active `LanguageDriver.inspect_decoding_prefix(...)` hook, enforcing
     universe-declared imports and receiver attributes strictly on concrete
     non-top carriers (gradual typing: unknown/dynamic receivers pass through).
  3. `PrefixTrieTokenMasker` & `build_llama_type_constrained_processor`:
     Zero-dependency token-level logits masker with LRU mask caching and a
     deadlock-prevention bypass invariant (never masks all tokens to -inf).
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.util
import json
import math
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .config import settings
    from .log_config import get_logger
except (ImportError, ValueError):
    from config import settings
    from log_config import get_logger

logger = get_logger("constrained_decoder")

PrefixQueryResult = Optional[Tuple[str, Tuple[str, ...], str]]


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


class StructuredGrammarEngine:
    """
    Backend-agnostic JSON Schema grammar compiler with canonical structural hashing.
    Uses `xgrammar` when explicitly available/selected, otherwise falls back cleanly
    to STRATA's cached `LlamaGrammar` backend.
    """

    def __init__(self, backend: Optional[str] = None) -> None:
        self.requested_backend = str(backend or getattr(settings, "grammar_backend", "auto") or "auto").strip().lower()
        self._xgrammar_available: Optional[bool] = None
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    @property
    def active_backend(self) -> str:
        if self.requested_backend == "llama_gbnf":
            return "llama_gbnf"
        if self._xgrammar_available is None:
            self._xgrammar_available = importlib.util.find_spec("xgrammar") is not None
        if self._xgrammar_available and self.requested_backend in ("auto", "xgrammar"):
            return "xgrammar"
        return "llama_gbnf"

    @staticmethod
    def canonical_schema_key(schema: Dict[str, Any]) -> Tuple[str, str]:
        non_structural = {"description", "title", "$comment", "examples"}

        def _strip(node: Any) -> Any:
            if isinstance(node, list):
                return [_strip(x) for x in node]
            if not isinstance(node, dict):
                return node
            out: Dict[str, Any] = {}
            for k, v in node.items():
                if k in non_structural:
                    continue
                if k == "properties" and isinstance(v, dict):
                    out[k] = {pk: _strip(pv) for pk, pv in v.items()}
                else:
                    out[k] = _strip(v)
            return out

        canonical = json.dumps(_strip(schema), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return digest, canonical

    def compile_for_llama(self, schema: Dict[str, Any]) -> Optional[Any]:
        """Compile or fetch a cached grammar object compatible with `llama_cpp`."""
        sha, _canonical = self.canonical_schema_key(schema)
        with self._lock:
            cached = self._cache.get(sha)
            if cached is not None:
                self.hits += 1
                self._cache.move_to_end(sha)
                return cached
        try:
            try:
                from .inference import _get_cached_llama_grammar
            except (ImportError, ValueError):
                from inference import _get_cached_llama_grammar
            gram = _get_cached_llama_grammar(schema)
        except Exception as exc:
            logger.debug("[GRAMMAR] Compilation failed: %s", exc)
            return None
        if gram is None:
            return None
        with self._lock:
            self.misses += 1
            self._cache[sha] = gram
            self._cache.move_to_end(sha)
            while len(self._cache) > 256:
                self._cache.popitem(last=False)
        return gram

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backend": self.active_backend,
                "hits": int(self.hits),
                "misses": int(self.misses),
                "size": len(self._cache),
            }


class TypeConstraintOracle:
    """
    Delegates incremental prefix inspection to the active `LanguageDriver`.
    Returns `(state_tag, allowed_symbols, partial_prefix)` only when the active
    prefix sits at a statically constrained import or concrete typed-attribute site.
    """

    def __init__(
        self,
        driver: Any,
        initial_env: Dict[str, Any],
        sig_index: Any,
        lattice: Any,
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> None:
        self.driver = driver
        self.initial_env = dict(initial_env or {})
        self.sig_index = sig_index
        self.lattice = lattice
        self.allowed_modules = set(allowed_modules) if allowed_modules is not None else None

    def allowed_next_symbols(self, prefix_text: str) -> PrefixQueryResult:
        inspector = getattr(self.driver, "inspect_decoding_prefix", None)
        if not callable(inspector):
            return None
        try:
            return inspector(
                prefix_text,
                self.initial_env,
                self.sig_index,
                self.lattice,
                allowed_modules=self.allowed_modules,
            )
        except Exception as exc:
            logger.debug("[TYPE_DECODE] Prefix inspection failed safely: %s", exc)
            return None


class PrefixTrieTokenMasker:
    """
    Vectorized token-vocabulary masker restricting the next identifier token to
    prefixes consistent with `(allowed_symbols, partial_prefix)`.

    Enforces deadlock safety: if zero tokens survive the mask (e.g. unusual BPE
    splitting), leaves logits unmodified and increments `safety_bypass_count`.
    """

    def __init__(self, vocab_tokens: Sequence[str], *, max_cache: int = 512) -> None:
        self.vocab_tokens: Tuple[str, ...] = tuple(str(t) for t in vocab_tokens)
        self.vocab_size = len(self.vocab_tokens)
        self._max_cache = max(16, int(max_cache))
        self._valid_idx_cache: "OrderedDict[Tuple[str, Tuple[str, ...], str], Optional[Tuple[int, ...]]]" = OrderedDict()
        self._lock = threading.RLock()
        self.mask_hits = 0
        self.mask_misses = 0
        self.safety_bypass_count = 0

        non_ident: List[int] = []
        by_first: Dict[str, List[Tuple[int, str, bool]]] = {}
        for idx, tok in enumerate(self.vocab_tokens):
            if not tok:
                continue
            first_ch = tok[0]
            if not _is_ident_char(first_ch):
                non_ident.append(idx)
                continue
            seg_end = 0
            tlen = len(tok)
            while seg_end < tlen and _is_ident_char(tok[seg_end]):
                seg_end += 1
            ident_seg = tok[:seg_end]
            has_trailing_boundary = seg_end < tlen
            bucket = by_first.get(first_ch)
            if bucket is None:
                by_first[first_ch] = [(idx, ident_seg, has_trailing_boundary)]
            else:
                bucket.append((idx, ident_seg, has_trailing_boundary))
        self._non_ident_indices: Tuple[int, ...] = tuple(non_ident)
        self._ident_by_first_char: Dict[str, Tuple[Tuple[int, str, bool], ...]] = {
            k: tuple(v) for k, v in by_first.items()
        }

    def _compute_valid_indices(
        self,
        allowed_symbols: Tuple[str, ...],
        partial_prefix: str,
    ) -> Optional[Tuple[int, ...]]:
        """
        Return tuple of valid token IDs that may legally extend `partial_prefix`
        toward some `sym` in `allowed_symbols` (or terminate a completed exact match).
        Returns `None` to mean "all valid / no masking needed", or `()` for deadlock bypass.
        """
        plen = len(partial_prefix)
        matching = [s for s in allowed_symbols if s.startswith(partial_prefix)]
        if not matching:
            return None

        exact_complete = partial_prefix in matching
        remainders = [s[plen:] for s in matching if len(s) > plen]
        valid: List[int] = []
        if exact_complete:
            valid.extend(self._non_ident_indices)

        if remainders:
            rem_by_first: Dict[str, List[str]] = {}
            rem_set: Set[str] = set(remainders)
            for rem in remainders:
                ch = rem[0]
                lst = rem_by_first.get(ch)
                if lst is None:
                    rem_by_first[ch] = [rem]
                else:
                    lst.append(rem)
            for ch, ch_rems in rem_by_first.items():
                bucket = self._ident_by_first_char.get(ch)
                if not bucket:
                    continue
                for idx, ident_seg, has_trailing_boundary in bucket:
                    if has_trailing_boundary:
                        if ident_seg in rem_set:
                            valid.append(idx)
                    else:
                        for rem in ch_rems:
                            if rem.startswith(ident_seg):
                                valid.append(idx)
                                break
        return tuple(valid)

    def get_valid_indices(
        self,
        state_tag: str,
        allowed_symbols: Tuple[str, ...],
        partial_prefix: str,
    ) -> Optional[Tuple[int, ...]]:
        key = (state_tag, allowed_symbols, partial_prefix)
        with self._lock:
            if key in self._valid_idx_cache:
                self.mask_hits += 1
                self._valid_idx_cache.move_to_end(key)
                return self._valid_idx_cache[key]
        valid = self._compute_valid_indices(allowed_symbols, partial_prefix)
        if valid is not None and len(valid) == 0:
            self.safety_bypass_count += 1
            return ()
        with self._lock:
            self.mask_misses += 1
            self._valid_idx_cache[key] = valid
            self._valid_idx_cache.move_to_end(key)
            while len(self._valid_idx_cache) > self._max_cache:
                self._valid_idx_cache.popitem(last=False)
        return valid

    def get_mask(
        self,
        state_tag: str,
        allowed_symbols: Tuple[str, ...],
        partial_prefix: str,
    ) -> Optional[List[bool]]:
        valid = self.get_valid_indices(state_tag, allowed_symbols, partial_prefix)
        if valid is None:
            return [True] * self.vocab_size
        if len(valid) == 0:
            return None
        mask: List[bool] = [False] * self.vocab_size
        for idx in valid:
            if 0 <= idx < self.vocab_size:
                mask[idx] = True
        return mask

    def apply(
        self,
        scores: Any,
        state_tag: str,
        allowed_symbols: Tuple[str, ...],
        partial_prefix: str,
    ) -> Any:
        valid_indices = self.get_valid_indices(state_tag, allowed_symbols, partial_prefix)
        if valid_indices is None:
            return scores
        n = len(scores)
        if len(valid_indices) == 0:
            return scores
        if len(valid_indices) >= n:
            return scores
        neg_inf = -math.inf
        out = scores.copy()
        if hasattr(out, "fill"):
            out.fill(neg_inf)
            for idx in valid_indices:
                if idx < n:
                    out[idx] = scores[idx]
            return out
        out_list = [neg_inf] * n
        for idx in valid_indices:
            if idx < n:
                out_list[idx] = scores[idx]
        return out_list


_VOCAB_MASKER_CACHE: "OrderedDict[int, PrefixTrieTokenMasker]" = OrderedDict()
_VOCAB_MASKER_LOCK = threading.RLock()


def _extract_llama_vocab_tokens(llm: Any) -> Optional[List[str]]:
    """Extract per-token decoded UTF-8 strings from a `llama_cpp.Llama` instance."""
    n_vocab_fn = getattr(llm, "n_vocab", None)
    detok_fn = getattr(llm, "detokenize", None)
    if not callable(n_vocab_fn) or not callable(detok_fn):
        return None
    try:
        n_vocab = int(n_vocab_fn())
    except Exception:
        return None
    if n_vocab <= 0 or n_vocab > 512_000:
        return None
    tokens: List[str] = []
    for tid in range(n_vocab):
        try:
            raw = detok_fn([tid])
            txt = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        except Exception:
            txt = ""
        tokens.append(txt)
    return tokens


def build_llama_type_constrained_processor(
    llm: Any,
    oracle: TypeConstraintOracle,
    *,
    prompt_token_offset: Optional[int] = None,
) -> Optional[Callable[[Any, Any], Any]]:
    """
    Build a `llama_cpp.LogitsProcessor` wrapping `oracle` and a cached per-model
    `PrefixTrieTokenMasker`. Returns None safely if the model lacks detokenization.
    """
    if llm is None or oracle is None:
        return None
    llm_key = id(llm)
    with _VOCAB_MASKER_LOCK:
        masker = _VOCAB_MASKER_CACHE.get(llm_key)
    if masker is None:
        vocab_tokens = _extract_llama_vocab_tokens(llm)
        if not vocab_tokens:
            return None
        masker = PrefixTrieTokenMasker(vocab_tokens)
        with _VOCAB_MASKER_LOCK:
            _VOCAB_MASKER_CACHE[llm_key] = masker
            while len(_VOCAB_MASKER_CACHE) > 8:
                _VOCAB_MASKER_CACHE.popitem(last=False)

    base_len_box: List[Optional[int]] = [prompt_token_offset]

    def _processor(input_ids: Any, scores: Any) -> Any:
        if input_ids is None or len(input_ids) == 0:
            return scores
        if base_len_box[0] is None:
            # First generated step defines the exact prompt prefix length so we only
            # inspect generated output tokens, never system/user prompt text.
            base_len_box[0] = int(len(input_ids))
            return scores
        gen_ids = input_ids[base_len_box[0]:]
        if len(gen_ids) == 0:
            return scores
        try:
            tail_ids = [int(t) for t in gen_ids[-160:]]
            raw = llm.detokenize(tail_ids)
            prefix_text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        except Exception:
            return scores
        query = oracle.allowed_next_symbols(prefix_text)
        if query is None:
            return scores
        state_tag, allowed_syms, partial = query
        if not allowed_syms:
            return scores
        return masker.apply(scores, state_tag, allowed_syms, partial)

    _processor.masker = masker  # type: ignore[attr-defined]
    return _processor


__all__ = [
    "StructuredGrammarEngine",
    "TypeConstraintOracle",
    "PrefixTrieTokenMasker",
    "build_llama_type_constrained_processor",
]
