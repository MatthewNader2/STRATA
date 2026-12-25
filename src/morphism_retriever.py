"""
src/morphism_retriever.py — Calibrated Hybrid Per-Subgoal Morphism Retriever.

Retrieves morphisms strictly via official neutral API signatures and docstrings,
combining vectorized BLAS cosine similarity, pure-Python Okapi BM25 lexical scoring
(RRF + Noisy-OR hybrid fusion), batched cross-encoder reranking, and an explicit H_0
out-of-universe gate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import logging
import math
import re
import statistics
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import unicodedata
import weakref

logger = logging.getLogger(__name__)
_CONFORMAL_CALIBRATION_CACHE: Dict[Tuple[Any, ...], Dict[str, float]] = {}
_MODEL_CONFORMAL_PROFILE_CACHE: Dict[Tuple[int, int, int, float], Dict[str, float]] = {}
_CALLABLE_FINALIZERS: Set[int] = set()


def _register_callable_eviction(fn: Any) -> None:
    """Register a weakref finalizer to evict cache entries keyed by `id(fn)` on GC."""
    if fn is None:
        return
    fn_id = id(fn)
    if fn_id == 0 or fn_id in _CALLABLE_FINALIZERS:
        return

    def _evict(target_id: int = fn_id) -> None:
        _CALLABLE_FINALIZERS.discard(target_id)
        for k in [k for k in _CONFORMAL_CALIBRATION_CACHE if target_id in (k[2], k[3], k[4])]:
            _CONFORMAL_CALIBRATION_CACHE.pop(k, None)
        for k in [k for k in _MODEL_CONFORMAL_PROFILE_CACHE if target_id in (k[0], k[1], k[2])]:
            _MODEL_CONFORMAL_PROFILE_CACHE.pop(k, None)

    try:
        weakref.finalize(fn, _evict)
        _CALLABLE_FINALIZERS.add(fn_id)
    except TypeError:
        pass

try:
    from .config import settings
    from .conformal_calibrator import (
        ConformalBandCalibration,
        analytical_conformal_band,
        fit_conformal_band,
    )
    from .dynamic_budget import adaptive_retrieval_top_k
    from .embedding_cache import DenseVectorIndex
    from .intent_ir import IntentTerm, ProgramTerm
    from .schema import (
        TOP_CARRIERS,
        TOP_STATES,
        EffectGrade,
        derive_value_class,
        get_attr,
        morphism_effect_grade,
    )
    from .type_system import parse_carrier
except (ImportError, ValueError):
    from config import settings
    from conformal_calibrator import (
        ConformalBandCalibration,
        analytical_conformal_band,
        fit_conformal_band,
    )
    from dynamic_budget import adaptive_retrieval_top_k
    from embedding_cache import DenseVectorIndex
    from intent_ir import IntentTerm, ProgramTerm
    from schema import (
        TOP_CARRIERS,
        TOP_STATES,
        EffectGrade,
        derive_value_class,
        get_attr,
        morphism_effect_grade,
    )
    from type_system import parse_carrier


def _morphism_has_external_asset_slot(morphism: Any) -> bool:
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return False
    return any(derive_value_class(sv) == "external_asset" for sv in raw_dom.values())


def _allows_synthetic_fixture(morphism: Any, raw_prompt: str) -> bool:
    """
    Permit a fixture morphism marked `is_synthetic_fixture=True` only when the
    user prompt explicitly references its manifest-declared identifier or suffix.
    """
    if not bool(get_attr(morphism, "is_synthetic_fixture", False)):
        return True
    p_low = str(raw_prompt or "").strip().lower()
    if not p_low:
        return False
    mid = str(get_attr(morphism, "morphism_id", "") or "").strip().lower()
    leaf = mid.rsplit(".", 1)[-1]
    if not leaf:
        return False
    if re.search(rf"\b{re.escape(leaf)}\b", p_low):
        return True
    if "_" in leaf:
        suffix = leaf.split("_", 1)[1]
        if len(suffix) >= 3:
            for variant in (suffix, suffix.replace("_", " ")):
                if re.search(rf"\b{re.escape(variant)}\b", p_low):
                    return True
    return False


def _build_coercible_carrier_edges(
    morphisms: Sequence[Any],
    effect_grade_map: Optional[Dict[str, EffectGrade]] = None,
) -> Dict[str, Set[str]]:
    """
    Build 2-hop categorical carrier reachability edges `src_head -> {dst_head, ...}`
    across lossless coercions and valid single-data-input prerequisite protocol steps.
    """
    one_hop: Dict[str, Set[str]] = {}
    for m in morphisms:
        raw_dom = get_attr(m, "domain", {}) or {}
        raw_cod = get_attr(m, "codomain", {}) or {}
        if not isinstance(raw_dom, dict) or not isinstance(raw_cod, dict) or not raw_dom or not raw_cod:
            continue
        p_out = get_attr(m, "primary_codomain_slot", None)
        out_slot = raw_cod.get(p_out) if (p_out and p_out in raw_cod) else next(iter(raw_cod.values()), None)
        if out_slot is None:
            continue
        dst_c = str(get_attr(out_slot, "carrier", None) or "").strip()
        dst_h = parse_carrier(dst_c).head.lower() if dst_c else ""
        if not dst_h or dst_h in TOP_CARRIERS:
            continue

        cs = get_attr(m, "coercion_spec", None)
        if cs and bool(get_attr(cs, "is_coercion", False)):
            if bool(get_attr(cs, "lossy", False)):
                continue
            p_in = get_attr(m, "primary_domain_slot", None)
            in_slot = raw_dom.get(p_in) if (p_in and p_in in raw_dom) else next(iter(raw_dom.values()), None)
            if in_slot is None:
                continue
            src_c = str(get_attr(in_slot, "carrier", None) or "").strip()
            src_h = parse_carrier(src_c).head.lower() if src_c else ""
            if src_h and src_h not in TOP_CARRIERS and src_h != dst_h:
                one_hop.setdefault(src_h, set()).add(dst_h)
            continue

        if morphism_effect_grade(m, effect_grade_map) > EffectGrade.ALLOC:
            continue
        has_req_asset = False
        req_data: List[Any] = []
        req_non_data_no_default = 0
        for sval in raw_dom.values():
            if not bool(get_attr(sval, "required", True)):
                continue
            vc = derive_value_class(sval)
            if vc == "external_asset":
                has_req_asset = True
                break
            has_def = get_attr(sval, "default_value", None) is not None
            if vc == "data":
                if not has_def:
                    req_data.append(sval)
            elif not has_def:
                req_non_data_no_default += 1
        is_explicit_safe = bool(get_attr(m, "prerequisite_safe", False))
        if has_req_asset or len(req_data) != 1:
            continue
        in_slot = req_data[0]
        src_c = str(get_attr(in_slot, "carrier", None) or "").strip()
        src_h = parse_carrier(src_c).head.lower() if src_c else ""
        if not src_h or src_h in TOP_CARRIERS or src_h == dst_h:
            continue
        src_rm = str(get_attr(in_slot, "resource_mode", "value") or "value").strip().lower()
        dst_rm = str(get_attr(out_slot, "resource_mode", "value") or "value").strip().lower()
        if src_rm not in ("value", "borrow", "acquire") or dst_rm not in ("value", "borrow", "acquire"):
            continue
        is_resource_edge = (src_rm in ("acquire", "borrow")) or (dst_rm in ("acquire", "borrow"))
        if req_non_data_no_default > (2 if (is_explicit_safe or is_resource_edge) else 0):
            continue
        dst_ts = str(get_attr(out_slot, "typestate", "any") or "any").strip().lower()
        if not (is_explicit_safe or is_resource_edge):
            continue
        if not is_explicit_safe and dst_ts in TOP_STATES:
            continue
        one_hop.setdefault(src_h, set()).add(dst_h)

    closure: Dict[str, Set[str]] = {}
    for s_h, tgts in one_hop.items():
        reach = set(tgts)
        for mid_h in tgts:
            reach.update(one_hop.get(mid_h, ()))
        reach.discard(s_h)
        closure[s_h] = reach
    return closure


def compute_required_slot_coverage(
    prompt: str,
    morphism: Any,
    bound_param_keys: Iterable[str] = (),
) -> float:
    """
    Compute the fraction of required non-data, defaultless slots on `morphism` whose
    parameter identifiers or descriptions have token support in `prompt` or `bound_param_keys`.
    Returns 1.0 when a morphism has no required config/enum slots.
    """
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict) or not raw_dom:
        return 1.0
    bound_l = {str(k or "").strip().lower() for k in bound_param_keys if str(k or "").strip()}
    q_toks = set(_tokenize_bm25(prompt))
    req_slots: List[Tuple[str, Any]] = []
    for sk, sv in raw_dom.items():
        if not bool(get_attr(sv, "required", True)):
            continue
        if get_attr(sv, "default_value", None) is not None:
            continue
        if derive_value_class(sv) in ("data", "external_asset"):
            continue
        req_slots.append((str(sk), sv))
    if not req_slots:
        return 1.0
    covered = 0
    for sk, sv in req_slots:
        if sk.strip().lower() in bound_l:
            covered += 1
            continue
        desc = str(get_attr(sv, "description", None) or "")
        slot_toks = set(_tokenize_bm25(f"{sk} {desc}"))
        if slot_toks & q_toks:
            covered += 1
    return float(covered) / float(len(req_slots))


def _format_slots(raw_slots: Any) -> str:
    if not isinstance(raw_slots, dict) or not raw_slots:
        return "none"
    parts: List[str] = []
    for sname, sval in raw_slots.items():
        carrier = str(get_attr(sval, "carrier", None) or get_attr(sval, "type_name", None) or "any").strip()
        ts = str(get_attr(sval, "typestate", None) or get_attr(sval, "state", None) or "any").strip()
        parts.append(f"{sname}: {carrier}[{ts}]")
    return ", ".join(parts)


def build_morphism_document(morphism: Any) -> str:
    """
    Construct canonical retrieval text exclusively from neutral API metadata:
    module, morphism_id, domain/codomain slot signatures, and official docstring.
    """
    mod = str(get_attr(morphism, "module_name", None) or "").strip()
    mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
    doc = str(get_attr(morphism, "docstring", None) or "").strip()
    dom_str = _format_slots(get_attr(morphism, "domain", {}))
    cod_str = _format_slots(get_attr(morphism, "codomain", {}))
    lines = [
        f"module: {mod}",
        f"operation: {mid}",
        f"domain: {dom_str}",
        f"codomain: {cod_str}",
    ]
    if doc:
        lines.append(f"summary: {doc}")
    return "\n".join(lines)


def _split_camel_parts(chunk: str) -> List[str]:
    """Split a single alphanumeric run on camelCase/acronym transitions."""
    n = len(chunk)
    if n <= 1:
        return [chunk] if chunk else []
    parts: List[str] = []
    start = 0
    for i in range(1, n):
        prev_ch = chunk[i - 1]
        cur_ch = chunk[i]
        next_ch = chunk[i + 1] if i + 1 < n else ""
        is_lower_to_upper = prev_ch.islower() and cur_ch.isupper()
        is_acronym_end = prev_ch.isupper() and cur_ch.isupper() and bool(next_ch) and next_ch.islower()
        if is_lower_to_upper or is_acronym_end:
            parts.append(chunk[start:i])
            start = i
    parts.append(chunk[start:])
    return parts


def _is_cjk_char(ch: str) -> bool:
    """Return True for CJK ideograph / Kana / Hangul characters lacking whitespace delimiters."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF  # Hiragana & Katakana
        or 0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
    )


def _tokenize_bm25(text: str) -> List[str]:
    """Unicode-aware tokenizer emitting casefolded lexical, camelCase, and CJK bigram tokens for Okapi BM25."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    if not s:
        return []
    tokens: List[str] = []
    cur: List[str] = []
    cjk_cur: List[str] = []

    def _flush_cjk(chars: List[str]) -> None:
        if not chars:
            return
        run = "".join(chars)
        if len(run) == 1:
            tokens.append(run)
            return
        if len(run) <= 4:
            tokens.append(run)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])

    def _flush_chunk(chunk: str) -> None:
        if not chunk:
            return
        emitted: Set[str] = set()
        candidates = [chunk]
        camel_parts = _split_camel_parts(chunk)
        if len(camel_parts) > 1:
            candidates.extend(camel_parts)
        for cand in candidates:
            low = cand.casefold()
            if (len(low) >= 2 or low.isdigit()) and low not in emitted:
                emitted.add(low)
                tokens.append(low)

    for ch in s:
        if _is_cjk_char(ch):
            if cur:
                _flush_chunk("".join(cur))
                cur.clear()
            cjk_cur.append(ch)
        elif ch.isalnum():
            if cjk_cur:
                _flush_cjk(cjk_cur)
                cjk_cur.clear()
            cur.append(ch)
        else:
            if cur:
                _flush_chunk("".join(cur))
                cur.clear()
            if cjk_cur:
                _flush_cjk(cjk_cur)
                cjk_cur.clear()
    if cur:
        _flush_chunk("".join(cur))
    if cjk_cur:
        _flush_cjk(cjk_cur)
    return tokens


@dataclass(frozen=True)
class CandidateMatch:
    morphism: Any
    morphism_id: str
    module: str
    score: float
    match_mode: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    lex_coverage: float = 0.0
    rerank_score: Optional[float] = None


@dataclass(frozen=True)
class TermRetrievalResult:
    candidates: List[CandidateMatch]
    ood_rejected: bool = False
    ood_reason: Optional[str] = None
    h0_threshold: float = 0.0


@dataclass(frozen=True)
class ProgramRetrievalResult:
    candidates_by_term: Dict[str, List[CandidateMatch]]
    ood_terms: Dict[str, str]
    missing_terms: List[str]
    h0_thresholds: Dict[str, float]


@dataclass
class _PreparedTermQuery:
    term: IntentTerm
    source_mode: str
    top_k: Optional[int]
    hint_mod: str
    strict_l: str
    allowed_l: Optional[Set[str]]
    requires_asset_slot: bool
    paths_clean: List[str]
    use_format_filter: bool
    query: str
    unique_q_tokens: List[str]
    total_q_idf: float
    is_entry_term: bool = False
    initial_env_carriers: Tuple[str, ...] = ()
    unit_prereq_carriers: Tuple[str, ...] = ()
    context_text: str = ""


class MorphismRetriever:
    """
    Per-subgoal hybrid retriever combining vectorized asymmetric dense embeddings,
    Okapi BM25 with reciprocal rank fusion and Noisy-OR lexical evidence,
    batched calibrated reranking, and an explicit H_0 out-of-universe gate.
    """

    def __init__(
        self,
        morphisms: Iterable[Any],
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        rerank_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        module_hint_bonus: float = 0.0,
        *,
        lattice: Any = None,
        rerank_batch_fn: Optional[Callable[[Sequence[Tuple[str, List[str]]]], List[List[float]]]] = None,
        rerank_entailment_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        precomputed_bm25: Optional[Dict[str, Any]] = None,
        ood_dense_threshold: Optional[float] = None,
        ood_lex_override_coverage: Optional[float] = None,
        ood_rerank_threshold: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        rrf_k: Optional[int] = None,
    ) -> None:
        self._morphisms: List[Any] = []
        self._morphism_ids: List[str] = []
        self._morphism_modules: List[str] = []
        for m in morphisms:
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            if not mid:
                continue
            mod = str(get_attr(m, "module_name", None) or "").strip()
            self._morphisms.append(m)
            self._morphism_ids.append(mid)
            self._morphism_modules.append(mod)

        self.embed_fn = embed_fn
        self._embed_accepts_mode = False
        if embed_fn is not None:
            try:
                sig = inspect.signature(embed_fn)
                self._embed_accepts_mode = "mode" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                self._embed_accepts_mode = False
        self.rerank_fn = rerank_fn
        self.rerank_batch_fn = rerank_batch_fn
        self.rerank_entailment_fn = rerank_entailment_fn
        self.module_hint_bonus = max(0.0, float(module_hint_bonus))
        self.lattice = lattice
        self.ood_dense_threshold = max(
            0.0,
            min(1.0, float(settings.ood_dense_threshold if ood_dense_threshold is None else ood_dense_threshold)),
        )
        self.ood_lex_override_coverage = max(
            0.0,
            min(
                1.0,
                float(
                    settings.ood_lex_override_coverage
                    if ood_lex_override_coverage is None
                    else ood_lex_override_coverage
                ),
            ),
        )
        self.ood_rerank_threshold = max(
            0.0,
            min(1.0, float(settings.ood_rerank_threshold if ood_rerank_threshold is None else ood_rerank_threshold)),
        )
        self._conformal_threshold: Optional[float] = None
        self._conformal_rerank_low: Optional[float] = None
        self._conformal_dense_threshold: Optional[float] = None
        self._conformal_dense_low: Optional[float] = None
        self._conformal_dense_pool_floor: Optional[float] = None
        self._conformal_median: Optional[float] = None
        self._conformal_alpha: Optional[float] = None
        self._conformal_rerank_band: Optional[ConformalBandCalibration] = None
        self._conformal_dense_band: Optional[ConformalBandCalibration] = None
        self._calibrated_rerank_temp: Optional[float] = None
        self._calibrated_dense_temp: Optional[float] = None
        self._h0_ood_gate_disabled: bool = False
        self._calibrated_dense_rrf_weight: Optional[float] = None
        self._calibrated_cascade_band: Optional[Tuple[float, float]] = None
        self.bm25_weight = max(
            0.0,
            min(1.0, float(settings.retrieval_bm25_weight if bm25_weight is None else bm25_weight)),
        )
        self.rrf_k = max(1, int(settings.retrieval_rrf_k if rrf_k is None else rrf_k))
        self._doc_index: Optional[DenseVectorIndex] = None

        self._bm25_k1 = 1.5
        self._bm25_b = 0.75
        self._coercible_carrier_edges: Dict[str, Set[str]] = _build_coercible_carrier_edges(
            self._morphisms, getattr(self.lattice, "effect_grades", None)
        )
        self._docs: List[str] = []
        self._doc_tfs: List[Dict[str, int]] = []
        self._doc_lens: List[int] = []
        self._df: Dict[str, int] = {}
        self._postings: Dict[str, List[Tuple[int, int]]] = {}

        if not self._init_from_precomputed_bm25(precomputed_bm25):
            self._docs = [build_morphism_document(m) for m in self._morphisms]
            n_docs = len(self._docs)
            for d_idx, doc in enumerate(self._docs):
                toks = _tokenize_bm25(doc)
                tf: Dict[str, int] = {}
                for tok in toks:
                    tf[tok] = tf.get(tok, 0) + 1
                self._doc_tfs.append(tf)
                self._doc_lens.append(len(toks))
                for tok, cnt in tf.items():
                    self._df[tok] = self._df.get(tok, 0) + 1
                    self._postings.setdefault(tok, []).append((d_idx, cnt))

            self._avg_dl = (sum(self._doc_lens) / n_docs) if n_docs > 0 and self._doc_lens else 1.0
            if self._avg_dl <= 0.0:
                self._avg_dl = 1.0
            self._idf: Dict[str, float] = {
                tok: math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
                for tok, df_val in self._df.items()
            }
            self._oov_idf: float = math.log(1.0 + (n_docs + 0.5) / 0.5) if n_docs > 0 else 1.0
            self._mean_idf: float = (sum(self._idf.values()) / len(self._idf)) if self._idf else 0.0

    def _init_from_precomputed_bm25(self, precomputed: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(precomputed, dict):
            return False
        docs_by_id = precomputed.get("docs_by_id")
        tfs_by_id = precomputed.get("tfs_by_id")
        lens_by_id = precomputed.get("lens_by_id")
        idf_map = precomputed.get("idf")
        if (
            not isinstance(docs_by_id, dict)
            or not isinstance(tfs_by_id, dict)
            or not isinstance(lens_by_id, dict)
            or not isinstance(idf_map, dict)
        ):
            return False
        if len(tfs_by_id) != len(self._morphism_ids) or not all(mid in tfs_by_id for mid in self._morphism_ids):
            return False
        self._docs = [str(docs_by_id[mid]) for mid in self._morphism_ids]
        self._doc_tfs = [dict(tfs_by_id[mid]) for mid in self._morphism_ids]
        self._doc_lens = [int(lens_by_id[mid]) for mid in self._morphism_ids]
        raw_df = precomputed.get("df")
        self._df = dict(raw_df) if raw_df else {}
        postings: Dict[str, List[Tuple[int, int]]] = {}
        need_df = not self._df
        for d_idx, tf in enumerate(self._doc_tfs):
            for tok, cnt in tf.items():
                postings.setdefault(tok, []).append((d_idx, cnt))
                if need_df:
                    self._df[tok] = self._df.get(tok, 0) + 1
        self._postings = postings
        self._idf = dict(idf_map)
        self._avg_dl = float(precomputed.get("avg_dl") or 1.0)
        if self._avg_dl <= 0.0:
            self._avg_dl = 1.0
        self._oov_idf = float(precomputed.get("oov_idf") or 1.0)
        self._mean_idf = (sum(self._idf.values()) / len(self._idf)) if self._idf else 0.0
        return True

    def with_extra_morphisms(
        self,
        extra_morphisms: Sequence[Any],
        *,
        lattice: Any = None,
    ) -> "MorphismRetriever":
        """Create a derived MorphismRetriever sharing base tokenization and appending `extra_morphisms`."""
        extras: List[Tuple[Any, str, str]] = []
        for m in extra_morphisms:
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            if mid:
                extras.append((m, mid, str(get_attr(m, "module_name", None) or "").strip()))

        clone = MorphismRetriever.__new__(MorphismRetriever)
        clone._morphisms = list(self._morphisms) + [e[0] for e in extras]
        clone._morphism_ids = list(self._morphism_ids) + [e[1] for e in extras]
        clone._morphism_modules = list(self._morphism_modules) + [e[2] for e in extras]
        clone.embed_fn = self.embed_fn
        clone._embed_accepts_mode = self._embed_accepts_mode
        clone.rerank_fn = self.rerank_fn
        clone.rerank_batch_fn = self.rerank_batch_fn
        clone.rerank_entailment_fn = self.rerank_entailment_fn
        clone.module_hint_bonus = self.module_hint_bonus
        clone.lattice = self.lattice if lattice is None else lattice
        clone.ood_dense_threshold = self.ood_dense_threshold
        clone.ood_lex_override_coverage = self.ood_lex_override_coverage
        clone.ood_rerank_threshold = self.ood_rerank_threshold
        clone._conformal_threshold = self._conformal_threshold
        clone._conformal_rerank_low = self._conformal_rerank_low
        clone._conformal_dense_threshold = self._conformal_dense_threshold
        clone._conformal_dense_low = self._conformal_dense_low
        clone._conformal_dense_pool_floor = self._conformal_dense_pool_floor
        clone._conformal_median = self._conformal_median
        clone._conformal_alpha = self._conformal_alpha
        clone._conformal_rerank_band = self._conformal_rerank_band
        clone._conformal_dense_band = self._conformal_dense_band
        clone._calibrated_rerank_temp = self._calibrated_rerank_temp
        clone._calibrated_dense_temp = self._calibrated_dense_temp
        clone._h0_ood_gate_disabled = bool(getattr(self, "_h0_ood_gate_disabled", False))
        clone._calibrated_dense_rrf_weight = self._calibrated_dense_rrf_weight
        clone._calibrated_cascade_band = self._calibrated_cascade_band
        clone.bm25_weight = self.bm25_weight
        clone.rrf_k = self.rrf_k
        clone._bm25_k1 = self._bm25_k1
        clone._bm25_b = self._bm25_b
        clone._coercible_carrier_edges = _build_coercible_carrier_edges(
            clone._morphisms, getattr(clone.lattice, "effect_grades", None)
        )

        clone._docs = list(self._docs)
        clone._doc_tfs = list(self._doc_tfs)
        clone._doc_lens = list(self._doc_lens)
        clone._df = dict(self._df)
        clone._postings = dict(self._postings)

        extra_docs: List[str] = []
        base_n = len(self._morphisms)
        for offset, (m_obj, _mid, _mod) in enumerate(extras):
            doc = build_morphism_document(m_obj)
            extra_docs.append(doc)
            clone._docs.append(doc)
            toks = _tokenize_bm25(doc)
            tf: Dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            clone._doc_tfs.append(tf)
            clone._doc_lens.append(len(toks))
            d_idx = base_n + offset
            for tok, cnt in tf.items():
                clone._df[tok] = clone._df.get(tok, 0) + 1
                old_lst = clone._postings.get(tok)
                if old_lst is None:
                    clone._postings[tok] = [(d_idx, cnt)]
                else:
                    clone._postings[tok] = [*old_lst, (d_idx, cnt)]

        n_docs = len(clone._docs)
        clone._avg_dl = (sum(clone._doc_lens) / n_docs) if n_docs > 0 and clone._doc_lens else 1.0
        if clone._avg_dl <= 0.0:
            clone._avg_dl = 1.0
        clone._idf = {
            tok: math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
            for tok, df_val in clone._df.items()
        }
        clone._oov_idf = math.log(1.0 + (n_docs + 0.5) / 0.5) if n_docs > 0 else 1.0
        clone._mean_idf = (sum(clone._idf.values()) / len(clone._idf)) if clone._idf else 0.0

        base_idx = self._doc_index
        if base_idx is not None and self.embed_fn is not None:
            extra_vecs = self._invoke_embed(extra_docs, mode="document") if extra_docs else []
            clone._doc_index = base_idx.extend(extra_vecs)
        else:
            clone._doc_index = None
        return clone

    def _invoke_embed(self, texts: List[str], *, mode: str) -> List[List[float]]:
        if self.embed_fn is None or not texts:
            return []
        if self._embed_accepts_mode:
            return list(self.embed_fn(texts, mode=mode))
        return list(self.embed_fn(texts))

    def _ensure_doc_index(self) -> Optional[DenseVectorIndex]:
        if self.embed_fn is None:
            return None
        if self._doc_index is None:
            raw_vecs = self._invoke_embed(self._docs, mode="document") if self._docs else []
            self._doc_index = DenseVectorIndex(raw_vecs)
        return self._doc_index

    def _score_bm25_batch(
        self,
        unique_q_tokens: Sequence[str],
        total_q_idf: float,
        permitted_indices: Optional[Iterable[int]] = None,
    ) -> Dict[int, Tuple[float, float, int]]:
        """Score all matching documents in one inverted-index pass over `unique_q_tokens`."""
        if not unique_q_tokens or not self._docs:
            return {}
        permitted_set = set(permitted_indices) if permitted_indices is not None else None
        n_docs = len(self._docs)
        k1 = self._bm25_k1
        b = self._bm25_b
        k1_plus_1 = k1 + 1.0
        avg_dl = self._avg_dl
        doc_lens = self._doc_lens
        postings = self._postings

        # Accumulate per-doc: [bm25, matched_idf, informative_matched]
        accum: Dict[int, List[float]] = {}
        for tok in unique_q_tokens:
            plist = postings.get(tok)
            if not plist:
                continue
            idf = self._idf.get(tok, self._oov_idf)
            is_inf = 1 if (n_docs <= 1 or idf >= self._mean_idf) else 0
            for d_idx, tf in plist:
                if permitted_set is not None and d_idx not in permitted_set:
                    continue
                rec = accum.get(d_idx)
                if rec is None:
                    dl = doc_lens[d_idx]
                    denom_norm = k1 * (1.0 - b + b * (dl / avg_dl))
                    rec = [0.0, 0.0, 0, denom_norm]
                    accum[d_idx] = rec
                else:
                    denom_norm = rec[3]
                rec[0] += idf * (tf * k1_plus_1) / (tf + denom_norm)
                rec[1] += idf
                rec[2] += is_inf

        out: Dict[int, Tuple[float, float, int]] = {}
        inv_tot = (1.0 / total_q_idf) if total_q_idf > 1e-12 else 0.0
        for d_idx, rec in accum.items():
            cov = rec[1] * inv_tot if inv_tot > 0.0 else 0.0
            if cov > 1.0:
                cov = 1.0
            elif cov < 0.0:
                cov = 0.0
            out[d_idx] = (rec[0], cov, int(rec[2]))
        return out

    def _score_bm25_coverage_and_count(
        self, unique_q_tokens: Sequence[str], total_q_idf: float, doc_idx: int
    ) -> Tuple[float, float, int]:
        """Compute Okapi BM25 score, normalized IDF-weighted lexical coverage in [0, 1], and informative match count."""
        if not unique_q_tokens or doc_idx < 0 or doc_idx >= len(self._doc_tfs):
            return 0.0, 0.0, 0
        tf_map = self._doc_tfs[doc_idx]
        dl = self._doc_lens[doc_idx]
        n_docs = len(self._docs)
        denom_norm = self._bm25_k1 * (1.0 - self._bm25_b + self._bm25_b * (dl / self._avg_dl))
        bm25 = 0.0
        matched_idf = 0.0
        informative_matched = 0
        for tok in unique_q_tokens:
            tf = tf_map.get(tok, 0)
            if tf <= 0:
                continue
            idf = self._idf.get(tok, self._oov_idf)
            matched_idf += idf
            if n_docs <= 1 or idf >= self._mean_idf:
                informative_matched += 1
            bm25 += idf * (tf * (self._bm25_k1 + 1.0)) / (tf + denom_norm)
        cov = (matched_idf / total_q_idf) if total_q_idf > 1e-12 else 0.0
        return bm25, max(0.0, min(1.0, cov)), informative_matched

    def _score_bm25_and_coverage(
        self, unique_q_tokens: Sequence[str], total_q_idf: float, doc_idx: int
    ) -> Tuple[float, float]:
        """Compute Okapi BM25 score and normalized IDF-weighted lexical coverage in [0, 1]."""
        bm25, cov, _ = self._score_bm25_coverage_and_count(unique_q_tokens, total_q_idf, doc_idx)
        return bm25, cov

    def _morphism_accepts_asset_paths(self, morphism: Any, asset_paths: Sequence[str]) -> bool:
        """Return True iff `morphism` declares external_asset slots compatible with all `asset_paths`."""
        if self.lattice is None or not asset_paths:
            return True
        raw_dom = get_attr(morphism, "domain", {}) or {}
        if not isinstance(raw_dom, dict):
            return False
        asset_slots = [sv for sv in raw_dom.values() if derive_value_class(sv) == "external_asset"]
        if not asset_slots:
            return False
        for ap in asset_paths:
            if not any(
                self.lattice.path_satisfies_file_carrier(
                    ap, str(get_attr(s_obj, "carrier", None) or "").strip()
                )
                is not False
                for s_obj in asset_slots
            ):
                return False
        return True

    def _extract_format_query_tokens(self, asset_paths: Sequence[str]) -> List[str]:
        """Extract canonical modality and format tokens from Format Ontology entries matching `asset_paths`."""
        if self.lattice is None or not asset_paths or not hasattr(self.lattice, "resolve_path_formats"):
            return []
        tokens: List[str] = []
        seen: Set[str] = set()
        for ap in asset_paths:
            matched_fmts = list(self.lattice.resolve_path_formats(ap) or ())
            if not matched_fmts:
                continue
            if len(matched_fmts) > 1:
                clean_ap = str(ap or "").strip()
                for sep in ("?", "#"):
                    if sep in clean_ap:
                        clean_ap = clean_ap.split(sep, 1)[0]
                leaf = clean_ap.replace("\\", "/").rsplit("/", 1)[-1].lower()
                ext_stem = leaf.rsplit(".", 1)[-1] if "." in leaf else ""
                if ext_stem:
                    selected_fmts = [
                        fmt_obj
                        for fmt_obj in matched_fmts
                        if (
                            (fid := str(get_attr(fmt_obj, "format_id", "") or "").strip().lower())
                            == ext_stem
                            or fid.startswith(ext_stem)
                        )
                    ]
                else:
                    selected_fmts = []
                if not selected_fmts:
                    selected_fmts = matched_fmts[:1]
            else:
                selected_fmts = matched_fmts
            for fmt_obj in selected_fmts:
                for raw_tok in (get_attr(fmt_obj, "modality", None), get_attr(fmt_obj, "format_id", None)):
                    t = str(raw_tok or "").strip().lower().replace("_", " ")
                    if t and t not in ("any", "format") and t not in seen:
                        seen.add(t)
                        tokens.append(t)
        return tokens

    @staticmethod
    def _module_permitted(mod_val: str, strict_l: str, allowed_l: Optional[Set[str]]) -> bool:
        mod_l = mod_val.strip().lower()
        if strict_l:
            return mod_l == strict_l
        if allowed_l is not None:
            return mod_l in allowed_l
        return True

    def _prepare_term_query(
        self,
        term: IntentTerm,
        source_mode: str,
        top_k: Optional[int] = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
        strict_module: Optional[str] = None,
        requires_asset_slot: bool = False,
        asset_paths: Optional[Sequence[str]] = None,
        is_entry_term: bool = False,
        initial_env_carriers: Optional[Sequence[str]] = None,
        unit_prereq_carriers: Optional[Sequence[str]] = None,
        context_text: str = "",
    ) -> Tuple[Optional[_PreparedTermQuery], Optional[TermRetrievalResult]]:
        """Resolve exact formal matches synchronously or prepare a neural retrieval descriptor."""
        if not self._morphisms or (top_k is not None and top_k <= 0) or term.kind != "call":
            return None, TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=0.0)

        hint_mod = (term.module_hint or "").strip().lower()
        strict_l = (strict_module or "").strip().lower()
        if not strict_l and source_mode == "formal_syntax" and hint_mod:
            strict_l = hint_mod
        allowed_l = {str(m).strip().lower() for m in allowed_modules} if allowed_modules is not None else None
        target_op = str(term.intent or "").strip().lower()

        if source_mode == "formal_syntax":
            exact: List[CandidateMatch] = []
            for morph, mid, mod in zip(self._morphisms, self._morphism_ids, self._morphism_modules):
                if mid.lower() != target_op:
                    continue
                if not self._module_permitted(mod, strict_l, allowed_l):
                    continue
                exact.append(
                    CandidateMatch(
                        morphism=morph,
                        morphism_id=mid,
                        module=mod,
                        score=1.0,
                        match_mode="formal_exact",
                        dense_score=1.0,
                        bm25_score=1.0,
                        lex_coverage=1.0,
                    )
                )
            if exact:
                exact.sort(key=lambda m: (-m.score, m.morphism_id))
                eff_exact = exact if top_k is None else exact[:top_k]
                return None, TermRetrievalResult(candidates=eff_exact, ood_rejected=False, h0_threshold=0.0)
            if self.embed_fn is None:
                return None, TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=0.0)

        if self.embed_fn is None:
            return None, TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=0.0)

        paths_clean = [str(p).strip() for p in (asset_paths or ()) if str(p).strip()]
        use_format_filter = False
        fmt_tokens: List[str] = []
        if requires_asset_slot and paths_clean and self.lattice is not None:
            has_fmt_compatible_asset = any(
                self._module_permitted(mod, strict_l, allowed_l)
                and _morphism_has_external_asset_slot(morph)
                and self._morphism_accepts_asset_paths(morph, paths_clean)
                for morph, mod in zip(self._morphisms, self._morphism_modules)
            )
            if has_fmt_compatible_asset:
                use_format_filter = True
                fmt_tokens = self._extract_format_query_tokens(paths_clean)

        q_parts = [term.intent.strip()]
        if hint_mod:
            q_parts.append(f"module: {hint_mod}")
        if fmt_tokens:
            q_parts.append(f"file format: {' '.join(fmt_tokens)}")
        if term.params:
            q_parts.append(f"params: {', '.join(sorted(term.params.keys()))}")
        unique_q_tokens = list(dict.fromkeys(_tokenize_bm25(term.intent)))
        if source_mode != "formal_syntax" and len(unique_q_tokens) < 2 and str(context_text or "").strip():
            # Under-informative intent (< 2 content tokens): condition the dense query on the user request.
            q_parts.append(f"context: {' '.join(str(context_text).split())[:400]}")
        query = " | ".join(p for p in q_parts if p)
        total_q_idf = sum(self._idf.get(tok, self._oov_idf) for tok in unique_q_tokens)

        return (
            _PreparedTermQuery(
                term=term,
                source_mode=source_mode,
                top_k=top_k,
                hint_mod=hint_mod,
                strict_l=strict_l,
                allowed_l=allowed_l,
                requires_asset_slot=requires_asset_slot,
                paths_clean=paths_clean,
                use_format_filter=use_format_filter,
                query=query,
                unique_q_tokens=unique_q_tokens,
                total_q_idf=total_q_idf,
                is_entry_term=is_entry_term,
                initial_env_carriers=tuple(sorted({str(c).strip() for c in (initial_env_carriers or ()) if str(c).strip()})),
                unit_prereq_carriers=tuple(sorted({str(c).strip() for c in (unit_prereq_carriers or ()) if str(c).strip()})),
                context_text=str(context_text or ""),
            ),
            None,
        )

    def _is_morphism_type_feasible(
        self,
        morph: Any,
        prep: _PreparedTermQuery,
        live_in_carriers: Optional[Set[str]] = None,
    ) -> bool:
        """
        Type-directed categorical feasibility check Hom_C(Gamma, ?):
        - Rejects format-incompatible external_asset slots when compatible assets exist.
        - On root entry terms with no upstream data edges, checks that required data slots
          can be inhabited by initial_env_carriers (Gamma_0) or unit prerequisites.
        - On non-entry terms consuming live upstream carriers, checks whether at least one
          required data slot is reachable (exact match, lattice subtype, or lossless coercion).
        Never inflates H_0 OOD scores or uses magic scalar bonuses.
        """
        if prep.source_mode == "formal_syntax":
            return True
        if (
            prep.requires_asset_slot
            and not _morphism_has_external_asset_slot(morph)
        ):
            return False
        if (
            prep.use_format_filter
            and _morphism_has_external_asset_slot(morph)
            and not self._morphism_accepts_asset_paths(morph, prep.paths_clean)
        ):
            return False
        if (
            not prep.paths_clean
            and bool(prep.initial_env_carriers)
            and _morphism_has_external_asset_slot(morph)
        ):
            return False
        if prep.is_entry_term:
            raw_dom = get_attr(morph, "domain", {}) or {}
            if isinstance(raw_dom, dict) and raw_dom:
                req_data_cars: List[str] = []
                env_cars = prep.initial_env_carriers
                for sval in raw_dom.values():
                    if not bool(get_attr(sval, "required", True)):
                        continue
                    if derive_value_class(sval) != "data":
                        continue
                    if get_attr(sval, "default_value", None) is not None:
                        continue
                    res_mode = str(get_attr(sval, "resource_mode", "value") or "value").strip().lower()
                    if res_mode == "release" and not env_cars:
                        return False
                    car = str(get_attr(sval, "carrier", None) or "any").strip() or "any"
                    req_data_cars.append(car)
                if req_data_cars:
                    if not env_cars:
                        cs = get_attr(morph, "coercion_spec", None)
                        if cs is not None and bool(get_attr(cs, "is_coercion", False)):
                            return False
                    unit_heads = {c.lower() for c in prep.unit_prereq_carriers if c}
                    if not env_cars and not unit_heads:
                        return False
                    env_heads = {parse_carrier(ec).head.lower() for ec in env_cars}
                    has_hm_top = any(parse_carrier(ec).head.lower() in TOP_CARRIERS for ec in env_cars)
                    for rc in req_data_cars:
                        r_ct = parse_carrier(rc)
                        if env_cars and (r_ct.is_var or r_ct.head.lower() in TOP_CARRIERS):
                            continue
                        if not env_cars and (r_ct.is_var or r_ct.head.lower() in TOP_CARRIERS):
                            return False
                        if has_hm_top or r_ct.head.lower() in env_heads or r_ct.head.lower() in unit_heads:
                            continue
                        if self.lattice is not None and (
                            any(self.lattice.is_subtype(ec, rc) for ec in env_cars)
                            or any(self.lattice.is_subtype(uc, rc) for uc in prep.unit_prereq_carriers)
                        ):
                            continue
                        return False
        elif live_in_carriers:
            concrete_live: List[str] = [
                str(lc).strip()
                for lc in live_in_carriers
                if str(lc or "").strip()
                and str(lc).strip().lower() not in TOP_CARRIERS
                and not parse_carrier(str(lc).strip()).is_var
            ]
            if concrete_live:
                raw_dom = get_attr(morph, "domain", {}) or {}
                if not isinstance(raw_dom, dict) or not raw_dom:
                    return False
                reachable_heads: Set[str] = set()
                for lc in concrete_live:
                    lh = parse_carrier(lc).head.lower()
                    if lh:
                        reachable_heads.add(lh)
                        reachable_heads.update(self._coercible_carrier_edges.get(lh, ()))
                for sv in raw_dom.values():
                    if not bool(get_attr(sv, "required", True)):
                        continue
                    if derive_value_class(sv) != "data":
                        continue
                    rc = str(get_attr(sv, "carrier", None) or "any").strip()
                    r_ct = parse_carrier(rc)
                    if r_ct.is_var or r_ct.head.lower() in TOP_CARRIERS:
                        return True
                    rc_head = r_ct.head.lower()
                    if rc_head in reachable_heads:
                        return True
                    if self.lattice is not None:
                        if any(self.lattice.is_subtype(lc, rc) for lc in concrete_live):
                            return True
                        if any(self.lattice.is_subtype(rh, rc) for rh in reachable_heads):
                            return True
                return False
        return True

    def _build_pool_from_dense_scores(
        self,
        prep: _PreparedTermQuery,
        dense_scores: Sequence[float],
        *,
        live_in_carriers: Optional[Set[str]] = None,
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[TermRetrievalResult]]:
        """Fuse dense scores with BM25 RRF and enforce the calibrated H_0 OOD gate."""
        eff_dense_floor = (
            self._conformal_dense_threshold
            if self._conformal_dense_threshold is not None
            else self.ood_dense_threshold
        )
        w_cov = self.bm25_weight * self.ood_lex_override_coverage
        lex_dense_floor = (
            float(self._conformal_dense_pool_floor)
            if self._conformal_dense_pool_floor is not None
            else (
                round(max(0.0, (eff_dense_floor - w_cov) / (1.0 - w_cov)), 4)
                if w_cov < 1.0
                else 0.0
            )
        )

        permitted_all: List[int] = []
        asset_ok_by_idx: Set[int] = set()
        fix_prompt = prep.context_text or prep.query
        is_slm_mode = prep.source_mode == "slm_compiled"
        for idx, (morph, mod) in enumerate(zip(self._morphisms, self._morphism_modules)):
            if not self._module_permitted(mod, prep.strict_l, prep.allowed_l):
                continue
            if is_slm_mode and not _allows_synthetic_fixture(morph, fix_prompt):
                continue
            permitted_all.append(idx)
            if (
                prep.requires_asset_slot
                and _morphism_has_external_asset_slot(morph)
                and (not prep.use_format_filter or self._morphism_accepts_asset_paths(morph, prep.paths_clean))
            ):
                asset_ok_by_idx.add(idx)

        live_set = set(live_in_carriers or ()) if (bool(live_in_carriers) and is_slm_mode) else None
        bm25_map = self._score_bm25_batch(prep.unique_q_tokens, prep.total_q_idf, permitted_all)
        base_rows_by_idx: Dict[int, Dict[str, Any]] = {}
        for idx in permitted_all:
            mod = self._morphism_modules[idx]
            raw_dense = float(dense_scores[idx])
            bonus = (
                self.module_hint_bonus
                if (self.module_hint_bonus > 0.0 and prep.hint_mod and mod.lower() == prep.hint_mod)
                else 0.0
            )
            bm25_sc, lex_cov, matched_cnt = bm25_map.get(idx, (0.0, 0.0, 0))
            base_rows_by_idx[idx] = {
                "idx": idx,
                "mid": self._morphism_ids[idx],
                "mod": mod,
                "raw_dense": raw_dense,
                "rank_dense": raw_dense + bonus,
                "bm25": bm25_sc,
                "lex_cov": lex_cov,
                "matched_cnt": matched_cnt,
            }

        def _evaluate_pool(asset_only: bool) -> Tuple[List[Dict[str, Any]], Optional[Tuple[float, float, str]], int]:
            row_indices = [idx for idx in permitted_all if not asset_only or idx in asset_ok_by_idx]
            if not row_indices:
                return [], None, 0
            raw_rows: List[Dict[str, Any]] = [
                dict(base_rows_by_idx[idx]) if asset_only else base_rows_by_idx[idx]
                for idx in row_indices
            ]

            dense_order = sorted(raw_rows, key=lambda r: (-r["rank_dense"], r["mid"]))
            dense_ranks = {r["idx"]: rank for rank, r in enumerate(dense_order, start=1)}

            bm25_pos = [r for r in raw_rows if r["bm25"] > 0.0]
            bm25_order = sorted(bm25_pos, key=lambda r: (-r["bm25"], -r["rank_dense"], r["mid"]))
            bm25_ranks = {r["idx"]: rank for rank, r in enumerate(bm25_order, start=1)}

            passing: List[Dict[str, Any]] = []
            best_rejected: Optional[Tuple[float, float, str]] = None
            n_q_toks = len(prep.unique_q_tokens)
            w_dense = self._effective_rrf_dense_weight()
            has_reranker_local = self.rerank_fn is not None or self.rerank_batch_fn is not None
            dense_gray_floor = self.effective_dense_gray_floor()
            gray_candidates: List[Dict[str, Any]] = []
            for r in raw_rows:
                idx = r["idx"]
                d_sim = float(r["raw_dense"])
                lex_cov = float(r["lex_cov"])
                matched_cnt = int(r["matched_cnt"])
                multi_tok_ok = matched_cnt >= 2 or (n_q_toks == 1 and matched_cnt >= 1)
                passes_dense = d_sim >= eff_dense_floor
                passes_lex_override = (
                    d_sim >= lex_dense_floor
                    and lex_cov >= self.ood_lex_override_coverage
                    and multi_tok_ok
                )
                if passes_dense or passes_lex_override:
                    rrf = w_dense / (self.rrf_k + dense_ranks[idx])
                    if idx in bm25_ranks:
                        rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])
                    r["rrf"] = rrf
                    r["lex_override"] = passes_lex_override and not passes_dense
                    r["type_feasible"] = self._is_morphism_type_feasible(
                        self._morphisms[idx],
                        prep,
                        live_in_carriers=live_set,
                    )
                    passing.append(r)
                else:
                    if has_reranker_local and d_sim >= dense_gray_floor:
                        rrf = w_dense / (self.rrf_k + dense_ranks[idx])
                        if idx in bm25_ranks:
                            rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])
                        r["rrf"] = rrf
                        r["lex_override"] = False
                        r["dense_gray_zone"] = True
                        r["type_feasible"] = self._is_morphism_type_feasible(
                            self._morphisms[idx],
                            prep,
                            live_in_carriers=live_set,
                        )
                        gray_candidates.append(r)
                    cand_rej = (d_sim, lex_cov, r["mid"])
                    if best_rejected is None or cand_rej[0] > best_rejected[0]:
                        best_rejected = cand_rej

            if not passing and gray_candidates:
                passing = gray_candidates
            return passing, best_rejected, len(raw_rows)

        if prep.top_k is not None:
            pool_k = max(int(prep.top_k) * 3, 24)
        else:
            dyn_base = max(8, int(math.ceil(2.0 * math.log2(max(4, len(self._morphisms))))))
            pool_k = max(dyn_base * 3, 24)
        if prep.requires_asset_slot:
            asset_passing, asset_rej, asset_n = _evaluate_pool(asset_only=True)
            all_passing, all_rej, all_n = _evaluate_pool(asset_only=False)
            asset_passing.sort(key=lambda r: (-int(r["type_feasible"]), -r["rrf"], -r["rank_dense"], r["mid"]))
            all_passing.sort(key=lambda r: (-int(r["type_feasible"]), -r["rrf"], -r["rank_dense"], r["mid"]))

            # Preserve FilePath<:str and explicit external_asset candidates via union (never hard-drop before reranking)
            merged_by_idx: Dict[int, Dict[str, Any]] = {}
            for r in asset_passing[: max(4, pool_k // 2)]:
                merged_by_idx[r["idx"]] = r
            for r in all_passing:
                if r["idx"] not in merged_by_idx:
                    merged_by_idx[r["idx"]] = r
                if len(merged_by_idx) >= pool_k:
                    break
            for r in asset_passing:
                if len(merged_by_idx) >= pool_k:
                    break
                merged_by_idx.setdefault(r["idx"], r)

            passing_rows = list(merged_by_idx.values())
            n_permitted = max(asset_n, all_n)
            best_rejected = all_rej if all_rej is not None else asset_rej
        else:
            passing_rows, best_rejected, n_permitted = _evaluate_pool(asset_only=False)

        if n_permitted == 0:
            return None, TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=eff_dense_floor)

        if not passing_rows:
            if best_rejected is not None:
                b_d, b_l, b_m = best_rejected
                reason = (
                    f"top dense={b_d:.3f} < {eff_dense_floor:.2f}, "
                    f"lex_cov={b_l:.2f} < {self.ood_lex_override_coverage:.2f} ({b_m})"
                )
            else:
                reason = f"no candidate passed H_0 gate ({eff_dense_floor:.2f})"
            return None, TermRetrievalResult(
                candidates=[],
                ood_rejected=True,
                ood_reason=reason,
                h0_threshold=eff_dense_floor,
            )

        passing_rows.sort(key=lambda r: (-int(r["type_feasible"]), -r["rrf"], -r["rank_dense"], r["mid"]))
        return passing_rows[:pool_k], None

    def _effective_alpha(self) -> float:
        return float(
            self._conformal_alpha
            if self._conformal_alpha is not None
            else getattr(settings, "conformal_alpha", 0.05)
        )

    def calibrate_conformal(self, in_dist_scores: Sequence[float], alpha: float = 0.05) -> float:
        """
        Compute finite-sample split-conformal reranker band from held-out in-distribution scores.
        """
        if not in_dist_scores:
            raise ValueError("in_dist_scores must be non-empty for conformal calibration.")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
        band = fit_conformal_band(in_dist_scores, None, alpha=float(alpha), bounded_unit=True)
        self._conformal_rerank_band = band
        self._conformal_threshold = band.tau_accept
        self._conformal_rerank_low = band.tau_low
        self._conformal_median = band.tau_upper
        self._calibrated_rerank_temp = band.temperature
        self._conformal_alpha = float(alpha)
        return band.tau_accept

    def effective_rerank_threshold(self) -> float:
        """Return calibrated split-conformal reranker H_0 cutoff, or configured default."""
        if self._conformal_threshold is not None:
            return float(self._conformal_threshold)
        return float(self.ood_rerank_threshold)

    def effective_entailment_upper_threshold(self) -> float:
        """Return upper entailment confidence threshold (calibrated median or analytical conformal bound)."""
        if self._conformal_median is not None:
            return float(self._conformal_median)
        return round(
            analytical_conformal_band(self.effective_rerank_threshold(), self._effective_alpha()).tau_upper,
            4,
        )

    def effective_rerank_low_threshold(self) -> float:
        """Return lower conformal fast-reject floor below H_0 defining the [tau_low, tau_high) gray band."""
        if self._conformal_rerank_low is not None:
            return round(float(self._conformal_rerank_low), 4)
        return round(
            analytical_conformal_band(self.effective_rerank_threshold(), self._effective_alpha()).tau_low,
            4,
        )

    def effective_dense_gray_floor(self) -> float:
        """Return lower bi-encoder floor for admitting gray-band candidates to cross-encoder reranking."""
        if self._conformal_dense_low is not None:
            return round(float(self._conformal_dense_low), 4)
        eff_dense_floor = (
            float(self._conformal_dense_threshold)
            if self._conformal_dense_threshold is not None
            else float(self.ood_dense_threshold)
        )
        return round(
            analytical_conformal_band(eff_dense_floor, self._effective_alpha()).tau_low,
            4,
        )

    def effective_temperature(self, *, use_rerank: bool = True) -> float:
        """Return empirically calibrated Gaussian-MAD temperature, or analytical conformal default."""
        if use_rerank and self._calibrated_rerank_temp is not None:
            return float(self._calibrated_rerank_temp)
        if not use_rerank and self._calibrated_dense_temp is not None:
            return float(self._calibrated_dense_temp)
        anchor = (
            self.effective_rerank_threshold()
            if use_rerank
            else (
                float(self._conformal_dense_threshold)
                if self._conformal_dense_threshold is not None
                else float(self.ood_dense_threshold)
            )
        )
        return analytical_conformal_band(anchor, self._effective_alpha()).temperature

    def _effective_rrf_dense_weight(self) -> float:
        mode = str(getattr(settings, "retrieval_rrf_dense_weight_mode", "auto") or "auto").strip().lower()
        if mode == "uniform":
            return 1.0
        if mode == "dense_2_1":
            return 2.0
        if self._calibrated_dense_rrf_weight is not None:
            return float(self._calibrated_dense_rrf_weight)
        return 1.0

    def _apply_calibration_dict(self, cal: Dict[str, float], eff_alpha: float) -> None:
        self._conformal_alpha = eff_alpha
        if "tau_dense" in cal:
            self._conformal_dense_threshold = cal["tau_dense"]
        if "tau_dense_low" in cal:
            self._conformal_dense_low = cal["tau_dense_low"]
        if "tau_dense_pool" in cal:
            self._conformal_dense_pool_floor = cal["tau_dense_pool"]
        if "dense_temp" in cal:
            self._calibrated_dense_temp = cal["dense_temp"]
        if "tau_rerank" in cal:
            self._conformal_threshold = cal["tau_rerank"]
        if "tau_rerank_low" in cal:
            self._conformal_rerank_low = cal["tau_rerank_low"]
        if "tau_median" in cal:
            self._conformal_median = cal["tau_median"]
        if "rerank_temp" in cal:
            self._calibrated_rerank_temp = cal["rerank_temp"]
        if "rrf_dense_weight" in cal:
            self._calibrated_dense_rrf_weight = cal["rrf_dense_weight"]
        if "cascade_band_low" in cal and "cascade_band_high" in cal:
            self._calibrated_cascade_band = (cal["cascade_band_low"], cal["cascade_band_high"])

    def auto_calibrate_conformal(
        self,
        alpha: Optional[float] = None,
        *,
        max_samples: int = 40,
        core_modules: Iterable[str] = (),
        allow_small_universe: bool = False,
    ) -> Dict[str, float]:
        """
        Universe self-calibrated split-conformal H_0 gating (zero benchmark data).
        Samples stratified non-core morphisms, generates neutral subgoal-style queries
        from morphism signatures/docstrings, scores positive vs. cross-module negative pairs,
        and sets finite-sample conformal thresholds, RRF dense weights, and cascade bands.
        When `allow_small_universe=True` and `<5` non-core morphisms exist, transfers the
        active model profile or self-calibrates via neutral negative probes.
        """
        if getattr(self, "_h0_ood_gate_disabled", False):
            return {}
        eff_alpha = float(getattr(settings, "conformal_alpha", 0.05) if alpha is None else alpha)
        eff_alpha = max(0.01, min(0.49, eff_alpha))
        core_set = {str(c or "").strip().lower() for c in core_modules if str(c or "").strip()}
        non_core = [
            i
            for i, mod in enumerate(self._morphism_modules)
            if mod.strip().lower() not in core_set and self._docs[i].strip()
        ]
        if not non_core:
            return {}
        if self.embed_fn is None and self.rerank_fn is None and self.rerank_batch_fn is None:
            return {}

        model_key = (
            id(self.embed_fn) if self.embed_fn is not None else 0,
            id(self.rerank_fn) if self.rerank_fn is not None else 0,
            id(self.rerank_batch_fn) if self.rerank_batch_fn is not None else 0,
            round(eff_alpha, 6),
        )

        def _make_subgoal_query(idx: int) -> str:
            mid = self._morphism_ids[idx]
            mod = self._morphism_modules[idx].strip().casefold()
            raw_name = mid.rsplit(".", 1)[-1]
            toks: List[str] = []
            for seg in raw_name.split("_"):
                for part in _split_camel_parts(seg):
                    p_cf = part.casefold()
                    if p_cf:
                        toks.append(p_cf)
            if mod and toks and toks[0] == mod:
                toks = toks[1:]
            doc = str(get_attr(self._morphisms[idx], "docstring", "") or "").strip()
            doc_words = _tokenize_bm25(doc)[:5]
            if len(toks) >= 2:
                return " ".join(toks[:5])
            return " ".join(doc_words) if doc_words else " ".join(toks)

        if len(non_core) < 5:
            if not allow_small_universe:
                return {}
            cached_prof = _MODEL_CONFORMAL_PROFILE_CACHE.get(model_key)
            if cached_prof is not None:
                self._apply_calibration_dict(cached_prof, eff_alpha)
                return dict(cached_prof)
            if self.embed_fn is None:
                return {}
            try:
                small_pairs = [(idx, _make_subgoal_query(idx)) for idx in non_core]
                small_pairs = [(idx, q) for idx, q in small_pairs if q]
                if not small_pairs:
                    return {}
                doc_index = self._ensure_doc_index()
                if doc_index is None:
                    return {}
                small_indices = [idx for idx, _ in small_pairs]
                small_qs = [q for _, q in small_pairs]
                q_vecs = self._invoke_embed(small_qs, mode="query")
                sim_mat = doc_index.score_queries_batch(q_vecs)
                if not sim_mat or len(sim_mat) != len(small_qs):
                    return {}
                pos_dense = [float(row[idx]) for row, idx in zip(sim_mat, small_indices)]
                neg_dense: List[float] = []
                for row, p_idx in zip(sim_mat, small_indices):
                    disjoint = [
                        float(row[j])
                        for j in range(len(self._docs))
                        if j != p_idx and j < len(row) and self._docs[j].strip()
                    ]
                    if disjoint:
                        neg_dense.extend(disjoint)
                if not neg_dense:
                    # Single-document universe: compare against an empty-set probe and isotropic null bound.
                    null_vecs = self._invoke_embed(["\u2205"] * len(q_vecs), mode="document")
                    if not null_vecs or len(null_vecs) != len(q_vecs):
                        return {}
                    z_alpha = statistics.NormalDist().inv_cdf(1.0 - eff_alpha)
                    for qv, nv in zip(q_vecs, null_vecs):
                        qn = math.sqrt(sum(float(x) * float(x) for x in qv)) or 1.0
                        nn = math.sqrt(sum(float(x) * float(x) for x in nv)) or 1.0
                        cos = sum((float(a) / qn) * (float(b) / nn) for a, b in zip(qv, nv))
                        iso_bound = min(0.95, z_alpha / math.sqrt(float(max(1, len(qv)))))
                        neg_dense.append(max(float(cos), iso_bound))
                med_pos_d = sorted(pos_dense)[len(pos_dense) // 2]
                med_neg_d = sorted(neg_dense)[len(neg_dense) // 2]
                if med_pos_d <= med_neg_d or math.isclose(med_pos_d, med_neg_d, abs_tol=1e-9):
                    return {}
                d_band = fit_conformal_band(pos_dense, neg_dense, alpha=eff_alpha, bounded_unit=True)
                tau_dense = round(d_band.tau_accept, 4)
                tau_dense_low = round(d_band.tau_low, 4)
                small_out = {
                    "tau_dense": tau_dense,
                    "tau_dense_low": tau_dense_low,
                    "tau_dense_pool": tau_dense_low,
                    "dense_temp": round(d_band.temperature, 6),
                    "rrf_dense_weight": 1.0,
                }
                self._conformal_dense_band = d_band
                self._apply_calibration_dict(small_out, eff_alpha)
                return small_out
            except Exception as exc:
                logger.debug("[RETRIEVER] Small-universe conformal auto-calibration skipped: %s", exc)
                return {}

        has_rerank = (self.rerank_fn is not None) or (self.rerank_batch_fn is not None)
        u_hash = hashlib.sha256("|".join(sorted(self._morphism_ids)).encode("utf-8")).hexdigest()[:16]
        cache_key = (
            u_hash,
            round(eff_alpha, 6),
            id(self.embed_fn) if self.embed_fn is not None else 0,
            id(self.rerank_fn) if self.rerank_fn is not None else 0,
            id(self.rerank_batch_fn) if self.rerank_batch_fn is not None else 0,
            len(non_core),
        )
        cached = _CONFORMAL_CALIBRATION_CACHE.get(cache_key)
        if cached is not None:
            self._apply_calibration_dict(cached, eff_alpha)
            return dict(cached)

        non_core_sorted = sorted(non_core, key=lambda idx: (self._morphism_modules[idx], self._morphism_ids[idx]))
        n_samp = min(max_samples, len(non_core_sorted))
        if n_samp < len(non_core_sorted):
            step = len(non_core_sorted) / float(n_samp)
            sampled = [non_core_sorted[int(k * step)] for k in range(n_samp)]
        else:
            sampled = non_core_sorted

        queries: List[str] = []
        pos_indices: List[int] = []
        neg_indices: List[int] = []
        for pos_pos, idx in enumerate(sampled):
            q = _make_subgoal_query(idx)
            if not q:
                continue
            pos_mod = self._morphism_modules[idx].strip().lower()
            neg_idx = None
            for offset in range(1, len(non_core_sorted)):
                cand_i = non_core_sorted[
                    (pos_pos * (len(non_core_sorted) // max(1, n_samp)) + offset * 7) % len(non_core_sorted)
                ]
                if self._morphism_modules[cand_i].strip().lower() != pos_mod:
                    neg_idx = cand_i
                    break
            if neg_idx is None:
                neg_idx = non_core_sorted[(pos_pos + 1) % len(non_core_sorted)]
            queries.append(q)
            pos_indices.append(idx)
            neg_indices.append(neg_idx)

        if len(queries) < 5:
            return {}

        out: Dict[str, float] = {}
        hneg_indices: List[int] = list(neg_indices)
        if self.embed_fn is not None:
            try:
                doc_index = self._ensure_doc_index()
                if doc_index is not None:
                    q_vecs = self._invoke_embed(queries, mode="query")
                    sim_mat = doc_index.score_queries_batch(q_vecs)
                    if sim_mat and len(sim_mat) == len(queries):
                        pos_dense = [float(row[p_idx]) for row, p_idx in zip(sim_mat, pos_indices)]
                        neg_dense = [float(row[n_idx]) for row, n_idx in zip(sim_mat, neg_indices)]
                        hard_neg_dense: List[float] = []
                        computed_hneg: List[int] = []
                        dense_r1_hits = 0
                        for row, p_idx, n_idx in zip(sim_mat, pos_indices, neg_indices):
                            pos_mod = self._morphism_modules[p_idx].strip().lower()
                            cross_cands = [
                                j
                                for j in non_core
                                if self._morphism_modules[j].strip().lower() != pos_mod
                            ]
                            if not cross_cands:
                                cross_cands = [j for j in non_core if j != p_idx]
                            best_h = max(cross_cands, key=lambda j: float(row[j])) if cross_cands else n_idx
                            computed_hneg.append(best_h)
                            hard_neg_dense.append(float(row[best_h]))
                            if max(non_core, key=lambda j: float(row[j])) == p_idx:
                                dense_r1_hits += 1
                        hneg_indices = computed_hneg

                        med_pos_d = sorted(pos_dense)[len(pos_dense) // 2]
                        med_neg_d = sorted(neg_dense)[len(neg_dense) // 2]
                        if med_pos_d > med_neg_d and not math.isclose(med_pos_d, med_neg_d, abs_tol=1e-9):
                            d_band = fit_conformal_band(
                                pos_dense,
                                neg_dense,
                                alpha=eff_alpha,
                                hard_neg_scores=None if has_rerank else hard_neg_dense,
                                bounded_unit=True,
                            )
                            tau_dense = round(d_band.tau_accept, 4)
                            tau_dense_low = round(d_band.tau_low, 4)
                            dense_temp = round(d_band.temperature, 6)
                            self._conformal_dense_band = d_band
                            self._conformal_dense_threshold = tau_dense
                            self._conformal_dense_low = tau_dense_low
                            self._conformal_dense_pool_floor = tau_dense_low
                            self._calibrated_dense_temp = dense_temp
                            out["tau_dense"] = tau_dense
                            out["tau_dense_low"] = tau_dense_low
                            out["tau_dense_pool"] = tau_dense_low
                            out["dense_temp"] = dense_temp

                            bm25_r1_hits = 0
                            for q_str, p_idx in zip(queries, pos_indices):
                                q_toks = list(dict.fromkeys(_tokenize_bm25(q_str)))
                                tot_idf = sum(self._idf.get(t, self._oov_idf) for t in q_toks)
                                bm_scores = self._score_bm25_batch(q_toks, tot_idf, non_core)
                                if bm_scores:
                                    best_bm_idx = max(bm_scores.keys(), key=lambda j: (bm_scores[j][0], -j))
                                    if best_bm_idx == p_idx:
                                        bm25_r1_hits += 1
                            n_q = len(pos_indices)
                            p_d = (dense_r1_hits + 1.0) / float(n_q + 2)
                            p_b = (bm25_r1_hits + 1.0) / float(n_q + 2)
                            rrf_w = round(1.0 + max(0.0, min(1.0, (p_d - p_b) / max(1e-6, 1.0 - p_b))), 3)
                            self._calibrated_dense_rrf_weight = rrf_w
                            out["rrf_dense_weight"] = rrf_w
            except Exception as exc:
                logger.debug("[RETRIEVER] Dense conformal auto-calibration skipped: %s", exc)

        if has_rerank:
            try:
                pairs = [
                    (q, [self._docs[p_idx], self._docs[n_idx], self._docs[h_idx]])
                    for q, p_idx, n_idx, h_idx in zip(queries, pos_indices, neg_indices, hneg_indices)
                ]
                primary_batch_fn = getattr(self.rerank_batch_fn, "score_primary_batch", None)
                if callable(primary_batch_fn):
                    batch_scores = list(primary_batch_fn(pairs))
                elif self.rerank_batch_fn is not None:
                    batch_scores = list(self.rerank_batch_fn(pairs))
                else:
                    batch_scores = [list(self.rerank_fn(q, docs)) for q, docs in pairs]  # type: ignore[misc]
                if batch_scores and len(batch_scores) == len(pairs):
                    pos_rr = [float(sc[0]) for sc in batch_scores if len(sc) >= 3]
                    rneg_rr = [float(sc[1]) for sc in batch_scores if len(sc) >= 3]
                    hneg_rr = [float(sc[2]) for sc in batch_scores if len(sc) >= 3]
                    if len(pos_rr) >= 5 and len(rneg_rr) >= 5 and len(hneg_rr) >= 5:
                        med_pos_r = sorted(pos_rr)[len(pos_rr) // 2]
                        med_rneg_r = sorted(rneg_rr)[len(rneg_rr) // 2]
                        if med_pos_r > med_rneg_r and not math.isclose(med_pos_r, med_rneg_r, abs_tol=1e-9):
                            r_band = fit_conformal_band(
                                pos_rr,
                                rneg_rr,
                                alpha=eff_alpha,
                                bounded_unit=True,
                            )
                            tau_rr = round(r_band.tau_accept, 4)
                            tau_rr_low = round(r_band.tau_low, 4)
                            tau_med = round(r_band.tau_upper, 4)
                            rerank_temp = round(r_band.temperature, 6)
                            self._conformal_rerank_band = r_band
                            self._conformal_threshold = tau_rr
                            self._conformal_rerank_low = tau_rr_low
                            self._conformal_median = tau_med
                            self._calibrated_rerank_temp = rerank_temp
                            out["tau_rerank"] = tau_rr
                            out["tau_rerank_low"] = tau_rr_low
                            out["tau_median"] = tau_med
                            out["rerank_temp"] = rerank_temp

                            band_low = round(min(r_band.tau_low, r_band.tau_accept), 4)
                            band_high = round(r_band.tau_upper, 4)
                            if band_high > band_low:
                                self._calibrated_cascade_band = (band_low, band_high)
                                out["cascade_band_low"] = band_low
                                out["cascade_band_high"] = band_high

                            secondary_batch_fn = getattr(self.rerank_batch_fn, "score_secondary_batch", None)
                            if callable(secondary_batch_fn):
                                try:
                                    sec_pairs = pairs[: min(len(pairs), 12)]
                                    sec_scores = list(secondary_batch_fn(sec_pairs))
                                    sec_pos = [float(sc[0]) for sc in sec_scores if len(sc) >= 3]
                                    sec_rneg = [float(sc[1]) for sc in sec_scores if len(sc) >= 3]
                                    if len(sec_pos) >= 3 and len(sec_rneg) >= 3:
                                        s_band = fit_conformal_band(
                                            sec_pos,
                                            sec_rneg,
                                            alpha=eff_alpha,
                                            bounded_unit=True,
                                        )
                                        tau_sec = round(s_band.tau_accept, 4)
                                        out["tau_rerank_secondary"] = tau_sec
                                        for fn_align in (self.rerank_batch_fn, self.rerank_fn, self.rerank_entailment_fn):
                                            align_setter = getattr(fn_align, "set_secondary_alignment", None)
                                            if callable(align_setter):
                                                align_setter(tau_rr, tau_sec)
                                                break
                                except Exception as sec_exc:
                                    logger.debug("[RETRIEVER] Secondary cascade threshold calibration skipped: %s", sec_exc)
            except Exception as exc:
                logger.debug("[RETRIEVER] Reranker conformal auto-calibration skipped: %s", exc)

        if out:
            self._conformal_alpha = eff_alpha
            _CONFORMAL_CALIBRATION_CACHE[cache_key] = dict(out)
            _MODEL_CONFORMAL_PROFILE_CACHE[model_key] = dict(out)
            _register_callable_eviction(self.embed_fn)
            _register_callable_eviction(self.rerank_fn)
            _register_callable_eviction(self.rerank_batch_fn)
        return out

    def _finalize_term_from_pool(
        self,
        prep: _PreparedTermQuery,
        pool: List[Dict[str, Any]],
        rerank_scores: Optional[Sequence[float]] = None,
    ) -> TermRetrievalResult:
        """Finalize top-k CandidateMatch list from either reranker scores or Noisy-OR hybrid fusion."""
        if rerank_scores is not None and pool:
            mode_tag = "formal_reranked" if prep.source_mode == "formal_syntax" else "neural_reranked"
            eff_rerank_floor = (
                self._conformal_threshold
                if self._conformal_threshold is not None
                else self.ood_rerank_threshold
            )
            gray_band_enabled = (
                prep.source_mode == "slm_compiled"
                and bool(getattr(self, "_entailment_adjudicator_available", False))
            )
            eff_rerank_low = self.effective_rerank_low_threshold() if gray_band_enabled else eff_rerank_floor
            reranked_pairs: List[Tuple[bool, CandidateMatch]] = []
            gray_reranked_pairs: List[Tuple[bool, CandidateMatch]] = []
            best_rr_fail: Optional[Tuple[float, str]] = None
            for row, r_raw in zip(pool, rerank_scores):
                r_sc = float(r_raw)
                d_sc = float(row["raw_dense"])
                l_cov = float(row["lex_cov"])
                t_feas = bool(row.get("type_feasible", True))
                if r_sc < eff_rerank_floor:
                    if best_rr_fail is None or r_sc > best_rr_fail[0]:
                        best_rr_fail = (r_sc, row["mid"])
                    if gray_band_enabled and r_sc >= eff_rerank_low:
                        idx = row["idx"]
                        gray_reranked_pairs.append(
                            (
                                t_feas,
                                CandidateMatch(
                                    morphism=self._morphisms[idx],
                                    morphism_id=row["mid"],
                                    module=row["mod"],
                                    score=r_sc,
                                    match_mode=mode_tag,
                                    dense_score=d_sc,
                                    bm25_score=float(row["bm25"]),
                                    lex_coverage=l_cov,
                                    rerank_score=r_sc,
                                ),
                            )
                        )
                    continue
                idx = row["idx"]
                reranked_pairs.append(
                    (
                        t_feas,
                        CandidateMatch(
                            morphism=self._morphisms[idx],
                            morphism_id=row["mid"],
                            module=row["mod"],
                            score=r_sc,
                            match_mode=mode_tag,
                            dense_score=d_sc,
                            bm25_score=float(row["bm25"]),
                            lex_coverage=l_cov,
                            rerank_score=r_sc,
                        ),
                    )
                )
            used_gray = False
            if not reranked_pairs and gray_reranked_pairs:
                reranked_pairs = gray_reranked_pairs
                used_gray = True
            if not reranked_pairs:
                b_rr, b_mid = best_rr_fail if best_rr_fail is not None else (0.0, "")
                return TermRetrievalResult(
                    candidates=[],
                    ood_rejected=True,
                    ood_reason=f"top rerank={b_rr:.3f} < {eff_rerank_floor:.2f} ({b_mid})",
                    h0_threshold=eff_rerank_floor,
                )
            if prep.is_entry_term and any(pair[0] for pair in reranked_pairs):
                reranked_pairs = [pair for pair in reranked_pairs if pair[0]]
            reranked_pairs.sort(key=lambda pair: (-int(pair[0]), -pair[1].score, pair[1].morphism_id))
            if prep.top_k is not None:
                eff_k = max(1, int(prep.top_k))
            elif str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower() == "auto":
                eff_k = max(
                    1,
                    adaptive_retrieval_top_k(
                        [pair[1].score for pair in reranked_pairs],
                        eff_rerank_low if used_gray else eff_rerank_floor,
                        universe_size=len(self._morphisms),
                        temperature=self.effective_temperature(use_rerank=True),
                        alpha=self._effective_alpha(),
                    ),
                )
            else:
                eff_k = 8
            return TermRetrievalResult(
                candidates=[pair[1] for pair in reranked_pairs[:eff_k]],
                ood_rejected=False,
                h0_threshold=eff_rerank_low if used_gray else eff_rerank_floor,
            )

        eff_dense_floor = (
            self._conformal_dense_threshold
            if self._conformal_dense_threshold is not None
            else self.ood_dense_threshold
        )
        hybrid_tag = "formal_hybrid" if prep.source_mode == "formal_syntax" else "neural_hybrid"
        scored_rows: List[Tuple[bool, float, float, Dict[str, Any]]] = []
        for row in pool:
            s_d = max(0.0, min(1.0, float(row["raw_dense"])))
            lex_cov = float(row["lex_cov"])
            s_h = s_d + self.bm25_weight * lex_cov * (1.0 - s_d)
            eff_score = max(s_h, eff_dense_floor) if row["lex_override"] else s_h
            scored_rows.append(
                (bool(row.get("type_feasible", True)), eff_score, float(row["rrf"]), row)
            )

        if prep.is_entry_term and any(item[0] for item in scored_rows):
            scored_rows = [item for item in scored_rows if item[0]]
        scored_rows.sort(key=lambda item: (-int(item[0]), -item[1], -item[2], item[3]["mid"]))
        if prep.top_k is not None:
            eff_k = int(prep.top_k)
        elif str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower() == "auto":
            eff_k = adaptive_retrieval_top_k(
                [item[1] for item in scored_rows],
                eff_dense_floor,
                universe_size=len(self._morphisms),
                temperature=self.effective_temperature(use_rerank=False),
                alpha=self._effective_alpha(),
            )
        else:
            eff_k = 8
        hybrid_matches = [
            CandidateMatch(
                morphism=self._morphisms[row["idx"]],
                morphism_id=row["mid"],
                module=row["mod"],
                score=float(eff_score),
                match_mode=hybrid_tag,
                dense_score=float(row["raw_dense"]),
                bm25_score=float(row["bm25"]),
                lex_coverage=float(row["lex_cov"]),
                rerank_score=None,
            )
            for _, eff_score, _, row in scored_rows[:eff_k]
        ]
        return TermRetrievalResult(
            candidates=hybrid_matches,
            ood_rejected=False,
            h0_threshold=eff_dense_floor,
        )

    def _run_reranker_single(self, query: str, docs: List[str]) -> Optional[List[float]]:
        if self.rerank_fn is not None:
            return list(self.rerank_fn(query, docs))
        if self.rerank_batch_fn is not None:
            res = list(self.rerank_batch_fn([(query, docs)]))
            return list(res[0]) if res else []
        return None

    def _run_reranker_entailment(self, query: str, docs: List[str]) -> Optional[List[float]]:
        if self.rerank_entailment_fn is not None:
            return list(self.rerank_entailment_fn(query, docs))
        return self._run_reranker_single(query, docs)

    def retrieve_term_with_diagnostics(
        self,
        term: IntentTerm,
        source_mode: str,
        top_k: Optional[int] = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
        strict_module: Optional[str] = None,
        requires_asset_slot: bool = False,
        asset_paths: Optional[Sequence[str]] = None,
        is_entry_term: bool = False,
        initial_env_carriers: Optional[Sequence[str]] = None,
    ) -> TermRetrievalResult:
        """Retrieve candidates for a single call term, returning explicit H_0 OOD rejection status."""
        prep, imm = self._prepare_term_query(
            term,
            source_mode,
            top_k,
            allowed_modules=allowed_modules,
            strict_module=strict_module,
            requires_asset_slot=requires_asset_slot,
            asset_paths=asset_paths,
            is_entry_term=is_entry_term,
            initial_env_carriers=initial_env_carriers,
        )
        if imm is not None or prep is None:
            return imm if imm is not None else TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=0.0)

        doc_index = self._ensure_doc_index()
        if doc_index is None or len(doc_index) != len(self._morphisms):
            return TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=0.0)

        q_vecs = self._invoke_embed([prep.query], mode="query")
        if not q_vecs:
            return TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=0.0)
        dense_scores = doc_index.score_query(q_vecs[0])

        pool, early = self._build_pool_from_dense_scores(prep, dense_scores)
        if early is not None or pool is None:
            return early if early is not None else TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=self.ood_dense_threshold)

        r_scores: Optional[List[float]] = None
        if pool and (self.rerank_fn is not None or self.rerank_batch_fn is not None):
            pool_docs = [self._docs[r["idx"]] for r in pool]
            r_scores = self._run_reranker_single(prep.query, pool_docs)
        return self._finalize_term_from_pool(prep, pool, r_scores)

    def retrieve_for_term(
        self,
        term: IntentTerm,
        source_mode: str,
        top_k: Optional[int] = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
        strict_module: Optional[str] = None,
        requires_asset_slot: bool = False,
        asset_paths: Optional[Sequence[str]] = None,
    ) -> List[CandidateMatch]:
        return self.retrieve_term_with_diagnostics(
            term,
            source_mode,
            top_k=top_k,
            allowed_modules=allowed_modules,
            strict_module=strict_module,
            requires_asset_slot=requires_asset_slot,
            asset_paths=asset_paths,
        ).candidates

    def retrieve_program_with_diagnostics(
        self,
        program: ProgramTerm,
        top_k: Optional[int] = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
        strict_modules_by_term: Optional[Dict[str, str]] = None,
        initial_env_carriers: Optional[Sequence[str]] = None,
        unit_prereq_carriers: Optional[Sequence[str]] = None,
    ) -> ProgramRetrievalResult:
        """
        Retrieve candidates for every call term in `program` in batched vector and
        batched reranker passes, tracking OOD rejections and H_0 thresholds.
        """
        strict_map = strict_modules_by_term or {}
        grounded_assets = program.grounded_assets()
        is_slm = program.source_mode == "slm_compiled"
        env_carriers: Tuple[str, ...] = (
            tuple(str(c).strip() for c in initial_env_carriers if str(c).strip())
            if initial_env_carriers is not None
            else tuple(
                str(v).strip()
                for v in (getattr(program, "initial_context", None) or {}).values()
                if str(v).strip()
            )
        )
        cands_by_term: Dict[str, List[CandidateMatch]] = {}
        ood_terms: Dict[str, str] = {}
        missing_terms: List[str] = []
        h0_thresholds: Dict[str, float] = {}

        pending_preps: List[_PreparedTermQuery] = []
        call_idx = 0
        for term in program.flatten_terms():
            if term.kind != "call":
                continue
            non_asset_inps = [inp for inp in term.inputs if inp not in grounded_assets]
            is_entry = call_idx == 0 and len(non_asset_inps) == 0
            call_idx += 1
            term_asset_paths: List[str] = []
            if is_slm:
                for inp in term.inputs:
                    if inp in grounded_assets and grounded_assets[inp] is not None:
                        val_s = str(grounded_assets[inp]).strip()
                        if val_s and val_s not in term_asset_paths:
                            term_asset_paths.append(val_s)
                for pv in term.params.values():
                    if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None:
                        val_s = str(pv.value).strip()
                        if val_s and val_s not in term_asset_paths:
                            term_asset_paths.append(val_s)
            has_asset = bool(term_asset_paths)
            prep, imm = self._prepare_term_query(
                term,
                program.source_mode,
                top_k,
                allowed_modules=allowed_modules,
                strict_module=strict_map.get(term.id),
                requires_asset_slot=has_asset,
                asset_paths=term_asset_paths,
                is_entry_term=is_entry,
                initial_env_carriers=env_carriers,
                unit_prereq_carriers=unit_prereq_carriers,
                context_text=str(getattr(program, "raw_prompt", "") or ""),
            )
            if imm is not None:
                cands_by_term[term.id] = imm.candidates
                h0_thresholds[term.id] = imm.h0_threshold
                if imm.ood_rejected:
                    ood_terms[term.id] = f"{term.id} ({term.intent!r}: {imm.ood_reason or 'below H_0 threshold'})"
                elif not imm.candidates:
                    missing_terms.append(f"{term.id} ({term.intent!r})")
            elif prep is not None:
                pending_preps.append(prep)

        if pending_preps:
            doc_index = self._ensure_doc_index()
            if doc_index is None or len(doc_index) != len(self._morphisms):
                for prep in pending_preps:
                    cands_by_term[prep.term.id] = []
                    h0_thresholds[prep.term.id] = 0.0
                    missing_terms.append(f"{prep.term.id} ({prep.term.intent!r})")
            else:
                unique_queries = list(dict.fromkeys(p.query for p in pending_preps))
                q_vecs = self._invoke_embed(unique_queries, mode="query")
                if len(q_vecs) != len(unique_queries):
                    for prep in pending_preps:
                        cands_by_term[prep.term.id] = []
                        h0_thresholds[prep.term.id] = 0.0
                        missing_terms.append(f"{prep.term.id} ({prep.term.intent!r})")
                else:
                    sim_rows = doc_index.score_queries_batch(q_vecs)
                    scores_by_query = dict(zip(unique_queries, sim_rows))

                    var_to_carriers: Dict[str, Set[str]] = {}
                    for k_ctx, v_ctx in (getattr(program, "initial_context", None) or {}).items():
                        v_s = str(v_ctx or "").strip()
                        if v_s and v_s.lower() not in TOP_CARRIERS and not parse_carrier(v_s).is_var:
                            var_to_carriers.setdefault(str(k_ctx).strip(), set()).add(v_s)

                    rerank_tasks: List[Tuple[_PreparedTermQuery, List[Dict[str, Any]]]] = []
                    prep_by_tid: Dict[str, _PreparedTermQuery] = {p.term.id: p for p in pending_preps}
                    for prep in pending_preps:
                        live_in: Set[str] = set()
                        for inp in prep.term.inputs:
                            live_in.update(var_to_carriers.get(inp, ()))
                        if not prep.term.inputs and prep.initial_env_carriers:
                            live_in.update(
                                ec for ec in prep.initial_env_carriers
                                if ec.lower() not in TOP_CARRIERS and not parse_carrier(ec).is_var
                            )
                        pool, early = self._build_pool_from_dense_scores(
                            prep,
                            scores_by_query[prep.query],
                            live_in_carriers=live_in or None,
                        )
                        if early is not None or pool is None:
                            t_res = (
                                early
                                if early is not None
                                else TermRetrievalResult(candidates=[], ood_rejected=False, h0_threshold=self.ood_dense_threshold)
                            )
                            cands_by_term[prep.term.id] = t_res.candidates
                            h0_thresholds[prep.term.id] = t_res.h0_threshold
                            if t_res.ood_rejected:
                                ood_terms[prep.term.id] = (
                                    f"{prep.term.id} ({prep.term.intent!r}: {t_res.ood_reason or 'below H_0 threshold'})"
                                )
                            elif not t_res.candidates:
                                missing_terms.append(f"{prep.term.id} ({prep.term.intent!r})")
                        else:
                            rerank_tasks.append((prep, pool))
                            top_out_cars: Set[str] = set()
                            for row_p in pool[:2]:
                                m_p = self._morphisms[row_p["idx"]]
                                raw_cod_p = get_attr(m_p, "codomain", {}) or {}
                                cod_vals_p = list(raw_cod_p.values()) if isinstance(raw_cod_p, dict) else []
                                if len(cod_vals_p) >= 2 and len(cod_vals_p) == len(prep.term.outputs):
                                    for out_v, cv_p in zip(prep.term.outputs, cod_vals_p):
                                        c_v = str(get_attr(cv_p, "carrier", None) or "").strip()
                                        if c_v and c_v.lower() not in TOP_CARRIERS and not parse_carrier(c_v).is_var:
                                            if str(out_v).strip():
                                                var_to_carriers.setdefault(str(out_v).strip(), set()).add(c_v)
                                            top_out_cars.add(c_v)
                                else:
                                    p_out = get_attr(m_p, "primary_output", None)
                                    if p_out is None and cod_vals_p and isinstance(raw_cod_p, dict):
                                        p_key = get_attr(m_p, "primary_codomain_slot", None)
                                        p_out = raw_cod_p.get(p_key) if (p_key and p_key in raw_cod_p) else cod_vals_p[0]
                                    p_car = str(get_attr(p_out, "carrier", None) or "").strip() if p_out is not None else ""
                                    if p_car and p_car.lower() not in TOP_CARRIERS and not parse_carrier(p_car).is_var:
                                        top_out_cars.add(p_car)
                            if top_out_cars:
                                if prep.term.id:
                                    var_to_carriers.setdefault(prep.term.id, set()).update(top_out_cars)
                                if not (len(prep.term.outputs) >= 2):
                                    for out_v in prep.term.outputs:
                                        if str(out_v).strip():
                                            var_to_carriers.setdefault(str(out_v).strip(), set()).update(top_out_cars)

                    if rerank_tasks:
                        batch_scores: Optional[List[List[float]]] = None
                        if self.rerank_batch_fn is not None:
                            batch_items = [
                                (prep.query, [self._docs[r["idx"]] for r in pool])
                                for prep, pool in rerank_tasks
                            ]
                            batch_scores = list(self.rerank_batch_fn(batch_items))
                        elif self.rerank_fn is not None:
                            batch_scores = [
                                list(self.rerank_fn(prep.query, [self._docs[r["idx"]] for r in pool]))
                                for prep, pool in rerank_tasks
                            ]

                        for task_i, (prep, pool) in enumerate(rerank_tasks):
                            r_sc = (
                                batch_scores[task_i]
                                if (batch_scores is not None and task_i < len(batch_scores))
                                else None
                            )
                            t_res = self._finalize_term_from_pool(prep, pool, r_sc)
                            cands_by_term[prep.term.id] = t_res.candidates
                            h0_thresholds[prep.term.id] = t_res.h0_threshold
                            if t_res.ood_rejected:
                                ood_terms[prep.term.id] = (
                                    f"{prep.term.id} ({prep.term.intent!r}: {t_res.ood_reason or 'below H_0 threshold'})"
                                )
                            elif not t_res.candidates:
                                missing_terms.append(f"{prep.term.id} ({prep.term.intent!r})")

                    if program.source_mode != "formal_syntax" and not ood_terms and not missing_terms:
                        cands_by_term = self._bidirectional_type_rescue(
                            program,
                            cands_by_term,
                            prep_by_tid,
                            scores_by_query,
                            doc_index,
                        )

        if program.source_mode != "formal_syntax" and not ood_terms and not missing_terms:
            cands_by_term = self._joint_dag_type_consistent_rerank(program, cands_by_term)

        return ProgramRetrievalResult(
            candidates_by_term=cands_by_term,
            ood_terms=ood_terms,
            missing_terms=missing_terms,
            h0_thresholds=h0_thresholds,
        )

    @staticmethod
    def _build_program_call_edges(
        flat_terms: Sequence[IntentTerm],
    ) -> Tuple[List[str], Dict[str, List[str]], Dict[str, List[str]]]:
        """Build topological producer->consumer DAG adjacency lists over call terms."""
        var_producer: Dict[str, str] = {}
        term_ids = [t.id for t in flat_terms]
        in_edges: Dict[str, List[str]] = {tid: [] for tid in term_ids}
        out_edges: Dict[str, List[str]] = {tid: [] for tid in term_ids}
        for t in flat_terms:
            for inp in (t.inputs or ()):
                u_tid = var_producer.get(str(inp).strip())
                if u_tid and u_tid != t.id and u_tid not in in_edges[t.id]:
                    in_edges[t.id].append(u_tid)
                    out_edges[u_tid].append(t.id)
            if t.id:
                var_producer[t.id] = t.id
            for ov in (t.outputs or ()):
                ov_s = str(ov).strip()
                if ov_s:
                    var_producer[ov_s] = t.id
        return term_ids, in_edges, out_edges

    @staticmethod
    def _extract_term_required_data_carriers(
        cands: Sequence[CandidateMatch],
        *,
        max_cands: int = 4,
    ) -> Set[str]:
        """Compute concrete required non-default data input carriers demanded by top candidates."""
        demand: Set[str] = set()
        for cand in cands[:max_cands]:
            raw_dom = get_attr(cand.morphism, "domain", {}) or {}
            if not isinstance(raw_dom, dict) or not raw_dom:
                return set()
            req_cars: List[str] = []
            for sv in raw_dom.values():
                if not bool(get_attr(sv, "required", True)):
                    continue
                if derive_value_class(sv) != "data":
                    continue
                if get_attr(sv, "default_value", None) is not None:
                    continue
                dc = str(get_attr(sv, "carrier", None) or "any").strip() or "any"
                d_ct = parse_carrier(dc)
                if d_ct.is_var or d_ct.head.lower() in TOP_CARRIERS:
                    return set()
                req_cars.append(dc)
            if not req_cars:
                return set()
            demand.update(req_cars)
        return demand

    @staticmethod
    def _extract_term_produced_carriers(
        cands: Sequence[CandidateMatch],
        *,
        max_cands: int = 4,
    ) -> Set[str]:
        """Compute concrete codomain carriers produced by top candidates."""
        produced: Set[str] = set()
        for cand in cands[:max_cands]:
            raw_cod = get_attr(cand.morphism, "codomain", {}) or {}
            if not isinstance(raw_cod, dict) or not raw_cod:
                continue
            for cv in raw_cod.values():
                cc = str(get_attr(cv, "carrier", None) or "any").strip() or "any"
                c_ct = parse_carrier(cc)
                if c_ct.is_var or c_ct.head.lower() in TOP_CARRIERS:
                    return set()
                produced.add(cc)
        return produced

    def _morphism_codomain_reaches(self, morph: Any, target_carriers: Set[str]) -> bool:
        """Return True iff some codomain carrier of `morph` reaches some `tc in target_carriers`."""
        raw_cod = get_attr(morph, "codomain", {}) or {}
        if not isinstance(raw_cod, dict) or not raw_cod:
            return False
        target_heads = {parse_carrier(tc).head.lower() for tc in target_carriers if tc}
        for cv in raw_cod.values():
            cc = str(get_attr(cv, "carrier", None) or "any").strip() or "any"
            c_ct = parse_carrier(cc)
            if c_ct.is_var or c_ct.head.lower() in TOP_CARRIERS:
                return True
            ch = c_ct.head.lower()
            if ch in target_heads:
                return True
            reach = self._coercible_carrier_edges.get(ch, ())
            if reach and (set(reach) & target_heads):
                return True
            if self.lattice is not None and any(self.lattice.is_subtype(cc, tc) for tc in target_carriers):
                return True
        return False

    def _rescue_constrained_candidates(
        self,
        prep: _PreparedTermQuery,
        dense_scores: Sequence[float],
        doc_index: Any,
        *,
        required_codomain_carriers: Optional[Set[str]] = None,
        live_in_carriers: Optional[Set[str]] = None,
        allow_unbiased_asset_query: bool = False,
    ) -> List[CandidateMatch]:
        """
        Type-directed candidate rescue strictly obeying module scope, asset-path format
        constraints, and the exact calibrated H_0 dense/reranker thresholds.
        """
        eff_query = prep.query
        eff_dense_scores = dense_scores
        eff_q_tokens = prep.unique_q_tokens
        eff_total_idf = prep.total_q_idf
        if allow_unbiased_asset_query and prep.use_format_filter:
            neutral_q = prep.term.intent.strip()
            if neutral_q and neutral_q != prep.query:
                q_alt = self._invoke_embed([neutral_q], mode="query")
                if q_alt and len(q_alt) == 1:
                    alt_rows = doc_index.score_queries_batch(q_alt)
                    if alt_rows and len(alt_rows) == 1:
                        eff_query = neutral_q
                        eff_dense_scores = alt_rows[0]
                        eff_q_tokens = list(dict.fromkeys(_tokenize_bm25(neutral_q)))
                        eff_total_idf = sum(self._idf.get(tok, self._oov_idf) for tok in eff_q_tokens)

        eff_dense_floor = (
            self._conformal_dense_threshold
            if self._conformal_dense_threshold is not None
            else self.ood_dense_threshold
        )
        w_cov = self.bm25_weight * self.ood_lex_override_coverage
        lex_dense_floor = (
            float(self._conformal_dense_pool_floor)
            if self._conformal_dense_pool_floor is not None
            else (
                round(max(0.0, (eff_dense_floor - w_cov) / (1.0 - w_cov)), 4)
                if w_cov < 1.0
                else 0.0
            )
        )
        fix_prompt = prep.context_text or eff_query
        constrained_indices: List[int] = []
        for idx, (morph, mod) in enumerate(zip(self._morphisms, self._morphism_modules)):
            if not self._module_permitted(mod, prep.strict_l, prep.allowed_l):
                continue
            if not _allows_synthetic_fixture(morph, fix_prompt):
                continue
            if required_codomain_carriers and not self._morphism_codomain_reaches(morph, required_codomain_carriers):
                continue
            if not self._is_morphism_type_feasible(morph, prep, live_in_carriers=live_in_carriers):
                continue
            constrained_indices.append(idx)

        if not constrained_indices:
            return []

        bm25_map = self._score_bm25_batch(eff_q_tokens, eff_total_idf, constrained_indices)
        rows: List[Dict[str, Any]] = []
        for idx in constrained_indices:
            mod = self._morphism_modules[idx]
            raw_dense = float(eff_dense_scores[idx])
            bonus = (
                self.module_hint_bonus
                if (self.module_hint_bonus > 0.0 and prep.hint_mod and mod.lower() == prep.hint_mod)
                else 0.0
            )
            bm25_sc, lex_cov, matched_cnt = bm25_map.get(idx, (0.0, 0.0, 0))
            rows.append(
                {
                    "idx": idx,
                    "mid": self._morphism_ids[idx],
                    "mod": mod,
                    "raw_dense": raw_dense,
                    "rank_dense": raw_dense + bonus,
                    "bm25": bm25_sc,
                    "lex_cov": lex_cov,
                    "matched_cnt": matched_cnt,
                }
            )
        dense_order = sorted(rows, key=lambda r: (-r["rank_dense"], r["mid"]))
        dense_ranks = {r["idx"]: rank for rank, r in enumerate(dense_order, start=1)}
        bm25_pos = [r for r in rows if r["bm25"] > 0.0]
        bm25_order = sorted(bm25_pos, key=lambda r: (-r["bm25"], -r["rank_dense"], r["mid"]))
        bm25_ranks = {r["idx"]: rank for rank, r in enumerate(bm25_order, start=1)}

        w_dense = self._effective_rrf_dense_weight()
        n_q_toks = len(eff_q_tokens)
        passing: List[Dict[str, Any]] = []
        for r in rows:
            d_sim = float(r["raw_dense"])
            lex_cov = float(r["lex_cov"])
            matched_cnt = int(r["matched_cnt"])
            multi_tok_ok = matched_cnt >= 2 or (n_q_toks == 1 and matched_cnt >= 1)
            passes_dense = d_sim >= eff_dense_floor
            passes_lex_override = (
                d_sim >= lex_dense_floor
                and lex_cov >= self.ood_lex_override_coverage
                and multi_tok_ok
            )
            if passes_dense or passes_lex_override:
                rrf = w_dense / (self.rrf_k + dense_ranks[r["idx"]])
                if r["idx"] in bm25_ranks:
                    rrf += 1.0 / (self.rrf_k + bm25_ranks[r["idx"]])
                r["rrf"] = rrf
                r["lex_override"] = passes_lex_override and not passes_dense
                r["type_feasible"] = True
                passing.append(r)

        if not passing:
            return []
        passing.sort(key=lambda r: (-r["rrf"], -r["rank_dense"], r["mid"]))
        dyn_pool = max(8, int(math.ceil(2.0 * math.log2(max(4, len(self._morphisms))))))
        top_pool = passing[: max(int(prep.top_k), 8) if prep.top_k is not None else dyn_pool]

        r_scores: Optional[List[float]] = None
        if self.rerank_batch_fn is not None:
            docs = [self._docs[r["idx"]] for r in top_pool]
            res_b = list(self.rerank_batch_fn([(eff_query, docs)]))
            if res_b and len(res_b[0]) == len(top_pool):
                r_scores = [float(x) for x in res_b[0]]
        elif self.rerank_fn is not None:
            docs = [self._docs[r["idx"]] for r in top_pool]
            res_s = list(self.rerank_fn(eff_query, docs))
            if len(res_s) == len(top_pool):
                r_scores = [float(x) for x in res_s]

        final_res = self._finalize_term_from_pool(prep, top_pool, r_scores)
        return [] if final_res.ood_rejected else final_res.candidates

    def _bidirectional_type_rescue(
        self,
        program: ProgramTerm,
        cands_by_term: Dict[str, List[CandidateMatch]],
        prep_by_tid: Dict[str, _PreparedTermQuery],
        scores_by_query: Dict[str, Sequence[float]],
        doc_index: Any,
    ) -> Dict[str, List[CandidateMatch]]:
        """
        Bidirectional synthesis (=>) and demand checking (<=) pass:
          1. Reverse topological pass: rescue H_0-valid producer candidates reaching demanded consumer carriers.
          2. Forward topological pass: rescue H_0-valid consumer candidates feasible for reranked producer outputs.
        """
        flat_terms = [t for t in program.flatten_terms() if t.kind == "call" and cands_by_term.get(t.id)]
        if len(flat_terms) < 2:
            return cands_by_term
        term_ids, in_edges, out_edges = self._build_program_call_edges(flat_terms)
        if not any(out_edges.values()):
            return cands_by_term

        updated = dict(cands_by_term)

        # 1. Backward demand pass (reverse topological order)
        for u_tid in reversed(term_ids):
            consumers = out_edges.get(u_tid) or []
            if not consumers or u_tid not in prep_by_tid:
                continue
            demand_cars: Set[str] = set()
            for v_tid in consumers:
                demand_cars.update(self._extract_term_required_data_carriers(updated.get(v_tid) or ()))
            if not demand_cars:
                continue
            cur_u = updated.get(u_tid) or []
            if any(self._morphism_codomain_reaches(c.morphism, demand_cars) for c in cur_u):
                continue
            prep_u = prep_by_tid[u_tid]
            if prep_u.query not in scores_by_query:
                continue
            upstream_cars: Set[str] = set()
            for p_tid in in_edges.get(u_tid) or ():
                upstream_cars.update(self._extract_term_produced_carriers(updated.get(p_tid) or ()))
            rescued = self._rescue_constrained_candidates(
                prep_u,
                scores_by_query[prep_u.query],
                doc_index,
                required_codomain_carriers=demand_cars,
                live_in_carriers=upstream_cars or None,
                allow_unbiased_asset_query=True,
            )
            if rescued:
                merged: List[CandidateMatch] = list(cur_u)
                seen_mids = {c.morphism_id for c in merged}
                for rc in rescued:
                    if rc.morphism_id not in seen_mids:
                        merged.append(rc)
                        seen_mids.add(rc.morphism_id)
                updated[u_tid] = merged

        # 2. Forward narrowing rescue (topological order)
        for v_tid in term_ids:
            producers = in_edges.get(v_tid) or []
            if not producers or v_tid not in prep_by_tid:
                continue
            prod_cars: Set[str] = set()
            for u_tid in producers:
                prod_cars.update(self._extract_term_produced_carriers(updated.get(u_tid) or ()))
            if not prod_cars:
                continue
            prep_v = prep_by_tid[v_tid]
            cur_v = updated.get(v_tid) or []
            if any(self._is_morphism_type_feasible(c.morphism, prep_v, live_in_carriers=prod_cars) for c in cur_v):
                continue
            if prep_v.query not in scores_by_query:
                continue
            rescued_v = self._rescue_constrained_candidates(
                prep_v,
                scores_by_query[prep_v.query],
                doc_index,
                live_in_carriers=prod_cars,
            )
            if rescued_v:
                merged_v: List[CandidateMatch] = list(cur_v)
                seen_mids_v = {c.morphism_id for c in merged_v}
                for rc in rescued_v:
                    if rc.morphism_id not in seen_mids_v:
                        merged_v.append(rc)
                        seen_mids_v.add(rc.morphism_id)
                updated[v_tid] = merged_v

        return updated

    def _joint_dag_type_consistent_rerank(
        self,
        program: ProgramTerm,
        cands_by_term: Dict[str, List[CandidateMatch]],
    ) -> Dict[str, List[CandidateMatch]]:
        """
        Global Min-Sum / Viterbi message passing over candidate assignments along program DAG edges.
        Reorders candidates by exact marginal joint negative log-likelihood subject to
        binary categorical compatibility Hom_C(cod(m_u), dom(m_v)), without altering calibrated H_0 scores.
        """
        flat_terms = [t for t in program.flatten_terms() if t.kind == "call" and cands_by_term.get(t.id)]
        if len(flat_terms) < 2:
            return cands_by_term

        term_ids, in_edges, out_edges = self._build_program_call_edges(flat_terms)

        if not any(out_edges.values()):
            return cands_by_term

        def _edge_compatible(m_u: Any, m_v: Any) -> bool:
            raw_dom = get_attr(m_v, "domain", {}) or {}
            if not isinstance(raw_dom, dict) or not raw_dom:
                return False
            has_data_slot = False
            req_data_cars: List[str] = []
            for sv in raw_dom.values():
                if derive_value_class(sv) != "data":
                    continue
                has_data_slot = True
                if not bool(get_attr(sv, "required", True)):
                    continue
                if get_attr(sv, "default_value", None) is not None:
                    continue
                dc = str(get_attr(sv, "carrier", None) or "any").strip() or "any"
                d_ct = parse_carrier(dc)
                if d_ct.is_var or d_ct.head.lower() in TOP_CARRIERS:
                    continue
                req_data_cars.append(dc)
            if not has_data_slot:
                return False
            if not req_data_cars:
                return True
            raw_cod = get_attr(m_u, "codomain", {}) or {}
            if not isinstance(raw_cod, dict) or not raw_cod:
                return False
            cod_cars: List[str] = []
            for cv in raw_cod.values():
                cc = str(get_attr(cv, "carrier", None) or "any").strip() or "any"
                c_ct = parse_carrier(cc)
                if c_ct.is_var or c_ct.head.lower() in TOP_CARRIERS:
                    return True
                cod_cars.append(cc)
            reach_heads: Set[str] = set()
            for cc in cod_cars:
                ch = parse_carrier(cc).head.lower()
                if ch:
                    reach_heads.add(ch)
                    reach_heads.update(self._coercible_carrier_edges.get(ch, ()))
            for rc in req_data_cars:
                if parse_carrier(rc).head.lower() in reach_heads:
                    return True
                if self.lattice is not None and any(self.lattice.is_subtype(cc, rc) for cc in cod_cars):
                    return True
            return False

        unary_nll: Dict[str, List[float]] = {
            tid: [-math.log(max(1e-6, min(1.0, float(c.score)))) for c in cands_by_term[tid]]
            for tid in term_ids
        }
        inf = float("inf")
        fwd_msg: Dict[Tuple[str, str], List[float]] = {}
        bwd_msg: Dict[Tuple[str, str], List[float]] = {}

        # Forward min-sum pass over topological DAG order
        for u_tid in term_ids:
            u_cands = cands_by_term[u_tid]
            for v_tid in out_edges[u_tid]:
                v_cands = cands_by_term[v_tid]
                msg = [inf] * len(v_cands)
                for j, cv in enumerate(v_cands):
                    best_u = inf
                    for i, cu in enumerate(u_cands):
                        if not _edge_compatible(cu.morphism, cv.morphism):
                            continue
                        val = unary_nll[u_tid][i] + sum(
                            fwd_msg[(p_tid, u_tid)][i]
                            for p_tid in in_edges[u_tid]
                            if (p_tid, u_tid) in fwd_msg
                        )
                        if val < best_u:
                            best_u = val
                    msg[j] = best_u
                fwd_msg[(u_tid, v_tid)] = msg

        # Backward min-sum pass over reverse topological order
        for v_tid in reversed(term_ids):
            v_cands = cands_by_term[v_tid]
            for u_tid in in_edges[v_tid]:
                u_cands = cands_by_term[u_tid]
                msg = [inf] * len(u_cands)
                for i, cu in enumerate(u_cands):
                    best_v = inf
                    for j, cv in enumerate(v_cands):
                        if not _edge_compatible(cu.morphism, cv.morphism):
                            continue
                        val = unary_nll[v_tid][j] + sum(
                            bwd_msg[(v_tid, w_tid)][j]
                            for w_tid in out_edges[v_tid]
                            if (v_tid, w_tid) in bwd_msg
                        )
                        if val < best_v:
                            best_v = val
                    msg[i] = best_v
                bwd_msg[(u_tid, v_tid)] = msg

        updated = dict(cands_by_term)
        for tid in term_ids:
            cands = list(cands_by_term[tid])
            if len(cands) <= 1:
                continue
            scored_idx: List[Tuple[int, float, float, str, CandidateMatch]] = []
            for k, cand in enumerate(cands):
                m_cost = unary_nll[tid][k]
                m_cost += sum(fwd_msg[(u_tid, tid)][k] for u_tid in in_edges[tid] if (u_tid, tid) in fwd_msg)
                m_cost += sum(bwd_msg[(tid, v_tid)][k] for v_tid in out_edges[tid] if (tid, v_tid) in bwd_msg)
                is_finite = math.isfinite(m_cost)
                scored_idx.append(
                    (
                        0 if is_finite else 1,
                        round(m_cost, 9) if is_finite else unary_nll[tid][k],
                        -float(cand.score),
                        cand.morphism_id,
                        cand,
                    )
                )
            scored_idx.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
            updated[tid] = [row[4] for row in scored_idx]
        return updated

    def retrieve_for_program(
        self,
        program: ProgramTerm,
        top_k: Optional[int] = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
        strict_modules_by_term: Optional[Dict[str, str]] = None,
    ) -> Dict[str, List[CandidateMatch]]:
        return self.retrieve_program_with_diagnostics(
            program,
            top_k=top_k,
            allowed_modules=allowed_modules,
            strict_modules_by_term=strict_modules_by_term,
        ).candidates_by_term

    def _rank_pre_retrieve_rows(
        self,
        raw_prompt: str,
        *,
        top_m: int = 10,
        allowed_modules: Optional[Set[str]] = None,
        apply_rerank_ood: bool = True,
    ) -> List[Dict[str, Any]]:
        prompt_s = str(raw_prompt or "").strip()
        if self.embed_fn is None or not self._morphisms or top_m <= 0 or not prompt_s:
            return []

        doc_index = self._ensure_doc_index()
        if doc_index is None or len(doc_index) != len(self._morphisms):
            return []

        queries: List[str] = [prompt_s]
        if len(prompt_s) > 120:
            chunks = [prompt_s]
            for delim in ("\n", ";", ". ", ","):
                next_chunks: List[str] = []
                for ch_s in chunks:
                    next_chunks.extend(ch_s.split(delim))
                chunks = next_chunks
            seen_q: Set[str] = {prompt_s}
            for frag in chunks:
                f_clean = frag.strip()
                if len(f_clean) >= 6 and f_clean not in seen_q:
                    seen_q.add(f_clean)
                    queries.append(f_clean)
                    if len(queries) >= 9:
                        break

        q_vecs = self._invoke_embed(queries, mode="query")
        if not q_vecs:
            return []

        sim_rows = doc_index.score_queries_batch(q_vecs)
        if not sim_rows:
            return []

        n_morphs = len(self._morphisms)
        max_dense = [float(sim_rows[0][i]) for i in range(n_morphs)]
        for row in sim_rows[1:]:
            for i in range(n_morphs):
                v = float(row[i])
                if v > max_dense[i]:
                    max_dense[i] = v

        allowed_l = {str(m).strip().lower() for m in allowed_modules} if allowed_modules is not None else None
        eff_dense_floor = (
            self._conformal_dense_threshold
            if self._conformal_dense_threshold is not None
            else self.ood_dense_threshold
        )
        eff_rerank_floor = (
            self._conformal_threshold
            if self._conformal_threshold is not None
            else self.ood_rerank_threshold
        )
        eff_alpha = float(
            self._conformal_alpha
            if self._conformal_alpha is not None
            else getattr(settings, "conformal_alpha", 0.05)
        )
        base_guard = (
            float(self._conformal_dense_pool_floor)
            if self._conformal_dense_pool_floor is not None
            else round(eff_dense_floor * (1.0 - eff_alpha), 4)
        )
        dense_guard = base_guard if apply_rerank_ood else round(base_guard * (1.0 - eff_alpha), 4)
        unique_q_tokens = list(dict.fromkeys(_tokenize_bm25(prompt_s)))
        total_q_idf = sum(self._idf.get(tok, self._oov_idf) for tok in unique_q_tokens)

        passing: List[Dict[str, Any]] = []
        for idx in range(n_morphs):
            mod_l = str(self._morphism_modules[idx] or "").strip().lower()
            if allowed_l is not None and mod_l not in allowed_l:
                continue
            if not _allows_synthetic_fixture(self._morphisms[idx], prompt_s):
                continue
            d_sc = max_dense[idx]
            bm25_sc, _, _ = self._score_bm25_coverage_and_count(unique_q_tokens, total_q_idf, idx)
            if d_sc < dense_guard and (apply_rerank_ood or bm25_sc <= 0.0):
                continue
            passing.append(
                {
                    "idx": idx,
                    "mid": self._morphism_ids[idx],
                    "mod": self._morphism_modules[idx],
                    "max_dense": d_sc,
                    "bm25": bm25_sc,
                }
            )

        if not passing:
            return []

        dense_order = sorted(passing, key=lambda r: (-r["max_dense"], r["mid"]))
        dense_ranks = {r["idx"]: rank for rank, r in enumerate(dense_order, start=1)}

        bm25_pos = [r for r in passing if r["bm25"] > 0.0]
        bm25_order = sorted(bm25_pos, key=lambda r: (-r["bm25"], -r["max_dense"], r["mid"]))
        bm25_ranks = {r["idx"]: rank for rank, r in enumerate(bm25_order, start=1)}

        for r in passing:
            idx = r["idx"]
            rrf = 1.0 / (self.rrf_k + dense_ranks[idx])
            if idx in bm25_ranks:
                rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])
            r["rrf"] = rrf

        passing.sort(key=lambda r: (-r["rrf"], -r["max_dense"], r["mid"]))
        if self.rerank_batch_fn is not None or self.rerank_fn is not None:
            rr_cand_count = min(len(passing), max(top_m * 2, 24))
            rr_pool = passing[:rr_cand_count]
            rr_docs = [self._docs[r["idx"]] for r in rr_pool]
            try:
                if self.rerank_batch_fn is not None:
                    rr_out = list(self.rerank_batch_fn([(prompt_s, rr_docs)]))
                    rr_scores = list(rr_out[0]) if rr_out else []
                else:
                    rr_scores = list(self.rerank_fn(prompt_s, rr_docs))  # type: ignore[misc]
                if len(rr_scores) == len(rr_pool):
                    for r, sc in zip(rr_pool, rr_scores):
                        r["rerank"] = float(sc)
                    if apply_rerank_ood:
                        rr_pool = [
                            r for r in rr_pool
                            if float(r.get("rerank", 0.0)) >= float(eff_rerank_floor)
                        ]
                        rr_pool.sort(key=lambda r: (-float(r.get("rerank", 0.0)), -r["rrf"], -r["max_dense"], r["mid"]))
                        passing = rr_pool
                    else:
                        rr_pool.sort(key=lambda r: (-float(r.get("rerank", 0.0)), -r["rrf"], -r["max_dense"], r["mid"]))
                        passing = rr_pool + passing[rr_cand_count:]
            except (ValueError, TypeError, RuntimeError) as exc:
                logger.debug("[RETRIEVER] Pre-retrieve reranking skipped: %s", exc)
        return passing[:top_m]

    def pre_retrieve_context(self, raw_prompt: str, top_m: int = 10) -> List[str]:
        """
        Single-query closed-loop pre-retrieval for Stage-1 IntentDecomposer:
        returns compact neutral API signatures (`module::id(dom) -> cod: summary`)
        guarded by an OOD cosine + reranker floor, or [] when out-of-universe / unavailable.
        """
        passing = self._rank_pre_retrieve_rows(raw_prompt, top_m=top_m, apply_rerank_ood=True)
        if not passing:
            return []
        lines: List[str] = []
        for r in passing:
            morph = self._morphisms[r["idx"]]
            mod = str(r["mod"] or "").strip()
            mid = str(r["mid"] or "").strip()

            raw_dom = get_attr(morph, "domain", {}) or {}
            dom_parts: List[str] = []
            if isinstance(raw_dom, dict):
                dom_items = list(raw_dom.items())
                for sk, sv in dom_items[:6]:
                    car = str(get_attr(sv, "carrier", None) or get_attr(sv, "type_name", None) or "Any").strip()
                    dom_parts.append(f"{sk}: {car}")
                if len(dom_items) > 6:
                    dom_parts.append("...")
            dom_sig = ", ".join(dom_parts)

            raw_cod = get_attr(morph, "codomain", {}) or {}
            cod_parts: List[str] = []
            if isinstance(raw_cod, dict):
                for sv in raw_cod.values():
                    car = str(get_attr(sv, "carrier", None) or get_attr(sv, "type_name", None) or "Any").strip()
                    cod_parts.append(car)
            cod_sig = ", ".join(cod_parts) if cod_parts else "Unit"

            raw_desc = str(
                get_attr(morph, "docstring", None) or get_attr(morph, "description", None) or ""
            ).strip()
            short_desc = " ".join(raw_desc.split())[:80]
            sig = f"- {mod}::{mid}({dom_sig}) -> {cod_sig}" if mod else f"- {mid}({dom_sig}) -> {cod_sig}"
            if short_desc:
                lines.append(f"{sig}: {short_desc}")
            else:
                lines.append(sig)
        return lines

    def pre_retrieve_morphisms(
        self,
        raw_prompt: str,
        *,
        top_m: int = 14,
        allowed_modules: Optional[Set[str]] = None,
    ) -> List[Any]:
        """Retrieve top-M diverse MorphismSpec entries for Mode B SLM Universe API Cards."""
        rows = self._rank_pre_retrieve_rows(
            raw_prompt,
            top_m=top_m,
            allowed_modules=allowed_modules,
            apply_rerank_ood=False,
        )
        if rows:
            return [self._morphisms[r["idx"]] for r in rows]
        return self.suggest_for_symbol(raw_prompt, top_k=top_m, allowed_modules=allowed_modules)

    def suggest_for_symbol(
        self,
        symbol_or_query: str,
        *,
        top_k: int = 3,
        allowed_modules: Optional[Set[str]] = None,
    ) -> List[Any]:
        """Suggest closest loaded universe morphisms via lexical BM25 (+ optional dense) without OOD cutoff."""
        q = str(symbol_or_query or "").strip()
        if not q or not self._morphisms or top_k <= 0:
            return []
        allowed_l = {str(m).strip().lower() for m in allowed_modules} if allowed_modules is not None else None
        q_tokens = list(dict.fromkeys(_tokenize_bm25(q.replace(".", " ").replace("_", " "))))
        total_idf = sum(self._idf.get(tok, self._oov_idf) for tok in q_tokens)
        q_vecs = self._invoke_embed([q], mode="query") if self.embed_fn is not None else []
        dense_row: Optional[Sequence[float]] = None
        if q_vecs:
            doc_index = self._ensure_doc_index()
            if doc_index is not None and len(doc_index) == len(self._morphisms):
                sims = doc_index.score_queries_batch(q_vecs)
                if sims:
                    dense_row = sims[0]

        raw_rows: List[Tuple[int, str, float, float, float]] = []
        for idx, mid in enumerate(self._morphism_ids):
            mod_l = str(self._morphism_modules[idx] or "").strip().lower()
            if allowed_l is not None and mod_l not in allowed_l:
                continue
            bm25_sc, cov, _ = self._score_bm25_coverage_and_count(q_tokens, total_idf, idx)
            d_sc = float(dense_row[idx]) if dense_row is not None else 0.0
            if bm25_sc > 0.0 or cov > 0.0 or (dense_row is not None and d_sc > 0.0):
                raw_rows.append((idx, mid, bm25_sc, cov, d_sc))

        if not raw_rows:
            return []

        bm25_sorted = sorted((r for r in raw_rows if r[2] > 0.0), key=lambda r: (-r[2], r[1]))
        cov_sorted = sorted((r for r in raw_rows if r[3] > 0.0), key=lambda r: (-r[3], r[1]))
        bm25_rank = {r[0]: rank + 1 for rank, r in enumerate(bm25_sorted)}
        cov_rank = {r[0]: rank + 1 for rank, r in enumerate(cov_sorted)}
        dense_rank: Dict[int, int] = {}
        if dense_row is not None:
            dense_sorted = sorted(raw_rows, key=lambda r: (-r[4], r[1]))
            dense_rank = {r[0]: rank + 1 for rank, r in enumerate(dense_sorted)}

        scored: List[Tuple[float, float, str, int]] = []
        for idx, mid, _b, _c, d_sc in raw_rows:
            rrf_sc = 0.0
            if idx in bm25_rank:
                rrf_sc += 1.0 / float(self.rrf_k + bm25_rank[idx])
            if idx in cov_rank:
                rrf_sc += 1.0 / float(self.rrf_k + cov_rank[idx])
            if idx in dense_rank:
                rrf_sc += 1.0 / float(self.rrf_k + dense_rank[idx])
            if rrf_sc > 0.0:
                scored.append((rrf_sc, d_sc, mid, idx))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        return [self._morphisms[t[3]] for t in scored[:top_k]]


__all__ = [
    "CandidateMatch",
    "TermRetrievalResult",
    "ProgramRetrievalResult",
    "build_morphism_document",
    "compute_required_slot_coverage",
    "MorphismRetriever",
]
