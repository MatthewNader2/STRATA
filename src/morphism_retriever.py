"""
src/morphism_retriever.py — Calibrated Hybrid Per-Subgoal Morphism Retriever.

Retrieves morphisms strictly via official neutral API signatures and docstrings,
combining vectorized BLAS cosine similarity, pure-Python Okapi BM25 lexical scoring
(RRF + Noisy-OR hybrid fusion), batched cross-encoder reranking, and an explicit H_0
out-of-universe gate.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .config import settings
    from .embedding_cache import DenseVectorIndex
    from .intent_ir import IntentTerm, ProgramTerm
    from .schema import TOP_CARRIERS, derive_value_class, get_attr
    from .type_system import parse_carrier
except (ImportError, ValueError):
    from config import settings
    from embedding_cache import DenseVectorIndex
    from intent_ir import IntentTerm, ProgramTerm
    from schema import TOP_CARRIERS, derive_value_class, get_attr
    from type_system import parse_carrier


def _morphism_has_external_asset_slot(morphism: Any) -> bool:
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return False
    return any(derive_value_class(sv) == "external_asset" for sv in raw_dom.values())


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


def _tokenize_bm25(text: str) -> List[str]:
    """Tokenizer emitting lowercased lexical and camelCase sub-tokens for Okapi BM25."""
    s = str(text or "")
    if not s:
        return []
    tokens: List[str] = []
    cur: List[str] = []

    def _flush_chunk(chunk: str) -> None:
        if not chunk:
            return
        emitted: Set[str] = set()
        candidates = [chunk]
        camel_parts = _split_camel_parts(chunk)
        if len(camel_parts) > 1:
            candidates.extend(camel_parts)
        for cand in candidates:
            low = cand.lower()
            if (len(low) >= 2 or low.isdigit()) and low not in emitted:
                emitted.add(low)
                tokens.append(low)

    for ch in s:
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            _flush_chunk("".join(cur))
            cur.clear()
    if cur:
        _flush_chunk("".join(cur))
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
    top_k: int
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
        self._conformal_alpha: Optional[float] = None
        self.bm25_weight = max(
            0.0,
            min(1.0, float(settings.retrieval_bm25_weight if bm25_weight is None else bm25_weight)),
        )
        self.rrf_k = max(1, int(settings.retrieval_rrf_k if rrf_k is None else rrf_k))
        self._doc_index: Optional[DenseVectorIndex] = None

        self._bm25_k1 = 1.5
        self._bm25_b = 0.75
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
        clone.module_hint_bonus = self.module_hint_bonus
        clone.lattice = self.lattice if lattice is None else lattice
        clone.ood_dense_threshold = self.ood_dense_threshold
        clone.ood_lex_override_coverage = self.ood_lex_override_coverage
        clone.ood_rerank_threshold = self.ood_rerank_threshold
        clone._conformal_threshold = self._conformal_threshold
        clone._conformal_alpha = self._conformal_alpha
        clone.bm25_weight = self.bm25_weight
        clone.rrf_k = self.rrf_k
        clone._bm25_k1 = self._bm25_k1
        clone._bm25_b = self._bm25_b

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
        has_df = bool(self._df)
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
            is_inf = 1 if (n_docs < 20 or (has_df and (self._df.get(tok, 0) / n_docs) <= 0.10) or (not has_df and idf >= 2.30)) else 0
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
        has_df = bool(self._df)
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
            if n_docs < 20 or (has_df and (self._df.get(tok, 0) / n_docs) <= 0.10) or (not has_df and idf >= 2.30):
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
        top_k: int,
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
        if not self._morphisms or top_k <= 0 or term.kind != "call":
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
                return None, TermRetrievalResult(candidates=exact[:top_k], ood_rejected=False, h0_threshold=0.0)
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
            ),
            None,
        )

    def _is_morphism_type_feasible(self, morph: Any, prep: _PreparedTermQuery) -> bool:
        """
        Type-directed categorical feasibility check Hom_C(Gamma, ?):
        - Rejects format-incompatible external_asset slots when compatible assets exist.
        - On root entry terms with no upstream data edges, checks that required data slots
          can be inhabited by initial_env_carriers (Gamma_0).
        Never inflates H_0 OOD scores.
        """
        if prep.source_mode == "formal_syntax":
            return True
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
                    unit_heads = {c.lower() for c in prep.unit_prereq_carriers if c}
                    if not env_cars and not unit_heads:
                        return False
                    env_heads = {parse_carrier(ec).head.lower() for ec in env_cars}
                    has_hm_top = any(parse_carrier(ec).head.lower() in TOP_CARRIERS for ec in env_cars)
                    for rc in req_data_cars:
                        r_ct = parse_carrier(rc)
                        if r_ct.is_var or r_ct.head.lower() in TOP_CARRIERS:
                            continue
                        if has_hm_top or r_ct.head.lower() in env_heads or r_ct.head.lower() in unit_heads:
                            continue
                        if self.lattice is not None and (
                            any(self.lattice.is_subtype(ec, rc) for ec in env_cars)
                            or any(self.lattice.is_subtype(uc, rc) for uc in prep.unit_prereq_carriers)
                        ):
                            continue
                        return False
        return True

    def _build_pool_from_dense_scores(
        self,
        prep: _PreparedTermQuery,
        dense_scores: Sequence[float],
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[TermRetrievalResult]]:
        """Fuse dense scores with BM25 RRF and enforce the calibrated H_0 OOD gate."""
        eff_dense_floor = self.ood_dense_threshold
        lex_dense_floor = max(0.30, eff_dense_floor - 0.08)

        permitted_all: List[int] = []
        asset_ok_by_idx: Set[int] = set()
        for idx, (morph, mod) in enumerate(zip(self._morphisms, self._morphism_modules)):
            if not self._module_permitted(mod, prep.strict_l, prep.allowed_l):
                continue
            permitted_all.append(idx)
            if (
                prep.requires_asset_slot
                and _morphism_has_external_asset_slot(morph)
                and (not prep.use_format_filter or self._morphism_accepts_asset_paths(morph, prep.paths_clean))
            ):
                asset_ok_by_idx.add(idx)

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
            for r in raw_rows:
                idx = r["idx"]
                d_sim = float(r["raw_dense"])
                lex_cov = float(r["lex_cov"])
                matched_cnt = int(r["matched_cnt"])
                multi_tok_ok = matched_cnt >= 2 or (n_q_toks == 1 and lex_cov >= 0.99 and matched_cnt >= 1)
                passes_dense = d_sim >= eff_dense_floor
                passes_lex_override = (
                    d_sim >= lex_dense_floor
                    and lex_cov >= self.ood_lex_override_coverage
                    and multi_tok_ok
                )
                if passes_dense or passes_lex_override:
                    rrf = 1.0 / (self.rrf_k + dense_ranks[idx])
                    if idx in bm25_ranks:
                        rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])
                    r["rrf"] = rrf
                    r["lex_override"] = passes_lex_override and not passes_dense
                    r["type_feasible"] = self._is_morphism_type_feasible(self._morphisms[idx], prep)
                    passing.append(r)
                else:
                    cand_rej = (d_sim, lex_cov, r["mid"])
                    if best_rejected is None or cand_rej[0] > best_rejected[0]:
                        best_rejected = cand_rej

            return passing, best_rejected, len(raw_rows)

        pool_k = max(prep.top_k * 3, 24)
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

    def calibrate_conformal(self, in_dist_scores: Sequence[float], alpha: float = 0.05) -> float:
        """
        Compute finite-sample split-conformal reranker cutoff from held-out in-distribution scores.
        Nonconformity score s_i = 1 - clip(score_i, 0, 1); takes the ceil((n + 1)(1 - alpha)) / n
        empirical quantile q_hat and sets tau_alpha = 1 - q_hat.
        """
        vals = [max(0.0, min(1.0, float(sc))) for sc in in_dist_scores]
        if not vals:
            raise ValueError("in_dist_scores must be non-empty for conformal calibration.")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
        n = len(vals)
        nonconf = sorted(1.0 - v for v in vals)
        rank_idx = min(n, math.ceil((n + 1) * (1.0 - float(alpha)))) - 1
        q_hat = nonconf[max(0, rank_idx)]
        tau = max(0.0, min(1.0, 1.0 - q_hat))
        self._conformal_threshold = tau
        self._conformal_alpha = float(alpha)
        return tau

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
            reranked_pairs: List[Tuple[bool, CandidateMatch]] = []
            best_rr_fail: Optional[Tuple[float, str]] = None
            for row, r_raw in zip(pool, rerank_scores):
                r_sc = float(r_raw)
                d_sc = float(row["raw_dense"])
                l_cov = float(row["lex_cov"])
                t_feas = bool(row.get("type_feasible", True))
                if r_sc < eff_rerank_floor:
                    if best_rr_fail is None or r_sc > best_rr_fail[0]:
                        best_rr_fail = (r_sc, row["mid"])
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
            if not reranked_pairs:
                b_rr, b_mid = best_rr_fail if best_rr_fail is not None else (0.0, "")
                return TermRetrievalResult(
                    candidates=[],
                    ood_rejected=True,
                    ood_reason=f"top rerank={b_rr:.3f} < {eff_rerank_floor:.2f} ({b_mid})",
                    h0_threshold=eff_rerank_floor,
                )
            reranked_pairs.sort(key=lambda pair: (-int(pair[0]), -pair[1].score, pair[1].morphism_id))
            return TermRetrievalResult(
                candidates=[pair[1] for pair in reranked_pairs[: prep.top_k]],
                ood_rejected=False,
                h0_threshold=eff_rerank_floor,
            )

        hybrid_tag = "formal_hybrid" if prep.source_mode == "formal_syntax" else "neural_hybrid"
        scored_rows: List[Tuple[bool, float, float, Dict[str, Any]]] = []
        for row in pool:
            s_d = max(0.0, min(1.0, float(row["raw_dense"])))
            lex_cov = float(row["lex_cov"])
            s_h = s_d + self.bm25_weight * lex_cov * (1.0 - s_d)
            eff_score = max(s_h, self.ood_dense_threshold) if row["lex_override"] else s_h
            scored_rows.append(
                (bool(row.get("type_feasible", True)), eff_score, float(row["rrf"]), row)
            )

        scored_rows.sort(key=lambda item: (-int(item[0]), -item[1], -item[2], item[3]["mid"]))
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
            for _, eff_score, _, row in scored_rows[: prep.top_k]
        ]
        return TermRetrievalResult(
            candidates=hybrid_matches,
            ood_rejected=False,
            h0_threshold=self.ood_dense_threshold,
        )

    def _run_reranker_single(self, query: str, docs: List[str]) -> Optional[List[float]]:
        if self.rerank_fn is not None:
            return list(self.rerank_fn(query, docs))
        if self.rerank_batch_fn is not None:
            res = list(self.rerank_batch_fn([(query, docs)]))
            return list(res[0]) if res else []
        return None

    def retrieve_term_with_diagnostics(
        self,
        term: IntentTerm,
        source_mode: str,
        top_k: int = 8,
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
        top_k: int = 8,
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
        top_k: int = 8,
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

                    rerank_tasks: List[Tuple[_PreparedTermQuery, List[Dict[str, Any]]]] = []
                    for prep in pending_preps:
                        pool, early = self._build_pool_from_dense_scores(prep, scores_by_query[prep.query])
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

        return ProgramRetrievalResult(
            candidates_by_term=cands_by_term,
            ood_terms=ood_terms,
            missing_terms=missing_terms,
            h0_thresholds=h0_thresholds,
        )

    def retrieve_for_program(
        self,
        program: ProgramTerm,
        top_k: int = 8,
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
        dense_guard = max(0.32, self.ood_dense_threshold - 0.06) if apply_rerank_ood else max(0.24, self.ood_dense_threshold - 0.14)
        unique_q_tokens = list(dict.fromkeys(_tokenize_bm25(prompt_s)))
        total_q_idf = sum(self._idf.get(tok, self._oov_idf) for tok in unique_q_tokens)

        passing: List[Dict[str, Any]] = []
        for idx in range(n_morphs):
            mod_l = str(self._morphism_modules[idx] or "").strip().lower()
            if allowed_l is not None and mod_l not in allowed_l:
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
                            if float(r.get("rerank", 0.0)) >= float(self.ood_rerank_threshold)
                        ]
                        rr_pool.sort(key=lambda r: (-float(r.get("rerank", 0.0)), -r["rrf"], -r["max_dense"], r["mid"]))
                        passing = rr_pool
                    else:
                        rr_pool.sort(key=lambda r: (-float(r.get("rerank", 0.0)), -r["rrf"], -r["max_dense"], r["mid"]))
                        passing = rr_pool + passing[rr_cand_count:]
            except Exception:
                pass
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

        scored: List[Tuple[float, float, str, int]] = []
        for idx, mid in enumerate(self._morphism_ids):
            mod_l = str(self._morphism_modules[idx] or "").strip().lower()
            if allowed_l is not None and mod_l not in allowed_l:
                continue
            bm25_sc, cov, _ = self._score_bm25_coverage_and_count(q_tokens, total_idf, idx)
            d_sc = float(dense_row[idx]) if dense_row is not None else 0.0
            if bm25_sc > 0.0 or cov > 0.0 or d_sc >= 0.25:
                scored.append((cov + 0.05 * bm25_sc + 0.5 * d_sc, d_sc, mid, idx))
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
