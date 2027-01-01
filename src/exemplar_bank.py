"""
src/exemplar_bank.py — Zero-Leakage Universe-Derived Dynamic Few-Shot Exemplar Bank.

Synthesizes clean 1-step atomic and 2-step SSA-chained `(request -> ProgramTerm JSON)`
exemplars purely from loaded `MorphismSpec` declarations and `CarrierLattice`
unification (Synchromesh-style target-similarity exemplar selection), reusing the
already-resident bi-encoder (or IDF lexical overlap when no embedder is attached).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .schema import TOP_CARRIERS, derive_value_class, get_attr
    from .type_system import RefinementAlgebra, parse_carrier
    from .witness_synthesizer import synthesize_value_from_refinement
except (ImportError, ValueError):
    from schema import TOP_CARRIERS, derive_value_class, get_attr
    from type_system import RefinementAlgebra, parse_carrier
    from witness_synthesizer import synthesize_value_from_refinement

_WORD_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return [t for t in _WORD_RE.findall(str(text or "").lower()) if len(t) >= 2]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _sample_value_for_slot(slot: Any, *, lattice: Any = None) -> Any:
    """Derive a neutral schematic placeholder literal purely from slot metadata and lattice."""
    default_v = get_attr(slot, "default_value", None)
    if default_v is not None and not isinstance(default_v, (dict, set)):
        return default_v
    invs = get_attr(slot, "invariants", None) or ()
    ref_strs: List[str] = []
    for inv in invs:
        if isinstance(inv, dict) and inv.get("kind") == "enum" and inv.get("values"):
            return inv["values"][0]
        if isinstance(inv, str):
            if inv.lower().startswith("enum:"):
                vals = [v.strip() for v in inv.split(":", 1)[1].split(",") if v.strip()]
                if vals:
                    return vals[0]
            else:
                ref_strs.append(inv)
    raw_carrier = str(get_attr(slot, "carrier", "") or "").strip()
    if raw_carrier:
        ref = RefinementAlgebra.from_invariants(ref_strs) if ref_strs else None
        synth = synthesize_value_from_refinement(raw_carrier, ref, lattice=lattice)
        if synth is not None:
            return synth
    return "sample_val"


def _clean_doc_summary(doc: str, fallback_id: str) -> str:
    txt = str(doc or "").strip()
    if not txt:
        return fallback_id.replace("_", " ").lower()
    first = txt.splitlines()[0].strip().rstrip(".")
    if len(first) > 120:
        first = first[:117].rsplit(" ", 1)[0]
    return first.lower()


@dataclass(frozen=True)
class UniverseExemplar:
    prompt: str
    program_json: str
    module: str
    step_count: int
    morphism_ids: Tuple[str, ...]
    tokens: Tuple[str, ...]


class UniverseExemplarBank:
    """
    Holds synthetic, zero-leakage `(prompt, ProgramTerm JSON)` exemplars induced
    strictly from loaded universe manifests.
    """

    def __init__(
        self,
        exemplars: Sequence[UniverseExemplar],
        vectors: Optional[Sequence[Sequence[float]]] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
    ) -> None:
        self.exemplars: Tuple[UniverseExemplar, ...] = tuple(exemplars)
        self._vectors: Optional[Tuple[Tuple[float, ...], ...]] = (
            tuple(tuple(float(x) for x in v) for v in vectors)
            if vectors is not None and len(vectors) == len(self.exemplars)
            else None
        )
        self._embed_fn = embed_fn

        df: Dict[str, int] = {}
        for ex in self.exemplars:
            for tok in set(ex.tokens):
                df[tok] = df.get(tok, 0) + 1
        n_docs = max(1, len(self.exemplars))
        self._idf: Dict[str, float] = {
            tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0
            for tok, cnt in df.items()
        }

    @classmethod
    def from_universe(
        cls,
        morphisms: Iterable[Any],
        lattice: Any = None,
        *,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        max_exemplars: int = 96,
        core_modules: Optional[Set[str]] = None,
    ) -> "UniverseExemplarBank":
        core_set = {str(m).strip().lower() for m in (core_modules or ())}
        eff_max = max(0, int(max_exemplars))
        if eff_max == 0:
            return cls(())

        by_mod: Dict[str, List[Any]] = {}
        for m in morphisms:
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            mod = str(get_attr(m, "module_name", "") or "").strip().lower()
            if not mid or not mod or mod in core_set:
                continue
            cs = get_attr(m, "coercion_spec", None)
            if cs is not None and bool(get_attr(cs, "is_coercion", False)):
                continue
            if bool(get_attr(m, "is_synthetic_fixture", False)):
                continue
            by_mod.setdefault(mod, []).append(m)

        exemplars: List[UniverseExemplar] = []
        max_single = max(1, (eff_max * 2) // 3)
        mods_sorted = sorted(by_mod.keys())

        # Pass 1: 1-step atomic exemplars round-robin across modules for balanced coverage
        single_added = 0
        mod_cursor: Dict[str, int] = {mod: 0 for mod in mods_sorted}
        made_progress = True
        while single_added < max_single and made_progress:
            made_progress = False
            for mod in mods_sorted:
                if single_added >= max_single:
                    break
                items = by_mod[mod]
                idx = mod_cursor[mod]
                if idx >= len(items):
                    continue
                mod_cursor[mod] = idx + 1
                m = items[idx]
                ex = cls._build_single_exemplar(m, mod)
                if ex is not None:
                    exemplars.append(ex)
                    single_added += 1
                    made_progress = True

        # Pass 2: 2-step chained exemplars where codomain(m1) unifies with a required data input of m2
        for mod in mods_sorted:
            if len(exemplars) >= eff_max:
                break
            items = by_mod[mod][:24]
            chained_for_mod = 0
            for m1 in items:
                if len(exemplars) >= eff_max or chained_for_mod >= 2:
                    break
                cod1 = get_attr(m1, "codomain", None) or {}
                if not isinstance(cod1, dict) or not cod1:
                    continue
                prim_c = get_attr(m1, "primary_codomain_slot", None)
                c_slot = cod1.get(prim_c) if (prim_c and prim_c in cod1) else next(iter(cod1.values()))
                c_carrier = str(get_attr(c_slot, "carrier", "") or "").strip()
                c_head = parse_carrier(c_carrier).head.lower()
                if not c_head or c_head in TOP_CARRIERS:
                    continue
                for m2 in items:
                    if m2 is m1:
                        continue
                    dom2 = get_attr(m2, "domain", None) or {}
                    if not isinstance(dom2, dict) or not dom2:
                        continue
                    matched_data = False
                    for dv in dom2.values():
                        if derive_value_class(dv) != "data":
                            continue
                        d_carrier = str(get_attr(dv, "carrier", "") or "").strip()
                        d_head = parse_carrier(d_carrier).head.lower()
                        if not d_head or d_head in TOP_CARRIERS:
                            continue
                        if c_head == d_head or (
                            lattice is not None
                            and hasattr(lattice, "is_subtype")
                            and lattice.is_subtype(c_carrier, d_carrier)
                        ):
                            matched_data = True
                            break
                    if not matched_data:
                        continue
                    ex2 = cls._build_chain_exemplar(m1, m2, mod)
                    if ex2 is not None:
                        exemplars.append(ex2)
                        chained_for_mod += 1
                        break

        vectors: Optional[List[List[float]]] = None
        if embed_fn is not None and exemplars:
            try:
                prompts = [e.prompt for e in exemplars]
                try:
                    raw_vecs = embed_fn(prompts, mode="document")
                except TypeError:
                    raw_vecs = embed_fn(prompts)
                if raw_vecs and len(raw_vecs) == len(exemplars):
                    vectors = raw_vecs
            except Exception:
                vectors = None

        return cls(exemplars, vectors=vectors, embed_fn=embed_fn)

    @staticmethod
    def _extract_params_and_assets(m: Any) -> Tuple[Dict[str, Any], Dict[str, str], List[str], List[str]]:
        domain = get_attr(m, "domain", None) or {}
        params: Dict[str, Any] = {}
        assets: Dict[str, str] = {}
        inputs: List[str] = []
        clauses: List[str] = []
        for sname, sval in domain.items():
            if not bool(get_attr(sval, "required", True)):
                continue
            vc = derive_value_class(sval)
            if vc == "external_asset":
                ak = f"a_{sname}"[:16]
                assets[ak] = f"{sname}.dat"
                inputs.append(ak)
                clauses.append(f'file "{assets[ak]}"')
            elif vc in ("literal", "enum", "identifier"):
                val = _sample_value_for_slot(sval)
                params[str(sname)] = val
                clauses.append(f"{sname}={val!r}" if isinstance(val, str) else f"{sname} {val}")
        return params, assets, inputs, clauses

    @classmethod
    def _build_single_exemplar(cls, m: Any, mod: str) -> Optional[UniverseExemplar]:
        mid = str(get_attr(m, "morphism_id", "") or "").strip()
        summary = _clean_doc_summary(str(get_attr(m, "docstring", "") or ""), mid)
        params, assets, inputs, clauses = cls._extract_params_and_assets(m)
        clause_txt = f" with {', '.join(clauses[:3])}" if clauses else ""
        prompt = f"using {mod}, {summary}{clause_txt}"
        prog = {
            "assets": assets,
            "required_modules": [mod],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": summary,
                    "module_hint": mod,
                    "inputs": inputs,
                    "outputs": ["r1"],
                    "params": params,
                }
            ],
            "deliverable": "r1",
            "ambiguities": [],
        }
        return UniverseExemplar(
            prompt=prompt,
            program_json=json.dumps(prog, ensure_ascii=False),
            module=mod,
            step_count=1,
            morphism_ids=(mid,),
            tokens=tuple(_tokenize(prompt)),
        )

    @classmethod
    def _build_chain_exemplar(cls, m1: Any, m2: Any, mod: str) -> Optional[UniverseExemplar]:
        mid1 = str(get_attr(m1, "morphism_id", "") or "").strip()
        mid2 = str(get_attr(m2, "morphism_id", "") or "").strip()
        s1 = _clean_doc_summary(str(get_attr(m1, "docstring", "") or ""), mid1)
        s2 = _clean_doc_summary(str(get_attr(m2, "docstring", "") or ""), mid2)
        p1, a1, i1, c1 = cls._extract_params_and_assets(m1)
        p2, a2, i2, c2 = cls._extract_params_and_assets(m2)
        assets = dict(a1)
        i2_adj = list(i2)
        for ak, av in a2.items():
            new_k = ak if ak not in assets else f"{ak}_2"
            assets[new_k] = av
            i2_adj = [new_k if x == ak else x for x in i2_adj]
        clause1 = f" with {', '.join(c1[:2])}" if c1 else ""
        clause2 = f" with {', '.join(c2[:2])}" if c2 else ""
        prompt = f"using {mod}, {s1}{clause1}, and then {s2}{clause2}"
        prog = {
            "assets": assets,
            "required_modules": [mod],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": s1,
                    "module_hint": mod,
                    "inputs": i1,
                    "outputs": ["v1"],
                    "params": p1,
                },
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": s2,
                    "module_hint": mod,
                    "inputs": ["v1"] + i2_adj,
                    "outputs": ["v2"],
                    "params": p2,
                },
            ],
            "deliverable": "v2",
            "ambiguities": [],
        }
        return UniverseExemplar(
            prompt=prompt,
            program_json=json.dumps(prog, ensure_ascii=False),
            module=mod,
            step_count=2,
            morphism_ids=(mid1, mid2),
            tokens=tuple(_tokenize(prompt)),
        )

    def retrieve_few_shot(
        self,
        query: str,
        *,
        k: int = 2,
        allowed_modules: Optional[Set[str]] = None,
        min_score: float = 0.20,
    ) -> List[Dict[str, str]]:
        if k <= 0 or not self.exemplars:
            return []
        q_str = str(query or "").strip()
        if not q_str:
            return []
        allowed_low = {str(m).strip().lower() for m in allowed_modules} if allowed_modules is not None else None

        q_vec: Optional[List[float]] = None
        if self._vectors is not None and self._embed_fn is not None:
            try:
                try:
                    enc = self._embed_fn([q_str], mode="query")
                except TypeError:
                    enc = self._embed_fn([q_str])
                if enc and len(enc[0]) > 0:
                    q_vec = enc[0]
            except Exception:
                q_vec = None

        q_toks = set(_tokenize(q_str))
        q_norm = sum(self._idf.get(t, 1.0) for t in q_toks) or 1.0

        scored: List[Tuple[float, int, UniverseExemplar]] = []
        for idx, ex in enumerate(self.exemplars):
            if allowed_low is not None and ex.module not in allowed_low:
                continue
            if q_vec is not None and self._vectors is not None:
                sc = _cosine(q_vec, self._vectors[idx])
            else:
                overlap = sum(self._idf.get(t, 1.0) for t in (q_toks & set(ex.tokens)))
                sc = overlap / q_norm
            if sc >= min_score:
                scored.append((sc, idx, ex))

        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))

        # Select diverse step counts when k >= 2, then maximize marginal semantic volume
        # via greedy submodular log-det selection (1 - 1/e diversity guarantee).
        chosen: List[UniverseExemplar] = []
        if k >= 2:
            best_1 = next((item[2] for item in scored if item[2].step_count == 1), None)
            best_2 = next((item[2] for item in scored if item[2].step_count >= 2), None)
            if best_1 is not None and best_2 is not None:
                chosen = [best_2, best_1]
        if len(chosen) < k and len(scored) > k and k >= 2:
            pool_items = scored[: min(len(scored), max(12, 4 * k))]
            seen_ids = {c.morphism_ids for c in chosen}
            rem_items = [it for it in pool_items if it[2].morphism_ids not in seen_ids]
            need = k - len(chosen)
            if rem_items:
                try:
                    try:
                        from .optimization.submodular_opt import select_submodular_vendi_subset
                        from .optimization.retrieval_opt import build_tfidf_projection_embeddings
                    except (ImportError, ValueError):
                        from optimization.submodular_opt import select_submodular_vendi_subset
                        from optimization.retrieval_opt import build_tfidf_projection_embeddings
                    if self._vectors is not None and all(it[1] < len(self._vectors) for it in rem_items):
                        mat = [self._vectors[it[1]] for it in rem_items]
                    else:
                        mat = build_tfidf_projection_embeddings(
                            [it[2].prompt for it in rem_items], dim=64, seed=42
                        )
                    sel_res = select_submodular_vendi_subset(
                        mat,
                        need,
                        relevance_scores=[it[0] for it in rem_items],
                        relevance_weight=0.5,
                    )
                    for local_i in sel_res.selected_indices:
                        chosen.append(rem_items[local_i][2])
                        seen_ids.add(rem_items[local_i][2].morphism_ids)
                except Exception:
                    pass
        if not chosen:
            chosen = [item[2] for item in scored[:k]]
        elif len(chosen) < k:
            seen_ids = {c.morphism_ids for c in chosen}
            for _sc, _i, ex in scored:
                if len(chosen) >= k:
                    break
                if ex.morphism_ids not in seen_ids:
                    chosen.append(ex)
                    seen_ids.add(ex.morphism_ids)

        msgs: List[Dict[str, str]] = []
        for ex in chosen[:k]:
            msgs.append({"role": "user", "content": ex.prompt})
            msgs.append({"role": "assistant", "content": ex.program_json})
        return msgs


__all__ = [
    "UniverseExemplar",
    "UniverseExemplarBank",
]
