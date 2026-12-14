"""Inductive bipartite graph builder over STRATA v2.0 CompiledUniverse (Schema v7)."""

from __future__ import annotations

import hashlib
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
for _p in (str(_PROJECT_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coercion_graph import ObjectSignature, signatures_unify
from schema import TOP_CARRIERS, TOP_STATES, VOID_OR_EMPTY_CARRIERS, derive_value_class, get_attr, normalize_typestate
from type_system import CarrierLattice
from universe_db import ensure_universe_compiled, load_compiled_universe

TypeStateKey = Tuple[str, str]
_VOID_CARRIERS: Set[str] = set(VOID_OR_EMPTY_CARRIERS)
_TOP_CARRIERS_LOWER: Set[str] = {str(c).strip().lower() for c in TOP_CARRIERS if str(c or "").strip()}
_TOP_STATES_LOWER: Set[str] = {"", "any"} | {str(s).strip().lower() for s in TOP_STATES if str(s or "").strip()}


def _tokenize_identifier(text: str) -> List[str]:
    """Splits camelCase, snake_case, and punctuated text into lowercase alphanumeric tokens."""
    tokens: List[str] = []
    buf: List[str] = []
    n = len(text or "")
    for i, ch in enumerate(text or ""):
        if not ch.isalnum():
            if buf:
                tokens.append("".join(buf).lower())
                buf.clear()
            continue
        if buf:
            prev = buf[-1]
            if (
                (prev.islower() and ch.isupper())
                or (prev.isupper() and ch.isupper() and i + 1 < n and text[i + 1].islower())
                or (prev.isalpha() and ch.isdigit())
                or (prev.isdigit() and ch.isalpha())
            ):
                tokens.append("".join(buf).lower())
                buf = [ch]
                continue
        buf.append(ch)
    if buf:
        tokens.append("".join(buf).lower())
    return tokens


def hash_features(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic L2-normalized blake2b feature hashing over tokens and character trigrams."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize_identifier(text or "")
    if not tokens:
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"tok:{tok}", 1.0))
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append((f"tri:{tok[i:i + 3]}", 0.35))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        idx = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def _slot_ts_key(slot: Any, mod: str) -> TypeStateKey:
    """Extracts canonical lowercase (carrier, typestate) pair from a Schema v7 slot."""
    raw_c = str(get_attr(slot, "carrier", None) or "any").strip().lower()
    raw_ts = str(get_attr(slot, "typestate", None) or "any").strip()
    norm_ts = normalize_typestate(raw_ts, mod).strip().lower()
    return (raw_c, norm_ts)


def _is_wildcard_or_typevar_slot(slot: Any, mod: str) -> bool:
    """Returns True for polymorphic single-letter type variables (T, U, S) or pure (any/object, any) wildcards."""
    raw_c = str(get_attr(slot, "carrier", None) or "any").strip()
    if len(raw_c) == 1 and raw_c.isalpha() and raw_c.isupper():
        return True
    norm_ts = normalize_typestate(str(get_attr(slot, "typestate", None) or "any").strip(), mod).strip().lower()
    return raw_c.lower() in _TOP_CARRIERS_LOWER and norm_ts in _TOP_STATES_LOWER


def _select_primary_data_input_slot(morphism: Any) -> Optional[Any]:
    """Selects primary upstream data/resource-consuming input slot, skipping literal/asset-only slots."""
    dom = get_attr(morphism, "domain", None) or {}
    if not isinstance(dom, dict) or not dom:
        return None

    def _is_data_or_res(slot: Any) -> bool:
        vc = derive_value_class(slot)
        rm = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
        return vc == "data" or rm in ("borrow", "release")

    pds = get_attr(morphism, "primary_domain_slot", None)
    if pds and pds in dom and _is_data_or_res(dom[pds]):
        return dom[pds]

    cands = [sl for sl in dom.values() if _is_data_or_res(sl)]
    if not cands:
        return None
    reqs = [sl for sl in cands if bool(get_attr(sl, "required", True))]
    return reqs[0] if reqs else cands[0]


def _make_carrier_lattice(compiled: Any) -> CarrierLattice:
    """Constructs CarrierLattice matching StrataPipeline.from_compiled_universe."""
    return CarrierLattice(
        type_parents=getattr(compiled, "type_parents", None) or {},
        state_parents=getattr(compiled, "state_parents", None) or {},
        top_types=getattr(compiled, "top_types", None) or (),
        type_variances=getattr(compiled, "type_variances", None) or {},
        variadic_variances=getattr(compiled, "variadic_variances", None) or {},
        formats=getattr(compiled, "formats", None) or {},
        precomputed_type_ancestors=getattr(compiled, "precomputed_type_ancestors", None) or {},
        precomputed_state_ancestors=getattr(compiled, "precomputed_state_ancestors", None) or {},
        precomputed_type_lubs=getattr(compiled, "precomputed_type_lubs", None) or {},
    )


@dataclass
class LatticeData:
    fn_ids: List[str]
    fn_domain: Dict[str, str]
    fn_role: Dict[str, str]
    fn_stage: Dict[str, int]
    fn_text: Dict[str, str]
    in_ports: Dict[str, List[Tuple[str, TypeStateKey, bool]]]
    out_ports: Dict[str, List[Tuple[str, TypeStateKey]]]
    adjacency: Dict[str, List[str]]
    type_parents: Dict[str, Set[str]]
    fn_doc: Dict[str, str] = field(default_factory=dict)
    primary_in_ts: Dict[str, Optional[TypeStateKey]] = field(default_factory=dict)
    primary_out_ts: Dict[str, Optional[TypeStateKey]] = field(default_factory=dict)
    state_parents: Dict[str, Set[str]] = field(default_factory=dict)
    top_states: Set[str] = field(default_factory=lambda: {"", "any"})


@dataclass
class BipartiteGraph:
    fn_nodes: List[str]
    ts_nodes: List[TypeStateKey]
    fn_to_idx: Dict[str, int]
    ts_to_idx: Dict[TypeStateKey, int]
    e_prod: np.ndarray
    e_cons: np.ndarray
    e_cons_required: np.ndarray
    e_poset: np.ndarray
    fn_adj: Dict[str, List[str]]
    fn_features: np.ndarray
    ts_features: np.ndarray


def build_lattice_from_morphisms(
    morphisms: Sequence[Any],
    lattice: CarrierLattice,
) -> LatticeData:
    """Builds LatticeData inductively from any sequence of STRATA v2.0 morphisms and CarrierLattice."""
    sorted_morphs = sorted(
        (m for m in morphisms if get_attr(m, "morphism_id", None)),
        key=lambda m: str(get_attr(m, "morphism_id", "")),
    )

    fn_ids: List[str] = []
    fn_domain: Dict[str, str] = {}
    fn_role: Dict[str, str] = {}
    fn_stage: Dict[str, int] = {}
    fn_text: Dict[str, str] = {}
    fn_doc: Dict[str, str] = {}
    in_ports: Dict[str, List[Tuple[str, TypeStateKey, bool]]] = {}
    out_ports: Dict[str, List[Tuple[str, TypeStateKey]]] = {}
    primary_in_ts: Dict[str, Optional[TypeStateKey]] = {}
    primary_out_ts: Dict[str, Optional[TypeStateKey]] = {}

    out_sigs: Dict[str, ObjectSignature] = {}
    in_sigs: Dict[str, ObjectSignature] = {}

    for m in sorted_morphs:
        mid = str(get_attr(m, "morphism_id", "")).strip()
        mod = str(get_attr(m, "module_name", "") or "").strip().lower()
        mut = str(get_attr(m, "mutation_type", "pure") or "pure").strip().lower()
        doc_str = str(get_attr(m, "docstring", "") or "").strip()

        fn_ids.append(mid)
        fn_domain[mid] = mod
        fn_role[mid] = mut
        fn_stage[mid] = 1 if mut == "stateful_allocation" else (3 if mut in ("io", "sink") else 2)
        fn_doc[mid] = doc_str

        dom = get_attr(m, "domain", None) or {}
        cod = get_attr(m, "codomain", None) or {}

        slot_descs: List[str] = []
        in_list: List[Tuple[str, TypeStateKey, bool]] = []
        if isinstance(dom, dict):
            for sname, slot in dom.items():
                ts = _slot_ts_key(slot, mod)
                req = bool(get_attr(slot, "required", True))
                in_list.append((str(sname), ts, req))
                sdesc = str(get_attr(slot, "description", "") or "").strip()
                if sdesc:
                    slot_descs.append(sdesc)
        in_ports[mid] = in_list

        out_list: List[Tuple[str, TypeStateKey]] = []
        if isinstance(cod, dict):
            for sname, slot in cod.items():
                ts = _slot_ts_key(slot, mod)
                out_list.append((str(sname), ts))
                sdesc = str(get_attr(slot, "description", "") or "").strip()
                if sdesc:
                    slot_descs.append(sdesc)
        out_ports[mid] = out_list

        prim_out_slot = getattr(m, "primary_output", None)
        if prim_out_slot is None and isinstance(cod, dict) and cod:
            pcs = get_attr(m, "primary_codomain_slot", None)
            prim_out_slot = cod.get(pcs) if pcs and pcs in cod else next(iter(cod.values()))
        if prim_out_slot is not None:
            osig = ObjectSignature.from_slot(prim_out_slot, mod)
            if osig.carrier.strip().lower() not in _VOID_CARRIERS:
                primary_out_ts[mid] = _slot_ts_key(prim_out_slot, mod)
                if not _is_wildcard_or_typevar_slot(prim_out_slot, mod):
                    out_sigs[mid] = osig
            else:
                primary_out_ts[mid] = None
        else:
            primary_out_ts[mid] = None

        prim_in_slot = _select_primary_data_input_slot(m)
        if prim_in_slot is not None:
            isig = ObjectSignature.from_slot(prim_in_slot, mod)
            primary_in_ts[mid] = _slot_ts_key(prim_in_slot, mod)
            if not _is_wildcard_or_typevar_slot(prim_in_slot, mod):
                in_sigs[mid] = isig
        else:
            primary_in_ts[mid] = None

        id_tokens = " ".join(_tokenize_identifier(mid))
        mod_tokens = " ".join(_tokenize_identifier(mod))
        fn_text[mid] = " ".join(
            part for part in (id_tokens, mod_tokens, doc_str, " ".join(slot_descs)) if part
        ).strip()

    # Fast deduplicated 6-axis signatures_unify edge oracle
    by_in_sig: Dict[ObjectSignature, List[str]] = {}
    for mid, csig in in_sigs.items():
        by_in_sig.setdefault(csig, []).append(mid)

    unique_in_sigs = list(by_in_sig.keys())
    compat_map: Dict[ObjectSignature, List[ObjectSignature]] = {}
    for psig in set(out_sigs.values()):
        compat_map[psig] = [csig for csig in unique_in_sigs if signatures_unify(psig, csig, lattice)]

    adjacency: Dict[str, List[str]] = {}
    for mid in fn_ids:
        psig = out_sigs.get(mid)
        if psig is None:
            adjacency[mid] = []
            continue
        targets: Set[str] = set()
        for csig in compat_map[psig]:
            for tgt in by_in_sig[csig]:
                if tgt != mid:
                    targets.add(tgt)
        adjacency[mid] = sorted(targets)

    raw_tp = getattr(lattice, "type_parents", None) or {}
    type_parents: Dict[str, Set[str]] = {}
    for k, ps in raw_tp.items():
        kl = str(k or "").strip().lower()
        if not kl:
            continue
        cleaned = {
            str(p).strip().lower()
            for p in (ps or ())
            if str(p or "").strip() and str(p).strip().lower() != kl
        }
        if cleaned:
            type_parents[kl] = cleaned

    raw_sp = getattr(lattice, "state_parents", None) or {}
    state_parents: Dict[str, Set[str]] = {}
    for k, ps in raw_sp.items():
        kl = str(k or "").strip().lower()
        if not kl:
            continue
        cleaned = {
            str(p).strip().lower()
            for p in (ps or ())
            if str(p or "").strip() and str(p).strip().lower() != kl
        }
        if cleaned:
            state_parents[kl] = cleaned

    top_states: Set[str] = {"", "any"}
    for st in TOP_STATES:
        stl = str(st or "").strip().lower()
        if stl:
            top_states.add(stl)

    return LatticeData(
        fn_ids=fn_ids,
        fn_domain=fn_domain,
        fn_role=fn_role,
        fn_stage=fn_stage,
        fn_text=fn_text,
        in_ports=in_ports,
        out_ports=out_ports,
        adjacency=adjacency,
        type_parents=type_parents,
        fn_doc=fn_doc,
        primary_in_ts=primary_in_ts,
        primary_out_ts=primary_out_ts,
        state_parents=state_parents,
        top_states=top_states,
    )


def build_lattice_from_universe(compiled: Any) -> LatticeData:
    """Builds LatticeData directly from an in-memory CompiledUniverse snapshot."""
    lattice = _make_carrier_lattice(compiled)
    morphisms = list(getattr(compiled, "morphisms", ()) or ())
    return build_lattice_from_morphisms(morphisms, lattice)


def load_lattice(
    db_path: str = "modules/universe.db",
    modules_dir: Optional[str] = "modules",
    trees_dir: Optional[str] = None,
) -> LatticeData:
    """Ensures Schema v7 universe DB is compiled (if modules_dir exists) and loads LatticeData."""
    eff_dir = modules_dir if modules_dir is not None else trees_dir
    if eff_dir and os.path.isdir(eff_dir):
        ensure_universe_compiled(modules_dir=eff_dir, db_path=db_path)
    compiled = load_compiled_universe(db_path)
    return build_lattice_from_universe(compiled)


def build_bipartite(
    data: LatticeData,
    domains: Optional[Set[str]] = None,
    feat_dim: int = 256,
) -> BipartiteGraph:
    """Constructs the inductive bipartite function-typestate graph for the given modules."""
    domain_filter = {d.strip().lower() for d in domains} if domains is not None else None
    fn_nodes = [
        cid for cid in data.fn_ids
        if domain_filter is None or data.fn_domain[cid] in domain_filter
    ]
    kept_set = set(fn_nodes)
    fn_to_idx = {cid: i for i, cid in enumerate(fn_nodes)}

    ts_set: Set[TypeStateKey] = set()
    for cid in fn_nodes:
        for _, ts, _ in data.in_ports[cid]:
            ts_set.add(ts)
        for _, ts in data.out_ports[cid]:
            ts_set.add(ts)
    ts_nodes = sorted(ts_set)
    ts_to_idx = {ts: i for i, ts in enumerate(ts_nodes)}

    prod_src: List[int] = []
    prod_dst: List[int] = []
    cons_src: List[int] = []
    cons_dst: List[int] = []
    cons_req: List[bool] = []

    for cid in fn_nodes:
        f_idx = fn_to_idx[cid]
        for _, ts in data.out_ports[cid]:
            prod_src.append(f_idx)
            prod_dst.append(ts_to_idx[ts])
        for _, ts, req in data.in_ports[cid]:
            cons_src.append(ts_to_idx[ts])
            cons_dst.append(f_idx)
            cons_req.append(req)

    eff_parents: Dict[str, Set[str]] = {k: set(v) for k, v in data.type_parents.items()}
    for t_name, _ in ts_nodes:
        if "[" in t_name:
            base = t_name.split("[", 1)[0].strip()
            if base and base != t_name:
                eff_parents.setdefault(t_name, set()).add(base)
        if "::" in t_name:
            unqual = t_name.split("::", 1)[1].strip()
            if unqual and unqual != t_name:
                eff_parents.setdefault(t_name, set()).add(unqual)

    top_states = data.top_states or {"", "any"}
    poset_pairs: Set[Tuple[int, int]] = set()
    for ts in ts_nodes:
        t_name, s_name = ts
        u_idx = ts_to_idx[ts]
        for ps in data.state_parents.get(s_name, ()):
            p_key = (t_name, ps)
            if p_key in ts_to_idx:
                v_idx = ts_to_idx[p_key]
                if u_idx != v_idx:
                    poset_pairs.add((u_idx, v_idx))
        if s_name not in top_states:
            for ts_top in top_states:
                p_key = (t_name, ts_top)
                if p_key in ts_to_idx:
                    v_idx = ts_to_idx[p_key]
                    if u_idx != v_idx:
                        poset_pairs.add((u_idx, v_idx))
        for parent in eff_parents.get(t_name, ()):
            p_key = (parent, s_name)
            if p_key in ts_to_idx:
                v_idx = ts_to_idx[p_key]
                if u_idx != v_idx:
                    poset_pairs.add((u_idx, v_idx))
            for ts_top in top_states:
                p_top = (parent, ts_top)
                if p_top in ts_to_idx:
                    v_idx = ts_to_idx[p_top]
                    if u_idx != v_idx:
                        poset_pairs.add((u_idx, v_idx))

    sorted_poset = sorted(poset_pairs)

    e_prod = (
        np.array([prod_src, prod_dst], dtype=np.int64)
        if prod_src
        else np.zeros((2, 0), dtype=np.int64)
    )
    e_cons = (
        np.array([cons_src, cons_dst], dtype=np.int64)
        if cons_src
        else np.zeros((2, 0), dtype=np.int64)
    )
    e_cons_required = np.array(cons_req, dtype=bool)
    e_poset = (
        np.array([[u for u, _ in sorted_poset], [v for _, v in sorted_poset]], dtype=np.int64)
        if sorted_poset
        else np.zeros((2, 0), dtype=np.int64)
    )

    fn_adj = {
        cid: [tgt for tgt in data.adjacency[cid] if tgt in kept_set]
        for cid in fn_nodes
    }

    fn_features = (
        np.stack([hash_features(data.fn_text[cid], dim=feat_dim) for cid in fn_nodes]).astype(np.float32)
        if fn_nodes
        else np.zeros((0, feat_dim), dtype=np.float32)
    )
    ts_features = (
        np.stack([
            hash_features(
                f"base:{t} state:{s} "
                + " ".join(_tokenize_identifier(t))
                + " "
                + " ".join(_tokenize_identifier(s)),
                dim=feat_dim,
            )
            for t, s in ts_nodes
        ]).astype(np.float32)
        if ts_nodes
        else np.zeros((0, feat_dim), dtype=np.float32)
    )

    return BipartiteGraph(
        fn_nodes=fn_nodes,
        ts_nodes=ts_nodes,
        fn_to_idx=fn_to_idx,
        ts_to_idx=ts_to_idx,
        e_prod=e_prod,
        e_cons=e_cons,
        e_cons_required=e_cons_required,
        e_poset=e_poset,
        fn_adj=fn_adj,
        fn_features=fn_features,
        ts_features=ts_features,
    )


def graph_stats(data: LatticeData) -> dict:
    """Computes bipartite vs. clique edge counts and top carrier-hub bottlenecks."""
    bip = build_bipartite(data)
    prod_counts: Counter[TypeStateKey] = Counter()
    cons_counts: Counter[TypeStateKey] = Counter()
    for cid in data.fn_ids:
        p_out = data.primary_out_ts.get(cid)
        if p_out is not None and p_out[0]:
            prod_counts[p_out] += 1
        p_in = data.primary_in_ts.get(cid)
        if p_in is not None and p_in[0]:
            cons_counts[p_in] += 1

    hub_rows = []
    clique_edges = 0
    for ts in set(prod_counts) & set(cons_counts):
        p_n = prod_counts[ts]
        c_n = cons_counts[ts]
        prod_x_cons = p_n * c_n
        clique_edges += prod_x_cons
        hub_rows.append({
            "type_name": ts[0],
            "state": ts[1],
            "producers": p_n,
            "consumers": c_n,
            "clique_edges": prod_x_cons,
        })
    hub_rows.sort(key=lambda r: (-r["clique_edges"], r["type_name"], r["state"]))

    return {
        "n_fn": len(bip.fn_nodes),
        "n_ts": len(bip.ts_nodes),
        "n_prod": int(bip.e_prod.shape[1]),
        "n_cons": int(bip.e_cons.shape[1]),
        "n_poset": int(bip.e_poset.shape[1]),
        "n_fn_edges_stored": sum(len(vs) for vs in data.adjacency.values()),
        "clique_edges": clique_edges,
        "n_types_with_multiple_parents": sum(1 for ps in data.type_parents.values() if len(ps) > 1),
        "top_10_hubs": hub_rows[:10],
    }
