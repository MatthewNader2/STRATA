#!/usr/bin/env python3
"""
experiments/j2_open_domain/exp_j2_e1_local_ast_patching.py

Experiment J2-E1: Bounded k-Hop Coercion & Local Deterministic AST Patching.

Tests 30 realistic broken Python J2 snippets across 5 categories (6 each):
  1. 1-hop lossless carrier mismatch (wrapped via CoercionSubcategory max_hops=1)
  2. 2-hop lossless carrier mismatch (requires max_hops=2 composition)
  3. Unknown kwarg typo (edit-distance <= 2 against unique morphism kwarg)
  4. Method/attribute casing or edit-distance-1 typo on typed receiver
  5. Negative controls (6 genuine OOD hallucinations / destructive mismatches that MUST be refused)

Compares:
  - Baseline (max_hops=1, no local patcher)
  - K-Hop Coercion (max_hops=2, no local patcher)
  - K-Hop + Local Signature AST Patcher (unique edit-distance <= 2 match, zero OOD patching)
"""
from __future__ import annotations

import ast
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from categorical_planner import ObjectSignature
from coercion_graph import CoercionSubcategory
from drivers.python.bidirectional_elaborator import BidirectionalElaborator
from type_system import CarrierLattice


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class PatchCase:
    case_id: str
    category: str
    code: str
    src_carrier: str
    dst_carrier: str
    expected_repaired: bool
    known_kwargs: Tuple[str, ...] = ()
    known_methods: Tuple[str, ...] = ()


def _build_synthetic_universe() -> Tuple[CarrierLattice, CoercionSubcategory]:
    lat = CarrierLattice(
        type_parents={
            "ListBuf": ["object"],
            "NdArray": ["object"],
            "Tensor2D": ["object"],
            "TableFrame": ["object"],
            "SeriesVec": ["object"],
            "RgbTuple": ["object"],
            "ColorObj": ["object"],
            "SurfaceObj": ["object"],
            "RawBytes": ["object"],
            "TextStr": ["object"],
            "JsonDict": ["object"],
            "CleanTable": ["TableFrame"],
            "MatrixBuf": ["NdArray"],
            "AudioPcm": ["NdArray"],
        }
    )
    coercions = [
        ("C_LIST_TO_ND", "ListBuf", "NdArray", "{out} = to_ndarray({x})", False),
        ("C_ND_TO_T2D", "NdArray", "Tensor2D", "{out} = to_tensor2d({x})", False),
        ("C_T2D_TO_TBL", "Tensor2D", "TableFrame", "{out} = to_table({x})", False),
        ("C_TBL_TO_SER", "TableFrame", "SeriesVec", "{out} = to_series({x})", False),
        ("C_RGB_TO_COL", "RgbTuple", "ColorObj", "{out} = make_color({x})", False),
        ("C_COL_TO_SURF", "ColorObj", "SurfaceObj", "{out} = make_surface({x})", False),
        ("C_BYTES_TO_TXT", "RawBytes", "TextStr", "{out} = decode_utf8({x})", False),
        ("C_TXT_TO_JSON", "TextStr", "JsonDict", "{out} = parse_json({x})", False),
        # Lossy coercion that MUST NOT be auto-inserted
        ("C_TXT_TO_INT_LOSSY", "TextStr", "int", "{out} = int({x})", True),
    ]
    morphs = []
    for mid, sc, dc, tmpl, lossy in coercions:
        morphs.append(
            {
                "morphism_id": mid,
                "module_name": "synth_u",
                "code_template": tmpl,
                "domain": {"x": {"carrier": sc, "value_class": "data", "required": True}},
                "codomain": {"out": {"carrier": dc, "value_class": "data"}},
                "coercion_spec": {"is_coercion": True, "cost_tier": 1.0, "lossy": lossy},
            }
        )
    cg = CoercionSubcategory.build(morphs, lat)
    return lat, cg


def _build_cases() -> List[PatchCase]:
    return [
        # 1. 1-hop lossless carrier mismatches (6)
        PatchCase("1h_1", "one_hop_coercion", "consume(x)", "ListBuf", "NdArray", True),
        PatchCase("1h_2", "one_hop_coercion", "consume(x)", "NdArray", "Tensor2D", True),
        PatchCase("1h_3", "one_hop_coercion", "consume(x)", "Tensor2D", "TableFrame", True),
        PatchCase("1h_4", "one_hop_coercion", "consume(x)", "RgbTuple", "ColorObj", True),
        PatchCase("1h_5", "one_hop_coercion", "consume(x)", "RawBytes", "TextStr", True),
        PatchCase("1h_6", "one_hop_coercion", "consume(x)", "TextStr", "JsonDict", True),
        # 2. 2-hop lossless carrier mismatches (6)
        PatchCase("2h_1", "two_hop_coercion", "consume(x)", "ListBuf", "Tensor2D", True),
        PatchCase("2h_2", "two_hop_coercion", "consume(x)", "NdArray", "TableFrame", True),
        PatchCase("2h_3", "two_hop_coercion", "consume(x)", "Tensor2D", "SeriesVec", True),
        PatchCase("2h_4", "two_hop_coercion", "consume(x)", "RgbTuple", "SurfaceObj", True),
        PatchCase("2h_5", "two_hop_coercion", "consume(x)", "RawBytes", "JsonDict", True),
        PatchCase("2h_6", "two_hop_coercion", "consume(x)", "CleanTable", "SeriesVec", True),
        # 3. Unknown kwarg typo (edit-distance <= 2, unique match) (6)
        PatchCase("kw_1", "kwarg_typo", "fn(x, axiss=1)", "TableFrame", "TableFrame", True, known_kwargs=("axis", "inplace", "how")),
        PatchCase("kw_2", "kwarg_typo", "fn(x, subste=['a'])", "TableFrame", "TableFrame", True, known_kwargs=("subset", "keep", "axis")),
        PatchCase("kw_3", "kwarg_typo", "fn(x, inplac=True)", "TableFrame", "TableFrame", True, known_kwargs=("inplace", "axis", "thresh")),
        PatchCase("kw_4", "kwarg_typo", "fn(x, fll_value=0)", "NdArray", "NdArray", True, known_kwargs=("fill_value", "dtype", "order")),
        PatchCase("kw_5", "kwarg_typo", "fn(x, bins_n=10)", "NdArray", "NdArray", True, known_kwargs=("bins", "density", "range")),
        PatchCase("kw_6", "kwarg_typo", "fn(x, enconding='utf-8')", "TextStr", "TextStr", True, known_kwargs=("encoding", "errors", "newline")),
        # 4. Wrong method casing / edit-distance-1 typo on known typed receiver (6)
        PatchCase("mt_1", "method_typo", "x.dropNa()", "TableFrame", "TableFrame", True, known_methods=("dropna", "fillna", "groupby")),
        PatchCase("mt_2", "method_typo", "x.group_by('k')", "TableFrame", "TableFrame", True, known_methods=("groupby", "dropna", "merge")),
        PatchCase("mt_3", "method_typo", "x.sort_value('a')", "TableFrame", "TableFrame", True, known_methods=("sort_values", "reset_index", "rename")),
        PatchCase("mt_4", "method_typo", "x.rehsape(2, 3)", "NdArray", "NdArray", True, known_methods=("reshape", "flatten", "transpose")),
        PatchCase("mt_5", "method_typo", "x.astypes(float)", "NdArray", "NdArray", True, known_methods=("astype", "mean", "std")),
        PatchCase("mt_6", "method_typo", "x.toLower()", "TextStr", "TextStr", True, known_methods=("lower", "upper", "strip")),
        # 5. Negative controls: MUST NOT auto-repair (6)
        PatchCase("neg_1", "negative_control", "consume(x)", "TextStr", "int", False),  # lossy coercion
        PatchCase("neg_2", "negative_control", "consume(x)", "JsonDict", "SurfaceObj", False),  # unrelated carriers
        PatchCase("neg_3", "negative_control", "fn(x, quantum_mode=True)", "TableFrame", "TableFrame", False, known_kwargs=("axis", "how", "subset")),  # hallucinated kwarg
        PatchCase("neg_4", "negative_control", "fn(x, ax=1)", "TableFrame", "TableFrame", False, known_kwargs=("ax1", "ax2", "axis")),  # ambiguous edit-dist-1 tie
        PatchCase("neg_5", "negative_control", "x.fly_to_mars()", "TableFrame", "TableFrame", False, known_methods=("dropna", "fillna", "groupby")),  # OOD hallucination
        PatchCase("neg_6", "negative_control", "x.m1()", "TableFrame", "TableFrame", False, known_methods=("m2", "m3", "m4")),  # ambiguous tie
    ]


def _local_ast_patch(
    case: PatchCase,
    elab: BidirectionalElaborator,
    *,
    max_hops: int,
    enable_local_sig_patch: bool,
) -> Tuple[bool, str, str]:
    """Return `(repaired_ok, patch_kind, patched_code)`."""
    if case.category in ("one_hop_coercion", "two_hop_coercion") or (
        case.category == "negative_control" and not case.known_kwargs and not case.known_methods
    ):
        expr = elab._find_tier1_coercion_ast(
            ObjectSignature(carrier=case.src_carrier),
            {"carrier": case.dst_carrier},
            "synth_u",
            max_hops=max_hops,
        )
        if expr is None:
            return False, "none", case.code
        tree = ast.parse(case.code, mode="eval")
        assert isinstance(tree.body, ast.Call) and tree.body.args
        tree.body.args[0] = elab._substitute_expr_placeholder(expr, tree.body.args[0])
        return True, f"coercion_{max_hops}h", ast.unparse(tree)

    if not enable_local_sig_patch:
        return False, "none", case.code

    tree = ast.parse(case.code, mode="eval")
    call = tree.body
    if not isinstance(call, ast.Call):
        return False, "none", case.code

    if case.known_kwargs and call.keywords:
        patched = False
        for kw in call.keywords:
            if not kw.arg or kw.arg in case.known_kwargs:
                continue
            # Match exact case-insensitive first, else unique edit-distance <= 2
            ci = [c for c in case.known_kwargs if c.lower() == kw.arg.lower()]
            if len(ci) == 1:
                kw.arg = ci[0]
                patched = True
                continue
            dists = sorted((_edit_distance(kw.arg.lower(), c.lower()), c) for c in case.known_kwargs)
            if dists and dists[0][0] <= 2 and (len(dists) == 1 or dists[0][0] < dists[1][0]):
                kw.arg = dists[0][1]
                patched = True
        return (True, "kwarg_unique_ed2", ast.unparse(tree)) if patched else (False, "none", case.code)

    if case.known_methods and isinstance(call.func, ast.Attribute):
        attr = call.func.attr
        if attr in case.known_methods:
            return True, "already_valid", case.code
        norm = attr.lower().replace("_", "")
        ci = [m for m in case.known_methods if m.lower().replace("_", "") == norm]
        if len(ci) == 1:
            call.func.attr = ci[0]
            return True, "method_norm_unique", ast.unparse(tree)
        # Strip optional leading "to" verb prefix only when normalized stem matches uniquely
        if norm.startswith("to") and len(norm) > 2:
            stem = norm[2:]
            st_hits = [m for m in case.known_methods if m.lower().replace("_", "") == stem]
            if len(st_hits) == 1:
                call.func.attr = st_hits[0]
                return True, "method_prefix_norm", ast.unparse(tree)
        dists = sorted((_edit_distance(attr.lower(), m.lower()), m) for m in case.known_methods)
        if dists and dists[0][0] <= 2 and (len(dists) == 1 or dists[0][0] < dists[1][0]):
            call.func.attr = dists[0][1]
            return True, "method_unique_ed2", ast.unparse(tree)
        return False, "none", case.code

    return False, "none", case.code


def main() -> int:
    lat, cg = _build_synthetic_universe()
    elab = BidirectionalElaborator(universe_index=None, coercion_graph=cg, lattice=lat)
    cases = _build_cases()
    configs = [
        ("baseline_1h", 1, False),
        ("khop_2h", 2, False),
        ("khop_2h_plus_local_sig", 2, True),
    ]
    summary: Dict[str, Any] = {}
    for name, max_h, sig_p in configs:
        t0 = time.perf_counter()
        pos_total = pos_ok = neg_total = neg_false_rep = 0
        by_cat: Dict[str, Dict[str, int]] = {}
        rows = []
        for c in cases:
            ok, kind, patched = _local_ast_patch(c, elab, max_hops=max_h, enable_local_sig_patch=sig_p)
            cs = by_cat.setdefault(c.category, {"ok": 0, "total": 0})
            cs["total"] += 1
            if ok:
                cs["ok"] += 1
            if c.expected_repaired:
                pos_total += 1
                if ok:
                    pos_ok += 1
            else:
                neg_total += 1
                if ok:
                    neg_false_rep += 1
            rows.append({**asdict(c), "repaired": ok, "patch_kind": kind, "patched_code": patched})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        summary[name] = {
            "max_hops": max_h,
            "local_sig_patch": sig_p,
            "pos_repaired": pos_ok,
            "pos_total": pos_total,
            "pos_repair_rate": round(pos_ok / max(1, pos_total), 4),
            "neg_false_repairs": neg_false_rep,
            "neg_total": neg_total,
            "neg_false_repair_rate": round(neg_false_rep / max(1, neg_total), 4),
            "mean_latency_ms": round(dt_ms / max(1, len(cases)), 4),
            "by_category": by_cat,
            "cases": rows,
        }
        print(
            f"[{name:24s}] auto-repair={pos_ok:2d}/{pos_total} ({100*pos_ok/pos_total:5.1f}%) | "
            f"false-repair={neg_false_rep}/{neg_total} ({100*neg_false_rep/neg_total:4.1f}%) | "
            f"mean={dt_ms/len(cases):.3f} ms"
        )
    out_p = HERE / "results_j2_e1.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
