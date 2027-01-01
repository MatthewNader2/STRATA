#!/usr/bin/env python3
"""
experiments/followup_suite/exp_f6_real_library_subnamespaces.py

F6 — Real Complete-Library Sub-Namespace Partitioning on `pandas` (244) & `numpy` (187)
using REAL cached `embeddinggemma-300m` embeddings (zero manifest edits!):
Measures per-slice V_sem, crowding rho, and held-out Top-1 / Top-5 / MRR comparing:
  1. Flat library search
  2. Top-2 routed sub-namespace tree (centroid cosine routing, NO oracle!)
  3. Oracle sub-namespace tree (upper bound showing routing headroom)
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
INFO_DIR = ROOT / "experiments" / "info_theory"
for _p in (str(ROOT), str(SRC), str(INFO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_embedders_fano_capacity import _cache_key, _try_load_cache, build_shared_dataset
from optimization.retrieval_opt import compute_vendi_semantic_volume

# Strictly experiment-local functional partitions derived from official library API semantics
_PANDAS_RULES = [
    ("io", ("read_", "to_csv", "to_sql", "to_json", "to_parquet", "to_excel", "to_dict", "to_list", "to_records", "to_pickle", "to_numpy")),
    ("merge_reshape", ("merge", "join", "concat", "pivot", "melt", "stack", "unstack", "explode", "crosstab", "get_dummies", "transpose")),
    ("groupby_window", ("groupby", "agg", "transform", "rolling", "expanding", "ewm", "resample", "shift", "diff", "pct_change")),
    ("indexing", ("loc", "iloc", "at", "iat", "query", "filter", "select_dtypes", "xs", "take", "head", "tail", "sample", "set_index", "reset_index", "reindex", "sort_")),
    ("datetime_str", ("to_datetime", "date_range", "dt_", "str_", "strftime", "timedelta", "period", "regex", "split", "replace", "lower", "upper", "strip", "contains")),
    ("clean_mutate", ("dropna", "fillna", "isna", "notna", "duplicated", "drop_duplicates", "drop", "rename", "assign", "astype", "clip", "insert", "pop", "copy", "apply", "map")),
    ("stats_math", ("mean", "median", "sum", "std", "var", "min", "max", "quantile", "describe", "corr", "cov", "count", "nunique", "value_counts", "rank", "cumsum", "cumprod", "hist", "plot", "boxplot")),
]

_NUMPY_RULES = [
    ("linalg", ("linalg", "svd", "eig", "inv", "det", "norm", "solve", "qr", "cholesky", "matmul", "dot", "inner", "outer", "einsum", "kron", "trace")),
    ("fft", ("fft", "rfft", "ifft", "irfft", "fftfreq", "fftshift")),
    ("random", ("random", "rand", "randn", "randint", "choice", "normal", "uniform", "shuffle", "permutation", "seed", "default_rng")),
    ("creation", ("zeros", "ones", "empty", "full", "arange", "linspace", "logspace", "eye", "identity", "diag", "meshgrid", "asarray", "array", "frombuffer", "copy")),
    ("shape_index", ("reshape", "ravel", "flatten", "transpose", "swapaxes", "moveaxis", "squeeze", "expand_dims", "concatenate", "stack", "vstack", "hstack", "split", "tile", "repeat", "where", "argwhere", "nonzero", "take", "put", "slice", "pad", "flip", "roll")),
    ("stats_sort", ("mean", "median", "std", "var", "sum", "prod", "min", "max", "argmin", "argmax", "sort", "argsort", "unique", "bincount", "histogram", "percentile", "quantile", "corrcoef", "cov", "cumsum", "cumprod", "nanmean", "nansum")),
    ("math_ufunc", ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "exp", "log", "sqrt", "abs", "power", "round", "floor", "ceil", "clip", "sign", "mod", "add", "sub", "mul", "div", "allclose", "isclose", "isnan", "isinf", "logical", "bitwise")),
    ("io_misc", ("save", "load", "savetxt", "loadtxt", "genfromtxt")),
]


def _classify(mid: str, doc: str, rules) -> str:
    txt = f"{mid} {doc}".lower()
    for ns, kws in rules:
        if any(kw in mid.lower() for kw in kws):
            return ns
    for ns, kws in rules:
        if any(re.search(rf"\b{re.escape(kw.strip('_'))}", txt) for kw in kws):
            return ns
    return "other"


def run_f6() -> Dict[str, Any]:
    emb_nm = "embeddinggemma-300m"
    morphisms, docs, _sigs, q_idxs, q_texts, _in_p, _ood_p = build_shared_dataset()
    E_d = _try_load_cache(_cache_key(emb_nm, "morphs", "document", docs), len(docs))
    E_q = _try_load_cache(_cache_key(emb_nm, "hardq", "query", q_texts), len(q_texts))
    if E_d is None or E_q is None:
        raise RuntimeError(f"Missing cached embeddings for {emb_nm}.")

    results: Dict[str, Any] = {}
    for mod_name, rules in (("pandas", _PANDAS_RULES), ("numpy", _NUMPY_RULES)):
        mod_idxs = [i for i, m in enumerate(morphisms) if str(m.module_name).lower() == mod_name]
        E_m = E_d[mod_idxs]
        v_flat, rho_flat = compute_vendi_semantic_volume(E_m, kernel="cosine")
        ns_labels = [_classify(str(morphisms[i].morphism_id), str(getattr(morphisms[i], "docstring", "")), rules) for i in mod_idxs]
        unique_ns = sorted(set(ns_labels))

        # Per-sub-namespace V_sem & crowding rho
        ns_stats = {}
        centroids = {}
        for ns in unique_ns:
            sub_local = [k for k, lbl in enumerate(ns_labels) if lbl == ns]
            sub_E = E_m[sub_local]
            vs, rh = compute_vendi_semantic_volume(sub_E, kernel="cosine")
            c_vec = np.mean(sub_E, axis=0)
            c_vec /= max(1e-12, float(np.linalg.norm(c_vec)))
            centroids[ns] = c_vec
            ns_stats[ns] = {"N": len(sub_local), "V_sem": round(vs, 2), "crowding_rho": round(rh, 2)}

        # Mean slice crowding (weighted by slice size)
        mean_slice_rho = sum(v["N"] * v["crowding_rho"] for v in ns_stats.values()) / float(max(1, len(mod_idxs)))
        global_to_local = {gi: li for li, gi in enumerate(mod_idxs)}

        # Evaluate on hard queries belonging to this library
        q_pairs = [(qi, global_to_local[g]) for qi, g in enumerate(q_idxs) if g in global_to_local]
        flat_t1 = route2_t1 = oracle_t1 = 0
        flat_mrr = route2_mrr = oracle_mrr = 0.0
        route2_recall = 0

        for qi, g_local in q_pairs:
            qv = E_q[qi]
            sims = E_m @ qv
            # 1. Flat
            pos_f = int(np.sum(sims > sims[g_local])) + 1
            flat_t1 += 1 if pos_f == 1 else 0
            flat_mrr += 1.0 / float(pos_f)

            # 2. Top-2 centroid-routed sub-namespace tree (realistic non-oracle!)
            ns_scores = sorted(((float(np.dot(qv, centroids[ns])), ns) for ns in unique_ns), reverse=True)
            top2_ns = {ns for _sc, ns in ns_scores[:2]}
            gold_ns = ns_labels[g_local]
            if gold_ns in top2_ns:
                route2_recall += 1
            mask_r2 = np.array([lbl in top2_ns for lbl in ns_labels])
            sims_r2 = np.where(mask_r2, sims, -1e9)
            pos_r2 = int(np.sum(sims_r2 > sims_r2[g_local])) + 1 if gold_ns in top2_ns else len(mod_idxs)
            route2_t1 += 1 if (gold_ns in top2_ns and int(np.argmax(sims_r2)) == g_local) else 0
            route2_mrr += (1.0 / float(pos_r2)) if gold_ns in top2_ns else 0.0

            # 3. Oracle sub-namespace (upper bound)
            mask_or = np.array([lbl == gold_ns for lbl in ns_labels])
            sims_or = np.where(mask_or, sims, -1e9)
            pos_or = int(np.sum(sims_or > sims_or[g_local])) + 1
            oracle_t1 += 1 if pos_or == 1 else 0
            oracle_mrr += 1.0 / float(pos_or)

        nq = float(max(1, len(q_pairs)))
        results[mod_name] = {
            "N": len(mod_idxs),
            "n_sub_namespaces": len(unique_ns),
            "n_eval_queries": len(q_pairs),
            "flat_V_sem": round(v_flat, 2),
            "flat_crowding_rho": round(rho_flat, 2),
            "mean_slice_crowding_rho": round(mean_slice_rho, 2),
            "crowding_reduction_x": round(rho_flat / max(1e-6, mean_slice_rho), 2),
            "flat_top1": round(flat_t1 / nq, 4),
            "flat_mrr": round(flat_mrr / nq, 4),
            "top2_routed_recall": round(route2_recall / nq, 4),
            "top2_routed_top1": round(route2_t1 / nq, 4),
            "top2_routed_mrr": round(route2_mrr / nq, 4),
            "oracle_subns_top1": round(oracle_t1 / nq, 4),
            "oracle_subns_mrr": round(oracle_mrr / nq, 4),
            "slices": ns_stats,
        }
    return {"embedder": emb_nm, "libraries": results}


if __name__ == "__main__":
    print(json.dumps(run_f6(), indent=2))
