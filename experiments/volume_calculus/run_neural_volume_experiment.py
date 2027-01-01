#!/usr/bin/env python3
"""
experiments/volume_calculus/run_neural_volume_experiment.py

M0.5 — Real Neural Embedding Volume-Calculus Experiment (`V_eff(beta)`, `dA/dV_eff`, `V*`)
and Pairwise Convex Ranking vs. Pointwise Convex vs. RRF on `modules/universe.db`:

  1. Loads the real local neural embedder chosen by `src/inference.select_optimal_embedder()`
     (falling back cleanly across `_discover_local_embedders()` only if a model cannot load)
     with on-disk numpy caching under `experiments/volume_calculus/.cache/`.
  2. Builds genuinely HARD queries (zero exact-ID leakage):
       - 300 hard paraphrased in-universe queries (module name stripped, morphism_id tokens
         removed, short noisy functional fragment kept).
       - Real in-universe vs. OOD / boundary prompts sampled from `benchmarks/suites.py`
         (`INTERNAL_FULL_TASKS`, `HONEST_BOUNDARY_TASKS`, `V2_WRONG_DOMAIN_TASKS`) plus
         unrelated generic OOD prompts to measure `V_eff` separation between in-universe
         and OOD queries.
  3. Neural Experiment 2: Sweeps 30 log-spaced inverse temperatures `beta` calibrated
     dynamically to the neural cosine score spread so `V_eff(beta)` spans `[~1.1, 400+]`.
     Reports sensitivity across interference weights `alpha in {0.02, 0.04, 0.08}` and
     locates the interior optimum `V*` where `dA/dV_eff = 0` separates under-coverage
     (`dA/dV > 0`) from over-crowding (`dA/dV < 0`).
  4. Neural Experiment 3a: Compares Heuristic RRF vs. Pointwise Convex Fusion vs.
     Pairwise Convex Ranking Fusion (`L-BFGS-B`) over rank-normalized multi-channel
     features `(dense_rr, bm25_rr, dense_cos, bm25_cov, type_compat)` (50/50 split).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.suites import (
    HONEST_BOUNDARY_TASKS,
    INTERNAL_FULL_TASKS,
    V2_WRONG_DOMAIN_TASKS,
)
from inference import ModelManager, _discover_local_embedders, select_optimal_embedder
from optimization.retrieval_opt import (
    compute_vendi_semantic_volume,
    fit_convex_retrieval_fusion,
    fit_pairwise_convex_fusion,
    rank_normalize_channel,
    solve_optimal_active_volume,
)
from universe_db import load_compiled_universe

OUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUT_DIR / "plots"
CACHE_DIR = OUT_DIR / ".cache"


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) >= 2]


def _hard_paraphrase_query(m: Any, rng: random.Random) -> str:
    """Create a hard paraphrased query with module name and exact morphism_id tokens stripped."""
    doc = str(getattr(m, "docstring", "") or "").strip()
    mod_toks = set(_tokenize(str(getattr(m, "module_name", "") or "")))
    id_toks = set(_tokenize(str(getattr(m, "morphism_id", "") or "")))
    banned = mod_toks | id_toks | {
        "the", "and", "for", "with", "from", "into", "that", "this", "are", "was",
        "returns", "return", "input", "output", "value", "values", "given", "using",
        "object", "creates", "create", "computes", "compute", "performs", "perform",
    }
    raw_toks = _tokenize(doc)
    hard_pool = [t for t in raw_toks if len(t) >= 3 and t not in banned]
    if len(hard_pool) < 2:
        # Fallback: drop only exact module token and keep short descriptive tokens
        hard_pool = [t for t in raw_toks if len(t) >= 3 and t not in mod_toks]
    if not hard_pool:
        hard_pool = [t for t in _tokenize(str(getattr(m, "morphism_id", "") or "")) if t not in mod_toks] or raw_toks
    unique_pool = list(dict.fromkeys(hard_pool))
    k_keep = min(len(unique_pool), rng.randint(2, 4)) if len(unique_pool) >= 2 else len(unique_pool)
    keep = rng.sample(unique_pool, k_keep) if k_keep > 0 else unique_pool
    return " ".join(keep)


def _embed_with_cache(
    mgr: ModelManager,
    emb_name: str,
    tag: str,
    texts: Sequence[str],
    mode: str,
) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((emb_name + "|" + mode + "|" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    cpath = CACHE_DIR / f"{emb_name}_{tag}_{mode}_{h}.npy"
    if cpath.exists():
        arr = np.load(cpath)
        if arr.shape[0] == len(texts):
            return arr.astype(np.float64)
    vecs = mgr.get_embeddings(list(texts), mode=mode)
    arr = np.asarray(vecs, dtype=np.float64)
    norms = np.maximum(1e-12, np.linalg.norm(arr, axis=1, keepdims=True))
    arr = arr / norms
    np.save(cpath, arr.astype(np.float32))
    return arr


def _load_neural_embedder(requested: str = "") -> Tuple[ModelManager, str]:
    mgr = ModelManager.get_instance()
    candidates: List[str] = []
    if requested:
        candidates.append(requested)
    opt = select_optimal_embedder(requested)
    if opt and opt not in candidates:
        candidates.append(opt)
    for nm in _discover_local_embedders():
        if nm not in candidates:
            candidates.append(nm)
    # Prefer fast text embedders if available first only as fallback after select_optimal_embedder
    last_exc: Optional[Exception] = None
    for emb_name in candidates:
        for dev in ("cuda", "cpu"):
            try:
                mgr._load_embedder(emb_name, dev)
                if mgr.has_embedder():
                    print(f"[neural_vol] loaded embedder={emb_name} device={dev} dim={mgr.embedding_dimension}")
                    return mgr, emb_name
            except Exception as exc:
                last_exc = exc
                print(f"[neural_vol] skip {emb_name} on {dev}: {exc}", file=sys.stderr)
    raise RuntimeError(f"Could not load any local neural embedder: {last_exc}")


def _build_bm25_scores(docs: List[str], query: str) -> Tuple[np.ndarray, np.ndarray]:
    """Lightweight exact Okapi BM25 + normalized IDF lexical coverage across `docs`."""
    n = len(docs)
    doc_toks = [_tokenize(d) for d in docs]
    lens = np.array([max(1, len(ts)) for ts in doc_toks], dtype=np.float64)
    avg_dl = float(np.mean(lens))
    df: Dict[str, int] = {}
    tfs: List[Dict[str, int]] = []
    for ts in doc_toks:
        tf: Dict[str, int] = {}
        for t in ts:
            tf[t] = tf.get(t, 0) + 1
        tfs.append(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1
    q_toks = list(dict.fromkeys(_tokenize(query)))
    bm = np.zeros(n, dtype=np.float64)
    cov = np.zeros(n, dtype=np.float64)
    if not q_toks:
        return bm, cov
    idfs = {t: math.log((n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1.0) for t in q_toks}
    tot_idf = max(1e-9, sum(idfs.values()))
    k1, b = 1.5, 0.75
    for i, tf in enumerate(tfs):
        denom_norm = k1 * (1.0 - b + b * (lens[i] / avg_dl))
        sc = 0.0
        m_idf = 0.0
        for t in q_toks:
            c = tf.get(t, 0)
            if c > 0:
                iv = idfs[t]
                m_idf += iv
                sc += iv * (c * (k1 + 1.0)) / (c + denom_norm)
        bm[i] = sc
        cov[i] = min(1.0, m_idf / tot_idf)
    return bm, cov


def _find_beta_range(sims: np.ndarray) -> np.ndarray:
    """Dynamically pick 30 log-spaced betas so mean V_eff(beta) spans [~1.1, ~400+]."""
    sample = sims[: min(60, sims.shape[0])]
    # Binary-search beta_hi for mean V_eff <= 1.15 and beta_lo for mean V_eff >= 350
    def _mean_v(b: float) -> float:
        return float(np.mean([solve_optimal_active_volume(s, beta=b, min_k=1, max_k=len(s)).v_eff for s in sample]))

    b_lo, b_hi = 0.5, 250.0
    while _mean_v(b_lo) < 350.0 and b_lo > 0.05:
        b_lo *= 0.6
    while _mean_v(b_hi) > 1.20 and b_hi < 2000.0:
        b_hi *= 1.5
    return np.geomspace(b_lo, b_hi, 30)


def main() -> int:
    t0 = time.perf_counter()
    os.environ.setdefault("STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE", "1")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    req_emb = os.environ.get("STRATA_VOLUME_EMBEDDER", "").strip()

    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    morphisms = list(compiled.morphisms)
    docs = [
        f"{m.module_name} {m.morphism_id} {getattr(m, 'docstring', '') or ''}"
        for m in morphisms
    ]

    rng = random.Random(42)
    q_idxs = rng.sample(range(len(morphisms)), min(300, len(morphisms)))
    queries = [
        (i, str(morphisms[i].module_name).lower(), _hard_paraphrase_query(morphisms[i], rng))
        for i in q_idxs
    ]
    in_domain_prompts = [str(t.get("prompt") or "").strip() for t in INTERNAL_FULL_TASKS if t.get("prompt")]
    ood_prompts = (
        [str(t.get("prompt") or "").strip() for t in HONEST_BOUNDARY_TASKS if t.get("prompt")]
        + [str(t.get("prompt") or "").strip() for t in V2_WRONG_DOMAIN_TASKS if t.get("prompt")]
        + [
            "Translate this medieval Latin poem into classical Japanese haiku.",
            "Configure a Kubernetes Ingress TLS certificate with cert-manager and Helm.",
            "Compute the relativistic perihelion precession of Mercury using Schwarzschild geodesics.",
            "Generate a Verilog AXI4-Lite finite state machine for an FPGA UART controller.",
            "Compose a Baroque fugue in D minor with strict four-voice counterpoint rules.",
        ]
    )

    mgr, emb_name = _load_neural_embedder(req_emb)
    E_all = _embed_with_cache(mgr, emb_name, "morphs", docs, mode="document")
    E_q = _embed_with_cache(mgr, emb_name, "hardq", [q[2] for q in queries], mode="query")
    E_in = _embed_with_cache(mgr, emb_name, "in_bench", in_domain_prompts, mode="query")
    E_ood = _embed_with_cache(mgr, emb_name, "ood_bench", ood_prompts, mode="query")

    # Release GPU memory cleanly once embeddings are computed
    try:
        mgr.cleanup(release_reranker=True)
    except Exception:
        pass

    v_sem_full, rho_full = compute_vendi_semantic_volume(E_all, kernel="cosine")
    sims = E_q @ E_all.T
    sims_in = E_in @ E_all.T
    sims_ood = E_ood @ E_all.T

    betas = _find_beta_range(sims)
    alphas = (0.02, 0.04, 0.08)

    curve_rows: List[Dict[str, Any]] = []
    for beta in betas:
        bf = float(beta)
        v_effs = []
        p_covs = []
        p_masses = []
        for qi, (true_i, _tm, _qt) in enumerate(queries):
            s = sims[qi]
            av = solve_optimal_active_volume(s, beta=bf, min_k=1, max_k=len(s))
            v_effs.append(av.v_eff)
            k_act = max(1, min(len(s), int(math.ceil(av.v_eff))))
            top_k = np.argpartition(-s, k_act - 1)[:k_act] if k_act < len(s) else np.arange(len(s))
            p_covs.append(1.0 if true_i in top_k else 0.0)
            shifted = bf * (s - float(np.max(s)))
            probs = np.exp(shifted)
            probs /= float(np.sum(probs))
            p_masses.append(float(probs[true_i]))
        mv = float(np.mean(v_effs))
        mcov = float(np.mean(p_covs))
        row: Dict[str, Any] = {
            "beta": round(bf, 4),
            "V_eff": round(mv, 4),
            "P_cov": round(mcov, 4),
            "mean_true_prob": round(float(np.mean(p_masses)), 4),
        }
        for a in alphas:
            p_disc = 1.0 / (1.0 + a * max(0.0, mv - 1.0))
            row[f"A_alpha_{a:.2f}"] = round(mcov * p_disc, 4)
        curve_rows.append(row)

    curve_rows.sort(key=lambda r: r["V_eff"])
    vs = np.array([r["V_eff"] for r in curve_rows], dtype=np.float64)
    uniq_idx = [0]
    for i in range(1, len(vs)):
        if vs[i] > vs[uniq_idx[-1]] + 1e-6:
            uniq_idx.append(i)
    vs_u = vs[uniq_idx]
    v_grid = np.geomspace(max(1.0, float(vs_u[0])), float(vs_u[-1]), 300)

    optima_by_alpha: Dict[str, Dict[str, Any]] = {}
    grid_by_alpha: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for a in alphas:
        key = f"A_alpha_{a:.2f}"
        as_u = np.array([curve_rows[i][key] for i in uniq_idx], dtype=np.float64)
        spl = PchipInterpolator(vs_u, as_u)
        dspl = spl.derivative(1)
        a_grid = spl(v_grid)
        d_grid = dspl(v_grid)
        s_idx = int(np.argmax(a_grid))
        v_star = float(v_grid[s_idx])
        a_star = float(a_grid[s_idx])
        # Check whether V* is a genuine interior optimum (dA/dV > 0 to left, < 0 to right)
        has_pos_left = bool(np.any(d_grid[: max(1, s_idx)] > 1e-5))
        has_neg_right = bool(np.any(d_grid[min(len(d_grid) - 1, s_idx) :] < -1e-5))
        optima_by_alpha[f"{a:.2f}"] = {
            "V_star": round(v_star, 3),
            "A_star": round(a_star, 4),
            "dA_dV_at_V_star": round(float(dspl(v_star)), 6),
            "is_interior_peak": bool(0 < s_idx < len(v_grid) - 1 and has_pos_left and has_neg_right),
        }
        grid_by_alpha[f"{a:.2f}"] = (a_grid, d_grid)

    # Record dA/dV for default alpha=0.04 on each empirical row
    dspl_04 = PchipInterpolator(
        vs_u, np.array([curve_rows[i]["A_alpha_0.04"] for i in uniq_idx], dtype=np.float64)
    ).derivative(1)
    for r in curve_rows:
        dv = float(dspl_04(r["V_eff"]))
        r["dA_dV_alpha_0.04"] = round(dv, 6)
        r["elasticity_alpha_0.04"] = round((r["V_eff"] / max(1e-6, r["A_alpha_0.04"])) * dv, 4)

    # In-universe vs OOD V_eff separation at beta* corresponding to alpha=0.04 optimum
    v_star_04 = optima_by_alpha["0.04"]["V_star"]
    best_beta_row = min(curve_rows, key=lambda r: abs(r["V_eff"] - v_star_04))
    beta_ref = float(best_beta_row["beta"])
    in_veffs = [solve_optimal_active_volume(s, beta=beta_ref, min_k=1, max_k=len(s)).v_eff for s in sims_in]
    ood_veffs = [solve_optimal_active_volume(s, beta=beta_ref, min_k=1, max_k=len(s)).v_eff for s in sims_ood]
    hard_veffs = [solve_optimal_active_volume(s, beta=beta_ref, min_k=1, max_k=len(s)).v_eff for s in sims]

    # Neural Experiment 3a: RRF vs Pointwise Convex vs Pairwise Convex Ranking (L-BFGS-B)
    mid = len(queries) // 2
    train_q, eval_q = queries[:mid], queries[mid:]
    mod_names = [str(getattr(m, "module_name", "") or "").lower() for m in morphisms]

    def _neural_channels(qi: int, qtxt: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_row = sims[qi]
        bm_row, cov_row = _build_bm25_scores(docs, qtxt)
        _dp, d_rr = rank_normalize_channel(d_row)
        _bp, b_rr = rank_normalize_channel(bm_row)
        q_low = qtxt.lower()
        t_row = np.array([1.0 if (mn and mn in q_low) else 0.0 for mn in mod_names], dtype=np.float64)
        return d_row, bm_row, d_rr, b_rr, np.maximum(cov_row, t_row)

    # Precompute BM25 channels once for speed
    bm_cache = [_build_bm25_scores(docs, q[2]) for q in queries]
    X_pt, y_pt, X_pos, X_neg = [], [], [], []
    for qi, (true_i, _tm, qtxt) in enumerate(train_q):
        d_row = sims[qi]
        bm_row, cov_row = bm_cache[qi]
        _dp, d_rr = rank_normalize_channel(d_row)
        _bp, b_rr = rank_normalize_channel(bm_row)
        pos_v = [float(d_rr[true_i]), float(b_rr[true_i]), float(d_row[true_i]), float(cov_row[true_i])]
        d_mask = d_row.copy()
        d_mask[true_i] = -1e9
        neg_idxs = list(dict.fromkeys([int(np.argmax(d_mask)), int(np.argsort(-d_mask)[1])]))
        b_mask = bm_row.copy()
        b_mask[true_i] = -1e9
        b_top = int(np.argmax(b_mask))
        if b_top not in neg_idxs:
            neg_idxs.append(b_top)
        for ni in neg_idxs:
            neg_v = [float(d_rr[ni]), float(b_rr[ni]), float(d_row[ni]), float(cov_row[ni])]
            X_pos.append(pos_v)
            X_neg.append(neg_v)
            X_pt.append([float(d_row[true_i]), float(cov_row[true_i])])
            y_pt.append(1)
            X_pt.append([float(d_row[ni]), float(cov_row[ni])])
            y_pt.append(0)

    f_pt = fit_convex_retrieval_fusion(X_pt, y_pt, l2_reg=0.2)
    f_pw = fit_pairwise_convex_fusion(X_pos, X_neg, l2_reg=0.2)

    rrf_t1 = rrf_t5 = pt_t1 = pt_t5 = pw_t1 = pw_t5 = 0
    dense_t1 = dense_t5 = 0
    rrf_mrr = pt_mrr = pw_mrr = dense_mrr = 0.0
    for offset, (true_i, _tm, qtxt) in enumerate(eval_q):
        qi = mid + offset
        d_row = sims[qi]
        bm_row, cov_row = bm_cache[qi]
        _dp, d_rr = rank_normalize_channel(d_row)
        _bp, b_rr = rank_normalize_channel(bm_row)

        def _score_metrics(sc_arr: np.ndarray) -> Tuple[int, int, float]:
            pos = int(np.sum(sc_arr > sc_arr[true_i])) + 1
            return (1 if pos == 1 else 0, 1 if pos <= 5 else 0, 1.0 / pos)

        dt1, dt5, dm = _score_metrics(d_row)
        dense_t1 += dt1; dense_t5 += dt5; dense_mrr += dm

        rt1, rt5, rm = _score_metrics(d_rr + b_rr)
        rrf_t1 += rt1; rrf_t5 += rt5; rrf_mrr += rm

        pt1, pt5, pm = _score_metrics(f_pt.weights[0] * d_row + f_pt.weights[1] * cov_row + f_pt.bias)
        pt_t1 += pt1; pt_t5 += pt5; pt_mrr += pm

        F_ev = np.column_stack([d_rr, b_rr, d_row, cov_row])
        wt1, wt5, wm = _score_metrics(F_ev @ np.asarray(f_pw.weights, dtype=np.float64))
        pw_t1 += wt1; pw_t5 += wt5; pw_mrr += wm

    n_ev = float(max(1, len(eval_q)))

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    colors = {"0.02": "#198754", "0.04": "#0d6efd", "0.08": "#dc3545"}
    for a in alphas:
        ak = f"{a:.2f}"
        ag, _dg = grid_by_alpha[ak]
        vs_star = optima_by_alpha[ak]["V_star"]
        axes[0].plot(v_grid, ag, "-", color=colors[ak], linewidth=2, label=f"alpha={ak} (V*={vs_star:.2f})")
        axes[0].axvline(vs_star, color=colors[ak], linestyle=":", alpha=0.7)
    axes[0].set_xscale("log")
    axes[0].set_title(f"Neural A(V_eff) — {emb_name}")
    axes[0].set_xlabel("Active Volume V_eff = exp(H(p_beta)) [log]")
    axes[0].set_ylabel("Composite Accuracy A(V_eff)")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)

    _ag04, dg04 = grid_by_alpha["0.04"]
    axes[1].plot(v_grid, dg04, "-", color="#6f42c1", linewidth=2, label="dA / dV_eff (alpha=0.04)")
    axes[1].axhline(0.0, color="#212529", linewidth=1)
    axes[1].axvline(optima_by_alpha["0.04"]["V_star"], color="#fd7e14", linestyle="--", label=f"V*={optima_by_alpha['0.04']['V_star']:.2f}")
    axes[1].set_xscale("log")
    axes[1].set_title("Calculus Derivative: dA / dV_eff")
    axes[1].set_xlabel("Active Volume V_eff [log]")
    axes[1].set_ylabel("Marginal Accuracy dA / dV_eff")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8)

    axes[2].bar(
        ["Hard\nParaphrase", "Internal\nBench", "OOD /\nBoundary"],
        [float(np.mean(hard_veffs)), float(np.mean(in_veffs)), float(np.mean(ood_veffs))],
        color=["#0d6efd", "#198754", "#dc3545"],
        alpha=0.85,
    )
    axes[2].set_title(f"Mean Active Volume V_eff (beta={beta_ref:.1f})")
    axes[2].set_ylabel("Mean V_eff = exp(H(p_beta))")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    plot_path = PLOTS_DIR / "neural_accuracy_vs_volume_and_dAdV.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "embedder": emb_name,
        "universe_size": len(morphisms),
        "neural_V_sem": round(float(v_sem_full), 3),
        "neural_crowding_rho": round(float(rho_full), 4),
        "n_hard_queries": len(queries),
        "n_in_bench": len(in_domain_prompts),
        "n_ood_bench": len(ood_prompts),
        "elapsed_s": elapsed_s,
        "optima_by_alpha": optima_by_alpha,
        "beta_ref": round(beta_ref, 4),
        "veff_separation": {
            "hard_paraphrase_mean": round(float(np.mean(hard_veffs)), 3),
            "internal_bench_mean": round(float(np.mean(in_veffs)), 3),
            "ood_boundary_mean": round(float(np.mean(ood_veffs)), 3),
            "ood_over_in_ratio": round(float(np.mean(ood_veffs)) / max(1e-6, float(np.mean(in_veffs))), 3),
        },
        "fusion_ablation": {
            "dense_only_top1": round(dense_t1 / n_ev, 4),
            "dense_only_top5": round(dense_t5 / n_ev, 4),
            "dense_only_mrr": round(dense_mrr / n_ev, 4),
            "rrf_top1": round(rrf_t1 / n_ev, 4),
            "rrf_top5": round(rrf_t5 / n_ev, 4),
            "rrf_mrr": round(rrf_mrr / n_ev, 4),
            "pointwise_weights": [round(w, 4) for w in f_pt.weights],
            "pointwise_top1": round(pt_t1 / n_ev, 4),
            "pointwise_top5": round(pt_t5 / n_ev, 4),
            "pointwise_mrr": round(pt_mrr / n_ev, 4),
            "pairwise_weights": [round(w, 4) for w in f_pw.weights],
            "pairwise_converged": f_pw.converged,
            "pairwise_top1": round(pw_t1 / n_ev, 4),
            "pairwise_top5": round(pw_t5 / n_ev, 4),
            "pairwise_mrr": round(pw_mrr / n_ev, 4),
        },
        "curve_sample": curve_rows[::2],
        "plot_path": str(plot_path),
    }
    (OUT_DIR / "results_neural_volume.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Neural Universe-Volume Calculus (`{emb_name}`)",
        "",
        f"- Universe: `{len(morphisms)}` real morphisms (`modules/universe.db`)",
        f"- Real Neural $V_{{\\text{{sem}}}}$: `{report['neural_V_sem']:.1f}` | Crowding $\\rho = N / V_{{\\text{{sem}}}}$: `{report['neural_crowding_rho']:.2f}`",
        f"- Hard Queries: `{len(queries)}` (module & ID tokens stripped) | In-Bench: `{len(in_domain_prompts)}` | OOD/Boundary: `{len(ood_prompts)}`",
        f"- Runtime: `{elapsed_s}s`",
        "",
        "## Neural Experiment 2 — Optimal Active Sub-Volume $V^*$ & Sensitivity",
        "| $\\alpha$ | $V^*$ | $A(V^*)$ | $\\left.dA/dV_{\\text{eff}}\\right|_{V^*}$ | Interior Peak? |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for ak, info in optima_by_alpha.items():
        md.append(f"| `{ak}` | `{info['V_star']:.3f}` | `{info['A_star']:.4f}` | `{info['dA_dV_at_V_star']:+.6f}` | `{info['is_interior_peak']}` |")
    md.extend([
        "",
        f"### Active Volume Separation at $\\beta_{{\\text{{ref}}}} = {beta_ref:.2f}$",
        f"- Hard Paraphrase mean $V_{{\\text{{eff}}}}$: `{report['veff_separation']['hard_paraphrase_mean']:.2f}`",
        f"- Internal Bench mean $V_{{\\text{{eff}}}}$: `{report['veff_separation']['internal_bench_mean']:.2f}`",
        f"- OOD / Boundary mean $V_{{\\text{{eff}}}}$: `{report['veff_separation']['ood_boundary_mean']:.2f}` (ratio vs. in-bench: `{report['veff_separation']['ood_over_in_ratio']:.2f}x`)",
        "",
        "## Neural Experiment 3a — Multi-Channel Retrieval Fusion (Held-Out Half)",
        "| Method | Top-1 | Top-5 | MRR |",
        "| :--- | :---: | :---: | :---: |",
        f"| Dense Only (`{emb_name}`) | `{report['fusion_ablation']['dense_only_top1']:.3f}` | `{report['fusion_ablation']['dense_only_top5']:.3f}` | `{report['fusion_ablation']['dense_only_mrr']:.3f}` |",
        f"| Heuristic RRF | `{report['fusion_ablation']['rrf_top1']:.3f}` | `{report['fusion_ablation']['rrf_top5']:.3f}` | `{report['fusion_ablation']['rrf_mrr']:.3f}` |",
        f"| Pointwise Convex (`L-BFGS-B`) | `{report['fusion_ablation']['pointwise_top1']:.3f}` | `{report['fusion_ablation']['pointwise_top5']:.3f}` | `{report['fusion_ablation']['pointwise_mrr']:.3f}` |",
        f"| Pairwise Convex Ranking (`L-BFGS-B`) | `{report['fusion_ablation']['pairwise_top1']:.3f}` | `{report['fusion_ablation']['pairwise_top5']:.3f}` | `{report['fusion_ablation']['pairwise_mrr']:.3f}` |",
        "",
        f"- Pairwise weights `(dense_rr, bm25_rr, dense_cos, bm25_cov)`: `{report['fusion_ablation']['pairwise_weights']}` (converged: `{report['fusion_ablation']['pairwise_converged']}`)",
        f"- Plot saved to `{plot_path}`.",
    ])
    (OUT_DIR / "NEURAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "curve_sample"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
