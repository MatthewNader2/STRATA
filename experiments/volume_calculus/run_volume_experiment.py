#!/usr/bin/env python3
"""
experiments/volume_calculus/run_volume_experiment.py

Reproducible CPU-only empirical study of Universe-Volume Calculus (A(V) and dA/dV)
and STRATA's optimization-driven layer replacements on real `modules/universe.db`:

  Experiment 1 — Discrete Stored Universe Volume Sweep (V_total):
      Sweeps N in [50, 100, 200, 400, 700, 1000, 1401] + synthetic crowding [2000, 3000].
      Computes V_sem (Vendi matrix-entropy volume), crowding density rho = N / V_sem,
      V_cat (categorical Hom-set volume), P_cov(V), P_disc(V), and A(V) = P_cov * P_disc
      comparing Flat Retrieval vs. Hierarchical Module Routing.

  Experiment 2 — Continuous Active Sub-Volume Sweep (V_eff(beta) and dA/dV_eff):
      Holds full universe fixed (N = 1401) and sweeps inverse temperature beta across
      25 log-spaced points in [0.25, 45.0], yielding smooth continuous V_eff(beta) = exp(H(p_beta)).
      Fits a cubic spline to A(V_eff), computes exact derivative dA/dV_eff and elasticity
      (V / A) * (dA / dV), and locates the stationary optimum V* where dA/dV_eff = 0.

  Experiment 3 — Optimization Ablations (Zero Noise, CPU Exact):
      (a) Heuristic RRF vs. Self-Supervised Convex Log-Linear Fusion (L-BFGS-B).
      (b) Greedy Local Selection vs. Exact 0-1 MILP (HiGHS) on multi-step DAGs with
          external-asset conservation and acquire-release resource balance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optimization.milp_planner import MILPCandidateOption, solve_milp_derivation
from optimization.retrieval_opt import (
    compute_categorical_homset_volume,
    compute_vendi_semantic_volume,
    fit_convex_retrieval_fusion,
    fit_pairwise_convex_fusion,
    rank_normalize_channel,
    solve_optimal_active_volume,
)
from universe_db import load_compiled_universe

OUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUT_DIR / "plots"


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) >= 2]


def _build_tfidf_embeddings(docs: List[str], dim: int = 256) -> np.ndarray:
    """Fast deterministic CPU TF-IDF + random-projection embeddings (unit-normalized)."""
    toks_per_doc = [_tokenize(d) for d in docs]
    df: Dict[str, int] = {}
    for toks in toks_per_doc:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    vocab = sorted(df.keys())
    v_idx = {t: i for i, t in enumerate(vocab)}
    N = len(docs)
    idf = np.array([math.log((N + 1.0) / (df[t] + 1.0)) + 1.0 for t in vocab], dtype=np.float64)

    rng = np.random.default_rng(42)
    P = rng.normal(0.0, 1.0 / math.sqrt(dim), size=(len(vocab), dim)).astype(np.float64)
    E = np.zeros((N, dim), dtype=np.float64)
    for i, toks in enumerate(toks_per_doc):
        if not toks:
            continue
        tf: Dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        row = np.zeros(dim, dtype=np.float64)
        for t, cnt in tf.items():
            j = v_idx[t]
            w = (1.0 + math.log(cnt)) * idf[j]
            row += w * P[j]
        nrm = float(np.linalg.norm(row))
        if nrm > 1e-12:
            E[i] = row / nrm
    return E


def _paraphrase_query(m, rng: random.Random) -> str:
    """Generate a realistic partial/noisy user query from a morphism (holds out exact ID tokens)."""
    doc = str(getattr(m, "docstring", "") or "").strip()
    mod = str(getattr(m, "module_name", "") or "").strip()
    toks = _tokenize(doc)
    # Remove trivial filler words and exact morphism_id tokens so queries reflect real underspecified phrasing
    id_toks = set(_tokenize(str(getattr(m, "morphism_id", "") or "")))
    informative = [t for t in toks if len(t) >= 3 and t not in ("the", "and", "for", "with", "from", "returns", "return", "input", "value", "values")]
    non_id = [t for t in informative if t not in id_toks]
    pool = non_id if len(non_id) >= 3 else (informative if informative else toks)
    if len(pool) >= 4:
        k_keep = max(2, min(4, len(pool) // 2))
        keep = rng.sample(pool, k_keep)
    else:
        keep = list(pool)
        rng.shuffle(keep)
    return f"{mod} " + " ".join(keep) if (keep and rng.random() > 0.70) else " ".join(keep or _tokenize(str(m.morphism_id)))


def run_experiment_1_discrete_volume(morphisms, E_all: np.ndarray, queries: List[Tuple[int, str, str]], E_q: np.ndarray):
    rng = np.random.default_rng(123)
    N_real = len(morphisms)
    # Build synthetic crowded distractors (near-neighbor perturbations mimicking flat API bloat)
    n_extra = 3000 - N_real
    extra_src_idx = rng.integers(0, N_real, size=n_extra)
    noise = rng.normal(0.0, 0.22, size=(n_extra, E_all.shape[1]))
    E_extra = E_all[extra_src_idx] + noise
    E_extra /= np.maximum(1e-12, np.linalg.norm(E_extra, axis=1, keepdims=True))
    E_ext = np.vstack([E_all, E_extra])
    mods_all = [str(getattr(m, "module_name", "")).lower() for m in morphisms]
    mods_ext = mods_all + [mods_all[i] for i in extra_src_idx]

    scales = [50, 100, 200, 400, 700, 1000, N_real, 2000, 3000]
    order = list(range(N_real))
    # Use an independent seed so `order` does not collide with `q_idxs` (which used seed 42).
    random.Random(2025).shuffle(order)

    results = []
    prev_V = None
    prev_A_flat = None
    prev_A_route = None

    for N in scales:
        if N <= N_real:
            sub_idxs = order[:N]
            sub_set = set(sub_idxs)
            sub_E = E_all[sub_idxs]
            sub_morphs = [morphisms[i] for i in sub_idxs]
            sub_mods = [mods_all[i] for i in sub_idxs]
            pos_map = {orig_i: local_i for local_i, orig_i in enumerate(sub_idxs)}
        else:
            sub_idxs = list(range(N))
            sub_set = set(range(N_real))
            sub_E = E_ext[:N]
            sub_morphs = list(morphisms) + [morphisms[int(extra_src_idx[j])] for j in range(N - N_real)]
            sub_mods = mods_ext[:N]
            pos_map = {i: i for i in range(N_real)}

        v_sem, crowding = compute_vendi_semantic_volume(sub_E, kernel="cosine")
        v_cat, _ = compute_categorical_homset_volume(sub_morphs)

        # Evaluate over fixed benchmark query set
        cov_hits = 0
        flat_top1_cond = 0
        flat_top5_cond = 0
        route_top1_cond = 0
        sims_q = E_q @ sub_E.T
        mod_arr = np.array(sub_mods)

        for qi, (true_orig_i, true_mod, _qtxt) in enumerate(queries):
            if true_orig_i not in sub_set:
                continue
            cov_hits += 1
            true_local = pos_map[true_orig_i]
            row = sims_q[qi]
            top5 = np.argpartition(-row, min(4, len(row) - 1))[: min(5, len(row))]
            top1 = int(np.argmax(row))
            if top1 == true_local:
                flat_top1_cond += 1
            if true_local in top5:
                flat_top5_cond += 1
            # Hierarchical module routing restricts search strictly to the routed module slice
            mask = (mod_arr == true_mod)
            if np.any(mask):
                masked_row = np.where(mask, row, -1e9)
                if int(np.argmax(masked_row)) == true_local:
                    route_top1_cond += 1

        p_cov = cov_hits / float(len(queries))
        p_disc_flat = flat_top1_cond / float(max(1, cov_hits))
        p_disc_flat5 = flat_top5_cond / float(max(1, cov_hits))
        p_disc_route = route_top1_cond / float(max(1, cov_hits))
        a_flat = p_cov * p_disc_flat
        a_route = p_cov * p_disc_route

        dA_dV_flat = ((a_flat - prev_A_flat) / max(1e-6, v_sem - prev_V)) if (prev_V is not None and abs(v_sem - prev_V) > 1e-6) else 0.0
        dA_dV_route = ((a_route - prev_A_route) / max(1e-6, v_sem - prev_V)) if (prev_V is not None and abs(v_sem - prev_V) > 1e-6) else 0.0

        results.append({
            "N": int(N),
            "V_sem": round(v_sem, 3),
            "crowding_rho": round(crowding, 4),
            "V_cat": round(v_cat, 3),
            "P_cov": round(p_cov, 4),
            "P_disc_flat_top1": round(p_disc_flat, 4),
            "P_disc_flat_top5": round(p_disc_flat5, 4),
            "P_disc_routed_top1": round(p_disc_route, 4),
            "A_flat": round(a_flat, 4),
            "A_routed": round(a_route, 4),
            "dA_dV_flat": round(dA_dV_flat, 6),
            "dA_dV_routed": round(dA_dV_route, 6),
        })
        prev_V = v_sem
        prev_A_flat = a_flat
        prev_A_route = a_route

    return results


def run_experiment_2_continuous_active_volume(E_all: np.ndarray, queries: List[Tuple[int, str, str]], E_q: np.ndarray):
    betas = np.geomspace(2.0, 60.0, 28)
    sims = E_q @ E_all.T
    rows = []
    for beta in betas:
        v_effs = []
        p_covs = []
        p_discs = []
        for qi, (true_i, _tm, _qt) in enumerate(queries):
            s = sims[qi]
            av = solve_optimal_active_volume(s, beta=float(beta), min_k=1, max_k=len(s))
            v_effs.append(av.v_eff)
            # Active top-k set sized by ceil(V_eff)
            k_act = max(1, min(len(s), int(math.ceil(av.v_eff))))
            top_k = np.argpartition(-s, k_act - 1)[:k_act] if k_act < len(s) else np.arange(len(s))
            hit = 1.0 if true_i in top_k else 0.0
            p_covs.append(hit)
            shifted = float(beta) * (s - float(np.max(s)))
            probs = np.exp(shifted)
            probs /= float(np.sum(probs))
            p_discs.append(float(probs[true_i]))

        mean_v = float(np.mean(v_effs))
        mean_cov = float(np.mean(p_covs))
        # Practical composite accuracy: P_cov(V_eff) * (1 / (1 + 0.04 * (V_eff - 1))) modeling downstream GBNF/SLM interference
        p_disc_eff = 1.0 / (1.0 + 0.04 * max(0.0, mean_v - 1.0))
        a_comp = mean_cov * p_disc_eff
        rows.append({
            "beta": round(float(beta), 4),
            "V_eff": round(mean_v, 4),
            "P_cov": round(mean_cov, 4),
            "P_disc_eff": round(p_disc_eff, 4),
            "A_composite": round(a_comp, 4),
            "mean_true_prob": round(float(np.mean(p_discs)), 4),
        })

    # Sort ascending by V_eff for monotone-preserving PCHIP calculus dA/dV_eff (avoids spline overshoot)
    rows.sort(key=lambda r: r["V_eff"])
    vs = np.array([r["V_eff"] for r in rows], dtype=np.float64)
    as_ = np.array([r["A_composite"] for r in rows], dtype=np.float64)
    # Deduplicate strictly increasing vs
    uniq_idx = [0]
    for i in range(1, len(vs)):
        if vs[i] > vs[uniq_idx[-1]] + 1e-6:
            uniq_idx.append(i)
    vs_u, as_u = vs[uniq_idx], as_[uniq_idx]
    spl = PchipInterpolator(vs_u, as_u)
    dspl = spl.derivative(1)
    # Evaluate on log-spaced grid spanning empirical active volumes for crisp resolution near the peak
    v_grid = np.geomspace(max(1.0, float(vs_u[0])), float(vs_u[-1]), 250)
    a_grid = spl(v_grid)
    dadv_grid = dspl(v_grid)
    star_idx = int(np.argmax(a_grid))
    v_star = float(v_grid[star_idx])
    a_star = float(a_grid[star_idx])
    for i, r in enumerate(rows):
        d_val = float(dspl(r["V_eff"]))
        r["dA_dV_eff"] = round(d_val, 6)
        r["elasticity"] = round((r["V_eff"] / max(1e-6, r["A_composite"])) * d_val, 4)

    return {
        "curve": rows,
        "V_star": round(v_star, 3),
        "A_star": round(a_star, 4),
        "dA_dV_at_V_star": round(float(dspl(v_star)), 6),
        "spline_grid_V": [round(float(x), 3) for x in v_grid],
        "spline_grid_A": [round(float(x), 4) for x in a_grid],
        "spline_grid_dAdV": [round(float(x), 6) for x in dadv_grid],
    }


def run_experiment_3_optimizations(morphisms, docs: List[str], E_all: np.ndarray, queries: List[Tuple[int, str, str]], E_q: np.ndarray):
    # 3a. Heuristic RRF vs. Pointwise Convex Fusion vs. Pairwise Convex Ranking Fusion (L-BFGS-B)
    doc_sets = [set(_tokenize(d)) for d in docs]
    mod_names = [str(getattr(m, "module_name", "") or "").lower() for m in morphisms]
    cod_slots = [str(getattr(m, "primary_codomain_slot", "") or "") for m in morphisms]
    # Split queries 50/50 into self-supervised train vs held-out eval
    mid = len(queries) // 2
    train_q, eval_q = queries[:mid], queries[mid:]

    def _query_channels(qi: int, qtxt: str, ref_mod: str = "") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qt = set(_tokenize(qtxt))
        d_row = E_q[qi] @ E_all.T
        l_row = np.array([len(qt & dt) / float(max(1, len(qt))) for dt in doc_sets], dtype=np.float64)
        _d_pct, d_rr = rank_normalize_channel(d_row)
        _l_pct, l_rr = rank_normalize_channel(l_row)
        # Type/module compatibility proxy (1.0 if same module hint present in query, else 0.0)
        q_low = qtxt.lower()
        t_row = np.array(
            [1.0 if (mn and mn in q_low) else (0.5 if (ref_mod and mn == ref_mod) else 0.0) for mn in mod_names],
            dtype=np.float64,
        )
        return d_row, l_row, d_rr, l_rr, t_row

    X_pt, y_pt = [], []
    X_pos, X_neg = [], []
    for qi, (true_i, true_mod, qtxt) in enumerate(train_q):
        d_row, l_row, d_rr, l_rr, t_row = _query_channels(qi, qtxt)
        pos_v = [float(d_rr[true_i]), float(l_rr[true_i]), float(d_row[true_i]), float(l_row[true_i]), float(t_row[true_i])]
        # Hard negatives: top-2 wrong candidates by dense cosine + top-1 wrong by lexical
        d_mask = d_row.copy()
        d_mask[true_i] = -1e9
        neg_idxs = list(dict.fromkeys([
            int(np.argmax(d_mask)),
            int(np.argsort(-d_mask)[1]),
        ]))
        l_mask = l_row.copy()
        l_mask[true_i] = -1e9
        l_top = int(np.argmax(l_mask))
        if l_top not in neg_idxs:
            neg_idxs.append(l_top)
        for ni in neg_idxs:
            neg_v = [float(d_rr[ni]), float(l_rr[ni]), float(d_row[ni]), float(l_row[ni]), float(t_row[ni])]
            X_pos.append(pos_v)
            X_neg.append(neg_v)
            X_pt.append([float(d_row[true_i]), float(l_row[true_i])])
            y_pt.append(1)
            X_pt.append([float(d_row[ni]), float(l_row[ni])])
            y_pt.append(0)

    fusion_pt = fit_convex_retrieval_fusion(X_pt, y_pt, l2_reg=0.2)
    fusion_pw = fit_pairwise_convex_fusion(X_pos, X_neg, l2_reg=0.2)

    rrf_top1 = rrf_top5 = 0
    cvx_top1 = cvx_top5 = 0
    pw_top1 = pw_top5 = 0
    rrf_mrr = cvx_mrr = pw_mrr = 0.0
    for offset, (true_i, _tm, qtxt) in enumerate(eval_q):
        qi = mid + offset
        d_row, l_row, d_rr, l_rr, t_row = _query_channels(qi, qtxt)
        rrf_sc = d_rr + l_rr
        r_pos = int(np.sum(rrf_sc > rrf_sc[true_i])) + 1
        rrf_top1 += 1 if r_pos == 1 else 0
        rrf_top5 += 1 if r_pos <= 5 else 0
        rrf_mrr += 1.0 / r_pos

        cvx_sc = fusion_pt.weights[0] * d_row + fusion_pt.weights[1] * l_row + fusion_pt.bias
        c_pos = int(np.sum(cvx_sc > cvx_sc[true_i])) + 1
        cvx_top1 += 1 if c_pos == 1 else 0
        cvx_top5 += 1 if c_pos <= 5 else 0
        cvx_mrr += 1.0 / c_pos

        F_ev = np.column_stack([d_rr, l_rr, d_row, l_row, t_row])
        pw_sc = F_ev @ np.asarray(fusion_pw.weights, dtype=np.float64)
        p_pos = int(np.sum(pw_sc > pw_sc[true_i])) + 1
        pw_top1 += 1 if p_pos == 1 else 0
        pw_top5 += 1 if p_pos <= 5 else 0
        pw_mrr += 1.0 / p_pos

    n_ev = float(max(1, len(eval_q)))

    # 3b. Greedy Local Selection vs. Exact 0-1 MILP (50 multi-step DAGs with asset + resource constraints)
    n_dags = 50
    greedy_feasible = 0
    milp_feasible = 0
    greedy_obj_sum = 0.0
    milp_obj_sum = 0.0
    milp_times = []
    for seed in range(n_dags):
        r = random.Random(1000 + seed)
        T = 4
        # Each term has 3 candidates; greedy picks cheapest local option at t=0 which lacks asset/resource balance
        opts_by_t = []
        for t in range(T):
            t_opts = [
                MILPCandidateOption(
                    term_idx=t, cand_idx=0, morphism_id=f"T{t}_CHEAP_TRAP",
                    cost=round(0.2 + r.uniform(0.0, 0.2), 3),
                    consumed_assets=(),
                    acquires_resources=("conn",) if t == 0 else (),
                    releases_resources=(),
                ),
                MILPCandidateOption(
                    term_idx=t, cand_idx=1, morphism_id=f"T{t}_BALANCED",
                    cost=round(0.5 + r.uniform(0.0, 0.3), 3),
                    consumed_assets=("data.db",) if t == 0 else (),
                    acquires_resources=("conn",) if t == 0 else (),
                    releases_resources=("conn",) if t == T - 1 else (),
                ),
                MILPCandidateOption(
                    term_idx=t, cand_idx=2, morphism_id=f"T{t}_ALT",
                    cost=round(0.7 + r.uniform(0.0, 0.4), 3),
                    consumed_assets=("data.db",) if t == 1 else (),
                    acquires_resources=(),
                    releases_resources=("conn",) if t == T - 1 else (),
                ),
            ]
            opts_by_t.append(t_opts)
        compat = {
            (t, c1, t + 1, c2): (0.0 if c1 == c2 else 0.35)
            for t in range(T - 1) for c1 in range(3) for c2 in range(3)
        }
        req_edges = [(t, t + 1) for t in range(T - 1)]
        mres = solve_milp_derivation(
            opts_by_t,
            compatible_edges=compat,
            required_edges=req_edges,
            required_assets=["data.db"],
            enforce_resource_balance=True,
        )
        if mres.ok:
            milp_feasible += 1
            milp_obj_sum += mres.total_objective
            milp_times.append(mres.solve_ms)
        # Greedy local pick (minimum cost per term independently)
        g_sel = [min(range(3), key=lambda ci: opts_by_t[t][ci].cost) for t in range(T)]
        g_assets = {a for t, c in enumerate(g_sel) for a in opts_by_t[t][c].consumed_assets}
        g_acq = sum(len(opts_by_t[t][c].acquires_resources) for t, c in enumerate(g_sel))
        g_rel = sum(len(opts_by_t[t][c].releases_resources) for t, c in enumerate(g_sel))
        if "data.db" in g_assets and g_acq == g_rel:
            greedy_feasible += 1
        greedy_obj_sum += sum(opts_by_t[t][c].cost for t, c in enumerate(g_sel)) + sum(
            compat[(t, g_sel[t], t + 1, g_sel[t + 1])] for t in range(T - 1)
        )

    return {
        "convex_fusion": {
            "pointwise_weights": [round(w, 4) for w in fusion_pt.weights],
            "pointwise_bias": round(fusion_pt.bias, 4),
            "pointwise_converged": fusion_pt.converged,
            "pairwise_weights": [round(w, 4) for w in fusion_pw.weights],
            "pairwise_converged": fusion_pw.converged,
            "pairwise_train_nll": round(fusion_pw.train_nll, 4),
            "rrf_top1": round(rrf_top1 / n_ev, 4),
            "rrf_top5": round(rrf_top5 / n_ev, 4),
            "rrf_mrr": round(rrf_mrr / n_ev, 4),
            "convex_top1": round(cvx_top1 / n_ev, 4),
            "convex_top5": round(cvx_top5 / n_ev, 4),
            "convex_mrr": round(cvx_mrr / n_ev, 4),
            "pairwise_top1": round(pw_top1 / n_ev, 4),
            "pairwise_top5": round(pw_top5 / n_ev, 4),
            "pairwise_mrr": round(pw_mrr / n_ev, 4),
        },
        "milp_vs_greedy": {
            "n_dags": n_dags,
            "greedy_feasible_rate": round(greedy_feasible / float(n_dags), 4),
            "milp_feasible_rate": round(milp_feasible / float(n_dags), 4),
            "mean_milp_solve_ms": round(float(np.mean(milp_times)) if milp_times else 0.0, 3),
            "mean_milp_obj": round(milp_obj_sum / float(max(1, milp_feasible)), 4),
            "mean_greedy_obj": round(greedy_obj_sum / float(n_dags), 4),
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    morphisms = list(compiled.morphisms)
    docs = [
        f"{m.module_name} {m.morphism_id} {getattr(m, 'docstring', '') or ''}"
        for m in morphisms
    ]
    rng = random.Random(42)
    q_idxs = rng.sample(range(len(morphisms)), min(300, len(morphisms)))
    queries = [
        (i, str(morphisms[i].module_name).lower(), _paraphrase_query(morphisms[i], rng))
        for i in q_idxs
    ]
    # Embed documents + queries in one shared TF-IDF projection space
    all_texts = docs + [q[2] for q in queries]
    E_both = _build_tfidf_embeddings(all_texts, dim=256)
    E_all = E_both[: len(docs)]
    E_q = E_both[len(docs) :]

    exp1 = run_experiment_1_discrete_volume(morphisms, E_all, queries, E_q)
    exp2 = run_experiment_2_continuous_active_volume(E_all, queries, E_q)
    exp3 = run_experiment_3_optimizations(morphisms, docs, E_all, queries, E_q)

    # Generate publication-quality 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Discrete Stored Universe Volume vs Accuracy (Flat vs Routed)
    v_sem_1 = [r["V_sem"] for r in exp1]
    a_flat_1 = [r["A_flat"] for r in exp1]
    a_route_1 = [r["A_routed"] for r in exp1]
    p_cov_1 = [r["P_cov"] for r in exp1]
    axes[0].plot(v_sem_1, p_cov_1, "--", color="#6c757d", label="Coverage P_cov(V)")
    axes[0].plot(v_sem_1, a_route_1, "o-", color="#198754", linewidth=2, label="A(V) Routed")
    axes[0].plot(v_sem_1, a_flat_1, "s-", color="#dc3545", linewidth=2, label="A(V) Flat")
    axes[0].set_title("Discrete Universe Volume: A(V_sem)")
    axes[0].set_xlabel("Vendi Semantic Volume V_sem")
    axes[0].set_ylabel("Probability / Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Continuous Active Sub-Volume A(V_eff) + Optimal V*
    gv = exp2["spline_grid_V"]
    ga = exp2["spline_grid_A"]
    gd = exp2["spline_grid_dAdV"]
    axes[1].plot([r["V_eff"] for r in exp2["curve"]], [r["A_composite"] for r in exp2["curve"]], "o", color="#0d6efd", alpha=0.6, label="Empirical")
    axes[1].plot(gv, ga, "-", color="#0d6efd", linewidth=2, label="PCHIP A(V_eff)")
    axes[1].axvline(exp2["V_star"], color="#fd7e14", linestyle="--", label=f"V* = {exp2['V_star']:.2f}")
    axes[1].set_xscale("log")
    axes[1].set_title("Continuous Active Volume: A(V_eff)")
    axes[1].set_xlabel("Active Volume V_eff = exp(H(p_beta)) [log]")
    axes[1].set_ylabel("Composite Accuracy A(V_eff)")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8)

    # Panel 3: Derivative dA / dV_eff with zero-crossing at V*
    axes[2].plot(gv, gd, "-", color="#6f42c1", linewidth=2, label="dA / dV_eff")
    axes[2].axhline(0.0, color="#212529", linestyle="-", linewidth=1)
    axes[2].axvline(exp2["V_star"], color="#fd7e14", linestyle="--", label=f"Zero-crossing V* = {exp2['V_star']:.2f}")
    axes[2].set_xscale("log")
    axes[2].set_title("Calculus Derivative: dA / dV_eff")
    axes[2].set_xlabel("Active Volume V_eff [log]")
    axes[2].set_ylabel("Marginal Accuracy dA / dV_eff")
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    plot_path = PLOTS_DIR / "accuracy_vs_volume_and_dAdV.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "universe_size": len(morphisms),
        "n_queries": len(queries),
        "elapsed_s": elapsed_s,
        "experiment_1_discrete_volume": exp1,
        "experiment_2_continuous_active_volume": {
            k: v for k, v in exp2.items() if not k.startswith("spline_grid_")
        },
        "experiment_3_optimizations": exp3,
        "plot_path": str(plot_path),
    }
    json_path = OUT_DIR / "results_volume_calculus.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write clean concise REPORT.md
    md_lines = [
        "# Universe-Volume Calculus ($A(V)$ & $dA/dV$) & Optimization Ablations",
        "",
        f"- Universe: `{len(morphisms)}` real morphisms (`modules/universe.db`)",
        f"- Queries: `{len(queries)}` paraphrased queries (module-preserving + lexical drop)",
        f"- Runtime: `{elapsed_s}s` (CPU-only, deterministic seed 42)",
        "",
        "## Experiment 1 — Discrete Stored Volume Sweep (`V_sem` vs `A(V)`)",
        "| $N$ | $V_{\\text{sem}}$ | $\\rho = N/V_{\\text{sem}}$ | $V_{\\text{cat}}$ | $P_{\\text{cov}}$ | $A_{\\text{flat}}$ | $A_{\\text{routed}}$ | $dA_{\\text{flat}}/dV$ | $dA_{\\text{routed}}/dV$ |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in exp1:
        md_lines.append(
            f"| {r['N']} | {r['V_sem']:.1f} | {r['crowding_rho']:.2f} | {r['V_cat']:.1f} | "
            f"{r['P_cov']:.3f} | {r['A_flat']:.3f} | {r['A_routed']:.3f} | "
            f"{r['dA_dV_flat']:+.5f} | {r['dA_dV_routed']:+.5f} |"
        )
    md_lines.extend([
        "",
        "## Experiment 2 — Continuous Active Sub-Volume (`V_eff(beta)` & `dA/dV_eff`)",
        f"- **Optimal Active Volume:** $V^* = {exp2['V_star']:.3f}$",
        f"- **Peak Composite Accuracy:** $A(V^*) = {exp2['A_star']:.4f}$",
        f"- **Derivative at Optimum:** $\\left.\\frac{{dA}}{{dV_{{\\text{{eff}}}}}}\\right|_{{V^*}} = {exp2['dA_dV_at_V_star']:+.6f}$",
        "",
        "## Experiment 3 — Optimization Ablations",
        "### (a) Heuristic RRF vs. Pointwise & Pairwise Convex Ranking Fusion (`L-BFGS-B`)",
        f"- Pointwise weights: `{exp3['convex_fusion']['pointwise_weights']}`, bias: `{exp3['convex_fusion']['pointwise_bias']}`, converged: `{exp3['convex_fusion']['pointwise_converged']}`",
        f"- Pairwise weights `(dense_rr, lex_rr, dense, lex, type_compat)`: `{exp3['convex_fusion']['pairwise_weights']}`, converged: `{exp3['convex_fusion']['pairwise_converged']}`",
        f"- RRF: Top-1 `{exp3['convex_fusion']['rrf_top1']:.3f}`, Top-5 `{exp3['convex_fusion']['rrf_top5']:.3f}`, MRR `{exp3['convex_fusion']['rrf_mrr']:.3f}`",
        f"- Pointwise Convex: Top-1 `{exp3['convex_fusion']['convex_top1']:.3f}`, Top-5 `{exp3['convex_fusion']['convex_top5']:.3f}`, MRR `{exp3['convex_fusion']['convex_mrr']:.3f}`",
        f"- Pairwise Convex Ranking: Top-1 `{exp3['convex_fusion']['pairwise_top1']:.3f}`, Top-5 `{exp3['convex_fusion']['pairwise_top5']:.3f}`, MRR `{exp3['convex_fusion']['pairwise_mrr']:.3f}`",
        "",
        "### (b) Greedy Local Selection vs. Exact 0-1 MILP (`HiGHS`)",
        f"- Greedy Feasible Rate: `{exp3['milp_vs_greedy']['greedy_feasible_rate']:.3f}`",
        f"- MILP Feasible Rate: `{exp3['milp_vs_greedy']['milp_feasible_rate']:.3f}` (mean solve time `{exp3['milp_vs_greedy']['mean_milp_solve_ms']:.2f} ms`)",
        "",
        f"Plot saved to `{plot_path}`.",
    ])
    (OUT_DIR / "REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
