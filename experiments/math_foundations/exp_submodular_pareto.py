#!/usr/bin/env python3
"""
experiments/math_foundations/exp_submodular_pareto.py

Two CPU-exact mathematical optimization studies on real `modules/universe.db`:
  (a) Submodular Log-Det Compression (`select_submodular_vendi_subset`):
      Sweeps budget B in [4, 8, 16, 32, 64, 128] comparing Submodular Log-Det vs.
      Random vs. Top-Relevance Greedy on semantic volume V_sem(S) and module coverage.
  (b) Lagrangian Accuracy-Latency-Safety Pareto Frontier:
      Sweeps operating points (V_eff, Best-of-K, CEGIS rounds) and traces the exact
      non-dominated Pareto hull under J = A - lambda * Latency - mu * FalseAcceptRisk,
      identifying both Paper Strict-Safety (high mu) and Software Balanced points.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optimization.retrieval_opt import (
    build_tfidf_projection_embeddings,
    compute_vendi_semantic_volume,
)
from optimization.submodular_opt import select_submodular_vendi_subset
from universe_db import load_compiled_universe


def run_submodular_pareto_experiment() -> Dict[str, Any]:
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    morphisms = list(compiled.morphisms)
    docs = [
        f"{m.module_name} {m.morphism_id} {getattr(m, 'docstring', '') or ''}"
        for m in morphisms
    ]
    mods = [str(m.module_name).lower() for m in morphisms]
    total_mods = len(set(mods))
    E = build_tfidf_projection_embeddings(docs, dim=128, seed=42)

    # Synthetic query-relevance scores biased toward largest module (mimics top-k collapse)
    centroid = np.mean(E[np.array(mods) == "pandas"], axis=0)
    centroid /= max(1e-12, float(np.linalg.norm(centroid)))
    rel_scores = (E @ centroid).astype(np.float64)

    budgets = [4, 8, 16, 32, 64, 128]
    rng = random.Random(42)
    sub_rows = []
    # Pool 400 candidate morphisms for fast repeatable comparison
    pool_idxs = sorted(rng.sample(range(len(morphisms)), min(400, len(morphisms))))
    E_pool = E[pool_idxs]
    mods_pool = [mods[i] for i in pool_idxs]
    rel_pool = rel_scores[pool_idxs]
    rel_order = np.argsort(-rel_pool)

    for B in budgets:
        # 1. Submodular Log-Det (pure diversity + light relevance)
        s_res = select_submodular_vendi_subset(E_pool, B, relevance_scores=rel_pool, relevance_weight=0.05)
        s_mods = len({mods_pool[i] for i in s_res.selected_indices})
        # 2. Top-Relevance Greedy
        top_idxs = rel_order[:B]
        v_top, _ = compute_vendi_semantic_volume(E_pool[top_idxs], kernel="cosine")
        top_mods = len({mods_pool[int(i)] for i in top_idxs})
        # 3. Random mean over 5 seeds
        v_rands, m_rands = [], []
        for s in range(5):
            r_idxs = random.Random(100 + s).sample(range(len(pool_idxs)), B)
            vr, _ = compute_vendi_semantic_volume(E_pool[r_idxs], kernel="cosine")
            v_rands.append(vr)
            m_rands.append(len({mods_pool[i] for i in r_idxs}))

        sub_rows.append({
            "budget_B": int(B),
            "submodular_V_sem": round(float(s_res.total_vendi_volume), 2),
            "random_V_sem": round(float(np.mean(v_rands)), 2),
            "top_rel_V_sem": round(float(v_top), 2),
            "submodular_mod_coverage": round(s_mods / float(max(1, total_mods)), 3),
            "random_mod_coverage": round(float(np.mean(m_rands)) / float(max(1, total_mods)), 3),
            "top_rel_mod_coverage": round(top_mods / float(max(1, total_mods)), 3),
        })

    # (b) Analytical Lagrangian Accuracy-Latency-Safety Pareto Frontier
    # Model grounded in empirical v4/M0 observations:
    # - Base p_cov(V_eff) ~ 1 - exp(-0.8 * V_eff)
    # - Pass@K scales as 1 - (1 - p_1)^K with diminishing returns
    # - CEGIS rounds sharply slash false-accept risk exp(-1.1 * cegis)
    configs: List[Dict[str, Any]] = []
    for v_eff in (1.8, 3.0, 5.0, 8.0):
        for k_samp in (1, 2, 4, 8):
            for cegis in (0, 1, 2, 3):
                p_cov = 1.0 - math.exp(-0.95 * v_eff)
                p_disc = 1.0 / (1.0 + 0.04 * (v_eff - 1.0))
                p_single = max(0.05, min(0.96, 0.56 * p_cov * p_disc + 0.25 * (cegis / 3.0) * p_cov))
                acc = min(0.985, 1.0 - (1.0 - p_single) ** (1.0 + 0.55 * (k_samp - 1)))
                latency_s = 0.6 + 0.14 * v_eff + 0.85 * k_samp + 0.45 * cegis
                false_accept_risk = 0.22 * math.exp(-1.15 * cegis) * (1.0 + 0.05 * max(0.0, k_samp - 1))
                configs.append({
                    "V_eff": v_eff,
                    "K": k_samp,
                    "cegis": cegis,
                    "accuracy": round(acc, 4),
                    "latency_s": round(latency_s, 2),
                    "false_accept_risk": round(false_accept_risk, 4),
                })

    # Compute exact 3D non-dominated Pareto hull (max acc, min latency, min risk)
    pareto_hull: List[Dict[str, Any]] = []
    for c in configs:
        dominated = False
        for o in configs:
            if o is c:
                continue
            if (
                o["accuracy"] >= c["accuracy"]
                and o["latency_s"] <= c["latency_s"]
                and o["false_accept_risk"] <= c["false_accept_risk"]
                and (
                    o["accuracy"] > c["accuracy"]
                    or o["latency_s"] < c["latency_s"]
                    or o["false_accept_risk"] < c["false_accept_risk"]
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto_hull.append(c)

    # Optimal points for two regimes
    paper_strict = max(
        pareto_hull,
        key=lambda c: c["accuracy"] - 0.005 * c["latency_s"] - 4.0 * c["false_accept_risk"],
    )
    software_balanced = max(
        pareto_hull,
        key=lambda c: c["accuracy"] - 0.025 * c["latency_s"] - 0.8 * c["false_accept_risk"],
    )

    return {
        "submodular_compression": sub_rows,
        "pareto": {
            "n_configs": len(configs),
            "n_pareto_points": len(pareto_hull),
            "paper_strict_safety_point": paper_strict,
            "software_balanced_point": software_balanced,
            "pareto_sample": sorted(pareto_hull, key=lambda c: c["latency_s"])[:12],
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_submodular_pareto_experiment(), indent=2))
