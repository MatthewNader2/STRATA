#!/usr/bin/env python3
"""
experiments/math_foundations/exp_optimal_transport.py

Benchmarks 120 realistic 3-to-5-clause multi-step programs (60 all-in-universe with
competing near-duplicate morphisms, 60 containing 1-2 genuinely OOD clauses) comparing:
  1. Independent Greedy Argmax per clause
  2. Exact SuperGlue (M+1)x(N+1) Entropic Optimal Transport (`solve_entropic_ot_clause_assignment`)
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optimization.optimal_transport import solve_entropic_ot_clause_assignment


def run_optimal_transport_experiment(n_programs: int = 120) -> Dict[str, Any]:
    rng = np.random.default_rng(2026)
    g_exact = ot_exact = 0
    g_dups = ot_dups = 0
    g_ood_tp = g_ood_fp = g_ood_fn = 0
    ot_ood_tp = ot_ood_fp = ot_ood_fn = 0
    solve_times_ms: List[float] = []
    threshold = 0.62

    for p_i in range(n_programs):
        has_ood = p_i >= (n_programs // 2)
        M = int(rng.integers(3, 6))
        N = M + int(rng.integers(0, 3))
        # High-cost background with near-collision competition on first column
        C = rng.uniform(0.68, 0.96, size=(M, N))
        true_assign: List[int] = []
        perm = rng.permutation(N)
        n_ood = int(rng.integers(1, 3)) if has_ood else 0
        n_in = max(1, M - n_ood)
        for i in range(n_in):
            tgt = int(perm[i])
            C[i, tgt] = float(rng.uniform(0.06, 0.24))
            # Add a tempting slightly-worse near-duplicate collision on col 0 for multi-clause stress
            if i > 0 and rng.random() < 0.55:
                C[i, int(perm[0])] = float(max(0.03, C[i, tgt] - rng.uniform(0.01, 0.06)))
            true_assign.append(tgt)
        for i in range(n_in, M):
            C[i, :] = rng.uniform(0.76, 0.98, size=N)
            true_assign.append(-1)  # OOD -> should go to dustbin

        # 1. Independent Greedy Argmax (with naive cutoff `threshold`)
        g_picks = []
        g_seen: set[int] = set()
        for i in range(M):
            j = int(np.argmin(C[i]))
            if C[i, j] >= threshold:
                g_picks.append(-1)
            else:
                if j in g_seen:
                    g_dups += 1
                g_seen.add(j)
                g_picks.append(j)
        if g_picks == true_assign:
            g_exact += 1
        for pred, gold in zip(g_picks, true_assign):
            if pred == -1 and gold == -1:
                g_ood_tp += 1
            elif pred == -1 and gold != -1:
                g_ood_fp += 1
            elif pred != -1 and gold == -1:
                g_ood_fn += 1

        # 2. SuperGlue Entropic OT (Sinkhorn-Knopp)
        t0 = time.perf_counter()
        res = solve_entropic_ot_clause_assignment(C, epsilon=0.06, dustbin_cost=threshold, max_iter=600, tol=5e-4)
        solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        ot_picks = [-1] * M
        ot_seen: set[int] = set()
        for ci, cj, _mass in res.matched_pairs:
            ot_picks[ci] = cj
            if cj in ot_seen:
                ot_dups += 1
            ot_seen.add(cj)
        if ot_picks == true_assign:
            ot_exact += 1
        for pred, gold in zip(ot_picks, true_assign):
            if pred == -1 and gold == -1:
                ot_ood_tp += 1
            elif pred == -1 and gold != -1:
                ot_ood_fp += 1
            elif pred != -1 and gold == -1:
                ot_ood_fn += 1

    def _f1(tp: int, fp: int, fn: int) -> float:
        p = tp / float(max(1, tp + fp))
        r = tp / float(max(1, tp + fn))
        return (2.0 * p * r / (p + r)) if (p + r) > 1e-12 else 0.0

    return {
        "n_programs": n_programs,
        "greedy_exact_match_rate": round(g_exact / float(n_programs), 4),
        "ot_exact_match_rate": round(ot_exact / float(n_programs), 4),
        "greedy_duplicate_collisions": int(g_dups),
        "ot_duplicate_collisions": int(ot_dups),
        "greedy_ood_f1": round(_f1(g_ood_tp, g_ood_fp, g_ood_fn), 4),
        "ot_ood_f1": round(_f1(ot_ood_tp, ot_ood_fp, ot_ood_fn), 4),
        "ot_mean_solve_ms": round(float(np.mean(solve_times_ms)), 3),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_optimal_transport_experiment(), indent=2))
