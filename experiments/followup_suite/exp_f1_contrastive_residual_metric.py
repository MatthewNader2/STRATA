#!/usr/bin/env python3
"""
experiments/followup_suite/exp_f1_contrastive_residual_metric.py

F1 — Whitening-Free Contrastive Residual Metric Adapter (triggered by E9):
Replaces doc-only PCA whitening with a residual positive-semidefinite adapter in the
top-r shared principal subspace:

    z(x) = norm(x + alpha * U_r diag(delta) U_r^T x)

where delta in [-0.5, 1.5]^r minimizes temperature-scaled InfoNCE contrastive loss
on the train half of (query, doc) pairs + L2 shrinkage (L-BFGS-B), and alpha is
tuned on a validation split before evaluating on the untouched held-out test half.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
INFO_DIR = ROOT / "experiments" / "info_theory"
for _p in (str(ROOT), str(SRC), str(INFO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_embedders_fano_capacity import _cache_key, _try_load_cache, build_shared_dataset
from optimization.info_theory import estimate_infonce_mutual_info
from optimization.metric_opt import fit_type_aware_riemannian_metric
from optimization.retrieval_opt import compute_vendi_semantic_volume


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))


def _eval_split(D: np.ndarray, Q: np.ndarray, y: List[int]) -> Tuple[float, float, float, float]:
    sims = Q @ D.T
    t1 = t5 = 0
    mrr = 0.0
    for i, g in enumerate(y):
        r = sims[i]
        pos = int(np.sum(r > r[g])) + 1
        if pos == 1:
            t1 += 1
        if pos <= 5:
            t5 += 1
        mrr += 1.0 / float(pos)
    n = float(max(1, len(y)))
    mi = estimate_infonce_mutual_info(sims, true_indices=y).mi_bits
    return t1 / n, t5 / n, mrr / n, mi


def _fit_contrastive_residual(
    E_d: np.ndarray,
    E_q_tr: np.ndarray,
    y_tr: List[int],
    *,
    rank: int = 64,
    tau: float = 0.07,
    l2_reg: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, float]:
    # Fit top-r basis strictly from document + train-query subspace (zero test leakage)
    D_c = np.vstack([E_d, E_q_tr])
    mu = np.mean(D_c, axis=0)
    _U, _S, Vt = np.linalg.svd(D_c - mu[None, :], full_matrices=False)
    r = min(int(rank), Vt.shape[0])
    Ur = Vt[:r]  # (r, d)

    # Project train queries and their matched + hard-negative doc subsets
    Q_proj = E_q_tr @ Ur.T  # (M, r)
    D_proj = E_d @ Ur.T     # (N, r)
    M = E_q_tr.shape[0]
    y_arr = np.asarray(y_tr, dtype=np.int64)
    # Build (M, 1 + 15) pair index matrix: true doc + 15 hardest raw-cosine negatives
    base_sims = E_q_tr @ E_d.T
    cand_mat = np.zeros((M, 16), dtype=np.int64)
    for i in range(M):
        row = base_sims[i].copy()
        row[y_arr[i]] = -1e9
        negs = np.argpartition(-row, 14)[:15]
        cand_mat[i, 0] = y_arr[i]
        cand_mat[i, 1:] = negs

    # Precompute base dot products and per-axis products
    base_dot = np.zeros((M, 16), dtype=np.float64)
    axis_prod = np.zeros((M, 16, r), dtype=np.float64)
    for i in range(M):
        idxs = cand_mat[i]
        base_dot[i] = E_d[idxs] @ E_q_tr[i]
        axis_prod[i] = D_proj[idxs] * Q_proj[i][None, :]

    inv_tau = 1.0 / max(1e-3, float(tau))
    lam = float(l2_reg)

    # Approximate residual cosine delta: <(x + U diag(d) U^T x), (y + U diag(d) U^T y)>
    # with smooth diagonal metric gain w = 2*d + d^2 in [0.1, 4.0] (100% differentiable!)
    def _obj_and_grad(delta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = 2.0 * delta + delta * delta
        logits = inv_tau * (base_dot + axis_prod @ w)
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits - logits_max)
        sum_exp = np.sum(exp_l, axis=1, keepdims=True)
        probs = exp_l / np.maximum(1e-30, sum_exp)
        nll = -np.mean(np.log(np.maximum(1e-30, probs[:, 0])))
        loss = float(nll + 0.5 * lam * np.dot(delta, delta))
        # d nll / d logits = probs - e_0
        d_logits = probs
        d_logits[:, 0] -= 1.0
        d_logits *= (inv_tau / float(M))
        # d loss / d w = sum_{i,j} d_logits[i,j] * axis_prod[i,j,:]
        grad_w = np.einsum("ij,ijr->r", d_logits, axis_prod)
        dw_ddelta = 2.0 + 2.0 * delta
        grad_d = grad_w * dw_ddelta + lam * delta
        return loss, grad_d

    res = minimize(
        _obj_and_grad,
        np.zeros(r, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.45, 1.25)] * r,
        options={"maxiter": 60},
    )
    delta_opt = res.x
    # Split train into 100 fit / 50 val to select shrinkage alpha cleanly
    val_start = max(1, (2 * M) // 3)
    best_alpha = 0.0
    best_mrr = _eval_split(E_d, E_q_tr[val_start:], y_tr[val_start:])[2]

    D_delta = (E_d @ Ur.T * delta_opt[None, :]) @ Ur
    Q_delta = (E_q_tr[val_start:] @ Ur.T * delta_opt[None, :]) @ Ur
    for a in (0.15, 0.30, 0.50, 0.75, 1.0):
        Dt = _norm_rows(E_d + a * D_delta)
        Qt = _norm_rows(E_q_tr[val_start:] + a * Q_delta)
        mrr_a = _eval_split(Dt, Qt, y_tr[val_start:])[2]
        if mrr_a > best_mrr + 1e-5:
            best_mrr = mrr_a
            best_alpha = float(a)
    return Ur, delta_opt, best_alpha


def run_f1() -> Dict[str, Any]:
    _morphs, docs, sigs, q_idxs, q_texts, _in_p, _ood_p = build_shared_dataset()
    exp1 = json.loads((INFO_DIR / "results_exp1_embedders.json").read_text(encoding="utf-8"))
    half = len(q_idxs) // 2
    y_tr, y_te = q_idxs[:half], q_idxs[half:]

    rows: List[Dict[str, Any]] = []
    for m in exp1.get("models") or []:
        if m.get("status") != "ok":
            continue
        nm = m["model"]
        E_d = _try_load_cache(_cache_key(nm, "morphs", "document", docs), len(docs))
        E_q = _try_load_cache(_cache_key(nm, "hardq", "query", q_texts), len(q_texts))
        if E_d is None or E_q is None:
            continue

        raw_v, raw_rho = compute_vendi_semantic_volume(E_d, kernel="cosine")
        rt1, rt5, rmrr, rmi = _eval_split(E_d, E_q[half:], y_te)

        # Old doc-only PCA whitening
        whit = fit_type_aware_riemannian_metric(E_d, sigs, rank=64, l2_reg=0.05, max_pairs=500, seed=42)
        wt1, wt5, wmrr, wmi = _eval_split(whit.transform(E_d), whit.transform(E_q[half:]), y_te)

        # New Contrastive Residual Adapter
        Ur, delta, alpha = _fit_contrastive_residual(E_d, E_q[:half], y_tr, rank=64, tau=0.07, l2_reg=0.05)
        D_ad = _norm_rows(E_d + alpha * ((E_d @ Ur.T * delta[None, :]) @ Ur))
        Q_ad = _norm_rows(E_q[half:] + alpha * ((E_q[half:] @ Ur.T * delta[None, :]) @ Ur))
        ad_v, ad_rho = compute_vendi_semantic_volume(D_ad, kernel="cosine")
        at1, at5, amrr, ami = _eval_split(D_ad, Q_ad, y_te)

        rows.append({
            "model": nm,
            "raw_top1": round(rt1, 4),
            "raw_top5": round(rt5, 4),
            "raw_mrr": round(rmrr, 4),
            "raw_mi_bits": round(rmi, 4),
            "raw_V_sem": round(raw_v, 2),
            "raw_rho": round(raw_rho, 2),
            "pca_whiten_top1": round(wt1, 4),
            "pca_whiten_mrr": round(wmrr, 4),
            "pca_whiten_V_sem": round(whit.warped_v_sem, 2),
            "contrastive_alpha": round(alpha, 3),
            "contrastive_top1": round(at1, 4),
            "contrastive_top5": round(at5, 4),
            "contrastive_mrr": round(amrr, 4),
            "contrastive_mi_bits": round(ami, 4),
            "contrastive_V_sem": round(ad_v, 2),
            "contrastive_rho": round(ad_rho, 2),
            "delta_top1_vs_raw": round(at1 - rt1, 4),
            "delta_mrr_vs_raw": round(amrr - rmrr, 4),
            "delta_mi_vs_raw": round(ami - rmi, 4),
        })
    return {"n_train": half, "n_test": len(y_te), "models": rows}


if __name__ == "__main__":
    print(json.dumps(run_f1(), indent=2))
