#!/usr/bin/env python3
"""
experiments/followup_suite/exp_f2_platt_conformal_reranker.py

F2 — Platt-Calibrated Reranker Conformal H_0 Band Tightening (triggered by E10):
Scores 120 hard queries x top-8 candidates from `embeddinggemma-300m` plus
30 INTERNAL_FULL_TASKS vs. 9 OOD prompts with real `jina-reranker-v3.5` (cached),
splits 60/60 cal vs. held-out test, fits convex Platt calibration, and measures
ECE, Brier, NLL, Top-1 invariance, OOD JS, and split-conformal prediction set size.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
INFO_DIR = ROOT / "experiments" / "info_theory"
HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache"
for _p in (str(ROOT), str(SRC), str(INFO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_embedders_fano_capacity import _cache_key, _try_load_cache, build_shared_dataset
from inference import MODELS_DIR
from optimization.info_theory import compute_fisher_info_boundary
from optimization.retrieval_opt import fit_temperature_platt_calibration
from reranker import LocalReranker


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    y = labels
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _conformal_set_metrics(
    cal_probs: np.ndarray,
    cal_gold: List[int],
    te_probs: np.ndarray,
    te_gold: List[int],
    alpha: float,
) -> Dict[str, float]:
    # Nonconformity score s_i = 1 - p(gold_i)
    n_c = len(cal_gold)
    s_cal = np.array([1.0 - float(cal_probs[i, cal_gold[i]]) for i in range(n_c)], dtype=np.float64)
    q_lvl = min(1.0, math.ceil((n_c + 1) * (1.0 - alpha)) / float(n_c))
    q_hat = float(np.quantile(s_cal, q_lvl))
    cov_hits = 0
    sizes = []
    for i, g in enumerate(te_gold):
        pred_set = np.where((1.0 - te_probs[i]) <= q_hat)[0]
        sizes.append(len(pred_set))
        if g in pred_set:
            cov_hits += 1
    return {
        "q_hat": round(q_hat, 4),
        "coverage": round(cov_hits / float(max(1, len(te_gold))), 4),
        "mean_set_size": round(float(np.mean(sizes)), 3),
    }


def run_f2() -> Dict[str, Any]:
    os.environ.setdefault("STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE", "1")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / "f2_jina_scores.npz"
    emb_nm = "embeddinggemma-300m"

    _morphs, docs, _sigs, q_idxs, q_texts, in_prompts, ood_prompts = build_shared_dataset()
    E_d = _try_load_cache(_cache_key(emb_nm, "morphs", "document", docs), len(docs))
    E_q = _try_load_cache(_cache_key(emb_nm, "hardq", "query", q_texts), len(q_texts))
    E_i = _try_load_cache(_cache_key(emb_nm, "in_bench", "query", in_prompts), len(in_prompts))
    E_o = _try_load_cache(_cache_key(emb_nm, "ood_bench", "query", ood_prompts), len(ood_prompts))
    if E_d is None or E_q is None or E_i is None or E_o is None:
        raise RuntimeError(f"Missing cached embeddings for {emb_nm}.")

    sims = E_q @ E_d.T
    ev_qi: List[int] = []
    pools: List[List[int]] = []
    golds: List[int] = []
    for qi, g_idx in enumerate(q_idxs):
        top8 = np.argsort(-sims[qi])[:8].tolist()
        if g_idx in top8:
            ev_qi.append(qi)
            pools.append(top8)
            golds.append(top8.index(g_idx))
        if len(ev_qi) >= 120:
            break

    if cache_p.exists():
        dat = np.load(cache_p)
        S_pool = dat["S_pool"].astype(np.float64)
        in_sc = dat["in_sc"].astype(np.float64)
        ood_sc = dat["ood_sc"].astype(np.float64)
    else:
        rr_path = os.path.join(MODELS_DIR, "rerankers", "jina-reranker-v3.5")
        rr = LocalReranker(model_name_or_path=rr_path, device="cuda")
        try:
            items = [(q_texts[qi], [docs[j] for j in pids]) for qi, pids in zip(ev_qi, pools)]
            S_pool = np.asarray(rr.score_batch(items), dtype=np.float64)
            in_sc = np.array(
                [float(rr.score_documents(p, [docs[int(np.argmax(E_i[k] @ E_d.T))]])[0]) for k, p in enumerate(in_prompts)],
                dtype=np.float64,
            )
            ood_sc = np.array(
                [float(rr.score_documents(p, [docs[int(np.argmax(E_o[k] @ E_d.T))]])[0]) for k, p in enumerate(ood_prompts)],
                dtype=np.float64,
            )
        finally:
            if hasattr(rr, "model"):
                del rr.model
            del rr
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        np.savez(cache_p, S_pool=S_pool.astype(np.float32), in_sc=in_sc.astype(np.float32), ood_sc=ood_sc.astype(np.float32))

    # Split 60 cal / 60 held-out test
    n_tot = len(golds)
    mid = n_tot // 2
    S_cal, y_cal_g = S_pool[:mid], golds[:mid]
    S_te, y_te_g = S_pool[mid:], golds[mid:]

    lbl_cal = np.zeros_like(S_cal)
    for i, g in enumerate(y_cal_g):
        lbl_cal[i, g] = 1.0
    lbl_te = np.zeros_like(S_te)
    for i, g in enumerate(y_te_g):
        lbl_te[i, g] = 1.0

    # Fit Platt on raw calibration scores (convert raw (0,1) back to logits if bounded in (0,1)!)
    def _to_logit_if_prob(arr: np.ndarray) -> np.ndarray:
        if float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0:
            c = np.clip(arr, 1e-4, 1.0 - 1e-4)
            return np.log(c / (1.0 - c))
        return arr

    L_cal = _to_logit_if_prob(S_cal)
    L_te = _to_logit_if_prob(S_te)
    L_in = _to_logit_if_prob(in_sc)
    L_ood = _to_logit_if_prob(ood_sc)

    platt = fit_temperature_platt_calibration(L_cal.ravel(), lbl_cal.ravel().astype(int), l2_reg=1e-3)
    raw_p_cal = 1.0 / (1.0 + np.exp(-np.clip(L_cal, -40.0, 40.0)))
    raw_p_te = 1.0 / (1.0 + np.exp(-np.clip(L_te, -40.0, 40.0)))
    cal_p_cal = platt.calibrate(L_cal.ravel()).reshape(L_cal.shape)
    cal_p_te = platt.calibrate(L_te.ravel()).reshape(L_te.shape)

    raw_top1 = float(np.mean([1 if int(np.argmax(S_te[i])) == y_te_g[i] else 0 for i in range(len(y_te_g))]))
    cal_top1 = float(np.mean([1 if int(np.argmax(cal_p_te[i])) == y_te_g[i] else 0 for i in range(len(y_te_g))]))

    # Recompute held-out test ECE & Brier directly
    from optimization.retrieval_opt import _compute_ece_brier
    raw_ece_te, raw_brier_te = _compute_ece_brier(raw_p_te.ravel(), lbl_te.ravel())
    cal_ece_te, cal_brier_te = _compute_ece_brier(cal_p_te.ravel(), lbl_te.ravel())

    # OOD JS divergence raw vs calibrated
    p_in_cal = platt.calibrate(L_in)
    p_ood_cal = platt.calibrate(L_ood)
    fb_raw = compute_fisher_info_boundary(in_sc, ood_sc, 0.5 * (float(np.mean(in_sc)) + float(np.mean(ood_sc))))
    fb_cal = compute_fisher_info_boundary(p_in_cal, p_ood_cal, 0.5 * (float(np.mean(p_in_cal)) + float(np.mean(p_ood_cal))))

    # Conformal prediction set size across alpha in {0.05, 0.10}
    conf = {}
    for a in (0.05, 0.10):
        conf[f"alpha_{a:.2f}"] = {
            "raw": _conformal_set_metrics(raw_p_cal, y_cal_g, raw_p_te, y_te_g, a),
            "platt": _conformal_set_metrics(cal_p_cal, y_cal_g, cal_p_te, y_te_g, a),
        }

    return {
        "n_cal_queries": len(y_cal_g),
        "n_test_queries": len(y_te_g),
        "platt_scale": round(platt.scale, 4),
        "platt_bias": round(platt.bias, 4),
        "top1_raw": round(raw_top1, 4),
        "top1_platt": round(cal_top1, 4),
        "test_ece_raw": round(raw_ece_te, 4),
        "test_ece_platt": round(cal_ece_te, 4),
        "ece_reduction_pct": round(100.0 * (raw_ece_te - cal_ece_te) / max(1e-6, raw_ece_te), 2),
        "test_brier_raw": round(raw_brier_te, 4),
        "test_brier_platt": round(cal_brier_te, 4),
        "test_nll_raw": round(_nll(raw_p_te.ravel(), lbl_te.ravel()), 4),
        "test_nll_platt": round(_nll(cal_p_te.ravel(), lbl_te.ravel()), 4),
        "ood_js_raw": round(fb_raw.js_divergence_bits, 4),
        "ood_js_platt": round(fb_cal.js_divergence_bits, 4),
        "conformal_sets": conf,
    }


if __name__ == "__main__":
    print(json.dumps(run_f2(), indent=2))
