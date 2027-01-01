#!/usr/bin/env python3
"""
experiments/followup_suite/exp_f3_dual_encoder_channel.py

F3 — Asymmetric Dual-Encoder Channel (triggered by E9's split winner):
Compares `embeddinggemma-300m` (best MI / Top-1) vs. `embeddinggemma-2` (best OOD JS)
vs. Symmetric Dual-Encoder Blend vs. Asymmetric Dual-Channel (300m + BM25 Pairwise
Convex for Top-1 ranking; embeddinggemma-2 for conformal OOD H_0 gate).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
INFO_DIR = ROOT / "experiments" / "info_theory"
for _p in (str(ROOT), str(SRC), str(INFO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_embedders_fano_capacity import _cache_key, _try_load_cache, build_shared_dataset
from optimization.info_theory import (
    compute_fisher_info_boundary,
    estimate_infonce_mutual_info,
)
from optimization.retrieval_opt import fit_pairwise_convex_fusion, rank_normalize_channel


def _tokenize(t: str) -> List[str]:
    return [x for x in re.findall(r"[a-z0-9]+", str(t or "").lower()) if len(x) >= 2]


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    np_ = int(np.sum(y == 1))
    nn_ = int(np.sum(y == 0))
    if np_ == 0 or nn_ == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1.0, len(s) + 1.0)
    return float((np.sum(ranks[y == 1]) - np_ * (np_ + 1) / 2.0) / float(np_ * nn_))


def _bm25_vec(docs: List[str], q: str) -> Tuple[np.ndarray, np.ndarray]:
    n = len(docs)
    dtoks = [_tokenize(d) for d in docs]
    lens = np.array([max(1, len(x)) for x in dtoks], dtype=np.float64)
    avg = float(np.mean(lens))
    df: Dict[str, int] = {}
    tfs: List[Dict[str, int]] = []
    for ts in dtoks:
        tf: Dict[str, int] = {}
        for tok in ts:
            tf[tok] = tf.get(tok, 0) + 1
        tfs.append(tf)
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1
    qtoks = list(dict.fromkeys(_tokenize(q)))
    bm = np.zeros(n, dtype=np.float64)
    cov = np.zeros(n, dtype=np.float64)
    if not qtoks:
        return bm, cov
    idfs = {t: math.log((n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1.0) for t in qtoks}
    tot = max(1e-9, sum(idfs.values()))
    for i, tf in enumerate(tfs):
        dn = 1.5 * (0.25 + 0.75 * (lens[i] / avg))
        sc = mc = 0.0
        for t in qtoks:
            c = tf.get(t, 0)
            if c > 0:
                iv = idfs[t]
                mc += iv
                sc += iv * (2.5 * c) / (c + dn)
        bm[i] = sc
        cov[i] = min(1.0, mc / tot)
    return bm, cov


def run_f3() -> Dict[str, Any]:
    _morphs, docs, _sigs, q_idxs, q_texts, in_prompts, ood_prompts = build_shared_dataset()
    m1, m2 = "embeddinggemma-300m", "embeddinggemma-2"
    D1 = _try_load_cache(_cache_key(m1, "morphs", "document", docs), len(docs))
    Q1 = _try_load_cache(_cache_key(m1, "hardq", "query", q_texts), len(q_texts))
    I1 = _try_load_cache(_cache_key(m1, "in_bench", "query", in_prompts), len(in_prompts))
    O1 = _try_load_cache(_cache_key(m1, "ood_bench", "query", ood_prompts), len(ood_prompts))

    D2 = _try_load_cache(_cache_key(m2, "morphs", "document", docs), len(docs))
    Q2 = _try_load_cache(_cache_key(m2, "hardq", "query", q_texts), len(q_texts))
    I2 = _try_load_cache(_cache_key(m2, "in_bench", "query", in_prompts), len(in_prompts))
    O2 = _try_load_cache(_cache_key(m2, "ood_bench", "query", ood_prompts), len(ood_prompts))
    if any(x is None for x in (D1, Q1, I1, O1, D2, Q2, I2, O2)):
        raise RuntimeError("Missing cached embeddings for F3 (need embeddinggemma-300m and embeddinggemma-2).")

    half = len(q_idxs) // 2
    y_te = q_idxs[half:]
    S1_all = Q1 @ D1.T
    S2_all = Q2 @ D2.T
    in_s1, ood_s1 = np.max(I1 @ D1.T, axis=1), np.max(O1 @ D1.T, axis=1)
    in_s2, ood_s2 = np.max(I2 @ D2.T, axis=1), np.max(O2 @ D2.T, axis=1)
    ood_y = np.concatenate([np.ones(len(in_prompts), dtype=int), np.zeros(len(ood_prompts), dtype=int)])

    def _eval_sim(S_te: np.ndarray, in_sc: np.ndarray, ood_sc: np.ndarray, label: str) -> Dict[str, Any]:
        t1 = sum(1 for i, g in enumerate(y_te) if int(np.argmax(S_te[i])) == g) / float(len(y_te))
        t5 = sum(1 for i, g in enumerate(y_te) if int(np.sum(S_te[i] > S_te[i, g])) < 5) / float(len(y_te))
        mrr = sum(1.0 / (float(np.sum(S_te[i] > S_te[i, g])) + 1.0) for i, g in enumerate(y_te)) / float(len(y_te))
        mi = estimate_infonce_mutual_info(S_te, true_indices=y_te).mi_bits
        fb = compute_fisher_info_boundary(in_sc, ood_sc, 0.5 * (float(np.mean(in_sc)) + float(np.mean(ood_sc))))
        auc = _auroc(ood_y, np.concatenate([in_sc, ood_sc]))
        return {
            "config": label,
            "top1": round(t1, 4),
            "top5": round(t5, 4),
            "mrr": round(mrr, 4),
            "mi_bits": round(mi, 4),
            "ood_auroc": round(auc, 4),
            "ood_js_bits": round(fb.js_divergence_bits, 4),
        }

    sweep = []
    for w in (1.0, 0.75, 0.65, 0.50, 0.25, 0.0):
        lbl = "300m_only" if w == 1.0 else ("g2_only" if w == 0.0 else f"blend_w{w:.2f}")
        sweep.append(_eval_sim(
            w * S1_all[half:] + (1.0 - w) * S2_all[half:],
            w * in_s1 + (1.0 - w) * in_s2,
            w * ood_s1 + (1.0 - w) * ood_s2,
            lbl,
        ))

    # Asymmetric Dual-Channel: 300m + BM25 Pairwise Convex for ranking, g2 for OOD gate
    bm_cache = [_bm25_vec(docs, q) for q in q_texts]
    Xp, Xn = [], []
    for qi in range(half):
        g = q_idxs[qi]
        d1_r = S1_all[qi]
        d2_r = S2_all[qi]
        bm_r, cov_r = bm_cache[qi]
        _, d1_rr = rank_normalize_channel(d1_r)
        _, d2_rr = rank_normalize_channel(d2_r)
        _, bm_rr = rank_normalize_channel(bm_r)
        pos = [float(d1_rr[g]), float(d2_rr[g]), float(bm_rr[g]), float(d1_r[g]), float(cov_r[g])]
        mask = d1_r.copy(); mask[g] = -1e9
        negs = [int(np.argmax(mask)), int(np.argsort(-mask)[1])]
        for ni in negs:
            Xp.append(pos)
            Xn.append([float(d1_rr[ni]), float(d2_rr[ni]), float(bm_rr[ni]), float(d1_r[ni]), float(cov_r[ni])])
    fw = fit_pairwise_convex_fusion(Xp, Xn, l2_reg=0.2)
    asym_mat = np.zeros_like(S1_all[half:])
    for off in range(len(y_te)):
        qi = half + off
        _, d1_rr = rank_normalize_channel(S1_all[qi])
        _, d2_rr = rank_normalize_channel(S2_all[qi])
        bm_r, cov_r = bm_cache[qi]
        _, bm_rr = rank_normalize_channel(bm_r)
        F = np.column_stack([d1_rr, d2_rr, bm_rr, S1_all[qi], cov_r])
        asym_mat[off] = F @ np.asarray(fw.weights, dtype=np.float64)

    asym_rec = _eval_sim(asym_mat, in_s2, ood_s2, "asymmetric_dual_pairwise+g2_ood")
    asym_rec["pairwise_weights"] = [round(w, 4) for w in fw.weights]
    return {"blend_sweep": sweep, "asymmetric_dual_channel": asym_rec}


if __name__ == "__main__":
    print(json.dumps(run_f3(), indent=2))
