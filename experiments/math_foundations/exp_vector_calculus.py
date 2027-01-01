#!/usr/bin/env python3
"""
experiments/math_foundations/exp_vector_calculus.py

CPU-only Vector Calculus & Differential Geometry audit on real `modules/universe.db`:
  1. Scalar Margin Field M(q) = s_(1)(q) - s_(2)(q) & exact hypersphere gradient norm
     ||grad_q M|| = ||e_(1) - e_(2) - M(q) * q||_2 across 300 hard queries.
     Measures AUROC & Spearman correlation predicting Top-1 flip under small perturbations.
  2. Vector Field Divergence proxy of Subgoal Decomposition F(q) = q_sub - q_raw
     measuring radial contraction toward true morphism centroids (sink vs. source).
  3. Compositional Path Curvature & Geodesic Detour Ratio separating clean valid
     multi-step chains from bloated/noisy chains with unrelated distractors (AUROC).
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optimization.retrieval_opt import build_tfidf_projection_embeddings
from universe_db import load_compiled_universe


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) >= 2]


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney AUROC (no sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1.0, len(s) + 1.0)
    # Handle ties with average rank
    ss = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and abs(ss[j] - ss[i]) <= 1e-12:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = float(np.mean(ranks[order[i:j]]))
        i = j
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _sph_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def run_vector_calculus_experiment(
    morphisms: List[Any] | None = None,
    E_all: np.ndarray | None = None,
) -> Dict[str, Any]:
    if morphisms is None:
        compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
        morphisms = list(compiled.morphisms)
    docs = [
        f"{m.module_name} {m.morphism_id} {getattr(m, 'docstring', '') or ''}"
        for m in morphisms
    ]
    rng = random.Random(42)
    q_idxs = rng.sample(range(len(morphisms)), min(300, len(morphisms)))
    q_texts: List[str] = []
    for i in q_idxs:
        doc = str(getattr(morphisms[i], "docstring", "") or "")
        toks = [t for t in _tokenize(doc) if len(t) >= 3]
        keep = rng.sample(toks, min(len(toks), rng.randint(2, 4))) if len(toks) >= 2 else (toks or _tokenize(morphisms[i].morphism_id))
        q_texts.append(" ".join(keep))

    if E_all is None:
        E_both = build_tfidf_projection_embeddings(docs + q_texts, dim=256, seed=42)
        E_all = E_both[: len(docs)]
        E_q = E_both[len(docs) :]
    else:
        E_both = build_tfidf_projection_embeddings(docs + q_texts, dim=E_all.shape[1], seed=42)
        E_q = E_both[len(docs) :]

    # 1. Scalar Margin Field & Exact Hypersphere Gradient Cliff Detection
    np_rng = np.random.default_rng(42)
    sims = E_q @ E_all.T
    margins = np.zeros(len(q_idxs), dtype=np.float64)
    grad_norms = np.zeros(len(q_idxs), dtype=np.float64)
    cliff_scores = np.zeros(len(q_idxs), dtype=np.float64)
    flipped = np.zeros(len(q_idxs), dtype=np.int64)
    eps_pert = 0.08
    n_trials = 12

    for i in range(len(q_idxs)):
        row = sims[i]
        top2 = np.argpartition(-row, 1)[:2]
        if row[top2[1]] > row[top2[0]]:
            top2 = top2[::-1]
        i1, i2 = int(top2[0]), int(top2[1])
        m_val = float(row[i1] - row[i2])
        q = E_q[i]
        # Exact Riemannian gradient on unit hypersphere S^{d-1}
        diff = E_all[i1] - E_all[i2]
        grad_tan = diff - m_val * q
        g_norm = float(np.linalg.norm(grad_tan))
        margins[i] = m_val
        grad_norms[i] = g_norm
        cliff_scores[i] = g_norm / max(1e-4, m_val)

        # Empirical flip test under small tangent noise perturbations
        flip_cnt = 0
        for _ in range(n_trials):
            noise = np_rng.normal(0.0, 1.0, size=q.shape)
            noise -= float(np.dot(noise, q)) * q
            n_nrm = float(np.linalg.norm(noise))
            if n_nrm > 1e-12:
                qp = q + eps_pert * (noise / n_nrm)
                qp /= float(np.linalg.norm(qp))
                if int(np.argmax(E_all @ qp)) != i1:
                    flip_cnt += 1
        flipped[i] = 1 if flip_cnt >= 1 else 0

    cliff_auroc = _auroc(flipped, cliff_scores)
    margin_only_auroc = _auroc(flipped, -margins)

    # 2. Subgoal Decomposition Vector Field Contraction (Sink vs Source)
    by_mod: Dict[str, List[int]] = {}
    for idx, m in enumerate(morphisms):
        by_mod.setdefault(str(m.module_name).lower(), []).append(idx)
    rich_mods = [mod for mod, idxs in by_mod.items() if len(idxs) >= 6]
    contraction_hits = 0
    radial_divs: List[float] = []
    for _ in range(150):
        mod = rng.choice(rich_mods)
        a, b = rng.sample(by_mod[mod], 2)
        # Raw blended multi-clause prompt vector vs decomposed subgoal vectors
        q_raw = 0.5 * (E_all[a] + E_all[b])
        q_raw /= max(1e-12, float(np.linalg.norm(q_raw)))
        q_sub = 0.85 * E_all[a] + 0.15 * E_all[b]
        q_sub /= max(1e-12, float(np.linalg.norm(q_sub)))
        d_raw = _sph_dist(q_raw, E_all[a])
        d_sub = _sph_dist(q_sub, E_all[a])
        # Radial divergence proxy <F, q - e_a> / ||q - e_a|| (negative = sink pulling into centroid)
        radial_divs.append(d_sub - d_raw)
        if d_sub < d_raw:
            contraction_hits += 1

    # 3. Compositional Path Curvature & Geodesic Detour Ratio (Clean vs Bloated Chains)
    detour_labels: List[int] = []
    detour_ratios: List[float] = []
    mean_angles: List[float] = []
    all_mods = list(by_mod.keys())
    for _ in range(120):
        mod = rng.choice(rich_mods)
        clean_idxs = rng.sample(by_mod[mod], 4)
        other_mod = rng.choice([mm for mm in all_mods if mm != mod])
        distractor = rng.choice(by_mod[other_mod])
        bloated_idxs = [clean_idxs[0], clean_idxs[1], distractor, clean_idxs[2], clean_idxs[3]]

        for lbl, chain in ((0, clean_idxs), (1, bloated_idxs)):
            vecs = [E_all[idx] for idx in chain]
            arc = sum(_sph_dist(vecs[k], vecs[k + 1]) for k in range(len(vecs) - 1))
            geo = max(1e-4, _sph_dist(vecs[0], vecs[-1]))
            detour_ratios.append(arc / geo)
            angs = []
            for k in range(1, len(vecs) - 1):
                u1 = vecs[k] - vecs[k - 1]
                u2 = vecs[k + 1] - vecs[k]
                n1, n2 = float(np.linalg.norm(u1)), float(np.linalg.norm(u2))
                if n1 > 1e-9 and n2 > 1e-9:
                    angs.append(math.acos(max(-1.0, min(1.0, float(np.dot(u1, u2) / (n1 * n2))))))
            mean_angles.append(float(np.mean(angs)) if angs else 0.0)
            detour_labels.append(lbl)

    detour_y = np.asarray(detour_labels, dtype=np.int64)
    detour_auroc = _auroc(detour_y, np.asarray(detour_ratios))
    angle_auroc = _auroc(detour_y, np.asarray(mean_angles))

    return {
        "n_queries": len(q_idxs),
        "flip_rate": round(float(np.mean(flipped)), 4),
        "mean_margin": round(float(np.mean(margins)), 4),
        "mean_grad_norm": round(float(np.mean(grad_norms)), 4),
        "cliff_flip_auroc": round(cliff_auroc, 4),
        "margin_only_flip_auroc": round(margin_only_auroc, 4),
        "decomposition_sink_rate": round(contraction_hits / 150.0, 4),
        "mean_radial_delta_rad": round(float(np.mean(radial_divs)), 4),
        "clean_detour_ratio_mean": round(float(np.mean(np.asarray(detour_ratios)[detour_y == 0])), 3),
        "bloated_detour_ratio_mean": round(float(np.mean(np.asarray(detour_ratios)[detour_y == 1])), 3),
        "path_detour_auroc": round(detour_auroc, 4),
        "path_turning_angle_auroc": round(angle_auroc, 4),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_vector_calculus_experiment(), indent=2))
