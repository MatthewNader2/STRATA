"""
src/optimization/submodular_opt.py — Greedy monotone submodular maximization of
log-det semantic volume for diverse few-shot exemplar selection and compact
universe compression with (1 - 1/e) approximation guarantee.

Pure mathematics — zero domain/library/model names.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .retrieval_opt import compute_vendi_semantic_volume


@dataclass(frozen=True)
class SubmodularSelectionResult:
    """Result of greedy log-det + relevance submodular subset selection."""

    selected_indices: Tuple[int, ...]
    objective_trace: Tuple[float, ...]
    total_vendi_volume: float
    coverage_gain: float


def select_submodular_vendi_subset(
    embeddings: Sequence[Sequence[float]],
    budget_k: int,
    *,
    relevance_scores: Optional[Sequence[float]] = None,
    relevance_weight: float = 0.35,
    ridge: float = 1e-3,
) -> SubmodularSelectionResult:
    """
    Greedily maximize the monotone submodular objective:

        F(S) = log det(I + (1 / ridge) * K_S) + relevance_weight * sum_{i in S} r_i

    using fast incremental Schur-complement log-det gains (O(N * k * d)).
    Guarantees (1 - 1/e) optimality relative to the global maximum over |S| <= k.
    """
    E = np.asarray(embeddings, dtype=np.float64)
    if E.ndim != 2 or E.shape[0] == 0 or int(budget_k) <= 0:
        return SubmodularSelectionResult(
            selected_indices=(),
            objective_trace=(),
            total_vendi_volume=0.0,
            coverage_gain=0.0,
        )
    N, _d = E.shape
    k = min(N, int(budget_k))
    norms = np.maximum(1e-12, np.linalg.norm(E, axis=1, keepdims=True))
    En = E / norms

    if relevance_scores is not None and len(relevance_scores) == N:
        rel = np.asarray([float(r) for r in relevance_scores], dtype=np.float64)
        # Normalize relevance to [0, 1] when non-constant
        r_min, r_max = float(np.min(rel)), float(np.max(rel))
        rel_n = (rel - r_min) / (r_max - r_min) if (r_max - r_min) > 1e-12 else np.zeros(N, dtype=np.float64)
    else:
        rel_n = np.zeros(N, dtype=np.float64)

    reg = max(1e-6, float(ridge))
    inv_reg = 1.0 / reg
    # Residual variance d_i^2 = (1 + inv_reg * K_ii) - ||c_i||^2
    diag_val = 1.0 + inv_reg
    d2 = np.full(N, diag_val, dtype=np.float64)
    c_mat = np.zeros((k, N), dtype=np.float64)
    chosen_mask = np.zeros(N, dtype=bool)
    selected: list[int] = []
    trace: list[float] = []
    total_obj = 0.0

    gram = En @ En.T
    rw = max(0.0, float(relevance_weight))

    for step in range(k):
        gains = np.log(np.maximum(1e-12, d2)) + rw * rel_n
        gains[chosen_mask] = -np.inf
        best_i = int(np.argmax(gains))
        best_gain = float(gains[best_i])
        chosen_mask[best_i] = True
        selected.append(best_i)
        total_obj += best_gain
        trace.append(total_obj)

        if step + 1 >= k:
            break
        di = math.sqrt(max(1e-12, float(d2[best_i])))
        # Update orthogonal projection row via Gram-Schmidt on the kernel matrix
        if step == 0:
            e_vec = (inv_reg * gram[best_i]) / di
        else:
            proj = c_mat[:step, best_i] @ c_mat[:step]
            e_vec = (inv_reg * gram[best_i] - proj) / di
        c_mat[step] = e_vec
        d2 = np.maximum(1e-12, d2 - e_vec * e_vec)

    sub_E = En[selected]
    v_sem, _rho = compute_vendi_semantic_volume(sub_E, kernel="cosine")
    cov_gain = float(v_sem) / float(max(1, k))
    return SubmodularSelectionResult(
        selected_indices=tuple(selected),
        objective_trace=tuple(trace),
        total_vendi_volume=float(v_sem),
        coverage_gain=cov_gain,
    )


__all__ = [
    "SubmodularSelectionResult",
    "select_submodular_vendi_subset",
]
