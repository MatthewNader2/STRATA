"""
src/optimization/optimal_transport.py — Entropic Optimal Transport (Sinkhorn-Knopp)
for smooth clause-to-morphism mass conservation and duplicate/dropped-clause detection.

Pure mathematics — zero domain/library/model names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class OTAssignmentResult:
    """Result of log-domain Sinkhorn-Knopp optimal transport with an explicit dustbin column."""

    transport_plan: np.ndarray
    matched_pairs: Tuple[Tuple[int, int, float], ...]
    dustbin_mass_by_clause: Tuple[float, ...]
    total_transport_cost: float
    coverage_ratio: float
    duplicate_penalty: float
    converged: bool
    iterations: int


def _logsumexp(arr: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def solve_entropic_ot_clause_assignment(
    cost_matrix: Sequence[Sequence[float]],
    *,
    epsilon: float = 0.08,
    dustbin_cost: float = 0.85,
    max_iter: int = 600,
    tol: float = 5e-4,
) -> OTAssignmentResult:
    """
    Solve entropic Optimal Transport between M prompt clauses and N candidate morphisms
    with an explicit dustbin column absorbing genuinely out-of-universe clauses:

        min_{P >= 0} <P, C_aug> - epsilon * H(P)
        s.t. P 1 = a,  P^T 1 = b

    where `a = 1_M / M` and `b` distributes mass uniformly across candidates up to
    `1 / max(M, N)` with remaining slack assigned to the dustbin column.
    """
    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] == 0:
        return OTAssignmentResult(
            transport_plan=np.zeros((0, 0), dtype=np.float64),
            matched_pairs=(),
            dustbin_mass_by_clause=(),
            total_transport_cost=0.0,
            coverage_ratio=1.0,
            duplicate_penalty=0.0,
            converged=True,
            iterations=0,
        )
    M, N = C.shape
    if N == 0:
        return OTAssignmentResult(
            transport_plan=np.ones((M, 1), dtype=np.float64) / float(M),
            matched_pairs=(),
            dustbin_mass_by_clause=tuple(1.0 for _ in range(M)),
            total_transport_cost=float(dustbin_cost),
            coverage_ratio=0.0,
            duplicate_penalty=0.0,
            converged=True,
            iterations=0,
        )

    eps = max(1e-4, float(epsilon))
    d_val = float(dustbin_cost)
    # Exact (M+1) x (N+1) SuperGlue-style augmented Sinkhorn dustbin matrix:
    # - Dustbin column absorbs genuinely unmatched / OOD clauses (cost d_val).
    # - Dummy row absorbs genuinely unused candidate columns (cost d_val).
    C_aug = np.full((M + 1, N + 1), d_val, dtype=np.float64)
    C_aug[:M, :N] = C

    total_mass = float(M + N)
    a = np.empty(M + 1, dtype=np.float64)
    a[:M] = 1.0 / total_mass
    a[M] = float(N) / total_mass
    b = np.empty(N + 1, dtype=np.float64)
    b[:N] = 1.0 / total_mass
    b[N] = float(M) / total_mass

    log_a = np.log(np.maximum(1e-30, a))
    log_b = np.log(np.maximum(1e-30, b))
    log_K = -C_aug / eps

    u = np.zeros(M + 1, dtype=np.float64)
    v = np.zeros(N + 1, dtype=np.float64)
    converged = False
    iters = 0
    for it in range(1, max(1, int(max_iter)) + 1):
        iters = it
        u = log_a - _logsumexp(log_K + v[None, :], axis=1)
        v = log_b - _logsumexp(log_K + u[:, None], axis=0)
        if it % 5 == 0 or it == int(max_iter):
            P_chk = np.exp(np.clip(log_K + u[:, None] + v[None, :], -60.0, 0.0))
            r_err = float(np.max(np.abs(np.sum(P_chk, axis=1) - a)))
            c_err = float(np.max(np.abs(np.sum(P_chk, axis=0) - b)))
            if max(r_err, c_err) < float(tol):
                converged = True
                break

    log_P = log_K + u[:, None] + v[None, :]
    P_full = np.exp(np.clip(log_P, -60.0, 0.0))
    # Extract the M real-clause rows (columns 0..N-1 are real candidates, column N is dustbin)
    P = P_full[:M, :]
    row_sums = np.maximum(1e-30, np.sum(P, axis=1, keepdims=True))
    P_cond = P / row_sums

    matched: list[Tuple[int, int, float]] = []
    dust_masses: list[float] = []
    for i in range(M):
        dm = float(P_cond[i, N])
        dust_masses.append(dm)
        if dm < 0.5:
            j_best = int(np.argmax(P_cond[i, :N]))
            matched.append((i, j_best, float(P_cond[i, j_best])))

    cap_per_cand = 1.0 / total_mass
    col_mass = np.sum(P[:, :N], axis=0)
    excess = np.maximum(0.0, col_mass - cap_per_cand)
    used_cols: dict[int, int] = {}
    for _ci, cj, _cm in matched:
        used_cols[cj] = used_cols.get(cj, 0) + 1
    dup_discrete = sum(max(0, cnt - 1) for cnt in used_cols.values()) / float(max(1, M))
    dup_penalty = float(np.sum(excess)) + float(dup_discrete)

    total_cost = float(np.sum(P_full[:M, :] * C_aug[:M, :]) * total_mass / float(max(1, M)))
    cov_ratio = float(len(matched)) / float(max(1, M))
    return OTAssignmentResult(
        transport_plan=P_cond,
        matched_pairs=tuple(matched),
        dustbin_mass_by_clause=tuple(dust_masses),
        total_transport_cost=total_cost,
        coverage_ratio=cov_ratio,
        duplicate_penalty=dup_penalty,
        converged=converged,
        iterations=iters,
    )


__all__ = [
    "OTAssignmentResult",
    "solve_entropic_ot_clause_assignment",
]
