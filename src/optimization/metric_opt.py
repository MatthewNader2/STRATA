"""
src/optimization/metric_opt.py — Type-Aware Riemannian Metric Learning (G = L^T L >= 0).

Combats neural embedding anisotropy (small V_sem / high crowding rho) purely from the
loaded universe's formal type signatures: centers + PCA-whitens into rank r, then
optimizes a non-negative diagonal scaling + low-rank warping via L-BFGS-B so
same-signature neighbors attract and type-incompatible semantic neighbors separate.

Pure mathematics — zero domain/library/model names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .retrieval_opt import compute_vendi_semantic_volume


@dataclass(frozen=True)
class RiemannianMetricResult:
    """Learned low-rank whitening + shrinkage-blended type-aware Riemannian projection."""

    mean_vec: np.ndarray
    projection_matrix: np.ndarray  # shape (r, d): z = L @ (x - mu), L2-normalized
    rank: int
    raw_v_sem: float
    warped_v_sem: float
    raw_crowding_rho: float
    warped_crowding_rho: float
    raw_margin: float
    warped_margin: float
    converged: bool
    shrinkage_alpha: float = 1.0
    back_projection: np.ndarray | None = None
    heldout_raw_mrr: float = 0.0
    heldout_warped_mrr: float = 0.0
    accepted: bool = True

    def transform(self, embeddings: Sequence[Sequence[float]]) -> np.ndarray:
        X = np.asarray(embeddings, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        x_norms = np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
        Xn = X / x_norms
        alpha = float(self.shrinkage_alpha)
        if self.back_projection is not None and 0.0 <= alpha < 1.0:
            if alpha <= 1e-12:
                return Xn
            centered = Xn - self.mean_vec[None, :]
            Z_amb = (centered @ self.projection_matrix.T) @ self.back_projection
            za_norms = np.maximum(1e-12, np.linalg.norm(Z_amb, axis=1, keepdims=True))
            Z_amb = Z_amb / za_norms
            blend = (1.0 - alpha) * Xn + alpha * Z_amb
            b_norms = np.maximum(1e-12, np.linalg.norm(blend, axis=1, keepdims=True))
            return blend / b_norms
        centered = Xn - self.mean_vec[None, :]
        Z = centered @ self.projection_matrix.T
        norms = np.maximum(1e-12, np.linalg.norm(Z, axis=1, keepdims=True))
        return Z / norms


def _mean_pair_margin(Z: np.ndarray, pos_pairs: np.ndarray, neg_pairs: np.ndarray) -> float:
    if pos_pairs.size == 0 or neg_pairs.size == 0:
        return 0.0
    pos_sim = np.sum(Z[pos_pairs[:, 0]] * Z[pos_pairs[:, 1]], axis=1)
    neg_sim = np.sum(Z[neg_pairs[:, 0]] * Z[neg_pairs[:, 1]], axis=1)
    return float(np.mean(pos_sim) - np.mean(neg_sim))


def fit_type_aware_riemannian_metric(
    embeddings: Sequence[Sequence[float]],
    signature_labels: Sequence[str],
    *,
    rank: int = 32,
    l2_reg: float = 0.05,
    max_pairs: int = 600,
    seed: int = 42,
    eval_query_embeddings: Sequence[Sequence[float]] | None = None,
    eval_true_indices: Sequence[int] | None = None,
    shrinkage_grid: Sequence[float] = (0.0, 0.15, 0.30, 0.50, 0.75, 1.0),
) -> RiemannianMetricResult:
    """
    Learn a low-rank Riemannian projection `L` (inducing PSD metric `G = L^T L`)
    from embedding geometry and discrete type-signature labels:
      1. Mean-center & regularized PCA-whiten into `r = min(rank, d, N)` dimensions
         to eliminate anisotropic cone crowding.
      2. Mine same-signature positive pairs and hard cross-signature negative pairs.
      3. Optimize positive diagonal weights `alpha >= 0.05` over whitened axes via
         `L-BFGS-B` on smooth pairwise cosine-margin logistic loss with L2 shrinkage
         toward unit whitening (`alpha = 1`).
    """
    X = np.asarray(embeddings, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] == 0 or len(signature_labels) != X.shape[0]:
        d = X.shape[1] if X.ndim == 2 and X.shape[1] > 0 else 1
        return RiemannianMetricResult(
            mean_vec=np.zeros(d, dtype=np.float64),
            projection_matrix=np.eye(d, dtype=np.float64),
            rank=d,
            raw_v_sem=1.0,
            warped_v_sem=1.0,
            raw_crowding_rho=float(max(1, X.shape[0] if X.ndim == 2 else 1)),
            warped_crowding_rho=float(max(1, X.shape[0] if X.ndim == 2 else 1)),
            raw_margin=0.0,
            warped_margin=0.0,
            converged=False,
        )

    N, d = X.shape
    raw_norms = np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
    Xn = X / raw_norms
    raw_v, raw_rho = compute_vendi_semantic_volume(Xn, kernel="cosine")

    # 1. Center + regularized SVD whitening into rank r
    mu = np.mean(Xn, axis=0)
    Xc = Xn - mu[None, :]
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    r = max(1, min(int(rank), d, N - 1, len(S)))
    eigvals = (S[:r] ** 2) / float(max(1, N - 1))
    # Gentle Tikhonov floor prevents amplifying pure noise axes
    floor = max(1e-4, 0.08 * float(np.median(eigvals)) if eigvals.size else 1e-4)
    inv_sqrt = 1.0 / np.sqrt(eigvals + floor)
    W_white = inv_sqrt[:, None] * Vt[:r]  # shape (r, d)

    # Pre-project centered vectors into whitened coordinates
    H = Xc @ W_white.T  # shape (N, r)

    # 2. Mine same-signature positive pairs and hard cross-signature negative pairs
    labels = [str(lbl or "").strip().lower() for lbl in signature_labels]
    by_lbl: dict[str, list[int]] = {}
    for idx, lb in enumerate(labels):
        by_lbl.setdefault(lb, []).append(idx)

    gram_raw = Xn @ Xn.T
    rng = np.random.default_rng(int(seed))
    pos_list: list[Tuple[int, int]] = []
    neg_list: list[Tuple[int, int]] = []
    for lb, idxs in by_lbl.items():
        if len(idxs) >= 2:
            for a_i in idxs:
                # Closest same-label neighbor
                best_b = max((b_i for b_i in idxs if b_i != a_i), key=lambda b: float(gram_raw[a_i, b]))
                pos_list.append((a_i, best_b))
    # Hard cross-signature negatives: highest raw cosine with a DIFFERENT label
    order_i = rng.permutation(N)
    for a_i in order_i:
        lb_a = labels[int(a_i)]
        row = gram_raw[int(a_i)]
        best_n = -1
        best_s = -1e9
        for b_i in range(N):
            if b_i != int(a_i) and labels[b_i] != lb_a and float(row[b_i]) > best_s:
                best_s = float(row[b_i])
                best_n = b_i
        if best_n >= 0:
            neg_list.append((int(a_i), best_n))

    if len(pos_list) > max_pairs:
        pick = rng.choice(len(pos_list), size=max_pairs, replace=False)
        pos_list = [pos_list[int(i)] for i in pick]
    if len(neg_list) > max_pairs:
        pick = rng.choice(len(neg_list), size=max_pairs, replace=False)
        neg_list = [neg_list[int(i)] for i in pick]

    pos_arr = np.asarray(pos_list, dtype=np.int64) if pos_list else np.zeros((0, 2), dtype=np.int64)
    neg_arr = np.asarray(neg_list, dtype=np.int64) if neg_list else np.zeros((0, 2), dtype=np.int64)
    raw_margin = _mean_pair_margin(Xn, pos_arr, neg_arr)

    # 3. Optimize diagonal SPD weights w >= 0 in whitened space (scaling W_white rows by sqrt(w))
    lam = max(1e-6, float(l2_reg))
    if pos_arr.size > 0 and neg_arr.size > 0:
        # Precompute elementwise products for fast vectorized objective + gradient
        P_prod = H[pos_arr[:, 0]] * H[pos_arr[:, 1]]  # (Mp, r)
        N_prod = H[neg_arr[:, 0]] * H[neg_arr[:, 1]]  # (Mn, r)
        # Normalize row energy so inner product behaves like cosine scale
        p_norm = np.maximum(1e-6, np.linalg.norm(H[pos_arr[:, 0]], axis=1) * np.linalg.norm(H[pos_arr[:, 1]], axis=1))
        n_norm = np.maximum(1e-6, np.linalg.norm(H[neg_arr[:, 0]], axis=1) * np.linalg.norm(H[neg_arr[:, 1]], axis=1))
        P_scaled = P_prod / p_norm[:, None]
        N_scaled = N_prod / n_norm[:, None]

        # Pair positive & negative margins (aligned up to min(Mp, Mn))
        m_min = min(P_scaled.shape[0], N_scaled.shape[0])
        D_mat = P_scaled[:m_min] - N_scaled[:m_min]  # (m_min, r)
        scale_t = 4.0

        def _obj_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            margins = scale_t * (D_mat @ w)
            loss_vec = np.logaddexp(0.0, -margins)
            reg_term = 0.5 * lam * float(np.sum((w - 1.0) ** 2))
            loss = float(np.mean(loss_vec) + reg_term)
            prob_neg = np.exp(-np.logaddexp(0.0, margins))
            grad = (scale_t * (D_mat.T @ (-prob_neg))) / float(m_min) + lam * (w - 1.0)
            return loss, grad

        w0 = np.ones(r, dtype=np.float64)
        bounds = [(0.1, 4.0)] * r
        res = minimize(_obj_and_grad, w0, method="L-BFGS-B", jac=True, bounds=bounds)
        w_opt = np.clip(res.x, 0.1, 4.0)
        converged = bool(res.success)
    else:
        w_opt = np.ones(r, dtype=np.float64)
        converged = True

    L = np.sqrt(w_opt)[:, None] * W_white  # shape (r, d)
    Z = Xc @ L.T
    Z_norms = np.maximum(1e-12, np.linalg.norm(Z, axis=1, keepdims=True))
    Zn = Z / Z_norms

    # M8.1: Optional held-out query MRR shrinkage gate (prevents noisy whitening regressions)
    best_alpha = 1.0
    back_proj: np.ndarray | None = None
    raw_mrr = 0.0
    best_mrr = 0.0
    accepted = True
    if eval_query_embeddings is not None and eval_true_indices is not None and len(eval_true_indices) > 0:
        Eq = np.asarray(eval_query_embeddings, dtype=np.float64)
        if Eq.ndim == 2 and Eq.shape[1] == d and Eq.shape[0] == len(eval_true_indices):
            Eqn = Eq / np.maximum(1e-12, np.linalg.norm(Eq, axis=1, keepdims=True))
            y_ev = [int(idx) for idx in eval_true_indices]
            back_proj = Vt[:r]  # shape (r, d)

            def _eval_mrr(D_mat: np.ndarray, Q_mat: np.ndarray) -> float:
                sims_ev = Q_mat @ D_mat.T
                rr_sum = 0.0
                for qi_e, g_idx in enumerate(y_ev):
                    row_e = sims_ev[qi_e]
                    rr_sum += 1.0 / (float(np.sum(row_e > row_e[g_idx])) + 1.0)
                return rr_sum / float(max(1, len(y_ev)))

            raw_mrr = _eval_mrr(Xn, Eqn)
            best_mrr = raw_mrr
            best_alpha = 0.0
            Z_doc_amb = (Xc @ L.T) @ back_proj
            Z_doc_amb /= np.maximum(1e-12, np.linalg.norm(Z_doc_amb, axis=1, keepdims=True))
            Z_q_amb = ((Eqn - mu[None, :]) @ L.T) @ back_proj
            Z_q_amb /= np.maximum(1e-12, np.linalg.norm(Z_q_amb, axis=1, keepdims=True))

            for a_val in shrinkage_grid:
                af = max(0.0, min(1.0, float(a_val)))
                if af <= 1e-12:
                    continue
                Db = (1.0 - af) * Xn + af * Z_doc_amb
                Db /= np.maximum(1e-12, np.linalg.norm(Db, axis=1, keepdims=True))
                Qb = (1.0 - af) * Eqn + af * Z_q_amb
                Qb /= np.maximum(1e-12, np.linalg.norm(Qb, axis=1, keepdims=True))
                cand_mrr = _eval_mrr(Db, Qb)
                if cand_mrr > best_mrr + 1e-6:
                    best_mrr = cand_mrr
                    best_alpha = af
            accepted = bool(best_alpha > 0.0 and best_mrr > raw_mrr + 1e-6)
            if accepted:
                Zn = (1.0 - best_alpha) * Xn + best_alpha * Z_doc_amb
                Zn /= np.maximum(1e-12, np.linalg.norm(Zn, axis=1, keepdims=True))
            else:
                Zn = Xn

    warped_v, warped_rho = compute_vendi_semantic_volume(Zn, kernel="cosine")
    warped_margin = _mean_pair_margin(Zn, pos_arr, neg_arr)

    return RiemannianMetricResult(
        mean_vec=mu,
        projection_matrix=L,
        rank=r,
        raw_v_sem=float(raw_v),
        warped_v_sem=float(warped_v),
        raw_crowding_rho=float(raw_rho),
        warped_crowding_rho=float(warped_rho),
        raw_margin=float(raw_margin),
        warped_margin=float(warped_margin),
        converged=converged,
        shrinkage_alpha=float(best_alpha),
        back_projection=back_proj,
        heldout_raw_mrr=float(raw_mrr),
        heldout_warped_mrr=float(best_mrr),
        accepted=accepted,
    )


__all__ = [
    "RiemannianMetricResult",
    "fit_type_aware_riemannian_metric",
]
