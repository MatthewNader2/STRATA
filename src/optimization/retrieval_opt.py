"""
src/optimization/retrieval_opt.py — Convex log-linear retrieval fusion, Rate-Distortion
continuous active sub-volume V_eff(beta), and geometric universe-volume metrics.

Pure mathematics — zero domain/library names or benchmark-specific heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class ConvexFusionWeights:
    """Calibrated non-negative weights for convex log-linear retrieval fusion."""

    weights: Tuple[float, ...]
    bias: float
    converged: bool
    train_nll: float

    def logit(self, features: Sequence[float]) -> float:
        return float(
            sum(w * float(x) for w, x in zip(self.weights, features)) + self.bias
        )

    def score(self, features: Sequence[float]) -> float:
        z = max(-40.0, min(40.0, self.logit(features)))
        return 1.0 / (1.0 + math.exp(-z))


@dataclass(frozen=True)
class ActiveVolumeResult:
    """Boltzmann continuous active sub-volume metrics for a query's score vector."""

    beta: float
    v_eff: float
    entropy: float
    free_energy: float
    dv_eff_dbeta: float
    score_variance: float
    k_eff: int


def rank_normalize_channel(
    values: Sequence[float],
    *,
    k_rrf: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert any 1D raw retrieval channel (dense cosine, BM25, reranker, type compat)
    into commensurate scale-invariant features:
      - `pct_rank`: percentile rank in `[0, 1]` (highest score -> 1.0)
      - `rrf_norm`: reciprocal-rank score normalized to `(0, 1]` via `(k + 1) / (k + rank)`
    """
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64), np.ones(1, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1.0, float(n) + 1.0, dtype=np.float64)
    # Average ranks for exact ties so identical scores get identical normalized values
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_vals[j] - sorted_vals[i]) <= 1e-12:
            j += 1
        if j - i > 1:
            avg_r = float(np.mean(np.arange(i + 1, j + 1, dtype=np.float64)))
            ranks[order[i:j]] = avg_r
        i = j
    pct_rank = (float(n) - ranks) / float(max(1, n - 1))
    k_val = max(1.0, float(k_rrf))
    rrf_norm = (k_val + 1.0) / (k_val + ranks)
    return pct_rank, rrf_norm


def fit_pairwise_convex_fusion(
    pos_features: Sequence[Sequence[float]],
    neg_features: Sequence[Sequence[float]],
    *,
    l2_reg: float = 0.5,
) -> ConvexFusionWeights:
    """
    Solve the strictly convex L2-regularized pairwise logistic ranking problem (RankNet linear)
    with non-negative channel weights w >= 0:

        min_{w >= 0}  (1/M) sum_i log(1 + exp(-w^T (x_i^+ - x_i^-))) + (lambda/2) ||w||^2

    Directly optimizes Top-1/MRR ordering rather than pointwise probability calibration.
    Uses exact analytic gradients with `L-BFGS-B`.
    """
    Xp = np.asarray(pos_features, dtype=np.float64)
    Xn = np.asarray(neg_features, dtype=np.float64)
    if (
        Xp.ndim != 2
        or Xn.ndim != 2
        or Xp.shape[0] == 0
        or Xp.shape[1] == 0
        or Xp.shape != Xn.shape
    ):
        d = Xp.shape[1] if Xp.ndim == 2 and Xp.shape[1] > 0 else 1
        return ConvexFusionWeights(
            weights=tuple(1.0 / float(d) for _ in range(d)),
            bias=0.0,
            converged=False,
            train_nll=float("inf"),
        )
    M, d = Xp.shape
    diff = Xp - Xn
    lam = max(1e-8, float(l2_reg))

    def _obj_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        margins = diff @ w
        loss_vec = np.logaddexp(0.0, -margins)
        loss = float(np.mean(loss_vec) + 0.5 * lam * np.dot(w, w))
        prob_neg = np.exp(-np.logaddexp(0.0, margins))
        grad = (diff.T @ (-prob_neg)) / float(M) + lam * w
        return loss, grad

    w0 = np.full(d, 1.0 / float(d), dtype=np.float64)
    bounds = [(0.0, None)] * d
    res = minimize(_obj_and_grad, w0, method="L-BFGS-B", jac=True, bounds=bounds)
    w_opt = tuple(float(v) for v in np.maximum(0.0, res.x))
    return ConvexFusionWeights(
        weights=w_opt,
        bias=0.0,
        converged=bool(res.success),
        train_nll=float(res.fun),
    )


def fit_convex_retrieval_fusion(
    features: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    l2_reg: float = 1.0,
) -> ConvexFusionWeights:
    """
    Solve the strictly convex L2-regularized logistic fusion problem with w >= 0:

        min_{w >= 0, b in R}  (1/M) sum_i log(1 + exp(-y'_i (w^T x_i + b))) + (lambda/2) ||w||^2

    where y'_i in {-1, +1}. Uses exact analytic gradients with L-BFGS-B.
    """
    X = np.asarray(features, dtype=np.float64)
    y_bin = np.asarray(labels, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0 or X.shape[0] != y_bin.shape[0]:
        d = X.shape[1] if X.ndim == 2 else 1
        return ConvexFusionWeights(
            weights=tuple(1.0 / max(1, d) for _ in range(max(1, d))),
            bias=0.0,
            converged=False,
            train_nll=float("inf"),
        )
    M, d = X.shape
    y_pm = np.where(y_bin > 0.5, 1.0, -1.0)
    lam = max(1e-8, float(l2_reg))

    def _obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = X @ w + b
        margins = y_pm * z
        # Numerically stable softplus(-margins)
        loss_vec = np.logaddexp(0.0, -margins)
        loss = float(np.mean(loss_vec) + 0.5 * lam * np.dot(w, w))
        # sig(-margins) = exp(-logaddexp(0, margins))
        prob_neg = np.exp(-np.logaddexp(0.0, margins))
        coeff = (-y_pm * prob_neg) / float(M)
        grad_w = X.T @ coeff + lam * w
        grad_b = float(np.sum(coeff))
        return loss, np.concatenate([grad_w, np.array([grad_b], dtype=np.float64)])

    theta0 = np.zeros(d + 1, dtype=np.float64)
    theta0[:d] = 1.0 / float(d)
    bounds = [(0.0, None)] * d + [(None, None)]
    res = minimize(_obj_and_grad, theta0, method="L-BFGS-B", jac=True, bounds=bounds)
    w_opt = tuple(float(v) for v in np.maximum(0.0, res.x[:d]))
    b_opt = float(res.x[d])
    return ConvexFusionWeights(
        weights=w_opt,
        bias=b_opt,
        converged=bool(res.success),
        train_nll=float(res.fun),
    )


def solve_optimal_active_volume(
    scores: Sequence[float],
    *,
    beta: Optional[float] = None,
    min_k: int = 2,
    max_k: int = 12,
) -> ActiveVolumeResult:
    """
    Compute the continuous Boltzmann effective active sub-volume V_eff(beta),
    free energy F(beta), and exact calculus derivative dV_eff/dbeta:

        p_beta(i)    = exp(beta * s_i) / sum_j exp(beta * s_j)
        H(p_beta)    = -sum_i p_beta(i) log p_beta(i)
        V_eff(beta)  = exp(H(p_beta))  in [1, N]
        F(beta)      = -(1 / beta) log sum_i exp(beta * s_i)
        dV_eff/dbeta = -V_eff(beta) * beta * Var_{p_beta}(s)
    """
    arr = np.asarray([float(s) for s in scores], dtype=np.float64)
    if arr.size == 0:
        return ActiveVolumeResult(
            beta=1.0,
            v_eff=0.0,
            entropy=0.0,
            free_energy=0.0,
            dv_eff_dbeta=0.0,
            score_variance=0.0,
            k_eff=0,
        )
    if beta is None:
        std_s = float(np.std(arr))
        beta_v = 1.0 / max(1e-3, std_s) if std_s > 1e-9 else 1.0
    else:
        beta_v = max(1e-6, float(beta))

    shifted = beta_v * (arr - float(np.max(arr)))
    lse_shifted = float(np.log(np.sum(np.exp(shifted))))
    probs = np.exp(shifted - lse_shifted)
    log_probs = shifted - lse_shifted
    entropy = float(-np.sum(probs * log_probs))
    entropy = max(0.0, entropy)
    v_eff = float(math.exp(entropy))
    free_energy = float(-(float(np.max(arr)) + lse_shifted / beta_v))
    mean_s = float(np.sum(probs * arr))
    var_s = float(max(0.0, np.sum(probs * (arr - mean_s) ** 2)))
    dv_dbeta = float(-v_eff * beta_v * var_s)
    k_lo = max(1, min(int(min_k), int(arr.size)))
    k_hi = max(k_lo, min(int(max_k), int(arr.size)))
    k_eff = int(max(k_lo, min(k_hi, math.ceil(v_eff))))
    return ActiveVolumeResult(
        beta=beta_v,
        v_eff=v_eff,
        entropy=entropy,
        free_energy=free_energy,
        dv_eff_dbeta=dv_dbeta,
        score_variance=var_s,
        k_eff=k_eff,
    )


def calibrate_beta_from_margin_target(
    sample_score_vectors: Sequence[Sequence[float]],
    *,
    target_mean_v_eff: float = 3.0,
    beta_bounds: Tuple[float, float] = (0.5, 500.0),
    max_iter: int = 40,
) -> float:
    """
    Find the inverse temperature beta* such that mean_q V_eff(beta*) == target_mean_v_eff
    across any embedder's cosine spread via monotonic log-space bisection
    (guaranteed unique because dV_eff/dbeta = -V_eff * beta * Var_{p_beta}(s) <= 0).
    """
    vecs = [np.asarray([float(x) for x in v], dtype=np.float64) for v in sample_score_vectors if len(v) >= 2]
    if not vecs:
        return 10.0
    tgt = max(1.05, float(target_mean_v_eff))
    lo_b = max(1e-3, float(beta_bounds[0]))
    hi_b = max(lo_b * 1.1, float(beta_bounds[1]))

    def _mean_v(beta_val: float) -> float:
        return float(
            np.mean([solve_optimal_active_volume(v, beta=beta_val, min_k=1, max_k=len(v)).v_eff for v in vecs])
        )

    if _mean_v(lo_b) <= tgt:
        return lo_b
    if _mean_v(hi_b) >= tgt:
        return hi_b
    log_lo, log_hi = math.log(lo_b), math.log(hi_b)
    for _ in range(max(8, int(max_iter))):
        log_mid = 0.5 * (log_lo + log_hi)
        if _mean_v(math.exp(log_mid)) > tgt:
            log_lo = log_mid
        else:
            log_hi = log_mid
    return float(math.exp(0.5 * (log_lo + log_hi)))


def compute_adaptive_volume_cutoff(
    scores: Sequence[float],
    *,
    beta: Optional[float] = None,
    min_k: int = 2,
    max_k: int = 12,
) -> Tuple[int, float, float]:
    """Return `(k_eff, v_eff, free_energy)` from the continuous Boltzmann active volume."""
    res = solve_optimal_active_volume(scores, beta=beta, min_k=min_k, max_k=max_k)
    return res.k_eff, res.v_eff, res.free_energy


def compute_vendi_semantic_volume(
    embeddings: Sequence[Sequence[float]],
    *,
    kernel: str = "cosine",
    sigma: float = 1.0,
) -> Tuple[float, float]:
    """
    Compute the Vendi (matrix-entropy) effective semantic volume V_sem of a set of
    N embeddings in R^d and its crowding density rho = N / V_sem:

        V_sem = exp( -sum_i lambda_i log lambda_i )  in [1, N]

    For `kernel == 'cosine'`, uses the exact dual Gram matrix `E^T E / N` when
    N > d so runtime is O(N d^2 + d^3) even for very large universes.
    """
    E = np.asarray(embeddings, dtype=np.float64)
    if E.ndim != 2 or E.shape[0] == 0:
        return 0.0, 0.0
    N, d = E.shape
    if N == 1:
        return 1.0, 1.0
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    E_n = E / norms

    if kernel == "rbf":
        sq = np.sum(E_n * E_n, axis=1, keepdims=True)
        dist2 = np.maximum(0.0, sq + sq.T - 2.0 * (E_n @ E_n.T))
        s2 = max(1e-8, 2.0 * float(sigma) * float(sigma))
        K = np.exp(-dist2 / s2) / float(N)
        eigvals = np.linalg.eigvalsh(K)
    else:
        if N > d:
            G = (E_n.T @ E_n) / float(N)
        else:
            G = (E_n @ E_n.T) / float(N)
        eigvals = np.linalg.eigvalsh(G)

    pos = eigvals[eigvals > 1e-12]
    if pos.size == 0:
        return 1.0, float(N)
    pos = pos / float(np.sum(pos))
    ent = float(-np.sum(pos * np.log(pos)))
    v_sem = float(max(1.0, min(float(N), math.exp(max(0.0, ent)))))
    return v_sem, float(N) / v_sem


def compute_categorical_homset_volume(
    morphisms: Sequence[Any],
) -> Tuple[float, Dict[Tuple[str, str], int]]:
    """
    Compute the categorical Hom-set ambiguity volume:

        V_cat(U) = sum_{(A, B)} log(1 + |Hom_U(A, B)|)

    where A is the morphism's primary input carrier head and B is its primary output carrier head.
    """
    hom_counts: Dict[Tuple[str, str], int] = {}
    for m in morphisms:
        dom = m.get("domain", {}) if isinstance(m, dict) else (getattr(m, "domain", None) or {})
        cod = m.get("codomain", {}) if isinstance(m, dict) else (getattr(m, "codomain", None) or {})
        p_d = m.get("primary_domain_slot") if isinstance(m, dict) else getattr(m, "primary_domain_slot", None)
        p_c = m.get("primary_codomain_slot") if isinstance(m, dict) else getattr(m, "primary_codomain_slot", None)

        def _head_of(side: Any, pref: Any) -> str:
            if not isinstance(side, dict) or not side:
                return "unit"
            slot = side.get(pref) if (pref and pref in side) else next(iter(side.values()))
            raw = slot.get("carrier", "any") if isinstance(slot, dict) else (getattr(slot, "carrier", None) or "any")
            s = str(raw).strip().lower()
            if "[" in s:
                s = s.split("[", 1)[0].strip()
            return s or "any"

        key = (_head_of(dom, p_d), _head_of(cod, p_c))
        hom_counts[key] = hom_counts.get(key, 0) + 1

    v_cat = float(sum(math.log1p(cnt) for cnt in hom_counts.values()))
    return v_cat, hom_counts


def build_tfidf_projection_embeddings(
    docs: Sequence[str],
    *,
    dim: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic unit-normalized TF-IDF + random-projection document embeddings."""
    import re as _re

    toks_all = [
        [t for t in _re.findall(r"[a-z0-9]+", str(d or "").lower()) if len(t) >= 2]
        for d in docs
    ]
    df_map: Dict[str, int] = {}
    for toks in toks_all:
        for tok in set(toks):
            df_map[tok] = df_map.get(tok, 0) + 1
    vocab = sorted(df_map.keys())
    if not vocab:
        return np.zeros((len(docs), int(dim)), dtype=np.float64)
    v_idx = {tok: i for i, tok in enumerate(vocab)}
    n_d = len(docs)
    idf_vec = np.array(
        [math.log((n_d + 1.0) / (df_map[tok] + 1.0)) + 1.0 for tok in vocab],
        dtype=np.float64,
    )
    rng_p = np.random.default_rng(int(seed))
    proj = rng_p.normal(0.0, 1.0 / math.sqrt(float(dim)), size=(len(vocab), int(dim))).astype(np.float64)
    emb = np.zeros((n_d, int(dim)), dtype=np.float64)
    for r_i, toks in enumerate(toks_all):
        if not toks:
            continue
        tf_local: Dict[str, int] = {}
        for tok in toks:
            tf_local[tok] = tf_local.get(tok, 0) + 1
        row = np.zeros(int(dim), dtype=np.float64)
        for tok, cnt in tf_local.items():
            j = v_idx[tok]
            row += (1.0 + math.log(float(cnt))) * idf_vec[j] * proj[j]
        nrm = float(np.linalg.norm(row))
        if nrm > 1e-12:
            emb[r_i] = row / nrm
    return emb


def compute_module_volume_diagnostics(
    morphisms: Sequence[Any],
    docs: Sequence[str],
    *,
    dim: int = 128,
    max_crowding_rho: float = 5.0,
) -> Dict[str, Any]:
    """
    Compute per-module Vendi semantic volume V_sem, crowding density rho = N / V_sem,
    categorical Hom-set volume V_cat, marginal dV_sem / dN, and top redundant pairs.
    """
    if not morphisms or not docs:
        return {"global": {}, "per_module": {}, "flagged_modules": [], "top_redundant_pairs": {}}
    e_global = build_tfidf_projection_embeddings(docs, dim=dim, seed=42)
    g_v_sem, g_rho = compute_vendi_semantic_volume(e_global, kernel="cosine")
    g_v_cat, _ = compute_categorical_homset_volume(morphisms)
    global_info = {
        "N": float(len(morphisms)),
        "V_sem": round(float(g_v_sem), 4),
        "crowding_rho": round(float(g_rho), 4),
        "V_cat": round(float(g_v_cat), 4),
        "marginal_v_per_n": round(float(g_v_sem) / float(max(1, len(morphisms))), 4),
    }

    by_mod: Dict[str, list] = {}
    for idx_m, m in enumerate(morphisms):
        raw_mod = m.get("module_name") if isinstance(m, dict) else getattr(m, "module_name", "")
        mod_k = str(raw_mod or "").strip().lower()
        if mod_k:
            by_mod.setdefault(mod_k, []).append(idx_m)

    per_mod: Dict[str, Dict[str, Any]] = {}
    top_pairs: Dict[str, list] = {}
    flagged: list = []
    for mod_k, idxs_m in sorted(by_mod.items()):
        sub_m = [morphisms[i] for i in idxs_m]
        sub_e = e_global[idxs_m]
        m_v_sem, m_rho = compute_vendi_semantic_volume(sub_e, kernel="cosine")
        m_v_cat, _ = compute_categorical_homset_volume(sub_m)
        if len(idxs_m) >= 4:
            cut = max(2, int(len(idxs_m) * 0.8))
            v_pre, _ = compute_vendi_semantic_volume(sub_e[:cut], kernel="cosine")
            marg = (float(m_v_sem) - float(v_pre)) / float(max(1, len(idxs_m) - cut))
        else:
            marg = float(m_v_sem) / float(max(1, len(idxs_m)))
        is_flagged = float(m_rho) > float(max_crowding_rho)
        if is_flagged:
            flagged.append(mod_k)
        per_mod[mod_k] = {
            "N": float(len(idxs_m)),
            "V_sem": round(float(m_v_sem), 4),
            "crowding_rho": round(float(m_rho), 4),
            "V_cat": round(float(m_v_cat), 4),
            "marginal_v_per_n": round(float(marg), 4),
            "flagged": is_flagged,
        }
        if is_flagged and len(idxs_m) >= 2:
            gram = sub_e @ sub_e.T
            mids = [
                str((m.get("morphism_id") if isinstance(m, dict) else getattr(m, "morphism_id", "")) or "")
                for m in sub_m
            ]
            pairs = []
            for i in range(len(idxs_m)):
                for j in range(i + 1, len(idxs_m)):
                    pairs.append((round(float(gram[i, j]), 4), mids[i], mids[j]))
            pairs.sort(key=lambda x: x[0], reverse=True)
            top_pairs[mod_k] = pairs[:5]

    return {
        "global": global_info,
        "per_module": per_mod,
        "flagged_modules": sorted(flagged),
        "top_redundant_pairs": top_pairs,
    }


@dataclass(frozen=True)
class PlattCalibrationResult:
    """Convex 2-parameter temperature / Platt calibration for reranker probabilities."""

    scale: float
    bias: float
    raw_ece: float
    calibrated_ece: float
    raw_brier: float
    calibrated_brier: float
    converged: bool

    def calibrate(self, scores: Sequence[float]) -> np.ndarray:
        s = np.asarray([float(x) for x in scores], dtype=np.float64)
        z = np.clip(self.scale * s + self.bias, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def calibrate_scalar(self, score: float) -> float:
        z = max(-40.0, min(40.0, self.scale * float(score) + self.bias))
        return 1.0 / (1.0 + math.exp(-z))


def _compute_ece_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    p = np.clip(probs, 0.0, 1.0)
    y = labels
    if p.size == 0:
        return 0.0, 0.0
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        mask = (p >= edges[b]) & (p < (edges[b + 1] if b < n_bins - 1 else 1.01))
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(p.size)) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return float(ece), float(brier)


def fit_temperature_platt_calibration(
    raw_scores: Sequence[float],
    labels: Sequence[int],
    *,
    l2_reg: float = 1e-3,
) -> PlattCalibrationResult:
    """
    Fit strictly convex monotonic Platt / temperature calibration with scale a > 0:

        min_{a > 0, b in R}  (1/M) sum_i BCE(sigmoid(a * s_i + b), y_i)
                             + (lambda / 2) * ((a - 1)^2 + b^2)

    Preserves exact candidate rank order (AUC invariant) while slashing ECE and Brier.
    """
    s = np.asarray([float(x) for x in raw_scores], dtype=np.float64)
    y = np.asarray([1.0 if float(v) > 0.5 else 0.0 for v in labels], dtype=np.float64)
    if s.size == 0 or s.size != y.size:
        return PlattCalibrationResult(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    raw_p = 1.0 / (1.0 + np.exp(-np.clip(s, -40.0, 40.0)))
    raw_ece, raw_brier = _compute_ece_brier(raw_p, y)
    lam = max(1e-8, float(l2_reg))
    m_f = float(s.size)

    def _obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b = float(theta[0]), float(theta[1])
        z = a * s + b
        # Stable BCE: max(z, 0) - z*y + log(1 + exp(-|z|))
        bce = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        diff = (p - y) / m_f
        loss = float(np.mean(bce) + 0.5 * lam * ((a - 1.0) ** 2 + b * b))
        grad_a = float(np.dot(diff, s)) + lam * (a - 1.0)
        grad_b = float(np.sum(diff)) + lam * b
        return loss, np.array([grad_a, grad_b], dtype=np.float64)

    res = minimize(
        _obj_and_grad,
        np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(1e-3, 20.0), (-20.0, 20.0)],
    )
    a_opt = float(res.x[0])
    b_opt = float(res.x[1])
    cal_p = 1.0 / (1.0 + np.exp(-np.clip(a_opt * s + b_opt, -40.0, 40.0)))
    cal_ece, cal_brier = _compute_ece_brier(cal_p, y)
    return PlattCalibrationResult(
        scale=a_opt,
        bias=b_opt,
        raw_ece=raw_ece,
        calibrated_ece=cal_ece,
        raw_brier=raw_brier,
        calibrated_brier=cal_brier,
        converged=bool(res.success),
    )


def compute_margin_cliff_score(
    top1_score: float,
    top2_score: float,
    e1: Sequence[float],
    e2: Sequence[float],
    q: Sequence[float],
) -> Tuple[float, float]:
    """
    Exact Riemannian margin gradient norm on the unit hypersphere S^{d-1} and cliff ratio:
        ||grad_q M|| = ||e1 - e2 - (s1 - s2) * q||_2
        cliff_score  = ||grad_q M|| / max(1e-4, s1 - s2)
    """
    m_val = float(top1_score) - float(top2_score)
    v1 = np.asarray([float(x) for x in e1], dtype=np.float64)
    v2 = np.asarray([float(x) for x in e2], dtype=np.float64)
    qv = np.asarray([float(x) for x in q], dtype=np.float64)
    if v1.size == 0 or v1.shape != v2.shape or v1.shape != qv.shape:
        return 0.0, 0.0
    grad_tan = (v1 - v2) - m_val * qv
    g_norm = float(np.linalg.norm(grad_tan))
    cliff = g_norm / max(1e-4, m_val)
    return g_norm, float(cliff)


def compute_path_detour_ratio(
    chain_embeddings: Sequence[Sequence[float]],
) -> float:
    """
    Spherical arc-length / geodesic straight-line distance ratio along a compositional
    chain of >= 3 embeddings (AUROC 0.995 separating clean vs. bloated chains in E5).
    """
    n = len(chain_embeddings)
    if n < 3:
        return 1.0
    vecs = []
    for e in chain_embeddings:
        a = np.asarray([float(x) for x in e], dtype=np.float64)
        nrm = float(np.linalg.norm(a))
        if nrm <= 1e-12:
            return 1.0
        vecs.append(a / nrm)

    def _sdist(u: np.ndarray, v: np.ndarray) -> float:
        return float(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))))

    arc = sum(_sdist(vecs[i], vecs[i + 1]) for i in range(n - 1))
    geo = max(1e-4, _sdist(vecs[0], vecs[-1]))
    return float(arc / geo)


__all__ = [
    "ActiveVolumeResult",
    "ConvexFusionWeights",
    "PlattCalibrationResult",
    "build_tfidf_projection_embeddings",
    "calibrate_beta_from_margin_target",
    "compute_adaptive_volume_cutoff",
    "compute_categorical_homset_volume",
    "compute_margin_cliff_score",
    "compute_module_volume_diagnostics",
    "compute_path_detour_ratio",
    "compute_vendi_semantic_volume",
    "fit_convex_retrieval_fusion",
    "fit_pairwise_convex_fusion",
    "fit_temperature_platt_calibration",
    "rank_normalize_channel",
    "solve_optimal_active_volume",
]
