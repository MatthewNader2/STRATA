"""
src/optimization/info_theory.py — Reusable Information-Theoretic primitives for
measuring STRATA layers, retrieval channels, formal grammar entropy reduction,
model Pass@K ceilings, conformal Fisher information, and active clarification EIG.

Pure mathematics — zero domain/library/model names.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def _binary_entropy_bits(p: float) -> float:
    pc = max(0.0, min(1.0, float(p)))
    if pc <= 1e-12 or pc >= 1.0 - 1e-12:
        return 0.0
    return float(-(pc * math.log2(pc) + (1.0 - pc) * math.log2(1.0 - pc)))


@dataclass(frozen=True)
class FanoBoundResult:
    """Fano's inequality lower bound on classification/retrieval error."""

    universe_size_n: int
    universe_entropy_bits: float
    mutual_info_bits: float
    info_deficit_bits: float
    min_error_rate: float
    max_achievable_accuracy: float


def estimate_fano_error_bound(
    mutual_info_bits: float,
    universe_size_n: int,
) -> FanoBoundResult:
    """
    Invert Fano's inequality:
        H(M | Q) <= H_2(P_e) + P_e * log2(N - 1)
    to find the exact tightest error lower bound P_e^min consistent with I(Q; M).
    """
    n = max(2, int(universe_size_n))
    h_u = math.log2(float(n))
    mi = max(0.0, min(h_u, float(mutual_info_bits)))
    cond_h = max(0.0, h_u - mi)
    log_nm1 = math.log2(float(n - 1))

    # Solve H_2(p) + p * log2(N - 1) = cond_h for p in [0, (N-1)/N] via bisection
    p_hi_cap = float(n - 1) / float(n)
    if cond_h <= 1e-12:
        p_min = 0.0
    elif cond_h >= h_u - 1e-12:
        p_min = p_hi_cap
    else:
        lo, hi = 0.0, p_hi_cap
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            rhs = _binary_entropy_bits(mid) + mid * log_nm1
            if rhs < cond_h:
                lo = mid
            else:
                hi = mid
        p_min = lo
    return FanoBoundResult(
        universe_size_n=n,
        universe_entropy_bits=h_u,
        mutual_info_bits=mi,
        info_deficit_bits=cond_h,
        min_error_rate=float(p_min),
        max_achievable_accuracy=float(max(0.0, min(1.0, 1.0 - p_min))),
    )


@dataclass(frozen=True)
class InfoNCEResult:
    """Tight temperature-optimized InfoNCE mutual information lower bound (in bits)."""

    mi_bits: float
    best_temperature: float
    top1_acc: float
    fano_ceiling: float
    n_queries: int
    n_items: int


def estimate_infonce_mutual_info(
    sim_matrix: Sequence[Sequence[float]],
    *,
    temperature: Optional[float] = None,
    true_indices: Optional[Sequence[int]] = None,
) -> InfoNCEResult:
    """
    Compute the InfoNCE lower bound on mutual information I(Q; M) in bits:

        I_InfoNCE(tau) = log2(N) - (1/M) sum_i [-log2 softmax(s_i / tau)_{y_i}]

    When `temperature` is None, maximizes I_InfoNCE over `tau > 0` via bounded Brent search.
    """
    S = np.asarray(sim_matrix, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] == 0 or S.shape[1] < 2:
        return InfoNCEResult(0.0, 1.0, 0.0, 0.0, 0, 0)
    M, N = S.shape
    y = np.arange(M, dtype=np.int64) % N if true_indices is None else np.asarray(true_indices, dtype=np.int64)
    log2_n = math.log2(float(N))
    inv_ln2 = 1.0 / math.log(2.0)

    def _neg_mi(log_tau: float) -> float:
        tau = math.exp(log_tau)
        logits = S / tau
        logits = logits - np.max(logits, axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(logits), axis=1))
        pos = logits[np.arange(M), y]
        ce_bits = float(np.mean(lse - pos)) * inv_ln2
        mi = log2_n - ce_bits
        return -mi

    if temperature is not None:
        best_tau = max(1e-4, float(temperature))
        best_mi = max(0.0, -_neg_mi(math.log(best_tau)))
    else:
        opt = minimize_scalar(_neg_mi, bounds=(math.log(0.002), math.log(5.0)), method="bounded")
        best_tau = float(math.exp(opt.x))
        best_mi = max(0.0, float(-opt.fun))

    top1 = float(np.mean(np.argmax(S, axis=1) == y))
    fano = estimate_fano_error_bound(best_mi, N)
    return InfoNCEResult(
        mi_bits=float(best_mi),
        best_temperature=best_tau,
        top1_acc=top1,
        fano_ceiling=fano.max_achievable_accuracy,
        n_queries=M,
        n_items=N,
    )


@dataclass(frozen=True)
class DPILedgerResult:
    """Layer-by-layer Data-Processing Inequality bit-loss ledger."""

    stage_names: Tuple[str, ...]
    stage_bits: Tuple[float, ...]
    bit_loss_by_transition: Tuple[Tuple[str, float], ...]
    worst_bottleneck: str
    dpi_monotone: bool


def compute_layer_dpi_ledger(
    stage_names: Sequence[str],
    stage_bits: Sequence[float],
    *,
    universe_entropy_bits: Optional[float] = None,
) -> DPILedgerResult:
    """
    Track retained mutual information (bits) across sequential pipeline layers and
    quantify the exact bit-loss at each transition (`I_{l-1} - I_l`).
    """
    names = tuple(str(s) for s in stage_names)
    bits = tuple(float(b) for b in stage_bits)
    if len(names) != len(bits) or len(names) < 2:
        return DPILedgerResult(names, bits, (), "", True)
    losses: list[Tuple[str, float]] = []
    dpi_ok = True
    for i in range(1, len(names)):
        delta = bits[i - 1] - bits[i]
        if delta < -1e-6:
            dpi_ok = False
        losses.append((f"{names[i - 1]}->{names[i]}", float(delta)))
    if universe_entropy_bits is not None and bits[0] > float(universe_entropy_bits) + 1e-6:
        dpi_ok = False
    worst_name, _worst_val = max(losses, key=lambda kv: kv[1])
    return DPILedgerResult(
        stage_names=names,
        stage_bits=bits,
        bit_loss_by_transition=tuple(losses),
        worst_bottleneck=worst_name,
        dpi_monotone=dpi_ok,
    )


@dataclass(frozen=True)
class GBNFInfoGainResult:
    """Entropy reduction (in bits) achieved by formal grammar / type-constrained decoding."""

    total_free_bits: float
    total_constrained_bits: float
    total_bits_saved: float
    mean_bits_saved_per_token: float
    reduction_ratio: float


def compute_gbnf_entropy_reduction(
    free_token_entropies_bits: Sequence[float],
    constrained_token_entropies_bits: Sequence[float],
) -> GBNFInfoGainResult:
    """Compute exact hallucination-entropy bits eliminated by grammar constraints."""
    free_a = np.asarray([max(0.0, float(x)) for x in free_token_entropies_bits], dtype=np.float64)
    cons_a = np.asarray([max(0.0, float(x)) for x in constrained_token_entropies_bits], dtype=np.float64)
    n = min(free_a.size, cons_a.size)
    if n == 0:
        return GBNFInfoGainResult(0.0, 0.0, 0.0, 0.0, 0.0)
    tot_f = float(np.sum(free_a[:n]))
    tot_c = float(np.sum(cons_a[:n]))
    saved = tot_f - tot_c
    ratio = (saved / tot_f) if tot_f > 1e-12 else 0.0
    return GBNFInfoGainResult(
        total_free_bits=tot_f,
        total_constrained_bits=tot_c,
        total_bits_saved=saved,
        mean_bits_saved_per_token=saved / float(n),
        reduction_ratio=ratio,
    )


@dataclass(frozen=True)
class PassAtKCeilingResult:
    """Exact theoretical Pass@K ceiling derived from ground-truth surprisal bits."""

    mean_surprisal_bits: float
    pass_at_k: Dict[int, float]
    hard_floor_fraction: float
    n_tasks: int


def compute_pass_at_k_ceiling(
    gt_surprisal_bits: Sequence[float],
    k_values: Sequence[int] = (1, 4, 8, 16),
) -> PassAtKCeilingResult:
    """
    Given per-task ground-truth sequence surprisal `S_i = -log2 p_theta(y*_i | x_i)`,
    compute exact independent-sampling ceiling `Pass@K = 1 - (1 - 2^{-S_i})^K`.
    """
    surp = np.asarray([max(0.0, float(s)) for s in gt_surprisal_bits], dtype=np.float64)
    if surp.size == 0:
        return PassAtKCeilingResult(0.0, {int(k): 0.0 for k in k_values}, 0.0, 0)
    # Use log-space to avoid underflow when S_i is large
    probs = np.exp2(-np.clip(surp, 0.0, 1000.0))
    pak: Dict[int, float] = {}
    for k in k_values:
        kv = max(1, int(k))
        # 1 - (1 - p)^k = -expm1(k * log1p(-p))
        vals = -np.expm1(float(kv) * np.log1p(-np.clip(probs, 0.0, 1.0 - 1e-15)))
        vals = np.where(probs >= 1.0 - 1e-15, 1.0, vals)
        pak[kv] = float(np.mean(vals))
    hard_frac = float(np.mean(probs < 1e-6))
    return PassAtKCeilingResult(
        mean_surprisal_bits=float(np.mean(surp)),
        pass_at_k=pak,
        hard_floor_fraction=hard_frac,
        n_tasks=int(surp.size),
    )


@dataclass(frozen=True)
class FisherBoundaryResult:
    """Fisher Information & divergence around the conformal refusal boundary tau."""

    tau: float
    fisher_info_at_tau: float
    kl_in_to_ood_bits: float
    js_divergence_bits: float
    in_mean: float
    ood_mean: float


def compute_fisher_info_boundary(
    in_scores: Sequence[float],
    ood_scores: Sequence[float],
    tau: float,
) -> FisherBoundaryResult:
    """
    Compute Gaussian-smoothed Fisher Information `I(tau) = (d/ds log p(in|s))^2`
    around the conformal refusal threshold `tau`, plus symmetric JS divergence.
    """
    s_in = np.asarray([float(x) for x in in_scores], dtype=np.float64)
    s_ood = np.asarray([float(x) for x in ood_scores], dtype=np.float64)
    if s_in.size < 2 or s_ood.size < 2:
        return FisherBoundaryResult(float(tau), 0.0, 0.0, 0.0, 0.0, 0.0)
    mu1, var1 = float(np.mean(s_in)), max(1e-6, float(np.var(s_in)))
    mu0, var0 = float(np.mean(s_ood)), max(1e-6, float(np.var(s_ood)))
    t = float(tau)
    # Derivative of log-odds ratio d/dt log(p_in(t) / p_ood(t))
    d_log_in = -(t - mu1) / var1
    d_log_ood = -(t - mu0) / var0
    score_diff = d_log_in - d_log_ood
    fisher_tau = float(score_diff * score_diff)

    # Exact univariate Gaussian KL(N1 || N0) in bits
    inv_ln2 = 1.0 / math.log(2.0)
    kl_nats = 0.5 * (math.log(var0 / var1) + (var1 + (mu1 - mu0) ** 2) / var0 - 1.0)
    kl_bits = max(0.0, float(kl_nats * inv_ln2))

    # Numerical JS divergence on shared grid
    lo = min(mu0 - 4.0 * math.sqrt(var0), mu1 - 4.0 * math.sqrt(var1))
    hi = max(mu0 + 4.0 * math.sqrt(var0), mu1 + 4.0 * math.sqrt(var1))
    grid = np.linspace(lo, hi, 256)
    p1 = np.exp(-0.5 * ((grid - mu1) ** 2) / var1) / math.sqrt(2.0 * math.pi * var1)
    p0 = np.exp(-0.5 * ((grid - mu0) ** 2) / var0) / math.sqrt(2.0 * math.pi * var0)
    p1 = np.maximum(1e-30, p1); p1 /= float(np.sum(p1))
    p0 = np.maximum(1e-30, p0); p0 /= float(np.sum(p0))
    pm = 0.5 * (p1 + p0)
    js_bits = float(
        0.5 * np.sum(p1 * np.log2(p1 / pm)) + 0.5 * np.sum(p0 * np.log2(p0 / pm))
    )
    return FisherBoundaryResult(
        tau=t,
        fisher_info_at_tau=fisher_tau,
        kl_in_to_ood_bits=kl_bits,
        js_divergence_bits=max(0.0, min(1.0, js_bits)),
        in_mean=mu1,
        ood_mean=mu0,
    )


@dataclass(frozen=True)
class ClarificationEIGResult:
    """Expected Information Gain (bits) for optimal single-slot disambiguation."""

    best_slot: Optional[str]
    best_eig_bits: float
    eig_by_slot: Dict[str, float]
    prior_entropy_bits: float


def compute_clarification_eig(
    candidate_probs: Sequence[float],
    slot_values_by_candidate: Sequence[Dict[str, Any]],
) -> ClarificationEIGResult:
    """
    Compute exact Shannon Expected Information Gain `I(Y; S_j) = H(Y) - H(Y | S_j)`
    for every slot `S_j` differentiating competing type-valid derivations.
    """
    probs = np.asarray([max(0.0, float(p)) for p in candidate_probs], dtype=np.float64)
    n = min(probs.size, len(slot_values_by_candidate))
    if n <= 1 or float(np.sum(probs[:n])) <= 1e-12:
        return ClarificationEIGResult(None, 0.0, {}, 0.0)
    p = probs[:n] / float(np.sum(probs[:n]))
    nz = p[p > 1e-15]
    h_prior = float(-np.sum(nz * np.log2(nz)))

    all_slots = sorted({str(k) for d in slot_values_by_candidate[:n] for k in d.keys()})
    eig_map: Dict[str, float] = {}
    for sk in all_slots:
        groups: Dict[str, float] = {}
        for i in range(n):
            v_key = repr(slot_values_by_candidate[i].get(sk, "__MISSING__"))
            groups[v_key] = groups.get(v_key, 0.0) + float(p[i])
        h_s = sum(-gv * math.log2(gv) for gv in groups.values() if gv > 1e-15)
        eig_map[sk] = max(0.0, float(h_s))

    # Since each candidate deterministically fixes its own slot value, H(S_j | Y) = 0 -> I(Y; S_j) = H(S_j)
    best_slot = max(eig_map.items(), key=lambda kv: kv[1])[0] if eig_map else None
    best_eig = eig_map[best_slot] if best_slot is not None else 0.0
    return ClarificationEIGResult(
        best_slot=best_slot,
        best_eig_bits=float(best_eig),
        eig_by_slot=eig_map,
        prior_entropy_bits=h_prior,
    )


@dataclass(frozen=True)
class MDLCompressionResult:
    """Minimum Description Length bit-savings from factoring flat morphisms into schemes."""

    flat_description_bits: float
    factored_description_bits: float
    bits_saved: float
    compression_ratio: float


def compute_mdl_compression_gain(
    flat_morphism_count: int,
    factored_scheme_count: int,
    mean_slots_flat: float,
    mean_slots_factored: float,
    *,
    bits_per_slot_spec: float = 12.0,
) -> MDLCompressionResult:
    """
    Estimate description-length bits of storing N flat morphisms vs. M parametric schemes
    (plus instance index tags log2(M) per concrete binding).
    """
    n_f = max(1, int(flat_morphism_count))
    n_s = max(1, int(factored_scheme_count))
    b_slot = max(1.0, float(bits_per_slot_spec))
    flat_bits = float(n_f) * (math.log2(float(n_f) + 1.0) + max(0.0, float(mean_slots_flat)) * b_slot)
    scheme_bits = float(n_s) * (math.log2(float(n_s) + 1.0) + max(0.0, float(mean_slots_factored)) * b_slot)
    dispatch_bits = float(n_f) * math.log2(float(n_s) + 1.0)
    factored_bits = scheme_bits + dispatch_bits
    saved = flat_bits - factored_bits
    ratio = (flat_bits / max(1e-6, factored_bits))
    return MDLCompressionResult(
        flat_description_bits=flat_bits,
        factored_description_bits=factored_bits,
        bits_saved=saved,
        compression_ratio=ratio,
    )


__all__ = [
    "ClarificationEIGResult",
    "DPILedgerResult",
    "FanoBoundResult",
    "FisherBoundaryResult",
    "GBNFInfoGainResult",
    "InfoNCEResult",
    "MDLCompressionResult",
    "PassAtKCeilingResult",
    "compute_clarification_eig",
    "compute_fisher_info_boundary",
    "compute_gbnf_entropy_reduction",
    "compute_layer_dpi_ledger",
    "compute_mdl_compression_gain",
    "compute_pass_at_k_ceiling",
    "estimate_fano_error_bound",
    "estimate_infonce_mutual_info",
]
