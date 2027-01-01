"""
src/conformal_calibrator.py — Unified Split-Conformal & Empirical Temperature Calibration.

Provides distribution-free, affine-equivariant finite-sample split-conformal quantile bands,
Gaussian-consistent MAD empirical temperature scaling, and Shannon top-2 information
ambiguity testing governed by a single risk parameter alpha in (0, 0.5).

Purely domain-agnostic and language-agnostic. Zero external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import List, Optional, Sequence, Tuple


GAUSSIAN_MAD_CONSISTENCY: float = 1.0 / statistics.NormalDist().inv_cdf(0.75)


@dataclass(frozen=True)
class ConformalBandCalibration:
    """Three-way conformal decision band [tau_low, tau_upper) with scale-invariant temperature."""

    alpha: float
    tau_accept: float
    tau_low: float
    tau_upper: float
    temperature: float
    n_pos: int = 0
    n_neg: int = 0
    calibrated: bool = False

    def classify(self, score: float) -> str:
        """Classify a score into 'accept', 'verify' (gray band), or 'reject'."""
        val = float(score)
        if val >= self.tau_upper:
            return "accept"
        if val >= self.tau_low:
            return "verify"
        return "reject"


def _clamp_alpha(alpha: float) -> float:
    return max(1e-6, min(0.5 - 1e-6, float(alpha)))


def conformal_p_value(score: float, cal_scores: Sequence[float]) -> float:
    """Compute finite-sample split-conformal p-value for `score` against `cal_scores`."""
    vals = [float(s) for s in cal_scores]
    n = len(vals)
    if n == 0:
        raise ValueError("cal_scores must be non-empty for conformal p-value computation.")
    s_val = float(score)
    count_le = sum(1 for v in vals if v <= s_val)
    return float(1 + count_le) / float(n + 1)


def conformal_lower_quantile(scores: Sequence[float], alpha: float) -> float:
    """
    Finite-sample split-conformal lower quantile at miscoverage level `alpha`.
    Equivalent to 1 - Q_{1-alpha}(1 - s) on [0, 1] and strictly affine-equivariant on R.
    """
    vals = sorted(float(s) for s in scores)
    n = len(vals)
    if n == 0:
        raise ValueError("scores must be non-empty for conformal_lower_quantile.")
    a = _clamp_alpha(alpha)
    k_from_top = min(n, math.ceil((n + 1) * (1.0 - a)))
    idx = max(0, n - k_from_top)
    return vals[idx]


def conformal_upper_quantile(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split-conformal upper quantile at significance level `alpha`."""
    vals = sorted(float(s) for s in scores)
    n = len(vals)
    if n == 0:
        raise ValueError("scores must be non-empty for conformal_upper_quantile.")
    a = _clamp_alpha(alpha)
    idx = min(n, math.ceil((n + 1) * (1.0 - a))) - 1
    return vals[max(0, idx)]


def empirical_mad_scale(scores: Sequence[float]) -> float:
    """
    Compute Gaussian-consistent Median Absolute Deviation (MAD) scale estimate.
    Falls back to population standard deviation when MAD is zero, and 0.0 when constant.
    """
    vals = [float(s) for s in scores]
    n = len(vals)
    if n <= 1:
        return 0.0
    med = statistics.median(vals)
    abs_devs = [abs(x - med) for x in vals]
    mad = statistics.median(abs_devs)
    if mad > 0.0:
        return float(mad) * GAUSSIAN_MAD_CONSISTENCY
    var = sum((x - med) ** 2 for x in vals) / float(n)
    return math.sqrt(var) if var > 0.0 else 0.0


def analytical_conformal_band(tau_0: float, alpha: float = 0.05) -> ConformalBandCalibration:
    """
    Construct an explicit UNCALIBRATED fallback band (`calibrated=False`) around nominal
    threshold `tau_0` when no empirical split-conformal calibration set is available.
    This fallback does NOT carry finite-sample split-conformal coverage guarantees.
    """
    a = _clamp_alpha(alpha)
    t0 = max(0.0, min(1.0, float(tau_0)))
    half = min(t0, 1.0 - t0) * (0.5 - a)
    tau_low = max(0.0, t0 - half)
    tau_upper = min(1.0, max(t0, 0.5 * (t0 + 1.0)))
    z = statistics.NormalDist().inv_cdf(1.0 - a / 2.0)
    span = max(0.0, tau_upper - tau_low)
    temperature = max(1e-6, (span / (2.0 * z)) if span > 0.0 else (1.0 / (2.0 * z)))
    return ConformalBandCalibration(
        alpha=a,
        tau_accept=t0,
        tau_low=tau_low,
        tau_upper=tau_upper,
        temperature=temperature,
        n_pos=0,
        n_neg=0,
        calibrated=False,
    )


def fit_conformal_band(
    pos_scores: Sequence[float],
    neg_scores: Optional[Sequence[float]] = None,
    *,
    alpha: float = 0.05,
    hard_neg_scores: Optional[Sequence[float]] = None,
    bounded_unit: bool = True,
) -> ConformalBandCalibration:
    """
    Fit a textbook finite-sample split-conformal three-way decision band:
      - `tau_in = Q_alpha^{lower}(D_cal^+)` guarantees P(S >= tau_in | H_1) >= 1 - alpha
        under exchangeability whenever `len(pos_scores) >= ceil(1 / alpha) - 1`.
      - `tau_ood = Q_{1-alpha}^{upper}(D_cal^-)` guarantees P(S <= tau_ood | H_0) >= 1 - alpha
        under exchangeability when `neg_scores` is provided.
      - Three-way region: reject below `min(tau_in, tau_ood)`, verify in `[tau_low, tau_upper)`,
        accept at or above `max(tau_in, tau_ood)`.
    Reports `calibrated=False` when sample size is below the exact finite-sample threshold.
    """
    if not pos_scores:
        raise ValueError("pos_scores must be non-empty for conformal calibration.")
    a = _clamp_alpha(alpha)

    def _prep(seq: Sequence[float]) -> List[float]:
        if bounded_unit:
            return [max(0.0, min(1.0, float(s))) for s in seq]
        return [float(s) for s in seq]

    pos_vals = _prep(pos_scores)
    neg_vals = _prep(neg_scores) if neg_scores else []
    hneg_vals = _prep(hard_neg_scores) if hard_neg_scores else []

    tau_in = conformal_lower_quantile(pos_vals, a)
    pos_med = statistics.median(pos_vals)

    if neg_vals:
        ood_pool = neg_vals + hneg_vals if hneg_vals else neg_vals
        tau_ood = conformal_upper_quantile(ood_pool, a)
        if tau_in >= tau_ood:
            # Separable case: both finite-sample conformal guarantees hold throughout [tau_ood, tau_in].
            # Max-margin decision point is the midpoint; verify/gray band spans [tau_ood, tau_in).
            tau_low = tau_ood
            tau_accept = 0.5 * (tau_in + tau_ood)
            tau_upper = max(tau_in, pos_med)
        else:
            # Overlapping case: route [tau_in, tau_ood) to verification and control H_0 false-accepts at alpha.
            tau_low = tau_in
            tau_accept = tau_ood
            tau_upper = max(tau_ood, pos_med)
    else:
        tau_accept = tau_in
        tau_low = tau_in
        tau_upper = max(tau_in, pos_med)

    if bounded_unit:
        tau_accept = max(0.0, min(1.0, tau_accept))
        tau_low = max(0.0, min(1.0, tau_low))
        tau_upper = max(0.0, min(1.0, tau_upper))

    min_cal_n = max(1, math.ceil(1.0 / a) - 1)
    is_finite_sample_valid = len(pos_vals) >= min_cal_n and (not neg_vals or len(neg_vals) >= min_cal_n)

    z = statistics.NormalDist().inv_cdf(1.0 - a / 2.0)
    span_s = max(0.0, tau_upper - tau_low)
    if span_s > 0.0:
        temperature = span_s / (2.0 * z)
    else:
        mad_s = empirical_mad_scale(pos_vals + neg_vals)
        temperature = (mad_s / (2.0 * z)) if mad_s > 0.0 else (1.0 / (2.0 * z))

    return ConformalBandCalibration(
        alpha=a,
        tau_accept=tau_accept,
        tau_low=tau_low,
        tau_upper=tau_upper,
        temperature=max(1e-9, float(temperature)),
        n_pos=len(pos_vals),
        n_neg=len(neg_vals),
        calibrated=bool(is_finite_sample_valid),
    )


def is_top2_information_ambiguous(p0: float, p1: float, alpha: float = 0.05) -> Tuple[bool, float]:
    """
    Test top-2 posterior ambiguity via binary Shannon information deficit:
      I = 1 - H_2(p0 / (p0 + p1)) in [0, 1] bits.
    Returns `(is_ambiguous, info_bits)` where ambiguous iff `info_bits <= alpha`.
    """
    v0 = max(0.0, float(p0))
    v1 = max(0.0, float(p1))
    s = v0 + v1
    if s <= 0.0:
        return True, 0.0
    q = max(0.0, min(1.0, v0 / s))
    if q <= 0.0 or q >= 1.0:
        h2 = 0.0
    else:
        h2 = -(q * math.log2(q) + (1.0 - q) * math.log2(1.0 - q))
    info_bits = max(0.0, 1.0 - h2)
    return (info_bits <= float(alpha), info_bits)


def is_posterior_information_ambiguous(
    probs: Sequence[float],
    alpha: float = 0.05,
) -> Tuple[bool, float, float]:
    """
    Joint global + top-2 Shannon information ambiguity test over a normalized posterior:
      - Global normalized entropy deficit: D = 1 - H(p) / ln(k) <= sqrt(alpha)
      - Top-2 binary information deficit: I_top2 = 1 - H_2(p0 / (p0 + p1)) <= alpha
    Returns `(is_ambiguous, global_deficit, top2_info_bits)`.
    """
    if len(probs) < 2:
        return False, 1.0, 1.0
    k = len(probs)
    h = -sum(float(p) * math.log(max(float(p), 1e-15)) for p in probs if float(p) > 0.0)
    h_norm = h / math.log(k)
    global_deficit = max(0.0, 1.0 - h_norm)
    top2_amb, top2_bits = is_top2_information_ambiguous(probs[0], probs[1], alpha=alpha)
    return (bool(global_deficit <= math.sqrt(max(0.0, float(alpha))) and top2_amb), global_deficit, top2_bits)


__all__ = [
    "GAUSSIAN_MAD_CONSISTENCY",
    "ConformalBandCalibration",
    "analytical_conformal_band",
    "conformal_lower_quantile",
    "conformal_p_value",
    "conformal_upper_quantile",
    "empirical_mad_scale",
    "fit_conformal_band",
    "is_posterior_information_ambiguous",
    "is_top2_information_ambiguous",
]
