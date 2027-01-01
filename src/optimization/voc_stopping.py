"""
src/optimization/voc_stopping.py — Marginal Value-of-Computation (VoC) optimal stopping.

Replaces fixed attempt/sampling counts with a principled Bayesian stopping criterion:
continue allocating test-time compute iff the marginal expected accuracy gain of one
additional candidate exceeds the compute cost threshold lambda_cost:

    Delta E[A] = (1 - p_0) * q_hat  >=  lambda_cost
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VoCStoppingDecision:
    """Decision from marginal Value-of-Computation evaluation."""

    should_continue: bool
    posterior_pass_prob: float
    marginal_gain: float
    lambda_cost: float
    reason: str


def evaluate_marginal_voc(
    *,
    static_clean: bool,
    witness_pass: bool,
    spec_anchors_pass: bool,
    spec_anchors_total: int = 0,
    consensus_tests_passed: int = 0,
    consensus_tests_total: int = 0,
    samples_taken: int = 1,
    max_samples: int = 4,
    prior_solve_rate: float = 0.35,
    lambda_cost: float = 0.04,
) -> VoCStoppingDecision:
    """
    Evaluate whether drawing one more candidate/repair sample has positive marginal
    value of computation `Delta E[A] = (1 - p_0) * q_hat >= lambda_cost`.
    """
    if samples_taken >= max_samples:
        return VoCStoppingDecision(
            should_continue=False,
            posterior_pass_prob=1.0 if (static_clean and witness_pass and spec_anchors_pass) else 0.0,
            marginal_gain=0.0,
            lambda_cost=float(lambda_cost),
            reason="budget_exhausted",
        )

    # Tier-1 deterministic spec-anchor failure strictly forces continued search
    if spec_anchors_total > 0 and not spec_anchors_pass:
        p0 = 0.10
        gain = (1.0 - p0) * max(0.05, float(prior_solve_rate))
        return VoCStoppingDecision(
            should_continue=gain >= float(lambda_cost),
            posterior_pass_prob=p0,
            marginal_gain=round(gain, 4),
            lambda_cost=float(lambda_cost),
            reason="tier1_spec_anchor_failed",
        )

    # Beta-Bernoulli posterior over independent verification checks
    alpha = 1.0
    beta = 1.0
    if static_clean:
        alpha += 1.5
    else:
        beta += 1.5
    if witness_pass:
        alpha += 2.0
    else:
        beta += 2.0
    if spec_anchors_total > 0 and spec_anchors_pass:
        alpha += 2.5 * min(3, int(spec_anchors_total))
    if consensus_tests_total > 0:
        passed_c = max(0, min(int(consensus_tests_passed), int(consensus_tests_total)))
        alpha += float(passed_c)
        beta += float(consensus_tests_total - passed_c)

    p0 = alpha / (alpha + beta)
    # Diminishing marginal return per additional draw
    q_hat = max(0.05, float(prior_solve_rate) / (1.0 + 0.25 * max(0, int(samples_taken) - 1)))
    gain = (1.0 - p0) * q_hat
    cont = gain >= float(lambda_cost)
    return VoCStoppingDecision(
        should_continue=cont,
        posterior_pass_prob=round(p0, 4),
        marginal_gain=round(gain, 4),
        lambda_cost=float(lambda_cost),
        reason="positive_voc" if cont else "marginal_gain_below_cost",
    )


__all__ = ["VoCStoppingDecision", "evaluate_marginal_voc"]
