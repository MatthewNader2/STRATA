"""
src/planner/scoring.py — Information-theoretic Shannon-MDL scoring helpers.

Replaces arbitrary additive constants with exact entropy-bounded priors derived
from the active feasible candidate count and loaded universe size.
"""
from __future__ import annotations

import math


def compute_choice_prior_penalty(
    p_ch: float,
    max_p_ch: float,
    n_feasible: int,
    choice_scorer_weight: float,
) -> float:
    """
    Bounded relative log-odds choice prior in nats.

    Uses the exact maximum Shannon entropy `log(max(2, n_feasible))` of a discrete
    distribution over `n_feasible` competing derivations instead of a fixed constant,
    ensuring the neural choice scorer can break close ties without swamping retrieval
    + coercion energy.
    """
    if (
        n_feasible <= 1
        or max_p_ch <= 0.0
        or p_ch <= 0.0
        or choice_scorer_weight <= 0.0
    ):
        return 0.0
    rel_ch = max(1e-6, min(1.0, float(p_ch) / float(max_p_ch)))
    kappa_max = math.log(float(max(2, int(n_feasible))))
    return round(float(choice_scorer_weight) * min(kappa_max, -math.log(rel_ch)), 6)


def compute_dropped_param_mdl_penalty(step_dropped: int, universe_size: int) -> float:
    """
    Information-theoretic MDL penalty for dropping explicit prompt-grounded parameters.
    """
    if step_dropped <= 0:
        return 0.0
    return round(float(step_dropped) * math.log(float(max(2, int(universe_size)))), 6)


__all__ = [
    "compute_choice_prior_penalty",
    "compute_dropped_param_mdl_penalty",
]
