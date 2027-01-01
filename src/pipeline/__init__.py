"""
src/pipeline — Modular conservation, refusal-policy, and hybrid J1->J2 scaffold helpers
extracted from StrataPipeline.
"""
from .clarification_session import ClarificationSession, inject_slot_answers_into_program
from .conservation import find_dropped_assets, find_dropped_prompt_literals
from .hybrid_holes import HybridScaffold, build_hybrid_j1_j2_scaffold
from .refusal_policy import (
    PRESERVABLE_J1_REFUSALS,
    can_escalate_j1_to_closed_j2,
    is_same_domain_compound_ambiguity,
    should_override_under_specified_with_ood,
)
from .spec_completion import ClarificationTurnPlan

__all__ = [
    "ClarificationSession",
    "ClarificationTurnPlan",
    "HybridScaffold",
    "PRESERVABLE_J1_REFUSALS",
    "build_hybrid_j1_j2_scaffold",
    "can_escalate_j1_to_closed_j2",
    "find_dropped_assets",
    "find_dropped_prompt_literals",
    "inject_slot_answers_into_program",
    "is_same_domain_compound_ambiguity",
    "should_override_under_specified_with_ood",
]
