"""
src/pipeline/clarification_session.py — Dynamic N-Turn Information-Theoretic Active Clarification.

Models interactive disambiguation as sequential Optimal Experimental Design over the
candidate derivation posterior P_t(D) and orthogonal missing required parameter slots M_t:
  - At each turn t, either asks the single highest-EIG branching question q_t* = argmax I(D; A_q | a_{1:t})
    or batches all independent missing required slots into one crisp multi-field turn.
  - Dynamically stops as soon as:
      * converged: M_t is empty AND (|D_t| <= 1 OR H_norm(P_t) <= eps_H OR margin >= delta)
      * voi_exhausted: max EIG < min_voi_bits and M_t is empty
      * max_turns_reached: turn >= max_turns
      * user_aborted: caller returned empty / abort sentinel
  - Applies exact Bayesian posterior conditioning on branching answers in O(K) (< 1 ms)
    without re-running Layer 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from ..intent_ir import TermArg
    from .spec_completion import (
        ClarificationQuestion,
        ClarificationTurnPlan,
        compute_distinguishing_questions,
        compute_underspecified_questions,
    )
except (ImportError, ValueError):
    from intent_ir import TermArg
    from pipeline.spec_completion import (
        ClarificationQuestion,
        ClarificationTurnPlan,
        compute_distinguishing_questions,
        compute_underspecified_questions,
    )


def _norm_probs(items: Sequence[Tuple[Any, float]]) -> List[Tuple[Any, float]]:
    if not items:
        return []
    total = sum(max(0.0, float(p)) for _d, p in items)
    if total <= 1e-12:
        u = 1.0 / float(len(items))
        return [(d, u) for d, _p in items]
    return [(d, max(0.0, float(p)) / total) for d, p in items]


def _entropy_bits(probs: Sequence[float]) -> Tuple[float, float]:
    n = len(probs)
    if n <= 1:
        return 0.0, 0.0
    h = 0.0
    for p in probs:
        if p > 1e-15:
            h -= p * math.log2(p)
    h_max = math.log2(float(n))
    h_norm = (h / h_max) if h_max > 0.0 else 0.0
    return h, h_norm


def _step_morphism_id(deriv: Any, pos: int) -> str:
    steps = [s for s in (getattr(deriv, "steps", None) or ()) if not getattr(s, "is_coercion", False)]
    if 0 <= pos < len(steps):
        return str(getattr(steps[pos], "morphism_id", "") or "").strip()
    return ""


def inject_slot_answers_into_program(program: Any, bound_slot_values: Dict[str, Any]) -> Any:
    """
    Inject user-supplied slot answers (`MORPHISM.slot`, `node_id.slot`, or bare `slot`)
    into matching `IntentTerm.params` as `TermArg(value=..., provenance="prompt")`.
    Returns a new `ProgramTerm` when Pydantic `model_copy` is available.
    """
    if program is None or not bound_slot_values or not hasattr(program, "terms"):
        return program

    bare_map: Dict[str, Any] = {}
    qualified_map: Dict[Tuple[str, str], Any] = {}
    for k, v in bound_slot_values.items():
        ks = str(k or "").strip()
        if not ks or ks == "__abort__":
            continue
        if "." in ks:
            qual, slot = ks.rsplit(".", 1)
            qualified_map[(qual.strip(), slot.strip())] = v
            qualified_map[(qual.strip().lower(), slot.strip())] = v
            bare_map.setdefault(slot.strip(), v)
        else:
            bare_map[ks] = v

    def _update_term(term: Any) -> Any:
        t_id = str(getattr(term, "id", "") or "").strip()
        t_params = dict(getattr(term, "params", None) or {})
        changed = False
        for (qual, slot), val in qualified_map.items():
            if qual == t_id or qual == t_id.lower():
                t_params[slot] = TermArg(value=val, provenance="prompt")
                changed = True
        for slot, val in bare_map.items():
            if slot not in t_params:
                t_params[slot] = TermArg(value=val, provenance="prompt")
                changed = True
        if changed and hasattr(term, "model_copy"):
            return term.model_copy(update={"params": t_params})
        if changed:
            term.params = t_params
        return term

    new_terms = tuple(_update_term(t) for t in program.terms)
    if hasattr(program, "model_copy"):
        return program.model_copy(update={"terms": new_terms})
    program.terms = new_terms
    return program


@dataclass
class ClarificationSession:
    """Stateful dynamic N-turn active clarification session."""

    original_prompt: str
    program: Any = None
    candidates: List[Tuple[Any, float]] = field(default_factory=list)
    missing_questions: Tuple[ClarificationQuestion, ...] = ()
    bound_slot_values: Dict[str, Any] = field(default_factory=dict)
    branch_constraints: Dict[int, str] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    turn: int = 0
    max_turns: int = 6
    min_voi_bits: float = 0.05
    entropy_threshold: float = 0.35
    margin_threshold: float = 0.20
    aborted: bool = False

    def __post_init__(self) -> None:
        norm: List[Tuple[Any, float]] = []
        for item in self.candidates:
            if isinstance(item, tuple) and len(item) == 2:
                norm.append((item[0], float(item[1])))
            else:
                p = float(getattr(item, "posterior_prob", 0.0) or 0.0)
                if p <= 0.0:
                    c = float(getattr(item, "total_cost", 0.0) or 0.0)
                    p = math.exp(-max(-20.0, min(20.0, c)))
                norm.append((item, p))
        self.candidates = _norm_probs(norm)

    @classmethod
    def from_pipeline_result(
        cls,
        prompt: str,
        res: Any,
        *,
        max_turns: int = 6,
        min_voi_bits: float = 0.05,
        entropy_threshold: float = 0.35,
        margin_threshold: float = 0.20,
    ) -> "ClarificationSession":
        cands = list(getattr(res, "derivation_candidates", None) or ())
        rk = str(getattr(res, "refusal_kind", "") or "").upper()
        missing_qs: Tuple[ClarificationQuestion, ...] = ()
        if rk == "UNDER_SPECIFIED":
            missing_qs = compute_underspecified_questions(
                str(getattr(res, "error", "") or ""),
                tuple(getattr(res, "warnings", None) or ()),
                max_questions=12,
            )
        return cls(
            original_prompt=str(prompt or ""),
            program=getattr(res, "program", None),
            candidates=cands,
            missing_questions=missing_qs,
            max_turns=max(1, int(max_turns)),
            min_voi_bits=max(0.0, float(min_voi_bits)),
            entropy_threshold=float(entropy_threshold),
            margin_threshold=float(margin_threshold),
        )

    @property
    def selected_derivation(self) -> Optional[Any]:
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda kv: kv[1])[0]

    def next_turn(self, *, max_batch: int = 4) -> ClarificationTurnPlan:
        probs = sorted((p for _d, p in self.candidates), reverse=True)
        h_bits, h_norm = _entropy_bits(probs)
        margin = (probs[0] - probs[1]) if len(probs) >= 2 else (1.0 if len(probs) == 1 else 0.0)

        if self.aborted:
            return ClarificationTurnPlan(
                turn_index=self.turn,
                converged=False,
                stop_reason="user_aborted",
                posterior_entropy_bits=round(h_bits, 4),
                normalized_entropy=round(h_norm, 4),
                margin=round(margin, 4),
            )

        ambig_live = (
            len(self.candidates) >= 2
            and h_norm > self.entropy_threshold
            and margin < self.margin_threshold
        )

        if not self.missing_questions and not ambig_live:
            return ClarificationTurnPlan(
                turn_index=self.turn,
                converged=True,
                stop_reason="converged",
                posterior_entropy_bits=round(h_bits, 4),
                normalized_entropy=round(h_norm, 4),
                margin=round(margin, 4),
            )

        if self.turn >= self.max_turns:
            return ClarificationTurnPlan(
                turn_index=self.turn,
                converged=False,
                stop_reason="max_turns_reached",
                posterior_entropy_bits=round(h_bits, 4),
                normalized_entropy=round(h_norm, 4),
                margin=round(margin, 4),
            )

        if ambig_live:
            # Attach posterior weights onto lightweight wrappers if needed via existing helper
            raw_cands = [d for d, _p in self.candidates]
            weights = [p for _d, p in self.candidates]
            qs = compute_distinguishing_questions(raw_cands, max_questions=3, weights=weights)
            if qs:
                top_q = qs[0]
                if top_q.info_gain_bits < self.min_voi_bits and not self.missing_questions:
                    return ClarificationTurnPlan(
                        turn_index=self.turn,
                        converged=False,
                        stop_reason="voi_exhausted",
                        posterior_entropy_bits=round(h_bits, 4),
                        normalized_entropy=round(h_norm, 4),
                        margin=round(margin, 4),
                        expected_info_gain_bits=round(top_q.info_gain_bits, 4),
                    )
                if top_q.info_gain_bits >= self.min_voi_bits:
                    return ClarificationTurnPlan(
                        turn_index=self.turn,
                        converged=False,
                        stop_reason="",
                        posterior_entropy_bits=round(h_bits, 4),
                        normalized_entropy=round(h_norm, 4),
                        margin=round(margin, 4),
                        expected_info_gain_bits=round(top_q.info_gain_bits, 4),
                        branching_question=top_q,
                    )

        if self.missing_questions:
            batch = tuple(self.missing_questions[: max(1, int(max_batch))])
            eig = sum(float(q.info_gain_bits) for q in batch)
            return ClarificationTurnPlan(
                turn_index=self.turn,
                converged=False,
                stop_reason="",
                posterior_entropy_bits=round(h_bits, 4),
                normalized_entropy=round(h_norm, 4),
                margin=round(margin, 4),
                expected_info_gain_bits=round(eig, 4),
                orthogonal_slot_batch=batch,
            )

        return ClarificationTurnPlan(
            turn_index=self.turn,
            converged=False,
            stop_reason="voi_exhausted",
            posterior_entropy_bits=round(h_bits, 4),
            normalized_entropy=round(h_norm, 4),
            margin=round(margin, 4),
        )

    def apply_answers(self, answers: Optional[Dict[str, Any]]) -> ClarificationTurnPlan:
        """Apply user/oracle answers via exact Bayesian conditioning & slot injection."""
        self.turn += 1
        ans = dict(answers or {})
        self.history.append({"turn": self.turn, "answers": ans})
        if not ans or ans.get("__abort__"):
            self.aborted = True
            return self.next_turn()

        remaining_missing = list(self.missing_questions)
        for key, raw_val in ans.items():
            ks = str(key or "").strip()
            if not ks:
                continue
            # Branching operation constraint: step_<1-based index>_operation
            if ks.startswith("step_") and ks.endswith("_operation"):
                idx_s = ks[len("step_") : -len("_operation")]
                if idx_s.isdigit():
                    step_pos = max(0, int(idx_s) - 1)
                    chosen_mid = str(raw_val or "").strip()
                    self.branch_constraints[step_pos] = chosen_mid
                    filtered = [
                        (d, p)
                        for d, p in self.candidates
                        if _step_morphism_id(d, step_pos) == chosen_mid
                    ]
                    if filtered:
                        self.candidates = _norm_probs(filtered)
                continue

            # Orthogonal slot binding
            self.bound_slot_values[ks] = raw_val
            ks_slot = ks.rsplit(".", 1)[-1]
            remaining_missing = [
                q
                for q in remaining_missing
                if q.slot_or_axis != ks and q.slot_or_axis.rsplit(".", 1)[-1] != ks_slot
            ]

        self.missing_questions = tuple(remaining_missing)
        if self.bound_slot_values and self.program is not None:
            self.program = inject_slot_answers_into_program(self.program, self.bound_slot_values)
        return self.next_turn()

    def build_clarified_prompt(self) -> str:
        """Render the original prompt augmented with explicitly confirmed bindings."""
        parts = [self.original_prompt.strip()]
        if self.branch_constraints:
            bc_txt = ", ".join(
                f"step {pos + 1}={mid}" for pos, mid in sorted(self.branch_constraints.items())
            )
            parts.append(f"Clarified operations: {bc_txt}.")
        if self.bound_slot_values:
            sv_txt = ", ".join(f"{k}={v!r}" for k, v in sorted(self.bound_slot_values.items()))
            parts.append(f"Clarified parameters: {sv_txt}.")
        return " ".join(p for p in parts if p)


__all__ = [
    "ClarificationSession",
    "inject_slot_answers_into_program",
]
