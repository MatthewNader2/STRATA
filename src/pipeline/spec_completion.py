"""
src/pipeline/spec_completion.py — Information-Theoretic Ambiguity Analysis & Explicit Spec Completion.

Separates ambiguous-prompt design completion from formal synthesis:
  Phi: P_ambig -> (P_concrete, Delta_assumed)
so callers can enforce:
  - `refuse_strict` (Core Paper default): strict refusal (`ok=False`, `REFUSED`), optionally
    attaching a non-certified `diagnostic_preview` when `emit_refusal_preview=True`.
  - `clarify`: emit minimal distinguishing clarification questions ranked by Shannon entropy.
  - `assume_with_warning` (Software Tool mode): synthesize under explicitly recorded
    `Delta_assumed` and stamp `certificate_tier="ASSUMPTION_SCOPED"` with warning ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AssumptionRecord:
    """Single design decision assumed during spec completion (not stated in prompt)."""

    axis: str
    chosen_value: Any
    rationale: str = ""
    alternatives: Tuple[Any, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis,
            "chosen_value": self.chosen_value,
            "rationale": self.rationale,
            "alternatives": list(self.alternatives),
        }


@dataclass(frozen=True)
class ClarificationQuestion:
    """Minimal distinguishing question computed from competing derivations or missing axes."""

    slot_or_axis: str
    question: str
    options: Tuple[str, ...] = ()
    info_gain_bits: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_or_axis": self.slot_or_axis,
            "question": self.question,
            "options": list(self.options),
            "info_gain_bits": round(float(self.info_gain_bits), 4),
        }


@dataclass(frozen=True)
class SpecCompletion:
    """Explicit concretization of an under-specified prompt paired with recorded assumptions."""

    original_prompt: str
    concrete_prompt: str
    assumed_defaults: Tuple[AssumptionRecord, ...] = ()
    architecture: str = "single_file"  # "single_file" | "multi_file"
    clarification_questions: Tuple[ClarificationQuestion, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_prompt": self.original_prompt,
            "concrete_prompt": self.concrete_prompt,
            "architecture": self.architecture,
            "assumed_defaults": [a.to_dict() for a in self.assumed_defaults],
            "clarification_questions": [q.to_dict() for q in self.clarification_questions],
        }


def _shannon_entropy_bits(values: Sequence[str], weights: Optional[Sequence[float]] = None) -> float:
    if not values:
        return 0.0
    mass: Dict[str, float] = {}
    if weights is not None and len(weights) == len(values):
        for v, w in zip(values, weights):
            wf = max(0.0, float(w))
            mass[v] = mass.get(v, 0.0) + wf
    else:
        for v in values:
            mass[v] = mass.get(v, 0.0) + 1.0
    total = sum(mass.values())
    if total <= 1e-12 or len(mass) <= 1:
        return 0.0
    ent = 0.0
    for m in mass.values():
        p = m / total
        if p > 1e-15:
            ent -= p * math.log2(p)
    return ent


@dataclass(frozen=True)
class ClarificationTurnPlan:
    """Action plan emitted for a single dynamic N-turn clarification step."""

    turn_index: int
    converged: bool
    stop_reason: str = ""
    posterior_entropy_bits: float = 0.0
    normalized_entropy: float = 0.0
    margin: float = 0.0
    expected_info_gain_bits: float = 0.0
    branching_question: Optional[ClarificationQuestion] = None
    orthogonal_slot_batch: Tuple[ClarificationQuestion, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": int(self.turn_index),
            "converged": bool(self.converged),
            "stop_reason": str(self.stop_reason or ""),
            "posterior_entropy_bits": round(float(self.posterior_entropy_bits), 4),
            "normalized_entropy": round(float(self.normalized_entropy), 4),
            "margin": round(float(self.margin), 4),
            "expected_info_gain_bits": round(float(self.expected_info_gain_bits), 4),
            "branching_question": self.branching_question.to_dict() if self.branching_question is not None else None,
            "orthogonal_slot_batch": [q.to_dict() for q in self.orthogonal_slot_batch],
        }


def compute_distinguishing_questions(
    derivation_candidates: Sequence[Any],
    *,
    max_questions: int = 3,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[ClarificationQuestion, ...]:
    """
    Compute minimal distinguishing clarification questions across top-k competing
    derivations using posterior-weighted Expected Information Gain (Shannon entropy
    of the induced partition P(A_Q = a)) over differing `(step_index, morphism_id)` choices.
    Zero English keyword heuristics.
    """
    cands = list(derivation_candidates or ())
    if len(cands) < 2:
        return ()

    top_cands = cands[:8]
    if weights is not None and len(weights) >= len(top_cands):
        raw_w = [max(0.0, float(w)) for w in weights[: len(top_cands)]]
    else:
        raw_w = [max(0.0, float(getattr(d, "posterior_prob", 0.0) or 0.0)) for d in top_cands]
    if sum(raw_w) <= 1e-12:
        raw_w = [1.0] * len(top_cands)

    op_choices_by_pos: Dict[int, List[str]] = {}
    op_weights_by_pos: Dict[int, List[float]] = {}
    for d, wd in zip(top_cands, raw_w):
        steps = [s for s in (getattr(d, "steps", None) or ()) if not getattr(s, "is_coercion", False)]
        for idx, st in enumerate(steps):
            mid = str(getattr(st, "morphism_id", "") or "").strip()
            if mid:
                op_choices_by_pos.setdefault(idx, []).append(mid)
                op_weights_by_pos.setdefault(idx, []).append(wd)

    questions: List[ClarificationQuestion] = []
    for pos, mids in op_choices_by_pos.items():
        ig = _shannon_entropy_bits(mids, op_weights_by_pos.get(pos))
        if ig <= 0.0:
            continue
        opts = tuple(dict.fromkeys(mids))
        questions.append(
            ClarificationQuestion(
                slot_or_axis=f"step_{pos + 1}_operation",
                question=f"Choose operation for step {pos + 1}: {' vs '.join(opts)}?",
                options=opts,
                info_gain_bits=ig,
            )
        )

    questions.sort(key=lambda q: (-q.info_gain_bits, q.slot_or_axis))
    return tuple(questions[: max(1, int(max_questions))])


_MISSING_REQUIRED_PARAM_RE = re.compile(
    r"(?:([A-Za-z0-9_]+):)?([A-Za-z0-9_]+)\.([A-Za-z0-9_]+):missing_required_param"
)
_REJECTED_UNGROUNDED_BINDING_RE = re.compile(
    r"Rejected ungrounded Stage-2 binding '([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)'=(.+?)\s+absent from user prompt\.?$"
)


def compute_underspecified_questions(
    refusal_reason: str,
    warnings: Sequence[str] = (),
    *,
    max_questions: int = 4,
) -> Tuple[ClarificationQuestion, ...]:
    """
    Extract structured clarification questions from UNDER_SPECIFIED missing required
    parameter diagnostics and rejected ungrounded Stage-2 binding warnings.
    Purely structural / domain-agnostic (zero English keyword heuristics).
    """
    cap = max(1, int(max_questions))
    suggested_by_node_param: Dict[Tuple[str, str], str] = {}
    ordered_axes: List[Tuple[str, str, Tuple[str, ...]]] = []
    seen_keys: set[Tuple[str, str]] = set()

    for w in (warnings or ()):
        w_str = str(w or "").strip()
        m_w = _REJECTED_UNGROUNDED_BINDING_RE.search(w_str)
        if not m_w:
            continue
        node_id, param_name, raw_val = m_w.group(1), m_w.group(2), m_w.group(3).strip()
        key = (node_id, param_name)
        if key not in suggested_by_node_param and raw_val:
            suggested_by_node_param[key] = raw_val

    for m_r in _MISSING_REQUIRED_PARAM_RE.finditer(str(refusal_reason or "")):
        node_id = m_r.group(1) or ""
        morph_id = m_r.group(2)
        param_name = m_r.group(3)
        dedup_key = (morph_id, param_name)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        axis = f"{morph_id}.{param_name}"
        sug = suggested_by_node_param.get((node_id, param_name))
        opts: Tuple[str, ...] = (sug,) if sug else ()
        ordered_axes.append((axis, param_name, opts))

    for (node_id, param_name), sug in suggested_by_node_param.items():
        if any(p == param_name for _, p, _ in ordered_axes):
            continue
        dedup_key = (node_id, param_name)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        axis = f"{node_id}.{param_name}"
        ordered_axes.append((axis, param_name, (sug,) if sug else ()))

    questions: List[ClarificationQuestion] = []
    for axis, _param_name, opts in ordered_axes[:cap]:
        questions.append(
            ClarificationQuestion(
                slot_or_axis=axis,
                question=f"Specify required parameter '{axis}' (missing from prompt).",
                options=opts,
                info_gain_bits=1.0,
            )
        )
    return tuple(questions)


_SPEC_COMPLETION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "concrete_prompt": {"type": "string", "minLength": 1},
        "architecture": {"enum": ["single_file", "multi_file"]},
        "assumed_defaults": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "axis": {"type": "string"},
                    "chosen_value": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["axis", "chosen_value", "rationale"],
            },
        },
    },
    "required": ["concrete_prompt", "architecture", "assumed_defaults"],
}


def build_design_prior_completion(
    prompt: str,
    refusal_reason: str = "",
    *,
    generate_fn: Optional[Callable[..., str]] = None,
    clarification_questions: Sequence[ClarificationQuestion] = (),
) -> SpecCompletion:
    """
    Construct an explicit `SpecCompletion` recording every assumed design decision.
    Uses `generate_fn` under a strict JSON Schema when available, or deterministic
    minimal structural assumptions when offline (`generate_fn=None`).
    """
    orig = str(prompt or "").strip()
    c_qs = tuple(clarification_questions or ())

    if generate_fn is not None:
        sys_msg = (
            "Concretize an under-specified request into a complete, self-contained, unambiguous specification. "
            "Embed EVERY assumed parameter/rule directly inside `concrete_prompt` AND list each invented decision inside `assumed_defaults`."
        )
        usr_msg = f"Original request: {orig}\nAmbiguity/missing details: {refusal_reason}"
        try:
            raw = generate_fn(usr_msg, _SPEC_COMPLETION_SCHEMA, sys_msg)
            parsed = json.loads(str(raw or "").strip())
            if isinstance(parsed, dict) and parsed.get("concrete_prompt"):
                assumptions = tuple(
                    AssumptionRecord(
                        axis=str(a.get("axis") or "design_default"),
                        chosen_value=a.get("chosen_value"),
                        rationale=str(a.get("rationale") or ""),
                    )
                    for a in (parsed.get("assumed_defaults") or ())
                    if isinstance(a, dict)
                )
                arch = str(parsed.get("architecture") or "single_file")
                if arch not in ("single_file", "multi_file"):
                    arch = "single_file"
                return SpecCompletion(
                    original_prompt=orig,
                    concrete_prompt=str(parsed["concrete_prompt"]).strip(),
                    assumed_defaults=assumptions or (
                        AssumptionRecord(axis="unspecified_detail", chosen_value="minimal_default", rationale=refusal_reason),
                    ),
                    architecture=arch,
                    clarification_questions=c_qs,
                )
        except Exception:
            pass

    fallback_assumptions: List[AssumptionRecord] = []
    if c_qs:
        for q in c_qs:
            chosen = q.options[0] if q.options else "default"
            fallback_assumptions.append(
                AssumptionRecord(
                    axis=q.slot_or_axis,
                    chosen_value=chosen,
                    rationale="Selected first type-valid option in absence of explicit user specification.",
                    alternatives=q.options[1:],
                )
            )
    else:
        fallback_assumptions.append(
            AssumptionRecord(
                axis="unspecified_parameters",
                chosen_value="minimal_safe_defaults",
                rationale=refusal_reason or "Prompt omitted explicit design parameters.",
            )
        )
    return SpecCompletion(
        original_prompt=orig,
        concrete_prompt=orig,
        assumed_defaults=tuple(fallback_assumptions),
        architecture="single_file",
        clarification_questions=c_qs,
    )


def format_assumptions_warning_banner(assumptions: Sequence[AssumptionRecord]) -> str:
    """Render a concise human-readable warning enumerating every assumed design choice."""
    if not assumptions:
        return ""
    lines = ["WARNING [ASSUMPTION_SCOPED]: Synthesis relied on unstated design assumptions:"]
    for a in assumptions:
        lines.append(f"  - {a.axis} = {a.chosen_value!r}" + (f" ({a.rationale})" if a.rationale else ""))
    return "\n".join(lines)


__all__ = [
    "AssumptionRecord",
    "ClarificationQuestion",
    "ClarificationTurnPlan",
    "SpecCompletion",
    "build_design_prior_completion",
    "compute_distinguishing_questions",
    "compute_underspecified_questions",
    "format_assumptions_warning_banner",
]
