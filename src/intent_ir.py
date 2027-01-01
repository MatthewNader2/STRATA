"""
src/intent_ir.py — Unified ProgramTerm / IntentTerm Intermediate Representation contract.

Separates frontend parsing (formal syntax vs. neural semantic compilation) from
universe retrieval, structured control-flow planning, and algebraic slot lowering.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Set, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator


PROMPT_PROVENANCES: Tuple[str, ...] = ("prompt", "prompt_derived")
GROUNDED_PROVENANCES: Tuple[str, ...] = ("prompt", "prompt_derived", "schema_closed", "default")
GROUNDED_OR_ESTIMATED_PROVENANCES: Tuple[str, ...] = (
    "prompt",
    "prompt_derived",
    "schema_closed",
    "default",
    "estimated",
)


class TermArg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Any = None
    provenance: Literal["prompt", "prompt_derived", "schema_closed", "estimated", "default", "missing"] = "prompt"
    value_class: Literal["literal", "external_asset", "identifier", "enum", "expr"] = "literal"
    derivation_evidence: Optional[str] = None

    @model_validator(mode="after")
    def _validate_asset_honesty(self) -> "TermArg":
        if self.value_class == "external_asset" and self.provenance in ("estimated", "schema_closed", "prompt_derived"):
            raise ValueError("External assets cannot be estimated or fabricated; use provenance='missing'.")
        if self.provenance == "missing" and self.value is not None:
            raise ValueError("Missing parameter must have value=None.")
        return self


class IntentTerm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal["call", "loop", "branch", "expr", "bind", "lambda"] = "call"
    intent: str
    module_hint: Optional[str] = None
    inputs: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)
    params: Dict[str, TermArg] = Field(default_factory=dict)
    condition: Optional[str] = None
    expr: Optional[str] = None
    lambda_params: Dict[str, str] = Field(default_factory=dict)
    return_carrier: Optional[str] = None
    body: List["IntentTerm"] = Field(default_factory=list)
    else_body: List["IntentTerm"] = Field(default_factory=list)


def infer_loop_var(term: IntentTerm) -> Optional[str]:
    """Infer bound iteration variable name from a loop term's condition, falling back to outputs[0]."""
    cond = str(term.condition or "").strip()
    if cond.lower().startswith("while "):
        return None
    for sep in (" in ", " of "):
        if sep in cond:
            lhs = cond.split(sep, 1)[0].strip()
            if lhs.startswith("for "):
                lhs = lhs[4:].strip()
            if lhs.isidentifier():
                return lhs
    if term.outputs:
        out0 = str(term.outputs[0]).strip()
        if out0.isidentifier():
            return out0
    return None


class ProgramTerm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_mode: Literal["formal_syntax", "slm_compiled"]
    raw_prompt: str
    terms: List[IntentTerm] = Field(default_factory=list)
    assets: Dict[str, TermArg] = Field(default_factory=dict)
    required_modules: List[str] = Field(default_factory=list)
    deliverable: Optional[str] = None
    ambiguities: List[str] = Field(default_factory=list)
    initial_context: Dict[str, str] = Field(default_factory=dict)
    function_name: Optional[str] = None
    function_params: List[str] = Field(default_factory=list)
    function_defaults: Dict[str, Any] = Field(default_factory=dict)
    target_var: Optional[str] = None
    return_vars: List[str] = Field(default_factory=list)

    def flatten_terms(self) -> List[IntentTerm]:
        """Deterministic pre-order DFS traversal over top-level terms, loop bodies, and branches."""
        flat: List[IntentTerm] = []

        def _visit(term_list: List[IntentTerm]) -> None:
            for term in term_list:
                flat.append(term)
                if term.body:
                    _visit(term.body)
                if term.else_body:
                    _visit(term.else_body)

        _visit(self.terms)
        return flat

    def grounded_assets(self) -> Dict[str, Any]:
        """Return strictly prompt-grounded external assets."""
        return {
            k: v.value
            for k, v in self.assets.items()
            if v.provenance == "prompt" and v.value is not None
        }

    def validate_dag(self) -> List[str]:
        """Validate non-empty terms, unique IDs, lexically scoped DAG dependencies, and control blocks."""
        errs: List[str] = []
        flat = self.flatten_terms()
        if not flat:
            errs.append("ProgramTerm contains zero terms.")
            return errs

        for ak, av in self.assets.items():
            if av.value_class != "external_asset":
                errs.append(f"Asset '{ak}' must have value_class='external_asset', got '{av.value_class}'.")

        pre_bound: Set[str] = (
            set(self.assets.keys())
            | set(self.initial_context.keys())
            | set(self.function_params)
        )
        seen_ids: Set[str] = set()
        all_defined: Set[str] = set(pre_bound)
        for term in flat:
            if term.id:
                all_defined.add(term.id)
            for out_sym in term.outputs:
                if out_sym:
                    all_defined.add(out_sym)
            for lp_sym in (term.lambda_params or {}).keys():
                if lp_sym:
                    all_defined.add(lp_sym)

        def _validate_block(term_list: List[IntentTerm], outer_defined: Set[str]) -> None:
            defined_symbols = set(outer_defined)
            for term in term_list:
                if not term.id or not str(term.id).strip():
                    errs.append("IntentTerm has empty id.")
                elif term.id in seen_ids:
                    errs.append(f"Duplicate IntentTerm id '{term.id}'.")
                seen_ids.add(term.id)

                if term.kind in ("loop", "branch"):
                    if not (term.condition and term.condition.strip()):
                        errs.append(f"{term.kind} term '{term.id}' requires non-empty condition.")
                    if not term.body:
                        errs.append(f"{term.kind} term '{term.id}' requires non-empty body.")
                elif term.kind == "lambda":
                    if not term.body:
                        errs.append(f"Lambda term '{term.id}' requires non-empty body.")
                    if term.else_body:
                        errs.append(f"Lambda term '{term.id}' cannot contain else_body.")
                elif term.kind == "expr":
                    if not (term.expr and term.expr.strip()):
                        errs.append(f"Expr term '{term.id}' requires non-empty expr.")
                    if term.body or term.else_body:
                        errs.append(f"Expr term '{term.id}' cannot contain nested body/else_body blocks.")
                elif term.body or term.else_body:
                    errs.append(f"{term.kind.capitalize()} term '{term.id}' cannot contain nested body/else_body blocks.")

                own_syms: Set[str] = {term.id} | {s for s in term.outputs if s}
                for inp in term.inputs:
                    if inp in own_syms:
                        errs.append(f"Cyclic self-dependency on term '{term.id}' input '{inp}'.")
                    elif inp not in defined_symbols:
                        if inp in all_defined:
                            errs.append(f"Cyclic or out-of-scope dependency on term '{term.id}' input '{inp}'.")
                        else:
                            errs.append(f"Undefined input reference '{inp}' in term '{term.id}'.")

                if term.body:
                    body_scope = defined_symbols | own_syms
                    if term.kind == "loop":
                        lv = infer_loop_var(term)
                        if lv:
                            body_scope = body_scope | {lv}
                    elif term.kind == "lambda":
                        body_scope = body_scope | {str(lp).strip() for lp in (term.lambda_params or {}).keys() if str(lp).strip()}
                    _validate_block(term.body, body_scope)
                if term.else_body:
                    _validate_block(term.else_body, defined_symbols | {term.id})

                defined_symbols.update(own_syms)

        _validate_block(self.terms, pre_bound)
        return errs


IntentTerm.model_rebuild()


__all__ = [
    "PROMPT_PROVENANCES",
    "GROUNDED_PROVENANCES",
    "GROUNDED_OR_ESTIMATED_PROVENANCES",
    "TermArg",
    "IntentTerm",
    "ProgramTerm",
    "infer_loop_var",
]
