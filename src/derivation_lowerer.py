"""
src/derivation_lowerer.py — Language-agnostic algebraic derivation lowerer and code emitter.

Binds domain/codomain slots strictly from DerivationStep wiring and verified ProgramTerm
parameters (`prompt` or `default` provenance — never ungrounded estimations), checking Format
Ontology subtyping, UnitAlgebra conversions, and decidable refinements while emitting
code and validating syntax purely through the active LanguageBackend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import string
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    from .categorical_planner import CandidateDerivation, DerivationStep
    from .intent_ir import IntentTerm, ProgramTerm
    from .language_backend import LexicalLanguageBackend, get_active_language_backend
    from .schema import (
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
    )
    from .type_system import REFINEMENT_SAT, RefinementAlgebra, UnitAlgebra
except (ImportError, ValueError):
    from categorical_planner import CandidateDerivation, DerivationStep
    from intent_ir import IntentTerm, ProgramTerm
    from language_backend import LexicalLanguageBackend, get_active_language_backend
    from schema import (
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
    )
    from type_system import REFINEMENT_SAT, RefinementAlgebra, UnitAlgebra


@dataclass(frozen=True)
class LoweredStep:
    morphism_id: str
    intent_term_id: Optional[str]
    is_coercion: bool
    bindings: Dict[str, str]
    code: str
    dependencies: Tuple[str, ...]
    param_provenance: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LowerEmitResult:
    ok: bool
    steps: Tuple[LoweredStep, ...] = ()
    code: str = ""
    refusal_kind: Optional[str] = None
    error: Optional[str] = None
    unbound_slots: Tuple[str, ...] = ()
    input_assets: Tuple[str, ...] = ()
    egress_paths: Tuple[str, ...] = ()


def _clean_ir_condition(
    raw_cond: Optional[str],
    var_remap: Optional[Dict[str, str]] = None,
    reserved_keywords: Optional[Set[str]] = None,
) -> str:
    """Resolve `$ident` references and apply `var_remap` substitution cleanly without regex."""
    s = str(raw_cond or "").strip()
    if not s or ("$" not in s and not var_remap):
        return s
    remap = var_remap or {}
    kw_set = reserved_keywords or set()
    out: List[str] = []
    in_quote: Optional[str] = None
    escaped = False
    i = 0
    n = len(s)
    last_non_ws = ""
    while i < n:
        ch = s[i]
        if in_quote is not None:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            last_non_ws = ch
            i += 1
            continue
        if ch == "$" and i + 1 < n and (s[i + 1].isalpha() or s[i + 1] == "_"):
            j = i + 1
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            ident = s[i + 1 : j]
            out.append(remap.get(ident, ident))
            last_non_ws = out[-1][-1] if out[-1] else ident[-1]
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            ident = s[i:j]
            if last_non_ws != "." and ident not in kw_set and ident in remap:
                rep = remap[ident]
                out.append(rep)
                last_non_ws = rep[-1]
            else:
                out.append(ident)
                last_non_ws = ident[-1]
            i = j
            continue
        out.append(ch)
        if not ch.isspace():
            last_non_ws = ch
        i += 1
    return "".join(out)


def _align_template_slots(
    tmpl: str,
    ins_keys: List[str],
    outs_keys: List[str],
    backend: LexicalLanguageBackend,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    fmt = string.Formatter()
    phs: List[str] = []
    seen: Set[str] = set()
    try:
        for _, field_name, _, _ in fmt.parse(tmpl):
            if field_name and field_name.isidentifier() and field_name not in seen:
                seen.add(field_name)
                phs.append(field_name)
    except (ValueError, IndexError):
        return {}, {}

    if not phs:
        return {}, {}

    lhs_phs = backend.extract_lhs_placeholders(tmpl, phs)
    lhs_set = set(lhs_phs)
    rhs_phs = [ph for ph in phs if ph not in lhs_set]

    in_map: Dict[str, str] = {}
    out_map: Dict[str, str] = {}
    used_lhs: Set[str] = set()
    used_rhs: Set[str] = set()

    for ok in outs_keys:
        if ok in lhs_set:
            out_map[ok] = ok
            used_lhs.add(ok)
    rem_outs = [ok for ok in outs_keys if ok not in out_map]
    rem_lhs = [ph for ph in lhs_phs if ph not in used_lhs]
    for ok, ph in zip(rem_outs, rem_lhs):
        out_map[ok] = ph

    rhs_set = set(rhs_phs)
    for ik in ins_keys:
        if ik in rhs_set:
            in_map[ik] = ik
            used_rhs.add(ik)
    rem_ins = [ik for ik in ins_keys if ik not in in_map]
    rem_rhs = [ph for ph in rhs_phs if ph not in used_rhs]
    for ik, ph in zip(rem_ins, rem_rhs):
        in_map[ik] = ph

    return in_map, out_map


def _format_scalar_binding(
    val: Any,
    s_obj: Any,
    v_class: str,
    backend: LexicalLanguageBackend,
) -> str:
    role_low = str(get_attr(s_obj, "slot_role", None) or "").strip().lower()
    if v_class == "identifier" and role_low == "source_identifier" and isinstance(val, str):
        return val.strip()
    return backend.format_literal(val)


def _collect_derivation_symbols(
    steps: Iterable[DerivationStep],
    backend: LexicalLanguageBackend,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Recursively gather imported bindings, defined output variable names, and all variable names in derivation."""
    imported: Set[str] = set()
    defined_outs: Set[str] = set()
    all_vars: Set[str] = set()

    def _visit(seq: Iterable[DerivationStep]) -> None:
        for st in seq:
            if st.output_var:
                defined_outs.add(st.output_var)
                all_vars.add(st.output_var)
            for ov in (getattr(st, "output_vars", None) or {}).values():
                if ov:
                    defined_outs.add(str(ov))
                    all_vars.add(str(ov))
            for iv in (st.domain_wiring or {}).values():
                if iv:
                    all_vars.add(str(iv))
            if st.morphism is not None:
                for dep in (get_attr(st.morphism, "dependencies", ()) or ()):
                    d_stmt = backend.format_dependency_statement(str(dep or ""))
                    if d_stmt:
                        imported.update(backend.extract_imported_bindings(d_stmt))
            if st.body_steps:
                _visit(st.body_steps)
            if st.else_steps:
                _visit(st.else_steps)

    _visit(steps)
    return imported, defined_outs, all_vars


def lower_and_emit(
    derivation: CandidateDerivation,
    program: ProgramTerm,
    language_backend: Optional[LexicalLanguageBackend] = None,
    unit_algebra: Optional[UnitAlgebra] = None,
    lattice: Optional[Any] = None,
) -> LowerEmitResult:
    """Lower derivation steps with verified ProgramTerm params, emit code via LanguageBackend, and validate syntax."""
    backend = language_backend or get_active_language_backend()
    terms_by_id: Dict[str, IntentTerm] = {t.id: t for t in program.flatten_terms()}
    grounded_assets = program.grounded_assets()

    imported_bindings, defined_outs, all_vars = _collect_derivation_symbols(derivation.steps, backend)
    backend_keywords = backend.reserved_keywords
    reserved_syms = imported_bindings | backend_keywords
    var_remap: Dict[str, str] = {}
    used_safe = set(reserved_syms) | set(all_vars)
    for var_name in sorted(defined_outs):
        if var_name in reserved_syms:
            cand = f"{var_name}_val"
            suffix = 2
            while cand in used_safe:
                cand = f"{var_name}_val_{suffix}"
                suffix += 1
            var_remap[var_name] = cand
            used_safe.add(cand)

    def _safe_v(name: str) -> str:
        return var_remap.get(name, name)

    lowered_steps: List[LoweredStep] = []
    ordered_deps: List[str] = []
    seen_deps: Set[str] = set()
    input_assets_acc: List[str] = []
    egress_paths_acc: List[str] = []

    def _emit_step(step: DerivationStep, indent_level: int) -> Optional[LowerEmitResult]:
        indent = "    " * indent_level
        if step.kind == "loop":
            cond_expr = _clean_ir_condition(step.condition, var_remap, backend_keywords)
            lines: List[str] = [f"{indent}{backend.format_loop_header(cond_expr)}"]
            if step.body_steps:
                for sub_step in step.body_steps:
                    sub_res = _emit_step(sub_step, indent_level + 1)
                    if sub_res is not None:
                        if not sub_res.ok:
                            return sub_res
                        if sub_res.code:
                            lines.append(sub_res.code)
            elif backend.noop_statement:
                lines.append(f"{indent}    {backend.noop_statement}")
            blk_end = backend.format_block_end()
            if blk_end:
                lines.append(f"{indent}{blk_end}")
            return LowerEmitResult(ok=True, code="\n".join(lines))

        if step.kind == "branch":
            cond_expr = _clean_ir_condition(step.condition, var_remap, backend_keywords)
            lines = [f"{indent}{backend.format_branch_header(cond_expr)}"]
            if step.body_steps:
                for sub_step in step.body_steps:
                    sub_res = _emit_step(sub_step, indent_level + 1)
                    if sub_res is not None:
                        if not sub_res.ok:
                            return sub_res
                        if sub_res.code:
                            lines.append(sub_res.code)
            elif backend.noop_statement:
                lines.append(f"{indent}    {backend.noop_statement}")
            if step.else_steps:
                else_hdr = backend.format_else_header()
                blk_end = backend.format_block_end()
                if blk_end and not else_hdr.startswith(blk_end):
                    lines.append(f"{indent}{blk_end}")
                lines.append(f"{indent}{else_hdr}")
                for sub_step in step.else_steps:
                    sub_res = _emit_step(sub_step, indent_level + 1)
                    if sub_res is not None:
                        if not sub_res.ok:
                            return sub_res
                        if sub_res.code:
                            lines.append(sub_res.code)
            blk_end = backend.format_block_end()
            if blk_end:
                lines.append(f"{indent}{blk_end}")
            return LowerEmitResult(ok=True, code="\n".join(lines))

        morphism = step.morphism
        mid = step.morphism_id
        intent_term = terms_by_id.get(step.intent_term_id) if step.intent_term_id else None
        bindings: Dict[str, str] = {}
        param_provenance: Dict[str, str] = {}

        raw_cod = get_attr(morphism, "codomain", {}) or {}
        raw_dom = get_attr(morphism, "domain", {}) or {}
        tmpl = str(backend.select_morphism_template(morphism) or "").strip()
        if not tmpl:
            return LowerEmitResult(
                ok=False,
                refusal_kind="EMPTY_TEMPLATE",
                error=f"Morphism '{mid}' has an empty code_template.",
            )

        cod_keys = [str(k) for k in raw_cod.keys()] if isinstance(raw_cod, dict) else []
        dom_keys = [str(k) for k in raw_dom.keys()] if isinstance(raw_dom, dict) else []
        dom_to_ph, cod_to_ph = _align_template_slots(tmpl, dom_keys, cod_keys, backend)

        if isinstance(raw_cod, dict) and raw_cod:
            step_out_vars = getattr(step, "output_vars", None) or {}
            for ok_str, ov_name in step_out_vars.items():
                ok_s = str(ok_str)
                if ok_s in raw_cod and ov_name:
                    safe_ov = _safe_v(str(ov_name))
                    bindings[ok_s] = safe_ov
                    ph_out = cod_to_ph.get(ok_s)
                    if ph_out and ph_out not in bindings:
                        bindings[ph_out] = safe_ov

            prim_cod = get_attr(morphism, "primary_codomain_slot", None)
            first_out = str(prim_cod) if (prim_cod and str(prim_cod) in raw_cod) else str(next(iter(raw_cod)))
            safe_prim_out = _safe_v(step.output_var)
            if first_out not in bindings:
                bindings[first_out] = safe_prim_out
            if first_out in cod_to_ph and cod_to_ph[first_out] not in bindings:
                bindings[cod_to_ph[first_out]] = bindings[first_out]
            for out_k in raw_cod.keys():
                ok_str = str(out_k)
                if ok_str not in bindings:
                    out_vname = _safe_v(f"{safe_prim_out}_{ok_str}")
                    bindings[ok_str] = out_vname
                    ph_out = cod_to_ph.get(ok_str)
                    if ph_out and ph_out not in bindings:
                        bindings[ph_out] = out_vname

        if isinstance(raw_dom, dict):
            term_params = intent_term.params if (intent_term is not None and not step.is_coercion and not step.is_prerequisite) else {}
            aligned_param_keys = align_term_params_to_domain(
                term_params,
                raw_dom,
                dom_to_ph,
            )
            grounded_term_assets = [
                pk for pk, pv in term_params.items()
                if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None
            ]
            used_term_assets: Set[str] = set()
            used_global_assets: Set[str] = set()

            for sname, s_obj in raw_dom.items():
                s_str = str(sname)
                ph_name = dom_to_ph.get(s_str)
                if s_str in step.domain_wiring:
                    wired_var = _safe_v(step.domain_wiring[s_str])
                    bindings[s_str] = wired_var
                    if ph_name:
                        bindings[ph_name] = wired_var
                    param_provenance[s_str] = "WIRED"
                    continue
                if ph_name and ph_name in step.domain_wiring:
                    wired_var = _safe_v(step.domain_wiring[ph_name])
                    bindings[s_str] = wired_var
                    bindings[ph_name] = wired_var
                    param_provenance[s_str] = "WIRED"
                    continue

                vc = derive_value_class(s_obj)
                is_req = bool(get_attr(s_obj, "required", True))
                raw_def_val = get_attr(s_obj, "default_value", None)
                def_val = backend.parse_schema_default(raw_def_val)
                carrier = str(get_attr(s_obj, "carrier", None) or "").strip()

                def _bind_slot_and_ph(rendered_val: str) -> None:
                    bindings[s_str] = rendered_val
                    if ph_name:
                        bindings[ph_name] = rendered_val

                if vc == "external_asset":
                    asset_val: Optional[str] = None
                    p_entry = term_params.get(s_str)
                    matched_key: Optional[str] = s_str
                    if p_entry is None and ph_name:
                        p_entry = term_params.get(ph_name)
                        matched_key = ph_name
                    if p_entry is not None and p_entry.value_class == "external_asset" and p_entry.provenance == "prompt" and p_entry.value is not None:
                        asset_val = str(p_entry.value)
                        if matched_key:
                            used_term_assets.add(matched_key)
                        param_provenance[s_str] = "PROMPT_GROUNDED"
                    else:
                        rem_assets = [k for k in grounded_term_assets if k not in used_term_assets]
                        if len(rem_assets) == 1:
                            asset_val = str(term_params[rem_assets[0]].value)
                            used_term_assets.add(rem_assets[0])
                            param_provenance[s_str] = "PROMPT_GROUNDED"
                        elif intent_term is not None:
                            global_cands = [
                                inp_ref
                                for inp_ref in intent_term.inputs
                                if inp_ref in grounded_assets
                                and grounded_assets[inp_ref] is not None
                                and inp_ref not in used_global_assets
                            ]
                            chosen_ref: Optional[str] = None
                            if global_cands:
                                if lattice is not None and carrier and len(global_cands) > 1:
                                    for gc in global_cands:
                                        if lattice.path_satisfies_file_carrier(str(grounded_assets[gc]), carrier) is not False:
                                            chosen_ref = gc
                                            break
                                if chosen_ref is None:
                                    chosen_ref = global_cands[0]
                                used_global_assets.add(chosen_ref)
                                asset_val = str(grounded_assets[chosen_ref])
                                param_provenance[s_str] = "PROMPT_GROUNDED"

                    if asset_val is None:
                        if raw_def_val is not None and not is_req:
                            _bind_slot_and_ph(backend.format_literal(def_val))
                            param_provenance[s_str] = "DECLARED_DEFAULT"
                            continue
                        return LowerEmitResult(
                            ok=False,
                            refusal_kind="UNBOUND_EXTERNAL_ASSET",
                            error=f"Missing prompt-grounded external_asset '{mid}.{s_str}'",
                            unbound_slots=(f"{mid}.{s_str}",),
                        )
                    asset_clean = asset_val.strip()
                    if (
                        asset_clean
                        and lattice is not None
                        and carrier
                        and lattice.path_satisfies_file_carrier(asset_clean, carrier) is False
                    ):
                        return LowerEmitResult(
                            ok=False,
                            refusal_kind="FORMAT_MISMATCH",
                            error=f"External asset {asset_clean!r} violates carrier '{carrier}' on '{mid}.{s_str}'",
                            unbound_slots=(f"{mid}.{s_str}",),
                        )
                    if asset_clean:
                        if is_egress_asset_slot(s_obj):
                            if asset_clean not in egress_paths_acc:
                                egress_paths_acc.append(asset_clean)
                        elif asset_clean not in input_assets_acc:
                            input_assets_acc.append(asset_clean)
                    _bind_slot_and_ph(backend.format_literal(asset_val))
                    continue

                param_val = None
                has_param = False
                aligned_k = aligned_param_keys.get(s_str)
                p_entry = term_params.get(aligned_k) if aligned_k is not None else term_params.get(s_str)
                if p_entry is None and ph_name:
                    p_entry = term_params.get(ph_name)
                if p_entry is not None and p_entry.provenance in ("prompt", "default") and p_entry.value is not None:
                    param_val = p_entry.value
                    has_param = True
                    param_provenance[s_str] = "PROMPT_GROUNDED" if p_entry.provenance == "prompt" else "DECLARED_DEFAULT"
                elif raw_def_val is not None:
                    param_val = def_val
                    has_param = True
                    param_provenance[s_str] = "DECLARED_DEFAULT"

                if not has_param:
                    if is_req:
                        r_kind = "UNBOUND_PORT" if program.source_mode == "formal_syntax" else "UNDER_SPECIFIED"
                        return LowerEmitResult(
                            ok=False,
                            refusal_kind=r_kind,
                            error=f"Missing required parameter '{mid}.{s_str}'",
                            unbound_slots=(f"{mid}.{s_str}",),
                        )
                    _bind_slot_and_ph(backend.null_literal)
                    param_provenance[s_str] = "DECLARED_DEFAULT"
                    continue

                try:
                    param_val = coerce_literal_for_slot(param_val, s_obj, unit_algebra=unit_algebra)
                except ValueError as unit_exc:
                    return LowerEmitResult(
                        ok=False,
                        refusal_kind="UNIT_MISMATCH",
                        error=f"Value {param_val!r} for '{mid}.{s_str}' failed unit conversion: {unit_exc}",
                    )
                if param_val is not None and not is_value_compatible_with_primitive_carrier(param_val, s_obj):
                    return LowerEmitResult(
                        ok=False,
                        refusal_kind="TYPE_MISMATCH",
                        error=(
                            f"Value {param_val!r} is incompatible with slot '{mid}.{s_str}' "
                            f"carrier '{carrier or 'any'}'"
                        ),
                    )

                enum_vals = get_attr(s_obj, "enum_values", None) or ()
                if vc == "enum" and enum_vals:
                    unwrapped_strs = {str(backend.parse_schema_default(ev)) for ev in enum_vals}
                    if param_val not in enum_vals and str(param_val) not in unwrapped_strs:
                        return LowerEmitResult(
                            ok=False,
                            refusal_kind="INVALID_ENUM_VALUE",
                            error=f"Value {param_val!r} for '{mid}.{s_str}' not in allowed enum {list(enum_vals)}",
                        )

                if param_val is not None:
                    ref_invs = get_attr(s_obj, "invariants", ()) or ()
                    if ref_invs:
                        eval_status, ref_err = RefinementAlgebra.from_invariants(ref_invs).evaluate_literal(
                            param_val,
                            enum_values=enum_vals or None,
                        )
                        if eval_status != REFINEMENT_SAT:
                            return LowerEmitResult(
                                ok=False,
                                refusal_kind="REFINEMENT_VIOLATION",
                                error=f"Value {param_val!r} for '{mid}.{s_str}' violates refinement invariant ({eval_status}): {ref_err}",
                            )

                _bind_slot_and_ph(_format_scalar_binding(param_val, s_obj, vc, backend))

        try:
            rendered = tmpl.format(**bindings)
        except Exception as exc:
            return LowerEmitResult(
                ok=False,
                refusal_kind="TEMPLATE_FORMAT_ERROR",
                error=f"Failed rendering template for '{mid}': {exc}",
            )

        raw_deps = get_attr(morphism, "dependencies", ()) or ()
        step_deps: List[str] = []
        for dep in raw_deps:
            d_str = backend.format_dependency_statement(str(dep or ""))
            if d_str:
                step_deps.append(d_str)
                if d_str not in seen_deps:
                    seen_deps.add(d_str)
                    ordered_deps.append(d_str)

        lowered_steps.append(
            LoweredStep(
                morphism_id=mid,
                intent_term_id=step.intent_term_id,
                is_coercion=step.is_coercion,
                bindings=bindings,
                code=rendered,
                dependencies=tuple(step_deps),
                param_provenance=param_provenance,
            )
        )
        indented = "\n".join(
            f"{indent}{ln}" if ln.strip() else ln
            for ln in rendered.splitlines()
        )
        return LowerEmitResult(ok=True, code=indented)

    code_lines: List[str] = []
    for step in derivation.steps:
        res = _emit_step(step, 0)
        if res is not None:
            if not res.ok:
                return res
            if res.code:
                code_lines.append(res.code)

    body_code = "\n".join(code_lines)
    full_code = ("\n".join(ordered_deps) + "\n\n" + body_code) if ordered_deps else body_code

    ok_syn, syn_err = backend.validate_syntax(full_code, allow_placeholders=False)
    if not ok_syn:
        return LowerEmitResult(
            ok=False,
            steps=tuple(lowered_steps),
            code=full_code,
            refusal_kind="SYNTAX_ERROR",
            error=f"Syntax validation failed: {syn_err}",
        )

    input_set = set(input_assets_acc)
    return LowerEmitResult(
        ok=True,
        steps=tuple(lowered_steps),
        code=full_code,
        input_assets=tuple(input_assets_acc),
        egress_paths=tuple(p for p in egress_paths_acc if p not in input_set),
    )


__all__ = [
    "LoweredStep",
    "LowerEmitResult",
    "lower_and_emit",
]
