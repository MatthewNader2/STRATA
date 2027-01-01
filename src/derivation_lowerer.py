"""
src/derivation_lowerer.py — Language-agnostic algebraic derivation lowerer and code emitter.

Binds domain/codomain slots strictly from DerivationStep wiring and verified ProgramTerm
parameters (`prompt` or `default` provenance — never ungrounded estimations), checking Format
Ontology subtyping, UnitAlgebra conversions, and decidable refinements while emitting
code and validating syntax purely through the active LanguageBackend.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import string
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .categorical_planner import CandidateDerivation, DerivationStep
    from .config import effective_allow_estimated_scalars
    from .core_calculus import resolve_slot_core_expression
    from .intent_ir import (
        GROUNDED_OR_ESTIMATED_PROVENANCES,
        GROUNDED_PROVENANCES,
        PROMPT_PROVENANCES,
        IntentTerm,
        ProgramTerm,
    )
    from .language_backend import LexicalLanguageBackend, get_active_language_backend
    from .schema import (
        TOP_CARRIERS,
        VOID_OR_EMPTY_CARRIERS,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
        is_value_compatible_with_slot,
        validate_enum_slot_value,
    )
    from .type_system import REFINEMENT_SAT, RefinementAlgebra, UnitAlgebra
except (ImportError, ValueError):
    from categorical_planner import CandidateDerivation, DerivationStep
    from config import effective_allow_estimated_scalars
    from core_calculus import resolve_slot_core_expression
    from intent_ir import (
        GROUNDED_OR_ESTIMATED_PROVENANCES,
        GROUNDED_PROVENANCES,
        PROMPT_PROVENANCES,
        IntentTerm,
        ProgramTerm,
    )
    from language_backend import LexicalLanguageBackend, get_active_language_backend
    from schema import (
        TOP_CARRIERS,
        VOID_OR_EMPTY_CARRIERS,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
        is_value_compatible_with_slot,
        validate_enum_slot_value,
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
    """Resolve `$ident` references and apply `var_remap` substitution cleanly."""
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


def _strip_omitted_kwarg_placeholders(tmpl: str, omitted_phs: Set[str]) -> str:
    """
    Lexically omit optional keyword arguments (`kw={ph}`) whose bound value was defaulted to None
    and not supplied by the user, preserving valid delimiter commas without Python AST or regex.
    """
    if not omitted_phs or "(" not in tmpl:
        return tmpl

    def _split_top_args(inner: str) -> List[str]:
        parts: List[str] = []
        buf: List[str] = []
        depth = 0
        in_q: Optional[str] = None
        esc = False
        for ch in inner:
            if in_q is not None:
                buf.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
                continue
            if ch in ('"', "'"):
                in_q = ch
                buf.append(ch)
            elif ch in "([{":
                depth += 1
                buf.append(ch)
            elif ch in ")]}" and depth > 0:
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        parts.append("".join(buf))
        return parts

    def _is_omitted_kw(arg_txt: str) -> bool:
        s = arg_txt.strip()
        if "=" not in s:
            return False
        lhs, rhs = s.split("=", 1)
        lhs_s = lhs.strip()
        rhs_s = rhs.strip()
        if not lhs_s.isidentifier():
            return False
        if len(rhs_s) < 3 or rhs_s[0] != "{" or rhs_s[-1] != "}":
            return False
        ph = rhs_s[1:-1].strip()
        return ph.isidentifier() and ph in omitted_phs

    def _transform(text: str) -> str:
        out: List[str] = []
        i = 0
        n = len(text)
        in_q: Optional[str] = None
        esc = False
        while i < n:
            ch = text[i]
            if in_q is not None:
                out.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
                i += 1
                continue
            if ch in ('"', "'"):
                in_q = ch
                out.append(ch)
                i += 1
                continue
            if ch == "(":
                depth = 1
                j = i + 1
                iq: Optional[str] = None
                ie = False
                while j < n and depth > 0:
                    c2 = text[j]
                    if iq is not None:
                        if ie:
                            ie = False
                        elif c2 == "\\":
                            ie = True
                        elif c2 == iq:
                            iq = None
                    elif c2 in ('"', "'"):
                        iq = c2
                    elif c2 == "(":
                        depth += 1
                    elif c2 == ")":
                        depth -= 1
                    j += 1
                if depth == 0:
                    inner = text[i + 1 : j - 1]
                    args = _split_top_args(inner)
                    is_single_trailing_comma = (
                        len(args) == 2 and args[0].strip() != "" and args[1].strip() == ""
                    )
                    kept = [_transform(a).strip() for a in args if a.strip() and not _is_omitted_kw(a)]
                    if is_single_trailing_comma and len(kept) == 1:
                        out.append("(" + kept[0] + ",)")
                    else:
                        out.append("(" + ", ".join(kept) + ")")
                    i = j
                    continue
            out.append(ch)
            i += 1
        return "".join(out)

    return _transform(tmpl)


def _format_scalar_binding(
    val: Any,
    s_obj: Any,
    v_class: str,
    backend: LexicalLanguageBackend,
) -> str:
    role_low = str(get_attr(s_obj, "slot_role", None) or "").strip().lower()
    if isinstance(val, str):
        s_val = val.strip()
        if v_class == "identifier" and role_low == "source_identifier":
            parts = s_val.split(".")
            if parts and all(p.isidentifier() for p in parts):
                return s_val
            return backend.format_literal(val)
        if v_class == "data" and role_low == "functional_operator":
            parts = s_val.split(".")
            if parts and all(p.isidentifier() for p in parts):
                return s_val
            try:
                from .core_calculus import validate_core_expr
            except (ImportError, ValueError):
                from core_calculus import validate_core_expr
            chk = validate_core_expr(s_val, set(), backend=backend)
            if chk.ok:
                return chk.expr
            return backend.format_literal(val)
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


def _find_unreferenced_grounded_asset_keys(
    terms: Sequence[IntentTerm],
    grounded_assets: Dict[str, Any],
) -> List[str]:
    """Return prompt-grounded asset keys in `grounded_assets` not referenced by any call term."""
    ref_keys: Set[str] = set()
    ref_vals: Set[str] = set()
    for term in terms:
        for inp in term.inputs:
            if inp in grounded_assets:
                ref_keys.add(str(inp))
        for pv in term.params.values():
            if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None:
                v_s = str(pv.value).strip()
                if v_s:
                    ref_vals.add(v_s)
    return [
        str(ak)
        for ak, aval in grounded_assets.items()
        if aval is not None
        and str(aval).strip()
        and str(ak) not in ref_keys
        and str(aval).strip() not in ref_vals
    ]


def _is_pure_cse_eligible(step: DerivationStep) -> bool:
    """Return True iff a DerivationStep is pure, zero-effect, single-value-output, and zero-external-asset."""
    if step.kind != "call" or step.morphism is None or step.is_coercion or step.is_prerequisite:
        return False
    if not step.output_var or len(step.output_vars) > 1:
        return False
    mut = str(get_attr(step.morphism, "mutation_type", None) or "").strip().lower()
    if mut != "pure":
        return False
    if get_attr(step.morphism, "ambient_effects", ()) or ():
        return False
    for slot_map_name in ("domain", "codomain"):
        raw_map = get_attr(step.morphism, slot_map_name, None) or {}
        if isinstance(raw_map, dict):
            for s_obj in raw_map.values():
                rm = str(get_attr(s_obj, "resource_mode", None) or "value").strip().lower()
                if rm != "value":
                    return False
                if derive_value_class(s_obj) == "external_asset":
                    return False
    return True


def _deduplicate_pure_value_steps(
    steps: Sequence[DerivationStep],
    terms_by_id: Dict[str, IntentTerm],
    deliverable: Optional[str],
    *,
    allow_estimated: bool = False,
    backend: Any = None,
) -> Tuple[Tuple[DerivationStep, ...], Optional[str]]:
    """
    Pure Value Common Subexpression Elimination (Linear/Non-Linear diagonal contraction):
    Deduplicate identical pure value calls within a block while preserving stateful/IO/control calls.
    """
    eff_backend = backend or get_active_language_backend()
    allowed_prov = GROUNDED_OR_ESTIMATED_PROVENANCES if allow_estimated else GROUNDED_PROVENANCES
    alias_map: Dict[str, str] = {}

    def _resolve_var(name: str) -> str:
        cur = name
        seen: Set[str] = set()
        while cur in alias_map and cur not in seen:
            seen.add(cur)
            cur = alias_map[cur]
        return cur

    def _dedup_block(block: Sequence[DerivationStep]) -> Tuple[DerivationStep, ...]:
        out: List[DerivationStep] = []
        seen_pure: Dict[Tuple[Any, ...], str] = {}
        for st in block:
            remapped_wiring = {
                str(k): _resolve_var(str(v))
                for k, v in (st.domain_wiring or {}).items()
            }
            if st.kind == "expr" and getattr(st, "core_expr", None) and alias_map:
                out.append(
                    replace(
                        st,
                        domain_wiring=remapped_wiring,
                        core_expr=_clean_ir_condition(str(st.core_expr), alias_map, set()),
                    )
                )
                continue
            if st.kind in ("loop", "branch"):
                body_d = _dedup_block(st.body_steps) if st.body_steps else ()
                else_d = _dedup_block(st.else_steps) if st.else_steps else ()
                out.append(
                    replace(
                        st,
                        domain_wiring=remapped_wiring,
                        body_steps=body_d,
                        else_steps=else_d,
                    )
                )
                continue

            if _is_pure_cse_eligible(st):
                iterm = terms_by_id.get(st.intent_term_id or "")
                canon_params: Tuple[Tuple[str, str], ...] = ()
                raw_dom_cse = get_attr(st.morphism, "domain", None) or {}
                if isinstance(raw_dom_cse, dict) and raw_dom_cse:
                    tmpl_cse = str(get_attr(st.morphism, "code_template", None) or "")
                    dom_to_ph_cse, _ = _align_template_slots(
                        tmpl_cse, [str(k) for k in raw_dom_cse.keys()], [], eff_backend
                    ) if tmpl_cse else ({}, {})
                    term_params_cse = iterm.params if iterm is not None else {}
                    aligned_cse = align_term_params_to_domain(term_params_cse, raw_dom_cse, dom_to_ph_cse)
                    bound_pairs: List[Tuple[str, str]] = []
                    for s_k, s_obj_c in raw_dom_cse.items():
                        sk_str = str(s_k)
                        if sk_str in remapped_wiring or derive_value_class(s_obj_c) == "data":
                            continue
                        ak = aligned_cse.get(sk_str)
                        pe = term_params_cse.get(ak) if ak is not None else term_params_cse.get(sk_str)
                        if pe is None and dom_to_ph_cse.get(sk_str):
                            pe = term_params_cse.get(dom_to_ph_cse[sk_str])
                        if pe is not None and pe.value is not None and pe.provenance in allowed_prov:
                            bound_pairs.append((sk_str, repr(pe.value)))
                        else:
                            dval = get_attr(s_obj_c, "default_value", None)
                            if dval is not None:
                                bound_pairs.append((sk_str, repr(dval)))
                    canon_params = tuple(sorted(bound_pairs))
                cse_key = (
                    st.morphism_id,
                    tuple(sorted(remapped_wiring.items())),
                    canon_params,
                    st.fmap_container,
                    st.fmap_slot,
                )
                prev_out = seen_pure.get(cse_key)
                if prev_out is not None and st.output_var:
                    alias_map[st.output_var] = prev_out
                    for ov_alias in (st.output_vars or {}).values():
                        if ov_alias:
                            alias_map[str(ov_alias)] = prev_out
                    continue
                if st.output_var:
                    seen_pure[cse_key] = st.output_var

            # Mutation invalidation: drop cached pure CSE entries touching any variable
            # mutated by an intervening non-pure step.
            mut_kind_cse = str(get_attr(st.morphism, "mutation_type", "pure") or "pure").strip().lower() if st.morphism else "pure"
            if mut_kind_cse not in ("pure", "immutable", "combinator", "alloc", "stateful_allocation"):
                touched_vars = {str(v) for v in remapped_wiring.values() if v}
                if st.output_var:
                    touched_vars.add(str(st.output_var))
                if touched_vars and seen_pure:
                    for _ck in list(seen_pure.keys()):
                        _wiring_pairs = _ck[1]
                        if any(str(_wv) in touched_vars for _wk, _wv in _wiring_pairs):
                            seen_pure.pop(_ck, None)

            st_out = replace(st, domain_wiring=remapped_wiring)
            if st.kind == "expr" and getattr(st, "core_expr", None) and alias_map:
                st_out = replace(st_out, core_expr=_clean_ir_condition(str(st.core_expr), alias_map, set()))
            out.append(st_out)
        return tuple(out)

    deduped = _dedup_block(steps)
    new_deliv = _resolve_var(deliverable) if deliverable else deliverable
    return deduped, new_deliv


def _resolve_morphism_inverse_id(morphism: Any) -> Optional[str]:
    inv = get_attr(morphism, "inverse_of", None)
    if isinstance(inv, str) and inv.strip():
        return inv.strip()
    cs = get_attr(morphism, "coercion_spec", None)
    if cs is not None:
        cs_inv = get_attr(cs, "inverse_morphism_id", None)
        if isinstance(cs_inv, str) and cs_inv.strip():
            return cs_inv.strip()
    return None


def _is_iso_contractible_step(step: DerivationStep) -> bool:
    if step.kind != "call" or step.morphism is None or step.is_prerequisite:
        return False
    if not step.output_var or len(step.output_vars) > 1 or len(step.domain_wiring) != 1:
        return False
    if getattr(step, "fmap_container", None):
        return False
    mut = str(get_attr(step.morphism, "mutation_type", "") or "").strip().lower()
    if mut not in ("pure", "immutable"):
        return False
    if get_attr(step.morphism, "ambient_effects", ()) or ():
        return False
    raw_dom = get_attr(step.morphism, "domain", None) or {}
    if isinstance(raw_dom, dict):
        for s_obj in raw_dom.values():
            rm = str(get_attr(s_obj, "resource_mode", None) or "value").strip().lower()
            if rm != "value" or derive_value_class(s_obj) == "external_asset":
                return False
    return True


def _contract_isomorphism_roundtrips(
    steps: Sequence[DerivationStep],
    deliverable: Optional[str],
) -> Tuple[Tuple[DerivationStep, ...], Optional[str]]:
    """
    Groupoid inverse round-trip elimination (g o f = id):
    If pure s1 produces v1 = f(v0) and pure s2 produces v2 = g(v1) with declared
    inverse symmetry (g.inverse_of == f or f.inverse_of == g) and no intervening
    mutation of v0/v1, alias v2 -> v0, drop s2, and drop s1 if v1 has no remaining uses.
    """
    alias_map: Dict[str, str] = {}

    def _resolve_var(name: str) -> str:
        cur = name
        seen: Set[str] = set()
        while cur in alias_map and cur not in seen:
            seen.add(cur)
            cur = alias_map[cur]
        return cur

    def _contract_block(
        block: Sequence[DerivationStep],
        outer_deliv: Optional[str],
    ) -> Tuple[DerivationStep, ...]:
        iso_prod: Dict[str, Tuple[int, str, str, Optional[str]]] = {}
        invalidated: Set[str] = set()
        kept: List[Optional[DerivationStep]] = []
        s1_candidates: List[Tuple[int, str]] = []

        for st in block:
            remapped_wiring = {
                str(k): _resolve_var(str(v))
                for k, v in (st.domain_wiring or {}).items()
            }
            if st.kind == "expr" and getattr(st, "core_expr", None) and alias_map:
                kept.append(
                    replace(
                        st,
                        domain_wiring=remapped_wiring,
                        core_expr=_clean_ir_condition(str(st.core_expr), alias_map, set()),
                    )
                )
                continue
            if st.kind in ("loop", "branch"):
                body_c = _contract_block(st.body_steps, None) if st.body_steps else ()
                else_c = _contract_block(st.else_steps, None) if st.else_steps else ()
                kept.append(
                    replace(
                        st,
                        domain_wiring=remapped_wiring,
                        body_steps=body_c,
                        else_steps=else_c,
                    )
                )
                continue

            mut_st = str(get_attr(st.morphism, "mutation_type", "") or "").strip().lower() if st.morphism else ""
            if mut_st == "in_place":
                for wv in remapped_wiring.values():
                    invalidated.add(wv)

            st_rewired = replace(st, domain_wiring=remapped_wiring)
            if _is_iso_contractible_step(st_rewired):
                v_in = next(iter(remapped_wiring.values()))
                v_out = st_rewired.output_var
                g_mid = st_rewired.morphism_id
                g_inv = _resolve_morphism_inverse_id(st_rewired.morphism)
                prod_rec = iso_prod.get(v_in)
                if prod_rec is not None and v_in not in invalidated:
                    _, v0, f_mid, f_inv = prod_rec
                    if v0 not in invalidated and (
                        (f_inv is not None and f_inv == g_mid)
                        or (g_inv is not None and g_inv == f_mid)
                    ):
                        alias_map[v_out] = v0
                        for ov_alias in (st_rewired.output_vars or {}).values():
                            if ov_alias:
                                alias_map[str(ov_alias)] = v0
                        continue
                if g_inv is not None:
                    iso_prod[v_out] = (len(kept), v_in, g_mid, g_inv)
                    s1_candidates.append((len(kept), v_out))
            kept.append(st_rewired)

        used_vars: Set[str] = set()
        if outer_deliv:
            used_vars.add(_resolve_var(outer_deliv))

        def _extract_expr_idents(expr_txt: str) -> Set[str]:
            idents: Set[str] = set()
            buf: List[str] = []
            for ch in expr_txt:
                if ch.isalnum() or ch == "_":
                    buf.append(ch)
                else:
                    if buf and (buf[0].isalpha() or buf[0] == "_"):
                        idents.add("".join(buf))
                    buf.clear()
            if buf and (buf[0].isalpha() or buf[0] == "_"):
                idents.add("".join(buf))
            return idents

        def _collect_refs(seq: Sequence[Optional[DerivationStep]]) -> None:
            for item in seq:
                if item is None:
                    continue
                for wv in (item.domain_wiring or {}).values():
                    used_vars.add(str(wv))
                if item.condition:
                    used_vars.update(_extract_expr_idents(str(item.condition)))
                c_expr = getattr(item, "core_expr", None)
                if c_expr:
                    used_vars.update(_extract_expr_idents(str(c_expr)))
                s_holes = getattr(item, "synthesized_holes", None)
                if isinstance(s_holes, dict):
                    for h_expr in s_holes.values():
                        if h_expr:
                            used_vars.update(_extract_expr_idents(str(h_expr)))
                if item.body_steps:
                    _collect_refs(item.body_steps)
                if item.else_steps:
                    _collect_refs(item.else_steps)

        _collect_refs(kept)
        for s1_idx, v1_out in s1_candidates:
            if v1_out not in used_vars and _resolve_var(v1_out) not in used_vars:
                kept[s1_idx] = None

        return tuple(item for item in kept if item is not None)

    contracted = _contract_block(steps, deliverable)
    new_deliv = _resolve_var(deliverable) if deliverable else deliverable
    return contracted, new_deliv


def lower_and_emit(
    derivation: CandidateDerivation,
    program: ProgramTerm,
    language_backend: Optional[LexicalLanguageBackend] = None,
    unit_algebra: Optional[UnitAlgebra] = None,
    lattice: Optional[Any] = None,
    *,
    allow_model_estimated_scalars: Optional[bool] = None,
) -> LowerEmitResult:
    """Lower derivation steps with verified ProgramTerm params, emit code via LanguageBackend, and validate syntax."""
    backend = language_backend or get_active_language_backend()
    eff_est = effective_allow_estimated_scalars(allow_model_estimated_scalars)
    flat_terms = list(program.flatten_terms())
    terms_by_id: Dict[str, IntentTerm] = {t.id: t for t in flat_terms}
    eff_steps, eff_deliverable = _deduplicate_pure_value_steps(
        derivation.steps,
        terms_by_id,
        program.deliverable,
        allow_estimated=eff_est,
        backend=backend,
    )
    eff_steps, eff_deliverable = _contract_isomorphism_roundtrips(eff_steps, eff_deliverable)
    grounded_assets = program.grounded_assets()
    orphan_asset_keys = _find_unreferenced_grounded_asset_keys(flat_terms, grounded_assets)
    used_program_orphans: Set[str] = set()

    imported_bindings, defined_outs, all_vars = _collect_derivation_symbols(eff_steps, backend)
    all_vars.update(str(k).strip() for k in (program.initial_context or {}).keys() if str(k).strip())
    all_vars.update(str(p).strip() for p in (program.function_params or ()) if str(p).strip())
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
    live_emit_vars: Set[str] = {
        _safe_v(str(k).strip()) for k in (program.initial_context or {}).keys() if str(k).strip()
    } | {
        _safe_v(str(p).strip()) for p in (program.function_params or ()) if str(p).strip()
    } | set(all_vars)
    dynamic_vars: Set[str] = {
        _safe_v(str(k).strip())
        for k, v in (program.initial_context or {}).items()
        if str(k).strip() and str(v or "").strip().lower() in (set(TOP_CARRIERS) | {"dynamic"})
    }
    emitted_guards: Set[Tuple[str, str, Tuple[str, ...]]] = set()
    prop_schema_ref = getattr(lattice, "property_schema", None) if lattice is not None else None

    def _emit_step(step: DerivationStep, indent_level: int) -> Optional[LowerEmitResult]:
        indent = "    " * indent_level
        if step.kind == "expr" and getattr(step, "core_expr", None):
            rewritten = _clean_ir_condition(str(step.core_expr), var_remap, backend_keywords)
            safe_out = _safe_v(step.output_var) if step.output_var else "_expr_res"
            rendered_e = f"{safe_out} {backend.assignment_operator} {rewritten}{backend.statement_terminator}"
            lowered_steps.append(
                LoweredStep(
                    morphism_id="CORE_EXPR",
                    intent_term_id=step.intent_term_id,
                    is_coercion=False,
                    bindings={},
                    code=rendered_e,
                    dependencies=(),
                    param_provenance={"expr": "PROMPT_GROUNDED"},
                )
            )
            live_emit_vars.add(safe_out)
            if step.output_var:
                live_emit_vars.add(step.output_var)
            indented_e = "\n".join(
                f"{indent}{ln}" if ln.strip() else ln for ln in rendered_e.splitlines()
            )
            return LowerEmitResult(ok=True, code=indented_e)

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

        if step.kind == "lambda":
            safe_out = _safe_v(step.output_var)
            param_names = [str(pk).strip() for pk, _ in (getattr(step, "lambda_params", None) or ()) if str(pk).strip()]
            body_lines: List[str] = []
            body_out_var: Optional[str] = None
            body_last_out_var: Optional[str] = None
            for sub_step in (step.body_steps or ()):
                sub_res = _emit_step(sub_step, 0)
                if sub_res is not None:
                    if not sub_res.ok:
                        return sub_res
                    if sub_res.code:
                        body_lines.extend(sub_res.code.splitlines())
                if sub_step.output_var:
                    body_last_out_var = _safe_v(sub_step.output_var)
                    if (
                        sub_step.codomain_sig is None
                        or (sub_step.codomain_sig.carrier or "").strip().lower() not in VOID_OR_EMPTY_CARRIERS
                    ):
                        body_out_var = body_last_out_var
            assign_op = backend.assignment_operator
            stmt_term = backend.statement_terminator
            non_empty_lines = [ln.strip() for ln in body_lines if ln.strip()]
            rendered_lam: Optional[str] = None
            if len(non_empty_lines) == 1 and f" {assign_op} " in non_empty_lines[0]:
                lhs_part, rhs_part = non_empty_lines[0].split(f" {assign_op} ", 1)
                rhs_clean = rhs_part.strip()
                if stmt_term and rhs_clean.endswith(stmt_term):
                    rhs_clean = rhs_clean[: -len(stmt_term)].strip()
                match_out = body_out_var or body_last_out_var
                if match_out and (lhs_part.strip() == match_out or lhs_part.strip().endswith(f" {match_out}")):
                    lam_expr = backend.render_lambda(param_names, rhs_clean)
                    rendered_lam = f"{indent}{safe_out} {assign_op} {lam_expr}{stmt_term}"
            if rendered_lam is None:
                fn_lines = [f"{indent}{backend.format_function_header(safe_out, param_names, {})}"]
                for ln in body_lines:
                    fn_lines.append(f"{indent}    {ln}" if ln.strip() else ln)
                if body_out_var:
                    fn_lines.append(f"{indent}    {backend.format_return_statement(body_out_var)}")
                elif not body_lines and backend.noop_statement:
                    fn_lines.append(f"{indent}    {backend.noop_statement}")
                blk_end = backend.format_block_end()
                if blk_end:
                    fn_lines.append(f"{indent}{blk_end}")
                rendered_lam = "\n".join(fn_lines)
            lowered_steps.append(
                LoweredStep(
                    morphism_id=step.morphism_id,
                    intent_term_id=step.intent_term_id,
                    is_coercion=False,
                    bindings={},
                    code=rendered_lam.strip(),
                    dependencies=(),
                    param_provenance={"lambda": "PROMPT_GROUNDED"},
                )
            )
            live_emit_vars.add(safe_out)
            if step.output_var:
                live_emit_vars.add(step.output_var)
            return LowerEmitResult(ok=True, code=rendered_lam)

        morphism = step.morphism
        mid = step.morphism_id
        intent_term = terms_by_id.get(step.intent_term_id) if step.intent_term_id else None
        bindings: Dict[str, str] = {}
        param_provenance: Dict[str, str] = {}
        fmap_container = getattr(step, "fmap_container", None)
        fmap_slot = getattr(step, "fmap_slot", None)
        fmap_src_var: Optional[str] = None
        fmap_elem_var: Optional[str] = None
        fmap_out_var: str = _safe_v(step.output_var)
        if fmap_container and fmap_slot:
            elem_cand = "_el"
            el_idx = 2
            while elem_cand in reserved_syms or elem_cand in all_vars:
                elem_cand = f"_el_{el_idx}"
                el_idx += 1
            fmap_elem_var = elem_cand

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
            if getattr(step, "prereq_params", None):
                term_params = dict(step.prereq_params)
            elif intent_term is not None and not step.is_coercion and not step.is_prerequisite:
                term_params = intent_term.params
            else:
                term_params = {}
            aligned_param_keys = align_term_params_to_domain(
                term_params,
                raw_dom,
                dom_to_ph,
            )
            grounded_term_assets = [
                pk for pk, pv in term_params.items()
                if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None
            ]
            has_declared_asset_slots = any(
                derive_value_class(sv) == "external_asset" for sv in raw_dom.values()
            )
            eligible_str_slots = [
                str(sn)
                for sn, sv in raw_dom.items()
                if bool(get_attr(sv, "required", True))
                and get_attr(sv, "default_value", None) is None
                and derive_value_class(sv) == "literal"
                and str(get_attr(sv, "carrier", None) or "").strip().lower() in ("str", "string")
            ]
            can_coerce_filepath_to_str = (not has_declared_asset_slots) and (len(eligible_str_slots) == 1)
            used_term_assets: Set[str] = set()
            used_global_assets: Set[str] = set()
            omitted_null_phs: Set[str] = set()
            bound_literal_vals: Dict[str, Any] = {}
            slot_inv_map: Dict[str, Sequence[str]] = {}
            guard_lines: List[str] = []

            def _maybe_emit_gradual_guard(wired_var_name: str, slot_obj_g: Any) -> None:
                if wired_var_name not in dynamic_vars:
                    return
                if bool(get_attr(slot_obj_g, "property_polymorphic", False)):
                    return
                req_props_raw = get_attr(slot_obj_g, "properties", None)
                if not isinstance(req_props_raw, dict) or not req_props_raw:
                    return
                deduped_props: Dict[str, Any] = {}
                for pk_g, pv_g in req_props_raw.items():
                    if isinstance(pv_g, (list, tuple, set)) and pv_g:
                        vals_t = tuple(str(x) for x in pv_g if str(x))
                        if vals_t:
                            gk = (wired_var_name, str(pk_g).strip().lower(), vals_t)
                            if gk not in emitted_guards:
                                emitted_guards.add(gk)
                                deduped_props[str(pk_g)] = list(vals_t)
                if deduped_props:
                    guard_lines.extend(
                        render_gradual_schema_guard(
                            wired_var_name,
                            deduped_props,
                            backend,
                            property_schema=prop_schema_ref,
                        )
                    )

            for sname, s_obj in raw_dom.items():
                s_str = str(sname)
                ph_name = dom_to_ph.get(s_str)
                if s_str in step.domain_wiring:
                    wired_var = _safe_v(step.domain_wiring[s_str])
                    _maybe_emit_gradual_guard(wired_var, s_obj)
                    if fmap_container and fmap_slot == s_str and fmap_elem_var:
                        fmap_src_var = wired_var
                        bindings[s_str] = fmap_elem_var
                        if ph_name:
                            bindings[ph_name] = fmap_elem_var
                    else:
                        bindings[s_str] = wired_var
                        if ph_name:
                            bindings[ph_name] = wired_var
                    param_provenance[s_str] = "WIRED"
                    continue
                if ph_name and ph_name in step.domain_wiring:
                    wired_var = _safe_v(step.domain_wiring[ph_name])
                    _maybe_emit_gradual_guard(wired_var, s_obj)
                    if fmap_container and fmap_slot == s_str and fmap_elem_var:
                        fmap_src_var = wired_var
                        bindings[s_str] = fmap_elem_var
                        bindings[ph_name] = fmap_elem_var
                    else:
                        bindings[s_str] = wired_var
                        bindings[ph_name] = wired_var
                    param_provenance[s_str] = "WIRED"
                    continue

                s_holes = getattr(step, "synthesized_holes", None) or {}
                if s_str in s_holes:
                    hole_expr = _clean_ir_condition(str(s_holes[s_str]), var_remap, backend_keywords)
                    bindings[s_str] = hole_expr
                    if ph_name:
                        bindings[ph_name] = hole_expr
                    param_provenance[s_str] = "SYNTHESIZED_HOLE"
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
                    grounded_vals_l = {
                        str(av).strip().lower(): str(av).strip()
                        for av in grounded_assets.values()
                        if av is not None and str(av).strip()
                    }
                    p_entry = term_params.get(s_str)
                    matched_key: Optional[str] = s_str
                    if p_entry is None and ph_name:
                        p_entry = term_params.get(ph_name)
                        matched_key = ph_name
                    direct_valid = (
                        p_entry is not None
                        and p_entry.provenance in PROMPT_PROVENANCES
                        and p_entry.value is not None
                        and (
                            p_entry.value_class == "external_asset"
                            or str(p_entry.value).strip().lower() in grounded_vals_l
                        )
                    )
                    if direct_valid:
                        assert p_entry is not None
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
                            else:
                                rem_orphans = [
                                    ok for ok in orphan_asset_keys
                                    if ok not in used_program_orphans
                                    and ok in grounded_assets
                                    and grounded_assets[ok] is not None
                                ]
                                for ok_cand in rem_orphans:
                                    o_val_s = str(grounded_assets[ok_cand]).strip()
                                    if (
                                        o_val_s
                                        and (
                                            lattice is None
                                            or not carrier
                                            or lattice.path_satisfies_file_carrier(o_val_s, carrier) is not False
                                        )
                                    ):
                                        used_program_orphans.add(ok_cand)
                                        asset_val = str(grounded_assets[ok_cand])
                                        param_provenance[s_str] = "PROMPT_GROUNDED"
                                        break
                        if asset_val is None and len(grounded_vals_l) == 1 and len(
                            [1 for sv in raw_dom.values() if derive_value_class(sv) == "external_asset" and bool(get_attr(sv, "required", True))]
                        ) == 1:
                            sole_a = next(iter(grounded_vals_l.values()))
                            if lattice is None or not carrier or lattice.path_satisfies_file_carrier(sole_a, carrier) is not False:
                                asset_val = sole_a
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
                allowed_scalar_prov = (
                    GROUNDED_OR_ESTIMATED_PROVENANCES
                    if (eff_est and vc != "external_asset")
                    else (GROUNDED_PROVENANCES if vc != "external_asset" else ("prompt", "default"))
                )
                if p_entry is not None and p_entry.provenance in allowed_scalar_prov and p_entry.value is not None:
                    param_val = p_entry.value
                    has_param = True
                    param_provenance[s_str] = (
                        "MODEL_ESTIMATED"
                        if p_entry.provenance == "estimated"
                        else (
                            "SCHEMA_CLOSED"
                            if p_entry.provenance == "schema_closed"
                            else (
                                "PROMPT_DERIVED"
                                if p_entry.provenance == "prompt_derived"
                                else ("PROMPT_GROUNDED" if p_entry.provenance == "prompt" else "DECLARED_DEFAULT")
                            )
                        )
                    )
                elif raw_def_val is not None:
                    param_val = def_val
                    has_param = True
                    param_provenance[s_str] = "DECLARED_DEFAULT"

                if not has_param:
                    if (
                        is_req
                        and can_coerce_filepath_to_str
                        and vc == "literal"
                        and carrier.lower() in ("str", "string")
                    ):
                        coerced_asset: Optional[str] = None
                        rem_term_assets = [k for k in grounded_term_assets if k not in used_term_assets]
                        if len(rem_term_assets) == 1:
                            coerced_asset = str(term_params[rem_term_assets[0]].value)
                            used_term_assets.add(rem_term_assets[0])
                        elif intent_term is not None:
                            rem_global = [
                                inp_ref
                                for inp_ref in intent_term.inputs
                                if inp_ref in grounded_assets
                                and grounded_assets[inp_ref] is not None
                                and inp_ref not in used_global_assets
                            ]
                            if len(rem_global) == 1:
                                used_global_assets.add(rem_global[0])
                                coerced_asset = str(grounded_assets[rem_global[0]])
                        if coerced_asset is not None:
                            param_val = coerced_asset
                            has_param = True
                            param_provenance[s_str] = "PROMPT_GROUNDED"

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
                    omitted_null_phs.add(s_str)
                    if ph_name:
                        omitted_null_phs.add(ph_name)
                    param_provenance[s_str] = "DECLARED_DEFAULT"
                    continue

                expr_res = (
                    resolve_slot_core_expression(
                        param_val,
                        p_value_class=(p_entry.value_class if p_entry is not None else None),
                        slot_obj=s_obj,
                        live_vars=live_emit_vars,
                        backend=backend,
                    )
                    if param_provenance.get(s_str) != "DECLARED_DEFAULT"
                    else None
                )
                if expr_res is not None:
                    if not expr_res.ok:
                        return LowerEmitResult(
                            ok=False,
                            refusal_kind="TYPE_MISMATCH",
                            error=f"Invalid core expression {param_val!r} for '{mid}.{s_str}': {expr_res.error}",
                        )
                    _bind_slot_and_ph(_clean_ir_condition(expr_res.expr, var_remap, backend_keywords))
                    continue

                try:
                    param_val = coerce_literal_for_slot(
                        param_val, s_obj, unit_algebra=unit_algebra, lattice=lattice, backend=backend
                    )
                except ValueError as unit_exc:
                    return LowerEmitResult(
                        ok=False,
                        refusal_kind="UNIT_MISMATCH",
                        error=f"Value {param_val!r} for '{mid}.{s_str}' failed unit conversion: {unit_exc}",
                    )
                if (
                    vc == "data"
                    and param_provenance.get(s_str) != "DECLARED_DEFAULT"
                    and param_val is not None
                    and not is_value_compatible_with_slot(param_val, s_obj, lattice=lattice, backend=backend)
                ):
                    return LowerEmitResult(
                        ok=False,
                        refusal_kind="UNBOUND_PORT",
                        error=(
                            f"Data slot '{mid}.{s_str}' cannot bind literal value {param_val!r} "
                            f"incompatible with carrier '{carrier or 'any'}'"
                        ),
                        unbound_slots=(f"{mid}.{s_str}",),
                    )
                if param_val is not None and not is_value_compatible_with_primitive_carrier(
                    param_val, s_obj, lattice=lattice, backend=backend
                ):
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
                    ok_enum, canon_enum = validate_enum_slot_value(
                        param_val, s_obj, lattice=lattice, backend=backend
                    )
                    if not ok_enum:
                        return LowerEmitResult(
                            ok=False,
                            refusal_kind="INVALID_ENUM_VALUE",
                            error=f"Value {param_val!r} for '{mid}.{s_str}' not in allowed enum {list(enum_vals)}",
                        )
                    param_val = canon_enum

                if param_val is not None:
                    bound_literal_vals[s_str] = param_val
                    ref_invs = get_attr(s_obj, "invariants", ()) or ()
                    if ref_invs:
                        slot_inv_map[s_str] = ref_invs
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

            if slot_inv_map and bound_literal_vals:
                rel_status, rel_err = RefinementAlgebra.evaluate_relational_invariants(slot_inv_map, bound_literal_vals)
                if rel_status != REFINEMENT_SAT:
                    return LowerEmitResult(
                        ok=False,
                        refusal_kind="REFINEMENT_VIOLATION",
                        error=f"Relational invariant violation on '{mid}': {rel_err or rel_status}",
                    )

        else:
            omitted_null_phs = set()

        if omitted_null_phs:
            tmpl = _strip_omitted_kwarg_placeholders(tmpl, omitted_null_phs)

        try:
            if fmap_container and fmap_slot and fmap_src_var and fmap_elem_var:
                assign_op = backend.assignment_operator
                if assign_op in tmpl:
                    rhs_tmpl = tmpl.split(assign_op, 1)[1].strip()
                else:
                    rhs_tmpl = tmpl
                stmt_term = backend.statement_terminator
                if stmt_term and rhs_tmpl.endswith(stmt_term):
                    rhs_tmpl = rhs_tmpl[: -len(stmt_term)].strip()
                inner_rhs = rhs_tmpl.format(**bindings)
                fmap_rendered = backend.render_fmap_assignment(
                    fmap_container, fmap_out_var, fmap_src_var, fmap_elem_var, inner_rhs
                )
                if not fmap_rendered:
                    return LowerEmitResult(
                        ok=False,
                        refusal_kind="TEMPLATE_FORMAT_ERROR",
                        error=f"No functor map template declared for container '{fmap_container}'",
                    )
                rendered = fmap_rendered
            else:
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
        if step.codomain_sig is not None and step.output_var:
            safe_out_dyn = _safe_v(step.output_var)
            if getattr(step.codomain_sig, "is_dynamic", False):
                dynamic_vars.add(safe_out_dyn)
            else:
                dynamic_vars.discard(safe_out_dyn)
        all_step_lines = (guard_lines + rendered.splitlines()) if guard_lines else rendered.splitlines()
        indented = "\n".join(
            f"{indent}{ln}" if ln.strip() else ln
            for ln in all_step_lines
        )
        return LowerEmitResult(ok=True, code=indented)

    code_lines: List[str] = []
    for step in eff_steps:
        res = _emit_step(step, 0)
        if res is not None:
            if not res.ok:
                return res
            if res.code:
                code_lines.append(res.code)

    def _is_value_step(st: DerivationStep) -> bool:
        if not st.output_var:
            return False
        if st.output_var.startswith(("_p_rel_", "_amb_rel_")):
            return False
        if st.codomain_sig is not None and (st.codomain_sig.carrier or "").strip().lower() in VOID_OR_EMPTY_CARRIERS:
            return False
        return True

    tgt_var_raw = str(getattr(program, "target_var", None) or "").strip()
    if not program.function_name and tgt_var_raw and tgt_var_raw.isidentifier():
        last_val_var: Optional[str] = None
        if eff_deliverable and eff_deliverable in (all_vars | defined_outs):
            last_val_var = _safe_v(eff_deliverable)
        else:
            for st in reversed(eff_steps):
                if _is_value_step(st):
                    last_val_var = _safe_v(st.output_var)
                    break
        safe_tgt = _safe_v(tgt_var_raw)
        if last_val_var and last_val_var != safe_tgt:
            stmt_term = backend.statement_terminator
            code_lines.append(f"{safe_tgt} {backend.assignment_operator} {last_val_var}{stmt_term}")

    body_code = "\n".join(code_lines)
    if program.function_name:
        valid_pool = all_vars | defined_outs
        ret_vars_cfg = [
            _safe_v(str(rv).strip())
            for rv in (getattr(program, "return_vars", None) or ())
            if str(rv).strip() and str(rv).strip() in valid_pool
        ]
        ret_var: Optional[str] = None
        if len(ret_vars_cfg) >= 2:
            ret_stmt = backend.format_product_return(ret_vars_cfg)
        elif len(ret_vars_cfg) == 1:
            ret_stmt = backend.format_return_statement(ret_vars_cfg[0])
        else:
            if tgt_var_raw and tgt_var_raw in valid_pool:
                ret_var = _safe_v(tgt_var_raw)
            elif eff_deliverable and eff_deliverable in valid_pool:
                ret_var = _safe_v(eff_deliverable)
            else:
                for st in reversed(eff_steps):
                    if _is_value_step(st):
                        ret_var = _safe_v(st.output_var)
                        break
            ret_stmt = backend.format_return_statement(ret_var) if ret_var else ""
        fn_header = backend.format_function_header(
            program.function_name,
            program.function_params,
            program.function_defaults,
        )
        fn_lines = [fn_header]
        for ln in body_code.splitlines():
            fn_lines.append(f"    {ln}" if ln.strip() else ln)
        if ret_stmt:
            fn_lines.append(f"    {ret_stmt}")
        elif not body_code.strip() and backend.noop_statement:
            fn_lines.append(f"    {backend.noop_statement}")
        blk_end = backend.format_block_end()
        if blk_end:
            fn_lines.append(blk_end)
        body_code = "\n".join(fn_lines)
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


def render_gradual_schema_guard(
    var_name: str,
    required_props: Dict[str, Any],
    backend: Any,
    *,
    property_schema: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Emit fail-closed runtime schema guard statements for gradual `Dynamic -> Verified` casts."""
    if not var_name or not required_props or backend is None:
        return []
    guard_fn = getattr(backend, "render_schema_guard", None)
    if not callable(guard_fn):
        return []
    ps_map = {str(k).strip().lower(): v for k, v in (property_schema or {}).items()}
    lines: List[str] = []
    for prop_name, req_val in required_props.items():
        if isinstance(req_val, (list, tuple, set)) and req_val:
            spec = ps_map.get(str(prop_name).strip().lower())
            accessor: Optional[str] = None
            if spec is not None:
                raw_acc = spec.get("runtime_accessor") if isinstance(spec, dict) else getattr(spec, "runtime_accessor", None)
                if raw_acc:
                    accessor = str(raw_acc).strip()
            stmt = guard_fn(
                var_name,
                str(prop_name),
                [str(x) for x in req_val if str(x)],
                accessor_template=accessor,
            )
            if stmt:
                lines.append(stmt)
    return lines


__all__ = [
    "LoweredStep",
    "LowerEmitResult",
    "lower_and_emit",
    "render_gradual_schema_guard",
]
