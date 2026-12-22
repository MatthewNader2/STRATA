"""
src/witness_synthesizer.py — Type-Directed Witness Generation from 5-Axis SlotSpecs.

Synthesizes minimal, deterministic target-language smoke-test inputs directly from declared
5-axis parameter carriers, loaded producer morphisms (`effect_grade <= ALLOC`), and the active
`LanguageDriver` (zero benchmark inspection, zero domain/library/language hardcodes).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .drivers import LanguageDriver, get_language_driver
    from .schema import (
        TOP_CARRIERS,
        EffectGrade,
        derive_value_class,
        get_attr,
        morphism_effect_grade,
    )
    from .type_system import parse_carrier
except (ImportError, ValueError):
    from drivers import LanguageDriver, get_language_driver
    from schema import (
        TOP_CARRIERS,
        EffectGrade,
        derive_value_class,
        get_attr,
        morphism_effect_grade,
    )
    from type_system import parse_carrier


_JSON_SAFE_DEFAULT_TYPES = (int, float, bool, str, list, tuple, dict, set)


def _carrier_satisfies(prod_carrier: str, target_carrier: str, lattice: Any = None) -> bool:
    p_s = str(prod_carrier or "").strip()
    t_s = str(target_carrier or "").strip()
    if not p_s or not t_s:
        return False
    p_h = parse_carrier(p_s).head.lower()
    t_h = parse_carrier(t_s).head.lower()
    if p_h in TOP_CARRIERS:
        return False
    if p_h == t_h:
        return True
    if lattice is not None:
        try:
            return bool(lattice.is_subtype(p_s, t_s))
        except Exception:
            return False
    return False


def synthesize_type_directed_witness(
    *,
    function_name: str,
    function_params: Sequence[str] = (),
    function_defaults: Optional[Dict[str, Any]] = None,
    initial_env: Optional[Dict[str, Any]] = None,
    morphisms: Iterable[Any] = (),
    lattice: Any = None,
    expected_return_arity: Optional[int] = None,
    expected_return_carriers: Optional[Sequence[str]] = None,
    driver: Optional[LanguageDriver] = None,
) -> Optional[Tuple[str, str]]:
    """
    Generate a standalone `(setup_code, post_assert)` witness directly from declared
    parameter 5-axis types and `PURE`/`ALLOC` universe producers via `LanguageDriver`.
    Returns `None` if any required parameter cannot be instantiated cleanly.
    """
    del expected_return_carriers
    fn = str(function_name or "").strip()
    if not fn or not function_params:
        return None

    active_driver = driver if driver is not None else get_language_driver(None)
    params_list = [str(p).strip() for p in function_params if str(p).strip()]
    if not params_list:
        return None
    defs_map = dict(function_defaults or {})
    env_map = dict(initial_env or {})
    morph_list = list(morphisms)
    effect_grade_map = getattr(lattice, "effect_grades", None) or {}

    dep_lines: List[str] = []
    seen_deps: Set[str] = set()
    setup_lines: List[str] = []
    var_counter = 0

    def _add_dep(raw_dep: str) -> None:
        line = active_driver.format_dependency(raw_dep)
        if line and line not in seen_deps:
            seen_deps.add(line)
            dep_lines.append(line)

    def _find_producers(target_carrier: str) -> List[Tuple[int, int, str, Any, str, Dict[str, Any]]]:
        cands: List[Tuple[int, int, str, Any, str, Dict[str, Any]]] = []
        for m in morph_list:
            if morphism_effect_grade(m, effect_grade_map) > EffectGrade.ALLOC:
                continue
            raw_cod = get_attr(m, "codomain", {}) or {}
            if not isinstance(raw_cod, dict) or not raw_cod:
                continue
            p_cod = get_attr(m, "primary_codomain_slot", None)
            cod_k = str(p_cod) if (p_cod and p_cod in raw_cod) else str(next(iter(raw_cod)))
            cod_slot = raw_cod.get(cod_k)
            c_car = str(get_attr(cod_slot, "carrier", None) or "").strip()
            if not _carrier_satisfies(c_car, target_carrier, lattice=lattice):
                continue
            raw_dom = get_attr(m, "domain", {}) or {}
            if not isinstance(raw_dom, dict):
                continue
            tpl = str(get_attr(m, "code_template", "") or "").strip()
            if not tpl or "\n" in tpl:
                continue
            has_req_asset = False
            req_data_cnt = 0
            req_tot_cnt = 0
            for sv in raw_dom.values():
                if not bool(get_attr(sv, "required", True)):
                    continue
                if derive_value_class(sv) == "external_asset" and get_attr(sv, "default_value", None) is None:
                    has_req_asset = True
                    break
                if get_attr(sv, "default_value", None) is None:
                    req_tot_cnt += 1
                    if derive_value_class(sv) == "data":
                        req_data_cnt += 1
            if has_req_asset:
                continue
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            cands.append((req_data_cnt, req_tot_cnt, mid, m, cod_k, raw_dom))
        cands.sort(key=lambda it: (it[0], it[1], it[2]))
        return cands

    def _expr_for_carrier(
        carrier: str,
        *,
        depth: int,
        visiting: Set[str],
    ) -> Optional[str]:
        nonlocal var_counter
        c_clean = str(carrier or "").strip()
        core_lit = active_driver.sample_literal_for_carrier(c_clean, lattice=lattice, depth=depth)
        if core_lit is not None:
            return core_lit
        c_head = parse_carrier(c_clean).head.lower()
        if not c_head or depth >= 2 or c_head in visiting:
            return None

        next_visiting = visiting | {c_head}
        for _, _, _, m, cod_k, raw_dom in _find_producers(c_clean):
            bindings: Dict[str, str] = {}
            failed_slot = False
            for sk, sv in raw_dom.items():
                sk_s = str(sk)
                is_req = bool(get_attr(sv, "required", True))
                def_v = get_attr(sv, "default_value", None)
                enums = list(get_attr(sv, "enum_values", ()) or ())
                s_car = str(get_attr(sv, "carrier", None) or "any").strip() or "any"
                if not is_req:
                    if def_v is not None:
                        bindings[sk_s] = active_driver.format_literal(
                            def_v, s_car, is_enum=(derive_value_class(sv) == "enum")
                        )
                    else:
                        bindings[sk_s] = active_driver.null_literal
                    continue
                if def_v is not None:
                    bindings[sk_s] = active_driver.format_literal(
                        def_v, s_car, is_enum=(derive_value_class(sv) == "enum")
                    )
                    continue
                if enums:
                    bindings[sk_s] = active_driver.format_literal(enums[0], s_car, is_enum=True)
                    continue
                sub_expr = _expr_for_carrier(s_car, depth=depth + 1, visiting=next_visiting)
                if sub_expr is None:
                    failed_slot = True
                    break
                bindings[sk_s] = sub_expr
            if failed_slot:
                continue

            var_counter += 1
            out_var = f"_w_arg_{var_counter}"
            tpl = str(get_attr(m, "code_template", "") or "").strip()
            tpl_vals = dict(bindings)
            tpl_vals[cod_k] = out_var
            tpl_vals.setdefault("output_var", out_var)
            tpl_vals.setdefault("result", out_var)
            try:
                rendered = tpl.format(**tpl_vals)
            except Exception:
                continue
            placeholders_left = re.findall(r"\{[A-Za-z_][A-Za-z0-9_]*\}", rendered)
            if placeholders_left:
                continue
            ok_syn, _ = active_driver.check_syntax(rendered)
            if not ok_syn:
                continue
            for dep in (get_attr(m, "dependencies", ()) or ()):
                _add_dep(str(dep))
            setup_lines.append(rendered)
            return out_var
        return None

    call_args: List[str] = []
    for p in params_list:
        sig_obj = env_map.get(p)
        p_car = str(getattr(sig_obj, "carrier", sig_obj) or "any").strip()
        has_def = p in defs_map
        def_val = defs_map.get(p)

        if has_def and isinstance(def_val, _JSON_SAFE_DEFAULT_TYPES):
            call_args.append(active_driver.format_literal(def_val, p_car))
            continue
        if has_def and def_val is None and parse_carrier(p_car).head.lower() in TOP_CARRIERS:
            call_args.append(active_driver.null_literal)
            continue

        expr = _expr_for_carrier(p_car, depth=0, visiting=set())
        if expr is None:
            if has_def:
                call_args.append(active_driver.format_literal(def_val, p_car))
                continue
            return None
        call_args.append(expr)

    setup_src = "\n".join(dep_lines + setup_lines).strip()
    if setup_src:
        ok_setup, _ = active_driver.check_syntax(setup_src)
        if not ok_setup:
            return None

    post_lines = active_driver.build_witness_assertions(
        fn=fn,
        call_args=call_args,
        expected_return_arity=expected_return_arity,
    )
    if not post_lines:
        return None
    return setup_src, "\n".join(post_lines)


__all__ = ["synthesize_type_directed_witness"]
