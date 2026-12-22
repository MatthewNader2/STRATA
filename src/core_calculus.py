"""
src/core_calculus.py — Closed Core Typed Expression Calculus (CCC lambda / pure expressions).

Validates and type-infers pure inline expressions (lambdas, arithmetic, comparisons,
boolean ops, indexing/slicing, tuples/lists/dicts/sets, comprehensions, safe builtins)
strictly scoped to live environment variables Gamma and whitelisted pure operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Set, Tuple

try:
    from .drivers import ExternalCommandDriver, LanguageDriver, get_language_driver
except (ImportError, ValueError):
    from drivers import ExternalCommandDriver, LanguageDriver, get_language_driver


@dataclass(frozen=True)
class CoreExprResult:
    ok: bool
    expr: str
    free_vars: Tuple[str, ...]
    inferred_carrier: str
    error: Optional[str] = None


def _resolve_driver(backend: Optional[Any], driver: Optional[LanguageDriver] = None) -> LanguageDriver:
    if driver is not None:
        return driver
    if backend is not None:
        spec = getattr(backend, "spec", None)
        if spec is not None:
            return get_language_driver(spec)
        bname = str(getattr(backend, "name", "") or "").strip().lower()
        is_ast_py = bool(getattr(backend, "is_python_ast", False))
        if not is_ast_py and bname not in ("",):
            return ExternalCommandDriver(None)
    return get_language_driver(None)


def validate_core_expr(
    expr: str,
    live_vars: Set[str],
    *,
    backend: Optional[Any] = None,
    driver: Optional[LanguageDriver] = None,
    extra_pure_methods: Optional[Set[str]] = None,
) -> CoreExprResult:
    """Validate pure core expression `expr` against lexical scope `live_vars` and infer carrier."""
    expr_s = str(expr or "").strip()
    if not expr_s:
        return CoreExprResult(ok=False, expr="", free_vars=(), inferred_carrier="any", error="Empty core expression.")
    drv = _resolve_driver(backend, driver)
    ok, free_vars, carrier, err_msg = drv.validate_core_expression(
        expr_s, live_vars, extra_pure_methods=extra_pure_methods
    )
    return CoreExprResult(
        ok=ok,
        expr=expr_s if ok else ("" if not expr_s else expr_s),
        free_vars=free_vars,
        inferred_carrier=carrier,
        error=err_msg,
    )


def coerce_compound_symbol_literal(
    val: Any,
    live_vars: Set[str],
    backend: Optional[Any] = None,
) -> Optional[str]:
    """
    If `val` is a list/tuple containing live variable symbols or pure core expressions over `live_vars`,
    render it with those symbols/expressions unquoted while preserving ordinary closed string literals.
    Returns None if no live-symbol expression substitution applies.
    """
    if not isinstance(val, (list, tuple)) or not val:
        return None
    rendered_elems: list[str] = []
    changed = False
    for el in val:
        if isinstance(el, str):
            s_clean = el.strip()
            ident = s_clean[1:].strip() if s_clean.startswith("$") else s_clean
            if ident.isidentifier() and ident in live_vars:
                rendered_elems.append(ident)
                changed = True
                continue
            if ident and any(ch in ident for ch in (".", "[", "(", "+", "-", "*", "/", "%")):
                cres = validate_core_expr(ident, live_vars, backend=backend)
                if cres.ok and cres.free_vars:
                    rendered_elems.append(cres.expr)
                    changed = True
                    continue
        if backend is not None:
            rendered_elems.append(backend.format_literal(el))
        else:
            rendered_elems.append(repr(el))
    if not changed:
        return None
    if isinstance(val, tuple):
        inner = ", ".join(rendered_elems) + ("," if len(rendered_elems) == 1 else "")
        return f"({inner})"
    return f"[{', '.join(rendered_elems)}]"


def resolve_slot_core_expression(
    raw_val: Any,
    *,
    p_value_class: Optional[str],
    slot_obj: Any,
    live_vars: Set[str],
    backend: Optional[Any] = None,
) -> Optional[CoreExprResult]:
    """
    Validate inline pure expressions or live-symbol compound tuples for non-asset domain slots.
    Returns CoreExprResult (ok=True or ok=False on invalid expr) if the slot value is an expression,
    or None if the slot value should follow ordinary scalar/literal lowering.
    """
    slot_vc = str(
        getattr(slot_obj, "value_class", None)
        or (slot_obj.get("value_class") if isinstance(slot_obj, dict) else None)
        or "data"
    ).strip().lower()
    if slot_vc == "external_asset":
        if str(p_value_class or "").strip().lower() == "expr":
            return CoreExprResult(
                ok=False,
                expr=str(raw_val or ""),
                free_vars=(),
                inferred_carrier="any",
                error="External asset slots cannot bind expressions.",
            )
        return None

    if isinstance(raw_val, (list, tuple)) and live_vars:
        comp_expr = coerce_compound_symbol_literal(raw_val, live_vars, backend=backend)
        if comp_expr is not None:
            return validate_core_expr(comp_expr, live_vars, backend=backend)

    if not isinstance(raw_val, str):
        return None
    s = raw_val.strip()
    if not s:
        return None

    role_low = str(
        getattr(slot_obj, "slot_role", None)
        or (slot_obj.get("slot_role") if isinstance(slot_obj, dict) else None)
        or ""
    ).strip().lower()
    car = str(
        getattr(slot_obj, "carrier", None)
        or (slot_obj.get("carrier") if isinstance(slot_obj, dict) else None)
        or ""
    ).strip()
    car_head = car.split("[", 1)[0].strip().lower()

    if str(p_value_class or "").strip().lower() == "expr":
        return validate_core_expr(s, live_vars, backend=backend)

    if (role_low == "functional_operator" or "callable" in car_head) and _resolve_driver(backend).is_lambda_expression(s):
        return validate_core_expr(s, live_vars, backend=backend)

    # Numeric/tuple/collection literal slots given an unparsed expression referencing live vars (e.g. 'len(f1)')
    if (
        slot_vc == "literal"
        and car_head not in ("str", "string")
        and live_vars
        and any(ch in s for ch in ("(", "[", "+", "-", "*", "/", "%"))
    ):
        cand_res = validate_core_expr(s, live_vars, backend=backend)
        if cand_res.ok and cand_res.free_vars:
            return cand_res

    return None


__all__ = [
    "CoreExprResult",
    "validate_core_expr",
    "coerce_compound_symbol_literal",
    "resolve_slot_core_expression",
    "_resolve_driver",
]
