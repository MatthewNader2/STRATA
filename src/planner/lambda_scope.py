"""
src/planner/lambda_scope.py — Scoped LambdaTerm / combinator environment introduction.

Allows higher-order combinator morphisms (e.g. `mutation_type == "combinator"` such as
function definitions, loops, branches, exception handlers) to introduce formal parameter
bindings into downstream type environments and satisfy abstract boolean condition slots
without weakening first-order domain type checking.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

try:
    from ..coercion_graph import ObjectSignature
    from ..schema import get_attr
except (ImportError, ValueError):
    from coercion_graph import ObjectSignature
    from schema import get_attr

_SCOPE_PARAM_SLOTS = ("arg_names", "params", "args", "parameters", "param_names")
_BOOL_HEADS = ("bool", "boolean")
_CALLABLE_HEADS = ("callable", "function", "func")


def _returns_closed_callable(morphism: Any) -> bool:
    cod = get_attr(morphism, "codomain", None) or {}
    if not isinstance(cod, dict):
        return False
    for cv in cod.values():
        car_l = str(get_attr(cv, "carrier", "") or "").strip().lower()
        head_l = car_l.split("[", 1)[0].strip()
        if head_l in _CALLABLE_HEADS or car_l.startswith("callable"):
            return True
    return False


def _extract_identifier_names(raw_val: Any) -> List[str]:
    out: List[str] = []
    if isinstance(raw_val, (list, tuple)):
        for item in raw_val:
            out.extend(_extract_identifier_names(item))
        return out
    if isinstance(raw_val, str):
        for tok in raw_val.replace(";", ",").split(","):
            nm = tok.strip().strip("'\"")
            if nm and nm.isidentifier() and nm not in out:
                out.append(nm)
    return out


def introduce_combinator_scope(
    morphism: Any,
    term: Any,
    nxt_env: Dict[str, ObjectSignature],
    *,
    raw_dom: Optional[Dict[str, Any]] = None,
    aligned_params: Optional[Dict[str, str]] = None,
) -> List[str]:
    """
    Bind formal parameter identifiers declared by a `combinator` step into `nxt_env`
    as polymorphic type-variable signatures so subsequent body steps can consume them.
    """
    mut_kind = str(get_attr(morphism, "mutation_type", "") or "").strip().lower()
    if mut_kind != "combinator":
        return []
    # Lexical scoping: a closed callable abstraction binds its formal parameters
    # strictly inside its own body and must not extrude them into outer scope.
    if _returns_closed_callable(morphism):
        return []
    dom = raw_dom if isinstance(raw_dom, dict) else (get_attr(morphism, "domain", {}) or {})
    t_params = getattr(term, "params", None) or {}
    aligned = aligned_params or {}

    bound_names: List[str] = []
    for slot_k in _SCOPE_PARAM_SLOTS:
        pk = aligned.get(slot_k, slot_k)
        p_arg = t_params.get(pk)
        if p_arg is not None and getattr(p_arg, "value", None) is not None:
            for nm in _extract_identifier_names(p_arg.value):
                if nm not in bound_names:
                    bound_names.append(nm)
    if not bound_names and isinstance(dom, dict):
        for sk, sv in dom.items():
            role = str(get_attr(sv, "slot_role", "") or "").strip().lower()
            sk_l = str(sk).strip().lower()
            if role == "source_identifier" and sk_l in _SCOPE_PARAM_SLOTS:
                dv = get_attr(sv, "default_value", None)
                if dv is not None:
                    for nm in _extract_identifier_names(dv):
                        if nm not in bound_names:
                            bound_names.append(nm)

    introduced: List[str] = []
    for nm in bound_names:
        if nm not in nxt_env:
            nxt_env[nm] = ObjectSignature(
                carrier="any",
                property_polymorphic=True,
                is_type_var=True,
            )
            introduced.append(nm)
    return introduced


def synthesize_combinator_condition_var(
    morphism: Any,
    slot_name: str,
    slot_obj: Any,
    env_map: Dict[str, ObjectSignature],
    term: Any,
) -> Optional[Tuple[str, ObjectSignature]]:
    """
    For a `combinator` morphism with an unbound required boolean condition slot and
    a non-empty live scope (or a prompt-supplied condition parameter), provide a synthetic
    polymorphic `bool` variable binding so abstract control-flow graphs compose cleanly.
    """
    mut_kind = str(get_attr(morphism, "mutation_type", "") or "").strip().lower()
    if mut_kind != "combinator" or not env_map:
        return None
    car_l = str(get_attr(slot_obj, "carrier", "") or "").strip().lower()
    if car_l not in _BOOL_HEADS:
        return None
    t_params = getattr(term, "params", None) or {}
    has_cond_param = (
        slot_name in t_params
        or "condition" in t_params
        or "cond" in t_params
        or "predicate" in t_params
    )
    has_abstract_scope = any(
        getattr(sig, "is_type_var", False)
        or str(getattr(sig, "carrier", "") or "").strip().lower().split("[", 1)[0].strip() in _CALLABLE_HEADS
        or str(getattr(sig, "carrier", "") or "").strip().lower().startswith("callable")
        for sig in env_map.values()
    )
    if not has_cond_param and not has_abstract_scope:
        return None
    cond_var = "True"
    return cond_var, ObjectSignature(carrier="bool", property_polymorphic=True, is_type_var=True)


__all__ = [
    "introduce_combinator_scope",
    "synthesize_combinator_condition_var",
]
