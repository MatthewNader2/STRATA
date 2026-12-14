"""
src/core_calculus.py — Closed Core Typed Expression Calculus (CCC lambda / pure expressions).

Validates and type-infers pure inline expressions (lambdas, arithmetic, comparisons,
boolean ops, indexing/slicing, tuples/lists/dicts/sets, comprehensions, safe builtins)
strictly scoped to live environment variables Gamma and whitelisted pure operations.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Optional, Set, Tuple

_SAFE_PURE_BUILTINS: Set[str] = {
    "len",
    "min",
    "max",
    "sum",
    "abs",
    "round",
    "int",
    "float",
    "str",
    "bool",
    "list",
    "tuple",
    "set",
    "dict",
    "range",
    "enumerate",
    "zip",
    "sorted",
    "reversed",
    "all",
    "any",
    "map",
    "filter",
    "isinstance",
    "True",
    "False",
    "None",
}

_SAFE_VALUE_BUILTINS: Set[str] = {"True", "False", "None"}

_SAFE_PURE_METHODS: Set[str] = {
    "abs", "all", "any", "argmax", "argmin", "argsort", "astype",
    "bit_count", "bit_length", "capitalize", "casefold", "clip",
    "conjugate", "copy", "count", "cumprod", "cumsum", "decode",
    "difference", "encode", "endswith", "find", "flatten", "get",
    "imag", "index", "intersection", "isalnum", "isalpha", "isascii",
    "isdigit", "isdisjoint", "islower", "isspace", "issubset",
    "issuperset", "isupper", "item", "items", "join", "keys", "lower",
    "lstrip", "max", "mean", "min", "prod", "ravel", "real", "replace",
    "reshape", "rfind", "round", "rsplit", "rstrip", "split",
    "splitlines", "squeeze", "startswith", "std", "strip", "sum",
    "title", "tolist", "transpose", "union", "upper", "values", "var",
}

_ALLOWED_EXPR_NODES = (
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.MatMult,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.IfExp,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.Lambda,
    ast.arguments,
    ast.arg,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Call,
    ast.keyword,
    ast.Starred,
)


@dataclass(frozen=True)
class CoreExprResult:
    ok: bool
    expr: str
    free_vars: Tuple[str, ...]
    inferred_carrier: str
    error: Optional[str] = None


def _extract_target_names(target: ast.AST) -> Set[str]:
    names: Set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for el in target.elts:
            names.update(_extract_target_names(el))
    elif isinstance(target, ast.Starred):
        names.update(_extract_target_names(target.value))
    return names


def _infer_ast_carrier(node: ast.AST) -> str:
    if isinstance(node, ast.Lambda):
        return "Callable[..., any]"
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return "bool"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "bool"
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, int):
            return "int"
        if isinstance(v, float):
            return "float"
        if isinstance(v, str):
            return "str"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if fn in ("len", "int"):
            return "int"
        if fn == "float":
            return "float"
        if fn == "str":
            return "str"
        if fn == "bool":
            return "bool"
        if fn in ("list", "sorted"):
            return "list"
        if fn == "tuple":
            return "tuple"
        if fn == "dict":
            return "dict"
        if fn == "set":
            return "set"
    return "any"


def validate_core_expr(
    expr: str,
    live_vars: Set[str],
    *,
    backend: Optional[Any] = None,
    extra_pure_methods: Optional[Set[str]] = None,
) -> CoreExprResult:
    """Validate pure core expression `expr` against lexical scope `live_vars` and infer carrier."""
    expr_s = str(expr or "").strip()
    if not expr_s:
        return CoreExprResult(ok=False, expr="", free_vars=(), inferred_carrier="any", error="Empty core expression.")

    lang_name = str(getattr(backend, "name", "") or "").strip().lower() if backend is not None else ""
    if lang_name not in ("", "python"):
        if ";" in expr_s or "\n" in expr_s or "\r" in expr_s or "__" in expr_s or "import " in expr_s:
            return CoreExprResult(
                ok=False,
                expr=expr_s,
                free_vars=(),
                inferred_carrier="any",
                error="Disallowed statement separator or construct in core expression.",
            )
        # Reject bare assignment `=` (allowing `==`, `!=`, `<=`, `>=`, `=>`)
        in_q: Optional[str] = None
        esc = False
        bal: list[str] = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        for idx, ch in enumerate(expr_s):
            if in_q is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
                continue
            if ch in ('"', "'"):
                in_q = ch
                continue
            if ch in pairs:
                bal.append(pairs[ch])
            elif ch in pairs.values():
                if not bal or bal.pop() != ch:
                    return CoreExprResult(
                        ok=False,
                        expr=expr_s,
                        free_vars=(),
                        inferred_carrier="any",
                        error="Unbalanced delimiters in core expression.",
                    )
            elif ch == "=":
                prev_ch = expr_s[idx - 1] if idx > 0 else ""
                next_ch = expr_s[idx + 1] if idx + 1 < len(expr_s) else ""
                if prev_ch not in ("=", "!", "<", ">") and next_ch not in ("=", ">"):
                    return CoreExprResult(
                        ok=False,
                        expr=expr_s,
                        free_vars=(),
                        inferred_carrier="any",
                        error="Assignment operator is disallowed in pure core expression.",
                    )
        if in_q is not None or bal:
            return CoreExprResult(
                ok=False,
                expr=expr_s,
                free_vars=(),
                inferred_carrier="any",
                error="Unterminated literal or delimiter in core expression.",
            )
        tokens: Set[str] = set()
        allowed_nonpy = {"true", "false", "null", "none", "and", "or", "not", "in", "is"} | {
            str(b).strip().lower() for b in _SAFE_PURE_BUILTINS
        }
        spec_obj = getattr(backend, "spec", None)
        if spec_obj is not None:
            allowed_nonpy.update(
                str(b).strip().lower() for b in (getattr(spec_obj, "builtin_symbols", ()) or ()) if str(b).strip()
            )
        allowed_nonpy_methods = _SAFE_PURE_METHODS if not extra_pure_methods else (_SAFE_PURE_METHODS | extra_pure_methods)
        i = 0
        n_e = len(expr_s)
        in_str: Optional[str] = None
        esc_s = False
        while i < n_e:
            ch = expr_s[i]
            if in_str is not None:
                if esc_s:
                    esc_s = False
                elif ch == "\\":
                    esc_s = True
                elif ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch in ('"', "'"):
                in_str = ch
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n_e and (expr_s[j].isalnum() or expr_s[j] == "_"):
                    j += 1
                ident = expr_s[i:j]
                is_attr = i > 0 and expr_s[i - 1] == "."
                k = j
                while k < n_e and expr_s[k].isspace():
                    k += 1
                is_call = k < n_e and expr_s[k] == "("
                if is_attr:
                    if is_call and ident.lower() not in allowed_nonpy_methods:
                        return CoreExprResult(
                            ok=False,
                            expr=expr_s,
                            free_vars=(),
                            inferred_carrier="any",
                            error=f"Disallowed method call '.{ident}'",
                        )
                elif ident in live_vars:
                    tokens.add(ident)
                elif ident.lower() not in allowed_nonpy:
                    return CoreExprResult(
                        ok=False,
                        expr=expr_s,
                        free_vars=(),
                        inferred_carrier="any",
                        error=f"Unbound or disallowed symbol '{ident}' in core expression",
                    )
                i = j
                continue
            i += 1
        return CoreExprResult(ok=True, expr=expr_s, free_vars=tuple(sorted(tokens)), inferred_carrier="any")

    try:
        tree = ast.parse(expr_s, mode="eval")
    except SyntaxError as exc:
        return CoreExprResult(
            ok=False,
            expr=expr_s,
            free_vars=(),
            inferred_carrier="any",
            error=f"Invalid core expression syntax: {exc.msg}",
        )

    used_live: Set[str] = set()

    def _check(node: ast.AST, bound: Set[str]) -> Optional[str]:
        if not isinstance(node, _ALLOWED_EXPR_NODES):
            return f"Disallowed expression construct: {type(node).__name__}"

        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                ident = node.id
                if ident in bound:
                    return None
                if ident in live_vars:
                    used_live.add(ident)
                    return None
                if ident in _SAFE_PURE_BUILTINS:
                    return None
                return f"Unbound or disallowed symbol '{ident}' in core expression"
            return None

        if isinstance(node, ast.Attribute):
            if str(node.attr or "").startswith("_"):
                return f"Disallowed private/dunder attribute '{node.attr}'"
            return _check(node.value, bound)

        if isinstance(node, ast.Lambda):
            arg_names = [a.arg for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)]
            if node.args.vararg is not None:
                arg_names.append(node.args.vararg.arg)
            if node.args.kwarg is not None:
                arg_names.append(node.args.kwarg.arg)
            for d_node in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                err = _check(d_node, bound)
                if err is not None:
                    return err
            return _check(node.body, bound | set(arg_names))

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            cur_bound = set(bound)
            for comp in node.generators:
                err = _check(comp.iter, cur_bound)
                if err is not None:
                    return err
                cur_bound = cur_bound | _extract_target_names(comp.target)
                for if_node in comp.ifs:
                    err = _check(if_node, cur_bound)
                    if err is not None:
                        return err
            return _check(node.elt, cur_bound)

        if isinstance(node, ast.DictComp):
            cur_bound = set(bound)
            for comp in node.generators:
                err = _check(comp.iter, cur_bound)
                if err is not None:
                    return err
                cur_bound = cur_bound | _extract_target_names(comp.target)
                for if_node in comp.ifs:
                    err = _check(if_node, cur_bound)
                    if err is not None:
                        return err
            k_err = _check(node.key, cur_bound)
            if k_err is not None:
                return k_err
            return _check(node.value, cur_bound)

        if isinstance(node, ast.Call):
            fn_node = node.func
            if isinstance(fn_node, ast.Name):
                fn_id = fn_node.id
                if fn_id in _SAFE_VALUE_BUILTINS or (
                    fn_id not in _SAFE_PURE_BUILTINS and fn_id not in bound and fn_id not in live_vars
                ):
                    return f"Disallowed or unbound function call '{fn_id}'"
                if fn_id in live_vars:
                    used_live.add(fn_id)
            elif isinstance(fn_node, ast.Attribute):
                attr_l = str(fn_node.attr or "")
                allowed_methods = _SAFE_PURE_METHODS if not extra_pure_methods else (_SAFE_PURE_METHODS | extra_pure_methods)
                if attr_l.startswith("_") or attr_l not in allowed_methods:
                    return f"Disallowed method call '.{attr_l}'"
                err = _check(fn_node.value, bound)
                if err is not None:
                    return err
            else:
                return f"Disallowed indirect call target: {type(fn_node).__name__}"
            for a_node in node.args:
                err = _check(a_node, bound)
                if err is not None:
                    return err
            for kw_node in node.keywords:
                err = _check(kw_node.value, bound)
                if err is not None:
                    return err
            return None

        for child in ast.iter_child_nodes(node):
            err = _check(child, bound)
            if err is not None:
                return err
        return None

    err_msg = _check(tree, set())
    if err_msg is not None:
        return CoreExprResult(ok=False, expr=expr_s, free_vars=(), inferred_carrier="any", error=err_msg)

    return CoreExprResult(
        ok=True,
        expr=expr_s,
        free_vars=tuple(sorted(used_live)),
        inferred_carrier=_infer_ast_carrier(tree.body),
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

    if (role_low == "functional_operator" or "callable" in car_head) and s.startswith("lambda "):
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
]
