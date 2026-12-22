"""
src/drivers/python_driver.py — Python LanguageDriver Adapter.

Isolates Python `ast` parsing, `compile(..., "exec")`, Python doctest/witness harness
generation, `BidirectionalElaborator`, and `GEVRSandbox` strictly behind `LanguageDriver`
so STRATA's core planning & type engine remains target-language-agnostic.
"""
from __future__ import annotations

import ast
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from ..bidirectional_elaborator import (
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from ..gevr_sandbox import GEVRSandbox
    from ..schema import TOP_CARRIERS
    from ..type_system import parse_carrier
    from .base import ElaborationOutcome, LanguageDriver
except (ImportError, ValueError):
    from bidirectional_elaborator import (
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from gevr_sandbox import GEVRSandbox
    from schema import TOP_CARRIERS
    from type_system import parse_carrier
    from drivers.base import ElaborationOutcome, LanguageDriver


_SAFE_PURE_BUILTINS: Set[str] = {
    "len", "min", "max", "sum", "abs", "round", "int", "float", "str", "bool",
    "list", "tuple", "set", "dict", "range", "enumerate", "zip", "sorted",
    "reversed", "all", "any", "map", "filter", "isinstance", "True", "False", "None",
}
_SAFE_VALUE_BUILTINS: Set[str] = {"True", "False", "None"}
_SAFE_PURE_METHODS: Set[str] = {
    "bit_count", "bit_length", "capitalize", "casefold", "conjugate", "copy",
    "count", "decode", "difference", "encode", "endswith", "find", "get",
    "imag", "index", "intersection", "isalnum", "isalpha", "isascii",
    "isdigit", "isdisjoint", "islower", "isspace", "issubset", "issuperset",
    "isupper", "items", "join", "keys", "lower", "lstrip", "real", "replace",
    "rfind", "rsplit", "rstrip", "split", "splitlines", "startswith", "strip",
    "title", "union", "upper", "values",
}
_ALLOWED_EXPR_NODES = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store,
    ast.Tuple, ast.List, ast.Set, ast.Dict,
    ast.UnaryOp, ast.UAdd, ast.USub, ast.Not, ast.Invert,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.Pow, ast.LShift, ast.RShift, ast.BitOr, ast.BitXor,
    ast.BitAnd, ast.MatMult,
    ast.BoolOp, ast.And, ast.Or,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Is, ast.IsNot, ast.In, ast.NotIn,
    ast.IfExp, ast.Subscript, ast.Slice, ast.Attribute,
    ast.Lambda, ast.arguments, ast.arg,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.Call, ast.keyword, ast.Starred,
)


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


class PythonLanguageDriver(LanguageDriver):
    """Python-specific LanguageDriver backed by `ast`, `BidirectionalElaborator`, and `GEVRSandbox`."""

    def __init__(self, spec: Optional[Any] = None) -> None:
        super().__init__(spec)
        self._sandbox: Optional[GEVRSandbox] = None
        self._elaborator: Optional[BidirectionalElaborator] = None

    @property
    def is_python(self) -> bool:
        return True

    @property
    def fence_aliases(self) -> Tuple[str, ...]:
        aliases = list(super().fence_aliases)
        for tok in ("python", "py"):
            if tok not in aliases:
                aliases.append(tok)
        return tuple(aliases)

    def extract_code_block(self, raw_text: str) -> str:
        return extract_python_code_block(raw_text)

    def check_syntax(self, code: str) -> Tuple[bool, Optional[str]]:
        src = str(code or "").strip()
        if not src:
            return False, "Empty Python code"
        try:
            compile(src, "<strata_candidate>", "exec")
            return True, None
        except SyntaxError as exc:
            return False, f"Compiled code syntax error at line {exc.lineno}: {exc.msg}"

    def check_return_contract(
        self,
        code: str,
        *,
        function_name: str,
        expected_return_arity: Optional[int],
        expected_return_carriers: Sequence[str],
    ) -> Optional[str]:
        if not function_name or (expected_return_arity is None and not expected_return_carriers):
            return None
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        fn_node = next(
            (nd for nd in tree.body if isinstance(nd, ast.FunctionDef) and nd.name == function_name),
            None,
        )
        if fn_node is None:
            return None
        returns: List[ast.Return] = []
        stack_n: List[ast.AST] = list(fn_node.body)
        while stack_n:
            cur_n = stack_n.pop(0)
            if isinstance(cur_n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(cur_n, ast.Return):
                returns.append(cur_n)
            else:
                stack_n[0:0] = list(ast.iter_child_nodes(cur_n))
        if not returns:
            return f"Function '{function_name}' has no return statement."
        ret_arities: List[int] = []
        for rn in returns:
            if rn.value is None:
                ret_arities.append(0)
            elif isinstance(rn.value, ast.Tuple):
                ret_arities.append(len(rn.value.elts))
            else:
                ret_arities.append(1)
        exp_n = expected_return_arity
        if expected_return_carriers and exp_n is None:
            exp_n = len(expected_return_carriers)
        if exp_n is not None:
            if exp_n >= 2 and not any(a == exp_n for a in ret_arities):
                return f"Function '{function_name}' must return a {exp_n}-tuple, got arity {ret_arities}."
            if exp_n <= -2 and not any(a >= abs(exp_n) for a in ret_arities):
                return f"Function '{function_name}' must return a tuple of >= {abs(exp_n)} items, got arity {ret_arities}."
        return None

    def format_dependency(self, dep: str) -> str:
        d = str(dep or "").strip()
        if not d:
            return ""
        if d.startswith("import ") or d.startswith("from "):
            return d
        return f"import {d}"

    def format_literal(self, raw_val: Any, carrier: str = "", *, is_enum: bool = False) -> str:
        if raw_val is None or isinstance(raw_val, (bool, int, float)):
            return repr(raw_val)
        s = str(raw_val).strip()
        if s in ("None", "True", "False"):
            return s
        try:
            ast.literal_eval(s)
            return s
        except Exception:
            pass
        if is_enum or parse_carrier(carrier).head.lower() == "str":
            if not s:
                return "''"
            if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
                try:
                    ast.literal_eval(s)
                    return s
                except Exception:
                    return repr(s[1:-1])
            return repr(s)
        return s

    def sample_literal_for_carrier(
        self,
        carrier: str,
        *,
        lattice: Any = None,
        depth: int = 0,
    ) -> Optional[str]:
        c_clean = str(carrier or "").strip()
        if not c_clean:
            return None
        ct = parse_carrier(c_clean)
        head = ct.head.lower()
        if head in TOP_CARRIERS:
            return "[1, 2, 3]"
        if head == "bool":
            return "True"
        if head in ("int", "integer"):
            return "5"
        if head in ("float", "number", "numeric", "scalar"):
            return "1.5"
        if head in ("str", "string"):
            return "'sample'"
        if head == "bytes":
            return "b'sample'"
        if head == "slice":
            return "slice(0, 2)"
        if head == "dict":
            if len(ct.args) >= 2 and depth < 2:
                k_lit = self.sample_literal_for_carrier(ct.args[0].head, lattice=lattice, depth=depth + 1) or "'k'"
                v_lit = self.sample_literal_for_carrier(ct.args[1].head, lattice=lattice, depth=depth + 1) or "1"
                return f"{{{k_lit}: {v_lit}}}"
            return "{'a': 1, 'b': 2}"
        if head == "set":
            if ct.args and depth < 2:
                elem = self.sample_literal_for_carrier(ct.args[0].head, lattice=lattice, depth=depth + 1)
                if elem:
                    return f"{{{elem}}}"
            return "{1, 2}"
        if head == "tuple":
            if ct.args and depth < 2:
                elem = self.sample_literal_for_carrier(ct.args[0].head, lattice=lattice, depth=depth + 1)
                if elem:
                    return f"({elem}, {elem})" if any(a.is_ellipsis for a in ct.args) else f"({elem},)"
            return "(1, 2)"
        if head == "list":
            if ct.args and depth < 2:
                elem = self.sample_literal_for_carrier(ct.args[0].head, lattice=lattice, depth=depth + 1)
                if elem:
                    return f"[{elem}, {elem}, {elem}]"
            return "[1, 2, 3]"
        if lattice is not None:
            if lattice.is_subtype(c_clean, "bool"):
                return "True"
            if lattice.is_subtype(c_clean, "int"):
                return "5"
            if lattice.is_subtype(c_clean, "numeric"):
                return "1.5"
            if lattice.is_subtype(c_clean, "str"):
                return "'sample'"
        return None

    def classify_witness_failure(
        self,
        w_res: Any,
        *,
        is_synthetic_witness: bool = False,
    ) -> Tuple[bool, str]:
        """Classify Python sandbox witness failures into inapplicable vs intrinsic diagnostics."""
        err_m = (
            str(w_res.get("error") or w_res.get("stderr") or "Public witness execution failed")
            if isinstance(w_res, dict)
            else "Public witness execution returned invalid payload"
        )
        intrinsic_markers = (
            "SyntaxError",
            "IndentationError",
            "NameError",
            "TypeError",
            "AttributeError",
            "ValueError",
            "KeyError",
            "IndexError",
            "ZeroDivisionError",
            "AssertionError",
            "ImportError",
            "ModuleNotFoundError",
            "UnboundLocalError",
        )
        hard_confinement_markers = (
            "SecurityViolation",
            "Sandbox read access denied",
            "Sandbox write access denied",
            "Network socket creation is prohibited",
        )
        if any(tok in err_m for tok in hard_confinement_markers):
            return True, "WITNESS_INAPPLICABLE"
        soft_confinement_markers = (
            "FileNotFoundError",
            "No such file or directory",
            "URLError",
            "ConnectionError",
            "TimeoutError",
        )
        is_extrinsic = isinstance(w_res, dict) and bool(w_res.get("extrinsic", False))
        has_intrinsic = any(tok in err_m for tok in intrinsic_markers)
        has_soft_confinement = any(tok in err_m for tok in soft_confinement_markers)
        if is_synthetic_witness:
            schema_inapplicable = ("KeyError", "IndexError", "ValueError")
            if any(tok in err_m for tok in schema_inapplicable) or is_extrinsic or has_soft_confinement:
                return True, "WITNESS_INAPPLICABLE"
        if not has_intrinsic and (is_extrinsic or has_soft_confinement):
            return True, "WITNESS_INAPPLICABLE"
        return False, err_m[:320]

    def build_witness_assertions(
        self,
        *,
        fn: str,
        call_args: Sequence[str],
        expected_return_arity: Optional[int] = None,
    ) -> List[str]:
        post_lines: List[str] = [f"_strata_res = {fn}({', '.join(call_args)})"]
        if expected_return_arity is not None and expected_return_arity >= 2:
            post_lines.append(
                f"assert isinstance(_strata_res, tuple) and len(_strata_res) == {int(expected_return_arity)}"
            )
        elif expected_return_arity is not None and expected_return_arity <= -2:
            post_lines.append(
                f"assert isinstance(_strata_res, tuple) and len(_strata_res) >= {abs(int(expected_return_arity))}"
            )
        return post_lines

    def extract_public_smoke_witness(
        self,
        prompt: str,
        function_name: Optional[str],
        function_params: Sequence[str],
        target_var: Optional[str],
        *,
        function_defaults: Optional[Dict[str, Any]] = None,
        is_function_body: bool = False,
    ) -> Optional[Tuple[str, str]]:
        """Extract formal doctest/callable witness contracts without scraping prose."""
        del target_var, is_function_body
        fn = str(function_name or "").strip()
        if not fn or not fn.isidentifier():
            return None
        fn_defs = dict(function_defaults or {})
        lines = str(prompt or "").splitlines()
        assertions: List[str] = [f"assert callable({fn})"]
        found_doctest = False
        for idx, ln in enumerate(lines[:-1]):
            s = ln.strip()
            if not s.startswith(">>> "):
                continue
            expr_s = s[4:].strip()
            if not expr_s or fn not in expr_s:
                continue
            try:
                expr_tree = ast.parse(expr_s, mode="eval")
            except SyntaxError:
                continue
            unsafe_expr = False
            for nd in ast.walk(expr_tree):
                if isinstance(nd, ast.Attribute) and str(nd.attr or "").startswith("__"):
                    unsafe_expr = True
                    break
                if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in {
                    "open", "eval", "exec", "__import__", "compile",
                }:
                    unsafe_expr = True
                    break
            if unsafe_expr:
                continue
            nxt = lines[idx + 1].strip()
            if not nxt or nxt.startswith((">>>", "...", "Traceback")) or "..." in nxt:
                continue
            try:
                exp_val = ast.literal_eval(nxt)
            except Exception:
                continue
            if isinstance(exp_val, (int, float, bool, str, tuple, list, dict, type(None))):
                assertions.append(
                    f"_w_out = ({expr_s})\nassert _w_out == {exp_val!r}, f'Witness mismatch: {{_w_out!r}}'"
                )
                found_doctest = True
                break
        if not found_doctest and function_params and len(fn_defs) == len(list(function_params)):
            assertions.append(f"_w_ret = {fn}()\nassert _w_ret is not None, 'Function returned None'")
        return "", "\n".join(assertions)

    def build_elaboration_system_prompt(
        self,
        *,
        loaded_modules_str: str,
        goal_lines: Sequence[str],
        api_card: str,
        api_header: str,
    ) -> str:
        return (
            "Synthesize clean, verified Python using STRATA's closed module universe.\n"
            f"Loaded modules: {loaded_modules_str}\n"
            + ("\n".join(goal_lines) + "\n" if goal_lines else "")
            + (f"\n{api_header}{api_card}\n" if api_card else "")
            + "\nRules:\n"
            + "1. Emit ONLY one ```python ... ``` block containing valid, complete executable Python.\n"
            + "2. Use ONLY loaded/core modules and valid signatures; never invent APIs or overwrite pre-bound inputs/params.\n"
            + "3. Never call locals(), globals(), eval(), exec(), or import synthetic `strata_hole`; keep imports at top level."
        )

    def build_signature_index(
        self,
        morphisms: Sequence[Any],
        loaded_modules: Sequence[str],
        *,
        module_aliases: Optional[Dict[str, Sequence[str]]] = None,
        carrier_prototypes: Optional[Dict[str, Any]] = None,
        core_stdlib_modules: Optional[Sequence[str]] = None,
    ) -> UniverseSignatureIndex:
        return UniverseSignatureIndex.build(
            morphisms,
            loaded_modules,
            module_aliases=module_aliases,
            carrier_prototypes=carrier_prototypes,
            core_stdlib_modules=core_stdlib_modules,
        )

    def elaborate_code(
        self,
        raw_text: str,
        *,
        universe_index: Any,
        coercion_graph: Any,
        lattice: Any,
        unit_algebra: Any = None,
        retriever: Any = None,
        hole_solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        initial_env: Optional[Dict[str, Any]] = None,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        strip_pure_fixture_clobbers: bool = False,
        allow_external_open_world: bool = False,
    ) -> ElaborationOutcome:
        if self._elaborator is None or self._elaborator.index is not universe_index:
            self._elaborator = BidirectionalElaborator(
                universe_index,
                coercion_graph,
                lattice,
                unit_algebra=unit_algebra,
                retriever=retriever,
                hole_solver_fn=hole_solver_fn,
            )
        res = self._elaborator.elaborate_and_verify(
            raw_text,
            initial_env=initial_env,
            function_name=function_name,
            function_params=list(function_params),
            function_defaults=function_defaults,
            target_var=target_var,
            expected_return_arity=expected_return_arity,
            expected_return_carriers=list(expected_return_carriers),
            is_function_body=is_function_body,
            strip_pure_fixture_clobbers=strip_pure_fixture_clobbers,
            allow_external_open_world=allow_external_open_world,
        )
        return ElaborationOutcome(
            ok=bool(res.ok),
            code=str(res.code or ""),
            refusal_kind=res.refusal_kind,
            diagnostics=list(res.diagnostics or ()),
            holes_filled=int(res.holes_filled or 0),
            coercions_inserted=int(res.coercions_inserted or 0),
            imports_elaborated=list(res.imports_elaborated or ()),
            suggested_morphisms=list(res.suggested_morphisms or ()),
            stripped_fixture_vars=list(res.stripped_fixture_vars or ()),
        )

    def execute_confined(
        self,
        code: str,
        *,
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        timeout: float = 4.0,
        input_assets: Sequence[str] = (),
        egress_paths: Sequence[str] = (),
        runtime_setups: Sequence[Any] = (),
    ) -> Dict[str, Any]:
        if sandbox_exec_fn is not None:
            return sandbox_exec_fn(
                code,
                runtime_setups=list(runtime_setups),
                input_assets=list(input_assets),
                egress_paths=list(egress_paths),
            )
        if self._sandbox is None:
            self._sandbox = GEVRSandbox(default_timeout=timeout)
        return self._sandbox.execute(
            code,
            timeout=timeout,
            input_assets=list(input_assets),
            egress_paths=list(egress_paths),
        )

    def is_lambda_expression(self, expr: str) -> bool:
        return str(expr or "").strip().startswith("lambda ")

    def validate_core_expression(
        self,
        expr: str,
        live_vars: Set[str],
        *,
        extra_pure_methods: Optional[Set[str]] = None,
    ) -> Tuple[bool, Tuple[str, ...], str, Optional[str]]:
        expr_s = str(expr or "").strip()
        if not expr_s:
            return False, (), "any", "Empty core expression."
        try:
            tree = ast.parse(expr_s, mode="eval")
        except SyntaxError as exc:
            return False, (), "any", f"Invalid core expression syntax: {exc.msg}"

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
                    allowed_methods = (
                        _SAFE_PURE_METHODS if not extra_pure_methods else (_SAFE_PURE_METHODS | extra_pure_methods)
                    )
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
            return False, (), "any", err_msg
        return True, tuple(sorted(used_live)), _infer_ast_carrier(tree.body), None

    def enumerate_hole_candidates(
        self,
        *,
        primary_vars: Sequence[str],
        env_keys: Sequence[str],
        int_vars: Sequence[str],
        scalar_terms: Sequence[str],
        is_bool: bool,
    ) -> List[str]:
        raw_cands: List[str] = []
        if is_bool:
            for v in primary_vars:
                raw_cands.append(f"bool({v})")
                for st in scalar_terms[:4]:
                    if st != v:
                        raw_cands.extend((f"{v} > {st}", f"{v} >= {st}", f"{v} < {st}", f"{v} == {st}", f"{v} != {st}"))
                for rhs in env_keys:
                    if rhs != v:
                        raw_cands.extend((f"{v} == {rhs}", f"{v} in {rhs}"))
        else:
            raw_cands.extend(super().enumerate_hole_candidates(
                primary_vars=primary_vars,
                env_keys=env_keys,
                int_vars=int_vars,
                scalar_terms=scalar_terms,
                is_bool=False,
            ))
            for v in primary_vars[:4]:
                raw_cands.extend((f"len({v})", f"{v}[::-1]"))
                for k_ref in int_vars[:2]:
                    if k_ref != v:
                        raw_cands.extend((f"{v}[:{k_ref}]", f"{v}[{k_ref}:]", f"{v}[{k_ref}]"))
                for st in scalar_terms[:3]:
                    if st != v and not st.startswith("-"):
                        raw_cands.extend((f"{v}[{st}]", f"{v}[:{st}]", f"{v} ** {st}"))
            for i_idx, v1 in enumerate(primary_vars[:3]):
                for v2 in primary_vars[i_idx + 1 : 4]:
                    raw_cands.append(f"({v1}, {v2})")
        return raw_cands


__all__ = ["PythonLanguageDriver"]
