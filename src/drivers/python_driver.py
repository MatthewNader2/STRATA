"""
src/drivers/python_driver.py — Python LanguageDriver Adapter.

Isolates Python `ast` parsing, `compile(..., "exec")`, Python doctest/witness harness
generation, `BidirectionalElaborator`, and `GEVRSandbox` strictly behind `LanguageDriver`
so STRATA's core planning & type engine remains target-language-agnostic.
"""
from __future__ import annotations

import ast
import builtins
import importlib
import io
import sys
import tokenize
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .python.bidirectional_elaborator import (
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from .python.gevr_sandbox import GEVRSandbox
    from ..language_backend import PythonASTBackend
    from ..schema import TOP_CARRIERS, VOID_CARRIERS
    from ..type_system import parse_carrier
    from .base import ElaborationOutcome, LanguageDriver
    from ..witness_synthesizer import synthesize_value_from_refinement
except (ImportError, ValueError):
    from drivers.python.bidirectional_elaborator import (
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from drivers.python.gevr_sandbox import GEVRSandbox
    from language_backend import PythonASTBackend
    from schema import TOP_CARRIERS, VOID_CARRIERS
    from type_system import parse_carrier
    from drivers.base import ElaborationOutcome, LanguageDriver
    from witness_synthesizer import synthesize_value_from_refinement


_PYTHON_STRUCTURAL_EQ_HELPER: Tuple[str, ...] = (
    "def _strata_eq(_a, _b, _tol=1e-5):",
    "    if _a is _b:",
    "        return True",
    "    if isinstance(_a, (int, float)) and not isinstance(_a, bool) and isinstance(_b, (int, float)) and not isinstance(_b, bool):",
    "        import math as _eq_math",
    "        if _eq_math.isfinite(float(_a)) and _eq_math.isfinite(float(_b)):",
    "            return _eq_math.isclose(float(_a), float(_b), rel_tol=_tol, abs_tol=_tol)",
    "        return False",
    "    if isinstance(_a, (list, tuple)) and isinstance(_b, (list, tuple)) and type(_a) is type(_b):",
    "        return len(_a) == len(_b) and all(_strata_eq(_x, _y, _tol) for _x, _y in zip(_a, _b))",
    "    if type(_a) is not type(_b):",
    "        return False",
    "    if hasattr(_a, 'equals'):",
    "        try:",
    "            return bool(_a.equals(_b))",
    "        except Exception:",
    "            pass",
    "    if hasattr(_a, 'tolist'):",
    "        try:",
    "            return _a.tolist() == _b.tolist()",
    "        except Exception:",
    "            pass",
    "    return bool(_a == _b)",
)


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
        if not isinstance(self.backend, PythonASTBackend):
            self.backend = PythonASTBackend(spec)
        self._sandbox: Optional[GEVRSandbox] = None
        self._elaborator: Optional[BidirectionalElaborator] = None
        self._runtime_carrier_attr_cache: Dict[
            Tuple[str, Tuple[str, ...]], Tuple[str, Optional[Set[str]]]
        ] = {}
        self._runtime_mod_attr_cache: Dict[str, Optional[Set[str]]] = {}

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

    def is_intrinsic_runtime_error(self, err_msg: str) -> bool:
        txt = str(err_msg or "")
        return any(
            tok in txt
            for tok in (
                "SyntaxError",
                "NameError",
                "AttributeError",
                "TypeError",
                "ZeroDivisionError",
                "IndexError",
                "KeyError",
                "ValueError",
                "ImportError",
                "UnboundLocalError",
                "RecursionError",
            )
        )

    def detect_requested_function_signature(self, prompt: str) -> Optional[Tuple[str, Tuple[str, ...]]]:
        import keyword
        import re as _re

        text = str(prompt or "")
        if not text:
            return None
        match = _re.search(
            r"\b(?:def|[Ff][Uu][Nn][Cc][Tt][Ii][Oo][Nn])\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)",
            text,
        )
        if match is None:
            return None
        fn_name = match.group(1).strip()
        if not fn_name.isidentifier() or keyword.iskeyword(fn_name):
            return None
        raw_params = match.group(2).strip()
        if not raw_params:
            return (fn_name, ())
        params: List[str] = []
        for chunk in raw_params.split(","):
            seg = chunk.strip()
            if not seg:
                return None
            # Strip optional leading * / **, default value, and type annotation.
            seg = seg.lstrip("*").strip()
            seg = seg.split("=", 1)[0].split(":", 1)[0].strip()
            if not seg or not seg.isidentifier() or keyword.iskeyword(seg):
                return None
            params.append(seg)
        return (fn_name, tuple(params))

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
        except (ValueError, SyntaxError):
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
        refinement: Any = None,
        properties: Optional[Dict[str, Any]] = None,
        prompt_literals: Sequence[Any] = (),
    ) -> Optional[str]:
        try:
            from ..witness_synthesizer import synthesize_value_from_refinement
        except (ImportError, ValueError):
            from witness_synthesizer import synthesize_value_from_refinement
        val = synthesize_value_from_refinement(
            carrier,
            refinement,
            properties=properties,
            prompt_literals=prompt_literals,
            lattice=lattice,
            depth=depth,
        )
        if val is None:
            return None
        return self.format_literal(val, carrier)

    def classify_witness_failure(
        self,
        w_res: Any,
        *,
        is_synthetic_witness: bool = False,
    ) -> Tuple[bool, str]:
        """Classify Python sandbox witness failures structurally via exception_meta & MRO (zero English prose lists)."""
        err_m = (
            str(w_res.get("error") or w_res.get("stderr") or "Public witness execution failed")
            if isinstance(w_res, dict)
            else "Public witness execution returned invalid payload"
        )
        meta = dict(w_res.get("exception_meta") or {}) if isinstance(w_res, dict) else {}
        error_kind = str(w_res.get("error_kind") or "").strip().lower() if isinstance(w_res, dict) else ""

        mro_set: Set[str] = set()
        raw_mro = meta.get("mro")
        if isinstance(raw_mro, (list, tuple)) and raw_mro:
            mro_set = {str(x).strip() for x in raw_mro if str(x).strip()}
        if meta.get("type_name"):
            mro_set.add(str(meta["type_name"]).strip())
        if not mro_set and err_m:
            head_line = err_m.splitlines()[0].strip()
            exc_head = head_line.split(":", 1)[0].strip().split()[-1] if head_line else ""
            if exc_head:
                exc_cls = getattr(builtins, exc_head, None)
                if isinstance(exc_cls, type) and issubclass(exc_cls, BaseException):
                    mro_set = {c.__name__ for c in exc_cls.__mro__ if isinstance(c, type)}
                else:
                    mro_set = {exc_head}

        # 1. Security / timeout / memory confinement
        if (
            error_kind in ("security", "timeout", "memory")
            or bool(meta.get("is_security_policy", False))
            or bool(mro_set & {"SecurityViolationError", "SecurityViolation"})
        ):
            return True, "WITNESS_INAPPLICABLE"

        intrinsic_mro = {
            "SyntaxError",
            "IndentationError",
            "NameError",
            "TypeError",
            "AttributeError",
            "ValueError",
            "LookupError",
            "ArithmeticError",
            "AssertionError",
            "ImportError",
            "UnboundLocalError",
        }
        extrinsic_os_mro = {
            "OSError",
            "FileNotFoundError",
            "PermissionError",
            "TimeoutError",
            "ConnectionError",
            "URLError",
        }

        # 2. OS / extrinsic I/O / network failures
        if meta.get("errno") is not None or (bool(mro_set & extrinsic_os_mro) and not bool(mro_set & intrinsic_mro)):
            return True, "WITNESS_INAPPLICABLE"

        is_extrinsic = isinstance(w_res, dict) and bool(w_res.get("extrinsic", False))

        # 3. Synthetic witness structural disambiguation
        if is_synthetic_witness:
            if bool(mro_set & {"LookupError", "ValueError"}) or is_extrinsic:
                return True, "WITNESS_INAPPLICABLE"
            if "TypeError" in mro_set:
                if meta:
                    origin_frame = str(meta.get("origin_frame") or "").strip()
                    ast_kind = str(meta.get("ast_node_kind") or "").strip()
                    if origin_frame == "external_lib" or ast_kind in ("BinOp", "UnaryOp", "Subscript", "For", "Compare"):
                        return True, "WITNESS_INAPPLICABLE"
                    if origin_frame == "user_code" and ast_kind == "Call":
                        if meta.get("call_signature_valid") is True:
                            return True, "WITNESS_INAPPLICABLE"
                        return False, err_m[:320]
                    if origin_frame == "harness":
                        return True, "WITNESS_INAPPLICABLE"
                return False, err_m[:320]

        # 4. Intrinsic code errors
        if bool(mro_set & intrinsic_mro):
            return False, err_m[:320]

        # 5. Extrinsic fallback flag
        if is_extrinsic:
            return True, "WITNESS_INAPPLICABLE"
        return False, err_m[:320]

    def build_witness_assertions(
        self,
        *,
        fn: str,
        call_args: Sequence[str],
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Optional[Sequence[str]] = None,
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
        if expected_return_carriers:
            non_void = [
                str(c).strip().lower()
                for c in expected_return_carriers
                if str(c).strip()
            ]
            if non_void and all(c not in VOID_CARRIERS and c not in ("none", "null") for c in non_void):
                post_lines.append("assert _strata_res is not None, 'Function returned None'")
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
        doctest_count = 0
        idx = 0
        n_lines = len(lines)
        while idx < n_lines - 1 and doctest_count < 6:
            s = lines[idx].strip()
            if not s.startswith(">>> "):
                idx += 1
                continue
            expr_parts = [s[4:].strip()]
            j = idx + 1
            while j < n_lines and lines[j].strip().startswith("... "):
                expr_parts.append(lines[j].strip()[4:].strip())
                j += 1
            idx = j
            expr_s = " ".join(p for p in expr_parts if p).strip()
            if not expr_s or fn not in expr_s or j >= n_lines:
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
            nxt = lines[j].strip()
            if not nxt or nxt.startswith((">>>", "...", "Traceback")) or "..." in nxt:
                continue
            try:
                exp_val = ast.literal_eval(nxt)
            except Exception:
                continue
            if isinstance(exp_val, (int, float, bool, str, tuple, list, dict, type(None))):
                assertions.append(
                    f"_w_out_{doctest_count} = ({expr_s})\nassert _w_out_{doctest_count} == {exp_val!r}, f'Witness mismatch: {{_w_out_{doctest_count}!r}}'"
                )
                found_doctest = True
                doctest_count += 1
                idx = j + 1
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
            certificate_tier=str(getattr(res, "certificate_tier", "BOUNDARY_VERIFIED") or "BOUNDARY_VERIFIED"),
            used_open_world_external=bool(getattr(res, "used_open_world_external", False)),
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
        _pure_builtins = self.backend.pure_safe_builtins
        _pure_values = {"True", "False", "None"}
        _pure_methods = self.backend.pure_value_methods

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
                    if ident in _pure_builtins:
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
                    if fn_id in _pure_values or (
                        fn_id not in _pure_builtins and fn_id not in bound and fn_id not in live_vars
                    ):
                        return f"Disallowed or unbound function call '{fn_id}'"
                    if fn_id in live_vars:
                        used_live.add(fn_id)
                elif isinstance(fn_node, ast.Attribute):
                    attr_l = str(fn_node.attr or "")
                    allowed_methods = (
                        _pure_methods if not extra_pure_methods else (_pure_methods | extra_pure_methods)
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

    def _resolve_runtime_carrier_attrs(
        self,
        recv_carrier: str,
        sig_index: Any,
    ) -> Tuple[str, Optional[Set[str]]]:
        """
        Inspect real Python runtime types strictly within `builtins` and
        `sig_index.allowed_import_roots` (zero hardcoded library names).
        Returns:
          - `("open_dynamic", None)` if the resolved class defines `__getattr__`
            (gradual pass-through so dynamic attribute access is never masked).
          - `("closed_runtime", public_attrs)` if a static Python `type` is found.
          - `("manifest_only", None)` if no matching Python runtime class exists.
        """
        raw_head = str(recv_carrier or "").split("[", 1)[0].split("(", 1)[0].strip()
        if not raw_head:
            return ("manifest_only", None)
        raw_head_l = raw_head.lower()
        roots = tuple(sorted({
            str(r).strip()
            for r in (getattr(sig_index, "allowed_import_roots", ()) or ())
            if str(r).strip()
        }))
        cache_key = (raw_head_l, roots)
        cached = self._runtime_carrier_attr_cache.get(cache_key)
        if cached is not None:
            return cached

        def _lookup_type(obj: Any, name: str, name_l: str) -> Optional[type]:
            cand = getattr(obj, name, None)
            if isinstance(cand, type):
                return cand
            if name == name_l:
                d = getattr(obj, "__dict__", None)
                if isinstance(d, dict):
                    for k, v in d.items():
                        if isinstance(k, str) and k.lower() == name_l and isinstance(v, type):
                            return v
            return None

        cls: Optional[type] = None
        # 1. Lookup in builtins (e.g. str, list, dict, bytes, tuple, set).
        cls = _lookup_type(builtins, raw_head, raw_head_l)

        # 2. Qualified carrier lookup (e.g. `np.ndarray`, `pd.DataFrame`, `mod.Cls`).
        if cls is None and "." in raw_head:
            prefix, attr_name = raw_head.rsplit(".", 1)
            alias_map = getattr(sig_index, "alias_to_module", None) or {}
            mod_name = str(alias_map.get(prefix.lower(), prefix) or "").strip()
            mod_root = mod_name.split(".", 1)[0]
            if mod_root in roots and mod_name:
                mod = sys.modules.get(mod_name)
                if mod is None:
                    try:
                        mod = importlib.import_module(mod_name)
                    except Exception:
                        mod = None
                if mod is not None:
                    cls = _lookup_type(mod, attr_name, attr_name.lower())

        # 3. Unqualified lookup in loaded modules & submodules matching `allowed_import_roots`.
        if cls is None and roots:
            short_name = raw_head.rsplit(".", 1)[-1]
            short_l = short_name.lower()
            # Check top-level loaded modules first for deterministic priority.
            for root in sorted(roots):
                mod = sys.modules.get(root)
                if mod is None:
                    continue
                cls = _lookup_type(mod, short_name, short_l)
                if cls is not None:
                    break
            # Check already-loaded submodules of allowed roots (no speculative imports).
            if cls is None:
                root_prefixes = tuple(f"{r}." for r in sorted(roots))
                for mod_name, mod in list(sys.modules.items()):
                    if mod is None or not mod_name.startswith(root_prefixes):
                        continue
                    cls = _lookup_type(mod, short_name, short_l)
                    if cls is not None:
                        break

        if cls is None:
            result: Tuple[str, Optional[Set[str]]] = ("manifest_only", None)
        elif hasattr(cls, "__getattr__"):
            result = ("open_dynamic", None)
        else:
            pub_attrs = {a for a in dir(cls) if not a.startswith("_")}
            result = ("closed_runtime", pub_attrs)

        self._runtime_carrier_attr_cache[cache_key] = result
        return result

    def _resolve_runtime_module_attrs(self, mod_name: str) -> Optional[Set[str]]:
        key = str(mod_name or "").strip()
        if not key:
            return None
        if key in self._runtime_mod_attr_cache:
            return self._runtime_mod_attr_cache[key]
        mod = sys.modules.get(key)
        if mod is None:
            try:
                mod = importlib.import_module(key)
            except Exception:
                self._runtime_mod_attr_cache[key] = None
                return None
        try:
            attrs = {a for a in dir(mod) if a.isidentifier() and not a.startswith("_")}
        except Exception:
            attrs = set()
        result: Optional[Set[str]] = attrs if attrs else None
        self._runtime_mod_attr_cache[key] = result
        return result

    def extract_referenced_identifiers(self, expr: str) -> Set[str]:
        """Extract loaded variable identifiers via Python AST (falling back to tokenize)."""
        src = str(expr or "").strip()
        if not src:
            return set()
        for mode in ("eval", "exec"):
            try:
                tree = ast.parse(src, mode=mode)
                return {
                    node.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                }
            except SyntaxError:
                continue
        out: Set[str] = set()
        prev_op_dot = False
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.NAME and not prev_op_dot:
                    out.add(tok.string)
                prev_op_dot = (tok.type == tokenize.OP and tok.string == ".")
        except (tokenize.TokenError, IndentationError):
            pass
        return out

    def rename_identifiers(self, expr: str, mapping: Dict[str, str]) -> str:
        """Rewrite free NAME tokens via Python tokenize, preserving strings, comments, and .attrs."""
        src = str(expr or "")
        if not src or not mapping:
            return src
        repls: List[Tuple[Tuple[int, int], Tuple[int, int], str]] = []
        prev_op_dot = False
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.NAME and not prev_op_dot and tok.string in mapping:
                    repls.append((tok.start, tok.end, mapping[tok.string]))
                prev_op_dot = (tok.type == tokenize.OP and tok.string == ".")
        except (tokenize.TokenError, IndentationError):
            return super().rename_identifiers(src, mapping)
        if not repls:
            return src
        lines = src.splitlines(keepends=True)
        for (sl, sc), (el, ec), new_txt in reversed(repls):
            if sl == el:
                ln = lines[sl - 1]
                lines[sl - 1] = ln[:sc] + new_txt + ln[ec:]
        return "".join(lines)

    def inspect_decoding_prefix(
        self,
        prefix_text: str,
        initial_env: Dict[str, Any],
        sig_index: Any,
        lattice: Any,
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, Tuple[str, ...], str]]:
        """
        Tokenize-driven incremental prefix oracle for Python Tier-2 elaboration:
          1. Import clauses (`import <p>` / `from <p>`): constrains root modules strictly to
             `sig_index.allowed_import_roots` (optionally intersected with `allowed_modules`).
          2. Typed receiver attributes (`<var>.<partial>`): when `<var>` resolves to a concrete
             non-top carrier from `initial_env` or preceding completed assignments, constrains
             next identifier strictly to methods/attributes declared on matching morphisms in
             `sig_index` + `self.backend.core_value_methods` + `self.backend.pure_value_methods`.
             Returns `None` for comments, open strings, triple-quoted blocks, or unknown/top receivers.
        """
        text = str(prefix_text or "")
        # Strip optional leading markdown fence header if present.
        if "```" in text:
            fence_parts = text.split("```")
            if len(fence_parts) % 2 == 0:
                body = fence_parts[-1]
                nl = body.find("\n")
                if nl == -1:
                    return None
                text = body[nl + 1 :]
            else:
                return None

        if not text:
            return None
        lines = text.splitlines(keepends=False)
        cur_line = text.split("\n")[-1]
        cur_line_no = text.count("\n") + 1

        # Tokenize the prefix to handle strings, triple quotes, escaped quotes, f-strings, and comments cleanly.
        toks: List[tokenize.TokenInfo] = []
        tok_error_msg = ""
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.ENDMARKER:
                    break
                toks.append(tok)
        except (tokenize.TokenError, IndentationError) as te:
            tok_error_msg = str(te).lower()
            if "string" in tok_error_msg:
                return None

        if toks and toks[-1].type == tokenize.ERRORTOKEN and toks[-1].string in ('"', "'", "`"):
            return None
        if toks and toks[-1].type == tokenize.COMMENT and toks[-1].end[0] == cur_line_no:
            return None

        # Isolate tokens on the active logical line (after last real NEWLINE/NL/semicolon).
        stmt_toks: List[tokenize.TokenInfo] = []
        for t in toks:
            if (t.type in (tokenize.NEWLINE, tokenize.NL) and t.string != "") or (t.type == tokenize.OP and t.string == ";"):
                stmt_toks = []
            elif t.type not in (tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.COMMENT, tokenize.NEWLINE, tokenize.NL):
                stmt_toks.append(t)

        if not stmt_toks or sig_index is None:
            return None
        ends_with_ws = bool(cur_line and cur_line[-1].isspace())

        # 1. Import clause guard via token stream
        if (
            len(stmt_toks) == 1
            and stmt_toks[0].type == tokenize.NAME
            and stmt_toks[0].string in ("from", "import")
            and ends_with_ws
        ) or (
            len(stmt_toks) == 2
            and stmt_toks[0].type == tokenize.NAME
            and stmt_toks[0].string in ("from", "import")
            and stmt_toks[1].type == tokenize.NAME
            and not ends_with_ws
        ):
            partial = stmt_toks[1].string if len(stmt_toks) == 2 else ""
            roots = set(getattr(sig_index, "allowed_import_roots", ()) or ())
            if allowed_modules is not None:
                mod_map = getattr(sig_index, "import_root_to_modules", None) or {}
                roots = {
                    r for r in roots
                    if r in getattr(sig_index, "core_stdlib_modules", ())
                    or bool((mod_map.get(r) or set()) & allowed_modules)
                }
            if roots:
                return ("import", tuple(sorted(roots)), partial)
            return None

        # 2. Typed receiver attribute guard (`<receiver>.<partial>`) via token stream
        recv_var: Optional[str] = None
        partial_attr = ""
        if (
            len(stmt_toks) >= 2
            and stmt_toks[-1].type == tokenize.OP
            and stmt_toks[-1].string == "."
            and stmt_toks[-2].type == tokenize.NAME
            and not ends_with_ws
            and not (len(stmt_toks) >= 3 and stmt_toks[-3].type == tokenize.OP and stmt_toks[-3].string == ".")
        ):
            recv_var = stmt_toks[-2].string
            partial_attr = ""
        elif (
            len(stmt_toks) >= 3
            and stmt_toks[-1].type == tokenize.NAME
            and stmt_toks[-2].type == tokenize.OP
            and stmt_toks[-2].string == "."
            and stmt_toks[-3].type == tokenize.NAME
            and not ends_with_ws
            and not (len(stmt_toks) >= 4 and stmt_toks[-4].type == tokenize.OP and stmt_toks[-4].string == ".")
        ):
            recv_var = stmt_toks[-3].string
            partial_attr = stmt_toks[-1].string

        if not recv_var:
            return None

        # Collect known variable -> carrier bindings & imported module aliases from initial_env + prior lines.
        var_carriers: Dict[str, str] = {}
        for k, v in (initial_env or {}).items():
            car = str(getattr(v, "carrier", v) or "").strip()
            if car:
                var_carriers[str(k)] = car

        live_mod_aliases: Dict[str, str] = {}

        def _is_inst_method_only(morph_obj: Any, sym: str) -> bool:
            tmpl = str(
                (morph_obj.get("code_template") if isinstance(morph_obj, dict) else getattr(morph_obj, "code_template", ""))
                or ""
            ).strip()
            raw_d = (morph_obj.get("domain") if isinstance(morph_obj, dict) else getattr(morph_obj, "domain", {})) or {}
            if not tmpl or not isinstance(raw_d, dict) or not sym:
                return False
            needle = f"}}.{sym}("
            pos = tmpl.find(needle)
            if pos == -1:
                return False
            lb = tmpl.rfind("{", 0, pos)
            if lb == -1:
                return False
            return tmpl[lb + 1 : pos].strip() in raw_d

        def _infer_call_codomain_carriers(call_node: ast.Call) -> Optional[Tuple[str, ...]]:
            sym_map = getattr(sig_index, "symbol_to_morphisms", None) or {}
            cands_m: List[Any] = []
            if isinstance(call_node.func, ast.Name):
                cands_m = list(sym_map.get(call_node.func.id) or ())
            elif isinstance(call_node.func, ast.Attribute):
                attr_s = call_node.func.attr
                raw_cands = list(sym_map.get(attr_s) or ())
                if not raw_cands:
                    return None
                if isinstance(call_node.func.value, ast.Name) and call_node.func.value.id in live_mod_aliases:
                    mod_full = live_mod_aliases[call_node.func.value.id].lower()
                    mod_root_c = mod_full.split(".", 1)[0]
                    mod_map_c = getattr(sig_index, "import_root_to_modules", None) or {}
                    scope_c = {str(m).strip().lower() for m in (mod_map_c.get(mod_root_c) or set())} | {mod_root_c}
                    filtered_m = [
                        m for m in raw_cands
                        if str(
                            (m.get("module") or m.get("module_name") if isinstance(m, dict) else getattr(m, "module", getattr(m, "module_name", "")))
                            or ""
                        ).strip().lower() in scope_c
                        and not _is_inst_method_only(m, attr_s)
                    ]
                    exact_mods = {mod_full, mod_root_c}
                    alias_mod_c = str((getattr(sig_index, "alias_to_module", None) or {}).get(call_node.func.value.id) or "").strip().lower()
                    if alias_mod_c:
                        exact_mods.add(alias_mod_c)
                    exact_m = [
                        m for m in filtered_m
                        if str(
                            (m.get("module") or m.get("module_name") if isinstance(m, dict) else getattr(m, "module", getattr(m, "module_name", "")))
                            or ""
                        ).strip().lower() in exact_mods
                    ]
                    cands_m = exact_m if exact_m else filtered_m
                else:
                    cands_m = raw_cands
            if not cands_m:
                return None
            # Single-carrier unanimous primary codomain or unanimous multi-output tuple
            multi_tuples: List[Tuple[str, ...]] = []
            prim_heads: List[str] = []
            for m in cands_m:
                raw_cod = (m.get("codomain") if isinstance(m, dict) else getattr(m, "codomain", {})) or {}
                if not isinstance(raw_cod, dict) or not raw_cod:
                    continue
                if len(raw_cod) >= 2:
                    tup_cars: List[str] = []
                    for cv in raw_cod.values():
                        cc = str((cv.get("carrier") if isinstance(cv, dict) else getattr(cv, "carrier", "")) or "").strip()
                        tup_cars.append(cc)
                    if all(cc and parse_carrier(cc).head.lower() not in TOP_CARRIERS for cc in tup_cars):
                        multi_tuples.append(tuple(tup_cars))
                p_k = (m.get("primary_codomain_slot") if isinstance(m, dict) else getattr(m, "primary_codomain_slot", None))
                p_slot = raw_cod.get(p_k) if (p_k and p_k in raw_cod) else next(iter(raw_cod.values()))
                p_car = str((p_slot.get("carrier") if isinstance(p_slot, dict) else getattr(p_slot, "carrier", "")) or "").strip()
                if p_car and parse_carrier(p_car).head.lower() not in TOP_CARRIERS:
                    prim_heads.append(p_car)
            if multi_tuples:
                distinct_multi = {tuple(parse_carrier(c).head.lower() for c in t) for t in multi_tuples}
                if len(distinct_multi) == 1:
                    return multi_tuples[0]
                call_kw_names = {kw.arg for kw in call_node.keywords if kw.arg}
                call_pos_n = len(call_node.args)
                scored_multi: List[Tuple[Tuple[int, int], Tuple[str, ...]]] = []
                for m in cands_m:
                    raw_cod_m = (m.get("codomain") if isinstance(m, dict) else getattr(m, "codomain", {})) or {}
                    if not isinstance(raw_cod_m, dict) or len(raw_cod_m) < 2:
                        continue
                    tup_m = tuple(
                        str((cv.get("carrier") if isinstance(cv, dict) else getattr(cv, "carrier", "")) or "").strip()
                        for cv in raw_cod_m.values()
                    )
                    if not all(cc and parse_carrier(cc).head.lower() not in TOP_CARRIERS for cc in tup_m):
                        continue
                    raw_dom_m = (m.get("domain") if isinstance(m, dict) else getattr(m, "domain", {})) or {}
                    if isinstance(raw_dom_m, dict):
                        req_keys_m = {
                            str(dk) for dk, dv in raw_dom_m.items()
                            if bool(dv.get("required", True) if isinstance(dv, dict) else getattr(dv, "required", True))
                            and (dv.get("default_value") if isinstance(dv, dict) else getattr(dv, "default_value", None)) is None
                        }
                        dom_keys_m = {str(dk) for dk in raw_dom_m.keys()}
                        unmatched_req_m = len(req_keys_m - call_kw_names - set(list(raw_dom_m.keys())[:call_pos_n]))
                        extra_kw_miss = len(call_kw_names - dom_keys_m)
                        scored_multi.append(((extra_kw_miss, unmatched_req_m), tup_m))
                if scored_multi:
                    best_sc_m = min(sc for sc, _ in scored_multi)
                    best_tups = [t for sc, t in scored_multi if sc == best_sc_m]
                    if len({tuple(parse_carrier(c).head.lower() for c in t) for t in best_tups}) == 1:
                        return best_tups[0]
            if prim_heads and len({parse_carrier(c).head.lower() for c in prim_heads}) == 1:
                return (prim_heads[0],)
            return None

        prior_src = "\n".join(lines[:-1])
        if prior_src.strip():
            try:
                p_tree = ast.parse(prior_src)
                for node in ast.walk(p_tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name:
                                bind = alias.asname or alias.name.split(".", 1)[0]
                                live_mod_aliases[bind] = alias.name
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        for alias in node.names:
                            if alias.name and alias.name != "*":
                                bind = alias.asname or alias.name
                                live_mod_aliases[bind] = f"{node.module}.{alias.name}"
                    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        try:
                            var_carriers[node.target.id] = ast.unparse(node.annotation)
                        except (ValueError, TypeError, AttributeError):
                            pass
                    elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                        tgt = node.targets[0]
                        if isinstance(tgt, ast.Name):
                            inf = _infer_ast_carrier(node.value)
                            if (not inf or inf in TOP_CARRIERS) and isinstance(node.value, ast.Call):
                                call_cars = _infer_call_codomain_carriers(node.value)
                                if call_cars and len(call_cars) == 1:
                                    inf = call_cars[0]
                            if inf and inf not in TOP_CARRIERS:
                                var_carriers[tgt.id] = inf
                        elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(node.value, ast.Call):
                            call_cars = _infer_call_codomain_carriers(node.value)
                            if call_cars and len(call_cars) == len(tgt.elts):
                                for el_node, el_car in zip(tgt.elts, call_cars):
                                    if isinstance(el_node, ast.Name) and el_car and parse_carrier(el_car).head.lower() not in TOP_CARRIERS:
                                        var_carriers[el_node.id] = el_car
            except SyntaxError:
                pass

        # Constrain non-stdlib loaded module alias accesses (e.g. `np.<attr>`).
        if recv_var not in var_carriers and recv_var in live_mod_aliases:
            mod_target = live_mod_aliases[recv_var]
            mod_root = mod_target.split(".", 1)[0].lower()
            allowed_roots = {str(r).strip().lower() for r in (getattr(sig_index, "allowed_import_roots", ()) or ())}
            stdlib_roots = {str(r).strip().lower() for r in (getattr(sig_index, "core_stdlib_modules", ()) or ())}
            mod_map = getattr(sig_index, "import_root_to_modules", None) or {}
            mapped_mods = {str(m).strip().lower() for m in (mod_map.get(mod_root) or set())}
            in_scope = mod_root in allowed_roots and mod_root not in stdlib_roots
            if in_scope and allowed_modules is not None:
                allowed_l = {str(m).strip().lower() for m in allowed_modules}
                in_scope = bool(mapped_mods & allowed_l) or (mod_root in allowed_l)
            if in_scope:
                mod_attrs: Set[str] = set()
                rt_mod_attrs = self._resolve_runtime_module_attrs(mod_target)
                if rt_mod_attrs:
                    mod_attrs.update(rt_mod_attrs)
                sym_to_morphs_m = getattr(sig_index, "symbol_to_morphisms", None) or {}
                scope_mods = mapped_mods | {mod_root}
                for sym_key, morph_list in sym_to_morphs_m.items():
                    attr_name = str(sym_key).rsplit(".", 1)[-1].strip()
                    if not attr_name or not attr_name.isidentifier() or attr_name.startswith("_"):
                        continue
                    for m in morph_list:
                        m_mod = str(
                            (m.get("module") or m.get("module_name") if isinstance(m, dict) else getattr(m, "module", getattr(m, "module_name", "")))
                            or ""
                        ).strip().lower()
                        tmpl = str((m.get("code_template") if isinstance(m, dict) else getattr(m, "code_template", "")) or "")
                        if (not m_mod or m_mod in scope_mods) and f".{attr_name}" in tmpl and not _is_inst_method_only(m, attr_name):
                            mod_attrs.add(attr_name)
                            break
                if mod_attrs:
                    return (f"mod:{mod_target}", tuple(sorted(mod_attrs)), partial_attr)
                return None

        recv_carrier = var_carriers.get(recv_var, "")
        if not recv_carrier:
            return None
        recv_head = parse_carrier(recv_carrier).head.strip().lower()
        if not recv_head or recv_head in TOP_CARRIERS:
            return None

        if recv_var.lower() in (getattr(sig_index, "alias_to_module", None) or {}):
            return None

        rt_mode, rt_attrs = self._resolve_runtime_carrier_attrs(recv_carrier, sig_index)
        if rt_mode == "open_dynamic":
            return None
        if rt_mode == "closed_runtime" and rt_attrs:
            return (f"attr:{recv_head}", tuple(sorted(rt_attrs)), partial_attr)

        allowed_attrs: Set[str] = set(
            getattr(self.backend, "pure_value_methods", None)
            or getattr(self.backend, "core_value_methods", None)
            or ()
        )
        core_vm = getattr(getattr(self.backend, "spec", None), "core_value_methods", None)
        if isinstance(core_vm, dict):
            for ck, methods in core_vm.items():
                ck_l = str(ck or "").strip().lower()
                if ck_l == recv_head or (
                    lattice is not None and hasattr(lattice, "is_subtype") and lattice.is_subtype(recv_carrier, ck_l)
                ):
                    allowed_attrs.update(str(x).strip() for x in (methods or ()) if str(x).strip())
        elif isinstance(core_vm, (list, tuple, set)):
            allowed_attrs.update(str(x).strip() for x in core_vm if str(x).strip())

        sym_to_morphs = getattr(sig_index, "symbol_to_morphisms", None) or {}
        for sym_key, morph_list in sym_to_morphs.items():
            attr_name = str(sym_key).rsplit(".", 1)[-1].strip()
            if not attr_name or not attr_name.isidentifier() or attr_name.startswith("_"):
                continue
            for m in morph_list:
                tmpl = str((m.get("code_template") if isinstance(m, dict) else getattr(m, "code_template", "")) or "")
                if f".{attr_name}" not in tmpl:
                    continue
                dom = (m.get("domain") if isinstance(m, dict) else getattr(m, "domain", None)) or {}
                for sv in dom.values():
                    sc = str((sv.get("carrier") if isinstance(sv, dict) else getattr(sv, "carrier", "")) or "").strip()
                    if not sc:
                        continue
                    sh = parse_carrier(sc).head.strip().lower()
                    if sh == recv_head or (
                        lattice is not None and hasattr(lattice, "is_subtype") and lattice.is_subtype(recv_carrier, sc)
                    ):
                        allowed_attrs.add(attr_name)
                        break

        if not allowed_attrs:
            return None
        return (f"attr:{recv_head}", tuple(sorted(allowed_attrs)), partial_attr)

    def extract_doctest_io_samples(
        self,
        prompt: str,
        function_name: Optional[str],
        function_params: Sequence[str],
    ) -> List[Tuple[Dict[str, Any], Any]]:
        """Extract concrete literal `(input_env, expected_output)` pairs from prompt doctests."""
        fn = str(function_name or "").strip()
        if not fn or not fn.isidentifier():
            return []
        params = [str(p).strip() for p in function_params if str(p or "").strip().isidentifier()]
        lines = str(prompt or "").splitlines()
        samples: List[Tuple[Dict[str, Any], Any]] = []
        idx = 0
        n_lines = len(lines)
        while idx < n_lines - 1 and len(samples) < 12:
            s = lines[idx].strip()
            if not s.startswith(">>> "):
                idx += 1
                continue
            expr_parts = [s[4:].strip()]
            j = idx + 1
            while j < n_lines and lines[j].strip().startswith("... "):
                expr_parts.append(lines[j].strip()[4:].strip())
                j += 1
            idx = j
            expr_s = " ".join(p for p in expr_parts if p).strip()
            if not expr_s or fn not in expr_s or j >= n_lines:
                continue
            try:
                tree = ast.parse(expr_s, mode="eval")
            except SyntaxError:
                continue
            body = tree.body
            if not (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == fn):
                continue
            env: Dict[str, Any] = {}
            ok_args = True
            for pos_i, arg_node in enumerate(body.args):
                if pos_i >= len(params):
                    ok_args = False
                    break
                try:
                    env[params[pos_i]] = ast.literal_eval(arg_node)
                except Exception:
                    ok_args = False
                    break
            if not ok_args:
                continue
            for kw in body.keywords:
                if not kw.arg or not kw.arg.isidentifier():
                    ok_args = False
                    break
                try:
                    env[kw.arg] = ast.literal_eval(kw.value)
                except Exception:
                    ok_args = False
                    break
            if not ok_args:
                continue
            nxt = lines[j].strip()
            if not nxt or nxt.startswith((">>>", "...", "Traceback")) or "..." in nxt:
                continue
            try:
                exp_val = ast.literal_eval(nxt)
            except Exception:
                continue
            if isinstance(exp_val, (int, float, bool, str, tuple, list, dict, type(None))):
                samples.append((env, exp_val))
                idx = j + 1
        return samples

    def compile_contract_assertions(
        self,
        contract: Any,
        *,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        result_var: str = "_strata_res",
        target_var: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Compile a `FormalContractSpec` into safe Python `(pre_snippet, post_snippet)` assertions."""
        del function_name
        if contract is None or (hasattr(contract, "is_empty") and contract.is_empty()):
            return "", ""

        params_list = [str(p).strip() for p in function_params if str(p or "").strip().isidentifier()]
        eff_res_var = str(result_var or target_var or "_strata_res").strip()
        if not eff_res_var.isidentifier():
            eff_res_var = "_strata_res"

        allowed_names: Set[str] = set(params_list)
        allowed_names.add("result")
        allowed_names.add(eff_res_var)
        if target_var and str(target_var).strip().isidentifier():
            allowed_names.add(str(target_var).strip())

        safe_funcs: Set[str] = set(getattr(self.backend, "pure_safe_builtins", None) or ()) | {"isinstance"}
        safe_types: Set[str] = set(getattr(self.backend, "core_carrier_names", None) or ())
        safe_nodes = (
            ast.Expression, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
            ast.Is, ast.IsNot, ast.In, ast.NotIn,
            ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
            ast.UnaryOp, ast.UAdd, ast.USub, ast.Not,
            ast.BoolOp, ast.And, ast.Or,
            ast.Constant, ast.Name, ast.Load, ast.Subscript, ast.Slice,
            ast.Tuple, ast.List, ast.Call,
        )

        class _ResultRewriter(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id == "result":
                    return ast.copy_location(ast.Name(id=eff_res_var, ctx=node.ctx), node)
                return node

        pre_lines: List[str] = []
        post_lines: List[str] = []

        # Frame assertions for inputs declared unmodified.
        unmod = list(contract.unmodified_vars()) if hasattr(contract, "unmodified_vars") else []
        unmod = [v for v in unmod if v in allowed_names and v not in ("result", eff_res_var)]
        if unmod:
            pre_lines.append("import copy as _strata_copy")
            pre_lines.extend(_PYTHON_STRUCTURAL_EQ_HELPER)
            for vn in unmod:
                snap = f"_strata_snap_{vn}"
                pre_lines.append(f"{snap} = _strata_copy.deepcopy({vn})")
                post_lines.append(
                    f"assert _strata_eq({vn}, {snap}), 'Contract frame violation: input {vn} was mutated in place'"
                )

        # Postcondition assertions.
        rewriter = _ResultRewriter()
        for clause in (getattr(contract, "postconditions", None) or ()):
            raw_expr = str(getattr(clause, "expr", "") or "").strip()
            if not raw_expr:
                continue
            try:
                tree = ast.parse(raw_expr, mode="eval")
            except SyntaxError:
                continue
            valid = True
            for nd in ast.walk(tree):
                if not isinstance(nd, safe_nodes):
                    valid = False
                    break
                if isinstance(nd, ast.Call):
                    if not isinstance(nd.func, ast.Name) or nd.func.id not in safe_funcs:
                        valid = False
                        break
                    if nd.keywords:
                        valid = False
                        break
                elif isinstance(nd, ast.Name):
                    if nd.id.startswith("_") and nd.id != eff_res_var:
                        valid = False
                        break
                    if nd.id not in allowed_names and nd.id not in safe_funcs and nd.id not in safe_types:
                        valid = False
                        break
            if not valid:
                continue
            rewritten = ast.fix_missing_locations(rewriter.visit(tree))
            try:
                compiled_expr = ast.unparse(rewritten)
            except Exception:
                continue
            msg = f"Contract postcondition failed: {raw_expr}"
            post_lines.append(f"assert ({compiled_expr}), {msg!r}")

        return "\n".join(pre_lines), "\n".join(post_lines)

    def wrap_witness_with_contract(
        self,
        witness_spec: Optional[Tuple[str, str]],
        contract: Any,
        *,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        target_var: Optional[str] = None,
        doctest_io_samples: Sequence[Tuple[Dict[str, Any], Any]] = (),
    ) -> Optional[Tuple[str, str]]:
        """Attach compiled Python Hoare frame and postcondition assertions to `witness_spec`."""
        if contract is None or (hasattr(contract, "is_empty") and contract.is_empty()):
            return witness_spec
        if witness_spec is None:
            return None
        setup_prefix, witness_assertions = witness_spec
        fn = str(function_name or "").strip()
        params_list = [str(p).strip() for p in function_params if str(p or "").strip().isidentifier()]
        if not fn:
            eff_res = str(target_var or "_strata_res").strip()
            pre_s, post_s = self.compile_contract_assertions(
                contract,
                function_name=None,
                function_params=params_list,
                result_var=eff_res,
                target_var=target_var,
            )
            if not pre_s and not post_s:
                return witness_spec
            new_setup = "\n".join(p for p in (setup_prefix, pre_s) if p and p.strip())
            new_post = "\n".join(p for p in (witness_assertions, post_s) if p and p.strip())
            return new_setup, new_post

        pre_s, post_s = self.compile_contract_assertions(
            contract,
            function_name=fn,
            function_params=params_list,
            result_var="_strata_res",
            target_var=None,
        )
        if not pre_s and not post_s:
            return witness_spec
        if not doctest_io_samples:
            return witness_spec

        extra_blocks: List[str] = []
        for s_idx, (inp_env, _exp_out) in enumerate(doctest_io_samples):
            if not isinstance(inp_env, dict):
                continue
            bind_lines: List[str] = []
            arg_assigns: List[str] = []
            for p_name in params_list:
                if p_name in inp_env:
                    bind_lines.append(f"{p_name} = {inp_env[p_name]!r}")
                    arg_assigns.append(f"{p_name}={p_name}")
            if not arg_assigns and params_list:
                continue
            if pre_s:
                bind_lines.extend(pre_s.splitlines())
            bind_lines.append(f"_strata_res = {fn}({', '.join(arg_assigns)})")
            if post_s:
                bind_lines.extend(post_s.splitlines())
            extra_blocks.append("\n".join(bind_lines))

        if not extra_blocks:
            return witness_spec
        new_post = "\n\n".join(p for p in (witness_assertions, *extra_blocks) if p and p.strip())
        return setup_prefix, new_post

    def compile_metamorphic_probe(
        self,
        oracle: Any,
        *,
        function_name: str,
        function_params: Sequence[str],
        seed_inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Compile a `BehavioralOracleSpec` into a self-contained Python probe script."""
        fn = str(function_name or "").strip()
        if not fn or not fn.isidentifier() or oracle is None:
            return None
        rels = list(getattr(oracle, "relations", None) or ())
        bnds = list(getattr(oracle, "boundaries", None) or ())
        if not rels and not bnds:
            return None
        params_list = [str(p).strip() for p in function_params if str(p or "").strip().isidentifier()]
        seeds = dict(seed_inputs or {})
        rel_payload = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in rels]
        bnd_payload = [b.to_dict() if hasattr(b, "to_dict") else dict(b) for b in bnds]

        try:
            from ..type_system import RefinementAlgebra
        except (ImportError, ValueError):
            from type_system import RefinementAlgebra
        _seq_synth = synthesize_value_from_refinement(
            "list[float]",
            RefinementAlgebra(len_min=3),
        )
        if isinstance(_seq_synth, (list, tuple)) and len(_seq_synth) >= 3:
            default_seq_seed = [float(v) + float(idx) for idx, v in enumerate(_seq_synth)]
        else:
            default_seq_seed = [float(idx + 1) for idx in range(3)]
        _sc_synth = synthesize_value_from_refinement("float", RefinementAlgebra(lo=2.0))
        default_scalar_seed = float(_sc_synth) if isinstance(_sc_synth, (int, float)) else 2.0
        lines = [
            "import copy as _m_copy",
            "import json as _m_json",
            "import math as _m_math",
            f"_m_params = {params_list!r}",
            f"_m_seeds = {seeds!r}",
            f"_m_rels = {rel_payload!r}",
            f"_m_bnds = {bnd_payload!r}",
            f"_m_seq_seed = {default_seq_seed!r}",
            f"_m_scalar_seed = {default_scalar_seed!r}",
            "def _m_is_num(_v):",
            "    return isinstance(_v, (int, float)) and not isinstance(_v, bool) and _m_math.isfinite(float(_v))",
            *_PYTHON_STRUCTURAL_EQ_HELPER,
            "_m_eq = _strata_eq",
            "def _m_scale(_v, _k):",
            "    if _m_is_num(_v):",
            "        return float(_v) * float(_k)",
            "    if isinstance(_v, list) and all(_m_is_num(_x) for _x in _v):",
            "        return [float(_x) * float(_k) for _x in _v]",
            "    if isinstance(_v, tuple) and all(_m_is_num(_x) for _x in _v):",
            "        return tuple(float(_x) * float(_k) for _x in _v)",
            "    if hasattr(_v, 'tolist'):",
            "        try:",
            "            return _v * float(_k)",
            "        except Exception:",
            "            return None",
            "    return None",
            "def _m_shift(_v, _d):",
            "    if _m_is_num(_v):",
            "        return float(_v) + float(_d)",
            "    if isinstance(_v, list) and all(_m_is_num(_x) for _x in _v):",
            "        return [float(_x) + float(_d) for _x in _v]",
            "    if isinstance(_v, tuple) and all(_m_is_num(_x) for _x in _v):",
            "        return tuple(float(_x) + float(_d) for _x in _v)",
            "    if hasattr(_v, 'tolist'):",
            "        try:",
            "            return _v + float(_d)",
            "        except Exception:",
            "            return None",
            "    return None",
            "def _m_perm(_v):",
            "    if isinstance(_v, list) and len(_v) >= 2:",
            "        return list(reversed(_v))",
            "    if isinstance(_v, tuple) and len(_v) >= 2:",
            "        return tuple(reversed(_v))",
            "    return None",
            "def _m_default_args(_rel_kind):",
            "    _base = {}",
            "    for _p in _m_params:",
            "        if _p in _m_seeds:",
            "            _base[_p] = _m_copy.deepcopy(_m_seeds[_p])",
            "        elif _rel_kind == 'permutation_invariance':",
            "            _base[_p] = list(_m_seq_seed)",
            "        else:",
            "            _base[_p] = _m_scalar_seed",
            "    return _base",
            "def _m_call(_env):",
            f"    return {fn}(**{{_k: _m_copy.deepcopy(_v) for _k, _v in _env.items() if _k in _m_params}})",
            "_m_hard_fails = []",
            "_m_bnd_fails = []",
            "_m_soft_p = 0",
            "_m_soft_t = 0",
            "_m_ce = None",
            "for _r in _m_rels:",
            "    _kind = _r.get('kind', '')",
            "    _pname = _r.get('param_name', '') or (_m_params[0] if _m_params else '')",
            "    _hard = bool(_r.get('hard', False))",
            "    _sf = float(_r.get('scale_factor', 2.0))",
            "    _sd = float(_r.get('shift_delta', 1.0))",
            "    _deg = float(_r.get('degree', 1.0))",
            "    _ok = None",
            "    _msg = ''",
            "    try:",
            "        _e1 = _m_default_args(_kind)",
            "        if _pname not in _e1:",
            "            continue",
            "        _x1 = _e1[_pname]",
            "        if _kind in ('scaling_invariance', 'homogeneity'):",
            "            _x2 = _m_scale(_x1, _sf)",
            "            if _x2 is None and isinstance(_x1, (int, float)):",
            "                continue",
            "            if _x2 is None:",
            "                _e1[_pname] = list(_m_seq_seed)",
            "                _x1 = _e1[_pname]",
            "                _x2 = _m_scale(_x1, _sf)",
            "            _y1 = _m_call(_e1)",
            "            _e2 = _m_copy.deepcopy(_e1)",
            "            _e2[_pname] = _x2",
            "            _y2 = _m_call(_e2)",
            "            _exp = _y1 if _kind == 'scaling_invariance' else _m_scale(_y1, _sf ** _deg)",
            "            if _exp is None:",
            "                continue",
            "            _ok = _m_eq(_y2, _exp)",
            "            if not _ok:",
            "                _msg = f'{_kind}({_pname}): f({_x1!r})={_y1!r}, f({_x2!r})={_y2!r} (expected {_exp!r})'",
            "        elif _kind == 'permutation_invariance':",
            "            _x2 = _m_perm(_x1)",
            "            if _x2 is None:",
            "                _e1[_pname] = list(_m_seq_seed)",
            "                _x1 = _e1[_pname]",
            "                _x2 = _m_perm(_x1)",
            "            _y1 = _m_call(_e1)",
            "            _e2 = _m_copy.deepcopy(_e1)",
            "            _e2[_pname] = _x2",
            "            _y2 = _m_call(_e2)",
            "            _ok = _m_eq(_y1, _y2)",
            "            if not _ok:",
            "                _msg = f'permutation_invariance({_pname}): f({_x1!r})={_y1!r} != f({_x2!r})={_y2!r}'",
            "        elif _kind == 'shift_invariance':",
            "            _x2 = _m_shift(_x1, _sd)",
            "            if _x2 is None:",
            "                _e1[_pname] = list(_m_seq_seed)",
            "                _x1 = _e1[_pname]",
            "                _x2 = _m_shift(_x1, _sd)",
            "            _y1 = _m_call(_e1)",
            "            _e2 = _m_copy.deepcopy(_e1)",
            "            _e2[_pname] = _x2",
            "            _y2 = _m_call(_e2)",
            "            _ok = _m_eq(_y1, _y2)",
            "            if not _ok:",
            "                _msg = f'shift_invariance({_pname}): f({_x1!r})={_y1!r} != f({_x2!r})={_y2!r}'",
            "        elif _kind == 'monotonicity':",
            "            _x2 = _m_shift(_x1, abs(_sd) if _sd != 0 else 1.0)",
            "            if _x2 is None:",
            "                continue",
            "            _y1 = _m_call(_e1)",
            "            _e2 = _m_copy.deepcopy(_e1)",
            "            _e2[_pname] = _x2",
            "            _y2 = _m_call(_e2)",
            "            if _m_is_num(_y1) and _m_is_num(_y2):",
            "                _ok = float(_y2) >= float(_y1) - 1e-6",
            "                if not _ok:",
            "                    _msg = f'monotonicity({_pname}): f({_x1!r})={_y1!r} > f({_x2!r})={_y2!r}'",
            "        elif _kind == 'idempotence':",
            "            _y1 = _m_call(_e1)",
            "            _e2 = _m_copy.deepcopy(_e1)",
            "            _e2[_pname] = _y1",
            "            _y2 = _m_call(_e2)",
            "            _ok = _m_eq(_y1, _y2)",
            "            if not _ok:",
            "                _msg = f'idempotence({_pname}): f(f({_x1!r}))={_y2!r} != f({_x1!r})={_y1!r}'",
            "    except Exception as _exc:",
            "        _ok = None",
            "    if _ok is None:",
            "        continue",
            "    if _hard:",
            "        if not _ok:",
            "            _m_hard_fails.append(_msg or _kind)",
            "            if _m_ce is None:",
            "                _m_ce = _msg or _kind",
            "    else:",
            "        _m_soft_t += 1",
            "        if _ok:",
            "            _m_soft_p += 1",
            "for _b in _m_bnds:",
            "    _binp = _b.get('inputs') or {}",
            "    _bprop = str(_b.get('expected_property') or 'no_crash').strip()",
            "    try:",
            "        _bout = _m_call(_binp)",
            "        if _bprop == 'non_null' and _bout is None:",
            "            _m_bnd_fails.append(f'boundary({_binp!r}): returned None')",
            "    except Exception as _bexc:",
            "        _m_bnd_fails.append(f'boundary({_binp!r}): raised {type(_bexc).__name__}: {_bexc}')",
            "print('__STRATA_ORACLE_JSON__:' + _m_json.dumps({",
            "    'passed_hard': len(_m_hard_fails) == 0,",
            "    'hard_failures': _m_hard_fails,",
            "    'soft_passed': _m_soft_p,",
            "    'soft_total': _m_soft_t,",
            "    'boundary_failures': _m_bnd_fails,",
            "    'counterexample': _m_ce,",
            "}))",
        ]
        return "\n".join(lines) + "\n"

    def introspect_symbols(
        self,
        targets: Sequence[Any] = (),
        *,
        context_code: str = "",
    ) -> List[Any]:
        """Introspect live Python callables/modules and optional `context_code` function defs."""
        try:
            from ..micro_universe import IntrospectedSymbol
            from .python.introspector import (
                _carrier_from_annotation,
                _extract_signature_params_fallback,
                _first_docstring_sentence,
            )
        except (ImportError, ValueError):
            from micro_universe import IntrospectedSymbol
            from drivers.python.introspector import (
                _carrier_from_annotation,
                _extract_signature_params_fallback,
                _first_docstring_sentence,
            )

        out: List[IntrospectedSymbol] = []
        seen_qnames: Set[str] = set()

        # 1. Source snippet top-level function definitions
        src = str(context_code or "").strip()
        if src:
            try:
                tree = ast.parse(src)
            except SyntaxError:
                tree = None
            if tree is not None:
                for node in tree.body:
                    if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                        continue
                    fn_name = node.name
                    if fn_name in seen_qnames:
                        continue
                    seen_qnames.add(fn_name)
                    args_list = list(node.args.args)
                    n_defs = len(node.args.defaults)
                    def_offset = len(args_list) - n_defs
                    params: List[Tuple[str, bool, Any, Optional[str]]] = []
                    call_parts: List[str] = []
                    for i, arg_n in enumerate(args_list):
                        pname = arg_n.arg
                        ann_hint: Optional[str] = None
                        if arg_n.annotation is not None:
                            try:
                                ann_hint = _carrier_from_annotation(ast.unparse(arg_n.annotation))
                            except Exception:
                                ann_hint = None
                        if i >= def_offset:
                            def_node = node.args.defaults[i - def_offset]
                            try:
                                dval = ast.literal_eval(def_node)
                            except Exception:
                                dval = None
                            params.append((pname, False, dval, ann_hint))
                        else:
                            params.append((pname, True, None, ann_hint))
                        call_parts.append(f"{pname}={{{pname}}}")
                    ret_hint: Optional[str] = None
                    if node.returns is not None:
                        try:
                            ret_hint = _carrier_from_annotation(ast.unparse(node.returns))
                        except Exception:
                            ret_hint = None
                    doc_s = ast.get_docstring(node) or f"Invoke {fn_name}."
                    first_doc = doc_s.strip().splitlines()[0].strip() if doc_s.strip() else f"Invoke {fn_name}."
                    tmpl = f"{{output_var}} = {fn_name}({', '.join(call_parts)})"
                    out.append(
                        IntrospectedSymbol(
                            symbol_name=fn_name,
                            module_name="__local__",
                            qualified_name=fn_name,
                            params=tuple(params),
                            return_carrier_hint=ret_hint,
                            docstring=first_doc,
                            code_template=tmpl,
                        )
                    )

        # 2. Live Python callables or modules
        for tgt in targets or ():
            if callable(tgt):
                fn_name = str(getattr(tgt, "__name__", "") or "").strip()
                if not fn_name or not fn_name.isidentifier() or fn_name.startswith("_"):
                    continue
                mod_name = str(getattr(tgt, "__module__", "") or "__local__").strip()
                qname = fn_name if mod_name in ("__main__", "__local__", "") else f"{mod_name}.{fn_name}"
                if qname in seen_qnames:
                    continue
                seen_qnames.add(qname)
                params_raw, is_cb = _extract_signature_params_fallback(tgt)
                if not is_cb:
                    continue
                doc_s = _first_docstring_sentence(tgt, f"Invoke {qname}.")
                call_parts = [f"{pn}={{{pn}}}" for pn, _req, _dv, _ch in params_raw]
                tmpl = f"{{output_var}} = {qname}({', '.join(call_parts)})"
                out.append(
                    IntrospectedSymbol(
                        symbol_name=fn_name,
                        module_name=mod_name if mod_name not in ("__main__", "") else "__local__",
                        qualified_name=qname,
                        params=tuple(params_raw),
                        return_carrier_hint=None,
                        docstring=doc_s,
                        code_template=tmpl,
                    )
                )
        return out

    def run_contract_probe(
        self,
        symbol: Any,
        proposed: Any,
        *,
        lattice: Any = None,
        context_code: str = "",
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> Any:
        """Execute a bounded confined contract probe verifying return carrier and purity."""
        del proposed
        try:
            from ..micro_universe import ContractProbeResult, parse_probe_marker_text
        except (ImportError, ValueError):
            from micro_universe import ContractProbeResult, parse_probe_marker_text

        fn_name = str(getattr(symbol, "symbol_name", "") or "").strip()
        mod_name = str(getattr(symbol, "module_name", "") or "__local__").strip()
        params = list(getattr(symbol, "params", None) or ())
        if not fn_name or not fn_name.isidentifier():
            return ContractProbeResult(verified=False, raised_error="invalid_symbol_name")

        setup_parts: List[str] = []
        call_target = fn_name
        if context_code and str(context_code).strip():
            setup_parts.append(str(context_code).strip())
        elif mod_name and mod_name != "__local__":
            setup_parts.append(f"import {mod_name}")
            call_target = f"{mod_name}.{fn_name}"
        else:
            return ContractProbeResult(verified=False, raised_error="missing_context_code")

        # Build deterministic probe profiles via single-source refinement synthesizer
        req_params = [(pn, ch) for pn, is_req, _dv, ch in params if is_req]
        seq_profile: Dict[str, Any] = {}
        scalar_profile: Dict[str, Any] = {}
        for pn, ch in req_params:
            ch_s = str(ch or "").strip()
            ch_l = ch_s.lower()
            if ch_l and ch_l not in TOP_CARRIERS:
                synth_v = synthesize_value_from_refinement(ch_s, None, lattice=lattice)
                if synth_v is None:
                    synth_v = synthesize_value_from_refinement("int", None, lattice=lattice)
                seq_profile[pn] = synth_v
                scalar_profile[pn] = synth_v
            else:
                seq_profile[pn] = synthesize_value_from_refinement("list", None, lattice=lattice)
                scalar_profile[pn] = synthesize_value_from_refinement("int", None, lattice=lattice)
        profiles = [scalar_profile] if scalar_profile == seq_profile else [seq_profile, scalar_profile]

        probe_lines = setup_parts + [
            "import copy as _p_copy",
            "import json as _p_json",
            f"_p_profiles = {profiles!r}",
            *_PYTHON_STRUCTURAL_EQ_HELPER,
            "_p_eq = _strata_eq",
            "_p_ok = False",
            "_p_ret_type = None",
            "_p_mutated = []",
            "_p_err = None",
            "_p_n = 0",
            "for _prof in _p_profiles:",
            "    _p_n += 1",
            "    _args = _p_copy.deepcopy(_prof)",
            "    _snaps = _p_copy.deepcopy(_prof)",
            "    try:",
            f"        _ret = {call_target}(**_args)",
            "        _p_ok = True",
            "        _p_ret_type = type(_ret).__name__.lower()",
            "        _p_mutated = sorted(_k for _k in _args if not _p_eq(_args[_k], _snaps[_k]))",
            "        _p_err = None",
            "        break",
            "    except Exception as _exc:",
            "        _p_err = f'{type(_exc).__name__}: {_exc}'",
            "print('__STRATA_PROBE_JSON__:' + _p_json.dumps({",
            "    'verified': _p_ok,",
            "    'observed_return_carrier': _p_ret_type,",
            "    'mutated_inputs': _p_mutated,",
            "    'raised_error': _p_err,",
            "    'probe_samples': _p_n,",
            "}))",
        ]
        full_src = "\n".join(probe_lines) + "\n"
        try:
            res = self.execute_confined(
                full_src,
                sandbox_exec_fn=sandbox_exec_fn,
                timeout=3.0,
                input_assets=[],
                egress_paths=[],
                runtime_setups=[],
            )
        except Exception as exc:
            return ContractProbeResult(verified=False, raised_error=str(exc))

        if isinstance(res, dict):
            blob = "\n".join(
                str(res.get(k) or "") for k in ("stdout", "stderr", "error") if res.get(k)
            )
            parsed = parse_probe_marker_text(blob)
            if parsed is not None:
                return parsed
            return ContractProbeResult(
                verified=False,
                raised_error=str(res.get("error") or "missing_probe_marker"),
            )
        return ContractProbeResult(verified=False, raised_error="invalid_probe_result")


__all__ = ["PythonLanguageDriver"]
