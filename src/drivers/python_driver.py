"""
src/drivers/python_driver.py — Python LanguageDriver Adapter.

Isolates Python `ast` parsing, `compile(..., "exec")`, Python doctest/witness harness
generation, `BidirectionalElaborator`, and `GEVRSandbox` strictly behind `LanguageDriver`
so STRATA's core planning & type engine remains target-language-agnostic.
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from ..telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.python_driver")

import ast
import builtins
import importlib
import io
import re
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
    from ..schema import TOP_CARRIERS, VOID_CARRIERS, get_attr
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
    from schema import TOP_CARRIERS, VOID_CARRIERS, get_attr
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

    def validate_witness_setup(self, setup_code: str) -> Tuple[bool, str]:
        """
        AST-check witness setup code for undefined global symbols (e.g. missing `Image`
        imports) and syntax errors before attempting sandbox execution.
        """
        src = str(setup_code or "").strip()
        if not src:
            return True, ""
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

        import builtins as _builtins

        defined: Set[str] = set(dir(_builtins))
        # Collect module-level definitions, imports, function/class defs, and targets.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = alias.asname or alias.name.split(".", 1)[0]
                    if nm:
                        defined.add(nm)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        # Cannot statically resolve wildcard imports; treat as ok.
                        return True, ""
                    nm = alias.asname or alias.name
                    if nm:
                        defined.add(nm)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                        defined.add(arg.arg)
                    if node.args.vararg:
                        defined.add(node.args.vararg.arg)
                    if node.args.kwarg:
                        defined.add(node.args.kwarg.arg)
            elif isinstance(node, ast.Lambda):
                for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                    defined.add(arg.arg)
                if node.args.vararg:
                    defined.add(node.args.vararg.arg)
                if node.args.kwarg:
                    defined.add(node.args.kwarg.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
            elif isinstance(node, (ast.comprehension,)):
                for tgt in ast.walk(node.target):
                    if isinstance(tgt, ast.Name):
                        defined.add(tgt.id)

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in defined:
                    return False, f"Undefined name '{node.id}' in witness setup"
        return True, ""

    def validate_security(
        self,
        code: str,
        *,
        allowed_modules: Optional[Set[str]] = None,
        allowed_capabilities: Optional[Set[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        src = str(code or "").strip()
        if not src:
            return False, "Empty Python code"
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"
        try:
            from .python.security_policy import SecurityPolicy, SecurityViolationError
        except (ImportError, ValueError):
            from drivers.python.security_policy import SecurityPolicy, SecurityViolationError
        policy = SecurityPolicy(
            allowed_capabilities=allowed_capabilities,
            allowed_modules=allowed_modules,
        )
        try:
            policy.validate_ast(tree)
            return True, None
        except SecurityViolationError as exc:
            return False, str(exc)

    def verify_code_matches_derivation(
        self,
        code: str,
        derivation_steps: Sequence[Any],
        morphism_by_id: Dict[str, Any],
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        src = str(code or "").strip()
        if not src or not derivation_steps:
            return False, "Empty code or derivation"
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

        def _collect_steps(seq: Sequence[Any]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for st in seq:
                if not isinstance(st, dict):
                    continue
                out.append(st)
                for key in ("body_steps", "else_steps"):
                    sub = st.get(key)
                    if isinstance(sub, list) and sub:
                        out.extend(_collect_steps(sub))
            return out

        flat_steps = _collect_steps(derivation_steps)
        allowed_dep_roots: Set[str] = set()
        allowed_call_names: Set[str] = set(self.backend.pure_safe_builtins) | {"print", "len", "range", "list", "dict", "set", "tuple", "int", "float", "str", "bool", "enumerate", "zip", "sorted", "reversed", "min", "max", "sum", "abs", "round", "isinstance", "any", "all"}
        if allowed_modules:
            for m in allowed_modules:
                ms = str(m or "").split(".", 1)[0].strip()
                if ms:
                    allowed_dep_roots.add(ms)

        def _parse_template_call_names(tpl_src: str) -> Set[str]:
            names: Set[str] = set()
            if not tpl_src.strip():
                return names
            import re as _re_tpl
            masked = _re_tpl.sub(r"\{[A-Za-z_][A-Za-z0-9_]*\}", "_ph", tpl_src)
            try:
                t_ast = ast.parse(masked)
            except SyntaxError:
                return names
            for n_t in ast.walk(t_ast):
                if isinstance(n_t, ast.Call):
                    f_t = n_t.func
                    if isinstance(f_t, ast.Name):
                        names.add(f_t.id)
                    elif isinstance(f_t, ast.Attribute):
                        names.add(f_t.attr)
            return names

        declared_calls = 0
        for st in flat_steps:
            if st.get("kind", "call") != "call":
                continue
            mid = str(st.get("morphism_id") or "")
            if not mid or mid == "CORE_EXPR":
                continue
            declared_calls += 1
            morph = morphism_by_id.get(mid)
            if morph is None:
                return False, f"UNKNOWN_MORPHISM_ID:{mid}"
            mod_nm = str(get_attr(morph, "module_name", "") or "").strip()
            if mod_nm:
                allowed_dep_roots.add(mod_nm.split(".", 1)[0])
            for dep in (get_attr(morph, "dependencies", None) or ()):
                dep_s = str(dep or "").strip()
                if dep_s.startswith("import "):
                    for part in dep_s[7:].split(","):
                        nm = part.strip().split(" as ", 1)[0].strip().split(".", 1)[0]
                        if nm:
                            allowed_dep_roots.add(nm)
                elif dep_s.startswith("from "):
                    mod_p = dep_s[5:].split(" import ", 1)[0].strip().split(".", 1)[0]
                    if mod_p:
                        allowed_dep_roots.add(mod_p)
                elif dep_s:
                    nm = dep_s.split(" as ", 1)[0].strip().split(".", 1)[0]
                    if nm:
                        allowed_dep_roots.add(nm)
            tpl_s = str(get_attr(morph, "code_template", "") or "")
            for node_t in _parse_template_call_names(tpl_s):
                allowed_call_names.add(node_t)

        # Verify every import in `code` comes from declared step dependencies or allowed_modules
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    root = al.name.split(".", 1)[0]
                    if allowed_dep_roots and root not in allowed_dep_roots:
                        return False, f"UNCERTIFIED_IMPORT:{al.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".", 1)[0]
                    if allowed_dep_roots and root not in allowed_dep_roots:
                        return False, f"UNCERTIFIED_IMPORT:{node.module}"
            elif isinstance(node, ast.Call):
                fn = node.func
                call_nm = None
                if isinstance(fn, ast.Name):
                    call_nm = fn.id
                elif isinstance(fn, ast.Attribute):
                    call_nm = fn.attr
                if call_nm and declared_calls > 0 and allowed_call_names and call_nm not in allowed_call_names:
                    # Allow calling local defs or lambda-bound variables declared inside code itself
                    local_defs = {
                        nd.name for nd in ast.walk(tree) if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    }
                    for nd_a in ast.walk(tree):
                        if isinstance(nd_a, ast.Assign) and isinstance(nd_a.value, ast.Lambda):
                            for tgt_a in nd_a.targets:
                                if isinstance(tgt_a, ast.Name):
                                    local_defs.add(tgt_a.id)
                    if call_nm not in local_defs:
                        return False, f"UNCERTIFIED_CALL:{call_nm}"
        return True, None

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

    @property
    def null_literal(self) -> str:
        if self.spec is not None and getattr(self.spec, "null_literal", None) is not None:
            return str(self.spec.null_literal)
        return "None"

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
            or (isinstance(w_res, dict) and bool(w_res.get("confinement", False)))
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

    def synthesize_interior_sample_call(
        self,
        *,
        function_name: str,
        function_params: Sequence[str] = (),
        initial_env: Optional[Dict[str, Any]] = None,
        prompt: str = "",
        spec_anchors: Any = None,
        function_defaults: Optional[Dict[str, Any]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Synthesize a valid non-degenerate interior `(setup, call_expr)` for spec anchors & determinism checks."""
        fn = str(function_name or "").strip()
        params = [str(p).strip() for p in (function_params or ()) if str(p).strip()]
        if not fn or not fn.isidentifier():
            return None
        if not params:
            return ("", f"{fn}()")
        try:
            from ..pipeline.spec_witnesses import extract_param_carriers_from_spec
        except (ImportError, ValueError):
            from pipeline.spec_witnesses import extract_param_carriers_from_spec

        env_map = dict(initial_env or {})
        spec_cars = extract_param_carriers_from_spec(prompt, params) if prompt else {}
        defaults_map = dict(function_defaults or {})
        q_cols = list(getattr(spec_anchors, "quoted_columns", ()) or ()) if spec_anchors is not None else []
        setup_lines: List[str] = []
        call_args: List[str] = []
        need_tmp = False
        import_aliases: Dict[str, str] = {}

        def _extract_starter_import_map(src_text: str) -> Dict[str, str]:
            """Map imported alias -> real module name strictly from fenced blocks inside `src_text`."""
            mapping: Dict[str, str] = {}
            pos = 0
            while True:
                i = src_text.find("```", pos)
                if i == -1:
                    break
                nl = src_text.find("\n", i + 3)
                if nl == -1:
                    break
                j = src_text.find("```", nl + 1)
                if j == -1:
                    break
                blk = src_text[nl + 1 : j].strip()
                pos = j + 3
                if not blk:
                    continue
                try:
                    tree = ast.parse(blk)
                except SyntaxError:
                    try:
                        tree = ast.parse(blk + "\n    pass\n")
                    except SyntaxError:
                        continue
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for al in node.names:
                            top_mod = al.name.split(".", 1)[0].strip()
                            bind = (al.asname or top_mod).strip()
                            if bind and top_mod.isidentifier():
                                mapping[bind] = al.name
            return mapping

        starter_mod_map = _extract_starter_import_map(prompt) if prompt else {}

        def _resolve_carrier_module(car_name: str, env_sig: Any) -> Optional[str]:
            raw_c = str(getattr(env_sig, "carrier", env_sig) or "").strip()
            if "." in raw_c:
                pref = raw_c.split(".", 1)[0].strip()
                if pref.isidentifier():
                    return starter_mod_map.get(pref, pref)
            if prompt:
                m_qual = re.search(
                    rf"\b([A-Za-z_][A-Za-z0-9_]*)\.{re.escape(car_name)}\b",
                    prompt,
                    re.IGNORECASE,
                )
                if m_qual and m_qual.group(1).isidentifier():
                    pref = m_qual.group(1)
                    return starter_mod_map.get(pref, pref)
                m_prose = re.search(
                    rf"\b([A-Za-z_][A-Za-z0-9_]*)\s+{re.escape(car_name)}\b",
                    prompt,
                    re.IGNORECASE,
                )
                if m_prose and m_prose.group(1).isidentifier():
                    cand_m = m_prose.group(1).lower()
                    if cand_m in starter_mod_map.values():
                        return cand_m
            return None

        for idx, p in enumerate(params):
            pl = p.lower()
            is_seed = pl in ("seed", "random_state") or pl.endswith("_seed")
            if p in defaults_map and not is_seed:
                continue
            if is_seed:
                call_args.append(f"{p}=42")
                continue
            sig = env_map.get(p)
            car = str(getattr(sig, "carrier", sig) or "").strip()
            if (not car or car.lower() in ("any", "object")) and p in spec_cars:
                car = spec_cars[p]
            car_l = car.lower()

            if car_l in ("int", "integer"):
                call_args.append("5")
            elif car_l in ("float", "number", "numeric", "scalar"):
                call_args.append("2.5")
            elif car_l in ("bool", "boolean"):
                call_args.append("True")
            elif car_l in ("str", "string"):
                if any(tok in pl for tok in ("path", "file", "json", "csv")):
                    need_tmp = True
                    ext = ".csv" if "csv" in pl else ".json"
                    v_nm = f"_sa_path_{idx}"
                    setup_lines.append(f"{v_nm} = _sa_os.path.join(_sa_tmp, 'sample{ext}')")
                    call_args.append(v_nm)
                else:
                    call_args.append("'sample'")
            elif car_l == "list[list]":
                call_args.append("[[1, 1, 1], [1, 2, 2], [2, 1, 3], [2, 2, 3]]")
            elif car_l in ("list[float]", "list[number]"):
                call_args.append("[1.0, 2.0, 3.0]")
            elif car_l in ("list[str]", "list[string]"):
                call_args.append("['a', 'b', 'c']")
            elif car_l == "list" or car_l.startswith("list[") or car_l.startswith("sequence"):
                call_args.append("[1, 2, 3]")
            elif car_l == "dict":
                call_args.append("{'a': 1, 'b': 2}")
            elif car_l == "ndarray":
                mod_nm = _resolve_carrier_module("ndarray", sig)
                if not mod_nm:
                    return None
                alias = import_aliases.setdefault(mod_nm, f"_sa_mod_{len(import_aliases)}")
                call_args.append(f"{alias}.array([1.0, 2.0, 3.0, 4.0])")
            elif car_l == "dataframe":
                mod_nm = _resolve_carrier_module("DataFrame", sig)
                if not mod_nm:
                    return None
                alias = import_aliases.setdefault(mod_nm, f"_sa_mod_{len(import_aliases)}")
                v_df = f"_sa_df_{idx}"
                cols_use = q_cols if q_cols else ["Date", "Sales", "Value"]
                col_exprs = []
                for c_nm in cols_use:
                    if str(c_nm).lower() == "date":
                        col_exprs.append(f"{c_nm!r}: {alias}.date_range('2021-01-01', periods=3)")
                    else:
                        col_exprs.append(f"{c_nm!r}: [10, 20, 30]")
                setup_lines.append(f"{v_df} = {alias}.DataFrame({{{', '.join(col_exprs)}}})")
                call_args.append(v_df)
            else:
                return None

        hdr: List[str] = []
        if need_tmp:
            hdr.append("import os as _sa_os, tempfile as _sa_tf")
            hdr.append("_sa_tmp = _sa_tf.mkdtemp()")
        for mod_nm, alias in import_aliases.items():
            hdr.append(f"import {mod_nm} as {alias}")
        return ("\n".join(hdr + setup_lines), f"{fn}({', '.join(call_args)})")

    def synthesize_edge_witnesses(
        self,
        *,
        function_name: str,
        function_params: Sequence[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        initial_env: Optional[Dict[str, Any]] = None,
        lattice: Any = None,
        max_witnesses: int = 3,
        prompt: str = "",
    ) -> List[Tuple[str, str]]:
        """Synthesize boundary/adversarial witness invocations for concrete typed Python functions.

        Supports scalar, container (`list`/`dict`), and dynamically resolved framework carriers
        (e.g., array/table carriers imported in the prompt starter block or typed via `initial_env`),
        skipping defaulted parameters so optional kwargs never block witness generation.
        Zero domain or library hardcodes.
        """
        fn = str(function_name or "").strip()
        params = [str(p).strip() for p in function_params if str(p).strip()]
        if not fn or not fn.isidentifier() or not params:
            return []
        try:
            from ..witness_synthesizer import synthesize_adversarial_witness_values
            from ..type_system import RefinementAlgebra
            from ..pipeline.spec_witnesses import extract_param_carriers_from_spec, extract_specification_anchors
        except (ImportError, ValueError):
            from witness_synthesizer import synthesize_adversarial_witness_values
            from type_system import RefinementAlgebra
            from pipeline.spec_witnesses import extract_param_carriers_from_spec, extract_specification_anchors
        env_map = dict(initial_env or {})
        defaults_map = dict(function_defaults or {})
        spec_cars = extract_param_carriers_from_spec(prompt, params) if prompt else {}
        q_cols: List[str] = []
        if prompt:
            try:
                _anc = extract_specification_anchors(prompt)
                q_cols = [str(c).strip() for c in getattr(_anc, "quoted_columns", ()) if str(c).strip()][:6]
            except Exception:
                q_cols = []

        # Extract starter import alias map strictly from fenced blocks in the prompt
        starter_mod_map: Dict[str, str] = {}
        if prompt:
            pos = 0
            while True:
                i = prompt.find("```", pos)
                if i == -1:
                    break
                nl = prompt.find("\n", i + 3)
                if nl == -1:
                    break
                j = prompt.find("```", nl + 1)
                if j == -1:
                    break
                blk = prompt[nl + 1 : j].strip()
                pos = j + 3
                if not blk:
                    continue
                try:
                    tree = ast.parse(blk)
                except SyntaxError:
                    try:
                        tree = ast.parse(blk + "\n    pass\n")
                    except SyntaxError:
                        continue
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for al in node.names:
                            top_mod = al.name.split(".", 1)[0].strip()
                            bind = (al.asname or top_mod).strip()
                            if bind and top_mod.isidentifier():
                                starter_mod_map[bind] = al.name

        def _resolve_mod_for_carrier(car_name: str, env_sig: Any) -> Optional[str]:
            env_mod = str(getattr(env_sig, "module", "") or "").strip()
            if env_mod and env_mod.isidentifier():
                return starter_mod_map.get(env_mod, env_mod)
            raw_c = str(getattr(env_sig, "carrier", env_sig) or "").strip()
            if "." in raw_c:
                pref = raw_c.split(".", 1)[0].strip()
                if pref.isidentifier():
                    return starter_mod_map.get(pref, pref)
            if prompt:
                m_qual = re.search(
                    rf"\b([A-Za-z_][A-Za-z0-9_]*)\.{re.escape(car_name)}\b",
                    prompt,
                    re.IGNORECASE,
                )
                if m_qual and m_qual.group(1).isidentifier():
                    pref = m_qual.group(1)
                    return starter_mod_map.get(pref, pref)
                m_prose = re.search(
                    rf"\b([A-Za-z_][A-Za-z0-9_]*)\s+{re.escape(car_name)}\b",
                    prompt,
                    re.IGNORECASE,
                )
                if m_prose and m_prose.group(1).isidentifier():
                    cand_m = m_prose.group(1).lower()
                    if cand_m in starter_mod_map.values():
                        return cand_m
            return None

        # Each param yields a list of `(setup_lines, expr_str)` candidates
        param_variants: List[Tuple[str, List[Tuple[List[str], str]]]] = []
        active_params = [p for p in params if p not in defaults_map]
        if not active_params:
            return []
        for idx, p in enumerate(active_params):
            sig = env_map.get(p)
            car = str(getattr(sig, "carrier", sig) or "").strip()
            if (not car or car.lower() in ("any", "object")) and p in spec_cars:
                car = spec_cars[p]
            car_l = car.lower()
            invs = getattr(sig, "invariants", None) or ()
            ref = RefinementAlgebra.from_invariants(invs) if invs else None
            scalar_vals = synthesize_adversarial_witness_values(car, ref, lattice=lattice, max_values=max_witnesses)
            if scalar_vals:
                param_variants.append((p, [([], repr(v)) for v in scalar_vals]))
                continue
            # Compound containers & framework carriers
            if car_l == "list[list]":
                param_variants.append(
                    (
                        p,
                        [
                            ([], "[]"),
                            ([], "[[1, 1, 1], [1, 2, 2]]"),
                            ([], "[[1, 1, 1], [2, 2, 2], [1, 3, 3]]"),
                        ][:max_witnesses],
                    )
                )
            elif car_l in ("list[float]", "list[number]"):
                param_variants.append((p, [([], "[]"), ([], "[0.0]"), ([], "[-1.5, 0.0, 2.5]")][:max_witnesses]))
            elif car_l in ("list[str]", "list[string]"):
                param_variants.append((p, [([], "[]"), ([], "['a']"), ([], "['a', 'b', 'a']")][:max_witnesses]))
            elif car_l == "list" or car_l.startswith("list[") or car_l.startswith("sequence"):
                param_variants.append((p, [([], "[]"), ([], "[1]"), ([], "[0, -1, 2, 3]")][:max_witnesses]))
            elif car_l == "dict":
                param_variants.append((p, [([], "{}"), ([], "{'a': 1}"), ([], "{'a': 1, 'b': 2}")][:max_witnesses]))
            elif car_l == "ndarray":
                mod_nm = _resolve_mod_for_carrier("ndarray", sig)
                if not mod_nm:
                    return []
                al = f"_ew_np_{idx}"
                param_variants.append(
                    (
                        p,
                        [
                            ([f"import {mod_nm} as {al}"], f"{al}.array([])"),
                            ([f"import {mod_nm} as {al}"], f"{al}.array([1.0])"),
                            ([f"import {mod_nm} as {al}"], f"{al}.array([0.0, 1.0, 2.0])"),
                        ][:max_witnesses],
                    )
                )
            elif car_l == "dataframe":
                mod_nm = _resolve_mod_for_carrier("DataFrame", sig)
                if not mod_nm:
                    return []
                al = f"_ew_pd_{idx}"
                cols_use = q_cols if q_cols else ["Date", "Sales", "Value"]
                empty_dict = ", ".join(f"{c!r}: []" for c in cols_use)
                single_items = []
                sparse_items = []
                for c_nm in cols_use:
                    if str(c_nm).lower() == "date":
                        single_items.append(f"{c_nm!r}: {al}.date_range('2021-01-01', periods=1)")
                        sparse_items.append(f"{c_nm!r}: {al}.date_range('2021-01-01', periods=3)")
                    else:
                        single_items.append(f"{c_nm!r}: [10]")
                        sparse_items.append(f"{c_nm!r}: [10, None, 30]")
                param_variants.append(
                    (
                        p,
                        [
                            ([f"import {mod_nm} as {al}", f"_ew_df_{idx} = {al}.DataFrame({{{empty_dict}}})"], f"_ew_df_{idx}"),
                            ([f"import {mod_nm} as {al}", f"_ew_df_{idx} = {al}.DataFrame({{{', '.join(single_items)}}})"], f"_ew_df_{idx}"),
                            ([f"import {mod_nm} as {al}", f"_ew_df_{idx} = {al}.DataFrame({{{', '.join(sparse_items)}}})"], f"_ew_df_{idx}"),
                        ][:max_witnesses],
                    )
                )
            else:
                return []

        n_w = min(max(1, int(max_witnesses)), min(len(vs) for _, vs in param_variants))
        out: List[Tuple[str, str]] = []
        for w_idx in range(n_w):
            setup_lines: List[str] = []
            seen_setup: Set[str] = set()
            args_src_list: List[str] = []
            for _pname, vs in param_variants:
                s_lines, expr_s = vs[w_idx]
                for sl in s_lines:
                    if sl not in seen_setup:
                        seen_setup.add(sl)
                        setup_lines.append(sl)
                args_src_list.append(expr_s)
            out.append(("\n".join(setup_lines), f"_strata_edge = {fn}({', '.join(args_src_list)})\n"))
        return out

    def synthesize_minimax_adversarial_witness(
        self,
        *,
        eval_violation_fn: Any,
        var_names: Sequence[str],
        linear_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
        coupled_constraints: Sequence[Any] = (),
        n_restarts: int = 6,
    ) -> Optional[Any]:
        """Run minimax adversarial worst-case input search via `optimization.witness_opt`."""
        try:
            from ..optimization.witness_opt import solve_minimax_adversarial_witness
        except (ImportError, ValueError):
            from optimization.witness_opt import solve_minimax_adversarial_witness
        return solve_minimax_adversarial_witness(
            eval_violation_fn,
            var_names,
            linear_bounds=linear_bounds,
            coupled_constraints=coupled_constraints,
            n_restarts=n_restarts,
        )

    def extract_starter_imports(self, prompt: str) -> Tuple[str, ...]:
        """Extract non-builtin module aliases explicitly imported in a prompt's fenced starter block."""
        text = str(prompt or "")
        blocks: List[str] = []
        pos = 0
        while True:
            i = text.find("```", pos)
            if i == -1:
                break
            nl = text.find("\n", i + 3)
            if nl == -1:
                break
            j = text.find("```", nl + 1)
            if j == -1:
                break
            blk = text[nl + 1 : j].strip()
            if blk:
                blocks.append(blk)
            pos = j + 3
        aliases: List[str] = []
        for blk in blocks:
            try:
                tree = ast.parse(blk)
            except SyntaxError:
                try:
                    tree = ast.parse(blk + "\n    pass\n")
                except SyntaxError:
                    continue
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for al in node.names:
                        bind = (al.asname or al.name.split(".", 1)[0]).strip()
                        if bind and bind not in aliases:
                            aliases.append(bind)
                elif isinstance(node, ast.ImportFrom):
                    for al in node.names:
                        bind = (al.asname or al.name).strip()
                        if bind and bind != "*" and bind not in aliases:
                            aliases.append(bind)
        return tuple(aliases)

    def find_unused_starter_imports(self, code: str, starter_imports: Sequence[str]) -> Tuple[str, ...]:
        """Return starter-block imported aliases that are never referenced in the executable body."""
        if not starter_imports or not str(code or "").strip():
            return ()
        try:
            tree = ast.parse(str(code))
        except SyntaxError:
            return ()
        used_names: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Name):
                used_names.add(node.id)
        return tuple(s for s in starter_imports if s and s not in used_names)

    def extract_script_setup_witness(
        self,
        prompt: str,
        target_var: Optional[str],
    ) -> Optional[Tuple[str, str]]:
        """Extract safe executable setup blocks for script tasks defining `target_var`."""
        tv = str(target_var or "").strip()
        if not tv or not tv.isidentifier():
            return None
        blocks: List[str] = []
        text = str(prompt or "")
        for open_t, close_t in (("<code>", "</code>"), ("```python", "```")):
            pos = 0
            while True:
                i = text.find(open_t, pos)
                if i == -1:
                    break
                s = i + len(open_t)
                j = text.find(close_t, s)
                if j == -1:
                    break
                blk = text[s:j].strip()
                if blk:
                    blocks.append(blk)
                pos = j + len(close_t)
        if not blocks:
            return None
        setup_stmts: List[str] = []
        for blk in blocks:
            lines_clean = [
                ln for ln in blk.splitlines()
                if not ln.strip().startswith("# SOLUTION")
                and "BEGIN SOLUTION" not in ln
                and "END SOLUTION" not in ln
            ]
            cand = "\n".join(lines_clean).strip()
            if not cand or "insert your code" in cand.lower():
                continue
            try:
                tree = ast.parse(cand)
            except SyntaxError:
                continue
            if not tree.body:
                continue
            assigns_target = any(
                isinstance(st, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == tv for t in st.targets)
                for st in tree.body
            )
            if assigns_target:
                continue
            ok_sec, _ = self.validate_security(cand)
            if not ok_sec:
                continue
            ok_val, _ = self.validate_witness_setup(cand)
            if not ok_val:
                continue
            setup_stmts.append(cand)
        if not setup_stmts:
            return None
        setup_code = "\n".join(setup_stmts).strip()
        ok_fin, _ = self.validate_witness_setup(setup_code)
        if not ok_fin:
            return None
        post_assert = f"_strata_target = ({tv})\nassert _strata_target is not None, 'Target variable {tv} evaluated to None'"
        return setup_code, post_assert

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
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "python_driver:L522", _sw_exc)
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
        elif not found_doctest:
            # Extract runnable fenced code-block example calling `fn(...)` when `>>>` doctests are absent.
            ex_setup_lines: List[str] = []
            ex_call_expr: Optional[str] = None
            raw_p = str(prompt or "")
            scan_pos = 0
            while scan_pos < len(raw_p) and ex_call_expr is None:
                f_idx = raw_p.find("```", scan_pos)
                if f_idx == -1:
                    break
                nl_idx = raw_p.find("\n", f_idx + 3)
                if nl_idx == -1:
                    break
                lang_tag = raw_p[f_idx + 3 : nl_idx].strip().lower()
                end_idx = raw_p.find("```", nl_idx + 1)
                if end_idx == -1:
                    break
                scan_pos = end_idx + 3
                if lang_tag not in ("", "python", "py"):
                    continue
                block = raw_p[nl_idx + 1 : end_idx].strip()
                if not block or fn not in block:
                    continue
                try:
                    blk_tree = ast.parse(block)
                except SyntaxError:
                    continue
                # Safety gate: reject unsafe builtins or dunder access
                unsafe_blk = False
                for nd in ast.walk(blk_tree):
                    if isinstance(nd, ast.Attribute) and str(nd.attr or "").startswith("__"):
                        unsafe_blk = True
                        break
                    if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in {
                        "open", "eval", "exec", "__import__", "compile", "input",
                    }:
                        unsafe_blk = True
                        break
                    if isinstance(nd, (ast.Import, ast.ImportFrom)):
                        mod_nm = (
                            (nd.module or "").split(".", 1)[0]
                            if isinstance(nd, ast.ImportFrom)
                            else (nd.names[0].name.split(".", 1)[0] if nd.names else "")
                        )
                        try:
                            from .python.gevr_sandbox import _BLOCKED_MODULES as _EX_BLOCKED_MODS
                        except (ImportError, ValueError):
                            from drivers.python.gevr_sandbox import _BLOCKED_MODULES as _EX_BLOCKED_MODS
                        if mod_nm in _EX_BLOCKED_MODS or mod_nm in {"os", "sys", "subprocess", "socket", "shutil", "pathlib"}:
                            unsafe_blk = True
                            break
                if unsafe_blk or not blk_tree.body:
                    continue
                cand_setup: List[str] = []
                cand_call: Optional[str] = None
                defines_target_fn = any(
                    isinstance(st, ast.FunctionDef) and st.name == fn for st in blk_tree.body
                )
                if defines_target_fn:
                    continue
                for st in blk_tree.body:
                    has_fn_call = any(
                        isinstance(nd, ast.Call)
                        and isinstance(nd.func, ast.Name)
                        and nd.func.id == fn
                        for nd in ast.walk(st)
                    )
                    if has_fn_call and cand_call is None:
                        if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
                            cand_call = ast.unparse(st.value)
                        elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                            cand_call = ast.unparse(st.value)
                        else:
                            cand_setup.append(ast.unparse(st))
                    elif cand_call is None:
                        cand_setup.append(ast.unparse(st))
                if cand_call is not None:
                    ex_setup_lines = cand_setup
                    ex_call_expr = cand_call
            if ex_call_expr is not None:
                assertions.append(f"_w_ex = ({ex_call_expr})\nassert _w_ex is not None, 'Example call returned None'")
                return "\n".join(ex_setup_lines), "\n".join(assertions)
        return "", "\n".join(assertions)

    def build_identity_system_prompt(self) -> str:
        return (
            "You are a precise Python coding assistant. Write clean, complete, directly runnable "
            "Python 3 code matching the exact function signature, inputs, and return contract requested. "
            "Do not add trailing example/demo calls or plt.show() outside the requested function. "
            "Raise exceptions ONLY for error conditions explicitly specified in the prompt; do not invent extra defensive raises. "
            "Emit ONLY one ```python ... ``` block."
        )

    def has_executable_body(
        self,
        code: str,
        *,
        function_name: Optional[str] = None,
        target_var: Optional[str] = None,
        is_function_body: bool = False,
    ) -> bool:
        """Return False when code is empty, unparseable, or contains only imports/docstrings/pass."""
        del target_var
        src = str(code or "").strip()
        if not src:
            return False
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return False

        def _is_non_exec_stmt(stmt: ast.stmt) -> bool:
            if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
                return True
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return True
            return False

        exec_stmts = [s for s in tree.body if not _is_non_exec_stmt(s)]
        if not exec_stmts:
            return False
        if function_name and not is_function_body:
            fn_node = None
            for s in tree.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == function_name:
                    fn_node = s
                    break
            if fn_node is None:
                return False
            fn_exec = [s for s in fn_node.body if not _is_non_exec_stmt(s)]
            if not fn_exec:
                return False
        return True

    def build_elaboration_system_prompt(
        self,
        *,
        loaded_modules_str: str,
        goal_lines: Sequence[str],
        api_card: str,
        api_header: str,
        allow_external_open_world: bool = False,
    ) -> str:
        if allow_external_open_world:
            return (
                "Write clean, complete, executable Python solving the user's request.\n"
                + ("\n".join(goal_lines) + "\n" if goal_lines else "")
                + (f"\n{api_header}{api_card}\n" if api_card else "")
                + "\nEmit ONLY one ```python ... ``` block containing complete runnable Python "
                + "(do not overwrite inputs before reading; keep imports at top level). "
                + "Do not import blocked runtime/system modules (e.g., sys, subprocess, ctypes, pickle, socket); "
                + "exit loops or functions cleanly with return or a boolean flag instead of sys.exit(). "
                + "Raise exceptions ONLY for error conditions explicitly specified in the prompt; do not invent extra defensive raises."
            )
        return (
            "Synthesize clean, verified Python using STRATA's closed module universe.\n"
            f"Loaded modules: {loaded_modules_str}\n"
            + ("\n".join(goal_lines) + "\n" if goal_lines else "")
            + (f"\n{api_header}{api_card}\n" if api_card else "")
            + "\nRules:\n"
            + "1. Emit ONLY one ```python ... ``` block containing valid, complete executable Python.\n"
            + "2. Use ONLY loaded/core modules and valid signatures; never invent APIs or overwrite pre-bound inputs/params.\n"
            + "3. Never call locals(), globals(), eval(), exec(), or import synthetic `strata_hole`; keep imports at top level. "
            + "Do not import blocked runtime/system modules (sys, subprocess, ctypes, pickle, socket); "
            + "exit cleanly with return or a loop flag instead of sys.exit()."
        )

    def is_repairable_boilerplate_security_violation(
        self,
        diagnostics: Sequence[str],
    ) -> Tuple[bool, str]:
        """Allow a single repair turn only when every violation is benign `import sys` boilerplate."""
        diags = [str(d or "").strip() for d in (diagnostics or ()) if str(d or "").strip()]
        if not diags:
            return (False, "")
        if all("Module 'sys' is blocked" in d for d in diags):
            return (
                True,
                "Remove 'import sys' and 'sys.exit()'; exit loops or functions cleanly using return or a boolean flag.",
            )
        return (False, "")

    def compile_spec_anchor_assertions(
        self,
        anchors: Any,
        *,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        sample_call_exprs: Sequence[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, str]]:
        """Compile deterministic `SpecAnchors` and seed-determinism checks into Python caller assertions."""
        if not function_name:
            return []
        tests: List[Tuple[str, str]] = []
        params_list = [str(p).strip() for p in (function_params or ()) if str(p).strip()]
        n_params = len(params_list)
        defaults_map = dict(function_defaults or {})
        anchors_empty = anchors is None or getattr(anchors, "is_empty", lambda: True)()
        titles = [] if anchors_empty else list(getattr(anchors, "quoted_titles", ()) or ())
        xlabels = [] if anchors_empty else list(getattr(anchors, "quoted_xlabels", ()) or ())
        ylabels = [] if anchors_empty else list(getattr(anchors, "quoted_ylabels", ()) or ())
        cols = [] if anchors_empty else list(getattr(anchors, "quoted_columns", ()) or ())
        excs = [] if anchors_empty else list(getattr(anchors, "expected_exceptions", ()) or ())
        expects_df = bool(not anchors_empty and getattr(anchors, "expects_dataframe", False))

        # Resolve a runnable sample call expression for 0-arg or parameterized functions.
        sample_setup = ""
        sample_call = ""
        if n_params == 0:
            sample_call = f"{function_name}()"
        elif sample_call_exprs:
            for item in sample_call_exprs:
                if isinstance(item, tuple) and len(item) == 2:
                    s_set, s_expr = str(item[0] or ""), str(item[1] or "").strip()
                else:
                    s_set, s_expr = "", str(item or "").strip()
                if s_expr and function_name in s_expr:
                    sample_setup, sample_call = s_set, s_expr
                    break

        # 1. Plotting / DataFrame-column / return-arity anchors (0-arg and parameterized with sample call)
        ret_arity = None if anchors_empty else getattr(anchors, "return_tuple_arity", None)
        expects_ax = bool(not anchors_empty and getattr(anchors, "expects_axes", False))
        expects_fig = bool(not anchors_empty and getattr(anchors, "expects_figure", False))
        if sample_call and (titles or xlabels or ylabels or cols or ret_arity):
            chk_lines = [
                f"_sa_res = {sample_call}",
                "_sa_parts = list(_sa_res) if isinstance(_sa_res, (tuple, list)) else [_sa_res]",
            ]
            if ret_arity and int(ret_arity) >= 2:
                chk_lines.append(
                    f"assert isinstance(_sa_res, tuple) and len(_sa_res) == {int(ret_arity)}, "
                    f"f'Expected return tuple of length {int(ret_arity)}, got {{type(_sa_res).__name__}}'"
                )
            if expects_df and ret_arity:
                chk_lines.append(
                    "assert any(hasattr(_sp, 'columns') for _sp in _sa_parts), 'Expected DataFrame in return value'"
                )
            if expects_fig and ret_arity:
                chk_lines.append(
                    "assert any(hasattr(_sp, 'axes') for _sp in _sa_parts), 'Expected Figure in return value'"
                )
            if expects_ax and ret_arity:
                chk_lines.append(
                    "assert any(hasattr(_sp, 'get_title') or (hasattr(_sp, '__iter__') and not isinstance(_sp, (str, bytes, dict)) and any(hasattr(_sub, 'get_title') for _sub in _sp)) for _sp in _sa_parts), 'Expected Axes in return value'"
                )
            if titles or xlabels or ylabels:
                chk_lines.extend(
                    [
                        "_sa_axes = []",
                        "for _sp in _sa_parts:",
                        "    if hasattr(_sp, 'get_title') and hasattr(_sp, 'get_xlabel'):",
                        "        _sa_axes.append(_sp)",
                        "    elif hasattr(_sp, 'axes') and hasattr(_sp.axes, '__iter__'):",
                        "        _sa_axes.extend(list(_sp.axes))",
                        "    elif hasattr(_sp, '__iter__') and not isinstance(_sp, (str, bytes, dict)):",
                        "        for _sub in _sp:",
                        "            if hasattr(_sub, 'get_title') and hasattr(_sub, 'get_xlabel'):",
                        "                _sa_axes.append(_sub)",
                        "_sa_titles = {str(_ax.get_title()) for _ax in _sa_axes}",
                        "_sa_xlabels = {str(_ax.get_xlabel()) for _ax in _sa_axes}",
                        "_sa_ylabels = {str(_ax.get_ylabel()) for _ax in _sa_axes}",
                    ]
                )
                if titles:
                    chk_lines.append(
                        f"_sa_want_t = {titles!r}\n"
                        "if len(_sa_axes) >= len(_sa_want_t):\n"
                        "    _sa_miss_t = [_t for _t in _sa_want_t if _t not in _sa_titles]\n"
                        "    assert not _sa_miss_t, f'Expected plot titles {_sa_want_t}, missing {_sa_miss_t}, got {_sa_titles}'\n"
                        "else:\n"
                        "    assert _sa_axes and any(_t in _sa_titles for _t in _sa_want_t), f'Expected plot title from {_sa_want_t}, got {_sa_titles}'"
                    )
                if xlabels:
                    chk_lines.append(
                        f"_sa_want_xl = {xlabels!r}\n"
                        "if len(_sa_axes) >= len(_sa_want_xl):\n"
                        "    _sa_miss_xl = [_xl for _xl in _sa_want_xl if _xl not in _sa_xlabels]\n"
                        "    assert not _sa_miss_xl, f'Expected xlabels {_sa_want_xl}, missing {_sa_miss_xl}, got {_sa_xlabels}'\n"
                        "else:\n"
                        "    assert _sa_axes and any(_xl in _sa_xlabels for _xl in _sa_want_xl), f'Expected xlabel from {_sa_want_xl}, got {_sa_xlabels}'"
                    )
                if ylabels:
                    chk_lines.append(
                        f"_sa_want_yl = {ylabels!r}\n"
                        "if len(_sa_axes) >= len(_sa_want_yl):\n"
                        "    _sa_miss_yl = [_yl for _yl in _sa_want_yl if _yl not in _sa_ylabels]\n"
                        "    assert not _sa_miss_yl, f'Expected ylabels {_sa_want_yl}, missing {_sa_miss_yl}, got {_sa_ylabels}'\n"
                        "else:\n"
                        "    assert _sa_axes and any(_yl in _sa_ylabels for _yl in _sa_want_yl), f'Expected ylabel from {_sa_want_yl}, got {_sa_ylabels}'"
                    )
            if cols and expects_df:
                chk_lines.extend(
                    [
                        "_sa_dfs = [_sp for _sp in _sa_parts if hasattr(_sp, 'columns')]",
                        "if _sa_dfs:",
                        "    _sa_cols = [str(_c) for _c in list(_sa_dfs[0].columns)]",
                        f"    _sa_missing_cols = [_c for _c in {cols!r} if _c not in _sa_cols]",
                        f"    assert not _sa_missing_cols, f'Expected DataFrame columns {cols!r}, got {{_sa_cols}}'",
                    ]
                )
            tests.append((sample_setup, "\n".join(chk_lines)))

        # 2. Declared ValueError / TypeError negative-input check for 1-arg functions
        if n_params == 1 and ("ValueError" in excs or "TypeError" in excs):
            exc_tup = tuple(e for e in ("ValueError", "TypeError") if e in excs)
            exc_expr = f"({', '.join(exc_tup)},)"
            chk_exc = (
                "_sa_raised = False\n"
                "try:\n"
                f"    {function_name}(None)\n"
                f"except {exc_expr}:\n"
                "    _sa_raised = True\n"
                f"assert _sa_raised, 'Expected {exc_tup} on invalid None input'"
            )
            tests.append(("", chk_exc))

        # 3. Generic Seed-Determinism Metamorphic Witness: f(..., seed=42) == f(..., seed=42)
        seed_param = next(
            (
                p for p in params_list
                if p.lower() in ("seed", "random_state") or p.lower().endswith("_seed")
            ),
            None,
        )
        if seed_param is not None:
            can_invoke_det = False
            det_setup = sample_setup
            det_call_expr = ""
            if n_params == 1:
                can_invoke_det = True
                det_call_expr = f"{function_name}({seed_param}=42)"
            elif sample_call:
                try:
                    _c_tree = ast.parse(sample_call, mode="eval").body
                    if isinstance(_c_tree, ast.Call):
                        _has_kw = any(kw.arg == seed_param for kw in _c_tree.keywords)
                        if not _has_kw:
                            _c_tree.keywords.append(
                                ast.keyword(arg=seed_param, value=ast.Constant(value=42))
                            )
                        else:
                            for kw in _c_tree.keywords:
                                if kw.arg == seed_param:
                                    kw.value = ast.Constant(value=42)
                        det_call_expr = ast.unparse(_c_tree)
                        can_invoke_det = True
                except SyntaxError:
                    can_invoke_det = False
            elif all(p == seed_param or p in defaults_map for p in params_list):
                det_call_expr = f"{function_name}({seed_param}=42)"
                can_invoke_det = True

            if can_invoke_det and det_call_expr:
                det_chk = "\n".join(
                    [
                        "import copy as _det_copy, json as _det_json, os as _det_os, time as _det_time",
                        "def _det_norm(_v):",
                        "    if isinstance(_v, str) and _v.lower().endswith('.json') and _det_os.path.isfile(_v):",
                        "        try:",
                        "            with open(_v, 'r', encoding='utf-8') as _dfh:",
                        "                return ('__json_file__', _det_json.load(_dfh))",
                        "        except Exception:",
                        "            return _v",
                        "    if hasattr(_v, 'to_dict') and hasattr(_v, 'columns'):",
                        "        try:",
                        "            return ('__df__', _v.to_dict(orient='list'))",
                        "        except Exception:",
                        "            pass",
                        "    if hasattr(_v, 'tolist') and hasattr(_v, 'shape'):",
                        "        try:",
                        "            return ('__arr__', _v.tolist())",
                        "        except Exception:",
                        "            pass",
                        "    if hasattr(_v, 'get_title') and hasattr(_v, 'get_xlabel'):",
                        "        return ('__axes__', str(_v.get_title()), str(_v.get_xlabel()), str(_v.get_ylabel()))",
                        "    if isinstance(_v, (list, tuple)):",
                        "        return [_det_norm(_x) for _x in _v]",
                        "    if isinstance(_v, dict):",
                        "        return {str(_k): _det_norm(_vv) for _k, _vv in sorted(_v.items(), key=lambda _kv: str(_kv[0]))}",
                        "    return _v",
                        f"_det_r1 = _det_norm({det_call_expr})",
                        "_det_time.sleep(0.002)",
                        f"_det_r2 = _det_norm({det_call_expr})",
                        "assert _det_r1 == _det_r2, (",
                        f"    f'Determinism violation: repeated calls with {seed_param}=42 produced different outputs: '",
                        "    f'{_det_r1!r} != {_det_r2!r}'",
                        ")",
                    ]
                )
                tests.append((det_setup, det_chk))
        return tests

    def build_signature_index(
        self,
        morphisms: Sequence[Any],
        loaded_modules: Sequence[str],
        *,
        module_aliases: Optional[Dict[str, Sequence[str]]] = None,
        carrier_prototypes: Optional[Dict[str, Any]] = None,
        core_stdlib_modules: Optional[Sequence[str]] = None,
        trait_instances: Optional[Sequence[Any]] = None,
    ) -> UniverseSignatureIndex:
        return UniverseSignatureIndex.build(
            morphisms,
            loaded_modules,
            module_aliases=module_aliases,
            carrier_prototypes=carrier_prototypes,
            core_stdlib_modules=core_stdlib_modules,
            trait_instances=trait_instances,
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
        preserve_raw_if_unmodified: bool = False,
        function_body_locals: Sequence[str] = (),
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
            preserve_raw_if_unmodified=preserve_raw_if_unmodified,
            function_body_locals=function_body_locals,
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
            unknown_symbols=tuple(getattr(res, "unknown_symbols", ()) or ()),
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

    def extract_contract_hints(
        self,
        formal_contract: Any,
        *,
        property_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
        """
        Extract `(var_type_names, var_properties)` from a `FormalContractSpec` using
        Python's real `ast.parse(..., mode='eval')` — zero regexes, zero hardcoded field names.
        """
        var_types: Dict[str, str] = {}
        var_props: Dict[str, Dict[str, Any]] = {}
        if formal_contract is None:
            return var_types, var_props
        schema_keys = (
            {str(k).strip().lower() for k in property_schema.keys() if str(k).strip()}
            if property_schema
            else set()
        )

        def _attr_allowed(attr_name: str) -> bool:
            if not attr_name or attr_name.startswith("_"):
                return False
            return (attr_name.lower() in schema_keys) if schema_keys else True

        def _leaf_name(node: ast.AST) -> Optional[str]:
            if isinstance(node, ast.Name):
                return node.id
            if isinstance(node, ast.Attribute):
                return node.attr
            return None

        def _append_prop_item(var_name: str, prop_name: str, item_val: str) -> None:
            bucket = var_props.setdefault(var_name, {})
            existing = bucket.get(prop_name)
            if isinstance(existing, list):
                if item_val not in existing:
                    existing.append(item_val)
            else:
                bucket[prop_name] = [item_val]

        for clause in (getattr(formal_contract, "preconditions", None) or ()):
            expr_s = str(getattr(clause, "expr", "") or "").strip()
            if not expr_s:
                continue
            try:
                node = ast.parse(expr_s, mode="eval").body
            except SyntaxError:
                continue
            # isinstance(x, T)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "isinstance"
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Name)
            ):
                t_name = _leaf_name(node.args[1])
                if t_name:
                    var_types.setdefault(node.args[0].id, t_name)
                continue
            # type(x) == T or x.<prop> == 'val' or 'item' in x.<prop>
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                op = node.ops[0]
                left = node.left
                right = node.comparators[0]
                if isinstance(op, ast.Eq):
                    if (
                        isinstance(left, ast.Call)
                        and isinstance(left.func, ast.Name)
                        and left.func.id == "type"
                        and len(left.args) == 1
                        and isinstance(left.args[0], ast.Name)
                    ):
                        t_name = _leaf_name(right)
                        if t_name:
                            var_types.setdefault(left.args[0].id, t_name)
                        continue
                    if (
                        isinstance(left, ast.Attribute)
                        and isinstance(left.value, ast.Name)
                        and _attr_allowed(left.attr)
                    ):
                        r_val: Optional[str] = None
                        if isinstance(right, ast.Constant) and isinstance(right.value, str):
                            r_val = right.value.rsplit(".", 1)[-1]
                        else:
                            r_val = _leaf_name(right)
                        if r_val:
                            var_props.setdefault(left.value.id, {}).setdefault(left.attr, r_val)
                        continue
                elif isinstance(op, ast.In):
                    if (
                        isinstance(left, ast.Constant)
                        and isinstance(left.value, str)
                        and isinstance(right, ast.Attribute)
                        and isinstance(right.value, ast.Name)
                        and _attr_allowed(right.attr)
                    ):
                        _append_prop_item(right.value.id, right.attr, left.value)
                        continue
            # x.<prop>.contains('item')
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "contains"
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and _attr_allowed(node.func.value.attr)
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                _append_prop_item(node.func.value.value.id, node.func.value.attr, node.args[0].value)
        return var_types, var_props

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
        raw_s = str(prefix_text or "")
        low_s = raw_s.lower()
        if "<think>" in low_s and "</think>" not in low_s:
            return None
        try:
            from .python.unicode_sanitize import strip_reasoning_blocks
        except (ImportError, ValueError):
            from drivers.python.unicode_sanitize import strip_reasoning_blocks
        text = strip_reasoning_blocks(raw_s)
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
            # 3. Closed-signature call keyword-argument constraint at argument-start position
            #    (`<callee>(<partial>` or `<callee>(..., <partial>` — never after `=`, never blocking positional vars/literals).
            if ends_with_ws:
                return None
            # Find innermost unclosed `(` in stmt_toks
            paren_stack: List[int] = []
            bracket_depth = 0
            brace_depth = 0
            for ti, tk in enumerate(stmt_toks):
                if tk.type == tokenize.OP:
                    if tk.string == "(":
                        paren_stack.append(ti)
                    elif tk.string == ")" and paren_stack:
                        paren_stack.pop()
                    elif tk.string == "[":
                        bracket_depth += 1
                    elif tk.string == "]":
                        bracket_depth = max(0, bracket_depth - 1)
                    elif tk.string == "{":
                        brace_depth += 1
                    elif tk.string == "}":
                        brace_depth = max(0, brace_depth - 1)
            if not paren_stack or bracket_depth != 0 or brace_depth != 0:
                return None
            lp_idx = paren_stack[-1]
            if lp_idx == 0:
                return None
            inside_toks = stmt_toks[lp_idx + 1 :]
            if not inside_toks:
                return None
            # Only trigger on partial identifier right after `(` or `,`
            if inside_toks[-1].type != tokenize.NAME:
                return None
            if len(inside_toks) >= 2 and not (inside_toks[-2].type == tokenize.OP and inside_toks[-2].string == ","):
                return None
            partial_kw = inside_toks[-1].string
            # Resolve callee token sequence immediately before `(`
            callee_toks = stmt_toks[:lp_idx]
            callee_recv: Optional[str] = None
            callee_sym: Optional[str] = None
            if callee_toks and callee_toks[-1].type == tokenize.NAME:
                callee_sym = callee_toks[-1].string
                if (
                    len(callee_toks) >= 3
                    and callee_toks[-2].type == tokenize.OP
                    and callee_toks[-2].string == "."
                    and callee_toks[-3].type == tokenize.NAME
                ):
                    callee_recv = callee_toks[-3].string
            if not callee_sym:
                return None
            # Collect known var carriers & live imports from initial_env + prior complete lines
            kw_var_carriers: Dict[str, str] = {}
            for k, v in (initial_env or {}).items():
                car = str(getattr(v, "carrier", v) or "").strip()
                if car:
                    kw_var_carriers[str(k)] = car
            kw_mod_aliases: Dict[str, str] = {}
            kw_local_vars: Set[str] = set(kw_var_carriers.keys())
            try:
                prior_src_kw = "\n".join(lines[:-1]) if len(lines) > 1 else ""
                if prior_src_kw.strip():
                    p_tree_kw = ast.parse(prior_src_kw)
                    for node_kw in ast.walk(p_tree_kw):
                        if isinstance(node_kw, ast.Import):
                            for al in node_kw.names:
                                kw_mod_aliases[al.asname or al.name.split(".", 1)[0]] = al.name
                                kw_local_vars.add(al.asname or al.name.split(".", 1)[0])
                        elif isinstance(node_kw, ast.ImportFrom) and node_kw.module:
                            for al in node_kw.names:
                                kw_mod_aliases[al.asname or al.name] = f"{node_kw.module}.{al.name}"
                                kw_local_vars.add(al.asname or al.name)
                        elif isinstance(node_kw, ast.Assign):
                            for tgt in node_kw.targets:
                                if isinstance(tgt, ast.Name):
                                    kw_local_vars.add(tgt.id)
                        elif isinstance(node_kw, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            kw_local_vars.add(node_kw.name)
                            for arg_k in list(node_kw.args.args) + list(node_kw.args.kwonlyargs):
                                kw_local_vars.add(arg_k.arg)
                        elif isinstance(node_kw, ast.AnnAssign) and isinstance(node_kw.target, ast.Name):
                            kw_local_vars.add(node_kw.target.id)
            except SyntaxError:
                pass
            sym_map_kw = getattr(sig_index, "symbol_to_morphisms", None) or {}
            cand_morphs_kw = list(sym_map_kw.get(callee_sym) or ())
            if not cand_morphs_kw:
                return None
            if callee_recv and callee_recv in kw_mod_aliases:
                mod_full_kw = kw_mod_aliases[callee_recv].lower()
                mod_root_kw = mod_full_kw.split(".", 1)[0]
                mod_map_kw = getattr(sig_index, "import_root_to_modules", None) or {}
                scope_kw = {str(m).strip().lower() for m in (mod_map_kw.get(mod_root_kw) or set())} | {mod_root_kw}
                cand_morphs_kw = [
                    m for m in cand_morphs_kw
                    if str(
                        (m.get("module") or m.get("module_name") if isinstance(m, dict) else getattr(m, "module", getattr(m, "module_name", "")))
                        or ""
                    ).strip().lower() in scope_kw
                ]
            elif callee_recv and callee_recv in kw_var_carriers:
                rc_kw = kw_var_carriers[callee_recv]
                rh_kw = parse_carrier(rc_kw).head.strip().lower()
                if rh_kw and rh_kw not in TOP_CARRIERS:
                    matched_rc: List[Any] = []
                    for m in cand_morphs_kw:
                        dom_m = (m.get("domain") if isinstance(m, dict) else getattr(m, "domain", None)) or {}
                        for sv_m in dom_m.values():
                            sc_m = str((sv_m.get("carrier") if isinstance(sv_m, dict) else getattr(sv_m, "carrier", "")) or "").strip()
                            if not sc_m:
                                continue
                            sh_m = parse_carrier(sc_m).head.strip().lower()
                            if sh_m == rh_kw or (lattice is not None and hasattr(lattice, "is_subtype") and lattice.is_subtype(rc_kw, sc_m)):
                                matched_rc.append(m)
                                break
                    if matched_rc:
                        cand_morphs_kw = matched_rc
            if not cand_morphs_kw:
                return None
            # Abort if any matching morphism declares open **kwargs / variadic kwarg slots
            allowed_kwargs: Set[str] = set()
            for m in cand_morphs_kw:
                raw_dom_kw = (m.get("domain") if isinstance(m, dict) else getattr(m, "domain", None)) or {}
                if not isinstance(raw_dom_kw, dict):
                    return None
                has_var_kw = bool(
                    (m.get("accepts_kwargs") if isinstance(m, dict) else getattr(m, "accepts_kwargs", False))
                )
                if has_var_kw:
                    return None
                for sk_kw, sv_kw in raw_dom_kw.items():
                    sk_s = str(sk_kw or "").strip()
                    if not sk_s or not sk_s.isidentifier():
                        continue
                    if sk_s.startswith("**"):
                        return None
                    if isinstance(sv_kw, dict) and sv_kw.get("is_variadic_kw"):
                        return None
                    if not isinstance(sv_kw, dict) and getattr(sv_kw, "is_variadic_kw", False):
                        return None
                    allowed_kwargs.add(sk_s)
            if not allowed_kwargs:
                return None
            # Never block positional expressions: union live locals, aliases, and expression starters
            allowed_ident_set = (
                set(allowed_kwargs)
                | kw_local_vars
                | set(kw_mod_aliases.keys())
                | {"True", "False", "None", "lambda", "not"}
            )
            return ("kwarg", tuple(sorted(allowed_ident_set)), partial_kw)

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
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "python_driver:L1633", _sw_exc)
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
                ok_flag = f"_strata_snap_ok_{vn}"
                pre_lines.append(
                    f"try:\n    {snap} = _strata_copy.deepcopy({vn})\n    {ok_flag} = True\nexcept Exception:\n    {ok_flag} = False"
                )
                post_lines.append(
                    f"if {ok_flag}:\n    assert _strata_eq({vn}, {snap}), 'Contract frame violation: input {vn} was mutated in place'"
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
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "python_driver:L1736", _sw_exc)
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
            # Reuse the concrete witness call when it already binds `_strata_res` (never silently drop post_s).
            if post_s and "_strata_res =" in str(witness_assertions or ""):
                new_post_w = "\n".join(p for p in (witness_assertions, post_s) if p and p.strip())
                return setup_prefix, new_post_w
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

        # 1. Source snippet top-level function definitions + import alias map
        src = str(context_code or "").strip()
        context_aliases: Dict[str, str] = {}
        context_submodules: List[str] = []
        if src:
            try:
                tree = ast.parse(src)
            except SyntaxError:
                tree = None
            if tree is not None:
                for imp_node in ast.walk(tree):
                    if isinstance(imp_node, ast.Import):
                        for al in imp_node.names:
                            mod_path = str(al.name or "").strip()
                            if not mod_path:
                                continue
                            bind_nm = str(al.asname or mod_path.split(".", 1)[0]).strip()
                            context_aliases[bind_nm] = mod_path
                            if "." in mod_path and mod_path not in context_submodules:
                                context_submodules.append(mod_path)
                    elif isinstance(imp_node, ast.ImportFrom) and imp_node.module:
                        mod_path = str(imp_node.module or "").strip()
                        if mod_path and mod_path not in context_submodules:
                            context_submodules.append(mod_path)
                        for al in imp_node.names:
                            if al.name == "*":
                                continue
                            bind_nm = str(al.asname or al.name).strip()
                            if bind_nm:
                                context_aliases[bind_nm] = f"{mod_path}.{al.name}"
                explicit_str_targets = {
                    str(t).strip()
                    for t in (targets or ())
                    if isinstance(t, str) and str(t).strip()
                }
                for node in tree.body:
                    if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                        continue
                    fn_name = node.name
                    if targets and fn_name not in explicit_str_targets:
                        continue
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

        # 2. Live Python callables, modules, or dotted symbol names
        for tgt in targets or ():
            if isinstance(tgt, str):
                tgt_s = tgt.strip()
                if not tgt_s or "." not in tgt_s:
                    continue
                parts = tgt_s.split(".")
                if parts[0] in context_aliases:
                    expanded = f"{context_aliases[parts[0]]}.{'.'.join(parts[1:])}" if len(parts) > 1 else context_aliases[parts[0]]
                    tgt_s = expanded
                    parts = tgt_s.split(".")
                if not all(p.isidentifier() and not p.startswith("_") for p in parts):
                    continue
                root_mod = parts[0]
                try:
                    from .python.gevr_sandbox import _BLOCKED_MODULES
                except (ImportError, ValueError):
                    from drivers.python.gevr_sandbox import _BLOCKED_MODULES
                if root_mod in _BLOCKED_MODULES or root_mod in ("os", "nt", "posix", "subprocess", "sys"):
                    continue
                try:
                    import importlib as _imp
                    import sys as _sys
                    obj_cur: Any = _imp.import_module(root_mod)
                    mod_prefix = root_mod
                    attr_idx = 1
                    while attr_idx < len(parts):
                        next_name = parts[attr_idx]
                        if hasattr(obj_cur, next_name):
                            obj_cur = getattr(obj_cur, next_name)
                            attr_idx += 1
                        else:
                            cand_mod = f"{mod_prefix}.{next_name}"
                            try:
                                obj_cur = _imp.import_module(cand_mod)
                                mod_prefix = cand_mod
                                attr_idx += 1
                            except Exception:
                                # Fallback for carrier class methods like `matplotlib.Axes.xaxis_inverted`
                                resolved_cls = None
                                if attr_idx == len(parts) - 2:
                                    sub_cands = [
                                        sm for sm in context_submodules
                                        if sm == root_mod or sm.startswith(f"{root_mod}.")
                                    ] + [
                                        sm_name for sm_name in list(_sys.modules.keys())
                                        if sm_name.startswith(f"{root_mod}.")
                                    ]
                                    for sm_name in sub_cands:
                                        sm_obj = _sys.modules.get(sm_name)
                                        if sm_obj is None:
                                            try:
                                                sm_obj = _imp.import_module(sm_name)
                                            except Exception as _sw_exc:
                                                _log_swallowed(_strata_mod_logger, "python_driver:L2184", _sw_exc)
                                                continue
                                        if hasattr(sm_obj, next_name):
                                            resolved_cls = getattr(sm_obj, next_name)
                                            mod_prefix = sm_name
                                            break
                                if resolved_cls is None:
                                    raise
                                obj_cur = resolved_cls
                                attr_idx += 1
                    if not callable(obj_cur):
                        continue
                    fn_name = parts[-1]
                    qname = tgt_s
                    if qname in seen_qnames:
                        continue
                    seen_qnames.add(qname)
                    params_raw, is_cb = _extract_signature_params_fallback(obj_cur)
                    if not is_cb:
                        continue
                    doc_s = _first_docstring_sentence(obj_cur, f"Invoke {qname}.")
                    call_parts = [f"{pn}={{{pn}}}" for pn, _req, _dv, _ch in params_raw]
                    tmpl = f"{{output_var}} = {qname}({', '.join(call_parts)})"
                    out.append(
                        IntrospectedSymbol(
                            symbol_name=fn_name,
                            module_name=mod_prefix,
                            qualified_name=qname,
                            params=tuple(params_raw),
                            return_carrier_hint=None,
                            docstring=doc_s,
                            code_template=tmpl,
                        )
                    )
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "python_driver:L2218", _sw_exc)
                    continue
                continue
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

    def build_property_edge_probes(
        self,
        *,
        function_name: str,
        function_params: Sequence[str] = (),
        param_carriers: Optional[Dict[str, str]] = None,
        is_pure: bool = True,
        max_tests: int = 3,
    ) -> List[Tuple[str, str]]:
        """Build deterministic carrier-typed Python property/edge consensus probes."""
        cap = max(0, int(max_tests))
        fn_nm = str(function_name or "").strip()
        params = [str(p).strip() for p in (function_params or ()) if str(p).strip().isidentifier()]
        if cap == 0 or not fn_nm.isidentifier() or not params:
            return []

        def _sample(carrier: str, mode: str) -> Optional[str]:
            head = str(carrier or "").strip().lower().split("[", 1)[0].strip()
            if head in ("int", "integer", "int64", "int32"):
                return "0" if mode == "edge" else ("-1" if mode == "alt" else "3")
            if head in ("float", "double", "float64", "float32", "number", "real"):
                return "0.0" if mode == "edge" else ("-1.5" if mode == "alt" else "2.5")
            if head in ("bool", "boolean"):
                return "False" if mode == "edge" else "True"
            if head in ("str", "string"):
                return "''" if mode == "edge" else ("'a'" if mode == "alt" else "'sample'")
            if head in ("list", "sequence", "iterable"):
                return "[]" if mode == "edge" else ("[1, 1]" if mode == "alt" else "[2, 1, 3]")
            if head in ("tuple",):
                return "()" if mode == "edge" else ("(1, 1)" if mode == "alt" else "(1, 2)")
            if head in ("dict", "mapping"):
                return "{}" if mode == "edge" else ("{'a': 1}" if mode == "alt" else "{'a': 1, 'b': 2}")
            if head in ("set", "frozenset"):
                return "set()" if mode == "edge" else ("{1}" if mode == "alt" else "{1, 2}")
            return None

        p_cars = {str(k).strip(): str(v).strip() for k, v in (param_carriers or {}).items() if str(k).strip()}
        normal_args: List[str] = []
        edge_args: List[str] = []
        alt_args: List[str] = []
        has_mutable = False
        for p in params:
            car = p_cars.get(p, "")
            ns, es, as_ = _sample(car, "normal"), _sample(car, "edge"), _sample(car, "alt")
            if ns is None or es is None or as_ is None:
                return []
            normal_args.append(ns)
            edge_args.append(es)
            alt_args.append(as_)
            if str(car).strip().lower().split("[", 1)[0].strip() in ("list", "dict", "set"):
                has_mutable = True

        probes: List[Tuple[str, str]] = []
        if is_pure and len(probes) < cap:
            norm_call = f"{fn_nm}({', '.join(normal_args)})"
            probes.append(
                (
                    "",
                    "def _strata_eq(a, b):\n"
                    "    if type(a) is not type(b):\n"
                    "        return a == b\n"
                    "    if isinstance(a, float) and a != a and b != b:\n"
                    "        return True\n"
                    "    return a == b\n"
                    f"_r1 = {norm_call}\n"
                    f"_r2 = {norm_call}\n"
                    "assert _strata_eq(_r1, _r2)",
                )
            )
        if is_pure and has_mutable and len(probes) < cap:
            arg_binds = [f"_arg_{i} = {expr}" for i, expr in enumerate(normal_args)]
            snap_binds = [f"_snap_{i} = _copy.deepcopy(_arg_{i})" for i in range(len(normal_args))]
            call_vars = ", ".join(f"_arg_{i}" for i in range(len(normal_args)))
            checks = " and ".join(f"_arg_{i} == _snap_{i}" for i in range(len(normal_args)))
            probes.append(
                (
                    "",
                    "import copy as _copy\n"
                    + "\n".join(arg_binds) + "\n"
                    + "\n".join(snap_binds) + "\n"
                    + f"_ = {fn_nm}({call_vars})\n"
                    + f"assert {checks}",
                )
            )
        if len(probes) < cap:
            probes.append(
                (
                    "",
                    "try:\n"
                    f"    {fn_nm}({', '.join(edge_args)})\n"
                    "except ValueError:\n"
                    "    pass\n"
                    "try:\n"
                    f"    {fn_nm}({', '.join(alt_args)})\n"
                    "except ValueError:\n"
                    "    pass\n"
                    "assert True",
                )
            )

        valid: List[Tuple[str, str]] = []
        for setup_s, chk_s in probes:
            ok_s, _e = self.check_syntax(chk_s)
            if ok_s:
                valid.append((setup_s, chk_s))
        return valid

    def run_contract_probe(
        self,
        symbol: Any,
        proposed: Any,
        *,
        lattice: Any = None,
        context_code: str = "",
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        morphisms: Sequence[Any] = (),
    ) -> Any:
        """Execute a bounded confined contract probe verifying return carrier and purity."""
        del proposed
        try:
            from ..micro_universe import ContractProbeResult, PROBE_MARKER, parse_probe_marker_text
        except (ImportError, ValueError):
            from micro_universe import ContractProbeResult, PROBE_MARKER, parse_probe_marker_text

        fn_name = str(getattr(symbol, "symbol_name", "") or "").strip()
        mod_name = str(getattr(symbol, "module_name", "") or "__local__").strip()
        qname = str(getattr(symbol, "qualified_name", "") or "").strip()
        params = list(getattr(symbol, "params", None) or ())
        if not fn_name or not fn_name.isidentifier():
            return ContractProbeResult(verified=False, raised_error="invalid_symbol_name")

        setup_parts: List[str] = []
        call_target = fn_name
        is_instance_method = False
        recv_carrier: Optional[str] = None
        if mod_name == "__local__":
            if context_code and str(context_code).strip():
                setup_parts.append(str(context_code).strip())
            else:
                return ContractProbeResult(verified=False, raised_error="missing_context_code")
        else:
            root_mod = mod_name.split(".", 1)[0]
            if not all(p.isidentifier() for p in mod_name.split(".")):
                return ContractProbeResult(verified=False, raised_error="invalid_module_name")
            setup_parts.append(f"import {root_mod}")
            if "." in mod_name:
                setup_parts.append(f"import {mod_name}")
            q_parts = qname.split(".") if qname else [mod_name, fn_name]
            has_self_param = bool(params) and str(params[0][0] or "").strip() in ("self", "cls")
            has_class_seg = (
                len(q_parts) >= 3
                and bool(q_parts[-2])
                and q_parts[-2][0].isupper()
                and q_parts[-2].isidentifier()
            )
            if has_self_param or has_class_seg:
                is_instance_method = True
                if has_class_seg:
                    recv_carrier = q_parts[-2]
                params = [p for p in params if str(p[0] or "").strip() not in ("self", "cls")]
                try:
                    from ..witness_synthesizer import _synthesize_producer_helper
                except (ImportError, ValueError):
                    from witness_synthesizer import _synthesize_producer_helper
                if recv_carrier and morphisms:
                    try:
                        _drv_h, dep_l, st_l, expr_fn = _synthesize_producer_helper(
                            morphisms=morphisms, lattice=lattice, driver=self
                        )
                        recv_expr = expr_fn(recv_carrier, depth=0, visiting=set(), refinement=None, properties=None)
                        if recv_expr:
                            setup_parts.extend(dep_l)
                            setup_parts.extend(st_l)
                            setup_parts.append(f"_p_recv = {recv_expr}")
                            call_target = f"_p_recv.{fn_name}"
                        else:
                            return ContractProbeResult(verified=False, raised_error=f"no_receiver_constructor:{recv_carrier}")
                    except Exception as recv_exc:
                        return ContractProbeResult(verified=False, raised_error=f"receiver_synth_failed:{type(recv_exc).__name__}")
                else:
                    return ContractProbeResult(verified=False, raised_error="no_receiver_constructor")
            else:
                call_target = qname or f"{mod_name}.{fn_name}"
                # Ensure intermediate module/attribute chain resolves cleanly
                if len(q_parts) > 2:
                    setup_parts.append(f"import {mod_name}")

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
        if is_instance_method and not req_params:
            profiles = [{}]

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
            f"        try:\n            _ret = {call_target}(**_args)\n        except TypeError:\n            _ret = {call_target}(*_args.values())",
            "        _p_ok = True",
            "        _p_ret_type = type(_ret).__name__.lower()",
            "        _p_mutated = sorted(_k for _k in _args if not _p_eq(_args[_k], _snaps[_k]))",
            "        _p_err = None",
            "        break",
            "    except Exception as _exc:",
            "        _p_err = f'{type(_exc).__name__}: {_exc}'",
            f"print({PROBE_MARKER!r} + _p_json.dumps({{",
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
