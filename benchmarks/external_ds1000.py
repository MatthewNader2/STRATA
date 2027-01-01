#!/usr/bin/env python3
"""
benchmarks/external_ds1000.py - Neutral External Execution Benchmark (DS-1000).

Evaluates STRATA (Profile E + Reranker) vs. matched Pure and RAG-SKILL.md GGUF
baselines on an evenly stratified execution slice of DS-1000 (`xlangai/DS-1000`)
covering Numpy, Pandas, Sklearn, and Matplotlib.

Strict honesty rules:
  - Execution pass against official DS-1000 `test_execution(solution)` is required
    for `passed=True` and `acceptable=True`.
  - Clean STRATA refusals outside its loaded morphism basis are recorded explicitly
    as `OUT_OF_BASIS_REFUSAL` (`acceptable=False`), never inflated as passes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.domain_coverage import (  # noqa: E402
    extract_ds1000_required_domains,
    generate_expansion_ledger_markdown,
    is_task_basis_complete,
    load_universe_api_symbols,
    load_universe_import_tokens,
)
from benchmarks.evaluators import (  # noqa: E402
    extract_code_clean,
    read_cpu_times,
    read_gpu_vram_mb,
    read_proc_mem_mb,
    run_confined_python_script,
)
from benchmarks.process_telemetry import (  # noqa: E402
    ProcessResourceMonitor,
    compute_run_summary,
    sanitize_run_tag,
)
from benchmarks.run_local import LlamaTelemetry, _infer_params_b, infer_gguf_quant  # noqa: E402
from benchmarks.skill_docs import build_messages_for_arm  # noqa: E402

DS1000_HF_REPO = "xlangai/DS-1000"
DEFAULT_LIBS: Tuple[str, ...] = ("Numpy", "Pandas", "Sklearn", "Matplotlib")


def _even_indices(total: int, count: int) -> List[int]:
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    out: List[int] = []
    seen = set()
    for i in range(count):
        idx = min(total - 1, int(i * total / count))
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


_UNIVERSE_CALL_CARRIERS_CACHE: Dict[str, Dict[str, str]] = {}


def _extract_template_callees(code_template: str) -> List[str]:
    """Extract top-level RHS call target names from a morphism code_template via AST."""
    tpl = str(code_template or "").strip()
    if not tpl:
        return []
    masked = re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", r"__slot_\1__", tpl)
    try:
        tree = ast.parse(masked)
    except SyntaxError:
        return []
    callees: List[str] = []
    for st in tree.body:
        root: Optional[ast.AST] = None
        if isinstance(st, ast.Assign):
            root = st.value
        elif isinstance(st, ast.AnnAssign):
            root = st.value
        elif isinstance(st, ast.Expr):
            root = st.value
        elif isinstance(st, ast.Return):
            root = st.value
        if isinstance(root, ast.Call):
            fn = root.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name:
                callees.append(name)
    return callees


def _get_universe_call_carriers(modules_dir: Optional[Path] = None) -> Dict[str, str]:
    """Derive unambiguous callee -> codomain carrier mappings dynamically from module manifests."""
    mod_dir = Path(modules_dir) if modules_dir is not None else (ROOT_DIR / "modules")
    key = str(mod_dir.resolve()) if mod_dir.exists() else str(mod_dir)
    cached = _UNIVERSE_CALL_CARRIERS_CACHE.get(key)
    if cached is not None:
        return cached
    counts: Dict[str, Dict[str, int]] = {}
    if mod_dir.is_dir():
        for path in sorted(mod_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            morphisms = data.get("morphisms") if isinstance(data, dict) else None
            if not isinstance(morphisms, list):
                continue
            for m in morphisms:
                if not isinstance(m, dict):
                    continue
                sig = m.get("signature") if isinstance(m.get("signature"), dict) else m
                cod = sig.get("codomain") if isinstance(sig, dict) else None
                if isinstance(cod, dict):
                    cod_list = list(cod.values())
                elif isinstance(cod, list):
                    cod_list = cod
                else:
                    continue
                if not cod_list:
                    continue
                cod_carriers = [
                    str(s.get("carrier") or "").strip()
                    for s in cod_list
                    if isinstance(s, dict) and str(s.get("carrier") or "").strip()
                ]
                if not cod_carriers:
                    continue
                out_carrier = (
                    cod_carriers[0]
                    if len(cod_carriers) == 1
                    else f"tuple[{', '.join(cod_carriers)}]"
                )
                if out_carrier.lower() == "any":
                    continue
                tpls: List[str] = []
                main_tpl = str(m.get("code_template") or "").strip()
                if main_tpl:
                    tpls.append(main_tpl)
                alt_tpls = m.get("code_templates")
                if isinstance(alt_tpls, dict):
                    for alt_v in alt_tpls.values():
                        alt_s = str(alt_v or "").strip()
                        if alt_s and alt_s not in tpls:
                            tpls.append(alt_s)
                for tpl in tpls:
                    for callee in _extract_template_callees(tpl):
                        bucket = counts.setdefault(callee, {})
                        bucket[out_carrier] = bucket.get(out_carrier, 0) + 1
    out: Dict[str, str] = {}
    for callee, carrier_counts in counts.items():
        ranked = sorted(carrier_counts.items(), key=lambda kv: -kv[1])
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            out[callee] = ranked[0][0]
    _UNIVERSE_CALL_CARRIERS_CACHE[key] = out
    return out


def _simplify_type_expr(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        head = _simplify_type_expr(node.value)
        if not head:
            return None
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            args = [_simplify_type_expr(el) or "any" for el in sl.elts]
        else:
            args = [_simplify_type_expr(sl) or "any"]
        return f"{head}[{', '.join(args)}]"
    return None


def _infer_ast_rhs_carrier(
    node: ast.AST,
    env: Optional[Dict[str, str]] = None,
    *,
    call_carriers: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    if isinstance(node, ast.Name) and env is not None:
        c = env.get(node.id)
        return c if (c and c != "any") else None
    if isinstance(node, ast.UnaryOp):
        return _infer_ast_rhs_carrier(node.operand, env, call_carriers=call_carriers)
    if isinstance(node, ast.BinOp):
        lc = _infer_ast_rhs_carrier(node.left, env, call_carriers=call_carriers)
        rc = _infer_ast_rhs_carrier(node.right, env, call_carriers=call_carriers)
        if lc and rc and lc != rc:
            from language_backend import get_active_language_backend
            backend = get_active_language_backend()
            if backend._is_numeric_carrier(rc) and not backend._is_numeric_carrier(lc):
                return lc
            if backend._is_numeric_carrier(lc) and not backend._is_numeric_carrier(rc):
                return rc
        return lc or rc
    if isinstance(node, ast.Constant):
        from language_backend import get_active_language_backend
        backend = get_active_language_backend()
        inferred = backend.infer_value_carrier(node.value)
        return None if inferred == "any" else inferred
    if isinstance(node, ast.List):
        elem_cs = {_infer_ast_rhs_carrier(el, env, call_carriers=call_carriers) for el in node.elts}
        elem_cs.discard(None)
        if len(elem_cs) == 1:
            return f"list[{next(iter(elem_cs))}]"
        return "list"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Dict):
        return "dict"
    if isinstance(node, ast.Call):
        fn = node.func
        callee = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        cmap = call_carriers if call_carriers is not None else _get_universe_call_carriers()
        if callee in cmap:
            return cmap[callee]
        if isinstance(fn, ast.Attribute):
            return _infer_ast_rhs_carrier(fn.value, env, call_carriers=call_carriers)
    return None


def _extract_raw_code_spans_from_prompt(prompt: str) -> List[str]:
    """Return raw text of all `<code>...</code>` (including unclosed trailing solution stubs at prompt EOF)."""
    spans: List[str] = []
    pos = 0
    low = prompt.lower()
    while True:
        start = low.find("<code>", pos)
        if start == -1:
            break
        end = low.find("</code>", start + 6)
        if end == -1:
            raw = prompt[start + 6 :]
            if raw.strip():
                spans.append(raw)
            break
        raw = prompt[start + 6 : end]
        if raw.strip():
            spans.append(raw)
        pos = end + 7
    if not spans and any(m in prompt for m in ("SOLUTION START", "BEGIN SOLUTION", "# put your solution")):
        spans.append(prompt)
    return spans


def _extract_code_blocks_from_prompt(prompt: str) -> List[str]:
    blocks: List[str] = []
    for raw in _extract_raw_code_spans_from_prompt(prompt):
        cut = len(raw)
        for marker in ("BEGIN SOLUTION", "SOLUTION START", "# put your solution"):
            idx = raw.find(marker)
            if idx != -1 and idx < cut:
                cut = idx
        snippet = raw[:cut].strip()
        if snippet:
            blocks.append(snippet)
    return blocks


def _parse_snippet_tolerant(src: str) -> Optional[ast.Module]:
    for cand in (src, src + "\n    pass\n", src + "\npass\n"):
        try:
            return ast.parse(cand)
        except SyntaxError:
            continue
    return None


def extract_ds1000_function_body_spec(prompt: str) -> Tuple[Optional[str], List[str], Dict[str, Any], bool]:
    """
    Detector for DS-1000 function-body insertion prompts (e.g. `def f(a = example_a, power = 5):\\n ### BEGIN SOLUTION`).
    Returns `(fn_name, fn_params, fn_defaults, is_body_insert)`.
    """
    for raw in _extract_raw_code_spans_from_prompt(str(prompt or "")):
        has_sol_marker = any(m in raw for m in ("BEGIN SOLUTION", "SOLUTION START", "# return the solution"))
        if not has_sol_marker:
            continue
        cut = len(raw)
        for marker in ("BEGIN SOLUTION", "SOLUTION START"):
            idx = raw.find(marker)
            if idx != -1 and idx < cut:
                cut = idx
        head = raw[:cut].rstrip()
        tree = _parse_snippet_tolerant(head)
        if tree is None:
            continue
        fn_defs = [nd for nd in tree.body if isinstance(nd, ast.FunctionDef)]
        if not fn_defs:
            continue
        fn_node = fn_defs[-1]
        if fn_node.lineno <= 0:
            continue
        pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
        kw_args = list(fn_node.args.kwonlyargs)
        params = [a.arg for a in pos_args + kw_args]
        defaults: Dict[str, Any] = {}
        n_defs = len(fn_node.args.defaults)
        if n_defs > 0:
            for arg_n, def_n in zip(pos_args[-n_defs:], fn_node.args.defaults):
                try:
                    defaults[arg_n.arg] = ast.literal_eval(def_n)
                except Exception:
                    pass
        for arg_n, def_n in zip(kw_args, fn_node.args.kw_defaults):
            if def_n is not None:
                try:
                    defaults[arg_n.arg] = ast.literal_eval(def_n)
                except Exception:
                    pass
        return fn_node.name, params, defaults, True
    return None, [], {}, False


def format_ds1000_solution_for_context(code: str, prompt: str) -> str:
    """
    If `prompt` requests a function body (`[insert]` inside `def <fn>(...):`), unwrap any
    top-level `def <fn>` wrapper or indent statements so the candidate compiles inside `exec_context`.
    """
    src = str(code or "").strip()
    if not src:
        return src
    fn_name, _, _, is_body = extract_ds1000_function_body_spec(prompt)
    if not is_body:
        return src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "\n".join("    " + ln if ln.strip() else "" for ln in src.splitlines())

    body_lines: List[str] = []
    target_fn: Optional[ast.FunctionDef] = None
    for nd in tree.body:
        if isinstance(nd, ast.FunctionDef) and (not fn_name or nd.name == fn_name):
            target_fn = nd
    if target_fn is not None:
        for nd in tree.body:
            if isinstance(nd, (ast.Import, ast.ImportFrom)):
                seg = ast.get_source_segment(src, nd) or ast.unparse(nd)
                for ln in seg.splitlines():
                    body_lines.append("    " + ln if ln.strip() else "")
        for st in target_fn.body:
            seg = ast.get_source_segment(src, st) or ast.unparse(st)
            raw_lines = seg.splitlines()
            min_ind = min((len(ln) - len(ln.lstrip()) for ln in raw_lines if ln.strip()), default=0)
            for ln in raw_lines:
                stripped = ln[min_ind:] if len(ln) >= min_ind else ln.lstrip()
                body_lines.append("    " + stripped if stripped.strip() else "")
        return "\n".join(body_lines)

    return "\n".join("    " + ln if ln.strip() else "" for ln in src.splitlines())


def extract_ds1000_initial_context(code_context: str, prompt: str = "") -> Dict[str, str]:
    """
    AST extractor for DS-1000 pre-bound open-context variables (Gamma_0).
    Inspects ONLY `prompt` `<code>` blocks; NEVER reads or inspects `code_context`.
    """
    del code_context
    prompt_blocks = _extract_code_blocks_from_prompt(str(prompt or ""))
    sources: List[Tuple[str, bool]] = [(blk, True) for blk in prompt_blocks]

    fn_name_body, _, _, is_fn_body = extract_ds1000_function_body_spec(str(prompt or ""))
    harness_reserved = {"exec_context", "test_input", "expected_result", "ans"}
    gamma0: Dict[str, str] = {}
    fn_default_aliases: List[Tuple[str, str]] = []
    pure_const_vars: Set[str] = set()
    consumed_in_setup: Set[str] = set()

    def _is_pure_const_literal(node: Optional[ast.AST]) -> bool:
        if node is None:
            return False
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return all(_is_pure_const_literal(el) for el in node.elts)
        if isinstance(node, ast.Dict):
            return all(
                k is not None and _is_pure_const_literal(k) and _is_pure_const_literal(v)
                for k, v in zip(node.keys, node.values)
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return _is_pure_const_literal(node.operand)
        return False
    for src, allow_solve in sources:
        tree = _parse_snippet_tolerant(src)
        if tree is None:
            continue
        stmts: List[ast.stmt] = []
        extra_fn_params: List[str] = []
        for node in tree.body:
            if allow_solve and isinstance(node, ast.FunctionDef) and (
                node.name == "solve" or (is_fn_body and fn_name_body and node.name == fn_name_body)
            ):
                pos_a = list(node.args.posonlyargs) + list(node.args.args)
                kw_a = list(node.args.kwonlyargs)
                for arg_n in pos_a + kw_a:
                    extra_fn_params.append(arg_n.arg)
                n_def = len(node.args.defaults)
                if n_def > 0:
                    for arg_n, def_n in zip(pos_a[-n_def:], node.args.defaults):
                        if isinstance(def_n, ast.Name) and def_n.id not in harness_reserved:
                            fn_default_aliases.append((arg_n.arg, def_n.id))
                for arg_n, def_n in zip(kw_a, node.args.kw_defaults):
                    if isinstance(def_n, ast.Name) and def_n.id not in harness_reserved:
                        fn_default_aliases.append((arg_n.arg, def_n.id))
                stmts.extend(node.body)
            elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmts.append(node)
        for p_name in extra_fn_params:
            if p_name and p_name not in harness_reserved:
                gamma0.setdefault(p_name, "any")
        for st in stmts:
            for nd_l in ast.walk(st):
                if isinstance(nd_l, ast.Call):
                    for arg_c in nd_l.args:
                        for sub_l in ast.walk(arg_c):
                            if isinstance(sub_l, ast.Name) and isinstance(sub_l.ctx, ast.Load):
                                consumed_in_setup.add(sub_l.id)
                    for kw_c in nd_l.keywords:
                        for sub_l in ast.walk(kw_c.value):
                            if isinstance(sub_l, ast.Name) and isinstance(sub_l.ctx, ast.Load):
                                consumed_in_setup.add(sub_l.id)
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                if st.target.id in harness_reserved:
                    continue
                if _is_pure_const_literal(st.value):
                    pure_const_vars.add(st.target.id)
                car = _simplify_type_expr(st.annotation)
                if not car and st.value is not None:
                    car = _infer_ast_rhs_carrier(st.value, gamma0)
                if car:
                    gamma0.setdefault(st.target.id, car)
            elif isinstance(st, ast.Assign) and st.value is not None:
                inferred = _infer_ast_rhs_carrier(st.value, gamma0)
                rhs_is_const = _is_pure_const_literal(st.value)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        if tgt.id in harness_reserved:
                            continue
                        if rhs_is_const:
                            pure_const_vars.add(tgt.id)
                        else:
                            pure_const_vars.discard(tgt.id)
                        gamma0.setdefault(tgt.id, inferred or "any")
                    elif isinstance(tgt, ast.Tuple):
                        if len(tgt.elts) == 2 and inferred == "tuple[Figure, Axes]":
                            if isinstance(tgt.elts[0], ast.Name) and tgt.elts[0].id not in harness_reserved:
                                gamma0.setdefault(tgt.elts[0].id, "Figure")
                            if isinstance(tgt.elts[1], ast.Name) and tgt.elts[1].id not in harness_reserved:
                                gamma0.setdefault(tgt.elts[1].id, "Axes")
                        else:
                            for el in tgt.elts:
                                if isinstance(el, ast.Name) and el.id not in harness_reserved:
                                    gamma0.setdefault(el.id, "any")
            elif isinstance(st, ast.Assert) and isinstance(st.test, ast.Compare):
                # Recognize `assert type(X) == np.ndarray` in DS-1000 setup blocks
                lhs_n = st.test.left
                if (
                    isinstance(lhs_n, ast.Call)
                    and isinstance(lhs_n.func, ast.Name)
                    and lhs_n.func.id == "type"
                    and len(lhs_n.args) == 1
                    and isinstance(lhs_n.args[0], ast.Name)
                    and len(st.test.comparators) == 1
                ):
                    t_car = _simplify_type_expr(st.test.comparators[0])
                    if t_car and lhs_n.args[0].id not in harness_reserved:
                        gamma0[lhs_n.args[0].id] = t_car
    for param_nm, src_fix_nm in fn_default_aliases:
        if src_fix_nm in gamma0 and (gamma0.get(param_nm, "any") == "any"):
            gamma0[param_nm] = gamma0[src_fix_nm]
        if is_fn_body and src_fix_nm in gamma0 and src_fix_nm != param_nm:
            gamma0.pop(src_fix_nm, None)
    if any(k not in pure_const_vars for k in gamma0):
        for k_drop in list(pure_const_vars & consumed_in_setup):
            gamma0.pop(k_drop, None)
    return gamma0


def extract_ds1000_target_var(prompt: str) -> Optional[str]:
    """Extractor for declared DS-1000 deliverable variable (`x = ... # put solution` or backtick prose)."""
    text = str(prompt or "")
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if "# put solution" in s and "=" in s:
            lhs = s.split("=", 1)[0].strip()
            if lhs.isidentifier():
                return lhs
    tail = text.rsplit("</code>", 1)[-1] if "</code>" in text else text
    tail = tail.split("BEGIN SOLUTION", 1)[0]
    m = re.search(r"\b(?:put|store|save)\b[^`\n]{0,40}\bin\s+`([A-Za-z_][A-Za-z0-9_]*)`", tail, flags=re.IGNORECASE)
    if m and m.group(1).isidentifier():
        return m.group(1)
    return None


def extract_ds1000_initial_env(code_context: str, prompt: str = "") -> Dict[str, Any]:
    """Upgrade DS-1000 AST-inferred Gamma_0 carriers with observable 1D vector rank/dtype when explicit."""
    try:
        from src.coercion_graph import ObjectSignature
    except ImportError:
        from coercion_graph import ObjectSignature

    gamma0 = extract_ds1000_initial_context("", prompt)
    snippets: List[str] = _extract_code_blocks_from_prompt(str(prompt or ""))

    fn_name_body, _, _, is_fn_body = extract_ds1000_function_body_spec(str(prompt or ""))
    rank1_vars = set()
    ctor_vars: Dict[str, str] = {}
    fitted_vars: Set[str] = set()
    schema_present: Dict[str, List[str]] = {}
    schema_exact: Dict[str, bool] = {}
    schema_absent: Dict[str, List[str]] = {}

    def _lit_str_keys(node: Optional[ast.AST]) -> Optional[List[str]]:
        if node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, (ast.List, ast.Tuple)):
            vals: List[str] = []
            for el in node.elts:
                if not (isinstance(el, ast.Constant) and isinstance(el.value, str)):
                    return None
                vals.append(el.value)
            return vals
        if isinstance(node, ast.Dict):
            if any(k is None for k in node.keys):
                return None
            vals_d: List[str] = []
            for k in node.keys:
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    return None
                vals_d.append(k.value)
            return vals_d
        return None

    def _record_drop(var_name: str, dropped_keys: List[str]) -> None:
        if not dropped_keys:
            return
        pres = schema_present.setdefault(var_name, [])
        schema_present[var_name] = [k for k in pres if k not in dropped_keys]
        ab = schema_absent.setdefault(var_name, [])
        for dk in dropped_keys:
            if dk not in ab:
                ab.append(dk)

    for src in snippets:
        tree = _parse_snippet_tolerant(src)
        if tree is None:
            continue
        top_stmts: List[ast.stmt] = [
            nd for nd in tree.body if not isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for nd in tree.body:
            if isinstance(nd, ast.FunctionDef) and (
                nd.name == "solve" or (is_fn_body and fn_name_body and nd.name == fn_name_body)
            ):
                top_stmts.extend(nd.body)
        for st in top_stmts:
            if isinstance(st, ast.Assign):
                if isinstance(st.value, ast.Dict):
                    dk = _lit_str_keys(st.value)
                    if dk is not None:
                        for tgt in st.targets:
                            if isinstance(tgt, ast.Name) and tgt.id in gamma0:
                                schema_present[tgt.id] = list(dict.fromkeys(dk))
                                schema_exact[tgt.id] = True
                                schema_absent[tgt.id] = []
                elif len(st.targets) == 1 and isinstance(st.targets[0], ast.Subscript):
                    sub_t = st.targets[0]
                    if isinstance(sub_t.value, ast.Name) and sub_t.value.id in gamma0:
                        ik = _lit_str_keys(sub_t.slice)
                        if ik:
                            vn = sub_t.value.id
                            pres = schema_present.setdefault(vn, [])
                            for k_i in ik:
                                if k_i not in pres:
                                    pres.append(k_i)
                            if vn in schema_absent:
                                schema_absent[vn] = [k for k in schema_absent[vn] if k not in ik]
            elif isinstance(st, ast.Delete):
                for td in st.targets:
                    if isinstance(td, ast.Subscript) and isinstance(td.value, ast.Name) and td.value.id in gamma0:
                        dk = _lit_str_keys(td.slice)
                        if dk:
                            _record_drop(td.value.id, dk)
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
                fn = st.value.func
                callee = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                is_1d = callee in ("arange", "linspace") or (
                    callee in ("randn", "rand", "zeros", "ones", "empty")
                    and len(st.value.args) == 1
                    and isinstance(st.value.args[0], ast.Constant)
                    and isinstance(st.value.args[0].value, int)
                )
                if is_1d:
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in gamma0:
                            rank1_vars.add(tgt.id)
                elif callee == "DataFrame":
                    kw_m = {kw.arg: kw.value for kw in st.value.keywords if kw.arg}
                    df_keys = _lit_str_keys(kw_m.get("columns"))
                    if df_keys is None:
                        df_keys = _lit_str_keys(kw_m.get("data"))
                    if df_keys is None and st.value.args:
                        df_keys = _lit_str_keys(st.value.args[0])
                    if df_keys is not None:
                        for tgt in st.targets:
                            if isinstance(tgt, ast.Name) and tgt.id in gamma0:
                                schema_present[tgt.id] = list(dict.fromkeys(df_keys))
                                schema_exact[tgt.id] = True
                                schema_absent[tgt.id] = []
                elif callee == "drop" and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    kw_m = {kw.arg: kw.value for kw in st.value.keywords if kw.arg}
                    is_col_drop = "columns" in kw_m
                    if not is_col_drop and "axis" in kw_m:
                        ax_n = kw_m["axis"]
                        if isinstance(ax_n, ast.Constant) and (ax_n.value == 1 or str(ax_n.value).lower() == "columns"):
                            is_col_drop = True
                    if is_col_drop:
                        dr_ks = _lit_str_keys(kw_m.get("columns")) or _lit_str_keys(kw_m.get("labels"))
                        if dr_ks is None and st.value.args:
                            dr_ks = _lit_str_keys(st.value.args[0])
                        if dr_ks:
                            for tgt in st.targets:
                                if isinstance(tgt, ast.Name) and tgt.id in gamma0:
                                    _record_drop(tgt.id, dr_ks)
                elif callee and callee[0].isupper():
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in gamma0:
                            ctor_vars[tgt.id] = callee
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                fn_e = st.value.func
                if (
                    isinstance(fn_e, ast.Attribute)
                    and fn_e.attr == "drop"
                    and isinstance(fn_e.value, ast.Name)
                    and fn_e.value.id in gamma0
                ):
                    kw_m = {kw.arg: kw.value for kw in st.value.keywords if kw.arg}
                    is_ip = isinstance(kw_m.get("inplace"), ast.Constant) and bool(kw_m["inplace"].value)
                    is_col_drop = "columns" in kw_m or (
                        isinstance(kw_m.get("axis"), ast.Constant)
                        and (kw_m["axis"].value == 1 or str(kw_m["axis"].value).lower() == "columns")
                    )
                    if is_ip and is_col_drop:
                        dr_ks = _lit_str_keys(kw_m.get("columns")) or _lit_str_keys(kw_m.get("labels"))
                        if dr_ks is None and st.value.args:
                            dr_ks = _lit_str_keys(st.value.args[0])
                        if dr_ks:
                            _record_drop(fn_e.value.id, dr_ks)
            for sub in ast.walk(st):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in ("fit", "fit_transform", "fit_predict")
                    and isinstance(sub.func.value, ast.Name)
                ):
                    fitted_vars.add(sub.func.value.id)

    env_out: Dict[str, Any] = {}
    for k, car in gamma0.items():
        has_row_meta = bool(schema_present.get(k) or schema_exact.get(k) or schema_absent.get(k))
        row_props: Tuple[Tuple[str, Any], ...] = ()
        if has_row_meta:
            row_props = (
                ("absent_keys", tuple(schema_absent.get(k, ()))),
                ("schema_keys", tuple(schema_present.get(k, ()))),
                ("schema_keys_exact", bool(schema_exact.get(k, False))),
            )
        if k in rank1_vars and car == "ndarray":
            props_r = tuple(sorted(dict((("dtype", "float64"), ("rank", 1)) + row_props).items(), key=lambda kv: kv[0]))
            env_out[k] = ObjectSignature(carrier="ndarray", properties=props_r, property_polymorphic=False)
        elif k in ctor_vars and k not in fitted_vars and car == "any":
            env_out[k] = ObjectSignature(carrier=ctor_vars[k], typestate="uninitialized", properties=row_props, property_polymorphic=not has_row_meta)
        elif has_row_meta:
            env_out[k] = ObjectSignature(carrier=car, properties=row_props, property_polymorphic=False)
        else:
            env_out[k] = car
    # Upgrade 7: Safe isolated subprocess probe of prompt-only setup snippets (NEVER code_context!)
    _unsafe_mods = {"os", "subprocess", "sys", "urllib", "requests", "socket", "shutil", "pathlib", "pickle"}
    probe_lines: List[str] = []
    for src in snippets:
        tree_p = _parse_snippet_tolerant(src)
        if tree_p is None:
            continue
        safe_blk = True
        for nd_p in ast.walk(tree_p):
            if isinstance(nd_p, ast.Import):
                if any(al.name.split(".", 1)[0] in _unsafe_mods for al in nd_p.names):
                    safe_blk = False
                    break
            elif isinstance(nd_p, ast.ImportFrom):
                if (nd_p.module or "").split(".", 1)[0] in _unsafe_mods:
                    safe_blk = False
                    break
            elif isinstance(nd_p, ast.Call):
                fn_p = nd_p.func
                c_p = fn_p.attr if isinstance(fn_p, ast.Attribute) else (fn_p.id if isinstance(fn_p, ast.Name) else "")
                if c_p in _UNSAFE_OR_EXTERNAL_IO_CALLS or c_p in ("eval", "exec", "compile", "__import__", "input"):
                    safe_blk = False
                    break
        if safe_blk:
            probe_lines.append(src)

    if probe_lines and env_out:
        import subprocess as _sp
        _probe_script = (
            "import json\n"
            "ns = {}\n"
            f"exec({chr(10).join(probe_lines)!r}, ns)\n"
            "out = {}\n"
            "for k, v in ns.items():\n"
            "    if k.startswith('_'): continue\n"
            "    tname = type(v).__name__\n"
            "    info = {'carrier': tname}\n"
            "    if tname == 'DataFrame' and hasattr(v, 'columns'):\n"
            "        info['columns'] = [str(c) for c in list(v.columns)]\n"
            "    elif tname == 'dict':\n"
            "        info['keys'] = [str(ck) for ck in v.keys() if isinstance(ck, str)]\n"
            "        info['keys_exact'] = all(isinstance(ck, str) for ck in v.keys())\n"
            "    elif tname == 'ndarray' and hasattr(v, 'ndim'):\n"
            "        info['rank'] = int(v.ndim)\n"
            "        info['dtype'] = str(getattr(v, 'dtype', ''))\n"
            "    out[k] = info\n"
            "print(json.dumps(out))\n"
        )
        try:
            proc = _sp.run(
                [sys.executable, "-I", "-c", _probe_script],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                last_line = proc.stdout.strip().splitlines()[-1]
                probed = json.loads(last_line)
                if isinstance(probed, dict):
                    for k, info in probed.items():
                        if k not in env_out or not isinstance(info, dict):
                            continue
                        p_car = str(info.get("carrier") or "").strip()
                        if not p_car or p_car in ("module", "type", "function", "builtin_function_or_method"):
                            continue
                        cur_val = env_out[k]
                        cur_car = cur_val.carrier if isinstance(cur_val, ObjectSignature) else str(cur_val)
                        cur_props = dict(cur_val.properties) if isinstance(cur_val, ObjectSignature) else {}
                        if cur_car in ("any", ""):
                            cur_car = p_car
                        if p_car == "DataFrame" and isinstance(info.get("columns"), list):
                            cur_props["schema_keys"] = tuple(info["columns"])
                            cur_props["schema_keys_exact"] = True
                            cur_props.setdefault("absent_keys", ())
                        elif p_car == "dict" and info.get("keys_exact") and isinstance(info.get("keys"), list):
                            cur_props["schema_keys"] = tuple(info["keys"])
                            cur_props["schema_keys_exact"] = True
                            cur_props.setdefault("absent_keys", ())
                        elif p_car == "ndarray" and "rank" in info:
                            cur_props["rank"] = int(info["rank"])
                            if info.get("dtype"):
                                cur_props["dtype"] = str(info["dtype"])
                        if cur_props:
                            env_out[k] = ObjectSignature(
                                carrier=cur_car,
                                typestate=(cur_val.typestate if isinstance(cur_val, ObjectSignature) else "any"),
                                properties=tuple(sorted(cur_props.items(), key=lambda kv: kv[0])),
                                property_polymorphic=False,
                            )
                        else:
                            env_out[k] = cur_car
        except Exception:
            pass

    # Upgrade 2: Prompt-prose ast.literal_eval fallback for variables still typed 'any' (NEVER code_context!)
    unresolved_any = {
        k
        for k, v in env_out.items()
        if (v.carrier if isinstance(v, ObjectSignature) else str(v)) in ("any", "")
    }
    if unresolved_any and prompt:
        def _carrier_from_literal(val: Any) -> str:
            if isinstance(val, bool):
                return "bool"
            if isinstance(val, int):
                return "int"
            if isinstance(val, float):
                return "float"
            if isinstance(val, str):
                return "str"
            if isinstance(val, list):
                if not val:
                    return "list"
                elem_cars = {_carrier_from_literal(el) for el in val}
                if len(elem_cars) == 1:
                    return f"list[{next(iter(elem_cars))}]"
                if elem_cars <= {"int", "float"}:
                    return "list[float]"
                return "list"
            if isinstance(val, tuple):
                return "tuple"
            if isinstance(val, dict):
                return "dict"
            return "any"

        prose_only = re.sub(r"<code>.*?</code>", " ", str(prompt), flags=re.DOTALL | re.IGNORECASE)
        for line in prose_only.splitlines():
            s_ln = line.strip()
            if "=" not in s_ln:
                continue
            lhs_raw, rhs_raw = s_ln.split("=", 1)
            lhs_id = lhs_raw.strip()
            if lhs_id not in unresolved_any:
                continue
            rhs_clean = rhs_raw.strip().rstrip(".")
            try:
                assign_mod = ast.parse(f"{lhs_id} = {rhs_clean}", mode="exec")
            except SyntaxError:
                continue
            if (
                len(assign_mod.body) != 1
                or not isinstance(assign_mod.body[0], ast.Assign)
                or len(assign_mod.body[0].targets) != 1
            ):
                continue
            try:
                lit_val = ast.literal_eval(assign_mod.body[0].value)
            except Exception:
                continue
            inf_car = _carrier_from_literal(lit_val)
            if inf_car in ("any", ""):
                continue
            if isinstance(lit_val, dict) and all(isinstance(dk, str) for dk in lit_val.keys()):
                d_props = (
                    ("absent_keys", ()),
                    ("schema_keys", tuple(str(dk) for dk in lit_val.keys())),
                    ("schema_keys_exact", True),
                )
                env_out[lhs_id] = ObjectSignature(
                    carrier="dict",
                    properties=d_props,
                    property_polymorphic=False,
                )
            else:
                env_out[lhs_id] = ObjectSignature(carrier=inf_car) if inf_car != "any" else inf_car
            unresolved_any.discard(lhs_id)
    return env_out


_UNSAFE_OR_EXTERNAL_IO_CALLS: Tuple[str, ...] = (
    "open",
    "read_csv",
    "read_json",
    "read_parquet",
    "read_excel",
    "load_dataset",
    "system",
    "popen",
    "urlopen",
)


def extract_ds1000_function_body_locals(prompt: str) -> List[str]:
    """Extract local variable names assigned inside the target `def <fn>(...):` header before `BEGIN SOLUTION`."""
    fn_name_b, _, _, is_fn_b = extract_ds1000_function_body_spec(str(prompt or ""))
    if not is_fn_b:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for blk in _extract_code_blocks_from_prompt(str(prompt or "")):
        tree = _parse_snippet_tolerant(blk)
        if tree is None:
            continue
        for nd in tree.body:
            if isinstance(nd, ast.Import):
                for al in nd.names:
                    bn = (al.asname or al.name.split(".", 1)[0]).strip()
                    if bn and bn not in seen:
                        seen.add(bn)
                        out.append(bn)
            elif isinstance(nd, ast.ImportFrom):
                for al in nd.names:
                    bn = (al.asname or al.name).strip()
                    if bn and bn != "*" and bn not in seen:
                        seen.add(bn)
                        out.append(bn)
            elif isinstance(nd, ast.FunctionDef) and (not fn_name_b or nd.name == fn_name_b):
                for st in nd.body:
                    if isinstance(st, (ast.Assign, ast.AnnAssign)):
                        tgts = st.targets if isinstance(st, ast.Assign) else [st.target]
                        for tgt in tgts:
                            if isinstance(tgt, ast.Name) and tgt.id not in seen:
                                seen.add(tgt.id)
                                out.append(tgt.id)
    return out


def extract_ds1000_formal_setup_witness(
    prompt: str,
    target_var: Optional[str],
    *,
    function_name: Optional[str] = None,
    function_params: Sequence[str] = (),
    function_defaults: Optional[Dict[str, Any]] = None,
    is_function_body: bool = False,
) -> Optional[Tuple[str, str]]:
    """
    Build a formal crash-freedom `(setup_prefix, post_assert)` witness purely from
    self-contained `<code>...</code>` setup blocks in `prompt` (never `code_context` or prose).
    Returns `None` when setup relies on external fixtures (e.g. `load_data()`), file/network I/O,
    or unparsable stubs.
    """
    blocks = _extract_code_blocks_from_prompt(str(prompt or ""))
    if not blocks:
        return None
    raw_lines: List[str] = []
    for blk in blocks:
        for ln in blk.splitlines():
            if "# put solution" in ln or "# return the solution" in ln:
                continue
            raw_lines.append(ln)
    setup_src = "\n".join(raw_lines).strip()
    if not setup_src:
        return None
    tree = _parse_snippet_tolerant(setup_src)
    if tree is None:
        return None

    kept_stmts: List[ast.stmt] = []
    name_defaults: Dict[str, str] = {}
    defined_names: Set[str] = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_function_body and (
            not function_name or st.name == function_name
        ):
            pos_a = list(st.args.posonlyargs) + list(st.args.args)
            n_def = len(st.args.defaults)
            if n_def > 0:
                for arg_n, def_n in zip(pos_a[-n_def:], st.args.defaults):
                    if isinstance(def_n, ast.Name):
                        name_defaults[arg_n.arg] = def_n.id
            for arg_n, def_n in zip(st.args.kwonlyargs, st.args.kw_defaults):
                if isinstance(def_n, ast.Name):
                    name_defaults[arg_n.arg] = def_n.id
            continue
        for nd in ast.walk(st):
            if isinstance(nd, ast.Import):
                for alias in nd.names:
                    defined_names.add((alias.asname or alias.name.split(".", 1)[0]).strip())
            elif isinstance(nd, ast.ImportFrom):
                for alias in nd.names:
                    defined_names.add((alias.asname or alias.name).strip())
            elif isinstance(nd, (ast.Assign, ast.AnnAssign)):
                targets = nd.targets if isinstance(nd, ast.Assign) else [nd.target]
                for tgt in targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name):
                            defined_names.add(sub.id)
            elif isinstance(nd, ast.FunctionDef):
                defined_names.add(nd.name)
        kept_stmts.append(st)

    for st in kept_stmts:
        for nd in ast.walk(st):
            if isinstance(nd, ast.Call):
                fn = nd.func
                if isinstance(fn, ast.Name):
                    if fn.id in _UNSAFE_OR_EXTERNAL_IO_CALLS or fn.id not in defined_names:
                        return None
                elif isinstance(fn, ast.Attribute) and fn.attr in _UNSAFE_OR_EXTERNAL_IO_CALLS:
                    return None

    setup_lines: List[str] = []
    if any(tok in setup_src for tok in ("matplotlib", "plt")):
        setup_lines.append("import matplotlib\nmatplotlib.use('Agg')")
    if kept_stmts:
        setup_lines.append("\n".join(ast.unparse(st) for st in kept_stmts))
    setup_prefix = "\n".join(ln for ln in setup_lines if ln.strip()).strip()
    if not setup_prefix:
        return None

    fn_defs = dict(function_defaults or {})
    if is_function_body and function_name and function_name.isidentifier():
        if all(p in fn_defs or p in defined_names or (p in name_defaults and name_defaults[p] in defined_names) for p in function_params):
            call_args: List[str] = []
            for p in function_params:
                if p in fn_defs:
                    call_args.append(f"{p}={repr(fn_defs[p])}")
                elif p in name_defaults and name_defaults[p] in defined_names:
                    call_args.append(f"{p}={name_defaults[p]}")
                elif p in defined_names:
                    call_args.append(f"{p}={p}")
            post_assert = (
                f"try:\n"
                f"    _fn_ref = {function_name}\n"
                f"except NameError:\n"
                f"    _fn_ref = None\n"
                f"if callable(_fn_ref):\n"
                f"    _fn_ref({', '.join(call_args)})"
            )
        else:
            post_assert = "pass"
    elif target_var and target_var.isidentifier():
        post_assert = f"assert {target_var} is not None"
    else:
        post_assert = "pass"
    return setup_prefix, post_assert


def _load_frozen_task_ids_file(path_str: str) -> List[str]:
    """Load an ordered frozen task ID list from a JSON array or newline-delimited text file."""
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Task IDs file not found: {p}")
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {p}")
        return [str(x).strip() for x in data if str(x).strip()]
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def load_ds1000_tasks(
    *,
    per_lib: int = 10,
    libs: Sequence[str] = DEFAULT_LIBS,
    cache_dir: Optional[Path] = None,
    filter_mode: str = "all",
    modules_dir: Optional[Path] = None,
    expansion_ledger_path: Optional[Path] = None,
    frozen_task_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Download/cache official xlangai/DS-1000 test.jsonl and evenly sample `per_lib` tasks per library."""
    from huggingface_hub import hf_hub_download

    dl_kwargs: Dict[str, Any] = {"repo_id": DS1000_HF_REPO, "repo_type": "dataset"}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        dl_kwargs["cache_dir"] = str(cache_dir)

    q_path = Path(hf_hub_download(filename="test.jsonl", **dl_kwargs))
    eff_mods_dir = Path(modules_dir or (ROOT_DIR / "modules"))
    loaded_tokens, _ = load_universe_import_tokens(eff_mods_dir)
    universe_apis = load_universe_api_symbols(eff_mods_dir) if filter_mode == "basis_complete" else set()
    all_raw_rows: List[Dict[str, Any]] = []
    with open(q_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_raw_rows.append(json.loads(line))

    if expansion_ledger_path is not None:
        ledger_md = generate_expansion_ledger_markdown(eff_mods_dir, ds1000_rows=all_raw_rows)
        Path(expansion_ledger_path).parent.mkdir(parents=True, exist_ok=True)
        Path(expansion_ledger_path).write_text(ledger_md, encoding="utf-8")

    want_frozen = [str(tid).strip() for tid in (frozen_task_ids or ()) if str(tid).strip()]
    if want_frozen:
        by_id: Dict[str, Dict[str, Any]] = {}
        for idx, row in enumerate(all_raw_rows):
            meta = row.get("metadata") or {}
            lib = str(meta.get("library") or "")
            reqs = extract_ds1000_required_domains(row)
            missing = sorted(r for r in reqs if r not in loaded_tokens)
            tid = f"ds1000_{lib.lower()}_{meta.get('problem_id', idx)}"
            by_id[tid] = {
                "id": tid,
                "group": f"ds1000_{lib.lower()}",
                "library": lib,
                "kind": "ds1000_exec",
                "expected": "synthesize",
                "domain_set": "default",
                "prompt": str(row.get("prompt") or ""),
                "code_context": str(row.get("code_context") or ""),
                "reference_code": str(row.get("reference_code") or ""),
                "required_domains": sorted(reqs),
                "missing_domains": missing,
            }
        return [by_id[tid] for tid in want_frozen if tid in by_id]

    by_lib: Dict[str, List[Dict[str, Any]]] = {str(lib): [] for lib in libs}
    for idx, row in enumerate(all_raw_rows):
        meta = row.get("metadata") or {}
        lib = str(meta.get("library") or "")
        if lib not in by_lib:
            continue
        reqs = extract_ds1000_required_domains(row)
        missing = sorted(r for r in reqs if r not in loaded_tokens)
        if filter_mode == "in_domain" and missing:
            continue
        if filter_mode == "basis_complete":
            ok_bc, _ = is_task_basis_complete(row, reqs, loaded_tokens, "reference_code", universe_apis)
            if not ok_bc:
                continue
        by_lib[lib].append(
            {
                "id": f"ds1000_{lib.lower()}_{meta.get('problem_id', idx)}",
                "group": f"ds1000_{lib.lower()}",
                "library": lib,
                "kind": "ds1000_exec",
                "expected": "synthesize",
                "domain_set": "default",
                "prompt": str(row.get("prompt") or ""),
                "code_context": str(row.get("code_context") or ""),
                "reference_code": str(row.get("reference_code") or ""),
                "required_domains": sorted(reqs),
                "missing_domains": missing,
            }
        )

    sampled: List[Dict[str, Any]] = []
    for lib in libs:
        pool = by_lib[str(lib)]
        for i in _even_indices(len(pool), per_lib):
            sampled.append(pool[i])
    return sampled


def evaluate_ds1000_code(
    candidate_code: str,
    task: Dict[str, Any],
    *,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    """Execute `candidate_code` inside the official DS-1000 `test_execution(solution)` harness."""
    code = str(candidate_code or "").strip("\r\n")
    if not code.strip():
        return {
            "status": "NO_CODE",
            "passed": False,
            "acceptable": False,
            "detail": "Empty candidate code",
        }
    fn_name, _, _, is_fn_body = extract_ds1000_function_body_spec(str(task.get("prompt") or ""))
    if not is_fn_body:
        try:
            compile(code, "<ds1000_candidate>", "exec")
        except SyntaxError as se:
            return {
                "status": "SYNTAX_ERROR",
                "passed": False,
                "acceptable": False,
                "detail": f"SyntaxError: {se.msg} (line {se.lineno})",
            }
    else:
        try:
            compile(f"def {fn_name or '_f'}():\n{code}\n", "<ds1000_candidate_body>", "exec")
        except SyntaxError as se:
            return {
                "status": "SYNTAX_ERROR",
                "passed": False,
                "acceptable": False,
                "detail": f"SyntaxError: {se.msg} (line {se.lineno})",
            }

    runner_src = (
        "import os, matplotlib\n"
        "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "matplotlib.use('Agg')\n"
        + str(task.get("code_context") or "")
        + "\n\n"
        + f"_SOL = {code!r}\n"
        + "test_execution(_SOL)\n"
    )
    rc, stdout, stderr, timed_out = run_confined_python_script(
        runner_src,
        timeout=float(timeout),
        mem_limit_mb=3072,
        tmp_prefix="ds1000_eval_",
    )
    if timed_out:
        return {
            "status": "TIMEOUT",
            "passed": False,
            "acceptable": False,
            "detail": f"DS-1000 test_execution timed out after {timeout}s",
        }

    if rc == 0:
        return {
            "status": "PASSED",
            "passed": True,
            "acceptable": True,
            "detail": "Official DS-1000 test_execution passed",
        }
    err_tail = (stderr + "\n" + stdout).strip().splitlines()
    return {
        "status": "RUNTIME_ERROR",
        "passed": False,
        "acceptable": False,
        "detail": (err_tail[-1] if err_tail else f"Exit code {rc}")[:240],
    }


def _run_ds1000_strata(
    args: argparse.Namespace,
    tasks: List[Dict[str, Any]],
    hook: LlamaTelemetry,
    out_dir: Path,
) -> Path:
    from config import active_strata_flags_metadata, apply_strata_runtime_flags, resolve_profile_spec, settings
    from profile_adapters import build_strata_pipeline_for_profile, make_embed_fn
    from inference import ModelManager
    from reranker import build_reranker
    from universe_db import ensure_universe_compiled, load_compiled_universe

    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    if args.reranker is not None:
        settings.use_reranker = bool(args.reranker)
    if getattr(args, "reranker_model", None):
        settings.reranker_model = str(args.reranker_model)
    if args.seed is not None:
        settings.llm_seed = int(args.seed)
    apply_strata_runtime_flags(args, settings)

    spec = resolve_profile_spec(args.profile)
    use_reranker = bool(spec.uses_reranker and settings.use_reranker)
    rr_tag = ("_rr" if use_reranker else "_norr") if spec.uses_reranker else ""
    rr_disp = (" [RR]" if use_reranker else " [No-RR]") if spec.uses_reranker else ""
    mm = ModelManager.get_instance()
    t_run_all0 = time.perf_counter()
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    t_init0 = time.perf_counter()
    j2_llm_name = str(getattr(args, "j2_llm", "") or "").strip()
    router_gen_fn: Any = None
    router_close_fn: Any = None
    j2_gen_fn: Any = None
    with ProcessResourceMonitor() as init_mon:
        mm.initialize_profile(
            spec.code,
            embedder_name=args.embedder or "",
            llm_name=(j2_llm_name or args.llm or ""),
        )
        if j2_llm_name and args.llm:
            from benchmarks.hetero_helper import load_cpu_router_generate_fn
            from profile_adapters import make_generate_fn
            router_gen_fn, router_close_fn = load_cpu_router_generate_fn(args.llm)
            j2_gen_fn = make_generate_fn(mm)
        rr_obj = (
            build_reranker(
                model_name_or_path=settings.reranker_model,
                device="auto",
                cascade_model=settings.reranker_cascade_model,
                cascade_band=settings.reranker_cascade_band,
            )
            if use_reranker
            else None
        )
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    gpu_after_init = read_gpu_vram_mb()

    resolved_llm = mm.llm_name or args.llm or "unknown"
    resolved_embedder = mm.embedder_name or args.embedder or None
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    params_b = _infer_params_b(resolved_llm, fallback=7.6)
    arm_id = f"strata_{spec.code}{rr_tag}"
    model_id = f"ds1000_strata_{spec.code.lower()}{rr_tag}_{resolved_llm}"
    model_display = f"STRATA Profile {spec.code}{rr_disp} ({resolved_llm})"

    db_path = ROOT_DIR / "modules" / "universe.db"
    ensure_universe_compiled(modules_dir=str(ROOT_DIR / "modules"), db_path=str(db_path))
    compiled_default = load_compiled_universe(db_path)

    embed_override = None
    embed_vec_cache: Dict[Tuple[str, str], List[float]] = {}
    if spec.uses_embedder:
        raw_embed = make_embed_fn(mm)
        if raw_embed is not None:
            def _cached_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
                missing = [t for t in dict.fromkeys(texts) if (mode, t) not in embed_vec_cache]
                if missing:
                    vecs = raw_embed(missing, mode=mode)
                    for txt, vec in zip(missing, vecs):
                        embed_vec_cache[(mode, txt)] = list(vec)
                return [embed_vec_cache[(mode, txt)] for txt in texts]

            embed_override = _cached_embed

    pipe = build_strata_pipeline_for_profile(
        compiled_default,
        spec,
        model_manager=mm,
        reranker=rr_obj,
        sandbox=None,
        embed_fn_override=embed_override,
        generate_fn_override=router_gen_fn,
        j2_generate_fn=j2_gen_fn,
    )
    if spec.uses_embedder:
        pipe.retriever._ensure_doc_index()

    records: List[Dict[str, Any]] = []
    fail_fast_hit: Optional[Dict[str, Any]] = None
    try:
        for idx, task in enumerate(tasks, 1):
            hook.reset()
            cpu0 = read_cpu_times()
            t0 = time.perf_counter()
            gamma0 = extract_ds1000_initial_env(task.get("code_context", ""), task.get("prompt", ""))
            target_var = extract_ds1000_target_var(task.get("prompt", ""))
            ds_fn_name, ds_fn_params, ds_fn_defs, ds_is_body = extract_ds1000_function_body_spec(
                task.get("prompt", "")
            )
            ds_fn_locals = extract_ds1000_function_body_locals(task.get("prompt", ""))
            setup_witness = extract_ds1000_formal_setup_witness(
                task.get("prompt", ""),
                target_var,
                function_name=ds_fn_name,
                function_params=ds_fn_params,
                function_defaults=ds_fn_defs or None,
                is_function_body=ds_is_body,
            )
            eff_mode = "elaboration" if (spec.uses_llm and str(args.profile).upper() == "E") else "auto"
            with ProcessResourceMonitor() as task_mon:
                res = pipe.run(
                    task["prompt"],
                    execute=False,
                    initial_env=gamma0 or None,
                    function_name=ds_fn_name,
                    function_params=ds_fn_params,
                    function_defaults=ds_fn_defs or None,
                    target_var=target_var,
                    is_function_body=ds_is_body,
                    function_body_locals=ds_fn_locals or (),
                    synthesis_mode=eff_mode,
                    public_spec=setup_witness,
                    allow_external_open_world=(str(args.filter_mode) != "basis_complete"),
                )
                raw_code = res.code or ""
                code = format_ds1000_solution_for_context(raw_code, task.get("prompt", "")) if raw_code else ""

                if not res.ok:
                    rk = str(res.refusal_kind or "FAILED")
                    is_oob = rk in {
                        "OUT_OF_UNIVERSE",
                        "UNAVAILABLE_DOMAIN",
                        "UNCOMPOSABLE_TYPES",
                        "UNDER_SPECIFIED",
                        "NO_MATCHING_OPERATION",
                    }
                    ev = {
                        "status": "OUT_OF_BASIS_REFUSAL" if is_oob else rk,
                        "passed": False,
                        "acceptable": False,
                        "refusal_kind": rk,
                        "detail": str(res.error or rk),
                    }
                else:
                    ev = evaluate_ds1000_code(code, task, timeout=float(args.timeout))

                _core_raw = getattr(res, "core_candidate_code", None)
                if _core_raw is None or (str(_core_raw) == str(raw_code)):
                    _core_passed = bool(ev["passed"])
                    _core_status = str(ev["status"])
                elif not str(_core_raw).strip():
                    _core_passed = False
                    _core_status = "CORE_REFUSED"
                else:
                    _core_fmt = format_ds1000_solution_for_context(str(_core_raw), task.get("prompt", ""))
                    _core_ev = evaluate_ds1000_code(_core_fmt, task, timeout=float(args.timeout))
                    _core_passed = bool(_core_ev["passed"])
                    _core_status = str(_core_ev["status"])

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            records.append(
                {
                    "arm": arm_id,
                    "model_id": model_id,
                    "model_display": model_display,
                    "family": "STRATA",
                    "params_b": params_b,
                    "active_params_b": params_b,
                    "quant": quant_tag,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "expected": "synthesize",
                    "seed": args.seed,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "refusal_kind": ev.get("refusal_kind", res.refusal_kind),
                    "certificate_tier": getattr(res, "certificate_tier", "REFUSED"),
                    "upgrade_attribution": dict(getattr(res, "upgrade_attribution", None) or {}),
                    "security_blocked": bool(ev.get("refusal_kind", res.refusal_kind) == "SECURITY_VIOLATION"),
                    "core_paper_passed": _core_passed,
                    "core_paper_status": _core_status,
                    "diagnostic_preview": getattr(res, "diagnostic_preview", None),
                    "assumptions": [
                        a.to_dict() if hasattr(a, "to_dict") else str(a)
                        for a in (getattr(res, "assumptions", ()) or ())
                    ],
                    "session_probed_morphisms": list(getattr(res, "session_probed_morphisms", ()) or ()),
                    "hybrid_j1_anchor_steps": list(getattr(res, "hybrid_j1_anchor_steps", ()) or ()),
                    "degraded_components": list(getattr(res, "degraded_components", ()) or ()),
                    "constrained_decoding_active": bool(getattr(res, "constrained_decoding_active", False)),
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "llm_calls": hook.calls,
                    "prompt_tokens": hook.prompt_tokens,
                    "completion_tokens": hook.completion_tokens,
                    "total_tokens": hook.total_tokens,
                    "llm_wall_ms": llm_wall_ms,
                    "non_llm_wall_ms": round(max(0.0, wall_ms - llm_wall_ms), 2),
                    "tokens_per_sec": (
                        round(hook.completion_tokens / (hook.llm_wall_ms / 1000.0), 2)
                        if hook.llm_wall_ms > 0 and hook.completion_tokens > 0
                        else 0.0
                    ),
                    "layer_timings_ms": dict(getattr(res, "layer_timings_ms", {}) or {}),
                    "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": read_gpu_vram_mb(),
                    "telemetry": task_mon.summary,
                    "code": code,
                }
            )
            if idx % 10 == 0 or idx == len(tasks) or ev["passed"]:
                print(
                    f"[DS-1000:STRATA-{spec.code}{rr_disp}] [{idx:02d}/{len(tasks):02d}] "
                    f"{task['id']:<20} -> {ev['status']:<20} | {wall_ms:6.1f} ms"
                )
            if getattr(args, "fail_fast", False) and not ev["acceptable"]:
                fail_fast_hit = records[-1]
                print(
                    f"[FAIL-FAST] Stopping on {task['id']}: status={ev['status']} "
                    f"detail={str(ev.get('detail') or '')[:240]}"
                )
                if fail_fast_hit.get("code"):
                    print("[FAIL-FAST] Code:\n" + str(fail_fast_hit["code"])[:600])
                break
    finally:
        if router_close_fn is not None:
            router_close_fn()
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_ds1000_strata_{spec.code}{rr_tag}_{safe_llm}{seed_tag}{tag_suffix}.json"
    init_dict = {
        "profile": spec.code,
        "embedder": resolved_embedder,
        "reranker": use_reranker,
        "reranker_model": getattr(rr_obj, "model_name", None) if use_reranker else None,
        "flags": active_strata_flags_metadata(settings),
        "init_ms": init_ms,
        "mem_before": mem_before,
        "gpu_before": gpu_before,
        "gpu_after_init": gpu_after_init,
        "init_telemetry": init_mon.summary,
    }
    run_summary = compute_run_summary(records, init_dict, time.perf_counter() - t_run_all0)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "strata_bench_0.1",
                "benchmark": "DS-1000",
                "arm": arm_id,
                "model_id": model_id,
                "model_display": model_display,
                "family": "STRATA",
                "params_b": params_b,
                "active_params_b": params_b,
                "quant": quant_tag,
                "seed": args.seed,
                "run_tag": str(getattr(args, "run_tag", "") or ""),
                "init": init_dict,
                "run_summary": run_summary,
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    smc_cnt = sum(1 for r in records if r.get("certificate_tier") == "CERTIFIED_SMC")
    bv_cnt = sum(1 for r in records if r.get("certificate_tier") == "BOUNDARY_VERIFIED")
    ref_cnt = sum(1 for r in records if r.get("certificate_tier") == "REFUSED")
    print(f"Certificate tiers: CERTIFIED_SMC={smc_cnt}, BOUNDARY_VERIFIED={bv_cnt}, REFUSED={ref_cnt}")
    if fail_fast_hit is not None:
        raise SystemExit(1)
    return out_path


def _run_ds1000_gguf(
    args: argparse.Namespace,
    tasks: List[Dict[str, Any]],
    hook: LlamaTelemetry,
    out_dir: Path,
) -> Path:
    from config import settings
    from hardware import HardwareProfiler
    import contextlib
    from inference import ModelManager, _call_llama_chat_no_think, _strip_thinking_blocks, select_optimal_embedder, select_optimal_llm
    from profile_adapters import make_embed_fn

    context_mode = "rag_skill_md" if args.arm == "rag_skill_md_gguf" else "pure"
    mode_tag = "RAG-SKILL.md" if context_mode == "rag_skill_md" else "Pure"
    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    elif context_mode == "rag_skill_md":
        settings.llm_context_length = 6144
    elif settings.llm_context_length > 4096:
        settings.llm_context_length = 4096

    mm = ModelManager.get_instance()
    resolved_llm = select_optimal_llm(args.llm or "")
    params_b = _infer_params_b(resolved_llm, fallback=7.6)

    t_run_all0 = time.perf_counter()
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    t_init0 = time.perf_counter()
    with ProcessResourceMonitor() as init_mon:
        rag_embed_fn = None
        resolved_embedder = None
        if context_mode == "rag_skill_md":
            try:
                emb_name = select_optimal_embedder(getattr(args, "embedder", "") or "")
                mm._load_embedder(emb_name, HardwareProfiler.get_optimal_device())
                resolved_embedder = mm.embedder_name or emb_name
                raw_emb = make_embed_fn(mm)
                if raw_emb is not None:
                    vec_cache: Dict[Tuple[str, str], List[float]] = {}

                    def _cached_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
                        missing = [t for t in dict.fromkeys(texts) if (mode, t) not in vec_cache]
                        if missing:
                            vecs = raw_emb(missing, mode=mode)
                            for txt, vec in zip(missing, vecs):
                                vec_cache[(mode, txt)] = list(vec)
                        return [vec_cache[(mode, txt)] for txt in texts]

                    rag_embed_fn = _cached_embed
            except Exception as exc:
                print(f"[warn] DS-1000 RAG embedder unavailable ({exc}); falling back to BM25.")

        mm._load_llm(resolved_llm, HardwareProfiler.get_optimal_device(), logits_all=False)
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    gpu_after_init = read_gpu_vram_mb()

    display_name = f"{resolved_llm} [{mode_tag}]"
    records: List[Dict[str, Any]] = []
    try:
        for idx, task in enumerate(tasks, 1):
            messages, ctx_meta = build_messages_for_arm(
                task,
                context_mode=context_mode,
                embed_fn=rag_embed_fn,
                rag_top_k=int(args.rag_top_k),
            )
            hook.reset()
            cpu0 = read_cpu_times()
            t0 = time.perf_counter()
            raw_reply = ""
            code = ""
            with ProcessResourceMonitor() as task_mon:
                try:
                    chat_kw: Dict[str, Any] = {
                        "messages": messages,
                        "max_tokens": int(args.max_tokens),
                        "temperature": float(args.temperature),
                        "top_p": 0.95,
                    }
                    if args.seed is not None:
                        chat_kw["seed"] = int(args.seed)
                    resp = _call_llama_chat_no_think(mm.llm, getattr(mm, "_llm_lock", None) or contextlib.nullcontext(), chat_kw)
                    msg = (resp.get("choices") or [{}])[0].get("message") or {}
                    raw_reply = _strip_thinking_blocks(str(msg.get("content") or "")).strip()
                    raw_code = extract_code_clean(raw_reply)
                    code = format_ds1000_solution_for_context(raw_code, str(task.get("prompt") or ""))
                    ev = evaluate_ds1000_code(code, task, timeout=float(args.timeout))
                except Exception as exc:
                    ev = {"status": "LLM_ERROR", "passed": False, "acceptable": False, "detail": str(exc)}

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            records.append(
                {
                    "arm": context_mode,
                    "model_id": f"ds1000_{resolved_llm}_{context_mode}",
                    "model_display": display_name,
                    "family": "Local-GGUF",
                    "params_b": params_b,
                    "active_params_b": params_b,
                    "quant": quant_tag,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "context_meta": ctx_meta,
                    "expected": "synthesize",
                    "seed": args.seed,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "certificate_tier": "NONE",
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "llm_calls": hook.calls,
                    "prompt_tokens": hook.prompt_tokens,
                    "completion_tokens": hook.completion_tokens,
                    "total_tokens": hook.total_tokens,
                    "llm_wall_ms": llm_wall_ms,
                    "non_llm_wall_ms": round(max(0.0, wall_ms - llm_wall_ms), 2),
                    "tokens_per_sec": (
                        round(hook.completion_tokens / (hook.llm_wall_ms / 1000.0), 2)
                        if hook.llm_wall_ms > 0 and hook.completion_tokens > 0
                        else 0.0
                    ),
                    "layer_timings_ms": {},
                    "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": read_gpu_vram_mb(),
                    "telemetry": task_mon.summary,
                    "code": code,
                    "raw_reply_preview": raw_reply[:1200],
                }
            )
            print(
                f"[DS-1000:{mode_tag}:{resolved_llm}] [{idx:02d}/{len(tasks):02d}] "
                f"{task['id']:<20} -> {ev['status']:<18} | {wall_ms:6.1f} ms",
                flush=True,
            )
    finally:
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_ds1000_{args.arm}_{safe_llm}{seed_tag}{tag_suffix}.json"
    init_dict = {
        "embedder": resolved_embedder,
        "init_ms": init_ms,
        "n_ctx": settings.llm_context_length,
        "temperature": float(args.temperature),
        "mem_before": mem_before,
        "gpu_before": gpu_before,
        "gpu_after_init": gpu_after_init,
        "init_telemetry": init_mon.summary,
    }
    run_summary = compute_run_summary(records, init_dict, time.perf_counter() - t_run_all0)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "strata_bench_0.1",
                "benchmark": "DS-1000",
                "arm": context_mode,
                "model_id": f"ds1000_{resolved_llm}_{context_mode}",
                "model_display": display_name,
                "family": "Local-GGUF",
                "params_b": params_b,
                "active_params_b": params_b,
                "quant": quant_tag,
                "seed": args.seed,
                "run_tag": str(getattr(args, "run_tag", "") or ""),
                "init": init_dict,
                "run_summary": run_summary,
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    smc_cnt = sum(1 for r in records if r.get("certificate_tier") == "CERTIFIED_SMC")
    bv_cnt = sum(1 for r in records if r.get("certificate_tier") == "BOUNDARY_VERIFIED")
    ref_cnt = sum(1 for r in records if r.get("certificate_tier") == "REFUSED")
    print(f"Certificate tiers: CERTIFIED_SMC={smc_cnt}, BOUNDARY_VERIFIED={bv_cnt}, REFUSED={ref_cnt}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="STRATA External Neutral Benchmark (DS-1000)")
    ap.add_argument("--arm", choices=["strata", "pure_gguf", "rag_skill_md_gguf"], default="strata")
    ap.add_argument("--profile", choices=["C", "D", "E", "O"], default="E")
    ap.add_argument("--llm", default="")
    ap.add_argument("--j2-llm", default="", help="Optional larger GPU J2 model; runs --llm as CPU router")
    ap.add_argument("--embedder", default="")
    ap.add_argument("--reranker", dest="reranker", action="store_true", default=None)
    ap.add_argument("--no-reranker", dest="reranker", action="store_false")
    ap.add_argument(
        "--reranker-model",
        type=str,
        default=None,
        help="Optional reranker or decision model name (e.g. valen-decision-1.5-2b); defaults to models/rerankers default",
    )
    ap.add_argument("--per-lib", type=int, default=10, help="Tasks sampled evenly per library (10 -> N=40)")
    ap.add_argument("--libs", nargs="+", default=list(DEFAULT_LIBS))
    ap.add_argument(
        "--filter-mode",
        choices=["all", "in_domain", "basis_complete"],
        default="all",
        help="Dynamic domain filter: 'in_domain' excludes unloaded modules, 'basis_complete' also requires all reference APIs in universe",
    )
    ap.add_argument("--modules-dir", default="modules")
    ap.add_argument("--write-expansion-ledger", default=None)
    ap.add_argument("--rag-top-k", type=int, default=24)
    ap.add_argument("--n-ctx", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-estimated-scalars", action="store_true", default=False)
    ap.add_argument("--emit-refusal-preview", action="store_true", default=False)
    ap.add_argument("--fail-fast", action="store_true", help="Stop immediately on first unacceptable task failure")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated task IDs filter")
    ap.add_argument("--task-ids-file", default="", help="Optional JSON array or newline-delimited frozen task IDs file")
    ap.add_argument("--save-task-ids", default="", help="Optional path to save the selected frozen task IDs as JSON")
    ap.add_argument("--run-tag", default="", help="Optional tag appended to output filename and recorded in JSON to distinguish flag variants")
    ap.add_argument("--cache-dir", default="test_logs/ds1000_cache")
    ap.add_argument("--out-dir", default="test_logs/icml_phase6/6.2_ds1000")
    from config import register_strata_runtime_flags
    register_strata_runtime_flags(ap)
    args = ap.parse_args()

    from config import settings
    if args.allow_estimated_scalars:
        settings.allow_model_estimated_scalars = True
    if args.emit_refusal_preview:
        settings.emit_refusal_preview = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_ids = _load_frozen_task_ids_file(args.task_ids_file) if args.task_ids_file.strip() else None
    tasks = load_ds1000_tasks(
        per_lib=int(args.per_lib),
        libs=tuple(args.libs),
        cache_dir=Path(args.cache_dir),
        filter_mode=str(args.filter_mode),
        modules_dir=Path(args.modules_dir),
        expansion_ledger_path=Path(args.write_expansion_ledger) if args.write_expansion_ledger else None,
        frozen_task_ids=frozen_ids,
    )
    if args.task_ids.strip():
        want_ids = {t.strip() for t in args.task_ids.split(",") if t.strip()}
        tasks = [t for t in tasks if str(t.get("id", "")) in want_ids]
    if args.save_task_ids.strip():
        save_p = Path(args.save_task_ids)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        save_p.write_text(json.dumps([t["id"] for t in tasks], indent=2), encoding="utf-8")
    print(f"[DS-1000] Arm={args.arm} | Filter={args.filter_mode} | Tasks={len(tasks)} ({args.per_lib} x {args.libs})")

    hook = LlamaTelemetry()
    hook.install()

    if args.arm == "strata":
        _run_ds1000_strata(args, tasks, hook, out_dir)
    else:
        _run_ds1000_gguf(args, tasks, hook, out_dir)


if __name__ == "__main__":
    main()
