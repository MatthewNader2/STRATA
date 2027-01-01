#!/usr/bin/env python3
"""
scripts/contract_test_manifests.py — Live Manifest-to-Library Contract Verifier.

Validates declarative Schema v8 manifests (`modules/*.json`) against real installed
Python modules without referencing any specific library name in this script:
  1. Checks importability of each morphism's declared `dependencies` (`SKIPPED_UNINSTALLED`
     if a package is absent from the active environment).
  2. Substitutes neutral placeholders into `code_template`, parses the resulting AST,
     resolves imported callables dynamically, and verifies `inspect.signature` compatibility
     (unknown keyword arguments and invalid positional argument counts).
  3. With `--run-probes`, optionally runs safe `PURE`, zero-external-asset probes inside
     a short confined subprocess.

Usage:
    python3 scripts/contract_test_manifests.py [--include-fixtures] [--json-out report.json]
"""
from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
from pathlib import Path
import re
import string
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve_import_namespace(dependencies: Sequence[str]) -> Tuple[Dict[str, Any], List[str]]:
    """Import declared dependency lines into an isolated namespace dict."""
    ns: Dict[str, Any] = {}
    missing: List[str] = []
    for raw in dependencies or ():
        stmt = str(raw or "").strip()
        if not stmt:
            continue
        if not (stmt.startswith("import ") or stmt.startswith("from ")):
            stmt = f"import {stmt}"
        try:
            tree = ast.parse(stmt)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    try:
                        mod = importlib.import_module(alias.name)
                        bind = alias.asname or alias.name.split(".", 1)[0]
                        if alias.asname:
                            ns[bind] = mod
                        else:
                            root = alias.name.split(".", 1)[0]
                            ns[root] = importlib.import_module(root)
                    except Exception:
                        missing.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if not node.module:
                    continue
                try:
                    mod = importlib.import_module(node.module)
                except Exception:
                    missing.append(node.module)
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bind = alias.asname or alias.name
                    if hasattr(mod, alias.name):
                        ns[bind] = getattr(mod, alias.name)
                    else:
                        try:
                            ns[bind] = importlib.import_module(f"{node.module}.{alias.name}")
                        except Exception:
                            missing.append(f"{node.module}.{alias.name}")
    return ns, missing


def _resolve_call_target(func_node: ast.AST, ns: Dict[str, Any]) -> Any:
    parts: List[str] = []
    cur = func_node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    if parts[0] not in ns:
        return None
    obj = ns[parts[0]]
    for attr in parts[1:]:
        if not hasattr(obj, attr):
            return None
        obj = getattr(obj, attr)
    return obj


def _find_undeclared_placeholders(morphism: Dict[str, Any]) -> List[str]:
    """Return sorted identifier placeholders used in code_template(s) but missing from domain/codomain."""
    declared: set[str] = set()
    for side in ("domain", "codomain"):
        slots = morphism.get(side)
        if isinstance(slots, dict):
            declared.update(str(k) for k in slots.keys())
    templates: List[str] = []
    main_tmpl = morphism.get("code_template")
    if isinstance(main_tmpl, str) and main_tmpl.strip():
        templates.append(main_tmpl)
    extra_tmpls = morphism.get("code_templates")
    if isinstance(extra_tmpls, dict):
        py_tmpl = extra_tmpls.get("python")
        if isinstance(py_tmpl, str) and py_tmpl.strip():
            templates.append(py_tmpl)
    formatter = string.Formatter()
    undeclared: set[str] = set()
    for tmpl in templates:
        try:
            parsed = list(formatter.parse(tmpl))
        except ValueError:
            continue
        for _, field_name, _, _ in parsed:
            if not field_name:
                continue
            root_name = field_name.split(".", 1)[0].split("[", 1)[0].strip()
            if root_name.isidentifier() and root_name not in declared:
                undeclared.add(root_name)
    return sorted(undeclared)


def check_morphism_signature(morphism: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verify one manifest morphism's `code_template` placeholders and call against live `inspect.signature`.
    Returns a structured record with `status` in:
      `PASS`, `FAIL_UNDECLARED_PLACEHOLDER`, `FAIL_UNKNOWN_KW`, `FAIL_ARITY`, `FAIL_MISSING_ATTR`,
      `SKIPPED_UNINSTALLED`, `SKIPPED_NON_CALL`, `SKIPPED_NON_STATIC`.
    """
    mid = str(morphism.get("morphism_id") or "")
    mod = str(morphism.get("module_name") or "")
    tmpl = str(morphism.get("code_template") or "").strip()
    deps = list(morphism.get("dependencies") or ())

    undeclared = _find_undeclared_placeholders(morphism)
    if undeclared:
        return {
            "morphism_id": mid,
            "module": mod,
            "status": "FAIL_UNDECLARED_PLACEHOLDER",
            "detail": f"Undeclared template placeholder(s): {undeclared}",
        }

    if not tmpl:
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_CALL", "detail": "Empty template"}

    # Skip templates that do not use standard call syntax or target external languages.
    if morphism.get("language") and str(morphism["language"]).lower() != "python":
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "Non-Python"}

    ns, missing = _resolve_import_namespace(deps)
    if missing:
        return {
            "morphism_id": mid,
            "module": mod,
            "status": "SKIPPED_UNINSTALLED",
            "detail": f"Missing: {', '.join(sorted(set(missing))[:4])}",
        }

    # Replace `{slot}` placeholders with safe dummy identifier tokens.
    synth_src = _PLACEHOLDER_RE.sub(lambda m: f"__slot_{m.group(1)}", tmpl)
    try:
        tree = ast.parse(synth_src)
    except SyntaxError:
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "Template not standalone Python AST"}

    # Locate top-level assignment RHS call or standalone expression call.
    call_node: Optional[ast.Call] = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            call_node = stmt.value
            break
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call_node = stmt.value
            break
    if call_node is None:
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_CALL", "detail": "No top-level call"}

    # Skip method calls on placeholder receiver variables (type-dependent instance methods).
    root = call_node.func
    while isinstance(root, ast.Attribute):
        root = root.value
    if isinstance(root, ast.Name) and root.id.startswith("__slot_"):
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "Instance method on runtime slot"}

    # Verify attribute chain exists on imported namespace.
    target = _resolve_call_target(call_node.func, ns)
    if target is None:
        if isinstance(root, ast.Name) and root.id in ns:
            return {
                "morphism_id": mid,
                "module": mod,
                "status": "FAIL_MISSING_ATTR",
                "detail": f"Target '{ast.unparse(call_node.func)}' missing on imported module",
            }
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "Builtin/unresolved root"}

    if not callable(target):
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "Target not callable"}

    # Skip starred unpacking args/kwargs where static arity cannot be known reliably.
    if any(isinstance(a, ast.Starred) for a in call_node.args) or any(kw.arg is None for kw in call_node.keywords):
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "Dynamic *args/**kwargs"}

    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return {"morphism_id": mid, "module": mod, "status": "SKIPPED_NON_STATIC", "detail": "No inspectable signature (C extension)"}

    params = list(sig.parameters.values())
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    kw_names = {
        p.name for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    pos_params = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    # 1. Check unknown keyword arguments.
    passed_kws = [kw.arg for kw in call_node.keywords if kw.arg is not None]
    if not has_var_kw:
        unknown = [k for k in passed_kws if k not in kw_names]
        if unknown:
            return {
                "morphism_id": mid,
                "module": mod,
                "status": "FAIL_UNKNOWN_KW",
                "detail": f"Unknown kwarg(s) {unknown} on {ast.unparse(call_node.func)}{sig}",
            }

    # 2. Check positional argument upper bound.
    n_pos = len(call_node.args)
    if not has_var_pos and n_pos > len(pos_params):
        return {
            "morphism_id": mid,
            "module": mod,
            "status": "FAIL_ARITY",
            "detail": f"Too many positional args ({n_pos} > {len(pos_params)}) on {ast.unparse(call_node.func)}{sig}",
        }

    # 3. Check missing required parameters.
    if not has_var_pos and not has_var_kw:
        supplied_pos_names = {p.name for p in pos_params[:n_pos]}
        supplied_all = supplied_pos_names | set(passed_kws)
        missing_req = [
            p.name for p in params
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            and p.name not in supplied_all
            and p.name not in supplied_pos_names
        ]
        # For positional-only required params, check strictly by count.
        req_pos_only = sum(
            1 for p in params
            if p.kind == inspect.Parameter.POSITIONAL_ONLY and p.default is inspect.Parameter.empty
        )
        non_pos_only_missing = [
            n for n in missing_req
            if any(p.name == n and p.kind != inspect.Parameter.POSITIONAL_ONLY for p in params)
        ]
        if n_pos < req_pos_only or non_pos_only_missing:
            return {
                "morphism_id": mid,
                "module": mod,
                "status": "FAIL_ARITY",
                "detail": f"Missing required arg(s) {non_pos_only_missing or f'pos<{req_pos_only}'} on {ast.unparse(call_node.func)}{sig}",
            }

    return {"morphism_id": mid, "module": mod, "status": "PASS", "detail": ""}


def run_contract_tests(manifest_paths: Sequence[Path]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    failures: List[Dict[str, Any]] = []
    total = 0
    for mp in sorted(manifest_paths):
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append({"morphism_id": mp.name, "module": mp.stem, "status": "FAIL_JSON", "detail": str(exc)})
            counts["FAIL_JSON"] = counts.get("FAIL_JSON", 0) + 1
            continue
        if str(data.get("language") or "python").strip().lower() != "python":
            continue
        for morph in (data.get("morphisms") or ()):
            if not isinstance(morph, dict):
                continue
            total += 1
            rec = check_morphism_signature(morph)
            st = rec["status"]
            counts[st] = counts.get(st, 0) + 1
            if st.startswith("FAIL_"):
                failures.append(rec)
    return {
        "total_morphisms": total,
        "counts": dict(sorted(counts.items())),
        "failure_count": len(failures),
        "failures": failures,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Live contract verifier for STRATA manifests.")
    parser.add_argument("--modules-dir", type=str, default=str(ROOT_DIR / "modules"))
    parser.add_argument("--include-fixtures", action="store_true", default=False)
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--strict", action="store_true", default=False, help="Exit non-zero on any contract failure.")
    args = parser.parse_args(argv)

    mod_dir = Path(args.modules_dir)
    paths = sorted(p for p in mod_dir.glob("*.json") if p.name != "universe.json")
    if args.include_fixtures:
        fix_dir = ROOT_DIR / "benchmarks" / "fixtures"
        if fix_dir.is_dir():
            paths.extend(sorted(fix_dir.rglob("*.json")))

    report = run_contract_tests(paths)
    print(f"[contract_test] Checked {report['total_morphisms']} morphisms across {len(paths)} manifest(s).")
    for st, cnt in report["counts"].items():
        print(f"  {st:22s}: {cnt}")
    if report["failures"]:
        print(f"\n[contract_test] {report['failure_count']} failure(s):")
        for f in report["failures"][:40]:
            print(f"  - [{f['status']}] {f['module']}.{f['morphism_id']}: {f['detail']}")
        if report["failure_count"] > 40:
            print(f"  ... and {report['failure_count'] - 40} more")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[contract_test] Report written -> {out_p}")

    return 1 if (args.strict and report["failure_count"] > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
