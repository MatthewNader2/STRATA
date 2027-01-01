#!/usr/bin/env python3
"""
scripts/check_static.py — Static analysis and architectural boundary checks.

Checks:
  1. Syntax and pyflakes undefined-name checks across the repository.
  2. Module import and string boundary checks for core engine and tooling modules
     against non-core domain manifests in modules/*.json.
  3. Sandbox import isolation and derivation lowerer target-AST isolation.
  4. Closed-hierarchy self.<method>() resolution in src/.

Usage:
    python3 scripts/check_static.py
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
TARGETS = [
    d for d in ("src", "scripts", "tools", "benchmarks", "tests")
    if (ROOT_DIR / d).is_dir()
]

UNDEFINED_NAME_RE = re.compile(r": undefined name '([^']+)'")

LEGACY_EXEMPT: set[str] = set()
CLEAN_CORE_MODULES = {
    "src/schema.py",
    "src/type_system.py",
    "src/coercion_graph.py",
    "src/intent_ir.py",
    "src/frontends/__init__.py",
    "src/frontends/formal_parser.py",
    "src/frontends/neural_frontend.py",
    "src/morphism_retriever.py",
    "src/categorical_planner.py",
    "src/derivation_lowerer.py",
    "src/drivers/python/bidirectional_elaborator.py",
    "src/drivers/python/security_policy.py",
    "src/profile_adapters.py",
    "src/strata_pipeline.py",
    "src/language_backend.py",
    "src/utils.py",
    "src/core_calculus.py",
    "src/hole_synthesizer.py",
    "src/witness_synthesizer.py",
    "src/certificates.py",
    "src/schema_provider.py",
    "src/constrained_decoder.py",
    "src/exemplar_bank.py",
    "src/dynamic_budget.py",
    "src/assurance.py",
    "src/artifact_bundle.py",
    "src/contract_ir.py",
    "src/smt_refinement.py",
    "src/behavioral_oracle.py",
    "src/micro_universe.py",
    "src/effect_calculus.py",
    "src/proof_obligations.py",
    "src/drivers/__init__.py",
    "src/drivers/base.py",
    "src/drivers/declarative_driver.py",
    "src/drivers/external_driver.py",
    "src/pipeline/__init__.py",
    "src/pipeline/conservation.py",
    "src/pipeline/entailment_repair.py",
    "src/pipeline/hybrid_holes.py",
    "src/pipeline/refusal_policy.py",
    "src/pipeline/repair_router.py",
    "src/pipeline/residual_selector.py",
    "src/pipeline/behavioral_consensus.py",
    "src/security/capability_policy.py",
    "src/pipeline/schema_probing.py",
    "src/pipeline/spec_completion.py",
    "src/planner/__init__.py",
    "src/planner/constraint_solver.py",
    "src/planner/lambda_scope.py",
    "src/planner/macro_schemes.py",
    "src/planner/scoring.py",
    "src/frontends/grounding_canon.py",
    "src/frontends/schema_binder_utils.py",
    "src/telemetry_hooks.py",
    "src/token_budget.py",
    "src/conformal_calibrator.py",
}
CORE_LANGUAGE_AGNOSTIC_MODULES = {
    "src/schema.py",
    "src/type_system.py",
    "src/coercion_graph.py",
    "src/categorical_planner.py",
    "src/derivation_lowerer.py",
    "src/morphism_retriever.py",
    "src/strata_pipeline.py",
    "src/core_calculus.py",
    "src/hole_synthesizer.py",
    "src/witness_synthesizer.py",
    "src/certificates.py",
    "src/schema_provider.py",
    "src/constrained_decoder.py",
    "src/exemplar_bank.py",
    "src/dynamic_budget.py",
    "src/assurance.py",
    "src/artifact_bundle.py",
    "src/contract_ir.py",
    "src/smt_refinement.py",
    "src/behavioral_oracle.py",
    "src/micro_universe.py",
    "src/effect_calculus.py",
    "src/proof_obligations.py",
    "src/drivers/base.py",
    "src/drivers/declarative_driver.py",
    "src/drivers/external_driver.py",
    "src/pipeline/__init__.py",
    "src/pipeline/conservation.py",
    "src/pipeline/entailment_repair.py",
    "src/pipeline/hybrid_holes.py",
    "src/pipeline/refusal_policy.py",
    "src/pipeline/repair_router.py",
    "src/pipeline/residual_selector.py",
    "src/pipeline/behavioral_consensus.py",
    "src/security/capability_policy.py",
    "src/pipeline/schema_probing.py",
    "src/pipeline/spec_completion.py",
    "src/planner/__init__.py",
    "src/planner/constraint_solver.py",
    "src/planner/lambda_scope.py",
    "src/planner/macro_schemes.py",
    "src/planner/scoring.py",
    "src/frontends/grounding_canon.py",
    "src/frontends/schema_binder_utils.py",
    "src/telemetry_hooks.py",
    "src/token_budget.py",
    "src/conformal_calibrator.py",
}
_BANNED_SECOND_DEGREE_TOKENS = (
    "LayoutContract",
    "channel_count",
    "channel_axis",
    "rank_polymorphic",
    "required_columns",
    "EXTENT_EFFECT_KINDS",
    "COMPONENT_CLEAN_EFFECT_KINDS",
    "DESTRUCTIVE_OR_CLEAN_EFFECT_KINDS",
    "output_path",
    "output_file",
    "dim_size",
    "destination_path",
)
_BANNED_THIRD_DEGREE_STRINGS = (
    "python_core",
    "```python",
    "PythonASTBackend",
    "FileNotFoundError",
    "ModuleNotFoundError",
    "UnboundLocalError",
    "SyntaxError",
    "lambda ",
    "def ",
    "_CURRENCY_CHARS",
)
TOOLING_CHECK_MODULES = {
    "scripts/lint_modules.py",
    "scripts/audit_modules.py",
    "scripts/neutralize_modules.py",
    "scripts/contract_test_manifests.py",
    "tools/compile_universe.py",
    "tools/compile_schemes.py",
    "src/universe_db.py",
    "src/scheme_db.py",
}


def _discover_non_core_domain_tokens() -> tuple[set[str], set[str]]:
    """
    Read modules/*.json manifests where `is_core` is false and return:
      - domain_names: non-stdlib module stems and declared `module` names
      - import_roots: domain_names plus declared non-stdlib package aliases
    """
    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    domain_names: set[str] = set()
    import_roots: set[str] = set()
    modules_dir = ROOT_DIR / "modules"
    if not modules_dir.is_dir():
        return domain_names, import_roots

    for mod_path in sorted(modules_dir.glob("*.json")):
        try:
            data = json.loads(mod_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if bool(data.get("is_core", False)):
            continue
        stem = mod_path.stem.strip().lower()
        mod_name = str(data.get("module") or "").strip().lower()
        for nm in (stem, mod_name):
            if nm and nm not in stdlib_names:
                domain_names.add(nm)
                import_roots.add(nm)
        for al in (data.get("aliases") or ()):
            al_s = str(al or "").strip().lower()
            if al_s and al_s not in stdlib_names:
                import_roots.add(al_s)
    return domain_names, import_roots


def _check_clean_module_neutrality() -> list[str]:
    """
    Verify core engine modules contain no imports or string references to non-core
    domain modules loaded from modules/*.json.
    """
    domain_names, import_roots = _discover_non_core_domain_tokens()

    violations: list[str] = []
    for rel in sorted(CLEAN_CORE_MODULES):
        py_path = ROOT_DIR / rel
        if not py_path.is_file():
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".", 1)[0].strip().lower()
                    if top_mod in import_roots:
                        violations.append(f"{rel}:{node.lineno}: non-core import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                top_mod = (node.module or "").split(".", 1)[0].strip().lower()
                if top_mod in import_roots:
                    violations.append(f"{rel}:{node.lineno}: non-core from-import '{node.module}'")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                toks = set(re.findall(r"[A-Za-z0-9_]+", node.value.lower()))
                hits = sorted(toks & domain_names)
                if hits:
                    violations.append(f"{rel}:{node.lineno}: non-core domain reference {hits}")
    return violations


def _check_sandbox_import_neutrality() -> list[str]:
    """Verify src/drivers/python/gevr_sandbox.py contains no imports of non-core third-party domains."""
    sb_rel = "src/drivers/python/gevr_sandbox.py"
    sb_path = ROOT_DIR / sb_rel
    if not sb_path.is_file():
        return []
    domain_names, import_roots = _discover_non_core_domain_tokens()
    violations: list[str] = []
    try:
        tree = ast.parse(sb_path.read_text(encoding="utf-8"), filename=sb_rel)
    except SyntaxError as exc:
        return [f"{sb_rel}:{exc.lineno}: SyntaxError: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".", 1)[0].strip().lower()
                if top_mod in import_roots:
                    violations.append(f"{sb_rel}:{node.lineno}: non-core import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            top_mod = (node.module or "").split(".", 1)[0].strip().lower()
            if top_mod in import_roots:
                violations.append(f"{sb_rel}:{node.lineno}: non-core from-import '{node.module}'")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            toks = set(re.findall(r"[A-Za-z0-9_]+", node.value.lower()))
            hits = sorted(toks & domain_names)
            if hits:
                violations.append(f"{sb_rel}:{node.lineno}: non-core domain reference {hits}")
    return violations


def _check_lowerer_ast_isolation() -> list[str]:
    """Verify derivation_lowerer stays decoupled from Python target AST parsing."""
    violations: list[str] = []
    dl_path = ROOT_DIR / "src" / "derivation_lowerer.py"
    if not dl_path.is_file():
        return violations
    try:
        dl_tree = ast.parse(dl_path.read_text(encoding="utf-8"), filename="src/derivation_lowerer.py")
    except SyntaxError as exc:
        return [f"src/derivation_lowerer.py:{exc.lineno}: SyntaxError: {exc.msg}"]

    for node in ast.walk(dl_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ast" or alias.name.startswith("ast."):
                    violations.append(f"src/derivation_lowerer.py:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "ast" or (node.module or "").startswith("ast."):
                violations.append(f"src/derivation_lowerer.py:{node.lineno}: forbidden from-import '{node.module}'")
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "ast"
            and node.attr == "parse"
        ):
            violations.append(f"src/derivation_lowerer.py:{node.lineno}: forbidden 'ast.parse' call")
    return violations


def _check_universal_core_isolation() -> list[str]:
    """Enforce zero Python AST coupling and zero 2nd/3rd-degree leaks in CORE_LANGUAGE_AGNOSTIC_MODULES."""
    violations: list[str] = []
    banned_rx = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in _BANNED_SECOND_DEGREE_TOKENS) + r")\b")
    for rel in sorted(CORE_LANGUAGE_AGNOSTIC_MODULES):
        py_path = ROOT_DIR / rel
        if not py_path.is_file():
            continue
        text = py_path.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            m = banned_rx.search(line)
            if m:
                violations.append(f"{rel}:{i}: banned 2nd-degree token '{m.group(0)}'")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        doc_nodes: set[int] = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                    doc_nodes.add(id(n.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ast" or alias.name.startswith("ast."):
                        violations.append(f"{rel}:{node.lineno}: forbidden 'import {alias.name}' in language-agnostic core")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "ast" or (node.module or "").startswith("ast."):
                    violations.append(f"{rel}:{node.lineno}: forbidden 'from {node.module} import' in language-agnostic core")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "ast":
                violations.append(f"{rel}:{node.lineno}: forbidden 'ast.{node.attr}' in language-agnostic core")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
                low_s = node.value.lower()
                for b_str in _BANNED_THIRD_DEGREE_STRINGS:
                    if b_str.lower() in low_s:
                        violations.append(f"{rel}:{node.lineno}: forbidden 3rd-degree string literal '{b_str}'")
    nf_path = ROOT_DIR / "src/frontends/neural_frontend.py"
    if nf_path.is_file():
        try:
            nf_tree = ast.parse(nf_path.read_text(encoding="utf-8"), filename="src/frontends/neural_frontend.py")
            for node in ast.walk(nf_tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "keyword":
                            violations.append(f"src/frontends/neural_frontend.py:{node.lineno}: forbidden 'import keyword' (use backend.reserved_keywords)")
                elif isinstance(node, ast.ImportFrom) and node.module == "keyword":
                    violations.append(f"src/frontends/neural_frontend.py:{node.lineno}: forbidden 'from keyword import' (use backend.reserved_keywords)")
        except SyntaxError as exc:
            violations.append(f"src/frontends/neural_frontend.py:{exc.lineno}: SyntaxError: {exc.msg}")
    return violations


def _check_tooling_neutrality() -> list[str]:
    """Verify manifest validators, auditors, and compilers stay independent of non-core domains."""
    domain_names, import_roots = _discover_non_core_domain_tokens()

    violations: list[str] = []
    for rel in sorted(TOOLING_CHECK_MODULES):
        py_path = ROOT_DIR / rel
        if not py_path.is_file():
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".", 1)[0].strip().lower()
                    if top_mod in import_roots:
                        violations.append(f"{rel}:{node.lineno}: non-core tooling import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                top_mod = (node.module or "").split(".", 1)[0].strip().lower()
                if top_mod in import_roots:
                    violations.append(f"{rel}:{node.lineno}: non-core tooling from-import '{node.module}'")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                toks = set(re.findall(r"[A-Za-z0-9_]+", node.value.lower()))
                hits = sorted(toks & domain_names)
                if hits:
                    violations.append(f"{rel}:{node.lineno}: non-core tooling reference {hits}")
    return violations


def _iter_scope_without_inner_classes(fn_node: ast.AST):
    """Yield AST nodes within a method scope, skipping nested class definitions."""
    stack: list[ast.AST] = list(getattr(fn_node, "body", ()))
    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.ClassDef):
            continue
        yield curr
        stack.extend(ast.iter_child_nodes(curr))


def _extract_self_attrs_from_target(tgt: ast.AST) -> set[str]:
    attrs: set[str] = set()
    for node in ast.walk(tgt):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            attrs.add(node.attr)
    return attrs


def _collect_self_attr_assignments(fn_node: ast.AST) -> set[str]:
    attrs: set[str] = set()
    for node in _iter_scope_without_inner_classes(fn_node):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                attrs.update(_extract_self_attrs_from_target(tgt))
        elif isinstance(node, ast.AnnAssign):
            attrs.update(_extract_self_attrs_from_target(node.target))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "self"
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attrs.add(node.args[1].value)
    return attrs


def _check_self_method_resolution() -> list[str]:
    """
    AST static gate: for classes in src/ whose inheritance closes within src/ (or object),
    verify every direct `self.<method>(...)` call resolves to a defined method/attribute
    on the class or its ancestors. Catches typos such as calling `self.get_type_kind`
    instead of `self.has_type_kind`.
    """
    src_dir = ROOT_DIR / "src"
    class_records: dict[str, dict] = {}
    parsed_files: list[tuple[str, ast.AST]] = []

    for py_path in sorted(src_dir.rglob("*.py")):
        if py_path.name in LEGACY_EXEMPT:
            continue
        rel = py_path.relative_to(ROOT_DIR).as_posix()
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError:
            continue
        parsed_files.append((rel, tree))

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            members: set[str] = set()
            has_getattr = False
            bases: list[str] = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)

            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(stmt.name)
                    if stmt.name == "__getattr__":
                        has_getattr = True
                    members.update(_collect_self_attr_assignments(stmt))
                elif isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            members.add(tgt.id)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    members.add(stmt.target.id)

            rec = class_records.setdefault(
                node.name,
                {"bases": set(), "members": set(), "has_getattr": False},
            )
            rec["bases"].update(bases)
            rec["members"].update(members)
            rec["has_getattr"] = rec["has_getattr"] or has_getattr

    def _is_closed_hierarchy(cls_name: str, seen: set[str]) -> bool:
        if cls_name in seen:
            return True
        rec = class_records.get(cls_name)
        if rec is None:
            return False
        if rec["has_getattr"]:
            return False
        seen.add(cls_name)
        for base in rec["bases"]:
            if base == "object":
                continue
            if base not in class_records or not _is_closed_hierarchy(base, seen):
                return False
        return True

    def _all_members(cls_name: str, seen: set[str]) -> set[str]:
        if cls_name in seen:
            return set()
        seen.add(cls_name)
        rec = class_records.get(cls_name)
        if rec is None:
            return set()
        out = set(rec["members"])
        for base in rec["bases"]:
            if base != "object":
                out.update(_all_members(base, seen))
        return out

    violations: list[str] = []
    for rel, tree in parsed_files:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if not _is_closed_hierarchy(node.name, set()):
                continue
            resolved_members = _all_members(node.name, set())
            for stmt in node.body:
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for inner in _iter_scope_without_inner_classes(stmt):
                    if (
                        isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and isinstance(inner.func.value, ast.Name)
                        and inner.func.value.id == "self"
                    ):
                        attr = inner.func.attr
                        if attr not in resolved_members:
                            violations.append(
                                f"{rel}:{inner.lineno}: {node.name}.{stmt.name} calls unresolved `self.{attr}(...)`"
                            )
    return violations


def main() -> int:
    has_pyflakes = importlib.util.find_spec("pyflakes") is not None

    neutrality_violations = _check_clean_module_neutrality()
    if neutrality_violations:
        print("[check_static] FAIL — domain/library boundary violations in clean core modules:\n")
        for line in neutrality_violations:
            print(f"  {line}")
        return 1

    sandbox_violations = _check_sandbox_import_neutrality()
    if sandbox_violations:
        print("[check_static] FAIL — non-core domain references in src/gevr_sandbox.py:\n")
        for line in sandbox_violations:
            print(f"  {line}")
        return 1

    ast_isolation_violations = _check_lowerer_ast_isolation()
    if ast_isolation_violations:
        print("[check_static] FAIL — target-AST isolation violations in src/derivation_lowerer.py:\n")
        for line in ast_isolation_violations:
            print(f"  {line}")
        return 1

    core_iso_violations = _check_universal_core_isolation()
    if core_iso_violations:
        print("[check_static] FAIL — 2nd/3rd-degree core isolation violations:\n")
        for line in core_iso_violations:
            print(f"  {line}")
        return 1

    tooling_violations = _check_tooling_neutrality()
    if tooling_violations:
        print("[check_static] FAIL — non-core domain references in tooling scripts:\n")
        for line in tooling_violations:
            print(f"  {line}")
        return 1

    schemes_dir = ROOT_DIR / "schemes"
    modules_dir = ROOT_DIR / "modules"
    if schemes_dir.is_dir() and modules_dir.is_dir():
        sys.path.insert(0, str(ROOT_DIR / "src"))
        from scheme_db import validate_scheme_purity
        scheme_violations = validate_scheme_purity(schemes_dir=schemes_dir, modules_dir=modules_dir)
        if scheme_violations:
            print("[check_static] FAIL — non-core domain references in schemes/*.json:\n")
            for line in scheme_violations:
                print(f"  {line}")
            return 1

    method_violations = _check_self_method_resolution()
    if method_violations:
        print("[check_static] FAIL — unresolved self.<method>() calls in src/:\n")
        for line in method_violations:
            print(f"  {line}")
        return 1

    hardcode_violations = _check_track1_zero_hardcode_regressions()
    if hardcode_violations:
        print("[check_static] FAIL — Track 1 zero-hardcode regression(s):\n")
        for line in hardcode_violations:
            print(f"  {line}")
        return 1

    if not has_pyflakes:
        print("[check_static] note: pyflakes not installed; AST architectural gates passed.")
        return 0
    cmd = [sys.executable, "-m", "pyflakes"] + TARGETS
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")

    undefined = []
    for line in output.splitlines():
        m = UNDEFINED_NAME_RE.search(line)
        if m:
            undefined.append(line.strip())

    if undefined:
        print("[check_static] FAIL — undefined names found:\n")
        for line in undefined:
            print(f"  {line}")
        print(f"\n{len(undefined)} undefined name(s). Fix these before merging.")
        return 1

    other = [l for l in output.splitlines() if l.strip()]
    print("[check_static] OK — no undefined names or architectural hygiene violations.")
    if other:
        print(f"[check_static] note: {len(other)} non-undefined pyflakes report(s) remain (unused imports/variables):")
        for line in other[:10]:
            print(f"  {line}")
        if len(other) > 10:
            print(f"  ... and {len(other) - 10} more")
    return 0


def _check_track1_zero_hardcode_regressions() -> list[str]:
    """AST regression checks ensuring Track 1 eliminated hardcodes never reappear."""
    violations: list[str] = []

    py_drv_path = ROOT_DIR / "src" / "drivers" / "python_driver.py"
    if py_drv_path.is_file():
        py_drv_txt = py_drv_path.read_text(encoding="utf-8")
        for banned in (
            "_SAFE_PURE_BUILTINS",
            "_SAFE_PURE_METHODS",
            "synthetic_type_error_markers",
            "real_bug_type_error_markers",
            "hard_confinement_markers",
            "soft_confinement_markers",
        ):
            if banned in py_drv_txt:
                violations.append(f"src/drivers/python_driver.py: banned hardcoded symbol '{banned}'")

    pipe_path = ROOT_DIR / "src" / "strata_pipeline.py"
    if pipe_path.is_file():
        pipe_txt = pipe_path.read_text(encoding="utf-8")
        if 're.findall(r"\\w+"' in pipe_txt:
            violations.append("src/strata_pipeline.py: raw re.findall(r'\\w+') identifier scraping detected")

    nf_path = ROOT_DIR / "src" / "frontends" / "neural_frontend.py"
    if nf_path.is_file():
        nf_tree = ast.parse(nf_path.read_text(encoding="utf-8"), filename=str(nf_path))
        for node in ast.walk(nf_tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_namespace_segment_terms":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "sub":
                        violations.append("src/frontends/neural_frontend.py: raw re.sub identifier renaming in _namespace_segment_terms")

    ts_path = ROOT_DIR / "src" / "type_system.py"
    if ts_path.is_file():
        if "_ENGLISH_MONTHS" in ts_path.read_text(encoding="utf-8"):
            violations.append("src/type_system.py: hardcoded _ENGLISH_MONTHS dictionary detected")

    db_path = ROOT_DIR / "src" / "dynamic_budget.py"
    if db_path.is_file():
        if "_SEVERITY_MAP" in db_path.read_text(encoding="utf-8"):
            violations.append("src/dynamic_budget.py: hardcoded _SEVERITY_MAP lookup table detected")

    # Permanent guards for Hardcode-Zero Sweep (Categories A & B)
    ec_path = ROOT_DIR / "src" / "effect_calculus.py"
    if ec_path.is_file() and "_LEGACY_KIND_MAP" in ec_path.read_text(encoding="utf-8"):
        violations.append("src/effect_calculus.py: hardcoded _LEGACY_KIND_MAP detected")

    sb_path = ROOT_DIR / "src" / "drivers" / "python" / "gevr_sandbox.py"
    if sb_path.is_file():
        sb_txt = sb_path.read_text(encoding="utf-8")
        if "_EXTRINSIC_ERROR_MARKERS" in sb_txt or "No such file or directory" in sb_txt:
            violations.append("src/drivers/python/gevr_sandbox.py: hardcoded English extrinsic error phrase detected")

    if ts_path.is_file() and "_CJK_DATE_RE" in ts_path.read_text(encoding="utf-8"):
        violations.append("src/type_system.py: hardcoded _CJK_DATE_RE detected")

    if nf_path.is_file() and "acme_io" in nf_path.read_text(encoding="utf-8"):
        violations.append("src/frontends/neural_frontend.py: hardcoded acme_io exemplar string detected")

    for ml_rel in ("src/reranker.py", "src/inference.py"):
        ml_path = ROOT_DIR / ml_rel
        if ml_path.is_file():
            ml_low = ml_path.read_text(encoding="utf-8").lower()
            if "out of memory" in ml_low or "exceed max_length" in ml_low:
                violations.append(f"{ml_rel}: hardcoded English OOM/overflow phrase detected")

    ext_path = ROOT_DIR / "src" / "drivers" / "external_driver.py"
    if ext_path.is_file() and "aborting due to " in ext_path.read_text(encoding="utf-8").lower():
        violations.append("src/drivers/external_driver.py: hardcoded 'aborting due to ' phrase detected")

    return violations


if __name__ == "__main__":
    sys.exit(main())
