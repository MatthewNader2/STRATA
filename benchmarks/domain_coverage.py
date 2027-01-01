#!/usr/bin/env python3
"""
benchmarks/domain_coverage.py — Dynamic Universe-Coverage Filter & Expansion Ledger.

Partitions external benchmarks (DS-1000, BigCodeBench) strictly by the modules and
aliases declared in `modules/*.json`.
Adding a new manifest `modules/<domain>.json` automatically graduates its tasks into
the filtered `in_domain` benchmark split.
"""
from __future__ import annotations

import ast
import builtins
import collections
import json
from pathlib import Path
import textwrap
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

_STD_CONTAINER_METHODS: Set[str] = {
    "append", "clear", "copy", "count", "extend", "index", "insert", "pop", "remove", "reverse", "sort",
    "get", "items", "keys", "setdefault", "update", "values", "add", "discard", "union", "intersection",
    "difference", "capitalize", "casefold", "center", "encode", "endswith", "find", "format", "isalnum",
    "isalpha", "isascii", "isdecimal", "isdigit", "isidentifier", "islower", "isnumeric", "isprintable",
    "isspace", "istitle", "isupper", "join", "ljust", "lower", "lstrip", "partition", "removeprefix",
    "removesuffix", "replace", "rfind", "rindex", "rjust", "rpartition", "rsplit", "rstrip", "split",
    "splitlines", "startswith", "strip", "swapcase", "title", "translate", "upper", "zfill", "decode",
}
_BUILTIN_NAMES_SET: Set[str] = set(dir(builtins))


def _mask_template_braces(tmpl: str) -> str:
    """Replace `{placeholder}` spans cleanly with valid Python identifiers for AST parsing."""
    out: List[str] = []
    i = 0
    n = len(tmpl)
    idx = 0
    while i < n:
        if tmpl[i] == "{":
            if i + 1 < n and tmpl[i + 1] == "{":
                out.append("{")
                i += 2
                continue
            j = tmpl.find("}", i + 1)
            if j != -1:
                out.append(f"_ph_{idx}")
                idx += 1
                i = j + 1
                continue
        elif tmpl[i] == "}" and i + 1 < n and tmpl[i + 1] == "}":
            out.append("}")
            i += 2
            continue
        out.append(tmpl[i])
        i += 1
    return "".join(out)


def load_universe_api_symbols(modules_dir: Path) -> Set[str]:
    """
    Scan `modules_dir/*.json` dynamically and extract all invoked function/method/attribute
    API symbols from `code_template` strings across all loaded morphisms.
    """
    syms: Set[str] = set()
    mod_dir = Path(modules_dir)
    if not mod_dir.is_dir():
        return syms
    for json_path in sorted(mod_dir.glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for morph in data.get("morphisms") or ():
            if not isinstance(morph, dict):
                continue
            tmpl = str(morph.get("code_template") or "").strip()
            if not tmpl:
                continue
            masked = _mask_template_braces(tmpl)
            try:
                tree = ast.parse(masked)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        syms.add(node.func.attr)
                    elif isinstance(node.func, ast.Name) and not node.func.id.startswith("_ph_"):
                        syms.add(node.func.id)
                elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Store):
                    if not node.attr.startswith("_"):
                        syms.add(node.attr)
    return syms


def _parse_python_snippet(code_text: str) -> Optional[ast.AST]:
    """Parse standalone Python code or indented/return fragments safely."""
    dedented = textwrap.dedent(str(code_text or "")).strip("\n")
    if not dedented.strip():
        return None
    try:
        return ast.parse(dedented)
    except SyntaxError:
        wrapped = "def _strata_snippet():\n" + textwrap.indent(dedented, "    ")
        try:
            return ast.parse(wrapped)
        except SyntaxError:
            return None


def extract_code_api_symbols(code_text: str) -> Optional[Set[str]]:
    """
    Offline benchmark curation helper: AST-parse `code_text` and extract invoked
    third-party/library API symbol names (excluding builtins, container methods, and local defs).
    Returns `None` when `code_text` is non-empty yet unparseable (fail closed).
    NEVER called inside STRATA synthesis!
    """
    if not str(code_text or "").strip():
        return set()
    tree = _parse_python_snippet(code_text)
    if tree is None:
        return None

    local_defs: Set[str] = {"_strata_snippet"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local_defs.add(node.name)

    api_syms: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                name = node.func.attr
                if name not in _STD_CONTAINER_METHODS and name not in _BUILTIN_NAMES_SET and name not in local_defs:
                    api_syms.add(name)
            elif isinstance(node.func, ast.Name):
                name = node.func.id
                if name not in _BUILTIN_NAMES_SET and name not in local_defs:
                    api_syms.add(name)
    return api_syms


def is_task_basis_complete(
    row: Dict[str, Any],
    required_domains: Iterable[str],
    loaded_tokens: Set[str],
    code_field: str,
    universe_api_symbols: Set[str],
) -> Tuple[bool, List[str]]:
    """
    Verify both library-level coverage (`required_domains <= loaded_tokens`) and
    API-level morphism coverage (every invoked API symbol in `row[code_field]` is present in `universe_api_symbols`).
    """
    missing_doms = sorted(r for r in required_domains if r not in loaded_tokens)
    if missing_doms:
        return False, missing_doms
    api_syms = extract_code_api_symbols(str(row.get(code_field) or ""))
    if api_syms is None:
        return False, ["UNPARSEABLE_CODE"]
    missing_apis = sorted(s for s in api_syms if s not in universe_api_symbols)
    return len(missing_apis) == 0, missing_apis


def load_universe_import_tokens(modules_dir: Path) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """
    Scan `modules_dir/*.json` dynamically and return:
      (all_declared_module_and_alias_tokens, per_module_tokens)
    """
    per_module: Dict[str, Set[str]] = {}
    all_tokens: Set[str] = set()
    mod_dir = Path(modules_dir)
    if not mod_dir.is_dir():
        return all_tokens, per_module

    for json_path in sorted(mod_dir.glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        mod_name = str(data.get("module") or json_path.stem).strip().lower()
        if not mod_name:
            continue
        tokens: Set[str] = {mod_name}
        for al in data.get("aliases") or ():
            al_s = str(al or "").strip().lower()
            if al_s:
                tokens.add(al_s)
        if bool(data.get("is_core", False)):
            lang_spec = data.get("language_spec")
            if isinstance(lang_spec, dict):
                for std_m in lang_spec.get("core_stdlib_modules") or ():
                    sm = str(std_m or "").strip().lower()
                    if sm:
                        tokens.add(sm)
        per_module[mod_name] = tokens
        all_tokens.update(tokens)

    return all_tokens, per_module


def _extract_python_import_roots(code_text: str) -> Set[str]:
    """Extract top-level imported module names from a Python snippet using the AST."""
    roots: Set[str] = set()
    for raw_ln in str(code_text or "").splitlines():
        line = raw_ln.strip()
        if line.startswith("import "):
            rest = line[7:].split("#", 1)[0]
            for part in rest.split(","):
                tok = part.strip().split()
                if not tok:
                    continue
                root = tok[0].split(".", 1)[0].strip().lower()
                if root.isidentifier():
                    roots.add(root)
        elif line.startswith("from ") and " import " in line:
            mod_part = line[5:].split(" import ", 1)[0].strip()
            root = mod_part.split(".", 1)[0].strip().lower()
            if root.isidentifier():
                roots.add(root)
    return roots


def _extract_tag_blocks(text: str, open_tag: str = "<code>", close_tag: str = "</code>") -> List[str]:
    blocks: List[str] = []
    pos = 0
    s = str(text or "")
    while True:
        idx = s.find(open_tag, pos)
        if idx == -1:
            break
        start = idx + len(open_tag)
        end = s.find(close_tag, start)
        if end == -1:
            blocks.append(s[start:])
            break
        blocks.append(s[start:end])
        pos = end + len(close_tag)
    return blocks


def extract_ds1000_required_domains(row: Dict[str, Any]) -> Set[str]:
    """Extract required domain roots for a DS-1000 row from metadata + prompt <code> + reference_code."""
    reqs: Set[str] = set()
    meta = row.get("metadata") or {}
    if isinstance(meta, dict):
        lib = str(meta.get("library") or row.get("library") or "").strip().lower()
        if lib:
            reqs.add(lib)
    for blk in _extract_tag_blocks(str(row.get("prompt") or "")):
        reqs.update(_extract_python_import_roots(blk))
    ref_code = str(row.get("reference_code") or "")
    if ref_code:
        reqs.update(_extract_python_import_roots(ref_code))
    return reqs


def extract_bcb_required_domains(row: Dict[str, Any]) -> Set[str]:
    """Extract required domain roots from a BigCodeBench row's `libs` field."""
    raw_libs = row.get("libs") or ()
    if isinstance(raw_libs, str):
        try:
            raw_libs = ast.literal_eval(raw_libs)
        except Exception:
            raw_libs = [s.strip(" '\"") for s in raw_libs.strip("[]").split(",") if s.strip()]
    return {str(x).strip().lower() for x in raw_libs if str(x or "").strip()}


def partition_tasks_by_universe(
    rows: Iterable[Dict[str, Any]],
    extract_fn: Callable[[Dict[str, Any]], Set[str]],
    loaded_tokens: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], collections.Counter, Dict[str, List[str]]]:
    """
    Partition `rows` into:
      - `in_domain`: every required domain in `extract_fn(row)` is present in `loaded_tokens`
      - `deferred`: at least one required domain is missing from `loaded_tokens`
      - `missing_counts`: Counter mapping each missing domain -> count of deferred tasks needing it
      - `deferred_ids_by_missing`: mapping missing domain -> sample task IDs
    """
    in_domain: List[Dict[str, Any]] = []
    deferred: List[Dict[str, Any]] = []
    missing_counts: collections.Counter = collections.Counter()
    deferred_ids: Dict[str, List[str]] = collections.defaultdict(list)

    for idx, row in enumerate(rows):
        reqs = extract_fn(row)
        missing = sorted(r for r in reqs if r not in loaded_tokens)
        enriched = dict(row)
        enriched["_required_domains"] = sorted(reqs)
        enriched["_missing_domains"] = missing
        if not missing:
            in_domain.append(enriched)
        else:
            deferred.append(enriched)
            tid = str(row.get("id") or row.get("task_id") or f"row_{idx}")
            for m in missing:
                missing_counts[m] += 1
                if len(deferred_ids[m]) < 8:
                    deferred_ids[m].append(tid)

    return in_domain, deferred, missing_counts, dict(deferred_ids)


def generate_expansion_ledger_markdown(
    modules_dir: Path,
    ds1000_rows: Optional[List[Dict[str, Any]]] = None,
    bcb_rows: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a Markdown ledger showing in-domain vs. deferred tasks and missing modules."""
    loaded_tokens, per_mod = load_universe_import_tokens(modules_dir)
    universe_apis = load_universe_api_symbols(modules_dir)
    lines: List[str] = [
        "# Dynamic External Benchmark Coverage & Future Domain Expansion Ledger",
        "",
        f"Computed dynamically against loaded manifests in `{modules_dir}` (**{len(per_mod)} modules**, **{len(universe_apis)} indexed API symbols**).",
        "",
        f"- **Loaded modules:** `{', '.join(sorted(per_mod.keys()))}`",
        "- **Graduation invariant:** Whenever a new `modules/<domain>.json` manifest (with matching `module` / `aliases`) is added, running `--filter-mode in_domain` automatically promotes every deferred task whose missing dependency set becomes empty into the evaluable slice, and `--filter-mode basis_complete` further requires every invoked API symbol to exist in the compiled morphism universe.",
        "",
    ]

    ds_miss_counts: collections.Counter = collections.Counter()
    ds_ids: Dict[str, List[str]] = {}
    if ds1000_rows is not None:
        ds_in, ds_def, ds_miss_counts, ds_ids = partition_tasks_by_universe(
            ds1000_rows, extract_ds1000_required_domains, loaded_tokens
        )
        ds_basis_complete = sum(
            1
            for r in ds_in
            if is_task_basis_complete(
                r,
                r.get("_required_domains", ()),
                loaded_tokens,
                "reference_code",
                universe_apis,
            )[0]
        )
        in_by_lib = collections.Counter(
            str((r.get("metadata") or {}).get("library") or r.get("library") or "unknown")
            for r in ds_in
        )
        tot_by_lib = collections.Counter(
            str((r.get("metadata") or {}).get("library") or r.get("library") or "unknown")
            for r in ds1000_rows
        )
        lines.extend(
            [
                "## 1. DS-1000 Domain Coverage",
                "",
                f"- **In-Domain Evaluable (Libraries <= Loaded):** `{len(ds_in)} / {len(ds1000_rows)}` (`{100.0 * len(ds_in) / max(1, len(ds1000_rows)):.1f}%`)",
                f"- **Basis-Complete Evaluable (Libs + APIs <= Universe):** `{ds_basis_complete} / {len(ds1000_rows)}` (`{100.0 * ds_basis_complete / max(1, len(ds1000_rows)):.1f}%`)",
                f"- **Deferred (Missing Domains):** `{len(ds_def)} / {len(ds1000_rows)}`",
                "",
                "| Library | Total Tasks | In-Domain Tasks | Deferred Tasks | Primary Blocker(s) |",
                "| :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for lib in sorted(tot_by_lib.keys()):
            tot = tot_by_lib[lib]
            inc = in_by_lib[lib]
            def_c = tot - inc
            blockers = sorted(
                {
                    m
                    for r in ds_def
                    if str((r.get("metadata") or {}).get("library") or r.get("library") or "unknown") == lib
                    for m in r.get("_missing_domains", ())
                }
            )
            b_str = ", ".join(f"`{b}`" for b in blockers[:6]) if blockers else "—"
            lines.append(f"| `{lib}` | {tot} | {inc} | {def_c} | {b_str} |")
        lines.append("")

    bcb_miss_counts: collections.Counter = collections.Counter()
    bcb_ids: Dict[str, List[str]] = {}
    if bcb_rows is not None:
        bcb_in, bcb_def, bcb_miss_counts, bcb_ids = partition_tasks_by_universe(
            bcb_rows, extract_bcb_required_domains, loaded_tokens
        )
        bcb_basis_complete = sum(
            1
            for r in bcb_in
            if is_task_basis_complete(
                r,
                r.get("_required_domains", ()),
                loaded_tokens,
                "canonical_solution",
                universe_apis,
            )[0]
        )
        lines.extend(
            [
                "## 2. BigCodeBench-Instruct Coverage",
                "",
                f"- **Strictly In-Domain (`libs <= loaded`):** `{len(bcb_in)} / {len(bcb_rows)}` (`{100.0 * len(bcb_in) / max(1, len(bcb_rows)):.1f}%`)",
                f"- **Basis-Complete (`libs + APIs <= universe`):** `{bcb_basis_complete} / {len(bcb_rows)}` (`{100.0 * bcb_basis_complete / max(1, len(bcb_rows)):.1f}%`)",
                f"- **Deferred (Missing Domains):** `{len(bcb_def)} / {len(bcb_rows)}`",
                "",
            ]
        )

    all_missing = sorted(
        set(ds_miss_counts.keys()) | set(bcb_miss_counts.keys()),
        key=lambda k: (-(ds_miss_counts[k] + bcb_miss_counts[k]), k),
    )
    if all_missing:
        lines.extend(
            [
                "## 3. Future Domain Backlog (Tasks Unlocked Upon Adding `modules/<domain>.json`)",
                "",
                "| Missing Domain | Proposed Manifest | DS-1000 Tasks Referencing | BigCodeBench Tasks Referencing | Sample Task IDs |",
                "| :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for dom in all_missing[:30]:
            samples = (ds_ids.get(dom, [])[:2] + bcb_ids.get(dom, [])[:2])[:4]
            s_str = ", ".join(f"`{x}`" for x in samples) if samples else "—"
            lines.append(
                f"| `{dom}` | `modules/{dom}.json` | {ds_miss_counts[dom]} | {bcb_miss_counts[dom]} | {s_str} |"
            )
        lines.append("")

    return "\n".join(lines)
