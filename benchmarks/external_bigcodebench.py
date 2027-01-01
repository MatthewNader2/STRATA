#!/usr/bin/env python3
"""
benchmarks/external_bigcodebench.py - Neutral External Execution Benchmark (BigCodeBench-Instruct).

Fetches & caches BigCodeBench (`bigcode/bigcodebench`, split `v0.1.3`) via HuggingFace's
datasets-server JSON endpoint (avoiding optional pyarrow dependencies), filters to tasks whose
`libs` overlap STRATA's library universe, and evaluates STRATA (Profile E + Reranker) vs.
Pure and RAG-SKILL.md GGUF baselines against official `unittest` test suites.

Strict honesty rules:
  - Only official `unittest` exit code 0 counts as `passed=True, acceptable=True`.
  - Clean STRATA refusals are logged transparently as `OUT_OF_BASIS_REFUSAL` (`acceptable=False`).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
import urllib.parse
import urllib.request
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
    extract_bcb_required_domains,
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

BCB_DATASET = "bigcode/bigcodebench"
BCB_SPLIT = "v0.1.3"
OVERLAP_LIBS: Set[str] = {
    "numpy",
    "pandas",
    "matplotlib",
    "sklearn",
    "scikit-learn",
    "cv2",
    "pil",
    "pillow",
    "sqlite3",
    "requests",
    "seaborn",
    "cryptography",
    "scipy",
    "pathlib",
}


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


def _simplify_bcb_annotation(node: Optional[ast.AST]) -> Optional[str]:
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        head = _simplify_bcb_annotation(node.value)
        if not head:
            return None
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            args = [_simplify_bcb_annotation(el) or "any" for el in sl.elts]
        else:
            args = [_simplify_bcb_annotation(sl) or "any"]
        return f"{head}[{', '.join(args)}]"
    return None


def _python_val_carrier(val: Any) -> Optional[str]:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list"
    if isinstance(val, tuple):
        return "tuple"
    if isinstance(val, dict):
        return "dict"
    return None


def extract_bcb_lambda_signature(
    code_prompt: str,
    entry_point: str = "task_func",
    instruct_prompt: str = "",
) -> Tuple[Optional[str], List[str], Dict[str, Any], Dict[str, str]]:
    """
    AST extractor for BigCodeBench `def entry_point(...)` signatures.
    Inspects ONLY public `code_prompt` & `instruct_prompt`; NEVER reads `canonical_solution` or `test`.
    Returns `(function_name, function_params, function_defaults, initial_context)`.
    """
    src = str(code_prompt or "").rstrip()
    if not src:
        return entry_point or None, [], {}, {}
    tree = None
    for candidate in (src, src + "\n    pass\n"):
        try:
            tree = ast.parse(candidate)
            break
        except SyntaxError:
            continue
    if tree is None:
        return entry_point or None, [], {}, {}

    fn_node: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == entry_point:
                fn_node = node
                break
            if fn_node is None:
                fn_node = node
    if fn_node is None:
        return entry_point or None, [], {}, {}

    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    kw_args = list(fn_node.args.kwonlyargs)
    params: List[str] = [a.arg for a in pos_args] + [a.arg for a in kw_args]
    defaults: Dict[str, Any] = {}
    gamma0: Dict[str, str] = {}

    n_defs = len(fn_node.args.defaults)
    if n_defs > 0:
        for arg_node, def_node in zip(pos_args[-n_defs:], fn_node.args.defaults):
            try:
                val = ast.literal_eval(def_node)
                defaults[arg_node.arg] = val
                car = _python_val_carrier(val)
                if car:
                    gamma0[arg_node.arg] = car
            except Exception:
                pass
    for arg_node, def_node in zip(kw_args, fn_node.args.kw_defaults):
        if def_node is not None:
            try:
                val = ast.literal_eval(def_node)
                defaults[arg_node.arg] = val
                car = _python_val_carrier(val)
                if car:
                    gamma0[arg_node.arg] = car
            except Exception:
                pass

    for arg_node in pos_args + kw_args:
        ann_car = _simplify_bcb_annotation(arg_node.annotation)
        if ann_car:
            gamma0[arg_node.arg] = ann_car

    doc_sources = [ast.get_docstring(fn_node) or "", str(instruct_prompt or "")]
    param_set = set(params)
    for doc in doc_sources:
        if not doc:
            continue
        for line in doc.splitlines():
            s = line.strip()
            if not s or "(" not in s or ")" not in s:
                continue
            lpar = s.find("(")
            rpar = s.find(")", lpar + 1)
            if lpar <= 0 or rpar <= lpar + 1:
                continue
            pname = s[:lpar].strip().lstrip("-* `").rstrip("`")
            if pname not in param_set or pname in gamma0:
                continue
            raw_t = s[lpar + 1 : rpar].split(",", 1)[0].strip()
            if " of " in raw_t:
                raw_t = raw_t.split(" of ", 1)[0].strip()
            if not raw_t:
                continue
            if "." in raw_t and "[" not in raw_t:
                raw_t = raw_t.rsplit(".", 1)[-1].strip()
            try:
                parsed_t = _simplify_bcb_annotation(ast.parse(raw_t, mode="eval").body)
            except SyntaxError:
                parsed_t = raw_t if raw_t.isidentifier() else None
            if parsed_t:
                gamma0[pname] = parsed_t

    return fn_node.name, params, defaults, gamma0


def _split_top_level_commas(inner: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in inner:
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_bcb_return_carrier(raw_type: str) -> str:
    t = str(raw_type or "").strip().strip("`")
    low_outer = t.lower()
    if low_outer.startswith(("optional[", "typing.optional[")) and t.endswith("]"):
        inner = t[t.find("[") + 1 : -1].strip()
        norm_inner = _normalize_bcb_return_carrier(inner)
        if norm_inner.lower().startswith("union[") and norm_inner.endswith("]"):
            inner_parts = _split_top_level_commas(norm_inner[6:-1])
            if not any(p.strip().lower() in ("none", "nonetype") for p in inner_parts):
                inner_parts.append("None")
            return f"Union[{', '.join(inner_parts)}]"
        return f"Union[{norm_inner}, None]"
    if low_outer.startswith(("union[", "typing.union[")) and t.endswith("]"):
        inner = t[t.find("[") + 1 : -1].strip()
        parts = [_normalize_bcb_return_carrier(p) for p in _split_top_level_commas(inner) if p.strip()]
        if parts:
            return f"Union[{', '.join(parts)}]"
    if "." in t and "[" not in t:
        t = t.rsplit(".", 1)[-1].strip()
    low = t.lower()
    if low in ("pd.dataframe", "dataframe", "pandas.dataframe"):
        return "DataFrame"
    if low in ("pd.series", "series", "pandas.series"):
        return "Series"
    if low in ("plt.axes", "axes", "matplotlib.axes.axes"):
        return "Axes"
    if low in ("plt.figure", "figure", "matplotlib.figure.figure"):
        return "Figure"
    if low in ("np.ndarray", "ndarray", "numpy.ndarray"):
        return "ndarray"
    if low in ("none", "nonetype"):
        return "None"
    return t or "any"


def extract_bcb_return_spec(code_prompt: str, instruct_prompt: str = "") -> Tuple[int, List[str]]:
    """
    Extractor for BigCodeBench expected return tuple arity and element carriers
    from public annotations and `Returns:` / `The function should output with:` sections.
    Never reads `canonical_solution` or `test`.
    """
    sources: List[str] = []
    src = str(code_prompt or "").rstrip()
    if src:
        for cand in (src, src + "\n    pass\n"):
            try:
                tree = ast.parse(cand)
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef):
                        doc = ast.get_docstring(node) or ""
                        if doc:
                            sources.append(doc)
                        if node.returns is not None:
                            ann = _simplify_bcb_annotation(node.returns) or ""
                            ann_l = ann.lower()
                            if ann_l.startswith("tuple[") and ann.endswith("]"):
                                elems = _split_top_level_commas(ann[6:-1])
                                if len(elems) >= 2 and "..." not in elems:
                                    return len(elems), [_normalize_bcb_return_carrier(e) for e in elems]
                            elif ann:
                                return 1, [_normalize_bcb_return_carrier(ann)]
                        break
                break
            except SyntaxError:
                continue
    if instruct_prompt:
        sources.append(str(instruct_prompt))

    for doc in sources:
        lines = doc.splitlines()
        in_returns = False
        ret_lines: List[Tuple[int, str]] = []
        for raw_ln in lines:
            st = raw_ln.strip()
            low = st.lower()
            ind = len(raw_ln) - len(raw_ln.lstrip())
            if not in_returns:
                if (
                    low == "returns:"
                    or low.startswith("returns:")
                    or low.startswith("the function should output with:")
                ):
                    in_returns = True
                    after = st.split(":", 1)[1].strip() if ":" in st else ""
                    if after:
                        ret_lines.append((ind, after))
                continue
            if low.endswith(":") and low[:-1] in (
                "args", "arguments", "parameters", "raises", "notes", "note",
                "examples", "example", "requirements", "you should write self-contained code starting with",
            ):
                break
            if low.startswith("you should write self-contained code") or low.startswith("```"):
                break
            if st:
                ret_lines.append((ind, st))
                if len(ret_lines) >= 8:
                    break
        if not ret_lines:
            continue
        joined = " ".join(txt for _, txt in ret_lines)
        j_low = joined.lower()
        for prefix in ("tuple[", "typing.tuple["):
            idx = j_low.find(prefix)
            if idx != -1:
                start_br = idx + len(prefix)
                depth = 1
                end_br = start_br
                while end_br < len(joined) and depth > 0:
                    if joined[end_br] == "[":
                        depth += 1
                    elif joined[end_br] == "]":
                        depth -= 1
                    end_br += 1
                elems = _split_top_level_commas(joined[start_br : max(start_br, end_br - 1)])
                if len(elems) >= 2 and "..." not in elems:
                    return len(elems), [_normalize_bcb_return_carrier(e) for e in elems]
        item_carriers: List[str] = []
        _ignored_heads = {
            "tuple", "a tuple containing", "note", "notes", "raises",
            "example", "examples", "returns", "return", "output", "where",
        }
        _known_type_heads = {
            "dataframe", "series", "axes", "figure", "ndarray", "int", "float",
            "str", "bool", "list", "dict", "tuple", "set", "bytes", "any", "object",
        }
        top_item_ind: Optional[int] = None
        for ind, ln in ret_lines:
            if ":" not in ln:
                continue
            head = ln.split(":", 1)[0].strip().lstrip("-* `").rstrip("`")
            if head.lower() in _ignored_heads or " " in head:
                continue
            if ln.lstrip().startswith(("-", "*")) and top_item_ind is not None and ind > top_item_ind:
                continue
            head_tok = head.split("(", 1)[0].strip()
            base_tok = head_tok.split("[", 1)[0].strip()
            if not base_tok or not all(seg.isidentifier() for seg in base_tok.split(".")):
                continue
            norm = _normalize_bcb_return_carrier(head_tok)
            rhs_low = ln.split(":", 1)[1].lower()
            if (
                ("or none" in rhs_low or "none if" in rhs_low or "none when" in rhs_low)
                and not any(p.strip().lower() in ("none", "nonetype") for p in _split_top_level_commas(norm[6:-1]) if norm.lower().startswith("union["))
                and norm.lower() not in ("none", "nonetype", "any")
            ):
                norm = f"Union[{norm}, None]"
            norm_head = norm.split("[", 1)[0].strip().lower()
            is_known = norm_head in _known_type_heads or norm_head in ("union", "optional") or "." in head_tok or "[" in head_tok
            if norm and norm != "any" and is_known:
                if top_item_ind is None:
                    top_item_ind = ind
                elif ind > top_item_ind + 1:
                    continue
                item_carriers.append(norm)
        if len(item_carriers) >= 2:
            return len(item_carriers), item_carriers
        first = ret_lines[0][1].strip()
        first_head = first.split(":", 1)[0].strip().lower()
        _is_explicit_tuple_head = (
            first.startswith("(")
            or first_head == "tuple"
            or first_head.startswith("tuple ")
            or first_head.startswith("tuple[")
            or first_head.startswith("a tuple")
        )
        if _is_explicit_tuple_head:
            if "(" in first and ")" in first:
                lpar = first.find("(")
                rpar = first.rfind(")")
                if rpar > lpar + 1:
                    elems = _split_top_level_commas(first[lpar + 1 : rpar])
                    if len(elems) >= 2:
                        return len(elems), [_normalize_bcb_return_carrier(e) for e in elems]
            if not first.startswith("("):
                return -2, []
        if len(item_carriers) == 1:
            return 1, item_carriers
    return 1, []


def extract_bcb_return_arity(code_prompt: str, instruct_prompt: str = "") -> int:
    """
    Extractor for BigCodeBench expected return tuple arity from public docstring `Returns:`.
    Never reads `canonical_solution` or `test`.
    """
    arity, _ = extract_bcb_return_spec(code_prompt, instruct_prompt=instruct_prompt)
    return abs(arity) if arity < 0 else arity


def _fetch_bcb_rows(cache_file: Path, *, max_fetch: int = 300) -> List[Dict[str, Any]]:
    if cache_file.is_file():
        return [json.loads(ln) for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    page_size = 100
    offset = 0
    while offset < max_fetch:
        qs = urllib.parse.urlencode(
            {
                "dataset": BCB_DATASET,
                "config": "default",
                "split": BCB_SPLIT,
                "offset": offset,
                "length": min(page_size, max_fetch - offset),
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        chunk = [item["row"] for item in (payload.get("rows") or ()) if isinstance(item, dict) and item.get("row")]
        if not chunk:
            break
        rows.extend(chunk)
        if len(chunk) < page_size:
            break
        offset += page_size

    cache_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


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


def load_bigcodebench_tasks(
    *,
    max_tasks: int = 40,
    max_fetch: int = 300,
    cache_dir: Optional[Path] = None,
    filter_mode: str = "all",
    modules_dir: Optional[Path] = None,
    expansion_ledger_path: Optional[Path] = None,
    frozen_task_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Fetch/cache BigCodeBench-Instruct tasks overlapping STRATA's library universe or strictly in-domain."""
    cdir = Path(cache_dir or (ROOT_DIR / "test_logs" / "bcb_cache"))
    fetch_cap = max(1, int(max_fetch))
    raw_rows = _fetch_bcb_rows(cdir / f"bcb_{BCB_SPLIT}_{fetch_cap}.jsonl", max_fetch=fetch_cap)

    eff_mods_dir = Path(modules_dir or (ROOT_DIR / "modules"))
    loaded_tokens, _ = load_universe_import_tokens(eff_mods_dir)
    universe_apis = load_universe_api_symbols(eff_mods_dir) if filter_mode == "basis_complete" else set()
    if expansion_ledger_path is not None:
        ledger_md = generate_expansion_ledger_markdown(eff_mods_dir, bcb_rows=raw_rows)
        Path(expansion_ledger_path).parent.mkdir(parents=True, exist_ok=True)
        Path(expansion_ledger_path).write_text(ledger_md, encoding="utf-8")

    want_frozen = [str(tid).strip() for tid in (frozen_task_ids or ()) if str(tid).strip()]
    if want_frozen:
        by_id: Dict[str, Dict[str, Any]] = {}
        for row in raw_rows:
            libs = sorted(extract_bcb_required_domains(row))
            missing = [lb for lb in libs if lb not in loaded_tokens]
            prim_lib = next((lb for lb in libs if lb in loaded_tokens or lb in OVERLAP_LIBS), libs[0] if libs else "misc")
            tid = str(row.get("task_id") or "").replace("/", "_")
            by_id[tid] = {
                "id": tid,
                "group": f"bcb_{prim_lib}",
                "kind": "bcb_exec",
                "expected": "synthesize",
                "domain_set": "default",
                "libs": libs,
                "required_domains": libs,
                "missing_domains": missing,
                "entry_point": str(row.get("entry_point") or "task_func"),
                "prompt": str(row.get("instruct_prompt") or ""),
                "code_prompt": str(row.get("code_prompt") or ""),
                "canonical_solution": str(row.get("canonical_solution") or ""),
                "test": str(row.get("test") or ""),
            }
        return [by_id[tid] for tid in want_frozen if tid in by_id]

    filtered: List[Dict[str, Any]] = []
    for row in raw_rows:
        libs = sorted(extract_bcb_required_domains(row))
        missing = [lb for lb in libs if lb not in loaded_tokens]
        if filter_mode == "in_domain":
            if missing:
                continue
        elif filter_mode == "basis_complete":
            ok_bc, _ = is_task_basis_complete(row, libs, loaded_tokens, "canonical_solution", universe_apis)
            if not ok_bc:
                continue
        else:
            if not (set(libs) & OVERLAP_LIBS):
                continue
        prim_lib = next((lb for lb in libs if lb in loaded_tokens or lb in OVERLAP_LIBS), libs[0] if libs else "misc")
        filtered.append(
            {
                "id": str(row.get("task_id") or "").replace("/", "_"),
                "group": f"bcb_{prim_lib}",
                "kind": "bcb_exec",
                "expected": "synthesize",
                "domain_set": "default",
                "libs": libs,
                "required_domains": libs,
                "missing_domains": missing,
                "entry_point": str(row.get("entry_point") or "task_func"),
                "prompt": str(row.get("instruct_prompt") or ""),
                "code_prompt": str(row.get("code_prompt") or ""),
                "canonical_solution": str(row.get("canonical_solution") or ""),
                "test": str(row.get("test") or ""),
            }
        )

    return [filtered[i] for i in _even_indices(len(filtered), max_tasks)]


def evaluate_bigcodebench_code(
    candidate_code: str,
    task: Dict[str, Any],
    *,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    """Execute candidate solution against official BigCodeBench unittest suite."""
    raw_code = str(candidate_code or "").strip("\r\n")
    if not raw_code.strip():
        return {"status": "NO_CODE", "passed": False, "acceptable": False, "detail": "Empty candidate code"}

    entry = str(task.get("entry_point") or "task_func")
    if f"def {entry}" in raw_code:
        full_code = raw_code
    else:
        lines = raw_code.splitlines()
        first_non_empty = next((ln for ln in lines if ln.strip()), "")
        body = (
            raw_code
            if first_non_empty.startswith((" ", "\t"))
            else "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
        )
        full_code = str(task.get("code_prompt") or "") + body
    try:
        compile(full_code, "<bcb_candidate>", "exec")
    except SyntaxError as se:
        return {
            "status": "SYNTAX_ERROR",
            "passed": False,
            "acceptable": False,
            "detail": f"SyntaxError: {se.msg} (line {se.lineno})",
        }

    future_lines: List[str] = []
    body_lines_clean: List[str] = []
    for ln in full_code.splitlines():
        if ln.lstrip().startswith("from __future__ import "):
            future_lines.append(ln.strip())
        else:
            body_lines_clean.append(ln)
    future_hdr = ("\n".join(dict.fromkeys(future_lines)) + "\n") if future_lines else ""
    hoisted_code = "\n".join(body_lines_clean)

    runner_src = (
        future_hdr
        + "import os, matplotlib\n"
        "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "matplotlib.use('Agg')\n"
        + hoisted_code
        + "\n\n"
        + str(task.get("test") or "")
        + "\n\nimport unittest\nif __name__ == '__main__':\n    unittest.main()\n"
    )
    rc, stdout, stderr, timed_out = run_confined_python_script(
        runner_src,
        timeout=float(timeout),
        mem_limit_mb=3072,
        tmp_prefix="bcb_eval_",
    )
    if timed_out:
        return {
            "status": "TIMEOUT",
            "passed": False,
            "acceptable": False,
            "detail": f"BigCodeBench test timed out after {timeout}s",
        }

    if rc == 0:
        return {
            "status": "PASSED",
            "passed": True,
            "acceptable": True,
            "detail": "Official BigCodeBench unittest passed",
        }
    err_lines = (stderr + "\n" + stdout).strip().splitlines()
    return {
        "status": "RUNTIME_ERROR",
        "passed": False,
        "acceptable": False,
        "detail": (err_lines[-1] if err_lines else f"Exit code {rc}")[:240],
    }


def _run_bcb_strata(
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
    model_id = f"bcb_strata_{spec.code.lower()}{rr_tag}_{resolved_llm}"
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
            fn_name, fn_params, fn_defaults, gamma0 = extract_bcb_lambda_signature(
                task.get("code_prompt", ""),
                entry_point=str(task.get("entry_point") or "task_func"),
                instruct_prompt=str(task.get("prompt") or ""),
            )
            ret_arity, ret_carriers = extract_bcb_return_spec(
                task.get("code_prompt", ""),
                instruct_prompt=str(task.get("prompt") or ""),
            )
            strata_prompt = task["prompt"]
            with ProcessResourceMonitor() as task_mon:
                res = pipe.run(
                    strata_prompt,
                    execute=False,
                    initial_env=gamma0 or None,
                    function_name=fn_name,
                    function_params=fn_params,
                    function_defaults=fn_defaults or None,
                    expected_return_arity=ret_arity,
                    expected_return_carriers=ret_carriers,
                    allow_external_open_world=True,
                )
                code = res.code or ""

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
                    ev = evaluate_bigcodebench_code(code, task, timeout=float(args.timeout))

                _core_raw = getattr(res, "core_candidate_code", None)
                if _core_raw is None or (str(_core_raw) == str(code)):
                    _core_passed = bool(ev["passed"])
                    _core_status = str(ev["status"])
                elif not str(_core_raw).strip():
                    _core_passed = False
                    _core_status = "CORE_REFUSED"
                else:
                    _core_ev = evaluate_bigcodebench_code(str(_core_raw), task, timeout=float(args.timeout))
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
                    f"[BCB:STRATA-{spec.code}{rr_disp}] [{idx:02d}/{len(tasks):02d}] "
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
    out_path = out_dir / f"results_bcb_strata_{spec.code}{rr_tag}_{safe_llm}{seed_tag}{tag_suffix}.json"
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
                "benchmark": "BigCodeBench_Instruct_v0.1.3",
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


def _run_bcb_gguf(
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
                print(f"[warn] BigCodeBench RAG embedder unavailable ({exc}); falling back to BM25.")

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
                    code = extract_code_clean(raw_reply)
                    ev = evaluate_bigcodebench_code(code, task, timeout=float(args.timeout))
                except Exception as exc:
                    ev = {"status": "LLM_ERROR", "passed": False, "acceptable": False, "detail": str(exc)}

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            records.append(
                {
                    "arm": context_mode,
                    "model_id": f"bcb_{resolved_llm}_{context_mode}",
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
                f"[BCB:{mode_tag}:{resolved_llm}] [{idx:02d}/{len(tasks):02d}] "
                f"{task['id']:<20} -> {ev['status']:<18} | {wall_ms:6.1f} ms",
                flush=True,
            )
    finally:
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_bcb_{args.arm}_{safe_llm}{seed_tag}{tag_suffix}.json"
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
                "benchmark": "BigCodeBench_Instruct_v0.1.3",
                "arm": context_mode,
                "model_id": f"bcb_{resolved_llm}_{context_mode}",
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
    ap = argparse.ArgumentParser(description="STRATA External Neutral Benchmark (BigCodeBench-Instruct)")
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
    ap.add_argument("--max-tasks", type=int, default=40)
    ap.add_argument("--max-fetch", type=int, default=300, help="Maximum BigCodeBench rows fetched/cached from HF")
    ap.add_argument(
        "--filter-mode",
        choices=["all", "in_domain", "basis_complete"],
        default="all",
        help="Dynamic domain filter: 'in_domain' requires ALL task libs in --modules-dir, 'basis_complete' also requires all canonical APIs in universe",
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
    ap.add_argument("--cache-dir", default="test_logs/bcb_cache")
    ap.add_argument("--out-dir", default="test_logs/icml_phase6/6.3_bigcodebench")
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
    tasks = load_bigcodebench_tasks(
        max_tasks=int(args.max_tasks),
        max_fetch=int(args.max_fetch),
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
    print(f"[BigCodeBench] Arm={args.arm} | Filter={args.filter_mode} | Tasks={len(tasks)}")

    hook = LlamaTelemetry()
    hook.install()

    if args.arm == "strata":
        _run_bcb_strata(args, tasks, hook, out_dir)
    else:
        _run_bcb_gguf(args, tasks, hook, out_dir)


if __name__ == "__main__":
    main()
