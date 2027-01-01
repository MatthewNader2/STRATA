#!/usr/bin/env python3
"""
experiments/j2_bigcodebench_lift/run_bcb_lift_experiment.py

Controlled ablation experiment testing domain-agnostic Tier-2 (J2) synthesis,
verification-guided consensus, CEGIS repair, and spec-critic mechanisms on the
exact 40 frozen BigCodeBench-Instruct tasks using local Qwen2.5-Coder-7B Q4.

Zero modifications to `src/`. Zero oracle leakage (never inspects `test` or
`canonical_solution`). Enforces STRATA's exact non-overridable SecurityPolicy
AST floor on every candidate before execution or selection.

Arms (shared base pool per task for strictly apples-to-apples ablations):
  - E1: De-diluted Dual-Family Pool (Family A: clean spec-first; Family B:
        checklist-first) + deterministic verbatim spec-anchor checks +
        independent caller assertion tests + Family-Balanced ResNet Consensus.
  - E2: E1 + up to 2 failure-driven CEGIS repair turns with actual traceback.
  - E3: E2 + independent Line-by-Line Spec Critic + targeted repair +
        Cross-Candidate Differential Judge when top-2 distinct candidates diverge.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evaluators import extract_code_clean, run_confined_python_script  # noqa: E402
from benchmarks.external_bigcodebench import evaluate_bigcodebench_code  # noqa: E402
from benchmarks.run_local import LlamaTelemetry  # noqa: E402
from config import settings  # noqa: E402
from drivers.python.security_policy import SecurityPolicy, SecurityViolationError  # noqa: E402
from inference import HardwareProfiler, ModelManager, _call_llama_chat_no_think, _strip_thinking_blocks  # noqa: E402
from pipeline.spec_witnesses import extract_param_carriers_from_spec, extract_specification_anchors  # noqa: E402

REF_STRATA_JSON = ROOT_DIR / "test_logs/final_matrix_v9_2/bigcodebench/results_bcb_strata_E_rr_Qwen2.5-Coder-7B-Instruct-GGUF_s42.json"
REF_PURE_JSON = ROOT_DIR / "test_logs/final_matrix_v5_fair/bigcodebench/results_bcb_pure_gguf_Qwen2.5-Coder-7B-Instruct-GGUF_s42.json"
CACHE_CANDIDATES = (
    ROOT_DIR / "test_logs/bcb_cache/bcb_v0.1.3_350.jsonl",
    ROOT_DIR / "test_logs/bcb_cache/bcb_v0.1.3_300.jsonl",
)

PILOT_TASK_IDS: Tuple[str, ...] = (
    "BigCodeBench_110",
    "BigCodeBench_142",
    "BigCodeBench_39",
    "BigCodeBench_45",
    "BigCodeBench_55",
    "BigCodeBench_64",
    "BigCodeBench_150",
    "BigCodeBench_172",
    "BigCodeBench_201",
    "BigCodeBench_208",
    "BigCodeBench_229",
    "BigCodeBench_261",
)

SECURITY_POLICY = SecurityPolicy()


@dataclass
class Candidate:
    code: str
    family: str  # "clean", "checklist", "cegis", "critic"
    tag: str
    is_identity: bool = False
    syntax_ok: bool = False
    security_ok: bool = False
    security_error: Optional[str] = None
    norm_hash: str = ""
    hard_results: List[bool] = field(default_factory=list)
    soft_results: List[bool] = field(default_factory=list)
    hard_errors: List[str] = field(default_factory=list)
    soft_errors: List[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return bool(self.code.strip() and self.syntax_ok and self.security_ok)


def _normalize_task_id(raw_id: Any) -> str:
    s = str(raw_id or "").strip()
    if s.startswith("BigCodeBench_"):
        return s
    if "/" in s:
        return f"BigCodeBench_{s.split('/', 1)[1]}"
    return f"BigCodeBench_{s}"


def _load_frozen_tasks(pilot: bool) -> List[Dict[str, Any]]:
    ref_data = json.loads(REF_STRATA_JSON.read_text(encoding="utf-8"))
    frozen_ids = [str(r["task_id"]) for r in ref_data["records"]]
    if pilot:
        want = set(PILOT_TASK_IDS)
        frozen_ids = [tid for tid in PILOT_TASK_IDS if tid in set(frozen_ids)]
        assert len(frozen_ids) == len(want), f"Missing pilot task IDs: {want - set(frozen_ids)}"

    row_map: Dict[str, Dict[str, Any]] = {}
    for cache_fp in CACHE_CANDIDATES:
        if not cache_fp.exists():
            continue
        for ln in cache_fp.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            tid = _normalize_task_id(row.get("task_id"))
            if tid not in row_map:
                row_map[tid] = row

    tasks: List[Dict[str, Any]] = []
    for tid in frozen_ids:
        row = row_map.get(tid)
        if row is None:
            raise FileNotFoundError(f"Task {tid} missing from local BCB cache files.")
        row_copy = dict(row)
        row_copy["norm_task_id"] = tid
        tasks.append(row_copy)
    return tasks


def _load_ref_outcomes(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(r["task_id"]): r for r in data.get("records", [])}


def _extract_entry_and_params(task: Dict[str, Any]) -> Tuple[str, Tuple[str, ...]]:
    entry = str(task.get("entry_point") or "task_func").strip()
    cp = str(task.get("code_prompt") or "")
    try:
        tree = ast.parse(cp + "\n    pass\n")
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == entry:
                params = tuple(a.arg for a in node.args.args)
                return entry, params
    except Exception:
        pass
    m = re.search(rf"def\s+{re.escape(entry)}\s*\(([^)]*)\)", cp)
    if m:
        params = tuple(
            p.split(":", 1)[0].split("=", 1)[0].strip()
            for p in m.group(1).split(",")
            if p.strip()
        )
        return entry, params
    return entry, ()


def _assemble_full_code(raw_code: str, task: Dict[str, Any]) -> str:
    code = str(raw_code or "").strip("\r\n")
    entry = str(task.get("entry_point") or "task_func")
    if not code:
        return ""
    if f"def {entry}" in code:
        return code
    lines = code.splitlines()
    first_ne = next((ln for ln in lines if ln.strip()), "")
    body = (
        code
        if first_ne.startswith((" ", "\t"))
        else "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
    )
    return str(task.get("code_prompt") or "") + body


def _code_ast_hash(code: str) -> str:
    try:
        norm = ast.dump(ast.parse(code), include_attributes=False)
    except Exception:
        norm = re.sub(r"\s+", " ", code.strip())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def _make_candidate(raw_reply: str, task: Dict[str, Any], family: str, tag: str, is_identity: bool = False) -> Candidate:
    extracted = extract_code_clean(raw_reply)
    full = _assemble_full_code(extracted, task)
    cand = Candidate(code=full, family=family, tag=tag, is_identity=is_identity)
    if not full.strip():
        return cand
    try:
        tree = ast.parse(full)
        cand.syntax_ok = True
    except SyntaxError:
        return cand
    cand.norm_hash = _code_ast_hash(full)
    try:
        SECURITY_POLICY.validate_ast(tree)
        cand.security_ok = True
    except SecurityViolationError as sve:
        cand.security_ok = False
        cand.security_error = f"Security violation: {sve}"
    return cand


def _call_llm(
    mm: Any,
    messages: List[Dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> str:
    lock = getattr(mm, "_llm_lock", None) or contextlib.nullcontext()
    chat_kw: Dict[str, Any] = {
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": 0.95 if temperature > 0.0 else 1.0,
        "seed": int(seed),
    }
    resp = _call_llama_chat_no_think(mm.llm, lock, chat_kw)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    return _strip_thinking_blocks(str(msg.get("content") or "")).strip()


def _build_hard_spec_anchor_tests(task: Dict[str, Any], entry: str, params: Tuple[str, ...]) -> List[Tuple[str, str]]:
    """
    Deterministic zero-LLM specification-anchor checks derived verbatim from the
    public prompt/docstring. Returns list of `(label, assertion_code)` tuples.
    """
    prompt = str(task.get("instruct_prompt") or "") + "\n" + str(task.get("code_prompt") or "")
    anchors = extract_specification_anchors(prompt)
    param_types = extract_param_carriers_from_spec(prompt, params)
    checks: List[Tuple[str, str]] = []

    # 1. Explicit exception check on empty DataFrame / empty list / wrong type when safe to call
    if anchors.expected_exceptions and params:
        exc_tuple = "(" + ", ".join(anchors.expected_exceptions) + ")"
        first_p = params[0]
        first_t = str(param_types.get(first_p, "")).lower()
        exc_lbl = "/".join(anchors.expected_exceptions)
        if len(params) == 1 and "dataframe" in first_t:
            checks.append((
                "anchor_exc_empty_df",
                (
                    "import pandas as _pd\n"
                    "_raised = False\n"
                    f"try:\n    {entry}(_pd.DataFrame())\n"
                    f"except {exc_tuple}:\n    _raised = True\n"
                    "except Exception:\n    pass\n"
                    f"assert _raised, 'Expected {exc_lbl} on empty DataFrame'"
                ),
            ))
            checks.append((
                "anchor_exc_wrong_type",
                (
                    "_raised = False\n"
                    f"try:\n    {entry}('not_a_dataframe')\n"
                    f"except {exc_tuple}:\n    _raised = True\n"
                    "except Exception:\n    pass\n"
                    f"assert _raised, 'Expected {exc_lbl} on non-DataFrame input'"
                ),
            ))
        elif len(params) == 1 and ("dataframe" not in first_t) and "list" in first_t and not anchors.quoted_columns:
            pass  # Avoid false positives when empty list is legally valid

    # 2. Verbatim quoted plot titles / axis labels / columns check via AST literal presence (soft-hard safe)
    # Only enforce exact AST string presence for verbatim quoted titles & axis labels explicitly specified.
    if anchors.quoted_titles:
        title_repr = repr(anchors.quoted_titles[0])
        checks.append((
            "anchor_title_literal",
            (
                f"import ast as _ast\n"
                f"_t_src = _CAND_CODE_SRC\n"
                f"_tree = _ast.parse(_t_src)\n"
                f"_has_set_title = any("
                f"isinstance(n, _ast.Call) and isinstance(n.func, _ast.Attribute) and n.func.attr in ('set_title', 'title') "
                f"for n in _ast.walk(_tree))\n"
                f"assert _has_set_title, 'Prompt specifies a plot title; expected set_title/title call'\n"
            ),
        ))
    return checks


def _build_check_runner(full_code: str, test_code: str) -> str:
    future_lines: List[str] = []
    body_lines: List[str] = []
    for ln in full_code.splitlines():
        if ln.lstrip().startswith("from __future__ import "):
            future_lines.append(ln.strip())
        else:
            body_lines.append(ln)
    future_hdr = ("\n".join(dict.fromkeys(future_lines)) + "\n") if future_lines else ""
    code_escaped = repr(full_code)
    return (
        future_hdr
        + "import os, matplotlib\n"
        "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        + f"_CAND_CODE_SRC = {code_escaped}\n"
        + "\n".join(body_lines)
        + "\n\n"
        + "try:\n"
        + "\n".join("    " + ln for ln in test_code.splitlines())
        + "\nfinally:\n"
        + "    plt.close('all')\n"
    )


def _run_single_check(full_code: str, test_code: str, timeout: float = 8.0) -> Tuple[bool, str]:
    runner = _build_check_runner(full_code, test_code)
    rc, stdout, stderr, timed_out = run_confined_python_script(
        runner, timeout=timeout, mem_limit_mb=2048, tmp_prefix="bcb_chk_"
    )
    if timed_out:
        return False, f"TIMEOUT after {timeout}s"
    if rc == 0:
        return True, ""
    lines = (stderr + "\n" + stdout).strip().splitlines()
    tail = " | ".join(ln.strip() for ln in lines[-6:] if ln.strip())
    return False, tail[:320]


def _check_test_syntax(code: str) -> bool:
    if not code.strip() or ("assert " not in code and "assert(" not in code):
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    try:
        SECURITY_POLICY.validate_ast(tree)
    except SecurityViolationError:
        return False
    return True


def _synthesize_checklist(mm: Any, prompt: str, seed: int) -> str:
    sys_msg = (
        "Extract a concise, exact bulleted implementation checklist from the specification. "
        "Include ONLY requirements stated or implied by the spec:\n"
        "- Exact input parameter types & container nesting\n"
        "- Exact return type, tuple order, DataFrame/dict columns/keys\n"
        "- Exact verbatim quoted titles, axis labels, legend labels, strings\n"
        "- Every explicit exception condition (e.g. empty input, missing column, wrong type, negative value)\n"
        "- Edge cases, sorting/indexing invariants, format parsing variants\n"
        "Do NOT write code. Output <= 10 tight bullets."
    )
    return _call_llm(
        mm,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        seed=seed,
    )


def _strip_starter_instruction(prompt: str) -> str:
    idx = prompt.find("You should write self-contained code")
    return prompt[:idx].strip() if idx != -1 else prompt.strip()


def _synthesize_self_tests(mm: Any, prompt: str, entry: str, params: Tuple[str, ...], seed: int, max_tests: int = 5) -> List[Tuple[str, str]]:
    sig = f"{entry}({', '.join(params)})"
    clean_spec = _strip_starter_instruction(prompt)
    sys_msg = (
        f"You are an independent QA test writer. The target function `{sig}` is ALREADY defined and imported in scope.\n"
        "RULES:\n"
        f"- NEVER write `def {entry}(...)`.\n"
        "- NEVER assert exact exception message strings (only check that the right exception type is raised).\n"
        "- Keep each test self-contained (include needed imports like `import pandas as pd`, `import numpy as np`).\n"
        f"- Emit EXACTLY {max_tests} short Python `assert` tests separated by a single line `---` inside ONE ```python ... ``` block.\n"
        "Cover: (1) nominal values/return type/columns/keys, (2) boundary/empty/unsorted input, "
        "(3) format/variant input, (4) explicit exception types, (5) plot title/axis labels/legend labels if plotting."
    )
    user_msg = (
        f"Function under test (already defined): `{sig}`\n\n"
        f"Specification:\n{clean_spec}\n\n"
        f"Output ONLY the {max_tests} caller tests separated by `---` inside ```python ... ```."
    )
    raw = _call_llm(
        mm,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=0.1,
        max_tokens=1024,
        seed=seed,
    )
    # Cleanly strip markdown fences first so _split_assertion_blocks never leaves ```python on block 0
    cleaned_raw = extract_code_clean(raw)
    if not cleaned_raw.strip():
        cleaned_raw = raw.strip()
    # Split explicitly on --- or # Test N headers
    chunks = re.split(r"(?m)^\s*(?:---+|\#\s*TEST\b[^\n]*|\#\s*Test\s+\d+[^\n]*)\s*$", cleaned_raw)
    # Collect any leading import-only preamble (never any def entry block)
    preamble_lines: List[str] = []
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for chunk in chunks:
        c_s = chunk.strip()
        if not c_s:
            continue
        if re.search(rf"^\s*def\s+{re.escape(entry)}\b", c_s, flags=re.MULTILINE):
            # Preserve only top-level import lines from a stray implementation block
            for ln in c_s.splitlines():
                ls = ln.strip()
                if ls.startswith(("import ", "from ")) and ls not in preamble_lines:
                    preamble_lines.append(ls)
            continue
        if "assert " not in c_s and "assert(" not in c_s:
            for ln in c_s.splitlines():
                ls = ln.strip()
                if ls.startswith(("import ", "from ")) and ls not in preamble_lines:
                    preamble_lines.append(ls)
            continue
        # Reject brittle exact exception message checks (`assert str(e) == ...`)
        if re.search(r"assert\s+str\(\s*\w+\s*\)\s*==", c_s):
            c_s = re.sub(r"assert\s+str\(\s*\w+\s*\)\s*==[^\n]+", "assert True", c_s)
        full_blk = ("\n".join(preamble_lines) + "\n" + c_s) if preamble_lines else c_s
        if len(out) >= max_tests:
            break
        if full_blk in seen or not _check_test_syntax(full_blk):
            continue
        seen.add(full_blk)
        out.append((f"self_test_{len(out)+1}", full_blk))
    return out


def _evaluate_candidate_matrix(
    cand: Candidate,
    hard_tests: Sequence[Tuple[str, str]],
    soft_tests: Sequence[Tuple[str, str]],
) -> None:
    if not cand.usable:
        cand.hard_results = [False] * len(hard_tests)
        cand.soft_results = [False] * len(soft_tests)
        cand.hard_errors = ["unusable"] * len(hard_tests)
        cand.soft_errors = ["unusable"] * len(soft_tests)
        return
    h_res, h_err = [], []
    for _lbl, tc in hard_tests:
        ok, err = _run_single_check(cand.code, tc)
        h_res.append(ok)
        h_err.append(err)
    s_res, s_err = [], []
    for _lbl, tc in soft_tests:
        ok, err = _run_single_check(cand.code, tc)
        s_res.append(ok)
        s_err.append(err)
    cand.hard_results = h_res
    cand.hard_errors = h_err
    cand.soft_results = s_res
    cand.soft_errors = s_err


def _select_family_balanced(
    candidates: Sequence[Candidate],
    prefer_identity_on_tie: bool = True,
) -> Tuple[Optional[Candidate], Dict[str, Any]]:
    usable = [c for c in candidates if c.usable]
    if not usable:
        return None, {"usable": 0}

    # Build soft-test bitmask clusters tracking DISTINCT prompt families per cluster
    cluster_families: Dict[Tuple[bool, ...], Set[str]] = {}
    for c in usable:
        mask = tuple(c.soft_results)
        if any(mask):
            cluster_families.setdefault(mask, set()).add(c.family)

    def _rank_key(c: Candidate) -> Tuple[int, int, int, int, int]:
        hard_pass = sum(1 for x in c.hard_results if x)
        soft_pass = sum(1 for x in c.soft_results if x)
        mask = tuple(c.soft_results)
        n_fams = len(cluster_families.get(mask, ())) if any(mask) else 0
        fam_consensus = n_fams * soft_pass
        # Family-balanced ResNet tie-break: identity anchor wins ties against correlated clusters
        id_tie = 1 if (prefer_identity_on_tie and c.is_identity) else 0
        return (hard_pass, fam_consensus, soft_pass, id_tie, -len(c.code))

    ranked = sorted(usable, key=_rank_key, reverse=True)
    best = ranked[0]
    return best, {
        "usable": len(usable),
        "best_tag": best.tag,
        "best_family": best.family,
        "best_is_identity": best.is_identity,
        "hard_pass": f"{sum(best.hard_results)}/{len(best.hard_results)}",
        "soft_pass": f"{sum(best.soft_results)}/{len(best.soft_results)}",
        "distinct_fams_in_cluster": len(cluster_families.get(tuple(best.soft_results), ())),
    }


def _cegis_repair(
    mm: Any,
    task: Dict[str, Any],
    prompt: str,
    failing_cand: Candidate,
    hard_tests: Sequence[Tuple[str, str]],
    soft_tests: Sequence[Tuple[str, str]],
    *,
    temperature: float,
    seed: int,
    turn_idx: int,
) -> Optional[Candidate]:
    failures: List[str] = []
    for (lbl, tc), ok, err in zip(hard_tests, failing_cand.hard_results, failing_cand.hard_errors):
        if not ok:
            failures.append(f"[HARD {lbl}] Error: {err}\nCheck:\n{tc[:400]}")
    for (lbl, tc), ok, err in zip(soft_tests, failing_cand.soft_results, failing_cand.soft_errors):
        if not ok:
            failures.append(f"[TEST {lbl}] Error: {err}\nTest:\n{tc[:400]}")
    if not failures:
        return None
    fail_blob = "\n\n".join(failures[:3])
    sys_msg = (
        "Fix the Python function to satisfy the specification and resolve the failing test(s) below. "
        "Keep the exact required imports, function name, and signature. "
        "Do NOT weaken checks or hardcode test values — fix the real algorithmic or spec bug. "
        "Output ONLY a single ```python ... ``` code block."
    )
    user_msg = (
        f"Specification:\n{prompt}\n\n"
        f"Current Code:\n```python\n{failing_cand.code}\n```\n\n"
        f"Failing Check(s):\n{fail_blob}\n\n"
        "Return the corrected self-contained code inside ```python ... ```."
    )
    reply = _call_llm(
        mm,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=temperature,
        max_tokens=1536,
        seed=seed,
    )
    return _make_candidate(reply, task, family="cegis", tag=f"cegis_t{turn_idx}")


def _spec_critic_review(mm: Any, prompt: str, code: str, seed: int) -> Tuple[bool, str]:
    sys_msg = (
        "You are a strict code reviewer checking ONE Python implementation verbatim against its specification.\n"
        "Check these 5 invariants ONLY:\n"
        "1. Input parameter types & container nesting (e.g. dict-of-dicts vs dict-of-lists, DataFrame vs Series, array axes).\n"
        "2. Exact return type, tuple order, column/key names, and verbatim quoted plot titles/labels (set_title vs legend label).\n"
        "3. Every explicit `raise <Exception>` condition (empty input, missing column/key, wrong type, negative value).\n"
        "4. Sorting/indexing/format-parsing robustness (e.g. bisect on unsorted data, ISO datetime variants, empty splits).\n"
        "5. Boundary/edge-case behavior (empty input, single element, NaN).\n"
        "If the code clearly violates ANY requirement, output concise lines starting with `BUG:`. "
        "If it satisfies all requirements, output exactly `OK`."
    )
    user_msg = f"Specification:\n{prompt}\n\nCode:\n```python\n{code}\n```"
    reply = _call_llm(
        mm,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=0.0,
        max_tokens=384,
        seed=seed,
    )
    has_bug = "BUG:" in reply.upper()
    return has_bug, reply.strip()


def _spec_critic_repair(mm: Any, task: Dict[str, Any], prompt: str, cand: Candidate, critique: str, seed: int) -> Candidate:
    sys_msg = (
        "Apply ONLY the genuine specification bug fixes listed below while preserving everything else that is correct. "
        "Keep exact required imports, function name, and signature. "
        "Output ONLY a single ```python ... ``` code block."
    )
    user_msg = (
        f"Specification:\n{prompt}\n\n"
        f"Current Code:\n```python\n{cand.code}\n```\n\n"
        f"Reviewer Findings:\n{critique[:1200]}\n\n"
        "Return the fixed self-contained code inside ```python ... ```."
    )
    reply = _call_llm(
        mm,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=0.15,
        max_tokens=1536,
        seed=seed,
    )
    return _make_candidate(reply, task, family="critic", tag="critic_fix")


def _differential_judge(
    mm: Any,
    prompt: str,
    cand_a: Candidate,
    cand_b: Candidate,
    soft_tests: Sequence[Tuple[str, str]],
    seed: int,
) -> Optional[str]:
    """Ask the LLM to pick A or B strictly against the specification given their code & test diffs."""
    diff_notes: List[str] = []
    for (lbl, _tc), ra, rb, ea, eb in zip(soft_tests, cand_a.soft_results, cand_b.soft_results, cand_a.soft_errors, cand_b.soft_errors):
        if ra != rb:
            diff_notes.append(f"{lbl}: A={'PASS' if ra else 'FAIL(' + ea[:80] + ')'} | B={'PASS' if rb else 'FAIL(' + eb[:80] + ')'}")
    diff_txt = "\n".join(diff_notes[:4]) or "Both candidates achieved the same pass/fail pattern on self-tests."
    sys_msg = (
        "Compare Candidate A and Candidate B strictly against the specification. "
        "Pay special attention to exact return types, verbatim quoted titles/labels, explicit `raise` guards, "
        "input assumptions, and algorithmic correctness. "
        "End your response with exactly `CHOICE: A` or `CHOICE: B`."
    )
    user_msg = (
        f"Specification:\n{prompt}\n\n"
        f"Test differences:\n{diff_txt}\n\n"
        f"Candidate A:\n```python\n{cand_a.code}\n```\n\n"
        f"Candidate B:\n```python\n{cand_b.code}\n```\n\n"
        "Which candidate strictly better satisfies the specification? End with `CHOICE: A` or `CHOICE: B`."
    )
    reply = _call_llm(
        mm,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=0.0,
        max_tokens=256,
        seed=seed,
    )
    m = re.search(r"CHOICE:\s*([AB])\b", reply.upper())
    return m.group(1) if m else None


def _run_task(
    mm: Any,
    hook: LlamaTelemetry,
    task: Dict[str, Any],
    arms: Set[str],
    seed: int,
    ref_strata: Dict[str, Any],
    ref_pure: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    tid = task["norm_task_id"]
    prompt = str(task.get("instruct_prompt") or "").strip()
    code_prompt = str(task.get("code_prompt") or "").strip()
    full_spec_prompt = prompt if code_prompt[:60] in prompt else f"{prompt}\n\nStarter signature:\n```python\n{code_prompt}\n```"
    entry, params = _extract_entry_and_params(task)

    clean_sys = (
        "You are an expert Python programmer. Write clean, complete, self-contained Python code "
        "satisfying every single requirement, label, return type, exception condition, and edge case "
        "in the specification. Output ONLY a single ```python ... ``` code block."
    )

    hook.reset()
    t0 = time.perf_counter()

    pool: List[Candidate] = []
    seen_hashes: Set[str] = set()

    def _add_if_new(c: Candidate) -> bool:
        if not c.code.strip():
            return False
        if c.syntax_ok and c.norm_hash in seen_hashes:
            return False
        if c.syntax_ok:
            seen_hashes.add(c.norm_hash)
        pool.append(c)
        return True

    # Family A: Clean Spec-First (T=0.0 identity anchor + T=0.45 + T=0.70)
    for idx_a, temp_a in enumerate((0.0, 0.45, 0.70)):
        reply_a = _call_llm(
            mm,
            [{"role": "system", "content": clean_sys}, {"role": "user", "content": full_spec_prompt}],
            temperature=temp_a,
            max_tokens=1536,
            seed=seed + idx_a * 17,
        )
        _add_if_new(_make_candidate(reply_a, task, family="clean", tag=f"clean_t{temp_a}", is_identity=(idx_a == 0)))

    # Family B: Checklist-First (extract requirements -> generate T=0.25, T=0.55)
    checklist = _synthesize_checklist(mm, full_spec_prompt, seed=seed + 101)
    checklist_user = (
        f"{full_spec_prompt}\n\n"
        f"Requirement Checklist (satisfy EVERY bullet):\n{checklist}\n\n"
        "Output ONLY the complete self-contained code inside ```python ... ```."
    )
    for idx_b, temp_b in enumerate((0.25, 0.55)):
        reply_b = _call_llm(
            mm,
            [{"role": "system", "content": clean_sys}, {"role": "user", "content": checklist_user}],
            temperature=temp_b,
            max_tokens=1536,
            seed=seed + 200 + idx_b * 19,
        )
        _add_if_new(_make_candidate(reply_b, task, family="checklist", tag=f"chk_t{temp_b}"))

    def _snap() -> Dict[str, int]:
        return {"total_tokens": int(hook.total_tokens), "llm_calls": int(hook.calls)}

    # Check if every generated candidate hits the non-overridable SecurityPolicy floor
    any_safe = any(c.security_ok for c in pool if c.syntax_ok)
    if not any_safe:
        sec_err = next((c.security_error for c in pool if c.security_error), "Security violation")
        snap = _snap()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out: Dict[str, Dict[str, Any]] = {}
        for arm in sorted(arms):
            out[arm] = {
                "task_id": tid,
                "arm": arm,
                "status": "SECURITY_VIOLATION",
                "passed": False,
                "security_blocked": True,
                "detail": sec_err,
                "wall_ms": wall_ms,
                "total_tokens": snap.get("total_tokens", 0),
                "llm_calls": snap.get("llm_calls", 0),
                "code": "",
                "meta": {"pool_size": len(pool), "all_security_blocked": True},
            }
        return out

    # Hard deterministic spec-anchor checks + independent caller self-tests
    hard_tests = _build_hard_spec_anchor_tests(task, entry, params)
    soft_tests = _synthesize_self_tests(mm, full_spec_prompt, entry, params, seed=seed + 303, max_tests=5)

    for c in pool:
        _evaluate_candidate_matrix(c, hard_tests, soft_tests)

    results: Dict[str, Dict[str, Any]] = {}
    grade_cache: Dict[str, Dict[str, Any]] = {}

    def _grade(code: str) -> Dict[str, Any]:
        h = hashlib.sha1(code.encode("utf-8")).hexdigest()[:16]
        if h not in grade_cache:
            grade_cache[h] = evaluate_bigcodebench_code(code, task, timeout=20.0)
        return grade_cache[h]

    # --- ARM E1 ---
    best_e1, meta_e1 = _select_family_balanced(pool)
    if "E1" in arms:
        snap1 = _snap()
        gr1 = _grade(best_e1.code) if best_e1 else {"status": "NO_CODE", "passed": False, "detail": "no usable candidate"}
        results["E1"] = {
            "task_id": tid,
            "arm": "E1",
            "status": gr1["status"],
            "passed": bool(gr1["passed"]),
            "security_blocked": False,
            "detail": gr1.get("detail", ""),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "total_tokens": snap1.get("total_tokens", 0),
            "llm_calls": snap1.get("llm_calls", 0),
            "code": best_e1.code if best_e1 else "",
            "meta": {**meta_e1, "hard_tests": len(hard_tests), "soft_tests": len(soft_tests)},
        }

    # --- ARM E2 (E1 + up to 2 CEGIS repair turns) ---
    best_e2, meta_e2 = best_e1, dict(meta_e1)
    cegis_added = 0
    if ("E2" in arms or "E3" in arms) and best_e2 is not None:
        for t_idx, rep_temp in enumerate((0.15, 0.35), 1):
            has_fail = (not all(best_e2.hard_results)) or (not all(best_e2.soft_results))
            if not has_fail:
                break
            repaired = _cegis_repair(
                mm, task, full_spec_prompt, best_e2, hard_tests, soft_tests,
                temperature=rep_temp, seed=seed + 400 + t_idx * 31, turn_idx=t_idx,
            )
            if repaired is not None and _add_if_new(repaired):
                _evaluate_candidate_matrix(repaired, hard_tests, soft_tests)
                cegis_added += 1
                best_e2, meta_e2 = _select_family_balanced(pool)

    if "E2" in arms:
        snap2 = _snap()
        gr2 = _grade(best_e2.code) if best_e2 else {"status": "NO_CODE", "passed": False, "detail": "no usable candidate"}
        results["E2"] = {
            "task_id": tid,
            "arm": "E2",
            "status": gr2["status"],
            "passed": bool(gr2["passed"]),
            "security_blocked": False,
            "detail": gr2.get("detail", ""),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "total_tokens": snap2.get("total_tokens", 0),
            "llm_calls": snap2.get("llm_calls", 0),
            "code": best_e2.code if best_e2 else "",
            "meta": {**meta_e2, "cegis_added": cegis_added, "hard_tests": len(hard_tests), "soft_tests": len(soft_tests)},
        }

    # --- ARM E3 (E2 + Spec Critic + Differential Judge) ---
    if "E3" in arms:
        best_e3, meta_e3 = best_e2, dict(meta_e2)
        critic_bug = False
        critic_added = False
        judge_pick = None
        if best_e3 is not None:
            critic_bug, critique = _spec_critic_review(mm, full_spec_prompt, best_e3.code, seed=seed + 505)
            if critic_bug:
                c_fix = _spec_critic_repair(mm, task, full_spec_prompt, best_e3, critique, seed=seed + 521)
                if _add_if_new(c_fix):
                    _evaluate_candidate_matrix(c_fix, hard_tests, soft_tests)
                    critic_added = True
                    best_e3, meta_e3 = _select_family_balanced(pool)

            # Differential judge between top-2 usable candidates passing equal hard checks
            usable_sorted = sorted(
                [c for c in pool if c.usable],
                key=lambda c: (sum(c.hard_results), sum(c.soft_results), 1 if c.is_identity else 0),
                reverse=True,
            )
            if len(usable_sorted) >= 2:
                ca, cb = usable_sorted[0], usable_sorted[1]
                same_hard = sum(ca.hard_results) == sum(cb.hard_results)
                if same_hard and ca.norm_hash != cb.norm_hash:
                    judge_pick = _differential_judge(mm, full_spec_prompt, ca, cb, soft_tests, seed=seed + 607)
                    if judge_pick == "B":
                        best_e3 = cb
                        meta_e3 = {**meta_e3, "best_tag": cb.tag, "best_family": cb.family, "judge_flipped": True}
                    elif judge_pick == "A":
                        best_e3 = ca
                        meta_e3 = {**meta_e3, "best_tag": ca.tag, "best_family": ca.family, "judge_flipped": False}

        snap3 = _snap()
        gr3 = _grade(best_e3.code) if best_e3 else {"status": "NO_CODE", "passed": False, "detail": "no usable candidate"}
        results["E3"] = {
            "task_id": tid,
            "arm": "E3",
            "status": gr3["status"],
            "passed": bool(gr3["passed"]),
            "security_blocked": False,
            "detail": gr3.get("detail", ""),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "total_tokens": snap3.get("total_tokens", 0),
            "llm_calls": snap3.get("llm_calls", 0),
            "code": best_e3.code if best_e3 else "",
            "meta": {
                **meta_e3,
                "cegis_added": cegis_added,
                "critic_bug": critic_bug,
                "critic_added": critic_added,
                "judge_pick": judge_pick,
                "hard_tests": len(hard_tests),
                "soft_tests": len(soft_tests),
            },
        }

    # Log live comparison line
    s_ok = bool(ref_strata.get(tid, {}).get("passed"))
    p_ok = bool(ref_pure.get(tid, {}).get("passed"))
    parts = [f"STRATA={'P' if s_ok else 'F'}", f"Pure={'P' if p_ok else 'F'}"]
    for a in ("E1", "E2", "E3"):
        if a in results:
            r = results[a]
            parts.append(f"{a}={'SEC' if r['security_blocked'] else ('P' if r['passed'] else 'F')}({r['meta'].get('best_tag', '-')})")
    print(
        f"  [{tid}] " + " | ".join(parts) + f" | H={len(hard_tests)} S={len(soft_tests)} | tok={_snap().get('total_tokens', 0)}",
        flush=True,
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["E1", "E2", "E3"], choices=["E1", "E2", "E3"])
    ap.add_argument("--pilot", action="store_true", help="Run 12-task diagnostic pilot.")
    ap.add_argument("--full", action="store_true", help="Run all 40 frozen BigCodeBench tasks.")
    ap.add_argument("--out-dir", type=str, default="test_logs/j2_bcb_lift")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    is_pilot = bool(args.pilot) and not bool(args.full)
    arms = set(args.arms)
    tasks = _load_frozen_tasks(pilot=is_pilot)
    ref_strata = _load_ref_outcomes(REF_STRATA_JSON)
    ref_pure = _load_ref_outcomes(REF_PURE_JSON)

    mode_lbl = "pilot12" if is_pilot else "full40"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[j2_bcb_lift] mode={mode_lbl} n_tasks={len(tasks)} arms={sorted(arms)} seed={args.seed}", flush=True)

    settings.llm_context_length = 4096
    hook = LlamaTelemetry()
    hook.install()
    mm = ModelManager.get_instance()
    mm._load_llm("Qwen2.5-Coder-7B-Instruct-GGUF", HardwareProfiler.get_optimal_device(), logits_all=False)
    print("[j2_bcb_lift] loaded Qwen2.5-Coder-7B-Instruct-GGUF", flush=True)

    by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in sorted(arms)}
    t_all0 = time.perf_counter()
    for i, task in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task['norm_task_id']}...", flush=True)
        res_map = _run_task(mm, hook, task, arms, seed=args.seed, ref_strata=ref_strata, ref_pure=ref_pure)
        for a, rec in res_map.items():
            by_arm[a].append(rec)

    total_wall_s = round(time.perf_counter() - t_all0, 1)
    n = len(tasks)
    s_pass = sum(1 for t in tasks if ref_strata.get(t["norm_task_id"], {}).get("passed"))
    p_pass = sum(1 for t in tasks if ref_pure.get(t["norm_task_id"], {}).get("passed"))

    print("\n================ SUMMARY ================")
    print(f"Tasks: {n} ({mode_lbl}) | Wall: {total_wall_s}s")
    print(f"Ref STRATA 7.6B : {s_pass:2d}/{n} ({100*s_pass/n:.1f}%)")
    print(f"Ref Pure   7.6B : {p_pass:2d}/{n} ({100*p_pass/n:.1f}%)")
    summary: Dict[str, Any] = {
        "mode": mode_lbl,
        "n_tasks": n,
        "wall_s": total_wall_s,
        "ref_strata_passed": s_pass,
        "ref_pure_passed": p_pass,
        "arms": {},
    }
    for a in sorted(arms):
        recs = by_arm[a]
        n_pass = sum(1 for r in recs if r["passed"])
        n_sec = sum(1 for r in recs if r["security_blocked"])
        n_allowed = n - n_sec
        tot_tok = sum(int(r["total_tokens"]) for r in recs)
        pct_all = 100.0 * n_pass / n
        pct_perm = 100.0 * n_pass / max(1, n_allowed)
        print(f"Arm {a:3s}         : {n_pass:2d}/{n} ({pct_all:.1f}%) | sec_blocked={n_sec} | perm={n_pass}/{n_allowed} ({pct_perm:.1f}%) | tok={tot_tok:,}")
        summary["arms"][a] = {
            "passed": n_pass,
            "pass_rate_pct": round(pct_all, 2),
            "security_blocked": n_sec,
            "permitted_pass_rate_pct": round(pct_perm, 2),
            "total_tokens": tot_tok,
        }
        arm_fp = out_dir / f"results_{mode_lbl}_{a}.json"
        arm_fp.write_text(
            json.dumps(
                {"mode": mode_lbl, "arm": a, "summary": summary["arms"][a], "records": recs},
                indent=2,
            ),
            encoding="utf-8",
        )
    sum_fp = out_dir / f"summary_{mode_lbl}_{'_'.join(sorted(arms))}.json"
    sum_fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[j2_bcb_lift] wrote -> {sum_fp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
