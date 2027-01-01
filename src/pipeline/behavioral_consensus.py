"""
src/pipeline/behavioral_consensus.py — Prompt I/O extraction & CodeT dual-execution consensus.

Language-agnostic verification-guided selection over Best-of-K candidates:
  1. `extract_prompt_io_expectations`: extracts explicit `>>> expr` / expected-output
     doctest pairs using pure structural syntax rules (zero domain/English word lists).
  2. `synthesize_independent_self_tests`: asks the model for M compact, syntax-validated assertion
     snippets derived from the public prompt/signature via the active `LanguageDriver`.
  3. `DualExecutionConsensusSelector`: evaluates the K x M execution pass matrix, clusters
     candidates by identical pass bitmask, and ranks via CodeT score
     (`len(cluster) * passed_tests_count`) while strictly preserving the ResNet Dominance
     Invariant (`syntax_ok`, `security_ok`, `imports_ok`, `witness_pass`, `edge_witness_pass`).
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .residual_selector import ResidualCandidate, VerifiedResidualSelector
except (ImportError, ValueError):
    from pipeline.residual_selector import ResidualCandidate, VerifiedResidualSelector


@dataclass(frozen=True)
class ConsensusSelectionResult:
    """Result of CodeT dual-execution consensus ranking over K candidates and M tests."""

    selected: Optional[ResidualCandidate]
    tests_count: int = 0
    tests_passed: int = 0
    cluster_size: int = 1
    consensus_score: int = 0
    pass_matrix: Tuple[Tuple[bool, ...], ...] = ()
    cluster_sizes_by_idx: Tuple[int, ...] = ()
    diagnostics: Tuple[str, ...] = field(default_factory=tuple)


def extract_prompt_io_expectations(prompt: str) -> List[Dict[str, str]]:
    """
    Extract explicit doctest (`>>> expr` / next-line expected output) pairs from `prompt`.
    Pure structural parsing — zero English keyword lists or library hardcodes.
    """
    lines = str(prompt or "").splitlines()
    out: List[Dict[str, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith(">>> "):
            expr = stripped[4:].strip()
            j = i + 1
            while j < n and lines[j].strip().startswith("... "):
                expr += "\n" + lines[j].strip()[4:]
                j += 1
            if j < n:
                exp_line = lines[j].strip()
                if exp_line and not exp_line.startswith(">>> ") and not exp_line.startswith("```"):
                    out.append({"expr": expr, "expected": exp_line})
                    i = j + 1
                    continue
            i = j
            continue
        i += 1
    return out


def _extract_all_fenced_blocks(raw_text: str) -> List[str]:
    """Extract all triple-backtick fenced code blocks from `raw_text` in order."""
    blocks: List[str] = []
    pos = 0
    s = str(raw_text or "")
    n = len(s)
    while pos < n:
        start = s.find("```", pos)
        if start == -1:
            break
        nl = s.find("\n", start + 3)
        if nl == -1:
            break
        end = s.find("```", nl + 1)
        if end == -1:
            content = s[nl + 1 :].strip()
            if content:
                blocks.append(content)
            break
        content = s[nl + 1 : end].strip()
        if content:
            blocks.append(content)
        pos = end + 3
    return blocks


def _split_assertion_blocks(raw_text: str, driver: Any = None) -> List[str]:
    """
    Extract individual self-contained assertion test blocks separated by explicit delimiters
    (`---`, `# TEST`, `// TEST`) when present, otherwise by blank lines when multiple blocks
    each contain `assert`. Handles multiple triple-backtick fenced blocks and prepends leading
    setup/import-only block(s) to every assertion block.
    """
    extracted = ""
    raw_s = str(raw_text or "")
    if raw_s.count("```") >= 4:
        fenced = _extract_all_fenced_blocks(raw_s)
        if len(fenced) >= 2:
            extracted = "\n---\n".join(fenced)
    if not extracted and driver is not None and hasattr(driver, "extract_code_block"):
        extracted = str(driver.extract_code_block(raw_s) or "").strip()
    if not extracted:
        extracted = raw_s.strip()
    if not extracted:
        return []
    lines = extracted.splitlines()
    delims = ("---", "# TEST", "// TEST")
    has_explicit_delim = any(ln.strip() in delims for ln in lines)

    raw_blocks: List[str] = []
    cur: List[str] = []
    if has_explicit_delim:
        for ln in lines:
            if ln.strip() in delims:
                blk = "\n".join(cur).strip()
                if blk:
                    raw_blocks.append(blk)
                cur = []
                continue
            cur.append(ln)
        blk = "\n".join(cur).strip()
        if blk:
            raw_blocks.append(blk)
    else:
        para_blocks: List[str] = []
        for ln in lines:
            if not ln.strip():
                if cur:
                    blk = "\n".join(cur).strip()
                    if blk:
                        para_blocks.append(blk)
                    cur = []
                continue
            cur.append(ln)
        if cur:
            blk = "\n".join(cur).strip()
            if blk:
                para_blocks.append(blk)
        assert_para_count = sum(1 for b in para_blocks if "assert " in b or "assert(" in b)
        if assert_para_count >= 2:
            raw_blocks = para_blocks
        else:
            raw_blocks = [extracted]

    def _has_assert(blk: str) -> bool:
        return "assert " in blk or "assert(" in blk

    setup_parts: List[str] = []
    assert_blocks: List[str] = []
    seen_assert = False
    for blk in raw_blocks:
        if _has_assert(blk):
            seen_assert = True
            assert_blocks.append(blk)
        elif not seen_assert:
            setup_parts.append(blk)
    if setup_parts and assert_blocks:
        prefix = "\n\n".join(setup_parts).strip()
        return [f"{prefix}\n\n{blk}" for blk in assert_blocks]
    return raw_blocks


def synthesize_independent_self_tests(
    prompt: str,
    *,
    generate_fn: Optional[Callable[..., str]],
    function_name: Optional[str] = None,
    function_params: Sequence[str] = (),
    target_var: Optional[str] = None,
    initial_env_hint: Optional[str] = None,
    num_tests: int = 3,
    driver: Any = None,
) -> List[Tuple[str, str]]:
    """
    Synthesize up to `num_tests` independent executable `(setup, assertion)` checks from
    the public prompt specification. First extracts deterministic doctest assertions, then
    fills remaining budget via LLM-generated behavioral/edge-case tests. Invalid or
    unparsable snippets are silently discarded.
    """
    cap = max(0, int(num_tests))
    if cap == 0:
        return []
    valid_tests: List[Tuple[str, str]] = []
    seen_assertions: set[str] = set()

    # 1. Deterministic prompt-mined doctests (zero LLM tokens)
    for dt in extract_prompt_io_expectations(prompt):
        if len(valid_tests) >= cap:
            break
        expr_s = str(dt.get("expr") or "").strip()
        exp_s = str(dt.get("expected") or "").strip()
        if not expr_s or not exp_s:
            continue
        blk = f"assert ({expr_s}) == ({exp_s})"
        if driver is not None and hasattr(driver, "check_syntax"):
            try:
                ok_s, _err_s = driver.check_syntax(blk)
                if not ok_s:
                    continue
            except Exception:
                continue
        if blk not in seen_assertions:
            seen_assertions.add(blk)
            valid_tests.append(("", blk))

    remaining = cap - len(valid_tests)
    if remaining <= 0 or generate_fn is None:
        return valid_tests

    fence = getattr(driver, "primary_fence", "```") if driver is not None else "```"
    lang_name = getattr(driver, "name", "target") if driver is not None else "target"
    sig_hint = ""
    if function_name:
        sig_hint = f"Target callable: {function_name}({', '.join(str(p) for p in function_params)})\n"
    elif target_var:
        sig_hint = f"Target output variable: {target_var}\n"
    if initial_env_hint and str(initial_env_hint).strip():
        sig_hint += f"Pre-bound variables in scope: {str(initial_env_hint).strip()}\n"

    sys_msg = (
        f"You are an independent QA test caller. The target callable/variable is ALREADY defined and loaded in scope — "
        f"DO NOT define, rewrite, or implement the target function or solution code.\n"
        f"Write ONLY {remaining} short, independent {lang_name} caller test snippets that invoke the already-defined "
        f"target and verify its behavior using plain `assert` statements (return types, shapes, expected values, "
        f"and error conditions from the specification; no test-runner classes).\n"
        f"Each test block MUST be self-contained (include any needed imports inside each block).\n"
        f"{sig_hint}"
        f"Put all {remaining} snippets inside ONE {fence} ... ``` block separated by a single line `---`."
    )
    user_msg = (
        "Specification of the ALREADY-DEFINED target (do NOT implement or redefine it; "
        "write ONLY caller assertion tests):\n\n"
        f"{str(prompt or '').strip()}\n\n"
        f"Emit ONLY {remaining} short caller test snippets (setup + call + `assert` statements) "
        "separated by `---`. Do NOT define the target function."
    )
    gen_kw: Dict[str, Any] = {}
    try:
        sig_g = inspect.signature(generate_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_g.parameters.values())
        if "disable_thinking" in sig_g.parameters or has_varkw:
            gen_kw["disable_thinking"] = True
        if "max_tokens" in sig_g.parameters or has_varkw:
            gen_kw["max_tokens"] = 1024
    except (TypeError, ValueError):
        pass
    try:
        raw = generate_fn(user_msg, None, sys_msg, **gen_kw)
    except Exception:
        return valid_tests

    raw_blocks = _split_assertion_blocks(str(raw or ""), driver=driver)
    for blk in raw_blocks:
        if len(valid_tests) >= cap:
            break
        if driver is not None and hasattr(driver, "check_syntax"):
            try:
                ok_s, _err_s = driver.check_syntax(blk)
                if not ok_s:
                    continue
            except Exception:
                continue
        if "assert " not in blk and "assert(" not in blk:
            continue
        if blk not in seen_assertions:
            seen_assertions.add(blk)
            valid_tests.append(("", blk))
    return valid_tests


def synthesize_differential_self_tests(
    prompt: str,
    code_a: str,
    code_b: str,
    *,
    generate_fn: Optional[Callable[..., str]],
    function_name: Optional[str] = None,
    function_params: Sequence[str] = (),
    target_var: Optional[str] = None,
    initial_env_hint: Optional[str] = None,
    num_tests: int = 2,
    driver: Any = None,
) -> List[Tuple[str, str]]:
    """
    Synthesize up to `num_tests` discriminating assertion tests targeting concrete
    behavioral differences between Candidate A (`code_a`) and Candidate B (`code_b`).
    """
    cap = max(0, int(num_tests))
    if generate_fn is None or cap == 0 or not code_a.strip() or not code_b.strip() or code_a.strip() == code_b.strip():
        return []

    lines_a = [ln for ln in code_a.splitlines() if ln.strip()]
    lines_b = [ln for ln in code_b.splitlines() if ln.strip()]
    set_a = set(lines_a)
    set_b = set(lines_b)
    diff_a = [ln for ln in lines_a if ln not in set_b][:25]
    diff_b = [ln for ln in lines_b if ln not in set_a][:25]
    if not diff_a and not diff_b:
        return []

    fence = getattr(driver, "primary_fence", "```") if driver is not None else "```"
    lang_name = getattr(driver, "name", "target") if driver is not None else "target"
    sig_hint = ""
    if function_name:
        sig_hint = f"Target callable: {function_name}({', '.join(str(p) for p in function_params)})\n"
    elif target_var:
        sig_hint = f"Target output variable: {target_var}\n"
    if initial_env_hint and str(initial_env_hint).strip():
        sig_hint += f"Pre-bound variables in scope: {str(initial_env_hint).strip()}\n"

    sys_msg = (
        f"You are an independent QA test caller. The target callable/variable is ALREADY defined in scope — "
        f"DO NOT define, rewrite, or implement the target function.\n"
        f"Two candidate implementations differ in the lines below. Write ONLY {cap} short, self-contained "
        f"{lang_name} `assert` tests that discriminate which candidate truly satisfies the specification "
        f"(targeting return shapes, indexing/axes, error conditions, or edge cases where A and B diverge).\n"
        f"{sig_hint}"
        f"Put all {cap} snippets inside ONE {fence} ... ``` block separated by a single line `---`."
    )
    user_msg = (
        f"Specification:\n{str(prompt or '').strip()[:1400]}\n\n"
        "Candidate A unique lines:\n" + "\n".join(diff_a) + "\n\n"
        "Candidate B unique lines:\n" + "\n".join(diff_b) + "\n\n"
        f"Emit ONLY {cap} short discriminating caller `assert` tests separated by `---`. Do NOT define the target function."
    )
    gen_kw: Dict[str, Any] = {}
    try:
        sig_g = inspect.signature(generate_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_g.parameters.values())
        if "disable_thinking" in sig_g.parameters or has_varkw:
            gen_kw["disable_thinking"] = True
        if "max_tokens" in sig_g.parameters or has_varkw:
            gen_kw["max_tokens"] = 1024
    except (TypeError, ValueError):
        pass
    try:
        raw = generate_fn(user_msg, None, sys_msg, **gen_kw)
    except Exception:
        return []

    raw_blocks = _split_assertion_blocks(str(raw or ""), driver=driver)
    valid_tests: List[Tuple[str, str]] = []
    seen_assertions: set[str] = set()
    for blk in raw_blocks:
        if len(valid_tests) >= cap:
            break
        if driver is not None and hasattr(driver, "check_syntax"):
            try:
                ok_s, _err_s = driver.check_syntax(blk)
                if not ok_s:
                    continue
            except Exception:
                continue
        if "assert " not in blk and "assert(" not in blk:
            continue
        if blk not in seen_assertions:
            seen_assertions.add(blk)
            valid_tests.append(("", blk))
    return valid_tests


class DualExecutionConsensusSelector:
    """
    CodeT-style dual-execution consensus selector preserving the ResNet Dominance Invariant.
    """

    @staticmethod
    def select_best(
        candidates: Sequence[ResidualCandidate],
        tests: Sequence[Tuple[str, str]],
        run_witness_fn: Callable[[str, Tuple[str, str]], Tuple[bool, Optional[str]]],
        *,
        prefer_identity_on_tie: bool = True,
        hard_test_count: int = 0,
        balance_source_families: bool = True,
    ) -> ConsensusSelectionResult:
        valid = [c for c in candidates if str(c.code or "").strip()]
        if not valid:
            return ConsensusSelectionResult(selected=None)
        if len(valid) == 1 or not tests:
            picked = VerifiedResidualSelector.select_best(
                valid, prefer_identity_on_tie=prefer_identity_on_tie
            )
            return ConsensusSelectionResult(selected=picked, tests_count=len(tests))

        n_hard = max(0, min(int(hard_test_count or 0), len(tests)))
        pass_rows: List[Tuple[bool, ...]] = []
        bitmask_counts: Dict[Tuple[bool, ...], int] = {}
        bitmask_sources: Dict[Tuple[bool, ...], set[str]] = {}
        for cand in valid:
            if not (cand.syntax_ok and cand.security_ok and cand.imports_ok and cand.has_executable_body):
                row = tuple(False for _ in tests)
            else:
                res_list: List[bool] = []
                for t_spec in tests:
                    try:
                        ok_t, _err_t = run_witness_fn(cand.code, t_spec)
                        res_list.append(bool(ok_t))
                    except Exception:
                        res_list.append(False)
                row = tuple(res_list)
            pass_rows.append(row)
            soft_key = row[n_hard:] if n_hard > 0 else row
            if any(soft_key):
                bitmask_counts[soft_key] = bitmask_counts.get(soft_key, 0) + 1
                fam_id = "identity_shortcut" if cand.is_identity else (str(cand.source or "strata").strip() or "strata")
                bitmask_sources.setdefault(soft_key, set()).add(fam_id)

        cluster_sizes = tuple(
            bitmask_counts.get((r[n_hard:] if n_hard > 0 else r), 0) for r in pass_rows
        )
        cluster_fam_counts = tuple(
            len(bitmask_sources.get((r[n_hard:] if n_hard > 0 else r), ())) for r in pass_rows
        )
        # Preserve ResNet Dominance: hard objective tuple AND Tier-1 deterministic spec anchors
        # strictly lead Tier-2 CodeT consensus agreement.
        best_id_idx: Optional[int] = None
        for idx, cand in enumerate(valid):
            if cand.is_identity and cand.passes_objective_checks:
                if best_id_idx is None or VerifiedResidualSelector.rank_key(
                    cand, prefer_identity_on_tie=True
                ) > VerifiedResidualSelector.rank_key(valid[best_id_idx], prefer_identity_on_tie=True):
                    best_id_idx = idx

        def _consensus_score(idx: int) -> int:
            soft_row = pass_rows[idx][n_hard:] if n_hard > 0 else pass_rows[idx]
            n_soft_pass = sum(1 for x in soft_row if x)
            mult = cluster_fam_counts[idx] if balance_source_families else cluster_sizes[idx]
            return mult * n_soft_pass

        def _full_key(idx: int) -> Tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, float, int]:
            c = valid[idx]
            hard_pass = sum(1 for x in pass_rows[idx][:n_hard] if x) if n_hard > 0 else 0
            soft_row = pass_rows[idx][n_hard:] if n_hard > 0 else pass_rows[idx]
            n_soft_pass = sum(1 for x in soft_row if x)
            c_sz = cluster_sizes[idx]
            raw_codet = c_sz * n_soft_pass
            bal_codet = _consensus_score(idx)
            non_id_pref = (0 if c.is_identity else 1) if not prefer_identity_on_tie else 0
            id_tie = 1 if (prefer_identity_on_tie and c.is_identity) else 0
            return (
                int(bool(c.syntax_ok)),
                int(bool(c.security_ok)),
                int(bool(c.imports_ok)),
                int(bool(c.has_executable_body)),
                int(bool(c.examples_pass)),
                int(bool(c.spec_anchors_pass)),
                int(bool(c.witness_pass)),
                int(bool(c.edge_witness_pass)),
                hard_pass,
                bal_codet,
                n_soft_pass,
                raw_codet if not balance_source_families else 0,
                int(bool(c.static_clean)),
                int(bool(c.is_greedy)),
                non_id_pref,
                -float(c.mdl_cost),
                id_tie,
            )

        best_idx = max(range(len(valid)), key=_full_key)
        if prefer_identity_on_tie and best_id_idx is not None and best_idx != best_id_idx:
            # Allow consensus winner to beat passing identity ONLY if strictly better on
            # objective checks, Tier-1 hard anchors, OR source-balanced Tier-2 agreement.
            id_hard = sum(1 for x in pass_rows[best_id_idx][:n_hard] if x) if n_hard > 0 else 0
            win_hard = sum(1 for x in pass_rows[best_idx][:n_hard] if x) if n_hard > 0 else 0
            id_codet = _consensus_score(best_id_idx)
            win_codet = _consensus_score(best_idx)
            if (
                valid[best_idx].objective_tuple() <= valid[best_id_idx].objective_tuple()
                and win_hard <= id_hard
                and win_codet <= id_codet
            ):
                best_idx = best_id_idx

        win_n_pass = sum(1 for x in pass_rows[best_idx] if x)
        win_c_sz = max(1, cluster_sizes[best_idx]) if win_n_pass > 0 else 1
        win_score = _consensus_score(best_idx)
        return ConsensusSelectionResult(
            selected=valid[best_idx],
            tests_count=len(tests),
            tests_passed=win_n_pass,
            cluster_size=win_c_sz,
            consensus_score=win_score,
            pass_matrix=tuple(pass_rows),
            cluster_sizes_by_idx=cluster_sizes,
        )


def synthesize_property_edge_tests(
    prompt: str,
    *,
    function_name: Optional[str],
    function_params: Sequence[str] = (),
    param_carriers: Optional[Dict[str, str]] = None,
    is_pure: bool = True,
    max_tests: int = 3,
    driver: Any = None,
) -> List[Tuple[str, str]]:
    """
    Generate up to `max_tests` zero-LLM deterministic carrier-typed property & edge
    probes for J2 consensus ranking by delegating code emission to the active
    `LanguageDriver.build_property_edge_probes(...)` hook (100% language-agnostic core).
    Returns `[]` when the active driver does not implement property probes.
    """
    _ = prompt
    cap = max(0, int(max_tests))
    if cap == 0 or not function_name or driver is None:
        return []
    builder = getattr(driver, "build_property_edge_probes", None)
    if not callable(builder):
        return []
    try:
        raw_probes = builder(
            function_name=str(function_name).strip(),
            function_params=tuple(function_params or ()),
            param_carriers=dict(param_carriers or {}),
            is_pure=bool(is_pure),
            max_tests=cap,
        )
    except Exception:
        return []
    return list(raw_probes or ())[:cap]


__all__ = [
    "ConsensusSelectionResult",
    "DualExecutionConsensusSelector",
    "extract_prompt_io_expectations",
    "synthesize_differential_self_tests",
    "synthesize_independent_self_tests",
    "synthesize_property_edge_tests",
]
