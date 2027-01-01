#!/usr/bin/env python3
"""
benchmarks/ceiling_analysis.py — 3-Way Theoretical Ceiling Decomposition for STRATA.

Decomposes benchmark result JSON logs into:
  1. C_univ:   Universe Expressibility Ceiling (tasks not blocked by OUT_OF_UNIVERSE_SYMBOL / UNAVAILABLE_DOMAIN)
  2. C_kernel: Planner / Elaborator Soundness Ceiling (acceptable rate among tasks clearing Stage-1 frontend
               without SLM_COMPILE_ERROR, SYNTAX_ERROR, or INPUT_VAR_CLOBBERED)
  3. C_e2e:    End-to-End Acceptable Rate
  4. Delta_SLM: C_kernel - C_e2e (SLM Frontend Gap)
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


_UNIVERSE_BLOCK_STATUSES = (
    "OUT_OF_UNIVERSE_SYMBOL",
    "UNAVAILABLE_DOMAIN",
)
_RETRIEVAL_OOD_BLOCK_STATUSES = (
    "OUT_OF_UNIVERSE",
    "NO_MATCHING_OPERATION",
)
_STAGE1_BLOCK_STATUSES = (
    "SLM_COMPILE_ERROR",
    "SYNTAX_ERROR",
    "INPUT_VAR_CLOBBERED",
)
_REFUSE_EXPECTED_VALUES = (
    "refuse",
    "out_of_universe",
    "unavailable_domain",
    "irrelevance",
    "ambiguity",
    "clarify",
    "under_specified",
)


def classify_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Classify a single benchmark record across Universe, Kernel, and E2E gates."""
    acceptable = bool(record.get("acceptable", record.get("passed", False)))
    passed = bool(record.get("passed", False))
    status = str(record.get("status") or ("PASS" if acceptable else "FAIL")).strip()
    status_base = status.split(":", 1)[0].strip().upper()
    refusal_kind = str(record.get("refusal_kind") or "").strip().upper()
    expected = str(record.get("expected") or "").strip().lower()
    expects_refusal = expected in _REFUSE_EXPECTED_VALUES

    universe_blocked = (not acceptable) and (
        status_base in _UNIVERSE_BLOCK_STATUSES
        or (not expects_refusal and refusal_kind in _UNIVERSE_BLOCK_STATUSES)
    )
    retrieval_ood_blocked = (not acceptable) and (not expects_refusal) and (
        status_base in _RETRIEVAL_OOD_BLOCK_STATUSES
        or refusal_kind in _RETRIEVAL_OOD_BLOCK_STATUSES
    )
    stage1_blocked = (not acceptable) and (
        status_base in _STAGE1_BLOCK_STATUSES
        or refusal_kind in _STAGE1_BLOCK_STATUSES
    )
    cleared_stage1 = not stage1_blocked

    return {
        "acceptable": acceptable,
        "passed": passed,
        "status": status,
        "status_base": status_base,
        "universe_blocked": universe_blocked,
        "retrieval_ood_blocked": retrieval_ood_blocked,
        "stage1_blocked": stage1_blocked,
        "cleared_stage1": cleared_stage1,
    }


def analyze_results_file(path: Path) -> Dict[str, Any]:
    """Compute the 3-way theoretical ceiling decomposition for a benchmark results JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = list(payload.get("records") or ())
    total = len(records)

    acceptable_cnt = 0
    passed_cnt = 0
    universe_blocked_cnt = 0
    retrieval_ood_blocked_cnt = 0
    stage1_blocked_cnt = 0
    kernel_reached_cnt = 0
    kernel_passed_cnt = 0
    failure_counts: Counter[str] = Counter()

    for rec in records:
        c = classify_record(rec)
        if c["acceptable"]:
            acceptable_cnt += 1
        else:
            failure_counts[c["status"]] += 1
        if c["passed"]:
            passed_cnt += 1
        if c["universe_blocked"]:
            universe_blocked_cnt += 1
        if c["retrieval_ood_blocked"]:
            retrieval_ood_blocked_cnt += 1
        if c["stage1_blocked"]:
            stage1_blocked_cnt += 1
        if c["cleared_stage1"]:
            kernel_reached_cnt += 1
            if c["acceptable"]:
                kernel_passed_cnt += 1

    c_univ = (float(total - universe_blocked_cnt) / float(total)) if total else 0.0
    c_univ_strict = (float(total - universe_blocked_cnt - retrieval_ood_blocked_cnt) / float(total)) if total else 0.0
    c_kernel = (float(kernel_passed_cnt) / float(kernel_reached_cnt)) if kernel_reached_cnt else 0.0
    c_e2e = (float(acceptable_cnt) / float(total)) if total else 0.0
    delta_slm = c_kernel - c_e2e

    benchmark_name = str(payload.get("benchmark") or path.parent.name or "internal")
    model_display = str(payload.get("model_display") or payload.get("model_id") or path.stem)
    arm = str(payload.get("arm") or "")

    return {
        "file": str(path),
        "benchmark": benchmark_name,
        "suite": path.parent.name,
        "arm": arm,
        "model": model_display,
        "total": total,
        "acceptable": acceptable_cnt,
        "passed": passed_cnt,
        "universe_blocked": universe_blocked_cnt,
        "retrieval_ood_blocked": retrieval_ood_blocked_cnt,
        "stage1_blocked": stage1_blocked_cnt,
        "kernel_reached": kernel_reached_cnt,
        "c_univ": round(c_univ, 4),
        "c_univ_strict": round(c_univ_strict, 4),
        "c_kernel": round(c_kernel, 4),
        "c_e2e": round(c_e2e, 4),
        "delta_slm": round(delta_slm, 4),
        "failure_counts": dict(sorted(failure_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def format_markdown_table(reports: Sequence[Dict[str, Any]]) -> str:
    """Format ceiling decomposition reports as a Markdown comparison table."""
    lines = [
        "| Suite | Model | N | Acc | $C_{\\text{univ}}$ | $C_{\\text{kernel}}$ | $C_{\\text{e2e}}$ | $\\Delta_{\\text{SLM}}$ | UnivBlk | Stg1Blk | Top Failures |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in reports:
        top_f = ", ".join(f"{k}:{v}" for k, v in list((r.get("failure_counts") or {}).items())[:3]) or "-"
        lines.append(
            f"| {r['suite']} | {r['model']} | {r['total']} | {r['acceptable']} "
            f"| {100.0 * r['c_univ']:.1f}% | {100.0 * r['c_kernel']:.1f}% "
            f"| {100.0 * r['c_e2e']:.1f}% | {100.0 * r['delta_slm']:+.1f}% "
            f"| {r['universe_blocked']} | {r['stage1_blocked']} | {top_f} |"
        )
    return "\n".join(lines)


def _expand_inputs(patterns: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    seen: set[str] = set()
    for pat in patterns:
        p_obj = Path(pat)
        if p_obj.is_dir():
            cand = sorted(p_obj.rglob("results_*.json"))
        elif p_obj.is_file():
            cand = [p_obj]
        else:
            cand = sorted(Path(m) for m in glob.glob(pat, recursive=True) if Path(m).is_file())
        for c in cand:
            key = str(c.resolve())
            if key not in seen:
                seen.add(key)
                paths.append(c)
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="STRATA 3-way theoretical ceiling decomposition.")
    parser.add_argument(
        "inputs",
        nargs="*",
        default=["test_logs/icml_phase19_20"],
        help="Result JSON files, directories, or glob patterns.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown table.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    files = _expand_inputs(args.inputs)
    if not files:
        print("No benchmark result files found.")
        return 1

    reports = [analyze_results_file(f) for f in files]
    md = format_markdown_table(reports)
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
