#!/usr/bin/env python3
"""
benchmarks/external_multilang.py — Multi-Language STRATA Benchmark Runner.

Evaluates STRATA's language-agnostic core (`src/` unmodified) across Rust, HTML5,
TypeScript/React, WASM, and IFC manifests under `benchmarks/fixtures/multilang/`.
Supports deterministic `--profile 0` (formal syntax, zero LLM) and LLM-backed profiles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from schema import ModuleManifest  # noqa: E402
from strata_pipeline import StrataPipeline  # noqa: E402

DEFAULT_TASKS_FILE = ROOT_DIR / "benchmarks" / "multilang_tasks.json"


def load_multilang_tasks(tasks_file: Path = DEFAULT_TASKS_FILE) -> List[Dict[str, Any]]:
    data = json.loads(Path(tasks_file).read_text(encoding="utf-8"))
    return list(data.get("tasks") or ())


def run_multilang_suite(
    *,
    tasks_file: Path = DEFAULT_TASKS_FILE,
    profile: str = "0",
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    tasks = load_multilang_tasks(tasks_file)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for task in tasks:
        manifests = [
            ModuleManifest.model_validate(json.loads((ROOT_DIR / mp).read_text(encoding="utf-8")))
            for mp in task.get("manifests") or ()
        ]
        lang_spec = next((m.language_spec for m in manifests if m.language_spec is not None), None)
        pipe = StrataPipeline.from_modules(
            manifests,
            has_llm=(str(profile) != "0"),
            language_spec=lang_spec,
        )
        query = task["formal_program"] if str(profile) == "0" else task["prompt"]
        ts0 = time.perf_counter()
        res = pipe.run(query, execute=False)
        wall_ms = round((time.perf_counter() - ts0) * 1000.0, 2)
        exp = task.get("expected", "synthesize")
        if exp == "synthesize":
            passed = bool(res.ok)
            acceptable = passed
            status = "PASSED" if passed else str(res.refusal_kind or "FAILED")
        else:
            exp_refs = set(task.get("expected_refusal") or ())
            passed = False
            acceptable = (not res.ok) and (not exp_refs or str(res.refusal_kind or "") in exp_refs)
            status = "REFUSED_OK" if acceptable else (
                "UNEXPECTED_SYNTHESIS" if res.ok else f"WRONG_REFUSAL:{res.refusal_kind}"
            )
        records.append(
            {
                "task_id": task["id"],
                "language": task.get("language"),
                "expected": exp,
                "status": status,
                "passed": passed,
                "acceptable": acceptable,
                "refusal_kind": res.refusal_kind,
                "certificate_tier": getattr(res, "certificate_tier", None),
                "wall_ms": wall_ms,
                "code": res.code,
                "error": res.error,
            }
        )

    summary = {
        "suite": "multilang_v1",
        "profile": str(profile),
        "n_tasks": len(records),
        "passed": sum(1 for r in records if r["passed"]),
        "acceptable": sum(1 for r in records if r["acceptable"]),
        "wall_s": round(time.perf_counter() - t0, 3),
        "results": records,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"results_multilang_p{profile}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run STRATA multi-language fixture suite.")
    ap.add_argument("--tasks-file", default=str(DEFAULT_TASKS_FILE))
    ap.add_argument("--profile", default="0")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    res = run_multilang_suite(
        tasks_file=Path(args.tasks_file),
        profile=str(args.profile),
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    print(f"[multilang] n={res['n_tasks']} passed={res['passed']} acceptable={res['acceptable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
