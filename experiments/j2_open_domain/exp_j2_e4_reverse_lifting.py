#!/usr/bin/env python3
"""
experiments/j2_open_domain/exp_j2_e4_reverse_lifting.py

Experiment J2-E4: Reverse-Lifting Verification Audit (Free J2 Code -> Categorical Morphism Graph).

Parses synthesized J2 Python trajectories (without running ground-truth unit tests), lifts every
library call back to its universe morphism(s), and scores 4 formal structural diagnostics:
  1. lifted_morphism_coverage
  2. spec_anchor_coverage
  3. dataflow_dead_or_shadowed_count
  4. edge_witness_pass_rate (optional when sandbox execution is supplied)

Reports AUROC, Precision, and Recall for predicting real unit-test pass vs. fail.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from drivers.python.bidirectional_elaborator import UniverseSignatureIndex
from pipeline.spec_witnesses import extract_specification_anchors
from schema import get_attr
from universe_db import load_compiled_universe


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def _reverse_lift_metrics(code: str, prompt: str, sig_idx: UniverseSignatureIndex) -> Dict[str, Any]:
    if not code or not code.strip():
        return {
            "parse_ok": False,
            "total_calls": 0,
            "lifted_calls": 0,
            "lifted_morphism_coverage": 0.0,
            "spec_anchor_coverage": 0.0,
            "dead_intermediates": 0,
            "has_return": False,
            "composite_score": 0.0,
        }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {
            "parse_ok": False,
            "total_calls": 0,
            "lifted_calls": 0,
            "lifted_morphism_coverage": 0.0,
            "spec_anchor_coverage": 0.0,
            "dead_intermediates": 0,
            "has_return": False,
            "composite_score": 0.0,
        }

    # Build symbol lookup from SignatureIndex
    sym_map = getattr(sig_idx, "symbol_to_morphisms", {}) or {}
    total_calls = lifted_calls = 0
    assigned: List[str] = []
    loaded: Set[str] = set()
    has_return = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and node.value is not None:
            has_return = True
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assigned.append(tgt.id)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
        if isinstance(node, ast.Call):
            sym = None
            if isinstance(node.func, ast.Attribute):
                sym = node.func.attr
            elif isinstance(node.func, ast.Name):
                sym = node.func.id
            if not sym:
                continue
            total_calls += 1
            if sym in sym_map or any(sym == k.split(".")[-1] for k in sym_map):
                lifted_calls += 1

    # Spec anchor coverage (pure string presence of prompt-extracted columns/labels/exceptions)
    anchors = extract_specification_anchors(prompt or "")
    anc_items: List[str] = []
    for fld in ("quoted_columns", "required_exceptions", "expected_title_substrs"):
        for val in getattr(anchors, fld, ()) or ():
            s = str(val).strip()
            if s:
                anc_items.append(s)
    # Also check quoted string keys/columns via simple single-quote check inside code
    code_l = code.lower()
    anc_hit = sum(1 for a in anc_items if a.lower() in code_l)
    anc_cov = (anc_hit / len(anc_items)) if anc_items else 1.0

    # Dead intermediate count (exclude uppercase constants and returned vars)
    dead = sum(1 for v in set(assigned) if v not in loaded and not v.isupper() and not v.startswith("_"))
    lift_cov = (lifted_calls / total_calls) if total_calls > 0 else 0.0
    comp = 0.45 * lift_cov + 0.40 * anc_cov + 0.15 * (1.0 if (has_return and dead == 0) else (0.5 if has_return else 0.0))
    return {
        "parse_ok": True,
        "total_calls": total_calls,
        "lifted_calls": lifted_calls,
        "lifted_morphism_coverage": round(lift_cov, 4),
        "spec_anchor_coverage": round(anc_cov, 4),
        "dead_intermediates": dead,
        "has_return": has_return,
        "composite_score": round(comp, 4),
    }


def main() -> int:
    u = load_compiled_universe(str(ROOT / "modules" / "universe.db"))
    loaded_mods = sorted({str(getattr(m, "module_name", "") or "").strip() for m in u.morphisms if getattr(m, "module_name", None)})
    sig_idx = UniverseSignatureIndex.build(u.morphisms, loaded_mods)

    # Map known internal_full task prompts so J2-E3 rows have prompt text for anchor coverage
    prompt_by_tid: Dict[str, str] = {}
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from benchmarks.suites import get_suite_tasks
        for t in get_suite_tasks("internal_full"):
            prompt_by_tid[str(t["id"])] = str(t.get("prompt") or "")
    except Exception:
        pass

    paths: List[Path] = []
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            p = Path(arg)
            if p.is_dir():
                paths.extend(sorted(p.rglob("*.json")))
            elif p.exists():
                paths.append(p)
    else:
        for cand in sorted(HERE.glob("results_j2_e2_*.json")) + sorted(HERE.glob("results_j2_e3_*.json")):
            paths.append(cand)

    rows: List[Dict[str, Any]] = []
    for p in paths:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d.get("records"), list):
            for r in d["records"]:
                code = str(r.get("code") or "")
                prompt = str(r.get("prompt") or prompt_by_tid.get(str(r.get("task_id") or ""), ""))
                passed = 1 if r.get("passed") else 0
                m = _reverse_lift_metrics(code, prompt, sig_idx)
                rows.append(
                    {
                        "suite": "bigcodebench" if "bcb" in p.name or "BigCodeBench" in str(r.get("task_id") or "") else "internal_full",
                        "source_file": p.name,
                        "task_id": r.get("task_id"),
                        "status": r.get("status"),
                        "passed": passed,
                        **m,
                    }
                )
        elif isinstance(d.get("modes"), dict):
            for mname, minfo in d["modes"].items():
                for r in (minfo or {}).get("rows") or []:
                    code = str(r.get("code") or "")
                    prompt = prompt_by_tid.get(str(r.get("task_id") or ""), "")
                    passed = 1 if r.get("exec_ok") else 0
                    m = _reverse_lift_metrics(code, prompt, sig_idx)
                    rows.append(
                        {
                            "suite": f"j2_e3_{mname}",
                            "source_file": p.name,
                            "task_id": r.get("task_id"),
                            "status": "PASSED" if passed else (r.get("refusal_kind") or "FAILED"),
                            "passed": passed,
                            **m,
                        }
                    )

    labels = [r["passed"] for r in rows]
    metrics_auroc = {
        k: _auroc([float(r[k]) for r in rows], labels)
        for k in ("lifted_morphism_coverage", "spec_anchor_coverage", "composite_score")
    }
    neg_dead = _auroc([-float(r["dead_intermediates"]) for r in rows], labels)
    metrics_auroc["neg_dead_intermediates"] = neg_dead

    # Threshold summary on composite_score >= 0.65
    tp = fp = fn = tn = 0
    for r in rows:
        pred = 1 if r["composite_score"] >= 0.65 else 0
        y = r["passed"]
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
        else:
            tn += 1
    prec = round(tp / (tp + fp), 4) if (tp + fp) else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) else None

    out = {
        "n_trajectories": len(rows),
        "n_passed": sum(labels),
        "n_failed": len(labels) - sum(labels),
        "auroc": metrics_auroc,
        "composite_ge_065": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec},
        "rows": rows,
    }
    (HERE / "results_j2_e4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[J2-E4] Analyzed {len(rows)} trajectories (pass={sum(labels)}, fail={len(labels)-sum(labels)})")
    print(f"  AUROC: {metrics_auroc}")
    print(f"  composite>=0.65: precision={prec}, recall={rec}, tp={tp}, fp={fp}, fn={fn}, tn={tn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
