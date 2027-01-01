#!/usr/bin/env python3
"""
experiments/j2_open_domain/exp_j2_e3_j1_skeleton_vs_j2.py

Experiment J2-E3: Pure J1 vs. Whole-Function J2 vs. J1-Skeleton + Typed J2-Hole.

Runs strictly sequentially on GPU (`Qwen2.5-Coder-7B-Instruct-GGUF` + `embeddinggemma-300m`
+ `jina-reranker-v3.5`) across multi-step tasks:
  - user_etl_sqlite   (verifies Phase I primary-typestate df2 vs df4 + SK_SELECT_FROM_MODEL fix!)
  - canonical
  - control_flow
  - v2_nl_sqlite_pandas

Modes evaluated:
  1. pure_j1       : `enable_bidirectional_elaboration=False`
  2. whole_j2      : `synthesis_mode="j2_direct"` (open-body J2 directly)
  3. strata_hybrid : `enable_bidirectional_elaboration=True` (J1-first + J1-skeleton/J2-hole escalation)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmarks.suites import get_suite_tasks
from inference import ModelManager
from profile_adapters import (
    _collect_morphism_docs_from_compiled,
    make_choice_scorer_fn,
    make_embed_fn,
    make_generate_fn,
    make_rerank_batch_fn,
    make_rerank_entailment_fn,
    make_rerank_fn,
    make_sandbox_exec_fn,
    make_schema_binder_fn,
)
from reranker import build_reranker
from strata_pipeline import StrataPipeline
from universe_db import load_compiled_universe
from drivers.python.gevr_sandbox import GEVRSandbox

TASK_IDS = ("v2_nl_sqlite_pandas", "user_etl_sqlite", "control_flow", "canonical")


def _eval_task_sandbox(task: Dict[str, Any], code: str, sb: GEVRSandbox) -> Dict[str, Any]:
    if not code or not code.strip():
        return {"exec_ok": False, "detail": "no_code"}
    res = sb.execute(code)
    if not isinstance(res, dict):
        return {"exec_ok": False, "detail": "bad_sandbox_result"}
    return {
        "exec_ok": bool(res.get("success", False)),
        "detail": str(res.get("error") or ("ok" if res.get("success") else "failed"))[:200],
    }


def main() -> int:
    llm_name = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-Coder-7B-Instruct-GGUF"
    out_tag = sys.argv[2] if len(sys.argv) > 2 else "7b"

    u = load_compiled_universe(str(ROOT / "modules" / "universe.db"))
    mm = ModelManager()
    mm.initialize_profile("O", embedder_name="embeddinggemma-300m", llm_name=llm_name)
    rr = build_reranker("jina-reranker-v3.5")
    mdocs = _collect_morphism_docs_from_compiled(u)
    sb = GEVRSandbox()

    all_tasks = {t["id"]: t for t in get_suite_tasks("internal_full")}
    tasks = [all_tasks[tid] for tid in TASK_IDS if tid in all_tasks]

    modes = [
        ("pure_j1", False, "auto"),
        ("strata_hybrid", True, "auto"),
    ]
    results: Dict[str, Any] = {"llm": llm_name, "modes": {}}

    for mode_name, enable_elab, synth_mode in modes:
        pipe = StrataPipeline.from_compiled_universe(
            u,
            has_llm=True,
            embed_fn=make_embed_fn(mm),
            generate_fn=make_generate_fn(mm),
            rerank_fn=make_rerank_fn(rr),
            rerank_batch_fn=make_rerank_batch_fn(rr),
            rerank_entailment_fn=make_rerank_entailment_fn(rr),
            choice_scorer_fn=make_choice_scorer_fn(mm, morphism_docs=mdocs),
            schema_bind_fn=make_schema_binder_fn(mm),
            sandbox_exec_fn=make_sandbox_exec_fn(sb, timeout=30.0),
            enable_bidirectional_elaboration=enable_elab,
            enable_prerequisite_planning=True,
        )
        mode_rows: List[Dict[str, Any]] = []
        for task in tasks:
            tid = task["id"]
            mm.reset_token_stats()
            t0 = time.perf_counter()
            r = pipe.run(
                task["prompt"],
                execute=True,
                synthesis_mode=synth_mode,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            toks = mm.get_token_stats() if hasattr(mm, "get_token_stats") else {}
            code = str(r.code or "")
            # Check resource balance (simple open/close check for sqlite3.connect)
            n_conn = code.count("sqlite3.connect(")
            n_close = code.count(".close()")
            balanced = (n_conn == 0) or (n_close >= n_conn)
            exec_info = _eval_task_sandbox(task, code, sb) if (r.ok and code) else {"exec_ok": False, "detail": str(r.error or r.refusal_kind or "")[:200]}
            row = {
                "task_id": tid,
                "ok": bool(r.ok),
                "exec_ok": bool(exec_info["exec_ok"]),
                "certificate_tier": str(r.certificate_tier),
                "refusal_kind": str(r.refusal_kind or ""),
                "stage_failed": str(r.stage_failed or ""),
                "wall_ms": wall_ms,
                "completion_tokens": int(toks.get("completion_tokens", 0) or 0),
                "resource_balanced": balanced,
                "hybrid_anchors": list(getattr(r, "hybrid_j1_anchor_steps", ()) or ()),
                "winning_source": str((getattr(r, "upgrade_attribution", None) or {}).get("winning_source") or ""),
                "detail": exec_info["detail"],
                "code": code[:1200],
            }
            mode_rows.append(row)
            print(
                f"[{mode_name:14s} | {tid:22s}] ok={str(row['ok']):5s} exec={str(row['exec_ok']):5s} "
                f"tier={row['certificate_tier']:18s} bal={balanced} wall={wall_ms:7.0f}ms "
                f"src={row['winning_source'] or '-'} | {row['detail'][:80]}",
                flush=True,
            )
        results["modes"][mode_name] = {
            "n_tasks": len(mode_rows),
            "n_ok": sum(1 for x in mode_rows if x["ok"]),
            "n_exec_ok": sum(1 for x in mode_rows if x["exec_ok"]),
            "n_balanced": sum(1 for x in mode_rows if x["resource_balanced"]),
            "total_wall_ms": round(sum(x["wall_ms"] for x in mode_rows), 1),
            "total_completion_tokens": sum(x["completion_tokens"] for x in mode_rows),
            "rows": mode_rows,
        }

    # Also test Whole-Function J2 direct mode on the same tasks via run_bidirectional_elaboration
    # (allow_external_open_world=False so J2 stays closed-universe comparable)
    j2_pipe = StrataPipeline.from_compiled_universe(
        u,
        has_llm=True,
        embed_fn=make_embed_fn(mm),
        generate_fn=make_generate_fn(mm),
        rerank_fn=make_rerank_fn(rr),
        rerank_batch_fn=make_rerank_batch_fn(rr),
        rerank_entailment_fn=make_rerank_entailment_fn(rr),
        choice_scorer_fn=make_choice_scorer_fn(mm, morphism_docs=mdocs),
        schema_bind_fn=make_schema_binder_fn(mm),
        sandbox_exec_fn=make_sandbox_exec_fn(sb, timeout=30.0),
        enable_bidirectional_elaboration=True,
        enable_prerequisite_planning=True,
    )
    j2_rows: List[Dict[str, Any]] = []
    for task in tasks:
        tid = task["id"]
        mm.reset_token_stats()
        t0 = time.perf_counter()
        r = j2_pipe._run_bidirectional_elaboration(
            task["prompt"],
            execute=True,
            normalized_env={},
            init_ctx={},
            function_name=None,
            function_params=(),
            function_defaults=None,
            target_var=None,
            expected_return_arity=None,
            expected_return_carriers=(),
            is_function_body=False,
            warnings_acc=[],
            allow_external_open_world=False,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        toks = mm.get_token_stats() if hasattr(mm, "get_token_stats") else {}
        if r is None:
            row = {
                "task_id": tid, "ok": False, "exec_ok": False, "certificate_tier": "REFUSED",
                "refusal_kind": "NONE", "stage_failed": "elaboration", "wall_ms": wall_ms,
                "completion_tokens": int(toks.get("completion_tokens", 0) or 0),
                "resource_balanced": True, "hybrid_anchors": [], "winning_source": "",
                "detail": "returned_none", "code": "",
            }
        else:
            code = str(r.code or "")
            n_conn = code.count("sqlite3.connect(")
            n_close = code.count(".close()")
            balanced = (n_conn == 0) or (n_close >= n_conn)
            exec_info = _eval_task_sandbox(task, code, sb) if (r.ok and code) else {"exec_ok": False, "detail": str(r.error or r.refusal_kind or "")[:200]}
            row = {
                "task_id": tid, "ok": bool(r.ok), "exec_ok": bool(exec_info["exec_ok"]),
                "certificate_tier": str(r.certificate_tier), "refusal_kind": str(r.refusal_kind or ""),
                "stage_failed": str(r.stage_failed or ""), "wall_ms": wall_ms,
                "completion_tokens": int(toks.get("completion_tokens", 0) or 0),
                "resource_balanced": balanced,
                "hybrid_anchors": list(getattr(r, "hybrid_j1_anchor_steps", ()) or ()),
                "winning_source": str((getattr(r, "upgrade_attribution", None) or {}).get("winning_source") or ""),
                "detail": exec_info["detail"], "code": code[:1200],
            }
        j2_rows.append(row)
        print(
            f"[{'whole_j2':14s} | {tid:22s}] ok={str(row['ok']):5s} exec={str(row['exec_ok']):5s} "
            f"tier={row['certificate_tier']:18s} bal={row['resource_balanced']} wall={wall_ms:7.0f}ms | {row['detail'][:80]}",
            flush=True,
        )
    results["modes"]["whole_j2"] = {
        "n_tasks": len(j2_rows),
        "n_ok": sum(1 for x in j2_rows if x["ok"]),
        "n_exec_ok": sum(1 for x in j2_rows if x["exec_ok"]),
        "n_balanced": sum(1 for x in j2_rows if x["resource_balanced"]),
        "total_wall_ms": round(sum(x["wall_ms"] for x in j2_rows), 1),
        "total_completion_tokens": sum(x["completion_tokens"] for x in j2_rows),
        "rows": j2_rows,
    }

    mm.cleanup()
    out_p = HERE / f"results_j2_e3_{out_tag}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
