#!/usr/bin/env python3
"""
experiments/f7_live_validation/summarize_f7.py

Aggregates live end-to-end `spot_v22` results (F7) vs. prior `spot_v21` baseline
and writes portable `REPORT.md` + `results_f7_spot_v22.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent


def _load_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding="utf-8"))
    return list(d.get("records") or d.get("results") or d.get("cases") or [])


def _idx_by_id(recs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(r.get("task_id") or r.get("id") or ""): r for r in recs}


def _arm_summary(name: str, v21_recs: List[Dict[str, Any]], v22_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    m21 = _idx_by_id(v21_recs)
    m22 = _idx_by_id(v22_recs)
    tids = sorted(set(m22.keys()) | set(m21.keys()))
    rows = []
    p21 = p22 = a21 = a22 = 0
    for tid in tids:
        r1 = m21.get(tid) or {}
        r2 = m22.get(tid) or {}
        st1 = str(r1.get("status") or "—")
        st2 = str(r2.get("status") or "—")
        if r1.get("passed"):
            p21 += 1
        if r2.get("passed"):
            p22 += 1
        if r1.get("acceptable"):
            a21 += 1
        if r2.get("acceptable"):
            a22 += 1
        lt2 = r2.get("layer_timings_ms") or {}
        rows.append({
            "task_id": tid,
            "v21_status": st1,
            "v22_status": st2,
            "v21_pass": bool(r1.get("passed")),
            "v22_pass": bool(r2.get("passed")),
            "v21_acc": bool(r1.get("acceptable")),
            "v22_acc": bool(r2.get("acceptable")),
            "v21_cert_tier": str(r1.get("certificate_tier") or r1.get("tier") or ""),
            "v22_cert_tier": str(r2.get("certificate_tier") or r2.get("tier") or ""),
            "v21_wall_ms": round(float(r1.get("wall_ms") or r1.get("latency_ms") or 0.0), 1),
            "v22_wall_ms": round(float(r2.get("wall_ms") or r2.get("latency_ms") or 0.0), 1),
            "v22_stage2_mean_v_eff": lt2.get("stage2_mean_v_eff"),
            "v22_stage2_mean_k_eff": lt2.get("stage2_mean_k_eff"),
            "v22_detail": str(r2.get("detail") or r2.get("error") or r2.get("reason") or "")[:200],
        })
    return {
        "arm": name,
        "n_tasks_v21": len(v21_recs),
        "n_tasks_v22": len(v22_recs),
        "pass_v21": p21,
        "pass_v22": p22,
        "acc_v21": a21,
        "acc_v22": a22,
        "total_wall_ms_v21": round(sum(r["v21_wall_ms"] for r in rows), 1),
        "total_wall_ms_v22": round(sum(r["v22_wall_ms"] for r in rows), 1),
        "tasks": rows,
    }


def main() -> int:
    import sys
    if len(sys.argv) < 3:
        print("Usage: summarize_f7.py <spot_v21_dir> <spot_v22_dir>")
        return 1
    d21 = Path(sys.argv[1])
    d22 = Path(sys.argv[2])

    arms = [
        (
            "internal_full_08 (qwen3.5-0.8b)",
            "internal_full_08/results_strata_O_rr_qwen3.5-0.8b-instruct_s42.json",
            "internal_full_08/results_strata_O_rr_qwen3.5-0.8b-instruct.json",
        ),
        (
            "internal_full_06 (qwen3-0.6b, F4 live check)",
            "",
            "internal_full_06/results_strata_O_rr_qwen3-0.6b-instruct.json",
        ),
        (
            "internal_full_7b (Qwen2.5-Coder-7B)",
            "internal_full_7b/results_strata_O_rr_Qwen2.5-Coder-7B-Instruct-GGUF_s42.json",
            "internal_full_7b/results_strata_O_rr_Qwen2.5-Coder-7B-Instruct-GGUF.json",
        ),
        (
            "bigcodebench_7b (Qwen2.5-Coder-7B, Profile E)",
            "bigcodebench/results_bcb_strata_E_rr_Qwen2.5-Coder-7B-Instruct-GGUF_s42.json",
            "bigcodebench/results_bcb_strata_E_rr_Qwen2.5-Coder-7B-Instruct-GGUF.json",
        ),
    ]

    summaries = []
    for label, rel21, rel22 in arms:
        r21 = _load_records(d21 / rel21) if rel21 else []
        p22 = d22 / rel22
        if not p22.exists():
            # Glob fallback if runner appends _s42 suffix
            sub = (d22 / rel22).parent
            hits = sorted(sub.glob("*.json")) if sub.is_dir() else []
            p22 = hits[0] if hits else p22
        r22 = _load_records(p22)
        summaries.append(_arm_summary(label, r21, r22))

    payload = {"arms": summaries}
    (HERE / "results_f7_spot_v22.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# `F7` — Live End-to-End GPU Validation (`spot_v22` vs. `spot_v21`)",
        "",
        "- **Embedder Upgrade:** `embeddinggemma-300m` (M7 winner) + `jina-reranker-v3.5`",
        "- **Active Core Stack:** Dynamic $V_{\\text{eff}}(\\beta)$ Stage-2 pruning, MILP warm-start (`.values()` fix), SuperGlue OT & path-detour telemetry, shrinkage Riemannian MRR gate, Platt calibration helper, strict intent gates.",
        "",
    ]
    for s in summaries:
        md.append(f"## {s['arm']}")
        if s["n_tasks_v21"] > 0:
            md.append(f"- **Pass:** `{s['pass_v21']}/{s['n_tasks_v21']}` → **`{s['pass_v22']}/{s['n_tasks_v22']}`** | **Acceptable:** `{s['acc_v21']}/{s['n_tasks_v21']}` → **`{s['acc_v22']}/{s['n_tasks_v22']}`**")
        else:
            md.append(f"- **Pass:** **`{s['pass_v22']}/{s['n_tasks_v22']}`** | **Acceptable:** **`{s['acc_v22']}/{s['n_tasks_v22']}`** *(new `F4` validation arm)*")
        md.append("")
        md.append("| Task | `spot_v21` | `spot_v22` | Tier (`v22`) | Wall (`v22` ms) | `V_eff` / `k_eff` | Detail |")
        md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :--- |")
        for t in s["tasks"]:
            vk = f"{t['v22_stage2_mean_v_eff']:.3f} / {t['v22_stage2_mean_k_eff']:.3f}" if t["v22_stage2_mean_v_eff"] is not None else "—"
            det = (t["v22_detail"] or "").replace("\n", " ").replace("|", "/")[:100]
            md.append(f"| `{t['task_id']}` | `{t['v21_status']}` | **`{t['v22_status']}`** | `{t['v22_cert_tier']}` | `{t['v22_wall_ms']:.0f}` | `{vk}` | {det} |")
        md.append("")
        if s["n_tasks_v21"] > 0:
            md.append(f"*Total arm wall time:* `{s['total_wall_ms_v21']/1000:.1f}s` (`v21`) → **`{s['total_wall_ms_v22']/1000:.1f}s`** (`v22`)")
        else:
            md.append(f"*Total arm wall time:* **`{s['total_wall_ms_v22']/1000:.1f}s`** (`v22`)")
        md.append("")

    (HERE / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print((HERE / "REPORT.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
