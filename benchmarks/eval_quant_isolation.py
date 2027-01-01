#!/usr/bin/env python3
"""
benchmarks/eval_quant_isolation.py — Quantization Accuracy vs. VRAM/Latency Isolation Harness.

Evaluates two or more GGUF LLM models (or identical checkpoints across quantization tiers
such as Q4_K_M vs. Q6_K vs. Q8_0) under identical seed, runtime flags, embedder, and task slice,
recording isolated accuracy, token spend, latency, and peak VRAM/RSS telemetry.

Usage:
    python3 benchmarks/eval_quant_isolation.py \
        --models qwen3.5-0.8b-instruct,qwen2.5-coder-1.5b-instruct \
        --profile O --reranker --suite internal --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_one(model: str, args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    run_out = out_dir / model.replace("/", "_")
    run_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT_DIR / "benchmarks" / "run_local.py"),
        "--profile", args.profile,
        "--llm", model,
        "--embedder", args.embedder,
        "--seed", str(args.seed),
        "--out-dir", str(run_out),
    ]
    if args.reranker:
        cmd.append("--reranker")
    if args.quant_pref:
        cmd.extend(["--llm-quant-preference", args.quant_pref])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "model": model,
        "quant_pref": args.quant_pref,
        "profile": args.profile,
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 2),
    }
    summaries = sorted(run_out.rglob("results_*.json"))
    if summaries:
        try:
            data = json.loads(summaries[-1].read_text(encoding="utf-8"))
            summary = data.get("run_summary") or data.get("summary") or {}
            tokens = summary.get("tokens") if isinstance(summary.get("tokens"), dict) else {}
            proc_res = summary.get("process_resources") if isinstance(summary.get("process_resources"), dict) else {}
            rec["quant"] = data.get("quant")
            rec["pass_rate"] = summary.get("pass_rate")
            rec["acceptable_rate"] = summary.get("acceptable_rate")
            rec["total_tokens"] = summary.get("total_tokens") if summary.get("total_tokens") is not None else tokens.get("total_all")
            rec["peak_vram_mb"] = summary.get("peak_vram_mb") if summary.get("peak_vram_mb") is not None else proc_res.get("peak_proc_vram_mb")
            rec["result_file"] = str(summaries[-1])
        except Exception as exc:
            rec["parse_error"] = str(exc)
    else:
        rec["stderr_tail"] = (proc.stderr or "")[-400:]
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolate GGUF quantization impact on accuracy, VRAM, and latency.")
    parser.add_argument("--models", type=str, required=True, help="Comma-separated local model directory names under models/llms/.")
    parser.add_argument("--profile", type=str, default="O")
    parser.add_argument("--embedder", type=str, default="embeddinggemma-300m")
    parser.add_argument("--reranker", action="store_true", default=False)
    parser.add_argument("--quant-pref", type=str, default="auto", choices=["auto", "q4", "q6", "q8", "f16"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="test_logs/quant_isolation")
    args = parser.parse_args()

    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results: List[Dict[str, Any]] = []
    for m in models:
        print(f"[quant_iso] Running {m} (quant_pref={args.quant_pref}, profile={args.profile}, seed={args.seed})...")
        rec = _run_one(m, args, out_dir)
        results.append(rec)
        print(f"[quant_iso] Done {m}: rc={rec['returncode']} acc={rec.get('acceptable_rate')} pass={rec.get('pass_rate')} vram={rec.get('peak_vram_mb')} wall={rec['wall_s']}s")

    report_path = out_dir / "quant_isolation_summary.json"
    report_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"[quant_iso] Summary saved -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
