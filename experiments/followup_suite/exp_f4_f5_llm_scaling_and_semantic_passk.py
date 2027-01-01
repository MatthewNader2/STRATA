#!/usr/bin/env python3
"""
experiments/followup_suite/exp_f4_f5_llm_scaling_and_semantic_passk.py

F4 (Choice / J1-Binding vs. Open-Body J2 Scaling Law) &
F5 (AST-Normalized / Slot-Span Semantic Pass@K & Rate-Distortion Curve R(D)):

Evaluates 4 key LLMs sequentially on CUDA (`qwen3-0.6b-instruct`,
`qwen3.5-0.8b-instruct`, `qwen2.5-coder-1.5b-instruct`, `Qwen2.5-Coder-7B-Instruct-GGUF`)
across 3 context-rate budgets:
  - R_0: Pure terse prompt
  - R_1: Prompt + module & carrier hint
  - R_2: STRATA-guided (prompt + retrieved API signature & template)

Separately measures exact teacher-forced surprisal & semantic Pass@K on:
  - `api_span`  (canonical API call head, 2-6 semantic tokens)
  - `slot_span` (kwarg binding snippet)
  - `open_expr` (bespoke open-body algorithmic expression)
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
INFO_DIR = ROOT / "experiments" / "info_theory"
for _p in (str(ROOT), str(SRC), str(INFO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp3_llms_capacity_gbnf_and_passk import _score_choice_probs, _sequence_surprisal_bits
from inference import MODELS_DIR, _compute_optimal_context_and_gpu_layers, _select_best_gguf_file
from optimization.info_theory import compute_pass_at_k_ceiling
from universe_db import load_compiled_universe

TARGET_LLMS = [
    "qwen3-0.6b-instruct",
    "qwen3.5-0.8b-instruct",
    "qwen2.5-coder-1.5b-instruct",
    "Qwen2.5-Coder-7B-Instruct-GGUF",
]


def _extract_api_and_slot_spans(tmpl: str) -> Tuple[str, str]:
    s = str(tmpl or "").strip()
    if "(" in s:
        head, rest = s.split("(", 1)
        api_span = head.strip() + "("
        inner = rest.rsplit(")", 1)[0] if ")" in rest else rest
        slot_span = re.sub(r"\{([^{}:!]+)(?:[^{}]*)\}", lambda m: m.group(1).strip(), inner).strip()
        if not slot_span:
            slot_span = ")"
        else:
            slot_span = slot_span[:48] + ")"
        return api_span, slot_span
    return s[:32], ""


def _build_tasks(n_tasks: int = 16) -> List[Dict[str, Any]]:
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    morphs = [m for m in compiled.morphisms if getattr(m, "code_template", None) and "(" in str(m.code_template)]
    by_mod: Dict[str, List[Any]] = {}
    for m in morphs:
        by_mod.setdefault(str(m.module_name).lower(), []).append(m)
    mods = sorted(by_mod.keys())
    rng = random.Random(42)

    open_bodies = [
        "[x * x for x in vals if x > 0]",
        "sum(a * b for a, b in zip(u, v))",
        "{k: v for k, v in items.items() if v is not None}",
        "sorted(rows, key=lambda r: (-r[1], r[0]))",
    ]
    open_prompts = [
        "Return a list of squares of strictly positive numbers in vals.",
        "Compute the dot product of numeric lists u and v.",
        "Filter dict items keeping only entries whose value is not None.",
        "Sort rows by second field descending, breaking ties by first field ascending.",
    ]

    tasks: List[Dict[str, Any]] = []
    used: set[str] = set()
    for i in range(n_tasks):
        mod = mods[i % len(mods)]
        pool = [m for m in by_mod[mod] if m.morphism_id not in used]
        if not pool:
            continue
        gold = pool[0]
        used.add(gold.morphism_id)
        api_span, slot_span = _extract_api_and_slot_spans(gold.code_template)
        doc_s = " ".join(str(gold.docstring or "").split())[:150]
        distractors = [m for m in by_mod[mod] if m.morphism_id != gold.morphism_id][:4]
        others = [m for m in morphs if str(m.module_name).lower() != mod]
        distractors.extend(rng.sample(others, max(0, 7 - len(distractors))))
        cands = distractors[:7]
        gold_pos = (i % 7) + 1
        cands.insert(gold_pos, gold)

        tasks.append({
            "id": gold.morphism_id,
            "module": mod,
            "api_span": api_span,
            "slot_span": slot_span,
            "open_prompt": open_prompts[i % len(open_prompts)],
            "open_expr": open_bodies[i % len(open_bodies)],
            "prompt": f"Write Python code to: {doc_s}",
            "r0_prefix": f"Task: {doc_s}\nCode: ",
            "r1_prefix": f"Task: {doc_s}\nModule: {mod}\nCode: ",
            "r2_prefix": f"Task: {doc_s}\nAPI: {gold.morphism_id} ({mod})\nTemplate: {gold.code_template}\nCode: ",
            "gold_pos": gold_pos,
            "cand_ids": [c.morphism_id for c in cands],
            "cand_docs": {c.morphism_id: " ".join(str(c.docstring or "").split())[:110] for c in cands},
        })
    return tasks


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_f4_f5() -> Dict[str, Any]:
    from llama_cpp import Llama

    tasks = _build_tasks(16)
    out: List[Dict[str, Any]] = []
    for nm in TARGET_LLMS:
        t0 = time.perf_counter()
        llm = None
        print(f"[F4/F5] evaluating {nm}...", flush=True)
        try:
            mfile = _select_best_gguf_file(str(Path(MODELS_DIR) / "llms" / nm), "cuda", 2048)
            eff_ctx, gpu_layers = _compute_optimal_context_and_gpu_layers(mfile, "cuda", 2048)
            llm = Llama(
                model_path=mfile,
                n_ctx=min(2048, max(1024, eff_ctx)),
                n_gpu_layers=gpu_layers,
                n_batch=256,
                n_threads=max(1, (os.cpu_count() or 4) - 1),
                logits_all=True,
                verbose=False,
            )

            choice_hits = 0
            api_s = {"r0": [], "r1": [], "r2": []}
            rate_toks = {"r0": [], "r1": [], "r2": []}
            slot_s = {"r0": [], "r2": []}
            open_s = []

            for t in tasks:
                pmap, _h = _score_choice_probs(llm, t["prompt"], t["cand_ids"], t["cand_docs"])
                row_ps = [pmap.get(cid, 0.0) for cid in t["cand_ids"]]
                if int(np.argmax(row_ps)) == int(t["gold_pos"]):
                    choice_hits += 1

                for rk in ("r0", "r1", "r2"):
                    pref = t[f"{rk}_prefix"]
                    rate_toks[rk].append(len(llm.tokenize(pref.encode("utf-8"), add_bos=True)))
                    sp, _nt = _sequence_surprisal_bits(llm, pref, t["api_span"])
                    api_s[rk].append(sp)

                for rk in ("r0", "r2"):
                    sp_sl, _nt2 = _sequence_surprisal_bits(llm, t[f"{rk}_prefix"] + t["api_span"], t["slot_span"])
                    slot_s[rk].append(sp_sl)

                op_pref = f"Task: {t['open_prompt']}\nPython expression: "
                sp_op, _nt3 = _sequence_surprisal_bits(llm, op_pref, t["open_expr"])
                open_s.append(sp_op)

            rd = {}
            for rk in ("r0", "r1", "r2"):
                pak = compute_pass_at_k_ceiling(api_s[rk], k_values=(1, 4, 8, 16))
                rd[rk] = {
                    "mean_prompt_tokens": round(float(np.mean(rate_toks[rk])), 1),
                    "mean_api_surprisal_bits": round(float(np.mean(api_s[rk])), 3),
                    "api_pass_at_k": {str(k): round(v, 4) for k, v in pak.pass_at_k.items()},
                }
            pak_open = compute_pass_at_k_ceiling(open_s, k_values=(1, 4, 8, 16))
            rec = {
                "model": nm,
                "status": "ok",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "choice_top1": round(choice_hits / float(len(tasks)), 4),
                "rate_distortion_api": rd,
                "slot_surprisal_r0_bits": round(float(np.mean(slot_s["r0"])), 3),
                "slot_surprisal_r2_bits": round(float(np.mean(slot_s["r2"])), 3),
                "open_expr_surprisal_bits": round(float(np.mean(open_s)), 3),
                "open_expr_pass_at_k": {str(k): round(v, 4) for k, v in pak_open.pass_at_k.items()},
            }
            out.append(rec)
            print(
                f"  -> OK ch={rec['choice_top1']:.2f} "
                f"API_Pass@1={rd['r0']['api_pass_at_k']['1']:.3f}->{rd['r1']['api_pass_at_k']['1']:.3f}->{rd['r2']['api_pass_at_k']['1']:.3f} "
                f"API_Pass@8={rd['r0']['api_pass_at_k']['8']:.3f}->{rd['r2']['api_pass_at_k']['8']:.3f} "
                f"Open_Pass@8={rec['open_expr_pass_at_k']['8']:.3f}",
                flush=True,
            )
        except Exception as exc:
            out.append({"model": nm, "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
            print(f"  -> SKIP {nm}: {exc}", flush=True)
        finally:
            if llm is not None:
                del llm
            _release_gpu()

    return {"n_tasks": len(tasks), "models": out}


if __name__ == "__main__":
    print(json.dumps(run_f4_f5(), indent=2))
