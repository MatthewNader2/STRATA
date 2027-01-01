#!/usr/bin/env python3
"""
experiments/info_theory/exp3_llms_capacity_gbnf_and_passk.py

Phase M7 — Experiment 3: Evaluates ALL 6 local GGUF LLMs (0.5B -> 7B) sequentially
on a fixed deterministic 20-task canonical ground-truth suite drawn directly from
`modules/universe.db`:
  1. Constrained 1-token choice selection (`score_choices` over 8 morphisms, gold
     placed at rotating non-zero index to eliminate position bias) -> Top-1 accuracy,
     InfoNCE MI (bits), and constrained entropy H_choice (bits).
  2. GBNF / Choice Entropy Reduction vs. unconstrained first-token entropy H_free (bits).
  3. Exact teacher-forced ground-truth sequence surprisal -log2 p_theta(y* | x) (bits)
     under PURE prompting vs. STRATA-GUIDED prompting (retrieved morphism cards).
  4. Exact theoretical Pass@K ceiling (K = 1, 4, 8, 16) + hard capacity floor fraction.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference import (
    MODELS_DIR,
    _compute_optimal_context_and_gpu_layers,
    _extract_first_token_top_logprobs,
    _map_label_logprobs_to_probs,
    _select_best_gguf_file,
)
from optimization.info_theory import (
    compute_gbnf_entropy_reduction,
    compute_pass_at_k_ceiling,
    estimate_infonce_mutual_info,
)
from universe_db import load_compiled_universe

OUT_DIR = Path(__file__).resolve().parent


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _instantiate_tmpl(tmpl: str) -> str:
    """Replace `{slot}` placeholders cleanly with neutral identifiers for canonical surprisal eval."""
    import re
    s = str(tmpl or "").strip()
    if not s:
        return "result"
    idx = [0]

    def _sub(m):
        nm = m.group(1).strip()
        idx[0] += 1
        return nm if nm.isidentifier() else f"x_{idx[0]}"

    s = re.sub(r"\{([^{}:!]+)(?:[^{}]*)\}", _sub, s)
    return s.strip()


def _build_canonical_tasks(n_tasks: int = 20) -> List[Dict[str, Any]]:
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    morphs = [m for m in compiled.morphisms if getattr(m, "code_template", None) and getattr(m, "docstring", None)]
    by_mod: Dict[str, List[Any]] = {}
    for m in morphs:
        by_mod.setdefault(str(m.module_name).lower(), []).append(m)
    rng = random.Random(42)
    mods = sorted(by_mod.keys())

    tasks: List[Dict[str, Any]] = []
    # Pick 12 single-step tasks spanning diverse modules
    used_ids: set[str] = set()
    for i in range(12):
        mod = mods[i % len(mods)]
        pool = [m for m in by_mod[mod] if m.morphism_id not in used_ids]
        if not pool:
            continue
        gold = pool[i % len(pool)]
        used_ids.add(gold.morphism_id)
        # 7 same-module / cross-module distractors
        distractors = [m for m in by_mod[mod] if m.morphism_id != gold.morphism_id][:4]
        other_pool = [m for m in morphs if str(m.module_name).lower() != mod and m.morphism_id != gold.morphism_id]
        distractors.extend(rng.sample(other_pool, max(0, 7 - len(distractors))))
        cands = distractors[:7]
        gold_pos = (i % 7) + 1  # rotating non-zero index 1..7
        cands.insert(gold_pos, gold)

        gold_code = _instantiate_tmpl(gold.code_template)
        doc_short = " ".join(str(gold.docstring).split())[:180]
        tasks.append({
            "id": f"single_{i}_{gold.morphism_id}",
            "kind": "single",
            "module": mod,
            "prompt": f"Write Python code to: {doc_short}",
            "gold_id": gold.morphism_id,
            "gold_pos": gold_pos,
            "gold_code": gold_code,
            "cand_ids": [c.morphism_id for c in cands],
            "cand_docs": {c.morphism_id: " ".join(str(c.docstring).split())[:120] for c in cands},
            "strata_context": f"Selected API: {gold.morphism_id} ({mod})\nTemplate: {gold.code_template}\nDoc: {doc_short}",
        })

    # Pick 8 two-step compositions from same module
    for i in range(8):
        mod = mods[(i + 2) % len(mods)]
        pool = [m for m in by_mod[mod] if m.morphism_id not in used_ids]
        if len(pool) < 2:
            pool = by_mod[mod][:2]
        m1, m2 = pool[0], pool[1]
        c1 = _instantiate_tmpl(m1.code_template)
        c2 = _instantiate_tmpl(m2.code_template)
        gold_code = f"step1 = {c1}\nstep2 = {c2}"
        d1 = " ".join(str(m1.docstring).split())[:110]
        d2 = " ".join(str(m2.docstring).split())[:110]
        distractors = [m for m in by_mod[mod] if m.morphism_id not in (m1.morphism_id, m2.morphism_id)][:4]
        other_pool = [m for m in morphs if str(m.module_name).lower() != mod]
        distractors.extend(rng.sample(other_pool, max(0, 7 - len(distractors))))
        cands = distractors[:7]
        gold_pos = ((i + 3) % 7) + 1
        cands.insert(gold_pos, m1)

        tasks.append({
            "id": f"chain_{i}_{m1.morphism_id}",
            "kind": "two_step",
            "module": mod,
            "prompt": f"First {d1}; then {d2}. Return step2.",
            "gold_id": m1.morphism_id,
            "gold_pos": gold_pos,
            "gold_code": gold_code,
            "cand_ids": [c.morphism_id for c in cands],
            "cand_docs": {c.morphism_id: " ".join(str(c.docstring).split())[:120] for c in cands},
            "strata_context": (
                f"Step 1 API: {m1.morphism_id} — template: {m1.code_template}\n"
                f"Step 2 API: {m2.morphism_id} — template: {m2.code_template}"
            ),
        })
    return tasks[:n_tasks]


def _entropy_from_top_logprobs(top_lps: Dict[str, float]) -> float:
    """Compute Shannon entropy (bits) from top-K token logprobs + conservative tail bucket."""
    if not top_lps:
        return 0.0
    ps = [math.exp(max(-50.0, float(lp))) for lp in top_lps.values()]
    s = sum(ps)
    tail = max(0.0, 1.0 - s)
    h = 0.0
    for p in ps:
        if p > 1e-12:
            h -= p * math.log2(p)
    if tail > 1e-9:
        # Spread tail mass conservatively over remaining vocab (>= 16 tokens)
        h -= tail * math.log2(tail / 16.0)
    return max(0.0, float(h))


def _sequence_surprisal_bits(llm: Any, prefix: str, target: str) -> Tuple[float, int]:
    """
    Compute exact teacher-forced sequence surprisal -log2 p_theta(target | prefix)
    using llama.cpp `eval` + `scores` (guaranteed build-independent across llama-cpp-python).
    """
    toks_pref = llm.tokenize(prefix.encode("utf-8"), add_bos=True)
    toks_full = llm.tokenize((prefix + target).encode("utf-8"), add_bos=True)
    # Find target suffix start (at least 1 token)
    start = len(toks_pref)
    if start >= len(toks_full):
        toks_tgt = llm.tokenize(target.encode("utf-8"), add_bos=False)
        if not toks_tgt:
            return 0.0, 0
        toks_full = toks_pref + toks_tgt
        start = len(toks_pref)

    # Cap length safely to stay inside n_ctx=2048
    if len(toks_full) > 1900:
        overflow = len(toks_full) - 1900
        toks_full = toks_full[overflow:]
        start = max(1, start - overflow)

    llm.reset()
    llm.eval(toks_full)
    inv_ln2 = 1.0 / math.log(2.0)
    total_surp = 0.0
    n_tok = 0
    for pos in range(start, len(toks_full)):
        logits = np.asarray(llm.scores[pos - 1], dtype=np.float64)
        logits = logits - float(np.max(logits))
        lse = float(np.log(np.sum(np.exp(logits))))
        tgt_id = int(toks_full[pos])
        logp_nats = float(logits[tgt_id]) - lse
        total_surp += -logp_nats * inv_ln2
        n_tok += 1
    return float(total_surp), n_tok


def _first_token_free_entropy_bits(llm: Any, prompt_text: str) -> float:
    toks = llm.tokenize(prompt_text.encode("utf-8"), add_bos=True)
    if len(toks) > 1900:
        toks = toks[-1900:]
    llm.reset()
    llm.eval(toks)
    logits = np.asarray(llm.scores[len(toks) - 1], dtype=np.float64)
    logits = logits - float(np.max(logits))
    probs = np.exp(logits - float(np.log(np.sum(np.exp(logits)))))
    nz = probs[probs > 1e-15]
    return float(-np.sum(nz * np.log2(nz)))


def _score_choice_probs(llm: Any, prompt: str, cand_ids: List[str], cand_docs: Dict[str, str]) -> Tuple[Dict[str, float], float]:
    labels = [chr(ord("A") + i) for i in range(len(cand_ids))]
    label_to_cid = dict(zip(labels, cand_ids))
    opts = "\n".join(f"{lbl}) {cid} — {cand_docs.get(cid, '')[:100]}" for lbl, cid in zip(labels, cand_ids))
    text = (
        f"Select the single best operation ({labels[0]}-{labels[-1]}). Reply with ONLY the capital letter.\n"
        f"Goal: {prompt}\nOptions:\n{opts}\nAnswer:"
    )
    toks = llm.tokenize(text.encode("utf-8"), add_bos=True)
    if len(toks) > 1900:
        toks = toks[-1900:]
    llm.reset()
    llm.eval(toks)
    logits = np.asarray(llm.scores[len(toks) - 1], dtype=np.float64)
    # Extract logprobs over exact single-token letter labels (both bare "A" and space-prefixed " A")
    label_logits: List[float] = []
    for lbl in labels:
        ids_a = llm.tokenize(lbl.encode("utf-8"), add_bos=False)
        ids_sa = llm.tokenize((" " + lbl).encode("utf-8"), add_bos=False)
        best_l = -1e9
        for cand_toks in (ids_a, ids_sa):
            if len(cand_toks) == 1:
                best_l = max(best_l, float(logits[int(cand_toks[0])]))
        label_logits.append(best_l)
    arr = np.asarray(label_logits, dtype=np.float64)
    arr = arr - float(np.max(arr))
    ps = np.exp(arr)
    ps /= float(np.sum(ps))
    nz = ps[ps > 1e-15]
    h_choice = float(-np.sum(nz * np.log2(nz)))
    return {cid: float(ps[i]) for i, cid in enumerate(cand_ids)}, h_choice


def run_exp3() -> Dict[str, Any]:
    from llama_cpp import Llama

    llms_dir = Path(MODELS_DIR) / "llms"
    model_names = sorted(d.name for d in llms_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    tasks = _build_canonical_tasks(20)
    print(f"[exp3] {len(model_names)} local LLMs x {len(tasks)} canonical tasks", flush=True)

    results: List[Dict[str, Any]] = []
    for nm in model_names:
        t0 = time.perf_counter()
        print(f"[exp3] evaluating LLM={nm}...", flush=True)
        llm = None
        try:
            llm_dir = str(llms_dir / nm)
            mfile = _select_best_gguf_file(llm_dir, "cuda", 2048)
            eff_ctx, gpu_layers = _compute_optimal_context_and_gpu_layers(mfile, "cuda", 2048)
            n_threads = max(1, (os.cpu_count() or 4) - 1)
            llm = Llama(
                model_path=mfile,
                n_ctx=min(2048, max(1024, eff_ctx)),
                n_gpu_layers=gpu_layers,
                n_batch=256,
                n_threads=n_threads,
                logits_all=True,
                verbose=False,
            )

            choice_hits = 0
            choice_mat = np.zeros((len(tasks), 8), dtype=np.float64)
            gold_positions: List[int] = []
            free_entropies: List[float] = []
            choice_entropies: List[float] = []
            surp_pure: List[float] = []
            surp_strata: List[float] = []
            tok_counts: List[int] = []

            for ti, task in enumerate(tasks):
                # 1. Constrained 1-token choice
                probs_map, h_ch = _score_choice_probs(llm, task["prompt"], task["cand_ids"], task["cand_docs"])
                choice_entropies.append(h_ch)
                row_ps = [probs_map.get(cid, 0.0) for cid in task["cand_ids"]]
                choice_mat[ti] = row_ps
                gold_positions.append(int(task["gold_pos"]))
                if int(np.argmax(row_ps)) == int(task["gold_pos"]):
                    choice_hits += 1

                # 2. Unconstrained first-token entropy (full vocabulary Shannon entropy!)
                pure_pref = f"Task: {task['prompt']}\nPython code:\n```python\n"
                strata_pref = (
                    f"Task: {task['prompt']}\n{task['strata_context']}\nPython code:\n```python\n"
                )
                h_free = _first_token_free_entropy_bits(llm, pure_pref)
                free_entropies.append(h_free)

                # 3. Exact teacher-forced surprisal (Pure vs STRATA-Guided)
                sp, nt = _sequence_surprisal_bits(llm, pure_pref, task["gold_code"])
                ss, _nt2 = _sequence_surprisal_bits(llm, strata_pref, task["gold_code"])
                surp_pure.append(sp)
                surp_strata.append(ss)
                tok_counts.append(max(1, nt))

            gbnf_gain = compute_gbnf_entropy_reduction(free_entropies, choice_entropies)
            ch_mi = estimate_infonce_mutual_info(np.log(np.maximum(1e-9, choice_mat)), true_indices=gold_positions)
            pak_pure = compute_pass_at_k_ceiling(surp_pure, k_values=(1, 4, 8, 16))
            pak_strata = compute_pass_at_k_ceiling(surp_strata, k_values=(1, 4, 8, 16))

            rec = {
                "model": nm,
                "status": "ok",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "gguf_file": Path(mfile).name,
                "gpu_layers": int(gpu_layers),
                "n_tasks": len(tasks),
                "choice_top1": round(choice_hits / float(max(1, len(tasks))), 4),
                "choice_infonce_mi_bits": round(ch_mi.mi_bits, 4),
                "mean_free_entropy_bits": round(float(np.mean(free_entropies)), 4),
                "mean_choice_entropy_bits": round(float(np.mean(choice_entropies)), 4),
                "gbnf_bits_saved_per_tok": round(gbnf_gain.mean_bits_saved_per_token, 4),
                "gbnf_reduction_ratio": round(gbnf_gain.reduction_ratio, 4),
                "mean_surprisal_pure_bits": round(float(np.mean(surp_pure)), 3),
                "mean_surprisal_strata_bits": round(float(np.mean(surp_strata)), 3),
                "strata_context_bit_gain": round(float(np.mean(surp_pure) - np.mean(surp_strata)), 3),
                "mean_ppl_pure": round(float(2.0 ** (float(np.sum(surp_pure)) / float(max(1, np.sum(tok_counts))))), 3),
                "mean_ppl_strata": round(float(2.0 ** (float(np.sum(surp_strata)) / float(max(1, np.sum(tok_counts))))), 3),
                "pass_at_k_pure": {str(k): round(v, 4) for k, v in pak_pure.pass_at_k.items()},
                "pass_at_k_strata": {str(k): round(v, 4) for k, v in pak_strata.pass_at_k.items()},
                "hard_floor_pure": round(pak_pure.hard_floor_fraction, 4),
                "hard_floor_strata": round(pak_strata.hard_floor_fraction, 4),
            }
            results.append(rec)
            print(
                f"  -> OK ch_Top1={rec['choice_top1']:.2f} H_free={rec['mean_free_entropy_bits']:.2f}b->"
                f"H_ch={rec['mean_choice_entropy_bits']:.2f}b ({rec['gbnf_reduction_ratio']*100:.0f}% cut) "
                f"Surp={rec['mean_surprisal_pure_bits']:.1f}->{rec['mean_surprisal_strata_bits']:.1f}b "
                f"Pass@1={rec['pass_at_k_pure']['1']:.3f}->{rec['pass_at_k_strata']['1']:.3f} "
                f"Pass@8={rec['pass_at_k_pure']['8']:.3f}->{rec['pass_at_k_strata']['8']:.3f}",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "model": nm,
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            results.append(err_rec)
            print(f"  -> SKIP {nm}: {err_rec['error']}", flush=True)
        finally:
            if llm is not None:
                del llm
            _release_gpu()

    payload = {"n_tasks": len(tasks), "models": results}
    (OUT_DIR / "results_exp3_llms.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_exp3(), indent=2))
