#!/usr/bin/env python3
"""
experiments/info_theory/exp2_reranker_and_decision_models.py

Phase M7 — Experiment 2: Evaluates local cross-encoder rerankers (`jina-reranker-v3.5`)
and System-One decision models (`valen-decision-1.5-2b`, `laya`) sequentially on an
80-query hard slice (top-8 candidate pool from Exp 1's `best_embedder`) plus the
30 real INTERNAL_FULL_TASKS vs 9 OOD/boundary prompts:
  - Rerank / Decision Top-1, Top-5, MRR vs. dense baseline
  - InfoNCE Mutual Information (bits) & exact bit gain Delta I over dense top-8
  - Rescues vs. regressions (orthogonal error correction)
  - OOD Fisher Information & JS divergence (bits)
  - Brier score & ECE calibration
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_embedders_fano_capacity import _cache_key, _try_load_cache, build_shared_dataset
from inference import MODELS_DIR
from optimization.info_theory import (
    compute_fisher_info_boundary,
    estimate_infonce_mutual_info,
)
from reranker import LocalReranker, get_available_decision_models, get_available_rerankers

OUT_DIR = Path(__file__).resolve().parent


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _ece_and_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return 0.0, 0.0
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        mask = (p >= edges[b]) & (p < (edges[b + 1] if b < n_bins - 1 else 1.01))
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(p.size)) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return float(brier), float(ece)


def _score_model(
    model_path: str,
    model_name: str,
    q_texts: List[str],
    cand_docs_per_q: List[List[str]],
    in_pairs: List[Tuple[str, str]],
    ood_pairs: List[Tuple[str, str]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rr = None
    last_exc: Optional[Exception] = None
    for dev in ("cuda", "cpu"):
        try:
            rr = LocalReranker(model_name_or_path=model_path, device=dev)
            if getattr(rr, "model", None) is not None:
                print(f"  [exp2] loaded {model_name} on {dev}", flush=True)
                break
        except Exception as exc:
            last_exc = exc
            rr = None
            _release_gpu()
    if rr is None:
        raise RuntimeError(f"Could not load {model_name}: {last_exc}")

    try:
        items = list(zip(q_texts, cand_docs_per_q))
        raw_lists = rr.score_batch(items)
        S_pool = np.asarray(raw_lists, dtype=np.float64)
        in_sc = np.array([float(rr.score_documents(q, [d])[0]) for q, d in in_pairs], dtype=np.float64)
        ood_sc = np.array([float(rr.score_documents(q, [d])[0]) for q, d in ood_pairs], dtype=np.float64)
    finally:
        if hasattr(rr, "model"):
            del rr.model
        del rr
        _release_gpu()
    return S_pool, in_sc, ood_sc


def run_exp2(best_embedder: Optional[str] = None) -> Dict[str, Any]:
    os.environ.setdefault("STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE", "1")
    exp1_path = OUT_DIR / "results_exp1_embedders.json"
    if not best_embedder and exp1_path.exists():
        best_embedder = json.loads(exp1_path.read_text(encoding="utf-8")).get("best_embedder")
    if not best_embedder:
        best_embedder = "embeddinggemma-2"

    morphisms, docs, _sigs, q_idxs, q_texts, in_prompts, ood_prompts = build_shared_dataset()
    E_d = _try_load_cache(_cache_key(best_embedder, "morphs", "document", docs), len(docs))
    E_q = _try_load_cache(_cache_key(best_embedder, "hardq", "query", q_texts), len(q_texts))
    E_i = _try_load_cache(_cache_key(best_embedder, "in_bench", "query", in_prompts), len(in_prompts))
    E_o = _try_load_cache(_cache_key(best_embedder, "ood_bench", "query", ood_prompts), len(ood_prompts))
    if E_d is None or E_q is None or E_i is None or E_o is None:
        raise RuntimeError(f"Cached embeddings for {best_embedder} missing — run exp1 first.")

    # Select 80 queries where gold lies in dense top-8 (measures reranking & calibration cleanly)
    # Plus include a few harder ones if fewer than 80
    sims = E_q @ E_d.T
    eval_q_indices: List[int] = []
    pool_ids: List[List[int]] = []
    gold_pos_in_pool: List[int] = []
    for qi, gold_i in enumerate(q_idxs):
        row = sims[qi]
        top8 = np.argsort(-row)[:8].tolist()
        if gold_i in top8:
            eval_q_indices.append(qi)
            pool_ids.append(top8)
            gold_pos_in_pool.append(top8.index(gold_i))
        if len(eval_q_indices) >= 80:
            break

    n_ev = len(eval_q_indices)
    dense_mat = np.array([[float(sims[qi, j]) for j in pids] for qi, pids in zip(eval_q_indices, pool_ids)], dtype=np.float64)
    dense_mi = estimate_infonce_mutual_info(dense_mat, true_indices=gold_pos_in_pool)
    dense_top1_hits = [1 if int(np.argmax(dense_mat[i])) == gold_pos_in_pool[i] else 0 for i in range(n_ev)]
    dense_mrr = float(np.mean([1.0 / (float(np.sum(dense_mat[i] > dense_mat[i, gold_pos_in_pool[i]])) + 1.0) for i in range(n_ev)]))
    dense_in_sc = np.max(E_i @ E_d.T, axis=1)
    dense_ood_sc = np.max(E_o @ E_d.T, axis=1)
    d_fb = compute_fisher_info_boundary(dense_in_sc, dense_ood_sc, 0.5 * (float(np.mean(dense_in_sc)) + float(np.mean(dense_ood_sc))))

    ev_q_texts = [q_texts[qi] for qi in eval_q_indices]
    ev_cand_docs = [[docs[j] for j in pids] for pids in pool_ids]
    in_pairs = [(p, docs[int(np.argmax(E_i[k] @ E_d.T))]) for k, p in enumerate(in_prompts)]
    ood_pairs = [(p, docs[int(np.argmax(E_o[k] @ E_d.T))]) for k, p in enumerate(ood_prompts)]

    candidates: List[Tuple[str, str, str]] = []
    for nm in get_available_rerankers():
        candidates.append((nm, "reranker", os.path.join(MODELS_DIR, "rerankers", nm)))
    for nm in get_available_decision_models():
        candidates.append((nm, "decision_model", os.path.join(MODELS_DIR, "decision_models", nm)))

    models_out: List[Dict[str, Any]] = []
    for nm, kind, mpath in candidates:
        t0 = time.perf_counter()
        print(f"[exp2] evaluating {kind}={nm}...", flush=True)
        try:
            S_pool, in_sc, ood_sc = _score_model(mpath, nm, ev_q_texts, ev_cand_docs, in_pairs, ood_pairs)
            mi_r = estimate_infonce_mutual_info(S_pool, true_indices=gold_pos_in_pool)
            t1_hits = [1 if int(np.argmax(S_pool[i])) == gold_pos_in_pool[i] else 0 for i in range(n_ev)]
            t5_hits = [
                1 if int(np.sum(S_pool[i] > S_pool[i, gold_pos_in_pool[i]])) < 5 else 0
                for i in range(n_ev)
            ]
            mrr = float(np.mean([1.0 / (float(np.sum(S_pool[i] > S_pool[i, gold_pos_in_pool[i]])) + 1.0) for i in range(n_ev)]))
            rescues = sum(1 for d, r in zip(dense_top1_hits, t1_hits) if d == 0 and r == 1)
            regressions = sum(1 for d, r in zip(dense_top1_hits, t1_hits) if d == 1 and r == 0)

            tau_mid = 0.5 * (float(np.mean(in_sc)) + float(np.mean(ood_sc)))
            fb = compute_fisher_info_boundary(in_sc, ood_sc, tau_mid)

            # Calibration on flattened candidate pool
            flat_y = np.zeros(S_pool.shape, dtype=np.float64)
            for i, g in enumerate(gold_pos_in_pool):
                flat_y[i, g] = 1.0
            # Min-max or direct [0,1] clamping
            flat_p = S_pool.copy()
            if float(np.min(flat_p)) < 0.0 or float(np.max(flat_p)) > 1.0:
                flat_p = 1.0 / (1.0 + np.exp(-np.clip(flat_p, -20.0, 20.0)))
            brier, ece = _ece_and_brier(flat_p.ravel(), flat_y.ravel())

            rec = {
                "model": nm,
                "kind": kind,
                "status": "ok",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "top1": round(float(np.mean(t1_hits)), 4),
                "top5": round(float(np.mean(t5_hits)), 4),
                "mrr": round(mrr, 4),
                "infonce_mi_bits": round(mi_r.mi_bits, 4),
                "delta_mi_bits_vs_dense": round(mi_r.mi_bits - dense_mi.mi_bits, 4),
                "rescues_over_dense": int(rescues),
                "regressions_vs_dense": int(regressions),
                "net_top1_gain": int(rescues - regressions),
                "ood_fisher_info": round(fb.fisher_info_at_tau, 2),
                "ood_js_bits": round(fb.js_divergence_bits, 4),
                "brier": round(brier, 4),
                "ece": round(ece, 4),
            }
            models_out.append(rec)
            print(
                f"  -> OK Top1={rec['top1']:.3f} (dense={np.mean(dense_top1_hits):.3f}) "
                f"dMI={rec['delta_mi_bits_vs_dense']:+.3f}b rescues={rescues} reg={regressions} JS={rec['ood_js_bits']:.3f}b",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "model": nm,
                "kind": kind,
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            models_out.append(err_rec)
            print(f"  -> SKIP {nm}: {err_rec['error']}", flush=True)

    payload = {
        "base_embedder": best_embedder,
        "n_eval_queries": n_ev,
        "pool_size": 8,
        "dense_top8_baseline": {
            "top1": round(float(np.mean(dense_top1_hits)), 4),
            "mrr": round(dense_mrr, 4),
            "infonce_mi_bits": round(dense_mi.mi_bits, 4),
            "ood_fisher_info": round(d_fb.fisher_info_at_tau, 2),
            "ood_js_bits": round(d_fb.js_divergence_bits, 4),
        },
        "models": models_out,
    }
    (OUT_DIR / "results_exp2_rerank_decision.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_exp2(), indent=2))
