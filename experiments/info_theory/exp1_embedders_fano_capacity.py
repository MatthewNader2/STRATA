#!/usr/bin/env python3
"""
experiments/info_theory/exp1_embedders_fano_capacity.py

Phase M7 — Experiment 1: Evaluates ALL local embedders sequentially on
`modules/universe.db` (1,401 real morphisms, 300 hard paraphrased queries with
module & ID tokens stripped, 30 real INTERNAL_FULL_TASKS, and 9 OOD prompts):
  - Vendi semantic volume V_sem & crowding density rho = N / V_sem
  - Temperature-optimized InfoNCE Mutual Information I(Q; M) (bits)
  - Fano theoretical Top-1 ceiling vs. observed Top-1 / Top-5 / MRR
  - Held-out Riemannian Metric Separation (fit strictly on morphisms + signatures)
  - Fisher Information & JS divergence at conformal OOD refusal boundary
  - Optimal active sub-volume V* (alpha=0.04) & OOD/In V_eff ratio
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.suites import (
    HONEST_BOUNDARY_TASKS,
    INTERNAL_FULL_TASKS,
    V2_WRONG_DOMAIN_TASKS,
)
from inference import MODELS_DIR, ModelManager, _discover_local_embedders
from optimization.info_theory import (
    compute_fisher_info_boundary,
    estimate_infonce_mutual_info,
)
from optimization.metric_opt import fit_type_aware_riemannian_metric
from optimization.retrieval_opt import (
    calibrate_beta_from_margin_target,
    compute_vendi_semantic_volume,
    solve_optimal_active_volume,
)
from universe_db import load_compiled_universe

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / ".cache"
VOL_CACHE_DIR = ROOT / "experiments" / "volume_calculus" / ".cache"


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) >= 2]


def _hard_paraphrase_query(m: Any, rng: random.Random) -> str:
    doc = str(getattr(m, "docstring", "") or "").strip()
    mod_toks = set(_tokenize(str(getattr(m, "module_name", "") or "")))
    id_toks = set(_tokenize(str(getattr(m, "morphism_id", "") or "")))
    banned = mod_toks | id_toks | {
        "the", "and", "for", "with", "from", "into", "that", "this", "are", "was",
        "returns", "return", "input", "output", "value", "values", "given", "using",
        "object", "creates", "create", "computes", "compute", "performs", "perform",
    }
    raw_toks = _tokenize(doc)
    hard_pool = [t for t in raw_toks if len(t) >= 3 and t not in banned]
    if len(hard_pool) < 2:
        hard_pool = [t for t in raw_toks if len(t) >= 3 and t not in mod_toks]
    if not hard_pool:
        hard_pool = [t for t in _tokenize(str(getattr(m, "morphism_id", "") or "")) if t not in mod_toks] or raw_toks
    unique_pool = list(dict.fromkeys(hard_pool))
    k_keep = min(len(unique_pool), rng.randint(2, 4)) if len(unique_pool) >= 2 else len(unique_pool)
    keep = rng.sample(unique_pool, k_keep) if k_keep > 0 else unique_pool
    return " ".join(keep)


def _norm_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.maximum(1e-12, np.linalg.norm(arr, axis=1, keepdims=True))
    return arr / norms


def _cache_key(emb_name: str, tag: str, mode: str, texts: Sequence[str]) -> str:
    h = hashlib.sha256((emb_name + "|" + mode + "|" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    return f"{emb_name}_{tag}_{mode}_{h}.npy"


def _try_load_cache(fname: str, expected_n: int) -> Optional[np.ndarray]:
    for cdir in (CACHE_DIR, VOL_CACHE_DIR):
        p = cdir / fname
        if p.exists():
            arr = np.load(p).astype(np.float64)
            if arr.ndim == 2 and arr.shape[0] == expected_n:
                return _norm_rows(arr)
    return None


def _save_cache(fname: str, arr: np.ndarray) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CACHE_DIR / fname, arr.astype(np.float32))


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _embed_sentence_transformer(
    emb_name: str,
    docs: List[str],
    q_texts: List[str],
    in_prompts: List[str],
    ood_prompts: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_d = _cache_key(emb_name, "morphs", "document", docs)
    f_q = _cache_key(emb_name, "hardq", "query", q_texts)
    f_i = _cache_key(emb_name, "in_bench", "query", in_prompts)
    f_o = _cache_key(emb_name, "ood_bench", "query", ood_prompts)

    E_d = _try_load_cache(f_d, len(docs))
    E_q = _try_load_cache(f_q, len(q_texts))
    E_i = _try_load_cache(f_i, len(in_prompts))
    E_o = _try_load_cache(f_o, len(ood_prompts))
    if E_d is not None and E_q is not None and E_i is not None and E_o is not None:
        return E_d, E_q, E_i, E_o

    mgr = ModelManager.get_instance()
    loaded = False
    last_exc: Optional[Exception] = None
    for dev in ("cuda", "cpu"):
        try:
            mgr._load_embedder(emb_name, dev)
            if mgr.has_embedder():
                loaded = True
                break
        except Exception as exc:
            last_exc = exc
            _release_gpu()
    if not loaded:
        raise RuntimeError(f"Failed to load {emb_name}: {last_exc}")

    try:
        if E_d is None:
            E_d = _norm_rows(np.asarray(mgr.get_embeddings(docs, mode="document"), dtype=np.float64))
            _save_cache(f_d, E_d)
        if E_q is None:
            E_q = _norm_rows(np.asarray(mgr.get_embeddings(q_texts, mode="query"), dtype=np.float64))
            _save_cache(f_q, E_q)
        if E_i is None:
            E_i = _norm_rows(np.asarray(mgr.get_embeddings(in_prompts, mode="query"), dtype=np.float64))
            _save_cache(f_i, E_i)
        if E_o is None:
            E_o = _norm_rows(np.asarray(mgr.get_embeddings(ood_prompts, mode="query"), dtype=np.float64))
            _save_cache(f_o, E_o)
    finally:
        try:
            mgr.cleanup(release_reranker=True)
        except Exception:
            pass
        mgr.embedder = None
        _release_gpu()
    return E_d, E_q, E_i, E_o


def _embed_gguf(
    emb_name: str,
    gguf_path: Path,
    docs: List[str],
    q_texts: List[str],
    in_prompts: List[str],
    ood_prompts: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_d = _cache_key(emb_name, "morphs", "document", docs)
    f_q = _cache_key(emb_name, "hardq", "query", q_texts)
    f_i = _cache_key(emb_name, "in_bench", "query", in_prompts)
    f_o = _cache_key(emb_name, "ood_bench", "query", ood_prompts)

    E_d = _try_load_cache(f_d, len(docs))
    E_q = _try_load_cache(f_q, len(q_texts))
    E_i = _try_load_cache(f_i, len(in_prompts))
    E_o = _try_load_cache(f_o, len(ood_prompts))
    if E_d is not None and E_q is not None and E_i is not None and E_o is not None:
        return E_d, E_q, E_i, E_o

    from llama_cpp import Llama
    llm = Llama(
        model_path=str(gguf_path),
        embedding=True,
        n_ctx=512,
        n_gpu_layers=-1,
        verbose=False,
    )

    def _encode_batch(texts: List[str]) -> np.ndarray:
        out: List[np.ndarray] = []
        for t in texts:
            t_cut = str(t or "")[:800] or "empty"
            raw = llm.create_embedding(t_cut)
            vec = raw["data"][0]["embedding"]
            # Handle token-level 2D embeddings via last-token / mean pooling safely
            va = np.asarray(vec, dtype=np.float64)
            if va.ndim == 2:
                va = np.mean(va, axis=0)
            out.append(va)
        return _norm_rows(np.vstack(out))

    try:
        if E_d is None:
            E_d = _encode_batch(docs)
            _save_cache(f_d, E_d)
        if E_q is None:
            E_q = _encode_batch(q_texts)
            _save_cache(f_q, E_q)
        if E_i is None:
            E_i = _encode_batch(in_prompts)
            _save_cache(f_i, E_i)
        if E_o is None:
            E_o = _encode_batch(ood_prompts)
            _save_cache(f_o, E_o)
    finally:
        del llm
        _release_gpu()
    return E_d, E_q, E_i, E_o


def _rank_metrics(sims: np.ndarray, true_indices: Sequence[int]) -> Tuple[float, float, float]:
    t1 = t5 = 0
    mrr = 0.0
    y = list(true_indices)
    for i, gold in enumerate(y):
        row = sims[i]
        pos = int(np.sum(row > row[gold])) + 1
        if pos == 1:
            t1 += 1
        if pos <= 5:
            t5 += 1
        mrr += 1.0 / float(pos)
    n = float(max(1, len(y)))
    return t1 / n, t5 / n, mrr / n


def _optimal_veff_alpha04(sims: np.ndarray, true_indices: Sequence[int]) -> Tuple[float, float, float]:
    b_lo = calibrate_beta_from_margin_target(sims[:40], target_mean_v_eff=180.0, beta_bounds=(0.2, 2000.0))
    b_hi = calibrate_beta_from_margin_target(sims[:40], target_mean_v_eff=1.25, beta_bounds=(0.2, 2000.0))
    if b_hi <= b_lo:
        b_lo, b_hi = 1.0, 200.0
    betas = np.geomspace(b_lo, b_hi, 20)
    rows = []
    for b in betas:
        bf = float(b)
        vs, hits = [], []
        for i, gold in enumerate(true_indices):
            s = sims[i]
            av = solve_optimal_active_volume(s, beta=bf, min_k=1, max_k=len(s))
            vs.append(av.v_eff)
            k_act = max(1, min(len(s), int(math.ceil(av.v_eff))))
            top_k = np.argpartition(-s, k_act - 1)[:k_act] if k_act < len(s) else np.arange(len(s))
            hits.append(1.0 if gold in top_k else 0.0)
        mv = float(np.mean(vs))
        mc = float(np.mean(hits))
        acc = mc / (1.0 + 0.04 * max(0.0, mv - 1.0))
        rows.append((mv, acc, bf))
    rows.sort(key=lambda x: x[0])
    u_rows = [rows[0]]
    for r in rows[1:]:
        if r[0] > u_rows[-1][0] + 1e-6:
            u_rows.append(r)
    if len(u_rows) < 4:
        best = max(u_rows, key=lambda x: x[1])
        return best[0], best[1], best[2]
    vs_u = np.array([r[0] for r in u_rows])
    as_u = np.array([r[1] for r in u_rows])
    spl = PchipInterpolator(vs_u, as_u)
    vg = np.geomspace(max(1.0, float(vs_u[0])), float(vs_u[-1]), 120)
    ag = spl(vg)
    s_idx = int(np.argmax(ag))
    v_star = float(vg[s_idx])
    a_star = float(ag[s_idx])
    b_star = min(rows, key=lambda x: abs(x[0] - v_star))[2]
    return v_star, a_star, b_star


def build_shared_dataset():
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    morphisms = list(compiled.morphisms)
    docs = [f"{m.module_name} {m.morphism_id} {getattr(m, 'docstring', '') or ''}" for m in morphisms]
    sigs = [
        f"{str(m.module_name).lower()}:{str(getattr(m, 'primary_domain_slot', '') or '')}->{str(getattr(m, 'primary_codomain_slot', '') or '')}"
        for m in morphisms
    ]
    rng = random.Random(42)
    q_idxs = rng.sample(range(len(morphisms)), min(300, len(morphisms)))
    q_texts = [_hard_paraphrase_query(morphisms[i], rng) for i in q_idxs]
    in_prompts = [str(t.get("prompt") or "").strip() for t in INTERNAL_FULL_TASKS if t.get("prompt")]
    ood_prompts = (
        [str(t.get("prompt") or "").strip() for t in HONEST_BOUNDARY_TASKS if t.get("prompt")]
        + [str(t.get("prompt") or "").strip() for t in V2_WRONG_DOMAIN_TASKS if t.get("prompt")]
        + [
            "Translate this medieval Latin poem into classical Japanese haiku.",
            "Configure a Kubernetes Ingress TLS certificate with cert-manager and Helm.",
            "Compute the relativistic perihelion precession of Mercury using Schwarzschild geodesics.",
            "Generate a Verilog AXI4-Lite finite state machine for an FPGA UART controller.",
            "Compose a Baroque fugue in D minor with strict four-voice counterpoint rules.",
        ]
    )
    return morphisms, docs, sigs, q_idxs, q_texts, in_prompts, ood_prompts


def run_exp1() -> Dict[str, Any]:
    os.environ.setdefault("STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE", "1")
    morphisms, docs, sigs, q_idxs, q_texts, in_prompts, ood_prompts = build_shared_dataset()
    emb_dir = Path(MODELS_DIR) / "embeddings"
    st_models = _discover_local_embedders()
    gguf_models: List[Tuple[str, Path]] = []
    if emb_dir.is_dir():
        for d in sorted(emb_dir.iterdir()):
            if d.is_dir() and d.name not in st_models:
                ggufs = sorted(d.glob("*.gguf"))
                if ggufs:
                    gguf_models.append((d.name, ggufs[0]))

    results: List[Dict[str, Any]] = []
    best_name = ""
    best_mi = -1.0

    all_entries: List[Tuple[str, str, Optional[Path]]] = [(nm, "st", None) for nm in st_models]
    all_entries.extend((nm, "gguf", gp) for nm, gp in gguf_models)

    for emb_name, kind, gpath in all_entries:
        t0 = time.perf_counter()
        print(f"[exp1] evaluating embedder={emb_name} ({kind})...", flush=True)
        try:
            if kind == "st":
                E_d, E_q, E_i, E_o = _embed_sentence_transformer(emb_name, docs, q_texts, in_prompts, ood_prompts)
            else:
                E_d, E_q, E_i, E_o = _embed_gguf(emb_name, gpath, docs, q_texts, in_prompts, ood_prompts)

            v_sem, rho = compute_vendi_semantic_volume(E_d, kernel="cosine")
            sims_raw = E_q @ E_d.T
            mi_raw = estimate_infonce_mutual_info(sims_raw, true_indices=q_idxs)
            t1, t5, mrr = _rank_metrics(sims_raw, q_idxs)

            # Held-out Riemannian metric fit strictly on morphism docs + signatures
            riem = fit_type_aware_riemannian_metric(E_d, sigs, rank=64, l2_reg=0.05, max_pairs=500, seed=42)
            E_dw = riem.transform(E_d)
            E_qw = riem.transform(E_q)
            sims_w = E_qw @ E_dw.T
            mi_w = estimate_infonce_mutual_info(sims_w, true_indices=q_idxs)
            wt1, wt5, wmrr = _rank_metrics(sims_w, q_idxs)

            # Conformal OOD boundary Fisher Information
            in_max = np.max(E_i @ E_d.T, axis=1)
            ood_max = np.max(E_o @ E_d.T, axis=1)
            tau_mid = 0.5 * (float(np.mean(in_max)) + float(np.mean(ood_max)))
            fb = compute_fisher_info_boundary(in_max, ood_max, tau_mid)

            # Optimal active volume V* (alpha=0.04) and OOD/In V_eff separation
            v_star, a_star, b_star = _optimal_veff_alpha04(sims_raw, q_idxs)
            in_ve = [solve_optimal_active_volume(s, beta=b_star, min_k=1, max_k=len(s)).v_eff for s in (E_i @ E_d.T)]
            ood_ve = [solve_optimal_active_volume(s, beta=b_star, min_k=1, max_k=len(s)).v_eff for s in (E_o @ E_d.T)]

            rec = {
                "model": emb_name,
                "backend": kind,
                "status": "ok",
                "dim": int(E_d.shape[1]),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "raw_V_sem": round(v_sem, 3),
                "raw_crowding_rho": round(rho, 2),
                "raw_infonce_mi_bits": round(mi_raw.mi_bits, 4),
                "raw_best_tau": round(mi_raw.best_temperature, 4),
                "raw_fano_ceiling": round(mi_raw.fano_ceiling, 4),
                "raw_top1": round(t1, 4),
                "raw_top5": round(t5, 4),
                "raw_mrr": round(mrr, 4),
                "gap_to_fano": round(mi_raw.fano_ceiling - t1, 4),
                "warped_V_sem": round(riem.warped_v_sem, 3),
                "warped_crowding_rho": round(riem.warped_crowding_rho, 2),
                "warped_infonce_mi_bits": round(mi_w.mi_bits, 4),
                "warped_top1": round(wt1, 4),
                "warped_top5": round(wt5, 4),
                "warped_mrr": round(wmrr, 4),
                "riem_top1_delta": round(wt1 - t1, 4),
                "fisher_info_at_tau": round(fb.fisher_info_at_tau, 2),
                "ood_js_bits": round(fb.js_divergence_bits, 4),
                "V_star_alpha04": round(v_star, 3),
                "A_star_alpha04": round(a_star, 4),
                "ood_over_in_veff_ratio": round(float(np.mean(ood_ve)) / max(1e-6, float(np.mean(in_ve))), 3),
            }
            if mi_raw.mi_bits > best_mi:
                best_mi = mi_raw.mi_bits
                best_name = emb_name
            results.append(rec)
            print(
                f"  -> OK dim={rec['dim']} MI={rec['raw_infonce_mi_bits']:.2f}b "
                f"Top1={rec['raw_top1']:.3f} (Riem={rec['warped_top1']:.3f}) "
                f"Fano={rec['raw_fano_ceiling']:.3f} V_sem={rec['raw_V_sem']:.1f}->{rec['warped_V_sem']:.1f}",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "model": emb_name,
                "backend": kind,
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            results.append(err_rec)
            print(f"  -> SKIP {emb_name}: {err_rec['error']}", flush=True)

    payload = {
        "universe_size": len(morphisms),
        "universe_entropy_bits": round(math.log2(len(morphisms)), 4),
        "n_hard_queries": len(q_idxs),
        "best_embedder": best_name,
        "models": results,
    }
    (OUT_DIR / "results_exp1_embedders.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_exp1(), indent=2))
