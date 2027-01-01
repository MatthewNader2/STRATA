#!/usr/bin/env python3
"""
benchmarks/run_local.py - Unified local benchmark runner for STRATA and local GGUF baselines.

Supports apples-to-apples local benchmarking across six arms:
  - strata                : Unified StrataPipeline (Profile C/D/E/O) over canonical modules
  - pure_gguf             : Local GGUF model, prompt-only (zero SKILL.md docs)
  - skill_md_gguf         : Local GGUF model with module-scoped SKILL.md loaded in system prompt
  - skill_md_haystack_gguf: Local GGUF model with 15-module catalog noise + target SDK docs
  - react_pure_gguf       : Multi-turn execution-feedback ReAct loop (pure)
  - react_skill_md_gguf   : Multi-turn execution-feedback ReAct loop (SKILL.md)
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evaluators import (  # noqa: E402
    build_react_feedback,
    classify_strata_refusal,
    evaluate_task_response,
    extract_code_clean,
    provision_sandbox_fixtures,
    read_cpu_times,
    read_gpu_vram_mb,
    read_proc_mem_mb,
    strip_reasoning_traces,
)
from benchmarks.process_telemetry import (  # noqa: E402
    ProcessResourceMonitor,
    compute_run_summary,
    sanitize_run_tag,
)
from benchmarks.skill_docs import (  # noqa: E402
    BLIND_SDK_NAMES,
    MODULE_SET_PATHS,
    VALID_CONTEXT_MODES,
    build_messages_for_arm,
)
from benchmarks.suites import get_suite_tasks  # noqa: E402


class LlamaTelemetry:
    """Thread-safe call and token counter wrapping llama_cpp.Llama."""

    def __init__(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_wall_ms = 0.0
        self._installed = False

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_wall_ms = 0.0

    def install(self) -> None:
        if self._installed:
            return
        from llama_cpp import Llama

        hook = self
        orig_chat = Llama.create_chat_completion
        orig_call = Llama.__call__

        def _rec(resp: Any, dt_ms: float) -> None:
            hook.calls += 1
            hook.llm_wall_ms += dt_ms
            if isinstance(resp, dict):
                usage = resp.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                hook.prompt_tokens += pt
                hook.completion_tokens += ct
                hook.total_tokens += int(usage.get("total_tokens") or (pt + ct))

        @functools.wraps(orig_chat)
        def wrapped_chat(self_l, *args, **kwargs):
            t0 = time.perf_counter()
            r = orig_chat(self_l, *args, **kwargs)
            _rec(r, (time.perf_counter() - t0) * 1000.0)
            return r

        @functools.wraps(orig_call)
        def wrapped_call(self_l, *args, **kwargs):
            t0 = time.perf_counter()
            r = orig_call(self_l, *args, **kwargs)
            _rec(r, (time.perf_counter() - t0) * 1000.0)
            return r

        Llama.create_chat_completion = wrapped_chat
        Llama.__call__ = wrapped_call
        self._installed = True


_GGUF_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"(?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|TQ[12]_0|Q[2-8]_(?:K_(?:XL|L|M|S|XS)|[01]|K)|"
    r"BF16|FP16|FP32|F16|F32|MXFP4|NVFP4)"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def infer_gguf_quant(
    model_path_or_name: Any = "",
    *,
    mm: Any = None,
    llm_name: str = "",
) -> str:
    """Extract the actual GGUF quantization tag from the loaded model path or name."""
    candidates = (
        str(getattr(mm, "llm_model_path", "") or "") if mm is not None else "",
        str(model_path_or_name or ""),
        str(llm_name or ""),
    )
    for cand in candidates:
        if not cand:
            continue
        m = _GGUF_QUANT_RE.search(cand)
        if m:
            return m.group(1).upper()
    return "unknown"


def _infer_params_b(model_name: str, fallback: float = 0.8) -> float:
    low = str(model_name or "").lower()
    for tag, val in (
        ("0.5b", 0.5),
        ("0.6b", 0.6),
        ("0.8b", 0.8),
        ("1.5b", 1.5),
        ("3b", 3.0),
        ("7b", 7.6),
        ("9b", 9.0),
        ("14b", 14.0),
        ("20b", 20.0),
        ("27b", 27.0),
        ("30b", 30.5),
        ("31b", 30.7),
        ("32b", 32.0),
        ("35b", 35.0),
    ):
        if tag in low:
            return val
    return fallback


def _get_or_init_strata_pipeline(
    *,
    domain_set: str,
    spec: Any,
    mm: Any,
    reranker_obj: Any,
    sandbox: Any,
    compiled_default: Any,
    pipe_cache: Dict[str, Any],
    embed_vec_cache: Dict[Tuple[str, str], List[float]],
    timeout: float,
    generate_fn_override: Any = None,
    j2_generate_fn: Any = None,
) -> Any:
    if domain_set in pipe_cache:
        return pipe_cache[domain_set]

    from profile_adapters import (
        build_strata_pipeline_for_profile,
        build_strata_pipeline_from_modules,
        make_embed_fn,
    )

    embed_override = None
    if spec.uses_embedder:
        raw_embed = make_embed_fn(mm)
        if raw_embed is not None:
            def _cached_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
                missing = [t for t in dict.fromkeys(texts) if (mode, t) not in embed_vec_cache]
                if missing:
                    vecs = raw_embed(missing, mode=mode)
                    for txt, vec in zip(missing, vecs):
                        embed_vec_cache[(mode, txt)] = list(vec)
                return [embed_vec_cache[(mode, txt)] for txt in texts]

            embed_override = _cached_embed

    if domain_set == "default":
        pipe = build_strata_pipeline_for_profile(
            compiled_default,
            spec,
            model_manager=mm,
            reranker=reranker_obj,
            sandbox=sandbox,
            timeout=timeout,
            embed_fn_override=embed_override,
            generate_fn_override=generate_fn_override,
            j2_generate_fn=j2_generate_fn,
        )
    else:
        modules = [
            json.loads(mp.read_text(encoding="utf-8"))
            for mp in MODULE_SET_PATHS(ROOT_DIR, domain_set)
        ]
        pipe = build_strata_pipeline_from_modules(
            modules,
            spec,
            model_manager=mm,
            reranker=reranker_obj,
            sandbox=sandbox,
            timeout=timeout,
            embed_fn_override=embed_override,
            generate_fn_override=generate_fn_override,
            j2_generate_fn=j2_generate_fn,
        )
    if spec.uses_embedder:
        pipe.retriever._ensure_doc_index()
    pipe_cache[domain_set] = pipe
    return pipe


def _run_strata_arm(
    args: argparse.Namespace,
    tasks: List[Dict[str, Any]],
    hook: LlamaTelemetry,
    out_dir: Path,
) -> Path:
    from config import active_strata_flags_metadata, apply_strata_runtime_flags, resolve_profile_spec, settings
    from gevr_sandbox import GEVRSandbox
    from inference import ModelManager
    from reranker import build_reranker
    from universe_db import ensure_universe_compiled, load_compiled_universe

    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    if args.reranker is not None:
        settings.use_reranker = bool(args.reranker)
    if getattr(args, "reranker_model", None):
        settings.reranker_model = str(args.reranker_model)
    if args.seed is not None:
        settings.llm_seed = int(args.seed)
    apply_strata_runtime_flags(args, settings)

    spec = resolve_profile_spec(args.profile)
    use_reranker = bool(spec.uses_reranker and settings.use_reranker)
    rr_tag = ("_rr" if use_reranker else "_norr") if spec.uses_reranker else ""
    rr_disp = (" [RR]" if use_reranker else " [No-RR]") if spec.uses_reranker else ""
    mm = ModelManager.get_instance()

    t_run_all0 = time.perf_counter()
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    t_init0 = time.perf_counter()
    j2_llm_name = str(getattr(args, "j2_llm", "") or "").strip()
    router_gen_fn: Any = None
    router_close_fn: Any = None
    j2_gen_fn: Any = None
    with ProcessResourceMonitor() as init_mon:
        mm.initialize_profile(
            spec.code,
            embedder_name=args.embedder or "",
            llm_name=(j2_llm_name or args.llm or ""),
        )
        if j2_llm_name and args.llm:
            from benchmarks.hetero_helper import load_cpu_router_generate_fn
            from profile_adapters import make_generate_fn
            router_gen_fn, router_close_fn = load_cpu_router_generate_fn(args.llm)
            j2_gen_fn = make_generate_fn(mm)
        rr_obj = (
            build_reranker(
                model_name_or_path=settings.reranker_model,
                device="auto",
                cascade_model=settings.reranker_cascade_model,
                cascade_band=settings.reranker_cascade_band,
            )
            if use_reranker
            else None
        )
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    gpu_after_init = read_gpu_vram_mb()

    resolved_llm = mm.llm_name or args.llm or "unknown"
    resolved_embedder = mm.embedder_name or args.embedder or None
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    params_b = _infer_params_b(resolved_llm, fallback=0.8)
    arm_id = f"strata_{spec.code}{rr_tag}"
    model_id = f"strata_{spec.code.lower()}{rr_tag}_{resolved_llm}"
    model_display = f"STRATA Profile {spec.code}{rr_disp} ({resolved_llm})"

    db_path = ROOT_DIR / "modules" / "universe.db"
    ensure_universe_compiled(modules_dir=str(ROOT_DIR / "modules"), db_path=str(db_path))
    compiled_default = load_compiled_universe(db_path)
    sandbox = GEVRSandbox(
        default_timeout=float(args.timeout),
        asset_dirs=[ROOT_DIR / "benchmarks" / "fixtures" / "media"],
    )

    pipe_cache: Dict[str, Any] = {}
    embed_vec_cache: Dict[Tuple[str, str], List[float]] = {}
    records: List[Dict[str, Any]] = []
    fail_fast_hit: Optional[Dict[str, Any]] = None

    try:
        for task in tasks:
            sdk_val = str(task.get("sdk") or "").strip().lower()
            default_dom = f"{sdk_val}_only" if sdk_val in BLIND_SDK_NAMES else "default"
            domain_set = str(task.get("domain_set") or default_dom)
            pipe = _get_or_init_strata_pipeline(
                domain_set=domain_set,
                spec=spec,
                mm=mm,
                reranker_obj=rr_obj,
                sandbox=sandbox,
                compiled_default=compiled_default,
                pipe_cache=pipe_cache,
                embed_vec_cache=embed_vec_cache,
                timeout=float(args.timeout),
                generate_fn_override=router_gen_fn,
                j2_generate_fn=j2_gen_fn,
            )
            hook.reset()
            cpu0 = read_cpu_times()
            t0 = time.perf_counter()

            expected = str(task.get("expected") or "synthesize")
            should_exec = bool(task["kind"] == "sandbox" and expected == "synthesize")
            with ProcessResourceMonitor() as task_mon:
                res = pipe.run(task["prompt"], execute=should_exec)
                code = res.code or ""

                if expected in ("clarify", "refuse"):
                    ev = classify_strata_refusal(expected, res.refusal_kind, res.ok, str(res.error or ""))
                elif not res.ok:
                    ev = {
                        "status": res.refusal_kind or "FAILED",
                        "passed": False,
                        "acceptable": False,
                        "exact_refusal_match": False,
                        "refusal_kind": res.refusal_kind,
                        "detail": str(res.error or res.refusal_kind or "Pipeline failed"),
                    }
                else:
                    ev = evaluate_task_response("", code, task, timeout=float(args.timeout))

                _core_raw = getattr(res, "core_candidate_code", None)
                if _core_raw is None or (str(_core_raw) == str(code)):
                    _core_passed = bool(ev["passed"])
                    _core_status = str(ev["status"])
                elif not str(_core_raw).strip():
                    _core_passed = False
                    _core_status = "CORE_REFUSED"
                elif expected in ("clarify", "refuse"):
                    _core_passed = False
                    _core_status = "UNEXPECTED_SYNTHESIS"
                else:
                    _core_ev = evaluate_task_response("", str(_core_raw), task, timeout=float(args.timeout))
                    _core_passed = bool(_core_ev["passed"])
                    _core_status = str(_core_ev["status"])

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            records.append(
                {
                    "arm": arm_id,
                    "model_id": model_id,
                    "model_display": model_display,
                    "family": "STRATA",
                    "params_b": params_b,
                    "active_params_b": params_b,
                    "quant": quant_tag,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "domain_set": domain_set,
                    "expected": expected,
                    "seed": args.seed,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "refusal_kind": ev.get("refusal_kind", res.refusal_kind),
                    "certificate_tier": getattr(res, "certificate_tier", "REFUSED"),
                    "upgrade_attribution": dict(getattr(res, "upgrade_attribution", None) or {}),
                    "security_blocked": bool(ev.get("refusal_kind", res.refusal_kind) == "SECURITY_VIOLATION"),
                    "core_paper_passed": _core_passed,
                    "core_paper_status": _core_status,
                    "diagnostic_preview": getattr(res, "diagnostic_preview", None),
                    "assumptions": [
                        a.to_dict() if hasattr(a, "to_dict") else str(a)
                        for a in (getattr(res, "assumptions", ()) or ())
                    ],
                    "session_probed_morphisms": list(getattr(res, "session_probed_morphisms", ()) or ()),
                    "hybrid_j1_anchor_steps": list(getattr(res, "hybrid_j1_anchor_steps", ()) or ()),
                    "degraded_components": list(getattr(res, "degraded_components", ()) or ()),
                    "constrained_decoding_active": bool(getattr(res, "constrained_decoding_active", False)),
                    "exact_refusal_match": ev.get("exact_refusal_match"),
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "llm_calls": hook.calls,
                    "prompt_tokens": hook.prompt_tokens,
                    "completion_tokens": hook.completion_tokens,
                    "total_tokens": hook.total_tokens,
                    "llm_wall_ms": llm_wall_ms,
                    "non_llm_wall_ms": round(max(0.0, wall_ms - llm_wall_ms), 2),
                    "tokens_per_sec": (
                        round(hook.completion_tokens / (hook.llm_wall_ms / 1000.0), 2)
                        if hook.llm_wall_ms > 0 and hook.completion_tokens > 0
                        else 0.0
                    ),
                    "layer_timings_ms": dict(getattr(res, "layer_timings_ms", {}) or {}),
                    "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": read_gpu_vram_mb(),
                    "telemetry": task_mon.summary,
                    "audit": ev.get("audit"),
                    "code": code,
                }
            )
            print(
                f"[STRATA-{spec.code}{rr_disp}] {task['id']:<30} -> {ev['status']:<18} "
                f"| acc={str(ev['acceptable']):<5} | {wall_ms:7.1f} ms | calls={hook.calls}"
            )
            if getattr(args, "fail_fast", False) and not ev["acceptable"]:
                fail_fast_hit = records[-1]
                print(
                    f"[FAIL-FAST] Stopping on {task['id']}: status={ev['status']} "
                    f"detail={str(ev.get('detail') or '')[:240]}"
                )
                if fail_fast_hit.get("code"):
                    print("[FAIL-FAST] Code:\n" + str(fail_fast_hit["code"])[:600])
                break
    finally:
        if router_close_fn is not None:
            router_close_fn()
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_strata_{spec.code}{rr_tag}_{safe_llm}{seed_tag}{tag_suffix}.json"
    init_dict = {
        "profile": spec.code,
        "embedder": resolved_embedder,
        "reranker": use_reranker,
        "reranker_model": getattr(rr_obj, "model_name", None) if use_reranker else None,
        "flags": active_strata_flags_metadata(settings),
        "init_ms": init_ms,
        "mem_before": mem_before,
        "gpu_before": gpu_before,
        "gpu_after_init": gpu_after_init,
        "init_telemetry": init_mon.summary,
    }
    run_summary = compute_run_summary(records, init_dict, time.perf_counter() - t_run_all0)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "strata_bench_0.1",
                "arm": arm_id,
                "model_id": model_id,
                "model_display": model_display,
                "family": "STRATA",
                "params_b": params_b,
                "active_params_b": params_b,
                "quant": quant_tag,
                "seed": args.seed,
                "run_tag": str(getattr(args, "run_tag", "") or ""),
                "init": init_dict,
                "run_summary": run_summary,
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    smc_cnt = sum(1 for r in records if r.get("certificate_tier") == "CERTIFIED_SMC")
    bv_cnt = sum(1 for r in records if r.get("certificate_tier") == "BOUNDARY_VERIFIED")
    ref_cnt = sum(1 for r in records if r.get("certificate_tier") == "REFUSED")
    print(f"Certificate tiers: CERTIFIED_SMC={smc_cnt}, BOUNDARY_VERIFIED={bv_cnt}, REFUSED={ref_cnt}")
    if fail_fast_hit is not None:
        raise SystemExit(1)
    return out_path


def _run_gguf_baseline_arm(
    args: argparse.Namespace,
    tasks: List[Dict[str, Any]],
    hook: LlamaTelemetry,
    out_dir: Path,
) -> Path:
    from config import settings
    from hardware import HardwareProfiler
    import contextlib
    from inference import ModelManager, _call_llama_chat_no_think, _strip_thinking_blocks, select_optimal_llm

    max_turns = max(1, int(getattr(args, "max_turns", 3) or 3))
    arm_cfg = {
        "pure_gguf": ("pure", False, "Pure", "pure"),
        "skill_md_gguf": ("skill_md", False, "SKILL.md", "skill_md"),
        "skill_md_haystack_gguf": ("skill_md_haystack", False, "SKILL.md+Haystack", "skill_md_haystack"),
        "rag_skill_md_gguf": ("rag_skill_md", False, "RAG-SKILL.md", "rag_skill_md"),
        "full_skill_md_gguf": ("full_skill_md", False, "Full-SKILL.md", "full_skill_md"),
        "react_pure_gguf": ("pure", True, f"ReAct-Pure-{max_turns}T", "react_pure"),
        "react_skill_md_gguf": ("skill_md", True, f"ReAct-SKILL.md-{max_turns}T", "react_skill_md"),
    }[args.arm]
    context_mode, is_react, mode_tag, arm_tag = arm_cfg
    if getattr(args, "context_mode", None):
        context_mode = str(args.context_mode)

    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    elif (context_mode != "pure" or is_react) and settings.llm_context_length < 8192:
        settings.llm_context_length = 8192

    mm = ModelManager.get_instance()
    resolved_llm = select_optimal_llm(args.llm or "")
    params_b = _infer_params_b(resolved_llm, fallback=0.8)

    t_run_all0 = time.perf_counter()
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    t_init0 = time.perf_counter()
    with ProcessResourceMonitor() as init_mon:
        rag_embed_fn = None
        resolved_embedder = None
        if context_mode == "rag_skill_md":
            try:
                from inference import select_optimal_embedder
                from profile_adapters import make_embed_fn
                emb_name = select_optimal_embedder(getattr(args, "embedder", "") or "")
                mm._load_embedder(emb_name, HardwareProfiler.get_optimal_device())
                resolved_embedder = mm.embedder_name or emb_name
                raw_rag_emb = make_embed_fn(mm)
                if raw_rag_emb is not None:
                    rag_vec_cache: Dict[Tuple[str, str], List[float]] = {}

                    def _cached_rag_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
                        missing = [t for t in dict.fromkeys(texts) if (mode, t) not in rag_vec_cache]
                        if missing:
                            vecs = raw_rag_emb(missing, mode=mode)
                            for txt, vec in zip(missing, vecs):
                                rag_vec_cache[(mode, txt)] = list(vec)
                        return [rag_vec_cache[(mode, txt)] for txt in texts]

                    rag_embed_fn = _cached_rag_embed
            except Exception as exc:
                print(f"[warn] RAG embedder unavailable ({exc}); falling back to lexical BM25 retriever.")

        mm._load_llm(resolved_llm, HardwareProfiler.get_optimal_device(), logits_all=False)
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    gpu_after_init = read_gpu_vram_mb()

    records: List[Dict[str, Any]] = []
    display_name = f"{resolved_llm} [{mode_tag}]"

    try:
        for task in tasks:
            messages, ctx_meta = build_messages_for_arm(
                task,
                context_mode=context_mode,
                max_distractor_chars=int(args.haystack_chars),
                full_haystack=bool(args.full_haystack),
                embed_fn=rag_embed_fn,
                rag_top_k=int(getattr(args, "rag_top_k", 24) or 24),
            )
            hook.reset()
            cpu0 = read_cpu_times()
            t0 = time.perf_counter()

            conv_messages = [dict(m) for m in messages]
            turns_limit = max_turns if is_react else 1
            turns_used = 0
            raw_reply = ""
            code = ""
            ev: Dict[str, Any] = {
                "status": "LLM_ERROR",
                "passed": False,
                "acceptable": False,
                "detail": "Not executed",
            }
            with ProcessResourceMonitor() as task_mon:
                try:
                    for turn in range(1, turns_limit + 1):
                        turns_used = turn
                        chat_kw: Dict[str, Any] = {
                            "messages": conv_messages,
                            "max_tokens": int(args.max_tokens),
                            "temperature": float(args.temperature),
                            "top_p": 0.95,
                        }
                        if args.seed is not None:
                            chat_kw["seed"] = int(args.seed)
                        resp = _call_llama_chat_no_think(mm.llm, getattr(mm, "_llm_lock", None) or contextlib.nullcontext(), chat_kw)
                        msg = (resp.get("choices") or [{}])[0].get("message") or {}
                        raw_reply = _strip_thinking_blocks(str(msg.get("content") or "")).strip()
                        code = extract_code_clean(raw_reply)
                        ev = evaluate_task_response(raw_reply, code, task, timeout=float(args.timeout))
                        if not is_react or turn >= turns_limit:
                            break
                        fb = build_react_feedback(code, ev, task)
                        if fb is None:
                            break
                        clean_prev = strip_reasoning_traces(raw_reply)
                        assistant_turn = clean_prev or (f"```python\n{code}\n```" if code else "(empty)")
                        conv_messages.append({"role": "assistant", "content": assistant_turn})
                        conv_messages.append({"role": "user", "content": fb})
                except Exception as exc:
                    raw_reply = ""
                    code = ""
                    ev = {
                        "status": "LLM_ERROR",
                        "passed": False,
                        "acceptable": False,
                        "detail": str(exc),
                    }

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            records.append(
                {
                    "arm": arm_tag,
                    "model_id": f"{resolved_llm}_{arm_tag}",
                    "model_display": display_name,
                    "family": "Local-GGUF",
                    "params_b": params_b,
                    "active_params_b": params_b,
                    "quant": quant_tag,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "domain_set": ctx_meta["domain_set"],
                    "context_mode": context_mode,
                    "context_meta": ctx_meta,
                    "expected": task.get("expected", "synthesize"),
                    "seed": args.seed,
                    "react_turns": turns_used,
                    "max_turns": turns_limit,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "certificate_tier": "NONE",
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "llm_calls": hook.calls,
                    "prompt_tokens": hook.prompt_tokens,
                    "completion_tokens": hook.completion_tokens,
                    "total_tokens": hook.total_tokens,
                    "llm_wall_ms": llm_wall_ms,
                    "non_llm_wall_ms": round(max(0.0, wall_ms - llm_wall_ms), 2),
                    "tokens_per_sec": (
                        round(hook.completion_tokens / (hook.llm_wall_ms / 1000.0), 2)
                        if hook.llm_wall_ms > 0 and hook.completion_tokens > 0
                        else 0.0
                    ),
                    "layer_timings_ms": {},
                    "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": read_gpu_vram_mb(),
                    "telemetry": task_mon.summary,
                    "audit": ev.get("audit"),
                    "code": code,
                    "raw_reply_preview": raw_reply[:1200],
                }
            )
            print(
                f"[{mode_tag}:{resolved_llm}] {task['id']:<30} -> {ev['status']:<18} "
                f"| acc={str(ev['acceptable']):<5} | t={turns_used} | {wall_ms:7.1f} ms | tok={hook.prompt_tokens}+{hook.completion_tokens}"
            )
    finally:
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_{args.arm}_{safe_llm}{seed_tag}{tag_suffix}.json"
    init_dict = {
        "embedder": resolved_embedder,
        "init_ms": init_ms,
        "n_ctx": settings.llm_context_length,
        "max_turns": max_turns if is_react else 1,
        "temperature": float(args.temperature),
        "mem_before": mem_before,
        "gpu_before": gpu_before,
        "gpu_after_init": gpu_after_init,
        "init_telemetry": init_mon.summary,
    }
    run_summary = compute_run_summary(records, init_dict, time.perf_counter() - t_run_all0)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "strata_bench_0.1",
                "arm": arm_tag,
                "model_id": f"{resolved_llm}_{arm_tag}",
                "model_display": display_name,
                "family": "Local-GGUF",
                "params_b": params_b,
                "active_params_b": params_b,
                "quant": quant_tag,
                "seed": args.seed,
                "run_tag": str(getattr(args, "run_tag", "") or ""),
                "init": init_dict,
                "run_summary": run_summary,
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    smc_cnt = sum(1 for r in records if r.get("certificate_tier") == "CERTIFIED_SMC")
    bv_cnt = sum(1 for r in records if r.get("certificate_tier") == "BOUNDARY_VERIFIED")
    ref_cnt = sum(1 for r in records if r.get("certificate_tier") == "REFUSED")
    print(f"Certificate tiers: CERTIFIED_SMC={smc_cnt}, BOUNDARY_VERIFIED={bv_cnt}, REFUSED={ref_cnt}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="STRATA Standardized Local Benchmark Runner")
    ap.add_argument(
        "--arm",
        choices=[
            "strata",
            "pure_gguf",
            "skill_md_gguf",
            "skill_md_haystack_gguf",
            "rag_skill_md_gguf",
            "full_skill_md_gguf",
            "react_pure_gguf",
            "react_skill_md_gguf",
        ],
        default="strata",
        help="Synthesis / baseline arm to benchmark",
    )
    ap.add_argument("--context-mode", choices=list(VALID_CONTEXT_MODES), default=None, help="Optional override for baseline context mode")
    ap.add_argument("--rag-top-k", type=int, default=24, help="Top-K retrieved morphisms for rag_skill_md arm")
    ap.add_argument("--suite", default="v2_expanded", help="Suite name from benchmarks/suites.py")
    ap.add_argument("--profile", choices=["C", "D", "E", "O"], default="O", help="STRATA profile for --arm strata")
    ap.add_argument("--llm", default="", help="Override local GGUF model folder name")
    ap.add_argument("--j2-llm", default="", help="Optional larger GPU J2 model folder name; runs --llm as CPU router")
    ap.add_argument("--embedder", default="", help="Override embedder model folder name")
    ap.add_argument("--reranker", dest="reranker", action="store_true", default=None, help="Force enable neural reranker")
    ap.add_argument("--no-reranker", dest="reranker", action="store_false", help="Force disable neural reranker")
    ap.add_argument(
        "--reranker-model",
        type=str,
        default=None,
        help="Optional reranker or decision model name (e.g. valen-decision-1.5-2b); defaults to models/rerankers default",
    )
    ap.add_argument("--haystack-chars", type=int, default=18000, help="Character budget for multi-module SKILL.md catalog")
    ap.add_argument("--full-haystack", action="store_true", help="Include every morphism across all loaded modules without truncation")
    ap.add_argument("--n-ctx", type=int, default=None, help="Override GGUF context length")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens for GGUF baseline arms")
    ap.add_argument("--max-turns", type=int, default=3, help="Max repair turns for react_*_gguf arms")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for GGUF baseline arms")
    ap.add_argument("--timeout", type=float, default=45.0, help="Sandbox timeout seconds")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed forwarded to GGUF completions & recorded")
    ap.add_argument("--allow-estimated-scalars", action="store_true", default=False, help="Allow SLM to propose valid omitted required scalars")
    ap.add_argument("--emit-refusal-preview", action="store_true", default=False, help="Emit non-certified diagnostic preview on ambiguous refusals (OFF by default)")
    ap.add_argument("--fail-fast", action="store_true", help="Stop immediately on first unacceptable task failure")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated task IDs filter")
    ap.add_argument("--run-tag", default="", help="Optional tag appended to output filename and recorded in JSON to distinguish flag variants")
    ap.add_argument("--out-dir", default="test_logs/local_bench")
    from config import register_strata_runtime_flags
    register_strata_runtime_flags(ap)
    args = ap.parse_args()

    from config import settings
    if args.allow_estimated_scalars:
        settings.allow_model_estimated_scalars = True
    if args.emit_refusal_preview:
        settings.emit_refusal_preview = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provision_sandbox_fixtures(ROOT_DIR / "benchmarks" / "fixtures" / "media")

    hook = LlamaTelemetry()
    hook.install()

    tasks = get_suite_tasks(args.suite)
    if args.task_ids.strip():
        want_ids = {t.strip() for t in args.task_ids.split(",") if t.strip()}
        tasks = [t for t in tasks if str(t.get("id", "")) in want_ids]
    print(f"[LOCAL] Arm={args.arm} | Suite='{args.suite}' ({len(tasks)} tasks)")

    if args.arm == "strata":
        _run_strata_arm(args, tasks, hook, out_dir)
    else:
        _run_gguf_baseline_arm(args, tasks, hook, out_dir)


if __name__ == "__main__":
    main()
