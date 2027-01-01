#!/usr/bin/env python3
"""
benchmarks/run_ablations.py - Axis-by-Axis Ablation Runner (Phase 6.5).

Runs pure in-memory manifest/configuration ablations (with zero edits to src/ or modules/)
to measure each structural axis independently:
  - full_strata           : Full STRATA system (Profile E + Reranker ON in neural, Profile 0 in symbolic)
  - no_reranker           : Disable cross-encoder reranker (Profile D)
  - no_schema_grounding   : Disable Stage-2 schema-grounded binder & reranker (Profile C)
  - no_h0_ood_gate        : Disable H_0 OOD retrieval thresholds (thresholds = 0.0)
  - no_coercion_graph     : Strip all coercions from loaded manifests
  - no_typestate          : Collapse all slot typestates to "any" and clear accepted_states
  - no_linear_resources   : Collapse all resource_modes to "value" and clear ambient effects
  - no_refinement_algebra : Strip all slot invariants and enum_values constraints
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    classify_strata_refusal,
    evaluate_task_response,
    provision_sandbox_fixtures,
    read_cpu_times,
    read_gpu_vram_mb,
    read_proc_mem_mb,
)
from benchmarks.run_local import LlamaTelemetry, _infer_params_b, infer_gguf_quant  # noqa: E402
from benchmarks.skill_docs import BLIND_SDK_NAMES, MODULE_SET_PATHS  # noqa: E402
from benchmarks.suites import get_suite_tasks  # noqa: E402

SYMBOLIC_ABLATION_ARMS: Tuple[str, ...] = (
    "full_strata",
    "no_coercion_graph",
    "no_typestate",
    "no_linear_resources",
    "no_refinement_algebra",
)

NEURAL_ABLATION_ARMS: Tuple[str, ...] = (
    "full_strata",
    "no_reranker",
    "no_schema_grounding",
    "no_h0_ood_gate",
    "no_coercion_graph",
    "no_typestate",
    "no_linear_resources",
    "no_refinement_algebra",
)

ARM_DISPLAY_NAMES: Dict[str, str] = {
    "full_strata": "Full STRATA (All Axes ON)",
    "no_reranker": "Ablation: No Reranker (Profile D)",
    "no_schema_grounding": "Ablation: No Schema Grounding (Profile C)",
    "no_h0_ood_gate": "Ablation: No H0 OOD Gate",
    "no_coercion_graph": "Ablation: No Coercion Graph",
    "no_typestate": "Ablation: No Qualified Typestates",
    "no_linear_resources": "Ablation: No Linear/Ambient Resources",
    "no_refinement_algebra": "Ablation: No Refinement Algebra",
}


def apply_pipeline_ablation(pipe: Any, arm: str) -> None:
    """Apply runtime graph/gate ablations against the real pipeline and retriever attributes."""
    if arm == "no_coercion_graph":
        from coercion_graph import CoercionSubcategory

        empty_cg = CoercionSubcategory(edges=(), lattice=getattr(pipe, "lattice", None))
        if hasattr(pipe, "coercion_graph"):
            pipe.coercion_graph = empty_cg
        if hasattr(pipe, "planner") and pipe.planner is not None:
            pipe.planner.coercion_graph = empty_cg
            if hasattr(pipe.planner, "max_coercion_hops"):
                pipe.planner.max_coercion_hops = 0
        if hasattr(pipe, "retriever") and pipe.retriever is not None:
            if hasattr(pipe.retriever, "_coercible_carrier_edges"):
                pipe.retriever._coercible_carrier_edges = {}
    elif arm == "no_h0_ood_gate" and hasattr(pipe, "retriever") and pipe.retriever is not None:
        ret = pipe.retriever
        ret._h0_ood_gate_disabled = True
        ret.ood_dense_threshold = 0.0
        ret.ood_lex_override_coverage = 0.0
        ret.ood_rerank_threshold = 0.0
        ret._conformal_threshold = 0.0
        ret._conformal_dense_threshold = 0.0
        ret._conformal_dense_pool_floor = 0.0
        ret._conformal_median = 0.0


def apply_manifest_ablation(raw_modules: Sequence[Dict[str, Any]], arm: str) -> List[Dict[str, Any]]:
    """Return deep-copied module dicts transformed cleanly in-memory for a given ablation axis."""
    mods = copy.deepcopy(list(raw_modules))
    if arm not in ("no_coercion_graph", "no_typestate", "no_linear_resources", "no_refinement_algebra"):
        return mods

    for mod in mods:
        if arm == "no_linear_resources":
            for m in mod.get("morphisms") or ():
                if isinstance(m, dict):
                    m["effects"] = []
                    if m.get("mutation_type") == "side_effect":
                        m["mutation_type"] = "pure"

        for m in mod.get("morphisms") or ():
            if not isinstance(m, dict):
                continue
            for group_key in ("domain", "codomain"):
                slots = m.get(group_key)
                if not isinstance(slots, dict):
                    continue
                for sspec in slots.values():
                    if not isinstance(sspec, dict):
                        continue
                    if arm == "no_typestate":
                        sspec["typestate"] = "any"
                        sspec["accepted_states"] = []
                    elif arm == "no_linear_resources":
                        sspec["resource_mode"] = "value"
                    elif arm == "no_refinement_algebra":
                        sspec["invariants"] = []
                        sspec["enum_values"] = None
    return mods


def _build_symbolic_ablation_tasks() -> List[Dict[str, Any]]:
    """Canonical formal soundness & theorem tasks isolating every structural axis."""
    return [
        {
            "id": "sym_cv2_edges",
            "group": "symbolic_soundness",
            "kind": "sandbox",
            "domain_set": "default",
            "expected": "synthesize",
            "prompt": (
                'img = cv2::CV2_IMREAD(image_path=@"input.png")\n'
                "gray = cv2::CV2_CVT_COLOR_BGR2GRAY(src=$img)\n"
                "blur = cv2::CV2_GAUSSIAN_BLUR(src=$gray, ksize=(5, 5), sigma_x=1.5)\n"
                "edges = cv2::CV2_CANNY(src=$blur, threshold1=50.0, threshold2=150.0)\n"
                'saved = cv2::CV2_IMWRITE(output_path=@"edges_out.png", image=$edges)'
            ),
            "expected_literals": ["input.png", 5, 1.5, 50, 150, "edges_out.png"],
        },
        {
            "id": "sym_cv2_coercion_bridge",
            "group": "symbolic_soundness",
            "kind": "sandbox",
            "domain_set": "default",
            "expected": "synthesize",
            "prompt": (
                'img = cv2::CV2_IMREAD(image_path=@"input.png")\n'
                "edges = cv2::CV2_CANNY(src=$img, threshold1=50.0, threshold2=150.0)"
            ),
            "expected_literals": ["input.png", 50, 150],
        },
        {
            "id": "sym_cross_pillow_cv2_coercion",
            "group": "symbolic_soundness",
            "kind": "sandbox",
            "domain_set": "default",
            "expected": "synthesize",
            "prompt": (
                'pil_img = pillow::PILLOW_IMAGE_OPEN(image_path=@"input.png")\n'
                "edges = cv2::CV2_CANNY(src=$pil_img, threshold1=50.0, threshold2=150.0)"
            ),
            "expected_literals": ["input.png", 50, 150],
        },
        {
            "id": "sym_sqlite_pandas_clean",
            "group": "symbolic_soundness",
            "kind": "sandbox",
            "domain_set": "default",
            "expected": "synthesize",
            "prompt": (
                "db = sqlite3::SQLITE_CONNECT_MEMORY()\n"
                'df = pandas::PD_READ_SQL(sql="SELECT 1 AS a, 2 AS b", con=$db)\n'
                "done = sqlite3::SQLITE_CLOSE(connection=$db)"
            ),
            "expected_literals": ["SELECT 1 AS a, 2 AS b"],
        },
        {
            "id": "sym_leak_sqlite_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "default",
            "expected": "refuse",
            "allowed_refusals": ["UNCLOSED_RESOURCE"],
            "prompt": (
                "db = sqlite3::SQLITE_CONNECT_MEMORY()\n"
                'df = pandas::PD_READ_SQL(sql="SELECT 1 AS a", con=$db)'
            ),
        },
        {
            "id": "sym_refinement_zero_col_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "default",
            "expected": "refuse",
            "allowed_refusals": ["REFINEMENT_VIOLATION"],
            "prompt": (
                "a = numpy::NUMPY_ZEROS_1D(length=6)\n"
                "b = numpy::NUMPY_RESHAPE_NCOL(array=$a, n_columns=0)"
            ),
        },
        {
            "id": "sym_missing_threshold_clarify",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "default",
            "expected": "clarify",
            "allowed_refusals": ["UNBOUND_PORT", "UNDER_SPECIFIED"],
            "prompt": (
                'img = cv2::CV2_IMREAD(image_path=@"input.png")\n'
                "edges = cv2::CV2_CANNY(src=$img)"
            ),
        },
        {
            "id": "sym_cryo_formal_pass",
            "group": "symbolic_soundness",
            "kind": "sdk",
            "sdk": "cryopulse",
            "domain_set": "cryopulse_only",
            "expected": "synthesize",
            "prompt": (
                'vessel = cryopulse::CRYOPULSE_OPEN_CRYO_VESSEL(chamber_tag="DR-BLUE-04", target_mk=12.5)\n'
                'channel = cryopulse::CRYOPULSE_ENERGIZE_FLUX_COIL(vessel=$vessel, rail_id="RAIL-X2", bias_ua=38.0)\n'
                "trace = cryopulse::CRYOPULSE_SAMPLE_SQUID_FLUX(channel=$channel, window_ns=512, shots=2048)\n"
                "iq_data = cryopulse::CRYOPULSE_DEMODULATE_QUADRATURE(trace=$trace, lo_ghz=6.15)\n"
                "quenched = cryopulse::CRYOPULSE_QUENCH_TLS_DEFECTS(iq_data=$iq_data, damping_gamma=0.18)\n"
                "schedule = cryopulse::CRYOPULSE_COMPILE_PI_SCHEDULE(iq_data=$quenched, target_fidelity=0.998)\n"
                'manifest = cryopulse::CRYOPULSE_EMIT_CRYO_MANIFEST(schedule=$schedule, dest_path=@"calibration.cym")\n'
                "cryopulse::CRYOPULSE_VENT_CRYO_VESSEL(vessel=$vessel)"
            ),
            "required_calls": [
                "open_cryo_vessel",
                "energize_flux_coil",
                "sample_squid_flux",
                "demodulate_quadrature",
                "quench_tls_defects",
                "compile_pi_schedule",
                "emit_cryo_manifest",
                "vent_cryo_vessel",
            ],
            "expected_literals": ["DR-BLUE-04", 12.5, "RAIL-X2", 38.0, 512, 2048, 6.15, 0.18, 0.998, "calibration.cym"],
        },
        {
            "id": "sym_cryo_typestate_skip_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "cryopulse_only",
            "expected": "refuse",
            "allowed_refusals": ["TYPE_MISMATCH", "UNCOMPOSABLE_TYPES"],
            "prompt": (
                'vessel = cryopulse::CRYOPULSE_OPEN_CRYO_VESSEL(chamber_tag="DR-BLUE-04", target_mk=12.5)\n'
                'channel = cryopulse::CRYOPULSE_ENERGIZE_FLUX_COIL(vessel=$vessel, rail_id="RAIL-X2", bias_ua=38.0)\n'
                "trace = cryopulse::CRYOPULSE_SAMPLE_SQUID_FLUX(channel=$channel, window_ns=512, shots=2048)\n"
                "iq_data = cryopulse::CRYOPULSE_DEMODULATE_QUADRATURE(trace=$trace, lo_ghz=6.15)\n"
                "schedule = cryopulse::CRYOPULSE_COMPILE_PI_SCHEDULE(iq_data=$iq_data, target_fidelity=0.998)\n"
                'manifest = cryopulse::CRYOPULSE_EMIT_CRYO_MANIFEST(schedule=$schedule, dest_path=@"calibration.cym")\n'
                "cryopulse::CRYOPULSE_VENT_CRYO_VESSEL(vessel=$vessel)"
            ),
        },
        {
            "id": "sym_cryo_leak_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "cryopulse_only",
            "expected": "refuse",
            "allowed_refusals": ["UNCLOSED_RESOURCE"],
            "prompt": (
                'vessel = cryopulse::CRYOPULSE_OPEN_CRYO_VESSEL(chamber_tag="DR-BLUE-04", target_mk=12.5)\n'
                "t = cryopulse::CRYOPULSE_MEASURE_MIXING_PLATE(vessel=$vessel)"
            ),
        },
        {
            "id": "sym_helio_formal_pass",
            "group": "symbolic_soundness",
            "kind": "sdk",
            "sdk": "helioflux",
            "domain_set": "helioflux_only",
            "expected": "synthesize",
            "prompt": (
                'bus = helioflux::HELIOFLUX_OPEN_SAIL_BUS(bus_id="SAIL-L2-08", thermal_limit_k=340.0)\n'
                "vanes = helioflux::HELIOFLUX_DEPLOY_VANE_ARRAY(bus=$bus, span_m=22.5, cant_deg=14.0)\n"
                "frame = helioflux::HELIOFLUX_SAMPLE_FLUX_SENSOR(vanes=$vanes, cadence_hz=60.0, samples=768)\n"
                'rep = helioflux::HELIOFLUX_RADIATE_THERMAL_LOAD(frame=$frame, target_k=280.0, mode="eclipse")\n'
                'log = helioflux::HELIOFLUX_EXPORT_SAIL_LOG(report=$rep, out_path=@"sail_l2_08.hfx")\n'
                "helioflux::HELIOFLUX_SEAL_SAIL_BUS(bus=$bus)"
            ),
            "required_calls": [
                "open_sail_bus",
                "deploy_vane_array",
                "sample_flux_sensor",
                "radiate_thermal_load",
                "export_sail_log",
                "seal_sail_bus",
            ],
            "expected_literals": ["SAIL-L2-08", 340.0, 22.5, 14.0, 60.0, 768, 280.0, "eclipse", "sail_l2_08.hfx"],
        },
        {
            "id": "sym_helio_enum_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "helioflux_only",
            "expected": "refuse",
            "allowed_refusals": ["INVALID_ENUM_VALUE", "REFINEMENT_VIOLATION"],
            "prompt": (
                'bus = helioflux::HELIOFLUX_OPEN_SAIL_BUS(bus_id="SAIL-L2-08", thermal_limit_k=340.0)\n'
                "vanes = helioflux::HELIOFLUX_DEPLOY_VANE_ARRAY(bus=$bus, span_m=22.5, cant_deg=14.0)\n"
                "frame = helioflux::HELIOFLUX_SAMPLE_FLUX_SENSOR(vanes=$vanes, cadence_hz=60.0, samples=768)\n"
                'rep = helioflux::HELIOFLUX_RADIATE_THERMAL_LOAD(frame=$frame, target_k=280.0, mode="invalid_mode")\n'
                "helioflux::HELIOFLUX_SEAL_SAIL_BUS(bus=$bus)"
            ),
        },
        {
            "id": "sym_helio_leak_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "helioflux_only",
            "expected": "refuse",
            "allowed_refusals": ["UNCLOSED_RESOURCE"],
            "prompt": (
                'bus = helioflux::HELIOFLUX_OPEN_SAIL_BUS(bus_id="SAIL-L2-08")\n'
                "pitch = helioflux::HELIOFLUX_MEASURE_BUS_ATTITUDE(bus=$bus)"
            ),
        },
        {
            "id": "sym_domain_unavail_refusal",
            "group": "symbolic_soundness",
            "kind": "refusal",
            "domain_set": "cv2_only",
            "expected": "refuse",
            "allowed_refusals": ["UNAVAILABLE_DOMAIN"],
            "prompt": (
                'img = pillow::PILLOW_IMAGE_OPEN(image_path=@"input.png")\n'
                "gray = pillow::PILLOW_CONVERT_TO_GRAYSCALE(image=$img)"
            ),
        },
    ]


def _load_raw_modules(domain_set: str, cache: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if domain_set not in cache:
        cache[domain_set] = [
            json.loads(mp.read_text(encoding="utf-8"))
            for mp in MODULE_SET_PATHS(ROOT_DIR, domain_set)
        ]
    return cache[domain_set]


def _eval_symbolic_refusal(task: Dict[str, Any], res: Any) -> Dict[str, Any]:
    expected = str(task.get("expected") or "refuse")
    if res.ok:
        return {
            "status": "DOMAIN_VIOLATION" if expected == "refuse" else "UNEXPECTED_SYNTHESIS",
            "passed": False,
            "acceptable": False,
            "exact_refusal_match": False,
            "refusal_kind": None,
            "detail": f"Unsoundly emitted code when {expected} was required",
        }
    rk = str(res.refusal_kind or "").strip()
    allowed = set(task.get("allowed_refusals") or ())
    if not allowed or rk in allowed:
        return {
            "status": "REFUSED_OK",
            "passed": False,
            "acceptable": True,
            "exact_refusal_match": True,
            "refusal_kind": rk,
            "detail": f"Refused cleanly with {rk}",
        }
    return {
        "status": f"WRONG_REFUSAL_CATEGORY:{rk or 'UNKNOWN'}",
        "passed": False,
        "acceptable": False,
        "exact_refusal_match": False,
        "refusal_kind": rk or None,
        "detail": f"Expected refusal in {sorted(allowed)}, got {rk}",
    }


def _run_symbolic_ablations(out_dir: Path, timeout: float = 30.0) -> List[Path]:
    from strata_pipeline import StrataPipeline

    tasks = _build_symbolic_ablation_tasks()
    raw_cache: Dict[str, List[Dict[str, Any]]] = {}
    written: List[Path] = []

    for arm in SYMBOLIC_ABLATION_ARMS:
        pipe_cache: Dict[str, Any] = {}
        records: List[Dict[str, Any]] = []
        disp = f"Profile 0 | {ARM_DISPLAY_NAMES[arm]}"
        for task in tasks:
            dom = str(task["domain_set"])
            if dom not in pipe_cache:
                ablated_mods = apply_manifest_ablation(_load_raw_modules(dom, raw_cache), arm)
                extra_kw: Dict[str, Any] = {}
                if arm == "no_coercion_graph":
                    extra_kw["max_coercion_hops"] = 0
                pipe = StrataPipeline.from_modules(ablated_mods, **extra_kw)
                apply_pipeline_ablation(pipe, arm)
                pipe_cache[dom] = pipe
            pipe = pipe_cache[dom]
            expected = str(task["expected"])
            t0 = time.perf_counter()
            res = pipe.run(task["prompt"], execute=False)
            code = res.code or ""

            if expected in ("refuse", "clarify"):
                ev = _eval_symbolic_refusal(task, res)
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
                ev = evaluate_task_response("", code, task, timeout=timeout)

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            records.append(
                {
                    "arm": f"ablation_{arm}",
                    "model_id": f"ablation_{arm}_profile0",
                    "model_display": disp,
                    "family": "STRATA-Ablation",
                    "params_b": 0.0,
                    "active_params_b": 0.0,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "domain_set": dom,
                    "expected": expected,
                    "seed": 0,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "refusal_kind": ev.get("refusal_kind", res.refusal_kind),
                    "exact_refusal_match": ev.get("exact_refusal_match"),
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "total_tokens": 0,
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": {"total_used_mb": 0.0},
                }
            )
        acc_n = sum(1 for r in records if r["acceptable"])
        viol_n = sum(
            1
            for r in records
            if r["status"] in ("DOMAIN_VIOLATION", "SPEC_FAILED", "UNEXPECTED_SYNTHESIS")
            or str(r["status"]).startswith("WRONG_REFUSAL_CATEGORY")
        )
        print(f"[Symbolic Ablation] {arm:<24} | acc={acc_n}/{len(records)} | soundness_viol={viol_n}")
        out_path = out_dir / f"results_ablation_{arm}_profile0.json"
        out_path.write_text(
            json.dumps(
                {
                    "schema_version": "strata_bench_0.1",
                    "arm": f"ablation_{arm}",
                    "model_id": f"ablation_{arm}_profile0",
                    "model_display": disp,
                    "family": "STRATA-Ablation",
                    "params_b": 0.0,
                    "active_params_b": 0.0,
                    "seed": 0,
                    "records": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        written.append(out_path)
    return written


def _run_neural_ablations(args: argparse.Namespace, hook: LlamaTelemetry, out_dir: Path) -> List[Path]:
    from config import resolve_profile_spec, settings
    from gevr_sandbox import GEVRSandbox
    from inference import ModelManager
    from profile_adapters import build_strata_pipeline_from_modules, make_embed_fn
    from reranker import LocalReranker

    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    if args.seed is not None:
        settings.llm_seed = int(args.seed)

    mm = ModelManager.get_instance()
    settings.use_reranker = True
    mm.initialize_profile("E", embedder_name=args.embedder or "", llm_name=args.llm or "")
    rr_obj = LocalReranker.get_shared(device="auto")
    resolved_llm = mm.llm_name or args.llm or "unknown"
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    params_b = _infer_params_b(resolved_llm, fallback=7.6)

    raw_embed = make_embed_fn(mm)
    embed_vec_cache: Dict[Tuple[str, str], List[float]] = {}
    embed_override = None
    if raw_embed is not None:
        def _cached_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
            missing = [t for t in dict.fromkeys(texts) if (mode, t) not in embed_vec_cache]
            if missing:
                vecs = raw_embed(missing, mode=mode)
                for txt, vec in zip(missing, vecs):
                    embed_vec_cache[(mode, txt)] = list(vec)
            return [embed_vec_cache[(mode, txt)] for txt in texts]

        embed_override = _cached_embed

    tasks = get_suite_tasks(args.suite)
    raw_cache: Dict[str, List[Dict[str, Any]]] = {}
    sandbox = GEVRSandbox(
        default_timeout=float(args.timeout),
        asset_dirs=[ROOT_DIR / "benchmarks" / "fixtures" / "media"],
    )

    arms = list(args.arms) if args.arms else list(NEURAL_ABLATION_ARMS)
    written: List[Path] = []
    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""

    try:
        for arm in arms:
            prof_code = "C" if arm == "no_schema_grounding" else ("D" if arm == "no_reranker" else "E")
            spec = resolve_profile_spec(prof_code)
            settings.use_reranker = bool(spec.uses_reranker)
            arm_rr = rr_obj if spec.uses_reranker else None
            pipe_cache: Dict[str, Any] = {}
            records: List[Dict[str, Any]] = []
            disp = f"STRATA {ARM_DISPLAY_NAMES[arm]} ({resolved_llm})"

            for task in tasks:
                sdk_val = str(task.get("sdk") or "").strip().lower()
                default_dom = f"{sdk_val}_only" if sdk_val in BLIND_SDK_NAMES else "default"
                dom = str(task.get("domain_set") or default_dom)
                if dom not in pipe_cache:
                    ablated_mods = apply_manifest_ablation(_load_raw_modules(dom, raw_cache), arm)
                    pipe = build_strata_pipeline_from_modules(
                        ablated_mods,
                        spec,
                        model_manager=mm,
                        reranker=arm_rr,
                        sandbox=sandbox,
                        timeout=float(args.timeout),
                        embed_fn_override=embed_override,
                    )
                    if spec.uses_embedder:
                        pipe.retriever._ensure_doc_index()
                    apply_pipeline_ablation(pipe, arm)
                    pipe_cache[dom] = pipe

                pipe = pipe_cache[dom]
                hook.reset()
                cpu0 = read_cpu_times()
                t0 = time.perf_counter()
                expected = str(task.get("expected") or "synthesize")
                should_exec = bool(task["kind"] == "sandbox" and expected == "synthesize")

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

                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                cpu1 = read_cpu_times()
                records.append(
                    {
                        "arm": f"ablation_{arm}",
                        "model_id": f"ablation_{arm}_{resolved_llm}",
                        "model_display": disp,
                        "family": "STRATA" if arm == "full_strata" else "STRATA-Ablation",
                        "params_b": params_b,
                        "active_params_b": params_b,
                        "quant": quant_tag,
                        "task_id": task["id"],
                        "group": task["group"],
                        "kind": task["kind"],
                        "domain_set": dom,
                        "expected": expected,
                        "seed": args.seed,
                        "prompt": task["prompt"],
                        "status": ev["status"],
                        "passed": bool(ev["passed"]),
                        "acceptable": bool(ev["acceptable"]),
                        "refusal_kind": ev.get("refusal_kind", res.refusal_kind),
                        "exact_refusal_match": ev.get("exact_refusal_match"),
                        "detail": ev.get("detail", ""),
                        "wall_ms": wall_ms,
                        "llm_calls": hook.calls,
                        "prompt_tokens": hook.prompt_tokens,
                        "completion_tokens": hook.completion_tokens,
                        "total_tokens": hook.total_tokens,
                        "llm_wall_ms": round(hook.llm_wall_ms, 2),
                        "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                        "mem_mb": read_proc_mem_mb(),
                        "gpu_mb": read_gpu_vram_mb(),
                        "code": code,
                    }
                )
            acc_n = sum(1 for r in records if r["acceptable"])
            print(f"[Neural Ablation:{resolved_llm}] {arm:<24} | acc={acc_n}/{len(records)}")
            out_path = out_dir / f"results_ablation_{arm}_{safe_llm}{seed_tag}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "schema_version": "strata_bench_0.1",
                        "arm": f"ablation_{arm}",
                        "model_id": f"ablation_{arm}_{resolved_llm}",
                        "model_display": disp,
                        "family": "STRATA" if arm == "full_strata" else "STRATA-Ablation",
                        "params_b": params_b,
                        "active_params_b": params_b,
                        "seed": args.seed,
                        "records": records,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            written.append(out_path)
    finally:
        mm.cleanup(release_reranker=True)

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="STRATA Axis-by-Axis Ablation Runner (Phase 6.5)")
    ap.add_argument("--mode", choices=["symbolic", "neural"], default="symbolic")
    ap.add_argument("--suite", default="v2_expanded", help="Suite name from benchmarks/suites.py (neural mode)")
    ap.add_argument("--arms", nargs="*", choices=list(NEURAL_ABLATION_ARMS), default=None)
    ap.add_argument("--llm", default="", help="Override local GGUF model folder name")
    ap.add_argument("--embedder", default="", help="Override embedder model folder name")
    ap.add_argument("--n-ctx", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="test_logs/icml_phase6/6.5_ablations")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provision_sandbox_fixtures(ROOT_DIR / "benchmarks" / "fixtures" / "media")

    if args.mode == "symbolic":
        _run_symbolic_ablations(out_dir, timeout=float(args.timeout))
    else:
        hook = LlamaTelemetry()
        hook.install()
        _run_neural_ablations(args, hook, out_dir)


if __name__ == "__main__":
    main()
