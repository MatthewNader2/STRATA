#!/usr/bin/env python3
"""
benchmarks/run_full_matrix.py - Resumable Full-Matrix Benchmark & Telemetry Orchestrator.

Runs every local GGUF LLM, orthogonal STRATA profile (C, D, E, O + reranker toggle),
baseline arm (pure / SKILL.md / haystack / RAG-SKILL.md / ReAct), and accuracy-focused
vs. legacy flag preset across all 4 suites (`internal_full`, `bfcl`, `bigcodebench`,
`ds1000`) in isolated subprocesses, collecting strictly process-scoped CPU, RAM, NVML
VRAM, NVML SM/mem utilization, token counts, LLM call counts, and per-layer latencies.

Aggregates live results after every job into:
  - `<out_dir>/master_summary.json`
  - `<out_dir>/master_summary.csv`
  - `<out_dir>/master_summary.md`
  - `<out_dir>/matrix_manifest.json`
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.process_telemetry import compute_run_summary, sanitize_run_tag  # noqa: E402
from benchmarks.run_local import _infer_params_b  # noqa: E402

ALL_SUITES: Tuple[str, ...] = ("internal_full", "bfcl", "bigcodebench", "ds1000")
REPRESENTATIVE_SWEEP_DEFAULTS: Tuple[str, ...] = (
    "qwen3.5-0.8b-instruct",
    "qwen2.5-coder-1.5b-instruct",
    "Qwen2.5-Coder-7B-Instruct-GGUF",
)


@dataclass(frozen=True)
class MatrixJob:
    job_id: str
    tier: str
    suite: str
    arm: str
    llm: str
    params_b: float
    profile: Optional[str]
    reranker: Optional[bool]
    run_tag: str
    output_path: Path
    cmd: List[str]
    extra_env: Dict[str, str] = field(default_factory=dict)
    flag_preset: str = ""
    description: str = ""


def discover_local_models(models_dir: Optional[Path] = None) -> Dict[str, List[str]]:
    """Discover local LLMs, embedders, rerankers, and decision models cleanly without failing if any optional subdir is empty."""
    mroot = models_dir or (ROOT_DIR / "models")
    llms_dir = mroot / "llms"
    emb_dir = mroot / "embeddings"
    rr_dir = mroot / "rerankers"
    dec_dir = mroot / "decision_models"

    llms: List[str] = []
    if llms_dir.is_dir():
        raw_llms = [
            d.name
            for d in llms_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".") and any(f.suffix == ".gguf" for f in d.iterdir() if f.is_file())
        ]
        llms = sorted(raw_llms, key=lambda n: (_infer_params_b(n, fallback=99.0), n.lower()))

    embedders: List[str] = []
    if emb_dir.is_dir():
        embedders = sorted(
            d.name
            for d in emb_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".") and not d.name.endswith("-GGUF")
        )

    rerankers: List[str] = []
    if rr_dir.is_dir():
        rerankers = sorted(d.name for d in rr_dir.iterdir() if d.is_dir() and not d.name.startswith("."))

    decision_models: List[str] = []
    if dec_dir.is_dir():
        decision_models = sorted(
            d.name
            for d in dec_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".") and (d / "config.json").is_file()
        )

    return {
        "llms": llms,
        "embedders": embedders,
        "rerankers": rerankers,
        "decision_models": decision_models,
    }


def _default_profile_for_suite(suite: str) -> str:
    return "O" if suite in ("internal_full", "bfcl") else "E"


def _expected_output_filename(
    *,
    suite: str,
    arm: str,
    llm: str,
    profile: Optional[str],
    reranker: Optional[bool],
    seed: int,
    run_tag: str,
) -> str:
    safe_llm = llm.replace("/", "_")
    seed_tag = f"_s{seed}" if seed is not None else ""
    safe_tag = sanitize_run_tag(run_tag)
    tag_suffix = f"_{safe_tag}" if safe_tag else ""

    if arm == "strata":
        p = str(profile or _default_profile_for_suite(suite)).upper()
        uses_rr_profile = p in ("E", "O")
        rr_tag = ("_rr" if reranker else "_norr") if uses_rr_profile else ""
        prefix = {
            "internal_full": f"results_strata_{p}{rr_tag}",
            "bfcl": f"results_bfcl_strata_{p}{rr_tag}",
            "bigcodebench": f"results_bcb_strata_{p}{rr_tag}",
            "ds1000": f"results_ds1000_strata_{p}{rr_tag}",
        }[suite]
        return f"{prefix}_{safe_llm}{seed_tag}{tag_suffix}.json"

    prefix = {
        "internal_full": f"results_{arm}",
        "bfcl": f"results_bfcl_{arm}",
        "bigcodebench": f"results_bcb_{arm}",
        "ds1000": f"results_ds1000_{arm}",
    }[suite]
    return f"{prefix}_{safe_llm}{seed_tag}{tag_suffix}.json"


def _runner_script_for_suite(suite: str) -> Path:
    return {
        "internal_full": ROOT_DIR / "benchmarks" / "run_local.py",
        "bfcl": ROOT_DIR / "benchmarks" / "external_bfcl.py",
        "bigcodebench": ROOT_DIR / "benchmarks" / "external_bigcodebench.py",
        "ds1000": ROOT_DIR / "benchmarks" / "external_ds1000.py",
    }[suite]


def _suite_base_args(
    suite: str,
    *,
    bfcl_per_split: int,
    bcb_max_tasks: int,
    ds1000_per_lib: int,
    filter_mode: str = "in_domain",
) -> List[str]:
    eff_fm = str(filter_mode or "in_domain").strip().lower()
    if suite == "internal_full":
        return ["--suite", "internal_full"]
    if suite == "bfcl":
        return ["--per-split", str(bfcl_per_split)]
    if suite == "bigcodebench":
        return ["--filter-mode", eff_fm, "--max-tasks", str(bcb_max_tasks)]
    if suite == "ds1000":
        return ["--filter-mode", eff_fm, "--per-lib", str(ds1000_per_lib)]
    raise ValueError(f"Unknown suite: {suite}")


def _build_job(
    *,
    python_exe: str,
    out_dir: Path,
    tier: str,
    suite: str,
    arm: str,
    llm: str,
    profile: Optional[str],
    reranker: Optional[bool],
    seed: int,
    n_ctx_small: int,
    n_ctx_7b: int,
    n_ctx_7b_baseline: int = 8192,
    bfcl_per_split: int,
    bcb_max_tasks: int,
    ds1000_per_lib: int,
    filter_mode: str = "in_domain",
    extra_cli_flags: Sequence[str] = (),
    run_tag: str = "",
    flag_preset: str = "",
    description: str = "",
    extra_env: Optional[Dict[str, str]] = None,
) -> MatrixJob:
    params_b = _infer_params_b(llm, fallback=0.8)
    n_ctx = (n_ctx_7b if arm == "strata" else n_ctx_7b_baseline) if params_b >= 6.0 else n_ctx_small
    suite_dir = out_dir / suite
    fname = _expected_output_filename(
        suite=suite,
        arm=arm,
        llm=llm,
        profile=profile,
        reranker=reranker,
        seed=seed,
        run_tag=run_tag,
    )
    out_path = suite_dir / fname
    cmd: List[str] = [
        python_exe,
        str(_runner_script_for_suite(suite)),
        "--arm",
        arm,
        *_suite_base_args(
            suite,
            bfcl_per_split=bfcl_per_split,
            bcb_max_tasks=bcb_max_tasks,
            ds1000_per_lib=ds1000_per_lib,
            filter_mode=filter_mode,
        ),
        "--llm",
        llm,
        "--n-ctx",
        str(n_ctx),
        "--seed",
        str(seed),
        "--out-dir",
        str(suite_dir),
    ]
    if arm == "strata":
        eff_prof = str(profile or _default_profile_for_suite(suite)).upper()
        cmd.extend(["--profile", eff_prof])
        if reranker is True:
            cmd.append("--reranker")
        elif reranker is False:
            cmd.append("--no-reranker")
    if run_tag:
        cmd.extend(["--run-tag", run_tag])
    if extra_cli_flags:
        cmd.extend(list(extra_cli_flags))

    env_add = dict(extra_env or {})
    if params_b >= 6.0 and any("valen" in str(x).lower() for x in extra_cli_flags):
        env_add["STRATA_RERANKER_CPU_OFFLOAD"] = "1"

    job_stem = f"{suite}__{arm}"
    if arm == "strata":
        job_stem += f"_{profile}_{'rr' if reranker else 'norr'}"
    job_stem += f"__{llm}"
    if run_tag:
        job_stem += f"__{sanitize_run_tag(run_tag)}"

    return MatrixJob(
        job_id=job_stem,
        tier=tier,
        suite=suite,
        arm=arm,
        llm=llm,
        params_b=params_b,
        profile=profile,
        reranker=reranker,
        run_tag=run_tag,
        output_path=out_path,
        cmd=cmd,
        extra_env=env_add,
        flag_preset=flag_preset,
        description=description,
    )


def _flag_presets_for_environment(
    available_models: Dict[str, List[str]],
    *,
    requested_flags: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    emb_set = set(available_models.get("embedders") or ())
    dec_set = set(available_models.get("decision_models") or ())
    rr_set = set(available_models.get("rerankers") or ())
    has_valen = "valen-decision-1.5-2b" in dec_set or "valen-decision-1.5-2b" in rr_set

    raw_presets: List[Dict[str, Any]] = [
        {
            "name": "cascade_valen",
            "requires_valen": True,
            "flags": ["--reranker-cascade-model", "valen-decision-1.5-2b", "--reranker-cascade-band", "auto"],
            "suites": ALL_SUITES,
            "desc": "Primary reranker + Valen conformal cascade band",
        },
        {
            "name": "valen_full",
            "requires_valen": True,
            "flags": ["--reranker-model", "valen-decision-1.5-2b"],
            "suites": ALL_SUITES,
            "desc": "Valen-Decision-1.5-2B as full Layer-1/5 reranker",
        },
        {
            "name": "valen_native_ce",
            "requires_valen": True,
            "flags": ["--decision-model", "valen-decision-1.5-2b", "--decision-roles", "choice,entailment"],
            "suites": ALL_SUITES,
            "desc": "Valen-1.5-2B in native Layer-2 choice + Layer-3.5 entailment roles (fast Layer-1 cross-encoder)",
        },
        {
            "name": "valen_native_all",
            "requires_valen": True,
            "flags": ["--decision-model", "valen-decision-1.5-2b", "--decision-roles", "choice,entailment,slots"],
            "suites": ALL_SUITES,
            "desc": "Valen-1.5-2B in native Layer-1.5 bool/enum + Layer-2 choice + Layer-3.5 entailment roles",
        },
        {
            "name": "estimated_scalars",
            "flags": ["--binder-grounding-mode", "schema_aware_estimated"],
            "suites": ALL_SUITES,
            "desc": "Stage-2 schema_aware_estimated (allows valid omitted required scalars)",
        },
        {
            "name": "best_of_k3",
            "flags": ["--elaboration-best-of-k", "3"],
            "suites": ("internal_full", "bigcodebench", "ds1000"),
            "desc": "Verifier-guided J2 Best-of-3 sampling",
        },
        {
            "name": "max_accuracy",
            "flags": [
                "--binder-grounding-mode",
                "schema_aware_estimated",
                "--elaboration-best-of-k",
                "3",
            ],
            "suites": ALL_SUITES,
            "desc": "Combined accuracy configuration (estimated scalars + Best-of-3, without Valen)",
        },
        {
            "name": "choice_llm_legacy",
            "flags": ["--choice-scorer-mode", "llm"],
            "suites": ("internal_full", "bfcl"),
            "desc": "Legacy Profile O 1-token LLM logprob choice scorer",
        },
        {
            "name": "legacy_binder",
            "flags": ["--binder-grounding-mode", "legacy_strict"],
            "suites": ALL_SUITES,
            "desc": "Legacy Stage-2 boolean evidence-span wrapper + strict literal grounding",
        },
        {
            "name": "embed_gemma_300m",
            "requires_embedder": "embeddinggemma-300m",
            "flags": ["--embedder", "embeddinggemma-300m"],
            "suites": ALL_SUITES,
            "desc": "Compare Gemma-300M embedder against default Jina v5 text-nano",
        },
        {
            "name": "embed_jina_small",
            "requires_embedder": "jina-embeddings-v5-text-small",
            "flags": ["--embedder", "jina-embeddings-v5-text-small"],
            "suites": ALL_SUITES,
            "desc": "Compare Jina v5 text-small embedder against default Gemma-300M",
        },
        {
            "name": "hops3_legacy",
            "flags": ["--max-coercion-hops", "3"],
            "suites": ("internal_full", "bfcl", "bigcodebench"),
            "desc": "Legacy 3-hop coercion limit ablation",
        },
        {
            "name": "direct_gbnf",
            "flags": ["--schema-decode-mode", "direct_gbnf"],
            "suites": ALL_SUITES,
            "desc": "Single-pass GBNF constrained decoding ablation",
        },
        {
            "name": "fast_uniform_legacy",
            "requires_embedder": "jina-embeddings-v5-text-nano",
            "flags": [
                "--embedder",
                "jina-embeddings-v5-text-nano",
                "--schema-decode-mode",
                "three_pass_fallback",
                "--binder-grounding-mode",
                "legacy_strict",
                "--choice-scorer-mode",
                "llm",
                "--rrf-dense-weight-mode",
                "uniform",
                "--max-coercion-hops",
                "3",
                "--no-small-universe-calibration",
            ],
            "suites": ALL_SUITES,
            "desc": "Uniform-RRF + LLM-choice + legacy-strict binder ablation on de-hardcoded codebase",
        },
    ]

    want_set = {f.strip() for f in (requested_flags or ()) if f.strip()}
    active: List[Dict[str, Any]] = []
    for p in raw_presets:
        if want_set and p["name"] not in want_set:
            continue
        if p.get("requires_valen") and not has_valen:
            print(f"[matrix:warn] Skipping preset '{p['name']}' (valen-decision-1.5-2b not installed).", file=sys.stderr)
            continue
        req_emb = p.get("requires_embedder")
        if req_emb and req_emb not in emb_set:
            print(f"[matrix:warn] Skipping preset '{p['name']}' (embedder '{req_emb}' not installed).", file=sys.stderr)
            continue
        active.append(p)
    return active


def build_matrix_jobs(
    *,
    python_exe: str = sys.executable,
    out_dir: Path,
    tier: str = "full",
    suites: Sequence[str] = ALL_SUITES,
    all_models: Optional[Sequence[str]] = None,
    sweep_models: Optional[Sequence[str]] = None,
    requested_flags: Optional[Sequence[str]] = None,
    seed: int = 42,
    n_ctx_small: int = 16384,
    n_ctx_7b: int = 8192,
    n_ctx_7b_baseline: int = 16384,
    bfcl_per_split: int = 40,
    bcb_max_tasks: int = 40,
    ds1000_per_lib: int = 10,
    filter_mode: str = "in_domain",
    include_ablations: bool = False,
    available_models: Optional[Dict[str, List[str]]] = None,
) -> List[MatrixJob]:
    """Build the deduplicated ordered list of subprocess benchmark jobs for a given tier."""
    inv = available_models or discover_local_models()
    discovered_llms = inv.get("llms") or []
    core_llms = list(all_models) if all_models else list(discovered_llms)

    if sweep_models:
        sweep_llms = [m for m in sweep_models if (not all_models or m in core_llms)]
    else:
        sweep_llms = [m for m in core_llms if m in REPRESENTATIVE_SWEEP_DEFAULTS]
        if not sweep_llms:
            sweep_llms = list(core_llms)

    sel_suites = [s for s in suites if s in ALL_SUITES]
    jobs: List[MatrixJob] = []
    seen_outputs: set[Path] = set()

    def _add(job: MatrixJob) -> None:
        if job.output_path not in seen_outputs:
            seen_outputs.add(job.output_path)
            jobs.append(job)

    tiers_active = {"core", "baselines", "profiles", "flags"} if tier == "full" else {tier}

    # 1. Core tier: default upgraded STRATA across all local LLMs x selected suites
    if "core" in tiers_active:
        for llm in core_llms:
            for suite in sel_suites:
                def_prof = _default_profile_for_suite(suite)
                _add(
                    _build_job(
                        python_exe=python_exe,
                        out_dir=out_dir,
                        tier="core",
                        suite=suite,
                        arm="strata",
                        llm=llm,
                        profile=def_prof,
                        reranker=True,
                        seed=seed,
                        n_ctx_small=n_ctx_small,
                        n_ctx_7b=n_ctx_7b,
                        n_ctx_7b_baseline=n_ctx_7b_baseline,
                        bfcl_per_split=bfcl_per_split,
                        bcb_max_tasks=bcb_max_tasks,
                        ds1000_per_lib=ds1000_per_lib,
                        filter_mode=filter_mode,
                        flag_preset="default_upgraded",
                        description=f"STRATA default Profile {def_prof} + RR",
                    )
                )

    # 2. Baselines tier: pure / SKILL.md / haystack / RAG-SKILL.md / ReAct across all LLMs
    if "baselines" in tiers_active:
        baseline_arms_by_suite: Dict[str, Tuple[str, ...]] = {
            "internal_full": ("pure_gguf", "skill_md_gguf", "skill_md_haystack_gguf", "rag_skill_md_gguf", "react_skill_md_gguf"),
            "bfcl": ("skill_md_gguf", "react_skill_md_gguf"),
            "bigcodebench": ("pure_gguf", "rag_skill_md_gguf"),
            "ds1000": ("pure_gguf", "rag_skill_md_gguf"),
        }
        for llm in core_llms:
            for suite in sel_suites:
                for b_arm in baseline_arms_by_suite.get(suite, ()):
                    _add(
                        _build_job(
                            python_exe=python_exe,
                            out_dir=out_dir,
                            tier="baselines",
                            suite=suite,
                            arm=b_arm,
                            llm=llm,
                            profile=None,
                            reranker=None,
                            seed=seed,
                            n_ctx_small=n_ctx_small,
                            n_ctx_7b=n_ctx_7b,
                            n_ctx_7b_baseline=n_ctx_7b_baseline,
                            bfcl_per_split=bfcl_per_split,
                            bcb_max_tasks=bcb_max_tasks,
                            ds1000_per_lib=ds1000_per_lib,
                            filter_mode=filter_mode,
                            flag_preset="baseline",
                            description=f"Baseline {b_arm}",
                        )
                    )

    # 3. Orthogonal Profile Ladder (C, D, E norr/rr, O norr/rr) across sweep_llms
    if "profiles" in tiers_active:
        profile_configs: Tuple[Tuple[str, bool], ...] = (
            ("C", False),
            ("D", False),
            ("E", False),
            ("E", True),
            ("O", False),
            ("O", True),
        )
        for llm in sweep_llms:
            for suite in sel_suites:
                for prof, rr_flag in profile_configs:
                    _add(
                        _build_job(
                            python_exe=python_exe,
                            out_dir=out_dir,
                            tier="profiles",
                            suite=suite,
                            arm="strata",
                            llm=llm,
                            profile=prof,
                            reranker=rr_flag,
                            seed=seed,
                            n_ctx_small=n_ctx_small,
                            n_ctx_7b=n_ctx_7b,
                            n_ctx_7b_baseline=n_ctx_7b_baseline,
                            bfcl_per_split=bfcl_per_split,
                            bcb_max_tasks=bcb_max_tasks,
                            ds1000_per_lib=ds1000_per_lib,
                            filter_mode=filter_mode,
                            flag_preset=f"profile_{prof}_{'rr' if rr_flag else 'norr'}",
                            description=f"Profile {prof} ({'RR' if rr_flag else 'No-RR'})",
                        )
                    )

    # 4. Accuracy & Legacy Flag Presets across sweep_llms
    if "flags" in tiers_active:
        presets = _flag_presets_for_environment(inv, requested_flags=requested_flags)
        for llm in sweep_llms:
            for preset in presets:
                for suite in sel_suites:
                    if suite not in preset["suites"]:
                        continue
                    def_prof = _default_profile_for_suite(suite)
                    _add(
                        _build_job(
                            python_exe=python_exe,
                            out_dir=out_dir,
                            tier="flags",
                            suite=suite,
                            arm="strata",
                            llm=llm,
                            profile=def_prof,
                            reranker=True,
                            seed=seed,
                            n_ctx_small=n_ctx_small,
                            n_ctx_7b=n_ctx_7b,
                            n_ctx_7b_baseline=n_ctx_7b_baseline,
                            bfcl_per_split=bfcl_per_split,
                            bcb_max_tasks=bcb_max_tasks,
                            ds1000_per_lib=ds1000_per_lib,
                            filter_mode=filter_mode,
                            extra_cli_flags=preset["flags"],
                            run_tag=preset["name"],
                            flag_preset=preset["name"],
                            description=preset["desc"],
                        )
                    )

    # 5. Optional Axis-by-Axis Ablations (`run_ablations.py`)
    if include_ablations:
        abl_dir = out_dir / "ablations"
        sym_marker = abl_dir / "results_ablation_full_strata_profile0.json"
        if sym_marker not in seen_outputs:
            seen_outputs.add(sym_marker)
            jobs.append(
                MatrixJob(
                    job_id="ablations__symbolic_profile0",
                    tier="ablations",
                    suite="ablations",
                    arm="ablation_symbolic",
                    llm="symbolic_profile0",
                    params_b=0.0,
                    profile="0",
                    reranker=False,
                    run_tag="",
                    output_path=sym_marker,
                    cmd=[
                        python_exe,
                        str(ROOT_DIR / "benchmarks" / "run_ablations.py"),
                        "--mode",
                        "symbolic",
                        "--out-dir",
                        str(abl_dir),
                    ],
                    flag_preset="ablation_symbolic",
                    description="Symbolic Profile 0 axis-by-axis ablations",
                )
            )
        for llm in sweep_llms:
            if _infer_params_b(llm, fallback=0.8) >= 6.0:
                continue
            safe_llm = llm.replace("/", "_")
            neu_marker = abl_dir / f"results_ablation_full_strata_{safe_llm}_s{seed}.json"
            if neu_marker not in seen_outputs:
                seen_outputs.add(neu_marker)
                jobs.append(
                    MatrixJob(
                        job_id=f"ablations__neural_{llm}",
                        tier="ablations",
                        suite="ablations",
                        arm="ablation_neural",
                        llm=llm,
                        params_b=_infer_params_b(llm, fallback=0.8),
                        profile="E",
                        reranker=True,
                        run_tag="",
                        output_path=neu_marker,
                        cmd=[
                            python_exe,
                            str(ROOT_DIR / "benchmarks" / "run_ablations.py"),
                            "--mode",
                            "neural",
                            "--llm",
                            llm,
                            "--n-ctx",
                            str(n_ctx_small),
                            "--seed",
                            str(seed),
                            "--out-dir",
                            str(abl_dir),
                        ],
                        flag_preset="ablation_neural",
                        description=f"Neural Profile E axis-by-axis ablations ({llm})",
                    )
                )

    return jobs


_CSV_COLUMNS: Tuple[str, ...] = (
    "suite",
    "job_id",
    "arm",
    "family",
    "profile",
    "reranker",
    "llm",
    "params_b",
    "embedder",
    "reranker_model",
    "run_tag",
    "n_tasks",
    "passed",
    "pass_rate",
    "acceptable",
    "acceptable_rate",
    "cert_smc",
    "cert_bv",
    "cert_refused",
    "total_wall_s",
    "init_ms",
    "mean_wall_ms",
    "p50_wall_ms",
    "p95_wall_ms",
    "mean_llm_wall_ms",
    "mean_non_llm_wall_ms",
    "l0_preret_ms",
    "l0_decomp_ms",
    "l1_ret_ms",
    "l1_5_bind_ms",
    "l2_plan_ms",
    "l3_lower_ms",
    "l3_5_ent_ms",
    "l4_elab_ms",
    "l5_sandbox_ms",
    "mean_llm_calls",
    "total_tokens",
    "mean_prompt_tokens",
    "mean_completion_tokens",
    "mean_tok_per_s",
    "peak_proc_rss_mb",
    "hwm_mb",
    "peak_proc_vram_mb",
    "mean_proc_vram_mb",
    "torch_alloc_peak_mb",
    "mean_proc_gpu_sm_pct",
    "peak_proc_gpu_sm_pct",
    "mean_proc_gpu_mem_pct",
    "peak_proc_gpu_mem_pct",
    "mean_proc_cpu_util_pct",
    "total_cpu_s",
    "flag_schema_decode_mode",
    "flag_binder_grounding_mode",
    "flag_allow_model_estimated_scalars",
    "flag_choice_scorer_mode",
    "flag_decision_model",
    "flag_decision_roles",
    "flag_reranker_cascade_model",
    "flag_reranker_cascade_band",
    "flag_rrf_dense_weight_mode",
    "flag_max_coercion_hops",
    "flag_elaboration_best_of_k",
    "flag_small_universe_calibration",
    "result_file",
)


def _infer_suite_from_path(p: Path, payload: Dict[str, Any]) -> str:
    parent_name = p.parent.name
    if parent_name in ALL_SUITES or parent_name == "ablations":
        return parent_name
    bench = str(payload.get("benchmark") or "").upper()
    if "BFCL" in bench:
        return "bfcl"
    if "BIGCODEBENCH" in bench:
        return "bigcodebench"
    if "DS-1000" in bench:
        return "ds1000"
    return "internal_full"


def _row_from_result_payload(json_path: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    suite = _infer_suite_from_path(json_path, payload)
    init = payload.get("init") if isinstance(payload.get("init"), dict) else {}
    records = payload.get("records") if isinstance(payload.get("records"), list) else []
    rs = payload.get("run_summary")
    if not isinstance(rs, dict) or "latency_ms" not in rs:
        approx_wall_s = sum(float(r.get("wall_ms") or 0.0) for r in records) / 1000.0
        rs = compute_run_summary(records, init, approx_wall_s)

    lat = rs.get("latency_ms") or {}
    lt_mean = rs.get("layer_timings_mean_ms") or {}
    toks = rs.get("tokens") or {}
    calls = rs.get("llm_calls") or {}
    res = rs.get("process_resources") or {}
    tiers = rs.get("certificate_tiers") or {}
    flags = init.get("flags") if isinstance(init.get("flags"), dict) else {}

    model_id = str(payload.get("model_id") or json_path.stem)
    arm = str(payload.get("arm") or "")
    llm_name = str(payload.get("model_display") or model_id)
    if "(" in llm_name and llm_name.endswith(")"):
        llm_short = llm_name.rsplit("(", 1)[-1][:-1].strip()
    elif "[" in llm_name and "]" in llm_name:
        llm_short = llm_name.split("[", 1)[0].strip()
    else:
        llm_short = model_id

    return {
        "suite": suite,
        "job_id": json_path.stem,
        "arm": arm,
        "family": payload.get("family", ""),
        "profile": init.get("profile", ""),
        "reranker": init.get("reranker", ""),
        "llm": llm_short,
        "params_b": payload.get("params_b", ""),
        "embedder": init.get("embedder", ""),
        "reranker_model": init.get("reranker_model", ""),
        "run_tag": payload.get("run_tag", ""),
        "n_tasks": rs.get("n_tasks", len(records)),
        "passed": rs.get("passed", 0),
        "pass_rate": rs.get("pass_rate", 0.0),
        "acceptable": rs.get("acceptable", 0),
        "acceptable_rate": rs.get("acceptable_rate", 0.0),
        "cert_smc": tiers.get("CERTIFIED_SMC", 0),
        "cert_bv": tiers.get("BOUNDARY_VERIFIED", 0),
        "cert_refused": tiers.get("REFUSED", 0),
        "total_wall_s": rs.get("total_wall_s", ""),
        "init_ms": rs.get("init_ms", init.get("init_ms", "")),
        "mean_wall_ms": lat.get("mean_wall_ms", ""),
        "p50_wall_ms": lat.get("p50_wall_ms", ""),
        "p95_wall_ms": lat.get("p95_wall_ms", ""),
        "mean_llm_wall_ms": lat.get("mean_llm_wall_ms", ""),
        "mean_non_llm_wall_ms": lat.get("mean_non_llm_wall_ms", ""),
        "l0_preret_ms": lt_mean.get("layer0_preretrieval_ms", ""),
        "l0_decomp_ms": lt_mean.get("layer0_decompose_ms", ""),
        "l1_ret_ms": lt_mean.get("layer1_retrieve_ms", ""),
        "l1_5_bind_ms": lt_mean.get("layer1_5_bind_ms", ""),
        "l2_plan_ms": lt_mean.get("layer2_plan_ms", ""),
        "l3_lower_ms": lt_mean.get("layer3_lower_ms", ""),
        "l3_5_ent_ms": lt_mean.get("layer3_5_entailment_ms", ""),
        "l4_elab_ms": lt_mean.get("layer4_elaborate_ms", ""),
        "l5_sandbox_ms": lt_mean.get("layer5_sandbox_ms", ""),
        "mean_llm_calls": calls.get("mean_per_task", ""),
        "total_tokens": toks.get("total_all", ""),
        "mean_prompt_tokens": toks.get("mean_prompt", ""),
        "mean_completion_tokens": toks.get("mean_completion", ""),
        "mean_tok_per_s": toks.get("mean_tokens_per_sec", ""),
        "peak_proc_rss_mb": res.get("peak_proc_rss_mb", ""),
        "hwm_mb": res.get("hwm_mb", ""),
        "peak_proc_vram_mb": res.get("peak_proc_vram_mb", ""),
        "mean_proc_vram_mb": res.get("mean_proc_vram_mb", ""),
        "torch_alloc_peak_mb": res.get("torch_alloc_peak_mb", ""),
        "mean_proc_gpu_sm_pct": res.get("mean_proc_gpu_sm_pct", ""),
        "peak_proc_gpu_sm_pct": res.get("peak_proc_gpu_sm_pct", ""),
        "mean_proc_gpu_mem_pct": res.get("mean_proc_gpu_mem_pct", ""),
        "peak_proc_gpu_mem_pct": res.get("peak_proc_gpu_mem_pct", ""),
        "mean_proc_cpu_util_pct": res.get("mean_proc_cpu_util_pct", ""),
        "total_cpu_s": res.get("total_cpu_s", ""),
        "flag_schema_decode_mode": flags.get("schema_decode_mode", ""),
        "flag_binder_grounding_mode": flags.get("binder_grounding_mode", ""),
        "flag_allow_model_estimated_scalars": flags.get("allow_model_estimated_scalars", ""),
        "flag_choice_scorer_mode": flags.get("choice_scorer_mode", ""),
        "flag_decision_model": flags.get("decision_model", ""),
        "flag_decision_roles": flags.get("decision_roles", ""),
        "flag_reranker_cascade_model": flags.get("reranker_cascade_model", ""),
        "flag_reranker_cascade_band": flags.get("reranker_cascade_band", ""),
        "flag_rrf_dense_weight_mode": flags.get("rrf_dense_weight_mode", ""),
        "flag_max_coercion_hops": flags.get("max_coercion_hops", ""),
        "flag_elaboration_best_of_k": flags.get("elaboration_best_of_k", ""),
        "flag_small_universe_calibration": flags.get("small_universe_calibration", ""),
        "result_file": str(json_path),
    }


def _fmt_num(val: Any, decimals: int = 2) -> str:
    if val is None or val == "":
        return "-"
    try:
        return f"{float(val):.{decimals}f}"
    except Exception:
        return str(val)


def aggregate_matrix_results(out_dir: Path) -> Dict[str, Any]:
    """Scan all suite result JSONs under `out_dir` and emit `master_summary.{json,csv,md}`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result_files: List[Path] = []
    for sub in (*ALL_SUITES, "ablations"):
        sdir = out_dir / sub
        if sdir.is_dir():
            result_files.extend(sorted(sdir.glob("results_*.json")))

    rows: List[Dict[str, Any]] = []
    full_entries: List[Dict[str, Any]] = []
    for rf in result_files:
        try:
            payload = json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
            continue
        row = _row_from_result_payload(rf, payload)
        rows.append(row)
        full_entries.append(
            {
                "row": row,
                "init": payload.get("init", {}),
                "run_summary": payload.get("run_summary", {}),
                "refusal_breakdown": payload.get("refusal_breakdown"),
            }
        )

    rows.sort(
        key=lambda r: (
            str(r["suite"]),
            float(r["params_b"] or 0.0) if str(r["params_b"]).replace(".", "", 1).isdigit() else 99.0,
            str(r["llm"]),
            str(r["arm"]),
            str(r["run_tag"]),
        )
    )

    csv_path = out_dir / "master_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in _CSV_COLUMNS})

    json_path = out_dir / "master_summary.json"
    summary_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": str(out_dir),
        "total_runs": len(rows),
        "columns": list(_CSV_COLUMNS),
        "rows": rows,
        "runs": full_entries,
    }
    json_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    md_lines: List[str] = [
        "# STRATA Full Matrix Benchmark Summary",
        "",
        f"- Generated: `{summary_payload['generated_at']}`",
        f"- Total completed runs: `{len(rows)}`",
        "",
    ]
    suites_present = sorted({str(r["suite"]) for r in rows})
    for suite in suites_present:
        s_rows = [r for r in rows if r["suite"] == suite]
        md_lines.extend(
            [
                f"## Suite: `{suite}` ({len(s_rows)} runs)",
                "",
                "| LLM | Size | Arm | Run Tag | Pass | Acc | Mean ms | p50 ms | LLM ms | Non-LLM ms | Calls | Tokens | Tok/s | Peak RSS (MB) | Peak VRAM (MB) | GPU SM% |",
                "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in s_rows:
            pass_str = f"{r['passed']}/{r['n_tasks']} ({float(r['pass_rate'])*100:.1f}%)"
            acc_str = f"{r['acceptable']}/{r['n_tasks']} ({float(r['acceptable_rate'])*100:.1f}%)"
            md_lines.append(
                "| "
                + " | ".join(
                    [
                        str(r["llm"]),
                        str(r["params_b"]),
                        str(r["arm"]),
                        str(r["run_tag"] or "-"),
                        pass_str,
                        acc_str,
                        _fmt_num(r["mean_wall_ms"], 1),
                        _fmt_num(r["p50_wall_ms"], 1),
                        _fmt_num(r["mean_llm_wall_ms"], 1),
                        _fmt_num(r["mean_non_llm_wall_ms"], 1),
                        _fmt_num(r["mean_llm_calls"], 2),
                        str(r["total_tokens"] or 0),
                        _fmt_num(r["mean_tok_per_s"], 1),
                        _fmt_num(r["peak_proc_rss_mb"], 1),
                        _fmt_num(r["peak_proc_vram_mb"], 1),
                        _fmt_num(r["mean_proc_gpu_sm_pct"], 1),
                    ]
                )
                + " |"
            )
        md_lines.append("")

    md_path = out_dir / "master_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {
        "total_runs": len(rows),
        "csv": str(csv_path),
        "json": str(json_path),
        "md": str(md_path),
    }


def _write_manifest(out_dir: Path, manifest: Dict[str, Any]) -> None:
    (out_dir / "matrix_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="STRATA Resumable Full-Matrix Benchmark & Process-Isolated Telemetry Orchestrator"
    )
    ap.add_argument(
        "--tier",
        choices=["core", "baselines", "profiles", "flags", "full"],
        default="full",
        help="Matrix tier to schedule (default: full)",
    )
    ap.add_argument("--suites", nargs="+", choices=list(ALL_SUITES), default=list(ALL_SUITES))
    ap.add_argument("--models", nargs="*", default=None, help="Filter LLMs (default: all discovered local LLMs)")
    ap.add_argument(
        "--sweep-models",
        nargs="*",
        default=None,
        help="Representative LLMs for profiles & flags sweeps (default: 0.8B, 1.5B, 7B)",
    )
    ap.add_argument("--flags", nargs="*", default=None, help="Optional filter of flag preset names")
    ap.add_argument("--include-ablations", action="store_true", help="Also run symbolic/neural axis ablations")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-ctx-small", type=int, default=16384)
    ap.add_argument("--n-ctx-7b", type=int, default=8192)
    ap.add_argument("--n-ctx-7b-baseline", type=int, default=16384)
    ap.add_argument("--bfcl-per-split", type=int, default=40)
    ap.add_argument("--bcb-max-tasks", type=int, default=40)
    ap.add_argument("--ds1000-per-lib", type=int, default=10)
    ap.add_argument(
        "--filter-mode",
        choices=["all", "in_domain", "basis_complete"],
        default="in_domain",
        help="Fairness split for DS-1000/BigCodeBench (default: 'in_domain' — no ground-truth API filtering; 'all' unfiltered; 'basis_complete' opt-in diagnostic only).",
    )
    ap.add_argument("--out-dir", default="test_logs/full_matrix_v1")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--continue-on-error", dest="continue_on_error", action="store_true", default=True)
    ap.add_argument("--stop-on-error", dest="continue_on_error", action="store_false")
    ap.add_argument("--timeout-per-job", type=float, default=None, help="Optional per-job timeout in seconds")
    ap.add_argument("--dry-run", action="store_true", help="Print the full scheduled matrix and exit")
    ap.add_argument("--aggregate-only", action="store_true", help="Rebuild master tables from --out-dir and exit")
    args = ap.parse_args()

    out_dir = (ROOT_DIR / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        agg = aggregate_matrix_results(out_dir)
        print(f"[MATRIX] Aggregated {agg['total_runs']} runs -> {agg['csv']} | {agg['md']} | {agg['json']}")
        return

    inv = discover_local_models()
    jobs = build_matrix_jobs(
        python_exe=sys.executable,
        out_dir=out_dir,
        tier=args.tier,
        suites=args.suites,
        all_models=args.models,
        sweep_models=args.sweep_models,
        requested_flags=args.flags,
        seed=int(args.seed),
        n_ctx_small=int(args.n_ctx_small),
        n_ctx_7b=int(args.n_ctx_7b),
        n_ctx_7b_baseline=int(args.n_ctx_7b_baseline),
        bfcl_per_split=int(args.bfcl_per_split),
        bcb_max_tasks=int(args.bcb_max_tasks),
        ds1000_per_lib=int(args.ds1000_per_lib),
        filter_mode=str(args.filter_mode),
        include_ablations=bool(args.include_ablations),
        available_models=inv,
    )

    print(
        f"[MATRIX] Tier={args.tier} | Discovered LLMs={inv['llms']} | "
        f"Embedders={inv['embedders']} | DecisionModels={inv['decision_models']} | "
        f"Scheduled={len(jobs)} jobs -> {out_dir}"
    )

    if args.dry_run:
        for idx, j in enumerate(jobs, 1):
            exists_tag = "SKIP_EXISTS" if (args.resume and j.output_path.is_file()) else "RUN"
            env_tag = f" env={j.extra_env}" if j.extra_env else ""
            print(f"[{idx:03d}/{len(jobs):03d}] [{exists_tag:<11}] [{j.tier:<9}] {j.job_id:<62} -> {j.output_path.name}{env_tag}")
        return

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    manifest_jobs: List[Dict[str, Any]] = []
    t_matrix0 = time.perf_counter()

    for idx, j in enumerate(jobs, 1):
        if args.resume and j.output_path.is_file():
            print(f"[{idx:03d}/{len(jobs):03d}] [RESUME-SKIP] {j.job_id} ({j.output_path.name})", flush=True)
            manifest_jobs.append(
                {
                    "job_id": j.job_id,
                    "tier": j.tier,
                    "suite": j.suite,
                    "status": "skipped_existing",
                    "output_path": str(j.output_path),
                }
            )
            continue

        j.output_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env.update(j.extra_env)
        log_file = logs_dir / f"{j.job_id}.log"

        print(f"[{idx:03d}/{len(jobs):03d}] [START] {j.job_id} ({j.description})", flush=True)
        t_j0 = time.perf_counter()
        rc = -1
        err_note = ""
        try:
            with log_file.open("w", encoding="utf-8") as lfh:
                lfh.write("CMD: " + " ".join(j.cmd) + "\n")
                if j.extra_env:
                    lfh.write(f"EXTRA_ENV: {j.extra_env}\n")
                lfh.write("-" * 72 + "\n")
                lfh.flush()
                proc = subprocess.run(
                    j.cmd,
                    cwd=str(ROOT_DIR),
                    env=env,
                    stdout=lfh,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout_per_job,
                    check=False,
                )
                rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            err_note = f"Timed out after {args.timeout_per_job}s"
            rc = 124
        except Exception as exc:
            err_note = str(exc)
            rc = 1

        dt_s = round(time.perf_counter() - t_j0, 2)
        ok_job = rc == 0 and j.output_path.is_file()
        status_str = "completed" if ok_job else f"failed_rc_{rc}"
        print(
            f"[{idx:03d}/{len(jobs):03d}] [{'OK' if ok_job else 'FAIL'}] {j.job_id} "
            f"rc={rc} in {dt_s:.1f}s -> {log_file.name}",
            flush=True,
        )
        manifest_jobs.append(
            {
                "job_id": j.job_id,
                "tier": j.tier,
                "suite": j.suite,
                "arm": j.arm,
                "llm": j.llm,
                "run_tag": j.run_tag,
                "status": status_str,
                "returncode": rc,
                "elapsed_s": dt_s,
                "output_path": str(j.output_path),
                "log_path": str(log_file),
                "error": err_note,
            }
        )
        _write_manifest(
            out_dir,
            {
                "tier": args.tier,
                "suites": list(args.suites),
                "seed": int(args.seed),
                "elapsed_total_s": round(time.perf_counter() - t_matrix0, 2),
                "completed": sum(1 for m in manifest_jobs if m["status"] == "completed"),
                "skipped_existing": sum(1 for m in manifest_jobs if m["status"] == "skipped_existing"),
                "failed": sum(1 for m in manifest_jobs if str(m["status"]).startswith("failed")),
                "total_scheduled": len(jobs),
                "jobs": manifest_jobs,
            },
        )
        aggregate_matrix_results(out_dir)

        if not ok_job and not args.continue_on_error:
            print(f"[MATRIX] Stopping early on failure in {j.job_id} (see {log_file})", file=sys.stderr)
            raise SystemExit(rc if rc != 0 else 1)

    agg = aggregate_matrix_results(out_dir)
    print(
        f"[MATRIX] Finished {len(jobs)} scheduled jobs in {time.perf_counter() - t_matrix0:.1f}s | "
        f"Master CSV: {agg['csv']} | Master MD: {agg['md']}"
    )


if __name__ == "__main__":
    main()
