"""Unit tests for per-layer pipeline timings, process-isolated telemetry, and full-matrix aggregation."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.process_telemetry import ProcessResourceMonitor, compute_run_summary
from benchmarks.run_full_matrix import aggregate_matrix_results, build_matrix_jobs
from coercion_graph import CarrierLattice
from schema import MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline


def _slot(carrier: str, *, value_class: str = "data", required: bool = True) -> SlotSpec:
    return SlotSpec(carrier=carrier, value_class=value_class, required=required)


def test_strata_pipeline_populates_layer_timings_ms() -> None:
    m_core = MorphismSpec(
        morphism_id="CORE_ID",
        module_name="python_core",
        docstring="Identity helper.",
        code_template="{res} = {x}",
        dependencies=[],
        domain={"x": _slot("str", value_class="data")},
        codomain={"res": _slot("str", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    m_work = MorphismSpec(
        morphism_id="WORK_FMT",
        module_name="work_mod",
        docstring="Format tag string.",
        code_template="{res} = f'tag:{x}'",
        dependencies=[],
        domain={"x": _slot("str", value_class="literal")},
        codomain={"res": _slot("str", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    lattice = CarrierLattice(type_parents={"str": ["any"], "int": ["any"]}, state_parents={})

    # 1. J1 formal-syntax success + sandbox timing
    pipe = StrataPipeline(
        [m_core, m_work],
        lattice,
        has_llm=False,
        core_modules=("python_core",),
        sandbox_exec_fn=lambda code, **_kw: {"success": True, "results": {"out": "tag:hi"}},
    )
    res_ok = pipe.run('out = work_mod::WORK_FMT(x="hi")', execute=True)
    assert res_ok.ok, res_ok.error
    lt = res_ok.layer_timings_ms
    assert lt.get("total_pipeline_ms", -1.0) >= 0.0
    for key in ("layer0_decompose_ms", "layer1_retrieve_ms", "layer2_plan_ms", "layer3_lower_ms", "layer5_sandbox_ms"):
        assert key in lt and lt[key] >= 0.0

    # 2. J1 refusal path populates total_pipeline_ms + layer0_decompose_ms
    res_ref = pipe.run("not_valid_syntax ::: ???")
    assert not res_ref.ok
    assert res_ref.layer_timings_ms.get("total_pipeline_ms", -1.0) >= 0.0
    assert res_ref.layer_timings_ms.get("layer0_decompose_ms", -1.0) >= 0.0

    # 3. J2 elaboration path populates layer4_elaborate_ms + layer5_sandbox_ms cleanly
    def _mock_gen(_u: str, _s=None, _sys: str = "", **_kw) -> str:
        return "```python\ndef solve_fn(x: str) -> str:\n    return x\n```"

    pipe_j2 = StrataPipeline(
        [m_core, m_work],
        lattice,
        has_llm=True,
        generate_fn=_mock_gen,
        core_modules=("python_core",),
        sandbox_exec_fn=lambda code, **_kw: {"success": True, "results": {}},
    )
    res_j2 = pipe_j2.run(
        "Return x unchanged",
        execute=True,
        function_name="solve_fn",
        function_params=["x"],
        initial_env={"x": "str"},
        synthesis_mode="elaboration",
    )
    assert res_j2.ok, res_j2.error
    assert res_j2.layer_timings_ms.get("layer4_elaborate_ms", -1.0) >= 0.0
    assert res_j2.layer_timings_ms.get("layer5_sandbox_ms", -1.0) >= 0.0
    assert res_j2.layer_timings_ms.get("total_pipeline_ms", -1.0) >= 0.0


def test_process_resource_monitor_and_compute_run_summary() -> None:
    with ProcessResourceMonitor(sample_interval_s=0.02) as mon:
        _ = sum(i * i for i in range(50000))

    s = mon.summary
    assert s["wall_ms"] >= 0.0
    assert s["sample_count"] >= 1
    assert s["ram_mb"]["peak_rss_mb"] is not None and s["ram_mb"]["peak_rss_mb"] > 0.0
    assert s["ram_mb"]["hwm_mb"] is not None and s["ram_mb"]["hwm_mb"] > 0.0
    assert s["cpu"]["total_cpu_s"] >= 0.0
    assert s["cpu"]["proc_cpu_util_pct"] >= 0.0
    assert "peak_proc_mb" in s["vram_mb"]
    assert "proc_sm_mean_pct" in s["gpu_util_pct"]

    records: List[Dict[str, Any]] = [
        {
            "status": "PASSED",
            "passed": True,
            "acceptable": True,
            "certificate_tier": "CERTIFIED_SMC",
            "wall_ms": 120.0,
            "llm_wall_ms": 100.0,
            "non_llm_wall_ms": 20.0,
            "llm_calls": 2,
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "total_tokens": 250,
            "tokens_per_sec": 500.0,
            "layer_timings_ms": {"layer0_decompose_ms": 50.0, "layer1_retrieve_ms": 10.0, "total_pipeline_ms": 120.0},
            "telemetry": {
                "ram_mb": {"peak_rss_mb": 400.0, "mean_rss_mb": 380.0, "hwm_mb": 410.0},
                "vram_mb": {"peak_proc_mb": 900.0, "mean_proc_mb": 850.0, "torch_alloc_peak_mb": 320.0},
                "gpu_util_pct": {"proc_sm_peak_pct": 60, "proc_sm_mean_pct": 45.0, "proc_mem_peak_pct": 25, "proc_mem_mean_pct": 20.0},
                "cpu": {"proc_cpu_util_pct": 120.0, "total_cpu_s": 0.14},
            },
        },
        {
            "status": "REFUSED_OK",
            "passed": False,
            "acceptable": True,
            "certificate_tier": "REFUSED",
            "refusal_kind": "OUT_OF_UNIVERSE",
            "wall_ms": 80.0,
            "llm_wall_ms": 40.0,
            "non_llm_wall_ms": 40.0,
            "llm_calls": 1,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "tokens_per_sec": 500.0,
            "layer_timings_ms": {"layer0_decompose_ms": 30.0, "layer1_retrieve_ms": 10.0, "total_pipeline_ms": 80.0},
            "telemetry": {
                "ram_mb": {"peak_rss_mb": 420.0, "mean_rss_mb": 390.0, "hwm_mb": 425.0},
                "vram_mb": {"peak_proc_mb": 920.0, "mean_proc_mb": 860.0, "torch_alloc_peak_mb": 340.0},
                "gpu_util_pct": {"proc_sm_peak_pct": 70, "proc_sm_mean_pct": 55.0, "proc_mem_peak_pct": 30, "proc_mem_mean_pct": 22.0},
                "cpu": {"proc_cpu_util_pct": 100.0, "total_cpu_s": 0.08},
            },
        },
    ]
    rs = compute_run_summary(records, {"init_ms": 500.0}, total_wall_s=1.5)
    assert rs["n_tasks"] == 2
    assert rs["passed"] == 1 and rs["acceptable"] == 2
    assert rs["layer_timings_mean_ms"]["layer0_decompose_ms"] == 40.0
    assert rs["tokens"]["total_all"] == 370
    assert rs["tokens"]["mean_tokens_per_sec"] == 500.0
    assert rs["llm_calls"]["total"] == 3
    assert rs["process_resources"]["peak_proc_rss_mb"] == 420.0
    assert rs["process_resources"]["peak_proc_vram_mb"] == 920.0
    assert rs["process_resources"]["peak_proc_gpu_sm_pct"] == 70


def test_full_matrix_job_generation_and_aggregation(tmp_path: Path) -> None:
    inv = {
        "llms": [
            "qwen2.5-0.5b-instruct",
            "qwen2.5-coder-0.5b-instruct",
            "qwen3-0.6b-instruct",
            "qwen3.5-0.8b-instruct",
            "qwen2.5-coder-1.5b-instruct",
            "Qwen2.5-Coder-7B-Instruct-GGUF",
        ],
        "embedders": [
            "embeddinggemma-300m",
            "jina-embeddings-v5-text-nano",
            "jina-embeddings-v5-text-small",
        ],
        "rerankers": ["jina-reranker-v3.5"],
        "decision_models": ["valen-decision-1.5-2b"],
    }

    jobs_full = build_matrix_jobs(out_dir=tmp_path, tier="full", available_models=inv)
    out_paths = [j.output_path for j in jobs_full]
    assert len(out_paths) == len(set(out_paths)), "Matrix generated duplicate output paths!"
    assert len(jobs_full) > 100

    # Verify 7B context cap + CPU offload for Valen presets
    valen_7b = [
        j for j in jobs_full
        if j.llm == "Qwen2.5-Coder-7B-Instruct-GGUF" and j.flag_preset == "cascade_valen"
    ]
    assert len(valen_7b) == 4
    for vj in valen_7b:
        assert "--n-ctx" in vj.cmd and vj.cmd[vj.cmd.index("--n-ctx") + 1] == "8192"
        assert vj.extra_env.get("STRATA_RERANKER_CPU_OFFLOAD") == "1"

    # Verify filtering works cleanly
    jobs_filtered = build_matrix_jobs(
        out_dir=tmp_path,
        tier="core",
        suites=["bfcl"],
        all_models=["qwen3-0.6b-instruct"],
        available_models=inv,
    )
    assert len(jobs_filtered) == 1
    assert jobs_filtered[0].params_b == 0.6

    # Verify aggregate_matrix_results emits valid JSON, CSV, and Markdown
    bfcl_dir = tmp_path / "bfcl"
    bfcl_dir.mkdir(parents=True, exist_ok=True)
    sample_payload = {
        "schema_version": "strata_bench_0.1",
        "benchmark": "BFCL_v3",
        "arm": "strata_O_rr",
        "model_id": "strata_o_rr_qwen3.5-0.8b-instruct",
        "model_display": "STRATA Profile O [RR] (qwen3.5-0.8b-instruct)",
        "family": "STRATA",
        "params_b": 0.8,
        "run_tag": "cascade_valen",
        "init": {
            "profile": "O",
            "embedder": "embeddinggemma-300m",
            "reranker": True,
            "reranker_model": "jina-reranker-v3.5+valen-decision-1.5-2b",
            "init_ms": 1200.0,
            "flags": {
                "schema_decode_mode": "direct_gbnf",
                "binder_grounding_mode": "schema_aware",
                "allow_model_estimated_scalars": False,
                "choice_scorer_mode": "auto",
                "reranker_cascade_model": "valen-decision-1.5-2b",
                "reranker_cascade_band": "auto",
                "rrf_dense_weight_mode": "auto",
                "max_coercion_hops": 4,
                "elaboration_best_of_k": 1,
                "small_universe_calibration": True,
            },
        },
        "records": [
            {
                "status": "PASSED",
                "passed": True,
                "acceptable": True,
                "certificate_tier": "CERTIFIED_SMC",
                "wall_ms": 250.0,
                "llm_wall_ms": 200.0,
                "non_llm_wall_ms": 50.0,
                "llm_calls": 2,
                "prompt_tokens": 300,
                "completion_tokens": 60,
                "total_tokens": 360,
                "tokens_per_sec": 300.0,
                "layer_timings_ms": {"layer0_decompose_ms": 90.0, "layer1_retrieve_ms": 15.0},
                "telemetry": {
                    "ram_mb": {"peak_rss_mb": 1100.0, "mean_rss_mb": 1050.0, "hwm_mb": 1150.0},
                    "vram_mb": {"peak_proc_mb": 2100.0, "mean_proc_mb": 2000.0, "torch_alloc_peak_mb": 900.0},
                    "gpu_util_pct": {"proc_sm_peak_pct": 50, "proc_sm_mean_pct": 35.0, "proc_mem_peak_pct": 20, "proc_mem_mean_pct": 15.0},
                    "cpu": {"proc_cpu_util_pct": 110.0, "total_cpu_s": 0.28},
                },
            }
        ],
    }
    (bfcl_dir / "results_bfcl_strata_O_rr_qwen3.5-0.8b-instruct_s42_cascade_valen.json").write_text(
        json.dumps(sample_payload, indent=2),
        encoding="utf-8",
    )
    agg = aggregate_matrix_results(tmp_path)
    assert agg["total_runs"] == 1
    assert Path(agg["json"]).is_file() and Path(agg["csv"]).is_file() and Path(agg["md"]).is_file()
    with Path(agg["csv"]).open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 1
    assert csv_rows[0]["suite"] == "bfcl"
    assert csv_rows[0]["flag_reranker_cascade_model"] == "valen-decision-1.5-2b"
    assert float(csv_rows[0]["peak_proc_vram_mb"]) == 2100.0
    assert float(csv_rows[0]["l0_decomp_ms"]) == 90.0
