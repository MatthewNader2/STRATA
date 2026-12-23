from __future__ import annotations

import ast
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.ceiling_analysis import analyze_results_file, classify_record
from benchmarks.domain_coverage import extract_code_api_symbols, is_task_basis_complete
from benchmarks.eval_quant_isolation import _run_one
from benchmarks.evaluators import MEDIA_FIXTURES_DIR, verify_task_artifacts
from benchmarks.external_bfcl import classify_bfcl_strata_refusal
from benchmarks.external_bigcodebench import _load_frozen_task_ids_file as _load_bcb_ids
from benchmarks.external_ds1000 import (
    _load_frozen_task_ids_file as _load_ds_ids,
    _run_ds1000_gguf,
    format_ds1000_solution_for_context,
)
from benchmarks.run_ablations import apply_pipeline_ablation
from benchmarks.run_local import infer_gguf_quant
from benchmarks.suites import V2_EXPANDED_TASKS
from coercion_graph import CoercionEdge, CoercionSubcategory, ObjectSignature
from morphism_retriever import MorphismRetriever
from scripts.contract_test_manifests import check_morphism_signature
from type_system import CarrierLattice


def test_infer_gguf_quant_extracts_actual_quant_from_path_or_name():
    mm_q6 = SimpleNamespace(llm_model_path="/models/Qwen2.5-Coder-7B-Q6_K.gguf")
    assert infer_gguf_quant(mm=mm_q6, llm_name="qwen2.5-coder-7b-q4") == "Q6_K"
    assert infer_gguf_quant("model-Q4_K_M.gguf") == "Q4_K_M"
    assert infer_gguf_quant("model-Q8_0.gguf") == "Q8_0"
    assert infer_gguf_quant("model-UD-IQ4_XS.gguf") == "UD-IQ4_XS"
    assert infer_gguf_quant("model-f16.gguf") == "F16"
    assert infer_gguf_quant("unquantized-custom-name") == "unknown"


def test_apply_pipeline_ablation_actually_disables_coercion_and_h0_gate():
    lattice = CarrierLattice()
    cg = CoercionSubcategory(
        edges=(
            CoercionEdge(
                morphism={"morphism_id": "E_INT_FLOAT"},
                morphism_id="E_INT_FLOAT",
                module="core",
                domain_slot="x",
                codomain_slot="out",
                src=ObjectSignature(carrier="int"),
                dst=ObjectSignature(carrier="float"),
                cost=1.0,
                lossy=False,
                deltas=(),
            ),
        ),
        lattice=lattice,
    )
    ret = MorphismRetriever(
        morphisms=[
            {
                "morphism_id": "M_A",
                "module_name": "alpha",
                "docstring": "Alpha op",
                "domain": {"x": {"carrier": "int"}},
                "codomain": {"y": {"carrier": "float"}},
            }
        ],
        lattice=lattice,
        embed_fn=lambda texts, mode="document": [[1.0, 0.0] for _ in texts],
    )
    ret._conformal_threshold = 0.72
    ret._conformal_dense_threshold = 0.61
    ret._conformal_dense_pool_floor = 0.55
    ret._conformal_median = 0.85
    ret._coercible_carrier_edges = {"int": {"float"}}

    pipe = SimpleNamespace(
        lattice=lattice,
        coercion_graph=cg,
        planner=SimpleNamespace(coercion_graph=cg, max_coercion_hops=3),
        retriever=ret,
    )

    apply_pipeline_ablation(pipe, "no_coercion_graph")
    assert len(pipe.coercion_graph.edges) == 0
    assert len(pipe.planner.coercion_graph.edges) == 0
    assert pipe.planner.max_coercion_hops == 0
    assert pipe.retriever._coercible_carrier_edges == {}

    apply_pipeline_ablation(pipe, "no_h0_ood_gate")
    assert ret.ood_dense_threshold == 0.0
    assert ret.ood_lex_override_coverage == 0.0
    assert ret.ood_rerank_threshold == 0.0
    assert ret.effective_rerank_threshold() == 0.0
    assert ret.effective_entailment_upper_threshold() == 0.0
    assert ret._conformal_dense_threshold == 0.0
    assert ret._conformal_dense_pool_floor == 0.0
    # Must stay disabled even if auto_calibrate_conformal is invoked afterward.
    assert ret.auto_calibrate_conformal() == {}
    assert ret.effective_rerank_threshold() == 0.0


def test_domain_coverage_dedents_fragments_and_fails_closed_on_syntax_error():
    indented_fn_body = "    x = np.mean(arr)\n    return np.std(x)\n"
    syms = extract_code_api_symbols(indented_fn_body)
    assert syms is not None
    assert {"mean", "std"}.issubset(syms)

    # Return fragment without enclosing def should also parse cleanly.
    ret_frag = "    return np.cumsum(arr)\n"
    syms_ret = extract_code_api_symbols(ret_frag)
    assert syms_ret == {"cumsum"}

    # Unparseable non-empty code must fail closed instead of returning empty set.
    bad_code = "def broken(:\n    return np.mean(x)"
    assert extract_code_api_symbols(bad_code) is None
    ok, missing = is_task_basis_complete(
        {"canonical_solution": bad_code},
        required_domains=["numpy"],
        loaded_tokens={"numpy"},
        code_field="canonical_solution",
        universe_api_symbols={"mean"},
    )
    assert ok is False
    assert missing == ["UNPARSEABLE_CODE"]


def test_frozen_task_ids_file_loader_supports_json_and_lines(tmp_path: Path):
    json_f = tmp_path / "ids.json"
    json_f.write_text(json.dumps(["BigCodeBench_1", "BigCodeBench_2"]), encoding="utf-8")
    assert _load_bcb_ids(str(json_f)) == ["BigCodeBench_1", "BigCodeBench_2"]

    txt_f = tmp_path / "ids.txt"
    txt_f.write_text("# comment\nds1000_numpy_0\n\nds1000_pandas_5\n", encoding="utf-8")
    assert _load_ds_ids(str(txt_f)) == ["ds1000_numpy_0", "ds1000_pandas_5"]


def test_sqlite_clean_table_resolves_csv_from_media_fixtures(tmp_path: Path):
    src_csv = MEDIA_FIXTURES_DIR / "input.csv"
    assert src_csv.is_file()
    import csv

    with open(src_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = [c for c in (reader.fieldnames or []) if c]
        null_tokens = {"", "nan", "na", "null", "none"}
        clean_rows = [
            r for r in reader
            if all(r.get(c) is not None and str(r.get(c)).strip().lower() not in null_tokens for c in cols)
        ]

    db_file = tmp_path / "out.db"
    conn = sqlite3.connect(str(db_file))
    col_defs = ", ".join(f'"{c}" TEXT' for c in cols)
    conn.execute(f'CREATE TABLE "clean_data" ({col_defs})')
    placeholders = ", ".join("?" for _ in cols)
    conn.executemany(
        f'INSERT INTO "clean_data" VALUES ({placeholders})',
        [[r[c] for c in cols] for r in clean_rows],
    )
    conn.commit()
    conn.close()

    err = verify_task_artifacts(
        {
            "artifact_spec": {
                "type": "sqlite_clean_table",
                "db_path": "out.db",
                "table": "clean_data",
                "source_csv": "input.csv",
            }
        },
        tmp_path,
        input_csv_path=None,
    )
    assert err is None


def test_ds1000_gguf_formats_solution_for_context(tmp_path: Path):
    prompt = "Problem:\n<code>\ndef solve(x):\n    # return the solution in this function\n    # result = ...\n    return result\n</code>\n"
    raw_code = "result = x + 1\nreturn result"
    expected_fmt = format_ds1000_solution_for_context(raw_code, prompt)
    assert expected_fmt.startswith("    ")

    captured = {}

    class _FakeLLM:
        def create_chat_completion(self, **kw):
            return {"choices": [{"message": {"content": f"```python\n{raw_code}\n```"}}]}

    class _FakeMM:
        llm = _FakeLLM()
        llm_model_path = "/models/fake-Q6_K.gguf"

        def _load_llm(self, *a, **kw):
            return None

        def cleanup(self, release_reranker=True):
            return None

    def _fake_eval(code, task, timeout=20.0):
        captured["code"] = code
        return {"status": "PASSED", "passed": True, "acceptable": True, "detail": "ok"}

    args = SimpleNamespace(
        arm="pure_gguf",
        llm="fake-q6",
        embedder="",
        rag_top_k=4,
        n_ctx=2048,
        max_tokens=64,
        temperature=0.0,
        timeout=5.0,
        seed=42,
        run_tag="unit",
    )
    task = {
        "id": "ds1000_numpy_0",
        "group": "ds1000_numpy",
        "kind": "ds1000_exec",
        "prompt": prompt,
        "code_context": "",
        "reference_code": "",
    }
    hook = SimpleNamespace(
        reset=lambda: None,
        llm_wall_ms=1.0,
        calls=1,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
    )
    with patch("inference.ModelManager.get_instance", return_value=_FakeMM()), \
         patch("inference.select_optimal_llm", return_value="fake-q6"), \
         patch("hardware.HardwareProfiler.get_optimal_device", return_value="cpu"), \
         patch("benchmarks.external_ds1000.evaluate_ds1000_code", side_effect=_fake_eval):
        out_path = _run_ds1000_gguf(args, [task], hook, tmp_path)

    assert captured["code"] == expected_fmt
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["quant"] == "Q6_K"


def test_bfcl_refusal_does_not_inflate_internal_aborts():
    for ood_kind in ("OUT_OF_UNIVERSE", "NO_MATCHING_OPERATION", "UNAVAILABLE_DOMAIN"):
        ev, exact_ood, zero_call = classify_bfcl_strata_refusal(False, ood_kind, "ood")
        assert ev["status"] == "REFUSED_OK"
        assert ev["acceptable"] is True
        assert exact_ood is True
        assert zero_call is True

    for abort_kind in ("UNDER_SPECIFIED", "TYPE_MISMATCH", "UNCOMPOSABLE_TYPES", "MISSING_EXTERNAL_ASSET", "AMBIGUITY"):
        ev, exact_ood, zero_call = classify_bfcl_strata_refusal(False, abort_kind, "internal")
        assert ev["acceptable"] is False
        assert ev["status"] == f"WRONG_REFUSAL_CATEGORY:{abort_kind}"
        assert exact_ood is False
        assert zero_call is True


def test_eval_quant_isolation_and_ceiling_analysis_and_suite_label(tmp_path: Path):
    run_out = tmp_path / "demo_model"
    run_out.mkdir(parents=True)
    res_file = run_out / "results_strata_O_demo_model.json"
    res_file.write_text(
        json.dumps(
            {
                "quant": "Q8_0",
                "run_summary": {
                    "pass_rate": 0.5,
                    "acceptable_rate": 0.75,
                    "tokens": {"total_all": 1234},
                    "process_resources": {"peak_proc_vram_mb": 2048.5},
                },
                "records": [
                    {
                        "expected": "synthesize",
                        "acceptable": False,
                        "passed": False,
                        "status": "OUT_OF_UNIVERSE",
                        "refusal_kind": "OUT_OF_UNIVERSE",
                    },
                    {
                        "expected": "synthesize",
                        "acceptable": True,
                        "passed": True,
                        "status": "PASSED",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    fake_args = SimpleNamespace(
        profile="O",
        embedder="eg",
        seed=42,
        reranker=True,
        quant_pref="auto",
    )
    with patch("benchmarks.eval_quant_isolation.subprocess.run", return_value=SimpleNamespace(returncode=0, stderr="")):
        rec = _run_one("demo_model", fake_args, tmp_path)
    assert rec["quant"] == "Q8_0"
    assert rec["pass_rate"] == 0.5
    assert rec["acceptable_rate"] == 0.75
    assert rec["total_tokens"] == 1234
    assert rec["peak_vram_mb"] == 2048.5

    cls_rec = classify_record(
        {
            "expected": "synthesize",
            "acceptable": False,
            "passed": False,
            "status": "OUT_OF_UNIVERSE",
            "refusal_kind": "OUT_OF_UNIVERSE",
        }
    )
    assert cls_rec["retrieval_ood_blocked"] is True
    report = analyze_results_file(res_file)
    assert report["retrieval_ood_blocked"] == 1
    assert report["c_univ_strict"] == 0.5

    ambig_task = next(t for t in V2_EXPANDED_TASKS if t["id"] == "v2_nl_bound_ambiguous")
    assert ambig_task["expected"] == "refuse"


def test_contract_verifier_catches_undeclared_placeholders_and_fixtures_are_clean():
    req_data = json.loads((ROOT_DIR / "modules" / "requests.json").read_text(encoding="utf-8"))
    req_ctx = next(m for m in req_data["morphisms"] if m["morphism_id"] == "REQ_SESSION_CONTEXT")
    assert "{session}" not in req_ctx["code_template"]
    res_ok = check_morphism_signature(req_ctx)
    assert res_ok["status"] != "FAIL_UNDECLARED_PLACEHOLDER"

    bad_morph = {
        "morphism_id": "BAD_TMPL",
        "module_name": "demo",
        "code_template": "{out} = demo.run({ghost})",
        "dependencies": [],
        "domain": {},
        "codomain": {"out": {"carrier": "int"}},
    }
    res_bad = check_morphism_signature(bad_morph)
    assert res_bad["status"] == "FAIL_UNDECLARED_PLACEHOLDER"
    assert "ghost" in res_bad["detail"]

    robo_md = (ROOT_DIR / "benchmarks" / "fixtures" / "heldout_roboguard" / "roboguard_docs.md").read_text(encoding="utf-8")
    assert "CELL-R1" not in robo_md
    sig_line = next(ln for ln in robo_md.splitlines() if "roboguard.verify_interlock(" in ln)
    sig_expr = sig_line.split("`", 2)[1].split(".", 1)[1]
    ast.parse(f"def {sig_expr}:\n    pass\n")

    aeth_md = (ROOT_DIR / "benchmarks" / "fixtures" / "aetheris" / "aetheris_docs.md").read_text(encoding="utf-8")
    assert "TEM00" not in aeth_md
    assert "OPT-NORTH-2" not in aeth_md
