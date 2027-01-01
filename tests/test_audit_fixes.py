"""Regression micro-tests for all confirmed final_matrix_v2 audit & layer-probe fixes."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from contract_ir import FormalContractSpec, PostconditionClause
from drivers.python.gevr_sandbox import GEVRSandbox
from drivers.python_driver import PythonLanguageDriver
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch, MorphismRetriever
from strata_pipeline import StrataPipeline
from universe_db import load_compiled_universe
from witness_synthesizer import (
    synthesize_type_directed_script_witness,
    synthesize_type_directed_witness,
)


def _load_pipe() -> StrataPipeline:
    compiled = load_compiled_universe(REPO / "modules" / "universe.db")
    return StrataPipeline.from_compiled_universe(compiled, has_llm=False)


def test_phase1_elaborator_overloads_and_unions() -> None:
    pipe = _load_pipe()
    sig_idx = pipe._ensure_signature_index()
    drv = PythonLanguageDriver()

    cases = [
        (
            "import pandas as pd\nimport numpy as np\na = np.zeros((2, 2))\ndf = pd.DataFrame(a, columns=['x', 'y'])",
            {},
        ),
        (
            "import pandas as pd\nrows = [[1, 2], [3, 4]]\ndf = pd.DataFrame(rows, columns=['x', 'y'])",
            {},
        ),
        ("import numpy as np\na = np.random.uniform(0.0, 1.0, size=10)", {}),
        ("import pandas as pd\ndef f(df):\n    return df.sort_values(by='a')", {"df": "DataFrame"}),
        ("import pandas as pd\ndef f(df):\n    return df.drop(['a', 'b'], axis=1)", {"df": "DataFrame"}),
        ("import matplotlib.pyplot as plt\ndef f(ax):\n    ax.xaxis_date()\n    return ax", {"ax": "Axes"}),
        ("import pandas as pd\ndef f(df, df2):\n    return df.equals(df2)", {"df": "DataFrame", "df2": "DataFrame"}),
        ("import matplotlib.pyplot as plt\ndef f(ax):\n    ax.bar([1, 2], [3, 4])\n    return ax", {"ax": "Axes"}),
    ]
    for code, env in cases:
        el = drv.elaborate_code(
            f"```python\n{code}\n```",
            universe_index=sig_idx,
            coercion_graph=pipe.coercion_graph,
            lattice=pipe.lattice,
            unit_algebra=pipe.unit_algebra,
            initial_env=env,
            allow_external_open_world=True,
        )
        assert el.ok, f"Expected ok=True for:\n{code}\nGot {el.refusal_kind}: {el.diagnostics}"


def test_phase1_unicode_punctuation_sanitized_safely() -> None:
    drv = PythonLanguageDriver()
    assert drv.extract_code_block("```python\nx = 1 \u2014 2\n```") == "x = 1 - 2"
    # Valid UTF-8 string literals must remain untouched
    kept = drv.extract_code_block('```python\ns = "a \u2014 b"\n```')
    assert "\u2014" in kept


def test_phase1_sandbox_caught_network_block_is_extrinsic() -> None:
    drv = PythonLanguageDriver()
    sb = GEVRSandbox()
    w_res = sb.execute(
        "import urllib.request\n"
        "try:\n"
        "    urllib.request.urlopen('http://example.com')\n"
        "except Exception as exc:\n"
        "    raise ValueError(f'wrapped: {exc}')\n"
    )
    assert not w_res.get("success", False)
    assert w_res.get("error_kind") == "security"
    assert w_res.get("exception_meta", {}).get("is_security_policy") is True
    inapp, msg = drv.classify_witness_failure(w_res, is_synthetic_witness=True)
    assert inapp is True and msg == "WITNESS_INAPPLICABLE"


def test_phase2_contract_driven_witness_and_no_untyped_list_stub() -> None:
    pipe = _load_pipe()
    drv = PythonLanguageDriver()

    # 1. DataFrame witness with column contract must NOT call sns.load_dataset('a')
    fc = FormalContractSpec(
        preconditions=[
            PostconditionClause(expr="df.columns.contains('Date')", kind="relational", source="slm_contract"),
            PostconditionClause(expr="df.columns.contains('Sales')", kind="relational", source="slm_contract"),
        ]
    )
    w_df = synthesize_type_directed_witness(
        function_name="task_func",
        function_params=["df"],
        initial_env={"df": "DataFrame"},
        morphisms=pipe.morphisms,
        lattice=pipe.lattice,
        formal_contract=fc,
        driver=drv,
    )
    assert w_df is not None
    setup_df, _ = w_df
    assert "load_dataset" not in setup_df
    assert "Date" in setup_df and "Sales" in setup_df

    # 2. Unresolved `any` script env must return None instead of fabricating `[1, 2]`
    assert (
        synthesize_type_directed_script_witness(
            target_var="data1",
            initial_env={"data": "any"},
            morphisms=pipe.morphisms,
            lattice=pipe.lattice,
            driver=drv,
        )
        is None
    )


def test_phase3_retriever_query_includes_scalar_param_values() -> None:
    pipe = _load_pipe()
    ret = MorphismRetriever(
        pipe.morphisms,
        lattice=pipe.lattice,
        embed_fn=lambda texts: [[0.1] * 8 for _ in texts],
    )
    term = IntentTerm(
        id="n2",
        intent="hash data",
        module_hint="cryptography",
        inputs=["data"],
        outputs=["h"],
        params={"algorithm": TermArg(value="sha256", value_class="literal", provenance="prompt")},
    )
    prep, _ = ret._prepare_term_query(term, "slm_compiled", top_k=5)
    assert prep is not None
    assert "algorithm=sha256" in prep.query


def test_phase3_planner_blocks_cross_module_under_spec_fallback() -> None:
    pipe = _load_pipe()
    by_id = {m.morphism_id: m for m in pipe.morphisms}
    pt = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt='read image "input.png", convert to grayscale, and detect Canny edges',
        assets={"img_in": TermArg(value="input.png", value_class="external_asset", provenance="prompt")},
        required_modules=["cv2"],
        terms=[
            IntentTerm(id="n1", intent="read image", module_hint="cv2", inputs=["img_in"], outputs=["img"]),
            IntentTerm(id="n2", intent="convert to grayscale", module_hint="cv2", inputs=["img"], outputs=["gray"]),
            IntentTerm(id="n3", intent="detect Canny edges", module_hint="cv2", inputs=["gray"], outputs=["edges"]),
        ],
        deliverable="edges",
    )

    def _cm(mid: str, score: float) -> CandidateMatch:
        m = by_id[mid]
        return CandidateMatch(
            morphism=m,
            morphism_id=mid,
            module=str(m.module_name).lower(),
            score=score,
            match_mode="hybrid",
            dense_score=score,
            bm25_score=1.0,
            lex_coverage=1.0,
        )

    cands = {
        "n1": [_cm("CV2_IMREAD", 0.90), _cm("PILLOW_IMAGE_OPEN", 0.78)],
        "n2": [_cm("CV2_CVT_COLOR_BGR2GRAY", 0.90), _cm("PILLOW_CONVERT_TO_GRAYSCALE", 0.82)],
        "n3": [_cm("CV2_CANNY", 0.89), _cm("PILLOW_FILTER_FIND_EDGES", 0.75)],
    }
    res = pipe.planner.derive(pt, cands)
    assert not res.ok
    assert res.refusal_kind == "UNDER_SPECIFIED", f"Got {res.refusal_kind}: {res.reason}"
    assert "CV2_CANNY" in (res.reason or "")


def test_phase3_planner_distractor_missing_asset_does_not_mask_error() -> None:
    pipe = _load_pipe()
    by_id = {m.morphism_id: m for m in pipe.morphisms}
    pt = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load csv 'input.csv' and write to sqlite 'metrics.db'",
        assets={
            "csv_in": TermArg(value="input.csv", value_class="external_asset", provenance="prompt"),
            "db_out": TermArg(value="metrics.db", value_class="external_asset", provenance="prompt"),
        },
        required_modules=["pandas", "sqlite3"],
        terms=[
            IntentTerm(id="n1", intent="load csv", module_hint="pandas", inputs=["csv_in"], outputs=["df"]),
            IntentTerm(id="n2", intent="write table", module_hint="pandas", inputs=["df", "db_out"], outputs=["out"]),
        ],
        deliverable="out",
    )

    def _cm(mid: str, score: float) -> CandidateMatch:
        m = by_id[mid]
        return CandidateMatch(
            morphism=m,
            morphism_id=mid,
            module=str(m.module_name).lower(),
            score=score,
            match_mode="hybrid",
            dense_score=score,
            bm25_score=1.0,
            lex_coverage=1.0,
        )

    cands = {
        "n1": [_cm("PD_READ_CSV", 0.90)],
        # With asset-backed prerequisite planning disabled, PD_TO_SQL cannot bridge db_out -> con
        # and fails UNCOMPOSABLE_TYPES; distractors failing asset checks must not mask that error.
        "n2": [_cm("PD_TO_SQL", 0.90), _cm("PD_TO_CSV", 0.70), _cm("PD_TO_PARQUET", 0.65)],
    }
    orig_enable = pipe.planner.enable_prerequisite_planning
    pipe.planner.enable_prerequisite_planning = False
    try:
        res = pipe.planner.derive(pt, cands)
    finally:
        pipe.planner.enable_prerequisite_planning = orig_enable
    assert not res.ok
    assert res.refusal_kind != "MISSING_EXTERNAL_ASSET", f"Distractor masked error: {res.reason}"

    # With asset-backed prerequisite planning enabled, STRATA validly bridges db_out -> SQLITE_CONNECT -> PD_TO_SQL -> SQLITE_CLOSE.
    res_bridged = pipe.planner.derive(pt, cands)
    assert res_bridged.ok, f"Expected SQLite asset-prereq bridge to succeed, got {res_bridged.refusal_kind}: {res_bridged.reason}"
    bridged_mids = [s.morphism_id for s in res_bridged.chosen_derivation.steps]
    assert "SQLITE_CONNECT" in bridged_mids and "PD_TO_SQL" in bridged_mids and "SQLITE_CLOSE" in bridged_mids
