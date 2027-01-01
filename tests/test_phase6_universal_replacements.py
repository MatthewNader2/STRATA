"""
tests/test_phase6_universal_replacements.py

Comprehensive unit tests for all Track A–D core fixes & universal replacements:
  1. Declarative format-ontology `_is_external_asset_path_compatible` + `_match_asset_prereq`
  2. Universal `(getter, setter)` lens discovery in `build_property_lens_macros`
     discovering `(PD_SELECT_COLUMN, PD_SET_COLUMN)` on DataFrame/column/Series
  3. Clean `extract_specification_anchors` title separation (no `labeled` pollution) +
     `extract_param_carriers_from_spec` on untyped docstrings
  4. Lexicographic stratified `DualExecutionConsensusSelector` (`hard_test_count > 0`)
  5. Strict `all(...)` `requires_explicit_intent` gate blocking `load_diabetes` on
     "load dataset and train a model" while passing "load the diabetes dataset"
  6. Declarative `find_declared_format_violations` rejecting `'now'`/`'today'` on `yyyy-mm-dd`
  7. `BigCodeBench_142` (`np.sin`/`np.cos` + `axs[0].plot()` + `axs[0].legend()`) elaborating
     `BOUNDARY_VERIFIED` with `unknown_symbols=()`, `ds1000_numpy_425` broadcast expression
     elaborating `ok=True`, and `find_unused_starter_imports` detecting unused `pd`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from categorical_planner import _is_external_asset_path_compatible
from coercion_graph import build_property_lens_macros
from drivers.python.bidirectional_elaborator import BidirectionalElaborator
from drivers.python_driver import PythonLanguageDriver
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch
from pipeline.behavioral_consensus import DualExecutionConsensusSelector
from pipeline.conservation import find_declared_format_violations
from pipeline.residual_selector import ResidualCandidate
from pipeline.spec_witnesses import extract_param_carriers_from_spec, extract_specification_anchors
from schema import MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from universe_db import load_compiled_universe


def _load_pipe() -> StrataPipeline:
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    return StrataPipeline.from_compiled_universe(compiled, has_llm=False)


def test_format_ontology_external_asset_compatibility():
    pipe = _load_pipe()
    sq_conn = next(m for m in pipe.morphisms if m.morphism_id == "SQLITE_CONNECT")
    db_slot = sq_conn.domain["database_path"]
    assert _is_external_asset_path_compatible("metrics.db", db_slot, pipe.lattice)
    assert _is_external_asset_path_compatible("data/store.sqlite3", db_slot, pipe.lattice)
    assert not _is_external_asset_path_compatible("input.csv", db_slot, pipe.lattice)
    assert not _is_external_asset_path_compatible("plot.png", db_slot, pipe.lattice)
    assert not _is_external_asset_path_compatible("mystery.zzz", db_slot, pipe.lattice)

    pd_csv = next(m for m in pipe.morphisms if m.morphism_id == "PD_READ_CSV")
    csv_slot = pd_csv.domain["filepath"]
    assert _is_external_asset_path_compatible("input.csv", csv_slot, pipe.lattice)
    assert not _is_external_asset_path_compatible("metrics.db", csv_slot, pipe.lattice)


def test_universal_lens_discovery_finds_dataframe_column_series():
    pipe = _load_pipe()
    macros = build_property_lens_macros(pipe.morphisms, pipe.lattice)
    match = [
        lm for lm in macros
        if lm.carrier_head == "dataframe"
        and lm.property_name == "column"
        and lm.value_carrier.lower() == "series"
    ]
    assert match, f"Expected DataFrame/column/Series lens pair, got: {macros}"
    assert match[0].getter_morphism_id == "PD_SELECT_COLUMN"
    assert match[0].setter_morphism_id == "PD_SET_COLUMN"


def test_spec_anchors_clean_titles_and_docstring_param_carriers():
    p_142 = (
        "Draw the sine and cosine functions on two subplots.\n"
        "The first subplot has title 'Sine function', x-axis labeled 'x', y-axis labeled 'sin(x)'.\n"
        "The second subplot has title 'Cosine function', x-axis labeled 'x', y-axis labeled 'cos(x)'."
    )
    anc = extract_specification_anchors(p_142)
    assert anc.quoted_titles == ("Sine function", "Cosine function")
    assert anc.quoted_xlabels == ("x",)
    assert anc.quoted_ylabels == ("sin(x)", "cos(x)")

    p_doc = (
        "Parameters:\n"
        "- data (list of list): Input matrix rows.\n"
        "- df (pandas.DataFrame): Source table.\n"
        "- elements (int): Number of steps.\n"
        "- seed (int, optional): Random seed.\n"
    )
    cars = extract_param_carriers_from_spec(p_doc, ("data", "df", "elements", "seed"))
    assert cars["data"] == "list[list]"
    assert cars["df"] == "DataFrame"
    assert cars["elements"] == "int"
    assert cars["seed"] == "int"


def test_stratified_consensus_tier1_anchor_beats_larger_tier2_cluster():
    # Six buggy candidates pass Tier-2 self-tests (cluster=6, soft=2 -> codet=12),
    # while ONE repaired candidate passes the Tier-1 deterministic Spec Anchor (hard=1).
    cands = [
        ResidualCandidate(code=f"buggy_{i}", source="strata_residual", syntax_ok=True, security_ok=True, imports_ok=True, has_executable_body=True, examples_pass=True, witness_pass=True, static_clean=True)
        for i in range(6)
    ] + [
        ResidualCandidate(code="fixed_anchor", source="strata_residual", syntax_ok=True, security_ok=True, imports_ok=True, has_executable_body=True, examples_pass=True, witness_pass=True, static_clean=True)
    ]
    tests = [("", "HARD_ANCHOR"), ("", "SOFT_1"), ("", "SOFT_2")]

    def _run_w(code, t_spec):
        if t_spec[1] == "HARD_ANCHOR":
            return (code == "fixed_anchor", None)
        return (True, None)

    res = DualExecutionConsensusSelector.select_best(
        cands, tests, _run_w, prefer_identity_on_tie=False, hard_test_count=1
    )
    assert res.selected is not None
    assert res.selected.code == "fixed_anchor"


def test_requires_explicit_intent_strict_all_blocks_load_diabetes_on_load_dataset():
    base_pipe = _load_pipe()
    m_diab = MorphismSpec(
        morphism_id="SK_LOAD_DIABETES",
        module_name="sklearn",
        docstring="Load the diabetes dataset.",
        code_template="{out} = load_diabetes(as_frame={as_frame})",
        domain={"as_frame": SlotSpec(carrier="bool", typestate="any", value_class="literal", resource_mode="value", required=False, default_value=False, description="as_frame")},
        codomain={"out": SlotSpec(carrier="Bunch", typestate="any", value_class="data", resource_mode="value", description="dataset")},
        primary_codomain_slot="out",
        requires_explicit_intent=True,
        effects=[],
    )

    class _MockRerank:
        _conformal_threshold = 0.56
        _conformal_median = 0.72
        ood_rerank_threshold = 0.56
        rerank_entailment_fn = staticmethod(lambda q, docs: [0.85])

        def has_finite_sample_conformal_support(self, alpha=None):
            return True

        def effective_rerank_threshold(self):
            return 0.56

        def effective_rerank_low_threshold(self):
            return 0.35

        def effective_entailment_upper_threshold(self):
            return 0.72

        def _run_reranker_entailment(self, q, docs):
            return [0.85]

        def retrieve_program_with_diagnostics(self, prog, **kw):
            return SimpleNamespace(
                candidates_by_term={"n1": [CandidateMatch(morphism_id=m_diab.morphism_id, module=m_diab.module_name, match_mode="dense", morphism=m_diab, score=0.85)]},
                h0_thresholds={"n1": 0.56},
                ood_terms=[],
                missing_terms=[],
                warnings=[],
            )

    def _rubber_stamp_gen(user_msg, schema=None, sys_msg=None, **kw):
        if schema and "entailed" in str(schema):
            return json.dumps({"entailed": True, "mismatch_reason": "", "requested_action": "x", "candidate_action": "y", "is_conceptual_or_inverse": False})
        return json.dumps({"source_mode": "slm_compiled", "terms": [{"id": "n1", "kind": "call", "intent": "load dataset", "params": {}}]})

    pipe = StrataPipeline(
        morphisms=[m_diab],
        lattice=base_pipe.lattice,
        has_llm=True,
        generate_fn=_rubber_stamp_gen,
        enable_bidirectional_elaboration=False,
    )
    pipe.retriever = _MockRerank()

    r_vague = pipe.run("load dataset and train a machine learning model to predict target", execute=False)
    assert not r_vague.ok, "Generic 'load dataset' must NOT satisfy `load_diabetes` (missing 'diabetes')"

    r_explicit = pipe.run("load the diabetes dataset", execute=False)
    assert r_explicit.ok, f"Explicit 'load the diabetes dataset' must pass, got {r_explicit.refusal_kind}: {r_explicit.error}"


def test_declarative_format_validator_rejects_deictic_dates():
    m_sun = SimpleNamespace(
        domain={
            "date": {"description": "Target date in yyyy-mm-dd format."},
            "location": {"description": "City name."},
        }
    )
    prog_bad = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="What time is it now in NYC?",
        terms=[
            IntentTerm(
                id="n1",
                intent="sunrise sunset",
                params={
                    "date": TermArg(value="now", value_class="literal", provenance="prompt"),
                    "location": TermArg(value="New York City", value_class="literal", provenance="prompt"),
                },
            )
        ],
    )
    viols = find_declared_format_violations(prog_bad, morphisms_by_term={"n1": m_sun})
    assert len(viols) == 1 and viols[0] == ("date", "now", "yyyy-mm-dd")

    prog_ok = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Sunrise in NYC on 2025-05-01.",
        terms=[
            IntentTerm(
                id="n1",
                intent="sunrise sunset",
                params={
                    "date": TermArg(value="2025-05-01", value_class="literal", provenance="prompt"),
                    "location": TermArg(value="New York City", value_class="literal", provenance="prompt"),
                },
            )
        ],
    )
    assert find_declared_format_violations(prog_ok, morphisms_by_term={"n1": m_sun}) == []


def test_bcb142_boundary_verified_ds425_broadcast_and_unused_starter_import():
    pipe = _load_pipe()
    sig_idx = pipe._ensure_signature_index()
    elab = BidirectionalElaborator(sig_idx, pipe.coercion_graph, pipe.lattice, unit_algebra=pipe.unit_algebra)

    # 1. BigCodeBench_142 code now elaborates BOUNDARY_VERIFIED with zero unknown_symbols
    code_142 = (
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "def task_func():\n"
        "    x = np.linspace(0, 2 * np.pi, 100)\n"
        "    y_sin = np.sin(x)\n"
        "    y_cos = np.cos(x)\n"
        "    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))\n"
        "    axs[0].plot(x, y_sin, label='Sine function')\n"
        "    axs[0].legend()\n"
        "    axs[1].plot(x, y_cos, label='Cosine function')\n"
        "    axs[1].legend()\n"
        "    return (fig, axs)\n"
    )
    r_142 = elab.elaborate_and_verify(code_142, function_name="task_func", allow_external_open_world=True)
    assert r_142.ok, r_142.diagnostics
    assert r_142.certificate_tier == "BOUNDARY_VERIFIED", f"Got {r_142.certificate_tier} unknown={r_142.unknown_symbols}"
    assert r_142.unknown_symbols == ()

    # 2. DS-1000 numpy_425 broadcast expression (`1 << np.arange(m)`) preserves ndarray
    code_425 = "result = (((a[:,None] & (1 << np.arange(m))[::-1])) > 0).astype(int)\n"
    r_425 = elab.elaborate_and_verify(
        code_425,
        initial_env={"a": "ndarray", "m": "int"},
        allow_external_open_world=True,
    )
    assert r_425.ok, r_425.diagnostics

    # 3. Unused starter-import detection (`import pandas as pd` unused in body)
    drv = PythonLanguageDriver()
    starter_prompt = "Start with:\n```python\nimport numpy as np\nimport pandas as pd\ndef task_func(n):\n```"
    imports = drv.extract_starter_imports(starter_prompt)
    assert imports == ("np", "pd")
    unused = drv.find_unused_starter_imports("import numpy as np\nimport pandas as pd\ndef task_func(n):\n    return np.zeros(n)\n", imports)
    assert unused == ("pd",)
