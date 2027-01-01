"""
tests/test_phase5_soundness_and_cegis.py

Targeted regression & invariant tests for Phases 1–4:
  - Parameterized spec-anchor compilation & seed-determinism metamorphic witness
  - BidirectionalElaborator `OPEN_WORLD_UNVERIFIED` non-empty `unknown_symbols` invariant
  - `open(...)` / `Union[Axes, ndarray]` subscript staying `BOUNDARY_VERIFIED`
  - Arity-exact 1-arg `np.where(scalar_bool)` static rejection vs 3-arg `np.where(cond, x, y)`
  - Layer-2 non-degenerate binary data-port wiring (`f(v1, v1)` rejection)
  - Conformal-band `UNDER_SPECIFIED` vs `OUT_OF_UNIVERSE` precedence with explicit module mention
  - Affine numeric conservation (double-consumed single prompt number) & interrogative echo guard
  - `_prune_unentailed_disconnected_terms` preserving prompt-grounded literal/identifier sink terms
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivers.python.bidirectional_elaborator import BidirectionalElaborator
from drivers.python_driver import PythonLanguageDriver
from intent_ir import IntentTerm, ProgramTerm, TermArg
from pipeline.conservation import (
    find_double_consumed_prompt_numbers,
    find_interrogative_prompt_echo_params,
)
from pipeline.refusal_policy import should_override_under_specified_with_ood
from pipeline.spec_witnesses import extract_specification_anchors
from strata_pipeline import StrataPipeline, _prune_unentailed_disconnected_terms
from universe_db import load_compiled_universe


def _load_env():
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    pipe = StrataPipeline.from_compiled_universe(compiled, has_llm=False)
    sig_index = pipe._ensure_signature_index()
    elab = BidirectionalElaborator(
        sig_index,
        pipe.coercion_graph,
        pipe.lattice,
        unit_algebra=pipe.unit_algebra,
    )
    driver = PythonLanguageDriver()
    return compiled, pipe, elab, driver


def test_extract_specification_anchors_backticks_and_of():
    p = "Create a plot with title of `Cumulative Sum Plot` and x-axis label `Index` and y-axis labeled 'Value'."
    anc = extract_specification_anchors(p)
    assert "Cumulative Sum Plot" in anc.quoted_titles
    assert "Index" in anc.quoted_xlabels
    assert "Value" in anc.quoted_ylabels


def test_compile_spec_anchor_assertions_parameterized_and_df_columns():
    driver = PythonLanguageDriver()
    prompt = (
        "Given a DataFrame df, compute totals with columns ['Product', 'Total'] "
        "and return a tuple (df, ax) where the plot is titled 'Sales Report' "
        "with x-axis labeled 'Product' and y-axis labeled 'Amount'."
    )
    anc = extract_specification_anchors(prompt)
    tests = driver.compile_spec_anchor_assertions(
        anc,
        function_name="task_func",
        function_params=("df",),
        sample_call_exprs=[("import pandas as pd\ndf = pd.DataFrame({'Product': ['A'], 'Total': [1]})", "task_func(df)")],
    )
    assert len(tests) >= 1
    setup_s, chk_s = tests[0]
    assert "task_func(df)" in chk_s
    assert "Sales Report" in chk_s
    assert "Expected DataFrame columns" in chk_s
    assert "df = pd.DataFrame" in setup_s


def test_seed_determinism_witness_catches_datetime_drift_and_passes_deterministic():
    driver = PythonLanguageDriver()
    anc = extract_specification_anchors("Generate n rows with seed.")
    tests = driver.compile_spec_anchor_assertions(
        anc,
        function_name="gen_rows",
        function_params=("n", "seed"),
        sample_call_exprs=[("", "gen_rows(2, seed=42)")],
    )
    assert len(tests) == 1
    _setup, chk = tests[0]
    assert "Determinism violation" in chk

    # Non-deterministic code (datetime.now().isoformat()) must fail!
    ns_bad = {}
    exec(
        "import datetime, random\n"
        "def gen_rows(n, seed=42):\n"
        "    r = random.Random(seed)\n"
        "    return [{'v': r.randint(0, 10), 'ts': datetime.datetime.now().isoformat()} for _ in range(n)]\n",
        ns_bad,
    )
    with pytest.raises(AssertionError, match="Determinism violation"):
        exec(chk, ns_bad)

    # Deterministic code must pass!
    ns_ok = {}
    exec(
        "import random\n"
        "def gen_rows(n, seed=42):\n"
        "    r = random.Random(seed)\n"
        "    return [{'v': r.randint(0, 10), 'ts': '2025-01-01T00:00:00'} for _ in range(n)]\n",
        ns_ok,
    )
    exec(chk, ns_ok)


def test_elaborator_open_world_always_has_unknown_symbols_and_open_is_verified():
    _compiled, _pipe, elab, _driver = _load_env()

    # 1. Standard builtin open(...) + .write() stays BOUNDARY_VERIFIED
    code_open = (
        "def write_msg(path):\n"
        "    f = open(path, 'w')\n"
        "    f.write('hello')\n"
        "    f.close()\n"
        "    return path\n"
    )
    r_open = elab.elaborate_and_verify(
        code_open,
        function_name="write_msg",
        function_params=("path",),
        allow_external_open_world=True,
    )
    assert r_open.ok, r_open.diagnostics
    assert r_open.certificate_tier == "BOUNDARY_VERIFIED"

    # 2. Subscripting Union[Axes, ndarray] projects Axes and stays BOUNDARY_VERIFIED
    code_sub = (
        "import matplotlib.pyplot as plt\n"
        "def make_plots():\n"
        "    fig, axs = plt.subplots(2)\n"
        "    axs[0].set_title('Sine')\n"
        "    return fig, axs\n"
    )
    r_sub = elab.elaborate_and_verify(
        code_sub,
        function_name="make_plots",
        function_params=(),
        allow_external_open_world=True,
    )
    assert r_sub.ok, r_sub.diagnostics
    assert r_sub.certificate_tier == "BOUNDARY_VERIFIED"

    # 3. Genuine open-world symbol MUST record non-empty unknown_symbols
    code_ext = (
        "def use_ext(x):\n"
        "    return nonexistent_mystery_helper_xyz(x)\n"
    )
    r_ext = elab.elaborate_and_verify(
        code_ext,
        function_name="use_ext",
        function_params=("x",),
        allow_external_open_world=True,
    )
    assert r_ext.ok
    assert r_ext.certificate_tier == "OPEN_WORLD_UNVERIFIED"
    assert len(r_ext.unknown_symbols) >= 1


def test_np_where_arity_exact_rejects_1arg_scalar_bool():
    _compiled, _pipe, elab, _driver = _load_env()

    code_bad_1arg = (
        "import numpy as np\n"
        "def f(a, b):\n"
        "    cond = True\n"
        "    return np.where(cond)\n"
    )
    r_bad = elab.elaborate_and_verify(
        code_bad_1arg,
        function_name="f",
        function_params=("a", "b"),
        allow_external_open_world=False,
    )
    assert not r_bad.ok, "1-arg np.where(bool) must be rejected statically (NumPy 2.x 0D ValueError)"

    code_ok_3arg = (
        "import numpy as np\n"
        "def f(x, y):\n"
        "    cond = True\n"
        "    return np.where(cond, x, y)\n"
    )
    r_ok = elab.elaborate_and_verify(
        code_ok_3arg,
        function_name="f",
        function_params=("x", "y"),
        allow_external_open_world=False,
    )
    assert r_ok.ok, r_ok.diagnostics


def test_conformal_band_preserves_under_specified_when_module_mentioned():
    # Inside [tau_low=0.45, tau_pre=0.56) with explicit_module_mentioned=True -> keep UNDER_SPECIFIED
    override = should_override_under_specified_with_ood(
        max_rr_pre=0.52,
        tau_pre=0.56,
        tau_low_pre=0.45,
        tau_ent_upper_pre=0.72,
        prompt="Create a game using pygame",
        top_steps_pre=[],
        pre_term_map={},
        can_entail_check=False,
        verify_entailment_fn=lambda *a, **kw: (False, "no"),
        has_conformal_support=True,
        explicit_module_mentioned=True,
    )
    assert override is False

    # Strictly below tau_low=0.45 MUST still override to OUT_OF_UNIVERSE even if module token overlaps
    override_ood = should_override_under_specified_with_ood(
        max_rr_pre=0.30,
        tau_pre=0.56,
        tau_low_pre=0.45,
        tau_ent_upper_pre=0.72,
        prompt="Create a game using pygame",
        top_steps_pre=[],
        pre_term_map={},
        can_entail_check=False,
        verify_entailment_fn=lambda *a, **kw: (False, "no"),
        has_conformal_support=True,
        explicit_module_mentioned=True,
    )
    assert override_ood is True


def test_affine_numeric_conservation_and_echo_guard():
    # Single '25%' double-consumed into price=0.25 AND discount_rate=0.25 -> violation!
    prog_dup = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="What is the discount on a product with 25% off and 10% tax?",
        terms=[
            IntentTerm(
                id="n1",
                intent="calculate final price",
                params={
                    "price": TermArg(value=0.25, value_class="literal", provenance="prompt"),
                    "discount_rate": TermArg(value=0.25, value_class="literal", provenance="prompt"),
                    "sales_tax": TermArg(value=0.10, value_class="literal", provenance="prompt"),
                },
            )
        ],
    )
    viols = find_double_consumed_prompt_numbers(prog_dup.raw_prompt, prog_dup)
    assert len(viols) == 1
    assert abs(viols[0][0] - 0.25) < 1e-6
    assert viols[0][1] == ["discount_rate", "price"]

    # '5x5' dimension gives multiplicity 2 -> allowed!
    prog_dim = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Create a 5x5 matrix.",
        terms=[
            IntentTerm(
                id="n1",
                intent="create matrix",
                params={
                    "rows": TermArg(value=5, value_class="literal", provenance="prompt"),
                    "cols": TermArg(value=5, value_class="literal", provenance="prompt"),
                },
            )
        ],
    )
    assert find_double_consumed_prompt_numbers(prog_dim.raw_prompt, prog_dim) == []

    # Interrogative whole-prompt echo into a parameter slot -> violation!
    prog_echo = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="What are the rules of the game 'Uno'?",
        terms=[
            IntentTerm(
                id="n1",
                intent="shuffle deck",
                params={
                    "deck": TermArg(
                        value="What are the rules of the game 'Uno'?",
                        value_class="literal",
                        provenance="prompt",
                    )
                },
            )
        ],
    )
    echoes = find_interrogative_prompt_echo_params(prog_echo.raw_prompt, prog_echo)
    assert len(echoes) == 1
    assert echoes[0][0] == "deck"


def test_prune_preserves_prompt_grounded_literal_sink_term():
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Set the window caption to 'Snake Game' and start the display.",
        terms=[
            IntentTerm(
                id="n1",
                intent="open display window",
                outputs=("screen",),
                params={},
            ),
            IntentTerm(
                id="n2",
                intent="set caption title",
                outputs=("cap_status",),
                params={
                    "title": TermArg(value="Snake Game", value_class="literal", provenance="prompt"),
                },
            ),
        ],
    )
    fake_m1 = SimpleNamespace(morphism_id="M1", ambient_effects=(), domain={}, codomain={})
    fake_m2 = SimpleNamespace(morphism_id="M2", ambient_effects=(), domain={}, codomain={})
    cands = {
        "n1": [SimpleNamespace(morphism=fake_m1)],
        "n2": [SimpleNamespace(morphism=fake_m2)],
    }

    class _FakeRetriever:
        rerank_entailment_fn = staticmethod(lambda q, docs: [0.95, 0.10])
        _conformal_threshold = 0.56

        def _run_reranker_entailment(self, q, docs):
            return [0.95, 0.10]

        def effective_rerank_threshold(self):
            return 0.56

        def effective_rerank_low_threshold(self):
            return 0.45

    kept_prog, _c, _h, _w = _prune_unentailed_disconnected_terms(
        prog, cands, {"n1": 0.56, "n2": 0.56}, _FakeRetriever()
    )
    assert [t.id for t in kept_prog.terms] == ["n1", "n2"]


def test_layer2_rejects_degenerate_binary_self_alias():
    from categorical_planner import CategoricalPlanner
    from morphism_retriever import CandidateMatch
    from schema import MorphismSpec, SlotSpec

    _compiled, base_pipe, _elab, _driver = _load_env()
    m_gen = MorphismSpec(
        morphism_id="TEST_GEN_PAIR",
        module_name="sklearn",
        docstring="Generate dataset bundle.",
        code_template="{out} = load_diabetes()",
        domain={},
        codomain={"out": SlotSpec(carrier="array-like", typestate="any", value_class="data", resource_mode="value", description="data")},
        primary_codomain_slot="out",
        effects=[],
    )
    m_metric = MorphismSpec(
        morphism_id="TEST_BIN_METRIC",
        module_name="sklearn",
        docstring="Compute metric between ground truth and predictions.",
        code_template="{score} = accuracy_score({y_true}, {y_pred})",
        domain={
            "y_true": SlotSpec(carrier="array-like", typestate="any", value_class="data", resource_mode="value", required=True, description="true"),
            "y_pred": SlotSpec(carrier="array-like", typestate="any", value_class="data", resource_mode="value", required=True, description="pred"),
        },
        codomain={"score": SlotSpec(carrier="float", typestate="any", value_class="data", resource_mode="value", description="score")},
        primary_domain_slot="y_true",
        primary_codomain_slot="score",
        effects=[],
    )
    planner = CategoricalPlanner(
        base_pipe.coercion_graph,
        base_pipe.lattice,
        morphisms=[m_gen, m_metric],
        unit_algebra=base_pipe.unit_algebra,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Evaluate model accuracy.",
        terms=[
            IntentTerm(id="n1", intent="generate dataset", outputs=("v1",), params={}),
            IntentTerm(id="n2", intent="compute accuracy", inputs=("v1",), outputs=("r1",), params={}),
        ],
    )
    cands = {
        "n1": [CandidateMatch(morphism_id=m_gen.morphism_id, module=m_gen.module_name, match_mode="dense", morphism=m_gen, score=0.9)],
        "n2": [CandidateMatch(morphism_id=m_metric.morphism_id, module=m_metric.module_name, match_mode="dense", morphism=m_metric, score=0.9)],
    }
    res = planner.derive(prog, cands, initial_env={})
    assert not res.ok, "Layer 2 must reject self-aliasing unprompted v1 into both y_true and y_pred"
    assert "degenerate_self_alias" in str(res.reason or "")


def test_requires_explicit_intent_objective_gate_blocks_self_judge_rubber_stamp():
    from morphism_retriever import CandidateMatch
    from schema import MorphismSpec, SlotSpec

    _compiled, base_pipe, _elab, _driver = _load_env()
    m_clock = MorphismSpec(
        morphism_id="PYGAME_CLOCK_INIT",
        module_name="pygame",
        docstring="Initialize a frame-rate clock.",
        code_template="{clock} = pygame.time.Clock()",
        domain={},
        codomain={"clock": SlotSpec(carrier="Clock", typestate="pygame::active", value_class="data", resource_mode="value", description="clock")},
        primary_codomain_slot="clock",
        requires_explicit_intent=True,
        effects=[],
    )

    class _RubberStampRetriever:
        _conformal_threshold = 0.56
        _conformal_median = 0.72
        ood_rerank_threshold = 0.56
        rerank_entailment_fn = staticmethod(lambda q, docs: [0.40])

        def __init__(self, m):
            self._m = m

        def has_finite_sample_conformal_support(self, alpha=None):
            return True

        def effective_rerank_threshold(self):
            return 0.56

        def effective_rerank_low_threshold(self):
            return 0.35

        def effective_entailment_upper_threshold(self):
            return 0.72

        def _run_reranker_entailment(self, q, docs):
            return [0.80]

        def retrieve_program_with_diagnostics(self, prog, **kw):
            sc = 0.80
            return SimpleNamespace(
                candidates_by_term={"n1": [CandidateMatch(morphism_id=self._m.morphism_id, module=self._m.module_name, match_mode="dense", morphism=self._m, score=sc)]},
                h0_thresholds={"n1": 0.56},
                ood_terms=[],
                missing_terms=[],
                warnings=[],
            )

    def _rubber_stamp_gen(user_msg, schema=None, sys_msg=None, **kw):
        if schema and "entailed" in str(schema):
            return json.dumps({"entailed": True, "mismatch_reason": "", "requested_action": "x", "candidate_action": "y", "is_conceptual_or_inverse": False})
        return json.dumps({"source_mode": "slm_compiled", "terms": [{"id": "n1", "kind": "call", "intent": "make game", "params": {}}]})

    pipe = StrataPipeline(
        morphisms=[m_clock],
        lattice=base_pipe.lattice,
        has_llm=True,
        generate_fn=_rubber_stamp_gen,
        enable_bidirectional_elaboration=False,
    )
    pipe.retriever = _RubberStampRetriever(m_clock)
    r_vague = pipe.run("make a snake game", execute=False)
    assert not r_vague.ok, "Unprompted requires_explicit_intent morphism must be refused despite rubber-stamp LLM"
    assert r_vague.refusal_kind in ("ENTAILMENT_MISMATCH", "OUT_OF_UNIVERSE")

    r_exp = pipe.run("Initialize a pygame Clock object.", execute=False)
    assert r_exp.ok, f"Explicitly requested Clock must pass, got {r_exp.refusal_kind}: {r_exp.error}"

