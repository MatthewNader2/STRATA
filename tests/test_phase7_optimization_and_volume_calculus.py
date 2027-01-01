"""
tests/test_phase7_optimization_and_volume_calculus.py

Unit tests covering Phases O1–O4:
  1. `synthesize_interior_sample_call` producing valid interior inputs (DataFrame with
     quoted columns, positive int != 0, list[list], temp file path)
  2. `ResidualCandidate.spec_anchors_pass` enforcing Tier-1 anchor precedence over
     `identity_shortcut` even outside multi-candidate consensus
  3. `fit_convex_retrieval_fusion` converging with non-negative weights
  4. `compute_vendi_semantic_volume`, `compute_categorical_homset_volume`, and exact
     calculus identity `dV_eff/dbeta == -V_eff * beta * Var_{p_beta}(s)` via finite diff
  5. `solve_milp_derivation` finding the globally optimal asset-conserving,
     resource-balanced, non-self-aliasing derivation where greedy fails
  6. `solve_feasible_numeric_witness` solving coupled simplex & strict ordering
     constraints and returning None for infeasible systems
  7. `evaluate_marginal_voc` stopping early on confident Tier-1-passing candidates
     and continuing when Tier-1 anchors fail
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivers.python_driver import PythonLanguageDriver
from optimization import (
    CoupledConstraint,
    MILPCandidateOption,
    compute_categorical_homset_volume,
    compute_vendi_semantic_volume,
    evaluate_marginal_voc,
    fit_convex_retrieval_fusion,
    fit_pairwise_convex_fusion,
    rank_normalize_channel,
    solve_feasible_numeric_witness,
    solve_milp_derivation,
    solve_optimal_active_volume,
)
from pipeline.residual_selector import ResidualCandidate, VerifiedResidualSelector
from pipeline.spec_witnesses import extract_specification_anchors


def test_synthesize_interior_sample_call_valid_non_degenerate():
    drv = PythonLanguageDriver()

    # DataFrame with quoted columns
    p_df = "Given df (pandas.DataFrame) with columns ['Date', 'Sales'], plot sales."
    anc = extract_specification_anchors(p_df)
    res_df = drv.synthesize_interior_sample_call(
        function_name="task_func",
        function_params=("df",),
        prompt=p_df,
        spec_anchors=anc,
    )
    assert res_df is not None
    setup_df, call_df = res_df
    assert "Date" in setup_df and "Sales" in setup_df
    assert call_df.startswith("task_func(")

    # Positive int (never 0!) + optional seed parameter
    res_int = drv.synthesize_interior_sample_call(
        function_name="walk",
        function_params=("elements", "seed"),
        prompt="elements (int): number of steps.\nseed (int, optional): random seed.",
        function_defaults={"seed": 0},
    )
    assert res_int is not None
    assert res_int[1] == "walk(5, seed=42)"

    # Nested list[list]
    res_ll = drv.synthesize_interior_sample_call(
        function_name="heat",
        function_params=("data",),
        prompt="data (list of list): input rows.",
    )
    assert res_ll is not None and "[[" in res_ll[1]

    # File path string -> temp path in setup
    res_fp = drv.synthesize_interior_sample_call(
        function_name="write_log",
        function_params=("file_path", "n"),
        prompt="file_path (str): path to json file.\nn (int): rows.",
    )
    assert res_fp is not None
    assert "tempfile" in res_fp[0] and "sample.json" in res_fp[0]


def test_spec_anchors_pass_strictly_outranks_identity_shortcut():
    id_bad = ResidualCandidate(
        code="identity_bad",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        spec_anchors_pass=False,
        witness_pass=True,
        static_clean=True,
    )
    rep_good = ResidualCandidate(
        code="repaired_good",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        spec_anchors_pass=True,
        witness_pass=True,
        static_clean=True,
    )
    picked = VerifiedResidualSelector.select_best([id_bad, rep_good], prefer_identity_on_tie=True)
    assert picked is not None and picked.code == "repaired_good"


def test_convex_fusion_and_exact_active_volume_derivative():
    # Separable synthetic features: positive has high feature 0, negative has low
    X = [[0.9, 0.2], [0.85, 0.1], [0.1, 0.2], [0.15, 0.3], [0.95, 0.5], [0.05, 0.4]]
    y = [1, 1, 0, 0, 1, 0]
    w = fit_convex_retrieval_fusion(X, y, l2_reg=0.1)
    assert w.converged
    assert all(wi >= 0.0 for wi in w.weights)
    assert w.score([0.9, 0.2]) > w.score([0.1, 0.2])

    # Exact calculus derivative identity: dV_eff / dbeta == -V_eff * beta * Var_{p_beta}(s)
    scores = [0.9, 0.72, 0.55, 0.3, 0.1]
    beta = 3.0
    eps = 1e-5
    r_mid = solve_optimal_active_volume(scores, beta=beta)
    r_hi = solve_optimal_active_volume(scores, beta=beta + eps)
    r_lo = solve_optimal_active_volume(scores, beta=beta - eps)
    fd = (r_hi.v_eff - r_lo.v_eff) / (2.0 * eps)
    assert math.isclose(r_mid.dv_eff_dbeta, fd, rel_tol=1e-4, abs_tol=1e-4), (r_mid.dv_eff_dbeta, fd)

    # Vendi volume bounds: identical embeddings -> V_sem == 1; orthogonal -> V_sem == N
    same = np.ones((6, 4))
    v_same, rho_same = compute_vendi_semantic_volume(same, kernel="cosine")
    assert math.isclose(v_same, 1.0, abs_tol=1e-4) and math.isclose(rho_same, 6.0, abs_tol=1e-3)
    orth = np.eye(4)
    v_orth, rho_orth = compute_vendi_semantic_volume(orth, kernel="cosine")
    assert math.isclose(v_orth, 4.0, abs_tol=1e-4) and math.isclose(rho_orth, 1.0, abs_tol=1e-3)

    # Categorical homset volume
    morphs = [
        {"domain": {"a": {"carrier": "int"}}, "codomain": {"b": {"carrier": "str"}}},
        {"domain": {"a": {"carrier": "int"}}, "codomain": {"b": {"carrier": "str"}}},
        {"domain": {"a": {"carrier": "float"}}, "codomain": {"b": {"carrier": "bool"}}},
    ]
    v_cat, counts = compute_categorical_homset_volume(morphs)
    assert counts[("int", "str")] == 2
    assert math.isclose(v_cat, math.log1p(2) + math.log1p(1), abs_tol=1e-9)


def test_milp_derivation_finds_global_asset_and_resource_balanced_optimum():
    # Greedy picks c=0 at t=0 (cost=0.1, leaks 'conn', misses 'metrics.db')!
    opts = [
        [
            MILPCandidateOption(0, 0, "CHEAP_LEAK", cost=0.1, acquires_resources=("conn",)),
            MILPCandidateOption(0, 1, "OPEN_DB", cost=0.4, consumed_assets=("metrics.db",), acquires_resources=("conn",)),
            MILPCandidateOption(0, 2, "DEGEN_SELF", cost=0.01, is_degenerate_self_alias=True),
        ],
        [
            MILPCandidateOption(1, 0, "DROP_CLOSE", cost=0.1),
            MILPCandidateOption(1, 1, "CLOSE_DB", cost=0.3, releases_resources=("conn",)),
        ],
    ]
    compat = {(0, c1, 1, c2): 0.0 for c1 in range(3) for c2 in range(2)}
    res = solve_milp_derivation(
        opts,
        compatible_edges=compat,
        required_edges=[(0, 1)],
        required_assets=["metrics.db"],
        enforce_resource_balance=True,
    )
    assert res.ok, res.diagnostics
    assert res.selected_morphism_ids == ("OPEN_DB", "CLOSE_DB")
    assert math.isclose(res.total_objective, 0.7, abs_tol=1e-6)


def test_feasible_numeric_witness_and_infeasibility():
    sol = solve_feasible_numeric_witness(
        ["w1", "w2", "w3"],
        linear_bounds={"w1": (0.0, 1.0), "w2": (0.0, 1.0), "w3": (0.0, 1.0)},
        coupled_constraints=[
            CoupledConstraint("sum_eq", ("w1", "w2", "w3"), target=1.0),
            CoupledConstraint("lt", ("w1", "w2"), eps=0.1),
        ],
    )
    assert sol is not None
    assert math.isclose(sol["w1"] + sol["w2"] + sol["w3"], 1.0, abs_tol=1e-3)
    assert sol["w1"] + 0.1 - 1e-3 <= sol["w2"]

    infeas = solve_feasible_numeric_witness(
        ["x"],
        linear_bounds={"x": (5.0, 2.0)},
    )
    assert infeas is None


def test_voc_stopping_respects_tier1_spec_anchors():
    # Failing Tier-1 anchor forces continued sampling!
    d_fail = evaluate_marginal_voc(
        static_clean=True,
        witness_pass=True,
        spec_anchors_pass=False,
        spec_anchors_total=1,
        samples_taken=1,
        max_samples=4,
    )
    assert d_fail.should_continue is True
    assert d_fail.reason == "tier1_spec_anchor_failed"

    # Passing static + witness + 3 anchors + 3/3 consensus stops early!
    d_ok = evaluate_marginal_voc(
        static_clean=True,
        witness_pass=True,
        spec_anchors_pass=True,
        spec_anchors_total=3,
        consensus_tests_passed=3,
        consensus_tests_total=3,
        samples_taken=2,
        max_samples=4,
        lambda_cost=0.05,
    )
    assert d_ok.should_continue is False
    assert d_ok.reason == "marginal_gain_below_cost"


def test_pairwise_convex_fusion_and_rank_normalize():
    pct, rr = rank_normalize_channel([10.0, 2.0, 2.0, 0.5])
    assert pct.shape == (4,) and rr.shape == (4,)
    assert math.isclose(float(pct[0]), 1.0, abs_tol=1e-9)
    assert math.isclose(float(pct[1]), float(pct[2]), abs_tol=1e-9)
    assert float(pct[0]) > float(pct[1]) > float(pct[3])
    assert float(rr[0]) > float(rr[1]) > float(rr[3])

    # Multi-scale synthetic signal: channel 0 strongly informative, channel 1 noisy distractor
    rng = np.random.default_rng(7)
    pos = np.column_stack([rng.normal(0.85, 0.10, 60), rng.normal(0.50, 0.30, 60)])
    neg = np.column_stack([rng.normal(0.25, 0.10, 60), rng.normal(0.52, 0.30, 60)])
    pw = fit_pairwise_convex_fusion(pos, neg, l2_reg=0.1)
    assert pw.converged is True
    assert all(w >= 0.0 for w in pw.weights)
    assert pw.weights[0] > pw.weights[1]


def test_veff_active_volume_in_program_retrieval_result():
    from intent_ir import IntentTerm, ProgramTerm
    from schema import MorphismSpec, SlotSpec
    from morphism_retriever import MorphismRetriever

    morphs = [
        MorphismSpec(
            morphism_id=f"MOD_OP_{i}",
            module_name="mod",
            docstring=("alpha compute transform signal" if i == 0 else f"unrelated utility number {i}"),
            code_template=f"mod.op_{i}({{x}})",
            domain={"x": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            codomain={"out": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
        )
        for i in range(6)
    ]
    def _mock_embed(texts):
        out = []
        for t in texts:
            tl = str(t).lower()
            if "alpha" in tl or "signal" in tl:
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return out

    ret = MorphismRetriever(morphs, embed_fn=_mock_embed)
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="alpha compute transform signal",
        terms=[IntentTerm(id="t1", kind="call", intent="alpha compute transform signal", module_hint="mod", outputs=["y"])],
        deliverable="y",
    )
    res = ret.retrieve_program_with_diagnostics(prog, top_k=6, allowed_modules={"mod"})
    assert "t1" in res.active_volume_by_term
    k_eff, v_eff, _fe = res.active_volume_by_term["t1"]
    assert 1 <= k_eff <= 6
    assert 1.0 <= v_eff <= 6.0 + 1e-6


def test_categorical_planner_auto_milp_warm_start():
    from categorical_planner import CategoricalPlanner
    from coercion_graph import CoercionSubcategory
    from intent_ir import IntentTerm, ProgramTerm, TermArg
    from morphism_retriever import CandidateMatch
    from schema import MorphismSpec, SlotSpec
    from type_system import CarrierLattice

    lat = CarrierLattice(type_parents={"conn": {"any"}, "table": {"any"}})
    cg = CoercionSubcategory(edges=[], lattice=lat)
    planner = CategoricalPlanner(coercion_graph=cg, lattice=lat)

    m_open_bad = MorphismSpec(
        morphism_id="OPEN_NO_ASSET",
        module_name="db",
        docstring="open db bad",
        code_template="db.open_bad()",
        domain={},
        codomain={"c": SlotSpec(carrier="conn", typestate="open", value_class="data", resource_mode="acquire")},
    )
    m_open_good = MorphismSpec(
        morphism_id="OPEN_ASSET",
        module_name="db",
        docstring="open db asset",
        code_template="db.open_asset({path})",
        domain={"path": SlotSpec(carrier="str", typestate="any", value_class="external_asset", resource_mode="value")},
        codomain={"c": SlotSpec(carrier="conn", typestate="open", value_class="data", resource_mode="acquire")},
    )
    m_close = MorphismSpec(
        morphism_id="CLOSE_DB",
        module_name="db",
        docstring="close db",
        code_template="db.close({c})",
        domain={"c": SlotSpec(carrier="conn", typestate="open", value_class="data", resource_mode="release")},
        codomain={"ok": SlotSpec(carrier="bool", typestate="any", value_class="data", resource_mode="value")},
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="open data.db and close it",
        assets={"db_path": TermArg(value="data.db", provenance="prompt", value_class="external_asset")},
        terms=[
            IntentTerm(
                id="t1",
                kind="call",
                intent="open db",
                params={"path": TermArg(value="data.db", provenance="prompt", value_class="external_asset")},
                outputs=["c1"],
            ),
            IntentTerm(id="t2", kind="call", intent="close db", inputs=["c1"], outputs=["done"]),
        ],
        deliverable="done",
    )
    cands = {
        "t1": [
            CandidateMatch(morphism=m_open_bad, morphism_id="OPEN_NO_ASSET", module="db", score=0.95, dense_score=0.95, bm25_score=0.95, match_mode="hybrid"),
            CandidateMatch(morphism=m_open_good, morphism_id="OPEN_ASSET", module="db", score=0.70, dense_score=0.70, bm25_score=0.70, match_mode="hybrid"),
        ],
        "t2": [
            CandidateMatch(morphism=m_close, morphism_id="CLOSE_DB", module="db", score=0.90, dense_score=0.90, bm25_score=0.90, match_mode="hybrid"),
        ],
    }
    res = planner.derive(prog, cands)
    assert planner._last_milp_result is not None
    assert planner._last_milp_result.ok is True
    assert res.ok is True
    assert planner._last_milp_result.selected_morphism_ids == ("OPEN_ASSET", "CLOSE_DB")


def test_compiled_universe_has_volume_metrics():
    from universe_db import COMPILER_SCHEMA_VERSION, load_compiled_universe

    assert COMPILER_SCHEMA_VERSION == "9"
    db_path = ROOT / "modules" / "universe.db"
    compiled = load_compiled_universe(db_path)
    assert compiled.module_volume_metrics
    assert "__global__" in compiled.module_volume_metrics
    g = compiled.module_volume_metrics["__global__"]
    assert g["N"] >= 1000
    assert g["V_sem"] > 1.0
    assert g["crowding_rho"] >= 1.0
    assert g["V_cat"] > 1.0
