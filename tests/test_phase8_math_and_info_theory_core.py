"""
tests/test_phase8_math_and_info_theory_core.py

Comprehensive tests for Phases M2, M3, M4, and M6:
  - Entropic Optimal Transport (Sinkhorn-Knopp) clause assignment & retriever helper
  - Submodular Vendi subset selection, exemplar bank diversity, & sub-namespace routing
  - Type-aware Riemannian metric separation on anisotropic embeddings
  - Minimax adversarial witness search (plus PythonLanguageDriver hook)
  - All 8 Information-Theory primitives in `src/optimization/info_theory.py`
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
from morphism_retriever import CandidateMatch, MorphismRetriever
from optimization import (
    CoupledConstraint,
    compute_clarification_eig,
    compute_fisher_info_boundary,
    compute_gbnf_entropy_reduction,
    compute_layer_dpi_ledger,
    compute_mdl_compression_gain,
    compute_pass_at_k_ceiling,
    compute_vendi_semantic_volume,
    calibrate_beta_from_margin_target,
    estimate_fano_error_bound,
    estimate_infonce_mutual_info,
    fit_type_aware_riemannian_metric,
    select_submodular_vendi_subset,
    solve_entropic_ot_clause_assignment,
    solve_minimax_adversarial_witness,
)
from schema import MorphismSpec, SlotSpec


def test_optimal_transport_one_to_one_dustbin_and_retriever():
    # Exact 3x3 diagonal preference -> clean 1-to-1 matching, zero duplicates
    C = [
        [0.05, 0.90, 0.85],
        [0.88, 0.08, 0.92],
        [0.91, 0.86, 0.04],
    ]
    res = solve_entropic_ot_clause_assignment(C, epsilon=0.05, dustbin_cost=0.80)
    assert res.converged is True
    assert res.coverage_ratio == 1.0
    assigned = {(i, j) for i, j, _m in res.matched_pairs}
    assert assigned == {(0, 0), (1, 1), (2, 2)}

    # Truly OOD clause (all costs > dustbin_cost) routed to dustbin
    C_ood = [
        [0.05, 0.95],
        [0.99, 0.99],
    ]
    res_ood = solve_entropic_ot_clause_assignment(C_ood, epsilon=0.05, dustbin_cost=0.50)
    assert res_ood.dustbin_mass_by_clause[1] > 0.5
    assert res_ood.coverage_ratio < 1.0

    # Retriever integration helper
    m1 = MorphismSpec(morphism_id="M1", module_name="m", docstring="a", code_template="m.a()")
    m2 = MorphismSpec(morphism_id="M2", module_name="m", docstring="b", code_template="m.b()")
    ret = MorphismRetriever([m1, m2])
    cands = {
        "t1": [CandidateMatch(morphism=m1, morphism_id="M1", module="m", score=0.92, dense_score=0.92, bm25_score=0.9, match_mode="hybrid")],
        "t2": [CandidateMatch(morphism=m2, morphism_id="M2", module="m", score=0.89, dense_score=0.89, bm25_score=0.8, match_mode="hybrid")],
    }
    ot_r = ret.align_clauses_optimal_transport(["t1", "t2"], cands)
    assert ot_r.coverage_ratio == 1.0
    assert len(ot_r.matched_pairs) == 2


def test_submodular_vendi_beats_collapsed_subset():
    rng = np.random.default_rng(7)
    # 5 near-duplicate vectors around e0, plus 3 orthogonal vectors e1, e2, e3
    embs = []
    for _ in range(5):
        v = np.array([1.0, 0.0, 0.0, 0.0]) + rng.normal(0.0, 0.01, 4)
        embs.append(v / np.linalg.norm(v))
    for k in range(1, 4):
        v = np.zeros(4)
        v[k] = 1.0
        embs.append(v)
    E = np.vstack(embs)

    res = select_submodular_vendi_subset(E, budget_k=4, relevance_weight=0.0)
    assert len(res.selected_indices) == 4
    v_collapsed, _ = compute_vendi_semantic_volume(E[:4], kernel="cosine")
    assert res.total_vendi_volume > v_collapsed * 2.5
    assert res.total_vendi_volume >= 3.9


def test_sub_namespace_schema_and_routing():
    morphs = [
        MorphismSpec(
            morphism_id="ALG_SOLVE",
            module_name="mathlib",
            sub_namespace="mathlib.linalg",
            docstring="solve linear system matrix eigenvalues decomposition",
            code_template="mathlib.linalg.solve({a})",
            domain={"a": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            codomain={"out": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
        ),
        MorphismSpec(
            morphism_id="FFT_RFFT",
            module_name="mathlib",
            sub_namespace="mathlib.fft",
            docstring="fast fourier spectrum frequency transform signal",
            code_template="mathlib.fft.rfft({x})",
            domain={"x": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            codomain={"out": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
        ),
        MorphismSpec(
            morphism_id="RNG_NORMAL",
            module_name="mathlib",
            sub_namespace="mathlib.random",
            docstring="sample gaussian random normal distribution generator",
            code_template="mathlib.random.normal({n})",
            domain={"n": SlotSpec(carrier="int", typestate="any", value_class="data", resource_mode="value")},
            codomain={"out": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
        ),
    ]
    ret = MorphismRetriever(morphs)
    routed = ret.route_sub_namespaces("compute fourier frequency spectrum", "mathlib", max_sub_namespaces=1)
    assert routed == {"mathlib.fft"}
    assert ret.route_sub_namespaces("anything", "unknown_mod") is None


def test_riemannian_metric_reduces_crowding_and_raises_margin():
    rng = np.random.default_rng(123)
    # Strongly anisotropic cone (large shared bias vector) mimicking neural embeddings
    cone = np.zeros(16)
    cone[0] = 5.0
    E_list = []
    labels = []
    for cls_i in range(4):
        cls_dir = np.zeros(16)
        cls_dir[1 + cls_i] = 1.0
        for _ in range(12):
            v = cone + 0.55 * cls_dir + rng.normal(0.0, 0.15, 16)
            E_list.append(v / np.linalg.norm(v))
            labels.append(f"sig_{cls_i}")
    E = np.vstack(E_list)

    res = fit_type_aware_riemannian_metric(E, labels, rank=8, l2_reg=0.05)
    assert res.warped_v_sem > res.raw_v_sem * 1.5
    assert res.warped_crowding_rho < res.raw_crowding_rho
    assert res.warped_margin > res.raw_margin
    Z = res.transform(E[:5])
    assert Z.shape == (5, res.rank)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1.0, atol=1e-6)


def test_minimax_adversarial_witness_finds_hidden_bug():
    # Buggy behavior only manifests when x approaches upper bound (> 8.0), passing interior x=5.0!
    def _viol(pt: dict) -> float:
        x = pt["x"]
        return max(0.0, x - 8.0)

    res = solve_minimax_adversarial_witness(
        _viol,
        ["x"],
        linear_bounds={"x": (0.0, 10.0)},
        n_restarts=4,
    )
    assert res.found_failure is True
    assert res.best_point["x"] >= 8.5
    assert res.max_violation > 0.5

    # Also verify PythonLanguageDriver hook
    drv = PythonLanguageDriver()
    drv_res = drv.synthesize_minimax_adversarial_witness(
        eval_violation_fn=lambda pt: (1.0 if pt["a"] + pt["b"] > 1.05 else 0.0),
        var_names=["a", "b"],
        linear_bounds={"a": (0.0, 1.0), "b": (0.0, 1.0)},
        coupled_constraints=[CoupledConstraint("le", ("a", "b"))],
    )
    assert drv_res is not None
    assert drv_res.found_failure is True


def test_information_theory_all_8_primitives():
    # 1. Fano bound
    f_perf = estimate_fano_error_bound(math.log2(1024), 1024)
    assert math.isclose(f_perf.min_error_rate, 0.0, abs_tol=1e-6)
    f_zero = estimate_fano_error_bound(0.0, 1024)
    assert math.isclose(f_zero.min_error_rate, 1023.0 / 1024.0, abs_tol=1e-4)

    # 2. InfoNCE MI
    S = np.eye(16) * 2.0 + 0.05
    mi_r = estimate_infonce_mutual_info(S)
    assert mi_r.top1_acc == 1.0
    assert mi_r.mi_bits > 3.5

    # 3. DPI ledger
    dpi = compute_layer_dpi_ledger(
        ["prompt", "L0", "L1", "L2"],
        [10.0, 9.2, 6.0, 5.5],
        universe_entropy_bits=10.5,
    )
    assert dpi.dpi_monotone is True
    assert dpi.worst_bottleneck == "L0->L1"

    # 4. GBNF entropy reduction
    gb = compute_gbnf_entropy_reduction([12.0, 10.0, 8.0], [2.0, 1.0, 1.0])
    assert math.isclose(gb.total_bits_saved, 26.0, abs_tol=1e-6)
    assert gb.reduction_ratio > 0.85

    # 5. Pass@K ceiling
    pak = compute_pass_at_k_ceiling([1.0, 2.0, 25.0], k_values=(1, 4, 8))
    assert pak.pass_at_k[8] > pak.pass_at_k[4] > pak.pass_at_k[1]
    assert math.isclose(pak.hard_floor_fraction, 1.0 / 3.0, abs_tol=1e-6)

    # 6. Fisher boundary
    rng = np.random.default_rng(42)
    fb = compute_fisher_info_boundary(rng.normal(0.85, 0.08, 100), rng.normal(0.35, 0.10, 100), tau=0.60)
    assert fb.fisher_info_at_tau > 10.0
    assert fb.js_divergence_bits > 0.8

    # 7. Active clarification EIG
    eig = compute_clarification_eig(
        [0.5, 0.5],
        [{"mode": "fast", "fmt": "csv"}, {"mode": "accurate", "fmt": "csv"}],
    )
    assert eig.best_slot == "mode"
    assert math.isclose(eig.best_eig_bits, 1.0, abs_tol=1e-6)
    assert math.isclose(eig.eig_by_slot["fmt"], 0.0, abs_tol=1e-6)

    # 8. MDL compression gain
    mdl = compute_mdl_compression_gain(1000, 40, mean_slots_flat=4.0, mean_slots_factored=4.0)
    assert mdl.bits_saved > 0.0
    assert mdl.compression_ratio > 3.0


def test_calibrate_beta_from_margin_target():
    from optimization import solve_optimal_active_volume

    sharp_scores = [[0.92, 0.80, 0.72, 0.65, 0.60]] * 5
    flat_scores = [[0.52, 0.51, 0.50, 0.49, 0.48]] * 5
    b_sharp = calibrate_beta_from_margin_target(sharp_scores, target_mean_v_eff=2.5)
    b_flat = calibrate_beta_from_margin_target(flat_scores, target_mean_v_eff=2.5)
    assert b_flat > b_sharp
    v_sharp = solve_optimal_active_volume(sharp_scores[0], beta=b_sharp, min_k=1, max_k=5).v_eff
    v_flat = solve_optimal_active_volume(flat_scores[0], beta=b_flat, min_k=1, max_k=5).v_eff
    assert math.isclose(v_sharp, 2.5, abs_tol=0.15)
    assert math.isclose(v_flat, 2.5, abs_tol=0.15)


def test_retriever_ot_alignment_riemannian_and_subns_filter():
    from intent_ir import IntentTerm, ProgramTerm

    morphs = [
        MorphismSpec(
            morphism_id="ALG_A", module_name="ml", sub_namespace="ml.alpha",
            docstring="alpha filter transform signal", code_template="ml.a({x})",
            domain={"x": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            codomain={"y": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            primary_domain_slot="x", primary_codomain_slot="y",
        ),
        MorphismSpec(
            morphism_id="ALG_B", module_name="ml", sub_namespace="ml.beta",
            docstring="beta aggregate summarize group", code_template="ml.b({x})",
            domain={"x": SlotSpec(carrier="int", typestate="any", value_class="data", resource_mode="value")},
            codomain={"z": SlotSpec(carrier="str", typestate="any", value_class="data", resource_mode="value")},
            primary_domain_slot="x", primary_codomain_slot="z",
        ),
        MorphismSpec(
            morphism_id="ALG_C", module_name="ml",
            docstring="unannotated generic helper", code_template="ml.c({x})",
            domain={"x": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            codomain={"w": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            primary_domain_slot="x", primary_codomain_slot="w",
        ),
        MorphismSpec(
            morphism_id="ALG_D", module_name="ml", sub_namespace="ml.alpha",
            docstring="alpha signal normalize scale", code_template="ml.d({x})",
            domain={"x": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            codomain={"y": SlotSpec(carrier="any", typestate="any", value_class="data", resource_mode="value")},
            primary_domain_slot="x", primary_codomain_slot="y",
        ),
    ]

    def _cone_embed(texts, mode="document"):
        out = []
        for t in texts:
            tl = str(t).lower()
            v = [5.0, 0.0, 0.0, 0.0]
            if "alpha" in tl or "signal" in tl:
                v[1] = 0.6
            elif "beta" in tl or "aggregate" in tl:
                v[2] = 0.6
            else:
                v[3] = 0.6
            nrm = math.sqrt(sum(x * x for x in v))
            out.append([x / nrm for x in v])
        return out

    ret = MorphismRetriever(morphs, embed_fn=_cone_embed)
    # 1. Sub-namespace filter preserves unannotated morphism ALG_C (idx 2) while slicing ml.alpha
    filtered = ret._filter_by_routed_sub_namespaces("alpha signal", "ml", [0, 1, 2, 3], max_sub_namespaces=1)
    assert 0 in filtered and 3 in filtered and 2 in filtered and 1 not in filtered

    # 2. Automatic ot_alignment populated on multi-term ProgramRetrievalResult
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="alpha signal then beta aggregate",
        terms=[
            IntentTerm(id="t1", kind="call", intent="alpha signal", module_hint="ml", outputs=["a"]),
            IntentTerm(id="t2", kind="call", intent="beta aggregate", module_hint="ml", inputs=["a"], outputs=["b"]),
        ],
        deliverable="b",
    )
    res_p = ret.retrieve_program_with_diagnostics(prog, top_k=4, allowed_modules={"ml"})
    assert res_p.ot_alignment is not None
    assert len(res_p.ot_alignment.matched_pairs) >= 1

    # 3. Riemannian projection reduces crowding and projects both docs and queries consistently
    rm = ret.fit_riemannian_metric_projection(rank=3, l2_reg=0.05)
    assert rm is not None
    # With the M8.1 held-out query MRR safety gate, projection activates ONLY when non-regressing!
    assert rm.heldout_warped_mrr >= rm.heldout_raw_mrr - 1e-6
    if rm.accepted and rm.shrinkage_alpha > 0.0:
        assert rm.warped_crowding_rho <= rm.raw_crowding_rho
        assert ret._riemannian_metric is not None
        q_proj = ret._invoke_embed(["alpha signal"], mode="query")
        assert len(q_proj) == 1
    else:
        assert ret._riemannian_metric is None


def test_platt_calibration_slashes_ece_and_preserves_order():
    from optimization import fit_temperature_platt_calibration
    from reranker import LocalReranker

    rng = np.random.default_rng(7)
    s_pos = rng.normal(2.2, 1.0, 120)
    s_neg = rng.normal(-0.2, 0.9, 600)
    raw = np.concatenate([s_pos, s_neg])
    lbl = np.concatenate([np.ones(120, dtype=int), np.zeros(600, dtype=int)])
    cal = fit_temperature_platt_calibration(raw, lbl)
    assert cal.converged is True
    assert cal.scale > 0.0
    assert cal.calibrated_ece < cal.raw_ece * 0.5
    assert cal.calibrated_brier < cal.raw_brier
    # Monotonicity preserves strict ordering
    assert cal.calibrate_scalar(3.0) > cal.calibrate_scalar(1.0) > cal.calibrate_scalar(-1.0)

    rr = LocalReranker.__new__(LocalReranker)
    rr._score_is_cosine = False
    rr._platt_calibration = None
    rr_res = rr.fit_platt_calibration(raw, lbl)
    assert rr_res.converged is True
    assert rr.apply_calibrated_score(2.0) == cal.calibrate_scalar(2.0)


def test_shrinkage_riemannian_mrr_gate_never_regresses():
    rng = np.random.default_rng(19)
    # Construct isotropic embeddings where whitening can only add noise against unseen queries
    E_d = rng.normal(0.0, 1.0, size=(24, 16))
    E_d /= np.linalg.norm(E_d, axis=1, keepdims=True)
    sigs = [f"s{i % 4}" for i in range(24)]
    q_idxs = list(range(12))
    E_q = E_d[q_idxs] + rng.normal(0.0, 0.35, size=(12, 16))
    E_q /= np.linalg.norm(E_q, axis=1, keepdims=True)
    res = fit_type_aware_riemannian_metric(
        E_d,
        sigs,
        rank=12,
        l2_reg=0.05,
        eval_query_embeddings=E_q,
        eval_true_indices=q_idxs,
    )
    assert res.heldout_warped_mrr >= res.heldout_raw_mrr - 1e-6
    if not res.accepted:
        assert res.shrinkage_alpha == 0.0
        # Identity fallback preserves exact unit-normalized embeddings
        assert np.allclose(res.transform(E_d[:3]), E_d[:3], atol=1e-6)


def test_retriever_score_pairwise_fusion_batch():
    from optimization import ConvexFusionWeights

    morphs = [
        MorphismSpec(
            morphism_id=f"OP_{i}",
            module_name="m",
            docstring=f"op {i}",
            code_template=f"m.op_{i}()",
        )
        for i in range(4)
    ]
    ret = MorphismRetriever(morphs)
    # Default RRF fallback when unfitted
    base_sc = ret.score_pairwise_fusion_batch([0.9, 0.5, 0.2, 0.1], [0.8, 0.6, 0.1, 0.0], [1.0, 0.5, 0.1, 0.0])
    assert len(base_sc) == 4 and base_sc[0] > base_sc[1] > base_sc[2] > base_sc[3]

    # Fitted pairwise convex weights respected
    ret._convex_fusion_weights = ConvexFusionWeights(weights=(0.1, 0.2, 0.3, 0.9), bias=0.0, converged=True, train_nll=0.2)
    pw_sc = ret.score_pairwise_fusion_batch([0.2, 0.8, 0.3, 0.1], [0.2, 0.2, 0.2, 0.2], [0.95, 0.1, 0.0, 0.0])
    assert pw_sc[0] > pw_sc[1]


def test_margin_cliff_path_detour_dual_ood_and_soft_subns():
    from optimization import compute_margin_cliff_score, compute_path_detour_ratio
    from intent_ir import IntentTerm, ProgramTerm

    # 1. Margin cliff score
    gn, cliff = compute_margin_cliff_score(
        0.90, 0.85,
        [0.9, 0.4358, 0.0],
        [0.85, -0.5268, 0.0],
        [1.0, 0.0, 0.0],
    )
    assert gn > 0.5 and cliff > 10.0

    # 2. Path detour ratio: bloated chain > straight geodesic arc
    clean = [[1.0, 0.0, 0.0], [0.7, 0.7, 0.0], [0.0, 1.0, 0.0]]
    bloated = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    assert compute_path_detour_ratio(bloated) > compute_path_detour_ratio(clean)
    assert math.isclose(compute_path_detour_ratio(clean), 1.0, abs_tol=0.05)

    # 3. Dual OOD embedder + Soft sub-namespace boosts + path_detour_ratio telemetry
    morphs = [
        MorphismSpec(morphism_id="A1", module_name="m", sub_namespace="m.io", docstring="read csv file", code_template="m.read()"),
        MorphismSpec(morphism_id="A2", module_name="m", sub_namespace="m.linalg", docstring="matrix inverse eigenvalues", code_template="m.inv()"),
        MorphismSpec(morphism_id="A3", module_name="m", docstring="generic unannotated helper", code_template="m.h()"),
    ]

    def _primary_emb(texts, mode="document"):
        out = []
        for t in texts:
            tl = str(t).lower()
            if "csv" in tl or "read" in tl:
                out.append([1.0, 0.0, 0.0])
            elif "matrix" in tl or "eigen" in tl:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    def _ood_emb(texts, mode="document"):
        return [[0.0, 0.0, 1.0] if "poetry" in str(t).lower() else [1.0, 0.0, 0.0] for t in texts]

    ret = MorphismRetriever(morphs, embed_fn=_primary_emb, ood_embed_fn=_ood_emb)
    assert ret.score_ood_dual_channel("read csv data") > ret.score_ood_dual_channel("medieval poetry")

    boosts = ret.compute_soft_sub_namespace_boosts("read csv file", "m", [0, 1, 2], max_boost=0.08)
    assert set(boosts.keys()) == {0, 1, 2}  # Zero morphisms dropped!
    assert boosts[0] > boosts[1] and boosts[2] == 0.0

    prog3 = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="read csv then matrix eigenvalues then helper",
        terms=[
            IntentTerm(id="t1", kind="call", intent="read csv", module_hint="m", outputs=["a"]),
            IntentTerm(id="t2", kind="call", intent="matrix eigenvalues", module_hint="m", inputs=["a"], outputs=["b"]),
            IntentTerm(id="t3", kind="call", intent="generic helper", module_hint="m", inputs=["b"], outputs=["c"]),
        ],
        deliverable="c",
    )
    res3 = ret.retrieve_program_with_diagnostics(prog3, top_k=3, allowed_modules={"m"})
    assert res3.path_detour_ratio is None or res3.path_detour_ratio >= 1.0
