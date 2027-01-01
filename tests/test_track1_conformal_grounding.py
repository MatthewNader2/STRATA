"""
tests/test_track1_conformal_grounding.py — Micro-tests for Track 1 Phase 1.1:
Unified Split-Conformal & Empirical Temperature Calibration.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Sequence

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from categorical_planner import CategoricalPlanner
from coercion_graph import CarrierLattice, CoercionSubcategory
from conformal_calibrator import (
    GAUSSIAN_MAD_CONSISTENCY,
    analytical_conformal_band,
    conformal_lower_quantile,
    conformal_p_value,
    conformal_upper_quantile,
    empirical_mad_scale,
    fit_conformal_band,
    is_posterior_information_ambiguous,
    is_top2_information_ambiguous,
)
from dynamic_budget import _softmax_perplexity
from intent_ir import IntentTerm, ProgramTerm
from morphism_retriever import CandidateMatch, MorphismRetriever
from schema import MorphismSpec, SlotSpec


def _make_morph(mid: str, mod: str, doc: str, in_c: str = "int", out_c: str = "int") -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=mod,
        docstring=doc,
        code_template=f"{{out}} = {mod}.{mid.split('.')[-1]}({{x}})",
        dependencies=[],
        domain={
            "x": SlotSpec(
                carrier=in_c,
                typestate="any",
                required=True,
                value_class="data",
                resource_mode="value",
            )
        },
        codomain={
            "out": SlotSpec(
                carrier=out_c,
                typestate="any",
                value_class="data",
                resource_mode="value",
            )
        },
        effects=[],
        mutation_type="pure",
    )


def test_affine_scale_invariance_of_conformal_band_and_perplexity() -> None:
    pos = [0.62, 0.71, 0.74, 0.79, 0.83, 0.88, 0.92, 0.95]
    neg = [0.10, 0.14, 0.19, 0.23, 0.29, 0.31, 0.38, 0.42]
    scale = 3.7
    shift = -12.4
    pos_scaled = [scale * x + shift for x in pos]
    neg_scaled = [scale * x + shift for x in neg]

    band_raw = fit_conformal_band(pos, neg, alpha=0.05, bounded_unit=False)
    band_scaled = fit_conformal_band(pos_scaled, neg_scaled, alpha=0.05, bounded_unit=False)

    assert band_scaled.tau_low == pytest.approx(scale * band_raw.tau_low + shift)
    assert band_scaled.tau_accept == pytest.approx(scale * band_raw.tau_accept + shift)
    assert band_scaled.tau_upper == pytest.approx(scale * band_raw.tau_upper + shift)
    assert band_scaled.temperature == pytest.approx(scale * band_raw.temperature)

    probes = [0.05, 0.25, 0.45, 0.62, 0.75, 0.85, 0.99]
    for p in probes:
        assert band_raw.classify(p) == band_scaled.classify(scale * p + shift)

    p_raw = _softmax_perplexity(pos, temperature=band_raw.temperature)
    p_scaled = _softmax_perplexity(pos_scaled, temperature=band_scaled.temperature)
    assert p_raw == pytest.approx(p_scaled, rel=1e-9, abs=1e-9)

    assert empirical_mad_scale(pos_scaled) == pytest.approx(scale * empirical_mad_scale(pos))
    assert GAUSSIAN_MAD_CONSISTENCY == pytest.approx(1.4826, abs=1e-3)


def test_alpha_monotonicity_widens_verify_band() -> None:
    alphas = [0.20, 0.10, 0.05, 0.01]
    ana_widths = [
        analytical_conformal_band(0.55, a).tau_upper - analytical_conformal_band(0.55, a).tau_low
        for a in alphas
    ]
    for prev, nxt in zip(ana_widths, ana_widths[1:]):
        assert nxt >= prev - 1e-12
    assert ana_widths[-1] > ana_widths[0]

    # Overlapping distributions: decreasing alpha widens the ambiguity/verify band [tau_in, tau_ood)
    pos_ov = [0.35 + 0.01 * i for i in range(60)]
    neg_ov = [0.15 + 0.01 * i for i in range(60)]
    fit_widths = [
        fit_conformal_band(pos_ov, neg_ov, alpha=a, bounded_unit=True).tau_upper
        - fit_conformal_band(pos_ov, neg_ov, alpha=a, bounded_unit=True).tau_low
        for a in alphas
    ]
    for prev, nxt in zip(fit_widths, fit_widths[1:]):
        assert nxt >= prev - 1e-12
    assert fit_widths[-1] > fit_widths[0]

    # Separable distributions: decreasing alpha monotonically raises tau_ood = tau_low
    pos_sep = [0.40 + 0.01 * i for i in range(60)]
    neg_sep = [0.05 + 0.005 * i for i in range(60)]
    sep_lows = [fit_conformal_band(pos_sep, neg_sep, alpha=a, bounded_unit=True).tau_low for a in alphas]
    for prev, nxt in zip(sep_lows, sep_lows[1:]):
        assert nxt >= prev - 1e-12
    pos = pos_sep

    # Exact p-value monotonicity check
    pv_lo = conformal_p_value(0.45, pos)
    pv_hi = conformal_p_value(0.90, pos)
    assert 0.0 < pv_lo < pv_hi <= 1.0
    assert conformal_lower_quantile(pos, 0.05) <= conformal_upper_quantile(pos, 0.05)


def test_small_and_large_universe_calibration_stability() -> None:
    # Pure mathematical stability for N=3 and N=1500
    pos_3 = [0.80, 0.85, 0.92]
    neg_3 = [0.10, 0.20, 0.30]
    b3 = fit_conformal_band(pos_3, neg_3, alpha=0.05, bounded_unit=True)
    assert 0.0 <= b3.tau_low <= b3.tau_accept <= b3.tau_upper <= 1.0
    assert b3.temperature > 0.0 and math.isfinite(b3.temperature)

    pos_1500 = [0.60 + 0.39 * (i / 1499.0) for i in range(1500)]
    neg_1500 = [0.02 + 0.45 * (i / 1499.0) for i in range(1500)]
    b1500 = fit_conformal_band(pos_1500, neg_1500, alpha=0.05, bounded_unit=True)
    assert 0.0 <= b1500.tau_low <= b1500.tau_accept <= b1500.tau_upper <= 1.0
    assert b1500.temperature > 0.0 and math.isfinite(b1500.temperature)

    # End-to-end MorphismRetriever small universe (N=3)
    small_morphs = [
        _make_morph("mod_a.alpha_op", "mod_a", "Compute alpha transform on integer."),
        _make_morph("mod_b.beta_op", "mod_b", "Compute beta transform on integer."),
        _make_morph("mod_c.gamma_op", "mod_c", "Compute gamma transform on integer."),
    ]

    def _sep_embed(texts: Sequence[str], **_kw: object) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "alpha" in tl:
                out.append([1.0, 0.0, 0.0])
            elif "beta" in tl:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    ret_small = MorphismRetriever(small_morphs, embed_fn=_sep_embed)
    cal = ret_small.auto_calibrate_conformal(alpha=0.05, core_modules=(), allow_small_universe=True)
    assert cal
    assert 0.0 <= cal["tau_dense_low"] <= cal["tau_dense"] <= 1.0
    assert cal["dense_temp"] > 0.0
    assert ret_small.effective_dense_gray_floor() == pytest.approx(cal["tau_dense_low"])


def test_corpus_mean_idf_information_filter_scales_with_n_docs() -> None:
    def _build_and_score(n_docs: int) -> tuple[int, int, float]:
        morphs = [
            _make_morph(
                f"pkg.op_{i}",
                "pkg",
                f"commonsharedtoken execute pipeline operation {'rarequantumxyz' if i == 0 else f'tok{i}'}",
            )
            for i in range(n_docs)
        ]
        ret = MorphismRetriever(morphs)
        assert ret._mean_idf > 0.0
        rare_idf = ret._idf["rarequantumxyz"]
        common_idf = ret._idf["commonsharedtoken"]
        assert rare_idf > ret._mean_idf > common_idf
        _, _, rare_inf = ret._score_bm25_coverage_and_count(["rarequantumxyz"], rare_idf, 0)
        _, _, common_inf = ret._score_bm25_coverage_and_count(["commonsharedtoken"], common_idf, 0)
        return rare_inf, common_inf, ret._mean_idf

    r5, c5, _ = _build_and_score(5)
    r50, c50, _ = _build_and_score(50)
    assert (r5, c5) == (1, 0)
    assert (r50, c50) == (1, 0)


def test_top2_shannon_information_ambiguity_gate_and_planner_integration() -> None:
    amb_tie, info_tie = is_top2_information_ambiguous(0.50, 0.50, alpha=0.05)
    assert amb_tie is True
    assert info_tie == pytest.approx(0.0, abs=1e-12)

    amb_clear, info_clear = is_top2_information_ambiguous(0.80, 0.20, alpha=0.05)
    assert amb_clear is False
    assert info_clear > 0.05

    # Multi-candidate (k=6) global + top-2 information ambiguity check
    amb_flat6, gdef_flat6, bits_flat6 = is_posterior_information_ambiguous([1.0 / 6.0] * 6, alpha=0.05)
    assert amb_flat6 is True
    assert gdef_flat6 == pytest.approx(0.0, abs=1e-9)
    assert bits_flat6 == pytest.approx(0.0, abs=1e-9)

    conc6 = [0.45, 0.40, 0.06, 0.04, 0.03, 0.02]
    amb_conc6, gdef_conc6, _ = is_posterior_information_ambiguous(conc6, alpha=0.05)
    assert gdef_conc6 > math.sqrt(0.05)
    assert amb_conc6 is False

    partial_tie8 = [0.158] * 6 + [0.026] * 2
    assert is_posterior_information_ambiguous(partial_tie8, alpha=0.05)[0] is True

    # Integrate with CategoricalPlanner in auto mode (entropy/margin thresholds = None)
    m_a = _make_morph("amb.op_a", "amb", "alpha operation")
    m_b = _make_morph("amb.op_b", "amb", "beta operation")
    lat = CarrierLattice({"int": set()})
    cg = CoercionSubcategory.build([m_a, m_b], lat)
    planner = CategoricalPlanner(
        cg,
        lat,
        conformal_alpha=0.05,
        entropy_threshold=None,
        margin_threshold=None,
        morphisms=[m_a, m_b],
    )
    assert planner._explicit_entropy_threshold is None
    assert planner._explicit_margin_threshold is None

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="run operation on x",
        terms=[IntentTerm(id="n1", kind="call", intent="run operation", inputs=["x"], outputs=["y"])],
        return_vars=["y"],
        initial_context={"x": "int"},
    )
    res_tie = planner.derive(
        prog,
        {
            "n1": [
                CandidateMatch(morphism=m_a, morphism_id=m_a.morphism_id, module="amb", score=0.90, match_mode="neural_reranked"),
                CandidateMatch(morphism=m_b, morphism_id=m_b.morphism_id, module="amb", score=0.90, match_mode="neural_reranked"),
            ]
        },
    )
    assert not res_tie.ok
    assert res_tie.refusal_kind == "AMBIGUITY"
    assert "I_top2=" in res_tie.reason

    res_win = planner.derive(
        prog,
        {
            "n1": [
                CandidateMatch(morphism=m_a, morphism_id=m_a.morphism_id, module="amb", score=0.95, match_mode="neural_reranked"),
                CandidateMatch(morphism=m_b, morphism_id=m_b.morphism_id, module="amb", score=0.60, match_mode="neural_reranked"),
            ]
        },
    )
    assert res_win.ok
    assert res_win.chosen_derivation is not None
    assert res_win.chosen_derivation.steps[0].morphism_id == "amb.op_a"
