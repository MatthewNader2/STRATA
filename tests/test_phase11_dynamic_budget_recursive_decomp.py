"""Phase 11 micro-tests: dynamic complexity-driven N-budgeting & recursive D-depth decomposition."""
from __future__ import annotations

import json
import math
from typing import Any, List, Sequence

from src.categorical_planner import CategoricalPlanner
from src.coercion_graph import CarrierLattice, CoercionSubcategory, PrerequisiteGraph
from src.dynamic_budget import (
    MonotoneProgressGuard,
    adaptive_retrieval_top_k,
    compute_beam_budget,
    compute_cegis_ceiling,
    compute_decomposition_depth,
    compute_dynamic_budget,
)
from src.frontends.neural_frontend import _count_structural_clauses, compile_hierarchical_program_term
from src.intent_ir import IntentTerm, ProgramTerm
from src.morphism_retriever import CandidateMatch, MorphismRetriever
from src.schema import CoercionSpec, MorphismSpec, SlotSpec
from src.strata_pipeline import StrataPipeline


def _make_coercion(mid: str, src_carrier: str, dst_carrier: str, module: str = "acme_core") -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=module,
        docstring=f"Convert {src_carrier} to {dst_carrier}.",
        code_template="{out} = convert_{mid}({x})".replace("{mid}", mid.lower()),
        dependencies=[],
        domain={"x": SlotSpec(carrier=src_carrier, value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier=dst_carrier, value_class="data")},
        mutation_type="pure",
        coercion_spec=CoercionSpec(is_coercion=True, lossy=False),
    )


def _make_chain_op(mid: str, src_carrier: str, dst_carrier: str, module: str = "acme_pipe") -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=module,
        docstring=f"Advance stage from {src_carrier} to {dst_carrier}.",
        code_template="{out} = step_{mid}({x})".replace("{mid}", mid.lower()),
        dependencies=[],
        domain={"x": SlotSpec(carrier=src_carrier, value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier=dst_carrier, value_class="data")},
        mutation_type="pure",
    )


def test_dynamic_coercion_diameter_scales_from_0_to_6_and_preserves_override() -> None:
    lattice = CarrierLattice()
    empty_cg = CoercionSubcategory.build([], lattice)
    assert empty_cg.graph_diameter() == 0
    empty_planner = CategoricalPlanner(empty_cg, lattice)
    assert empty_planner.max_coercion_hops == 0

    coercions = [_make_coercion(f"C_{i}_{i+1}", f"T{i}", f"T{i+1}") for i in range(6)]
    consumer = _make_chain_op("USE_T6", "T6", "ResultType", module="acme_use")
    cg = CoercionSubcategory.build(coercions + [consumer], lattice)
    assert cg.graph_diameter() == 6

    auto_planner = CategoricalPlanner(cg, lattice, morphisms=coercions + [consumer])
    assert auto_planner.max_coercion_hops == 6

    prog = ProgramTerm(
        raw_prompt="consume T6 from initial T0",
        terms=[
            IntentTerm(
                id="n1",
                kind="call",
                intent="USE_T6",
                inputs=["v0"],
                outputs=["res"],
                params={},
            )
        ],
        initial_context={"v0": "T0"},
        deliverable="res",
        source_mode="formal_syntax",
    )
    cands = {
        "n1": [
            CandidateMatch(
                morphism=consumer,
                morphism_id="USE_T6",
                module="acme_use",
                score=1.0,
                match_mode="formal_exact",
            )
        ]
    }
    res_auto = auto_planner.derive(prog, cands)
    assert res_auto.ok and res_auto.chosen_derivation is not None
    coercion_steps = [s for s in res_auto.chosen_derivation.steps if s.is_coercion]
    assert len(coercion_steps) == 6

    # Explicit override (e.g., no_coercion_graph ablation) must strictly force 0 hops.
    zero_planner = CategoricalPlanner(cg, lattice, max_coercion_hops=0, morphisms=coercions + [consumer])
    assert zero_planner.max_coercion_hops == 0
    res_zero = zero_planner.derive(prog, cands)
    assert not res_zero.ok


def test_dynamic_prerequisite_max_depth_scales_to_deep_chain() -> None:
    lattice = CarrierLattice()
    empty_pg = PrerequisiteGraph.build([], lattice)
    assert empty_pg.max_acyclic_depth() == 0
    assert CategoricalPlanner(CoercionSubcategory.build([], lattice), lattice, prerequisite_graph=empty_pg).max_prerequisite_hops == 0

    unit_init = MorphismSpec(
        morphism_id="INIT_S0",
        module_name="acme_pipe",
        docstring="Initialize S0.",
        code_template="{out} = init_s0()",
        dependencies=[],
        domain={},
        codomain={"out": SlotSpec(carrier="ProtoState", typestate="s0", resource_mode="acquire", value_class="data")},
        mutation_type="stateful_allocation",
    )
    chain_ops = [
        MorphismSpec(
            morphism_id=f"ADV_{i}_{i+1}",
            module_name="acme_pipe",
            docstring=f"Advance protocol typestate from s{i} to s{i+1}.",
            code_template=f"{{out}} = step_adv_{i}_{i+1}({{x}})",
            dependencies=[],
            domain={"x": SlotSpec(carrier="ProtoState", typestate=f"s{i}", value_class="data", required=True)},
            codomain={"out": SlotSpec(carrier="ProtoState", typestate=f"s{i+1}", value_class="data")},
            mutation_type="pure",
        )
        for i in range(5)
    ]
    pg = PrerequisiteGraph.build([unit_init] + chain_ops, lattice)
    assert pg.max_acyclic_depth() == 6

    cg = CoercionSubcategory.build([], lattice)
    auto_planner = CategoricalPlanner(cg, lattice, prerequisite_graph=pg)
    assert auto_planner.max_prerequisite_hops == 6

    zero_planner = CategoricalPlanner(cg, lattice, prerequisite_graph=pg, max_prerequisite_hops=0)
    assert zero_planner.max_prerequisite_hops == 0


def test_adaptive_retrieval_top_k_sharp_vs_ambiguous_entropy() -> None:
    sharp_k = adaptive_retrieval_top_k(
        [0.97, 0.42, 0.41, 0.40, 0.39, 0.38],
        tau_h0=0.35,
        universe_size=256,
    )
    assert sharp_k == 2

    ambig_k = adaptive_retrieval_top_k(
        [0.72, 0.71, 0.70, 0.69, 0.68, 0.67, 0.66, 0.65, 0.64, 0.63],
        tau_h0=0.50,
        universe_size=256,
    )
    assert ambig_k >= 9

    # End-to-end MorphismRetriever check: top_k=None adapts, top_k=1 strictly caps to 1.
    morphs = [
        _make_chain_op(f"OP_{i}", f"In{i}", f"Out{i}", module="acme_ret")
        for i in range(10)
    ]

    def _flat_embed(texts: Sequence[str], **_kw: Any) -> List[List[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def _ambig_rerank(_q: str, docs: List[str]) -> List[float]:
        return [0.72 - 0.01 * i for i in range(len(docs))]

    def _sharp_rerank(_q: str, docs: List[str]) -> List[float]:
        return [0.98 if i == 0 else 0.40 for i in range(len(docs))]

    ret_ambig = MorphismRetriever(morphs, embed_fn=_flat_embed, rerank_fn=_ambig_rerank, ood_dense_threshold=0.1, ood_rerank_threshold=0.3)
    term = IntentTerm(id="t1", kind="call", intent="generic stage transformation", inputs=[], outputs=["x"], params={})
    res_ambig = ret_ambig.retrieve_term_with_diagnostics(term, "slm_compiled", top_k=None)
    assert not res_ambig.ood_rejected
    assert len(res_ambig.candidates) >= 7

    res_cap1 = ret_ambig.retrieve_term_with_diagnostics(term, "slm_compiled", top_k=1)
    assert len(res_cap1.candidates) == 1

    ret_sharp = MorphismRetriever(morphs, embed_fn=_flat_embed, rerank_fn=_sharp_rerank, ood_dense_threshold=0.1, ood_rerank_threshold=0.3)
    res_sharp = ret_sharp.retrieve_term_with_diagnostics(term, "slm_compiled", top_k=None)
    assert not res_sharp.ood_rejected
    assert len(res_sharp.candidates) <= 3
    assert len(res_sharp.candidates) < len(res_ambig.candidates)


def test_dynamic_beam_width_scales_with_homset_branching_entropy() -> None:
    det_cands = {
        "t1": [CandidateMatch(morphism=None, morphism_id="M1", module="m", score=0.95, match_mode="x")],
        "t2": [CandidateMatch(morphism=None, morphism_id="M2", module="m", score=0.95, match_mode="x")],
    }
    b_det, e_det = compute_beam_budget(det_cands, universe_size=100)
    assert b_det == 4
    assert e_det >= 200

    ambig_cands = {
        f"t{i}": [
            CandidateMatch(morphism=None, morphism_id=f"M{i}_{j}", module="m", score=0.72 - 0.01 * j, match_mode="x")
            for j in range(5)
        ]
        for i in range(6)
    }
    b_amb, e_amb = compute_beam_budget(ambig_cands, universe_size=100, has_verifier=True)
    assert b_amb >= b_det + 8
    assert e_amb > e_det


def test_monotone_progress_guard_continues_on_descent_and_halts_on_oscillation_or_regression() -> None:
    g = MonotoneProgressGuard(max_repairs=5)
    assert g.should_continue(refusal_kind="SYNTAX_ERROR", error_count=2, diagnostics=["err1", "err2"]) == (True, "initial_repair")
    assert g.should_continue(refusal_kind="TYPE_MISMATCH", error_count=2, diagnostics=["t1", "t2"]) == (True, "strict_progress")
    assert g.should_continue(refusal_kind="TYPE_MISMATCH", error_count=1, diagnostics=["t1"]) == (True, "strict_progress")
    assert g.should_continue(refusal_kind="ENTAILMENT_MISMATCH", error_count=1, diagnostics=["m1"]) == (True, "strict_progress")

    g_osc = MonotoneProgressGuard(max_repairs=5)
    assert g_osc.should_continue(refusal_kind="TYPE_MISMATCH", error_count=1, diagnostics=["bad X"])[0] is True
    assert g_osc.should_continue(refusal_kind="TYPE_MISMATCH", error_count=1, diagnostics=["  bad   x "]) == (False, "oscillation_detected")

    g_reg = MonotoneProgressGuard(max_repairs=5)
    assert g_reg.should_continue(refusal_kind="TYPE_MISMATCH", error_count=1, diagnostics=["t1"])[0] is True
    assert g_reg.should_continue(refusal_kind="SYNTAX_ERROR", error_count=1, diagnostics=["s1"]) == (False, "regressed")

    # End-to-end StrataPipeline multi-step monotone CEGIS recovery:
    # attempt 0 -> OUT_OF_UNIVERSE (rank 4, partial match),
    # attempt 1 -> ENTAILMENT_MISMATCH (rank 2, strict progress!),
    # attempt 2 -> success!
    op_a = MorphismSpec(
        morphism_id="ACME_STEP_A",
        module_name="acme_cegis",
        docstring="Perform step alpha transformation.",
        code_template="{out} = step_alpha()",
        dependencies=[],
        domain={},
        codomain={"out": SlotSpec(carrier="AlphaState", value_class="data")},
        mutation_type="pure",
    )
    op_b = MorphismSpec(
        morphism_id="ACME_STEP_B",
        module_name="acme_cegis",
        docstring="Perform step beta transformation.",
        code_template="{out} = step_beta({inp})",
        dependencies=[],
        domain={"inp": SlotSpec(carrier="AlphaState", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="BetaState", value_class="data")},
        mutation_type="pure",
    )

    calls = [0]

    def _llm(_user_input: str, _schema: Any, _sys_prompt: str, **_kw: Any) -> str:
        idx = calls[0]
        calls[0] += 1
        if idx == 0:
            terms = [
                {"id": "n1", "kind": "call", "intent": "zyxwvut qrstuv imaginary nonop", "module_hint": None, "inputs": [], "outputs": ["v0"], "params": {}},
                {"id": "n2", "kind": "call", "intent": "perform step alpha transformation", "module_hint": "acme_cegis", "inputs": ["v0"], "outputs": ["v1"], "params": {}},
            ]
            deliv = "v1"
        elif idx == 1:
            terms = [
                {"id": "n1", "kind": "call", "intent": "perform step alpha transformation", "module_hint": "acme_cegis", "inputs": [], "outputs": ["v1"], "params": {}},
            ]
            deliv = "v1"
        else:
            terms = [
                {"id": "n1", "kind": "call", "intent": "perform step alpha transformation", "module_hint": "acme_cegis", "inputs": [], "outputs": ["v1"], "params": {}},
                {"id": "n2", "kind": "call", "intent": "perform step beta transformation", "module_hint": "acme_cegis", "inputs": ["v1"], "outputs": ["v2"], "params": {}},
            ]
            deliv = "v2"
        return json.dumps({"assets": {}, "required_modules": [], "terms": terms, "deliverable": deliv, "ambiguities": []})

    def _embed(texts: Sequence[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = str(t).lower()
            if "beta" in tl:
                out.append([0.0, 1.0, 0.0])
            elif "alpha" in tl:
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    def _rerank(q: str, docs: List[str]) -> List[float]:
        ql = str(q).lower()
        return [
            0.70 if (("alpha" in ql and "alpha" in str(d).lower()) or ("beta" in ql and "beta" in str(d).lower())) else 0.05
            for d in docs
        ]

    pipe = StrataPipeline(
        morphisms=[op_a, op_b],
        lattice=CarrierLattice(),
        has_llm=True,
        generate_fn=_llm,
        embed_fn=_embed,
        rerank_fn=_rerank,
        entailment_verify_fn=lambda _p, summary: ("ACME_STEP_B" in str(summary), "missing beta step"),
        max_repair_turns=3,
        enable_bidirectional_elaboration=False,
    )
    res = pipe.run("perform step alpha transformation and perform step beta transformation", execute=False)
    assert res.ok
    assert calls[0] == 3
    assert res.dynamic_budget is not None
    assert res.dynamic_budget["mode"] == "auto"
    assert res.dynamic_budget["retrieval_top_k_by_term"]
    assert res.dynamic_budget["cegis_repair_ceiling"] == 3


def test_recursive_d_depth_hierarchical_decomposition() -> None:
    clauses = [f"stage action {i:02d} transforms record {i:02d}" for i in range(18)]
    long_prompt = "; ".join(clauses)
    cnt = _count_structural_clauses(long_prompt)
    assert cnt == 18
    assert compute_decomposition_depth(cnt, leaf_clause_budget=4) == 3

    step_seq = [0]

    def _split_gen(user_msg: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "segments" in props:
            parts = [p.strip() for p in user_msg.split(";") if p.strip()]
            if len(parts) < 2:
                return json.dumps({"required_modules": [], "segments": [{"stage_id": "a", "span": user_msg, "is_loop_block": False}]})
            mid = len(parts) // 2
            left = "; ".join(parts[:mid])
            right = "; ".join(parts[mid:])
            return json.dumps(
                {
                    "required_modules": ["acme_flow"],
                    "segments": [
                        {"stage_id": "left", "span": left, "is_loop_block": False},
                        {"stage_id": "right", "span": right, "is_loop_block": False},
                    ],
                }
            )
        idx = step_seq[0]
        step_seq[0] += 1
        inps = [] if idx == 0 else [f"v{idx - 1}"]
        out_v = f"v{idx}"
        return json.dumps(
            {
                "assets": {},
                "required_modules": ["acme_flow"],
                "terms": [
                    {
                        "id": "n1",
                        "kind": "call",
                        "intent": f"process leaf batch {idx}",
                        "module_hint": "acme_flow",
                        "inputs": inps,
                        "outputs": [out_v],
                        "params": {},
                    }
                ],
                "deliverable": out_v,
                "ambiguities": [],
            }
        )

    res = compile_hierarchical_program_term(
        long_prompt,
        _split_gen,
        loaded_modules=["acme_flow"],
        leaf_clause_budget=4,
    )
    assert res is not None and res.ok and res.term is not None
    assert res.decomposition_depth == 3
    ids = [t.id for t in res.term.terms]
    assert len(ids) == len(set(ids))
    assert any(tid.startswith("s1_2_1_") or tid.startswith("s2_2_1_") for tid in ids)
    assert not res.term.validate_dag()

    # Non-shrinking / low-coverage sub-partition at depth > 0 falls back to leaf cleanly.
    def _bad_sub_gen(user_msg: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "segments" in props:
            parts = [p.strip() for p in user_msg.split(";") if p.strip()]
            if len(parts) == 18:
                mid = len(parts) // 2
                return json.dumps(
                    {
                        "required_modules": ["acme_flow"],
                        "segments": [
                            {"stage_id": "l", "span": "; ".join(parts[:mid]), "is_loop_block": False},
                            {"stage_id": "r", "span": "; ".join(parts[mid:]), "is_loop_block": False},
                        ],
                    }
                )
            # At depth >= 1, return a non-shrinking bad partition that must fall back to leaf compile.
            return json.dumps(
                {
                    "required_modules": [],
                    "segments": [
                        {"stage_id": "bad1", "span": user_msg, "is_loop_block": False},
                        {"stage_id": "bad2", "span": "unrelated", "is_loop_block": False},
                    ],
                }
            )
        return json.dumps(
            {
                "assets": {},
                "required_modules": ["acme_flow"],
                "terms": [{"id": "n1", "kind": "call", "intent": "fallback leaf", "inputs": [], "outputs": ["okv"], "params": {}}],
                "deliverable": "okv",
                "ambiguities": [],
            }
        )

    fb_res = compile_hierarchical_program_term(
        long_prompt,
        _bad_sub_gen,
        loaded_modules=["acme_flow"],
        leaf_clause_budget=4,
    )
    assert fb_res is not None and fb_res.ok and fb_res.term is not None
    assert not fb_res.term.validate_dag()

    # Low-coverage partition at depth == 0 still returns None (monotonic fallback to single-pass Stage 1).
    def _bad_root_gen(user_msg: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        return json.dumps(
            {
                "required_modules": [],
                "segments": [
                    {"stage_id": "a", "span": "tiny fragment", "is_loop_block": False},
                    {"stage_id": "b", "span": "other fragment", "is_loop_block": False},
                ],
            }
        )

    assert compile_hierarchical_program_term(long_prompt, _bad_root_gen, loaded_modules=["acme_flow"]) is None

    # Sanity check compute_cegis_ceiling & compute_dynamic_budget wiring.
    assert compute_cegis_ceiling(1, base_repairs=0) == 0
    assert compute_cegis_ceiling(16, base_repairs=1) == min(6, 1 + min(3, int(math.floor(math.log2(16))) - 1))
    b_auto = compute_dynamic_budget(universe_size=64, prompt_clause_count=18, prompt_char_count=len(long_prompt))
    assert b_auto.decomposition_depth_budget == 3
    assert b_auto.to_dict()["mode"] == "auto"
