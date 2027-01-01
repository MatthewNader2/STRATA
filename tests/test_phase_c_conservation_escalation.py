"""Regression & invariant tests for Phase C: grounded prereqs, duplicate/destructor conservation, asset accountability, and monotonic J1 -> closed-universe J2 escalation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from categorical_planner import CategoricalPlanner, DerivationStep
from coercion_graph import CarrierLattice, ObjectSignature
from frontends.neural_frontend import SchemaBindResult
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch
from schema import MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline


def _base_lattice() -> CarrierLattice:
    return CarrierLattice(
        type_parents={
            "str": ["object"],
            "int": ["numeric"],
            "float": ["numeric"],
            "numeric": ["object"],
            "bytes": ["object"],
            "list": ["object"],
            "SailBus": ["object"],
            "FluxFrame": ["object"],
            "ThermalReport": ["object"],
            "Widget": ["object"],
            "WidgetDone": ["object"],
        }
    )


def _mk_morph(
    mid: str,
    mod: str,
    doc: str,
    tmpl: str,
    dom: Dict[str, SlotSpec],
    cod: Dict[str, SlotSpec],
    mutation_kind: str = "pure",
) -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=mod,
        docstring=doc,
        code_template=tmpl,
        dependencies=[mod],
        domain=dom,
        codomain=cod,
        mutation_type=mutation_kind,
    )


# ---------------------------------------------------------------------------
# C1: Recursive prompt-grounded prerequisite bridging with validation
# ---------------------------------------------------------------------------

def test_c1_ground_prerequisite_step_params_recurses_and_validates() -> None:
    """Auto-inserted prerequisite inside a branch gets prompt-grounded and rejects invalid values."""
    bridge = _mk_morph(
        "radiate_load",
        "sail",
        "Radiate thermal load to target temperature in specified mode.",
        "{report} = sail.radiate_load({frame}, target_k={target_k}, mode={mode})",
        {
            "frame": SlotSpec(carrier="FluxFrame", required=True, value_class="data", description="Input frame"),
            "target_k": SlotSpec(
                carrier="float", required=False, default_value=285.0, value_class="literal",
                invariants=[">= 100"], description="Target temperature K",
            ),
            "mode": SlotSpec(
                carrier="str", required=False, default_value="nominal", value_class="enum",
                enum_values=["nominal", "flare", "eclipse"], description="Operating mode",
            ),
        },
        {"report": SlotSpec(carrier="ThermalReport", value_class="data")},
    )

    def _fake_bind(prog: ProgramTerm, cands: Dict[str, List[CandidateMatch]], **kw: Any) -> SchemaBindResult:
        t = prog.terms[0]
        return SchemaBindResult(
            program=prog.model_copy(update={
                "terms": [
                    t.model_copy(update={
                        "params": {
                            "target_k": TermArg(value=292.0, provenance="prompt", value_class="literal"),
                            "mode": TermArg(value="flare", provenance="prompt", value_class="enum"),
                        }
                    })
                ]
            }),
            warnings=[],
        )

    pipe = StrataPipeline([bridge], _base_lattice(), has_llm=True, schema_bind_fn=_fake_bind)
    from categorical_planner import CandidateDerivation
    nested_prereq = DerivationStep(
        intent_term_id="t1",
        morphism=bridge,
        morphism_id=bridge.morphism_id,
        is_coercion=False,
        is_prerequisite=True,
        domain_wiring={"frame": "f1"},
        output_var="_p_1",
        codomain_sig=ObjectSignature(carrier="ThermalReport", module="sail"),
        step_cost=0.1,
    )
    branch = DerivationStep(
        kind="branch",
        intent_term_id="b1",
        morphism=None,
        morphism_id="__branch__",
        is_coercion=False,
        domain_wiring={},
        output_var="out",
        codomain_sig=ObjectSignature(carrier="ThermalReport", module="sail"),
        step_cost=0.0,
        body_steps=(nested_prereq,),
    )
    deriv = CandidateDerivation(steps=(branch,), total_cost=0.1)
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Radiate thermal load at 292.0 K in flare mode",
        terms=[IntentTerm(id="t1", kind="call", intent="radiate", inputs=["f1"], outputs=["out"])],
        return_vars=["out"],
    )
    planner = CategoricalPlanner([bridge], _base_lattice())
    updated, _warns = pipe._ground_prerequisite_step_params(deriv, prog, planner)
    got_p = updated.steps[0].body_steps[0].prereq_params
    assert got_p["target_k"].value == 292.0
    assert got_p["mode"].value == "flare"


def test_c1_ground_prerequisite_step_params_rejects_refinement_violation() -> None:
    """Invalid bound value violating slot invariant is filtered out before lowering."""
    bridge = _mk_morph(
        "radiate_load",
        "sail",
        "Radiate thermal load to target temperature.",
        "{report} = sail.radiate_load({frame}, target_k={target_k})",
        {
            "frame": SlotSpec(carrier="FluxFrame", required=True, value_class="data"),
            "target_k": SlotSpec(
                carrier="float", required=False, default_value=285.0, value_class="literal",
                invariants=[">= 100"], description="Target temperature K",
            ),
        },
        {"report": SlotSpec(carrier="ThermalReport", value_class="data")},
    )

    def _bad_bind(prog: ProgramTerm, cands: Dict[str, List[CandidateMatch]], **kw: Any) -> SchemaBindResult:
        t = prog.terms[0]
        return SchemaBindResult(
            program=prog.model_copy(update={
                "terms": [
                    t.model_copy(update={
                        "params": {"target_k": TermArg(value=12.0, provenance="prompt", value_class="literal")}
                    })
                ]
            }),
            warnings=[],
        )

    pipe = StrataPipeline([bridge], _base_lattice(), has_llm=True, schema_bind_fn=_bad_bind)
    from categorical_planner import CandidateDerivation
    prereq = DerivationStep(
        intent_term_id="t1",
        morphism=bridge,
        morphism_id=bridge.morphism_id,
        is_coercion=False,
        is_prerequisite=True,
        domain_wiring={"frame": "f1"},
        output_var="_p_1",
        codomain_sig=ObjectSignature(carrier="ThermalReport", module="sail"),
        step_cost=0.1,
    )
    deriv = CandidateDerivation(steps=(prereq,), total_cost=0.1)
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Radiate thermal load at 12.0 K",
        terms=[IntentTerm(id="t1", kind="call", intent="radiate", inputs=["f1"], outputs=["out"])],
        return_vars=["out"],
    )
    updated, _ = pipe._ground_prerequisite_step_params(deriv, prog, CategoricalPlanner([bridge], _base_lattice()))
    assert "target_k" not in (updated.steps[0].prereq_params or {})


# ---------------------------------------------------------------------------
# C2: Dead-duplicate elimination & linear destructor dominance
# ---------------------------------------------------------------------------

def test_c2_destructor_dominates_exact_duplicate_call() -> None:
    """When cleanup term has both an exact duplicate pure call and the real destructor, destructor wins."""
    open_m = _mk_morph(
        "OPEN_BUS", "sail", "Open sail bus handle.",
        "{bus} = sail.open_bus()",
        {},
        {"bus": SlotSpec(carrier="SailBus", typestate="sail::open", resource_mode="acquire", value_class="data")},
        mutation_kind="stateful_allocation",
    )
    sample_m = _mk_morph(
        "SAMPLE_FLUX", "sail", "Sample flux sensor on open bus.",
        "{frame} = sail.sample_flux({bus})",
        {"bus": SlotSpec(carrier="SailBus", typestate="sail::open", accepted_states=["open"], resource_mode="borrow", value_class="data")},
        {"frame": SlotSpec(carrier="FluxFrame", value_class="data")},
    )
    seal_m = _mk_morph(
        "SEAL_BUS", "sail", "Seal and release open sail bus handle.",
        "sail.seal_bus({bus})",
        {"bus": SlotSpec(carrier="SailBus", typestate="sail::open", accepted_states=["open"], resource_mode="release", value_class="data")},
        {"status": SlotSpec(carrier="None", value_class="data")},
        mutation_kind="sink",
    )
    planner = CategoricalPlanner([open_m, sample_m, seal_m], _base_lattice())
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="open bus, sample flux, seal bus",
        terms=[
            IntentTerm(id="n1", kind="call", intent="open bus", inputs=[], outputs=["b1"]),
            IntentTerm(id="n2", kind="call", intent="sample flux", inputs=["b1"], outputs=["f1"]),
            IntentTerm(id="n3", kind="call", intent="seal bus", inputs=["b1"], outputs=["done"]),
        ],
        return_vars=["f1"],
    )
    cands = {
        "n1": [CandidateMatch(morphism=open_m, morphism_id="OPEN_BUS", module="sail", score=0.95, match_mode="dense")],
        "n2": [CandidateMatch(morphism=sample_m, morphism_id="SAMPLE_FLUX", module="sail", score=0.95, match_mode="dense")],
        # Duplicate SAMPLE_FLUX has a HIGHER raw score than SEAL_BUS — C2 must still pick SEAL_BUS!
        "n3": [
            CandidateMatch(morphism=sample_m, morphism_id="SAMPLE_FLUX", module="sail", score=0.99, match_mode="dense"),
            CandidateMatch(morphism=seal_m, morphism_id="SEAL_BUS", module="sail", score=0.70, match_mode="dense"),
        ],
    }
    res = planner.derive(prog, cands)
    assert res.ok and res.chosen_derivation is not None, res.reason
    mids = [s.morphism_id for s in res.chosen_derivation.steps]
    assert mids.count("SAMPLE_FLUX") == 1, mids
    assert mids.count("SEAL_BUS") == 1, mids
    assert not any(s.is_prerequisite for s in res.chosen_derivation.steps), mids


# ---------------------------------------------------------------------------
# C3: Prompt-Asset Conservation Law
# ---------------------------------------------------------------------------

def test_c3_planner_and_gate_refuse_dropped_grounded_asset() -> None:
    """Beam search prefers consuming 'input.csv', and post-lowering gate refuses if all plans drop it."""
    make_empty = _mk_morph(
        "MAKE_EMPTY", "core_mod", "Create an empty byte buffer.",
        "{buf} = list(())",
        {},
        {"buf": SlotSpec(carrier="list", value_class="data")},
    )
    read_file_m = _mk_morph(
        "READ_BYTES", "core_mod", "Read bytes from an external file path.",
        "{buf} = core_mod.read_bytes({path})",
        {"path": SlotSpec(carrier="str", required=True, value_class="external_asset", description="Input file path")},
        {"buf": SlotSpec(carrier="bytes", value_class="data")},
        mutation_kind="io",
    )
    planner = CategoricalPlanner([make_empty, read_file_m], _base_lattice())
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="read file 'input.csv'",
        terms=[
            IntentTerm(
                id="n1", kind="call", intent="read input file",
                inputs=[], outputs=["b1"],
                params={"path": TermArg(value="input.csv", provenance="prompt", value_class="external_asset")},
            ),
        ],
        return_vars=["b1"],
    )
    # Give MAKE_EMPTY a higher retrieval score; C3 must still pick READ_BYTES because it consumes 'input.csv'.
    res = planner.derive(prog, {
        "n1": [
            CandidateMatch(morphism=make_empty, morphism_id="MAKE_EMPTY", module="core_mod", score=0.99, match_mode="dense"),
            CandidateMatch(morphism=read_file_m, morphism_id="READ_BYTES", module="core_mod", score=0.75, match_mode="dense"),
        ],
    })
    assert res.ok and res.chosen_derivation is not None, res.reason
    assert res.chosen_derivation.steps[0].morphism_id == "READ_BYTES"

    # Now remove READ_BYTES completely: pipeline must NOT certify CERTIFIED_SMC on MAKE_EMPTY!
    def _gen_empty(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        return json.dumps({
            "terms": [{
                "id": "n1", "kind": "call", "intent": "read input.csv",
                "inputs": [], "outputs": ["b1"],
                "params": {"path": "input.csv"},
            }],
            "return_vars": ["b1"],
        })

    pipe = StrataPipeline(
        [make_empty],
        _base_lattice(),
        has_llm=True,
        generate_fn=_gen_empty,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.95 for _ in docs],
        enable_bidirectional_elaboration=False,
    )
    p_res = pipe.run("read file 'input.csv'", execute=False)
    assert not p_res.ok, f"Should refuse dropped asset, got {p_res.certificate_tier}: {p_res.code}"
    assert p_res.refusal_kind in ("MISSING_EXTERNAL_ASSET", "UNCOMPOSABLE_TYPES"), p_res.error


# ---------------------------------------------------------------------------
# C4: Monotonic Escalation J1 -> Closed-Universe J2
# ---------------------------------------------------------------------------

def test_c4_multistep_incomplete_entailment_escalates_to_closed_j2() -> None:
    """Multi-step in-universe pipeline rejected by Layer 3.5 escalates to closed-universe J2 (BOUNDARY_VERIFIED)."""
    op1 = _mk_morph(
        "INIT_WIDGET", "ui_mod", "Initialize a widget.",
        "{w} = ui_mod.init_widget()",
        {},
        {"w": SlotSpec(carrier="Widget", value_class="data")},
    )
    op2 = _mk_morph(
        "FINISH_WIDGET", "ui_mod", "Finalize a widget.",
        "{out} = ui_mod.finish_widget({w})",
        {"w": SlotSpec(carrier="Widget", required=True, value_class="data")},
        {"out": SlotSpec(carrier="WidgetDone", value_class="data")},
    )
    j2_called: List[str] = []

    def _gen(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        if "closed module universe" in (sys_msg or ""):
            j2_called.append(user_msg)
            return "```python\nimport ui_mod\nw = ui_mod.init_widget()\nout = ui_mod.finish_widget(w)\n```"
        return json.dumps({
            "terms": [
                {"id": "n1", "kind": "call", "intent": "init widget", "inputs": [], "outputs": ["w1"], "params": {}},
                {"id": "n2", "kind": "call", "intent": "finish widget", "inputs": ["w1"], "outputs": ["out1"], "params": {}},
            ],
            "return_vars": ["out1"],
        })

    pipe = StrataPipeline(
        [op1, op2],
        _base_lattice(),
        has_llm=True,
        generate_fn=_gen,
        embed_fn=lambda texts: [[1.0, 0.0] if "init" in t.lower() else [0.0, 1.0] for t in texts],
        rerank_fn=lambda q, docs: [0.65 for _ in docs],
        entailment_verify_fn=lambda p, o: (False, "Dropped trailing display flip step"),
        enable_bidirectional_elaboration=True,
    )
    res = pipe.run("Initialize widget, finalize it, and flip display", execute=False)
    assert res.ok, res.error
    assert res.certificate_tier == "BOUNDARY_VERIFIED"
    assert j2_called


def test_c4_single_op_ood_and_under_specified_never_escalate_to_j2() -> None:
    """Single-op OOD entailment failures and vague UNDER_SPECIFIED tasks must NEVER escalate to J2."""
    op = _mk_morph(
        "ORDER_ITEM", "shop", "Order a grocery item with required quantity.",
        "{r} = shop.order_item(item={item}, quantity={quantity})",
        {
            "item": SlotSpec(carrier="str", required=True, value_class="literal"),
            "quantity": SlotSpec(carrier="int", required=True, value_class="literal"),
        },
        {"r": SlotSpec(carrier="str", value_class="data")},
    )
    j2_called: List[bool] = []

    def _gen(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        if "closed module universe" in (sys_msg or ""):
            j2_called.append(True)
            return "```python\nimport shop\nr = shop.order_item(item='milk', quantity=1)\n```"
        return json.dumps({
            "terms": [{"id": "n1", "kind": "call", "intent": "order item", "inputs": [], "outputs": ["r1"], "params": {"item": "milk"}}],
            "return_vars": ["r1"],
        })

    pipe_ood = StrataPipeline(
        [op],
        _base_lattice(),
        has_llm=True,
        generate_fn=_gen,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.62 for _ in docs],
        entailment_verify_fn=lambda p, o, operation_only=False: (False, "Irrelevant weather query"),
        enable_bidirectional_elaboration=True,
    )
    r_ood = pipe_ood.run("What is the weather in Cairo?", execute=False)
    assert not r_ood.ok and r_ood.refusal_kind == "OUT_OF_UNIVERSE"
    assert not j2_called

    pipe_vague = StrataPipeline(
        [op],
        _base_lattice(),
        has_llm=True,
        generate_fn=_gen,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.62 for _ in docs],
        entailment_verify_fn=lambda p, o, operation_only=False: (True, ""),
        enable_bidirectional_elaboration=True,
    )
    r_vague = pipe_vague.run("Order milk from the store", execute=False)
    assert not r_vague.ok and r_vague.refusal_kind == "UNDER_SPECIFIED"
    assert not j2_called


def test_c4_multistep_j2_preserves_j1_failure_when_j2_uses_ood_symbol() -> None:
    """If closed-universe J2 violates boundary checks (e.g. out-of-universe API), original J1 refusal stands."""
    op1 = _mk_morph("INIT_W", "ui_mod", "Init widget.", "{w} = ui_mod.init_w()", {}, {"w": SlotSpec(carrier="Widget", value_class="data")})
    op2 = _mk_morph("FIN_W", "ui_mod", "Finish widget.", "{out} = ui_mod.fin_w({w})", {"w": SlotSpec(carrier="Widget", required=True, value_class="data")}, {"out": SlotSpec(carrier="WidgetDone", value_class="data")})

    def _gen_bad_j2(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        if "closed module universe" in (sys_msg or ""):
            return "```python\nimport ui_mod\nx = ui_mod.hallucinated_nonexistent_fn()\n```"
        return json.dumps({
            "terms": [
                {"id": "n1", "kind": "call", "intent": "init", "inputs": [], "outputs": ["w1"], "params": {}},
                {"id": "n2", "kind": "call", "intent": "finish", "inputs": ["w1"], "outputs": ["out1"], "params": {}},
            ],
            "return_vars": ["out1"],
        })

    pipe = StrataPipeline(
        [op1, op2],
        _base_lattice(),
        has_llm=True,
        generate_fn=_gen_bad_j2,
        embed_fn=lambda texts: [[1.0, 1.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.65 for _ in docs],
        entailment_verify_fn=lambda p, o: (False, "Missing trailing step"),
        enable_bidirectional_elaboration=True,
    )
    res = pipe.run("Init widget, finish widget, and do extra step", execute=False)
    assert not res.ok
    assert res.refusal_kind == "ENTAILMENT_MISMATCH"
