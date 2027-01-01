"""Phase 1 micro-tests: Core formal type system, Boyland fractional permissions,
refusal preservation, fail-closed entailment, required_modules scoping, and
honest schema_closed provenance."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from categorical_planner import CategoricalPlanner, DerivationStep
from coercion_graph import (
    CoercionSubcategory,
    ObjectSignature,
    signatures_unify,
)
from derivation_lowerer import lower_and_emit
from frontends.neural_frontend import SchemaGroundedBinder
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch
from schema import MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from type_system import (
    REFINEMENT_SAT,
    REFINEMENT_UNDECIDED,
    REFINEMENT_UNSAT,
    CarrierLattice,
    PropertyAlgebra,
    PropertyLawSpec,
    RefinementAlgebra,
    ShapeAlgebra,
    UnificationEnv,
)


def _slot(
    carrier: str,
    *,
    typestate: str = "any",
    resource_mode: str = "value",
    value_class: str = "data",
    required: bool = True,
    default_value: Any = None,
    enum_values: Optional[List[Any]] = None,
    invariants: Optional[List[str]] = None,
    qualifier_tags: Optional[List[str]] = None,
    unit: Optional[str] = None,
    properties: Optional[Dict[str, Any]] = None,
    property_polymorphic: bool = False,
    description: str = "",
) -> SlotSpec:
    kw: Dict[str, Any] = {
        "carrier": carrier,
        "typestate": typestate,
        "resource_mode": resource_mode,
        "value_class": value_class,
        "required": required,
        "properties": properties or {},
        "property_polymorphic": property_polymorphic,
        "invariants": invariants or [],
        "qualifier_tags": qualifier_tags or [],
        "description": description,
    }
    if default_value is not None:
        kw["default_value"] = default_value
    if enum_values is not None:
        kw["enum_values"] = enum_values
    if unit is not None:
        kw["unit"] = unit
    return SlotSpec(**kw)


def _morph(
    mid: str,
    tmpl: str,
    dom: Dict[str, SlotSpec],
    cod: Dict[str, SlotSpec],
    *,
    mod: str = "perm_mod",
    prim_dom: Optional[str] = None,
    prim_cod: Optional[str] = None,
    mutation_type: str = "pure",
) -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=mod,
        docstring=f"Synthetic op {mid}",
        code_template=tmpl,
        dependencies=[],
        domain=dom,
        codomain=cod,
        primary_domain_slot=prim_dom,
        primary_codomain_slot=prim_cod,
        effects=[],
        mutation_type=mutation_type,
    )


def _build_borrow_universe() -> tuple[List[MorphismSpec], CarrierLattice]:
    morphs = [
        _morph(
            "ACQ_HANDLE",
            "{h} = acquire_handle()",
            {},
            {"h": _slot("Handle", typestate="open", resource_mode="acquire")},
            prim_cod="h",
        ),
        _morph(
            "READ_HANDLE",
            "{r} = read_handle({h})",
            {"h": _slot("Handle", typestate="open", resource_mode="borrow")},
            {"r": _slot("int", value_class="data")},
            prim_dom="h",
            prim_cod="r",
        ),
        _morph(
            "DUAL_READ",
            "{r} = dual_read({a}, {b})",
            {
                "a": _slot("Handle", typestate="open", resource_mode="borrow"),
                "b": _slot("Handle", typestate="open", resource_mode="borrow"),
            },
            {"r": _slot("int", value_class="data")},
            prim_cod="r",
        ),
        _morph(
            "MUT_HANDLE",
            "mut_handle({h})",
            {"h": _slot("Handle", typestate="open", resource_mode="borrow_mut")},
            {},
            prim_dom="h",
            mutation_type="in_place",
        ),
        _morph(
            "READ_AND_MUT",
            "read_and_mut({a}, {b})",
            {
                "a": _slot("Handle", typestate="open", resource_mode="borrow"),
                "b": _slot("Handle", typestate="open", resource_mode="borrow_mut"),
            },
            {},
            mutation_type="in_place",
        ),
        _morph(
            "OPEN_CHILD",
            "{c} = open_child({h})",
            {"h": _slot("Handle", typestate="open", resource_mode="borrow")},
            {"c": _slot("Child", typestate="open", resource_mode="acquire")},
            prim_dom="h",
            prim_cod="c",
        ),
        _morph(
            "CLOSE_CHILD",
            "close_child({c})",
            {"c": _slot("Child", typestate="open", resource_mode="release")},
            {},
            prim_dom="c",
        ),
        _morph(
            "CLOSE_HANDLE",
            "close_handle({h})",
            {"h": _slot("Handle", typestate="open", resource_mode="release")},
            {},
            prim_dom="h",
        ),
    ]
    lattice = CarrierLattice(
        type_parents={"Handle": ["object"], "Child": ["object"]},
        state_parents={"open": ["any"], "closed": ["any"]},
    )
    return morphs, lattice


def _cands(morph_map: Dict[str, MorphismSpec], pairs: Dict[str, str]) -> Dict[str, List[CandidateMatch]]:
    return {
        tid: [
            CandidateMatch(
                morphism=morph_map[mid],
                morphism_id=mid,
                module=morph_map[mid].module_name,
                score=0.95,
                match_mode="exact",
            )
        ]
        for tid, mid in pairs.items()
    }


def test_borrow_mut_preserved_and_fractional_permissions() -> None:
    morphs, lattice = _build_borrow_universe()
    mmap = {m.morphism_id: m for m in morphs}

    # 1. ObjectSignature preserves borrow_mut
    sig_mut = ObjectSignature.from_slot(_slot("Handle", resource_mode="borrow_mut"), "perm_mod")
    assert sig_mut.resource_mode == "borrow_mut"

    planner = CategoricalPlanner(coercion_graph=CoercionSubcategory(edges=[], lattice=lattice), lattice=lattice, morphisms=morphs)

    # 2. Two concurrent shared borrows on the same handle succeed
    p_shared = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="dual read",
        terms=[
            IntentTerm(id="t1", kind="call", intent="acq", outputs=["h"]),
            IntentTerm(id="t2", kind="call", intent="dual_read", inputs=["h", "h"], outputs=["r"]),
            IntentTerm(id="t3", kind="call", intent="close", inputs=["h"]),
        ],
    )
    r_shared = planner.derive(p_shared, _cands(mmap, {"t1": "ACQ_HANDLE", "t2": "DUAL_READ", "t3": "CLOSE_HANDLE"}))
    assert r_shared.ok, f"Expected concurrent shared borrows to pass, got {r_shared.refusal_kind}: {r_shared.reason}"

    # 3. Same-step borrow + borrow_mut on same owner is refused
    p_conflict = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="read and mut",
        terms=[
            IntentTerm(id="t1", kind="call", intent="acq", outputs=["h"]),
            IntentTerm(id="t2", kind="call", intent="read_and_mut", inputs=["h", "h"]),
            IntentTerm(id="t3", kind="call", intent="close", inputs=["h"]),
        ],
    )
    r_conflict = planner.derive(p_conflict, _cands(mmap, {"t1": "ACQ_HANDLE", "t2": "READ_AND_MUT", "t3": "CLOSE_HANDLE"}))
    assert not r_conflict.ok
    assert "aliasing_exclusive_borrow_conflict" in (r_conflict.reason or "")

    # 4. Active acquired child borrow lowers owner permission < 1 and blocks borrow_mut
    p_blocked_mut = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="child blocks mut",
        terms=[
            IntentTerm(id="t1", kind="call", intent="acq", outputs=["h"]),
            IntentTerm(id="t2", kind="call", intent="open_child", inputs=["h"], outputs=["c"]),
            IntentTerm(id="t3", kind="call", intent="mut", inputs=["h"]),
            IntentTerm(id="t4", kind="call", intent="close_child", inputs=["c"]),
            IntentTerm(id="t5", kind="call", intent="close", inputs=["h"]),
        ],
    )
    r_blocked_mut = planner.derive(
        p_blocked_mut,
        _cands(mmap, {"t1": "ACQ_HANDLE", "t2": "OPEN_CHILD", "t3": "MUT_HANDLE", "t4": "CLOSE_CHILD", "t5": "CLOSE_HANDLE"}),
    )
    assert not r_blocked_mut.ok
    assert "exclusive_borrow_blocked_by_shared_ref" in (r_blocked_mut.reason or "")

    # 5. Premature owner release while child borrow is active (q < 1) is refused
    p_premature_rel = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="premature release",
        terms=[
            IntentTerm(id="t1", kind="call", intent="acq", outputs=["h"]),
            IntentTerm(id="t2", kind="call", intent="open_child", inputs=["h"], outputs=["c"]),
            IntentTerm(id="t3", kind="call", intent="close", inputs=["h"]),
            IntentTerm(id="t4", kind="call", intent="close_child", inputs=["c"]),
        ],
    )
    r_premature = planner.derive(
        p_premature_rel,
        _cands(mmap, {"t1": "ACQ_HANDLE", "t2": "OPEN_CHILD", "t3": "CLOSE_HANDLE", "t4": "CLOSE_CHILD"}),
    )
    assert not r_premature.ok
    assert "release_blocked_by_active_borrow" in (r_premature.reason or "")

    # 6. Once child borrow is released, q rejoins to 1 and BOTH borrow_mut and owner release succeed
    p_rejoined = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="rejoined mut and close",
        terms=[
            IntentTerm(id="t1", kind="call", intent="acq", outputs=["h"]),
            IntentTerm(id="t2", kind="call", intent="open_child", inputs=["h"], outputs=["c"]),
            IntentTerm(id="t3", kind="call", intent="close_child", inputs=["c"]),
            IntentTerm(id="t4", kind="call", intent="mut", inputs=["h"]),
            IntentTerm(id="t5", kind="call", intent="close", inputs=["h"]),
        ],
    )
    r_rejoined = planner.derive(
        p_rejoined,
        _cands(mmap, {"t1": "ACQ_HANDLE", "t2": "OPEN_CHILD", "t3": "CLOSE_CHILD", "t4": "MUT_HANDLE", "t5": "CLOSE_HANDLE"}),
    )
    assert r_rejoined.ok, f"Expected rejoined borrow_mut + release to pass, got {r_rejoined.refusal_kind}: {r_rejoined.reason}"

    # 7. Returning an escaping borrowed child in slm_compiled mode explicitly records parent in transferred_resources
    m_view = _morph(
        "BORROW_VIEW",
        "{v} = borrow_view({h})",
        {"h": _slot("Handle", typestate="open", resource_mode="borrow")},
        {"v": _slot("View", typestate="open", resource_mode="borrow")},
        prim_dom="h",
        prim_cod="v",
    )
    mmap_v = dict(mmap)
    mmap_v["BORROW_VIEW"] = m_view
    planner_v = CategoricalPlanner(
        coercion_graph=CoercionSubcategory(edges=[], lattice=lattice),
        lattice=lattice,
        morphisms=list(mmap_v.values()),
    )
    p_escape = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="acquire handle and return borrowed view",
        terms=[
            IntentTerm(id="t1", kind="call", intent="acq", outputs=["h"]),
            IntentTerm(id="t2", kind="call", intent="view", inputs=["h"], outputs=["v"]),
        ],
        deliverable="v",
    )
    r_escape = planner_v._plan_block(
        p_escape.terms,
        p_escape.source_mode,
        _cands(mmap_v, {"t1": "ACQ_HANDLE", "t2": "BORROW_VIEW"}),
        {},
        "v",
        {},
        (),
        (),
        allow_deliverable_open=True,
        require_all_closed=True,
        return_vars=("v",),
        is_function_body=True,
    )
    assert r_escape.ok and r_escape.chosen_derivation is not None
    assert "h" in r_escape.chosen_derivation.transferred_resources


def test_signatures_unify_orthogonal_axes_on_typevar_and_dynamic() -> None:
    lattice = CarrierLattice(
        type_parents={"float": ["object"], "int": ["float"]},
        state_parents={"fitted": ["any"], "unfitted": ["any"]},
    )

    # TypeVar producer must still satisfy orthogonal axes (typestate, qualifier, unit, invariants)
    prod_tvar = ObjectSignature(carrier="T", is_type_var=True, typestate="unfitted", qualifier_tags=(), unit="m")
    assert not signatures_unify(prod_tvar, ObjectSignature(carrier="float", typestate="fitted"), lattice)
    assert not signatures_unify(prod_tvar, ObjectSignature(carrier="float", qualifier_tags=("normalized",)), lattice)
    assert not signatures_unify(prod_tvar, ObjectSignature(carrier="float", unit="s"), lattice)
    assert not signatures_unify(prod_tvar, ObjectSignature(carrier="float", invariants=("gt:0",)), lattice)

    # Dynamic producer must still satisfy qualifier_tags, unit, and invariants
    prod_dyn = ObjectSignature(carrier="any", is_dynamic=True, qualifier_tags=(), unit="m", invariants=())
    assert not signatures_unify(prod_dyn, ObjectSignature(carrier="float", qualifier_tags=("trusted",)), lattice)
    assert not signatures_unify(prod_dyn, ObjectSignature(carrier="float", unit="s"), lattice)
    assert not signatures_unify(prod_dyn, ObjectSignature(carrier="float", invariants=("gt:0",)), lattice)


def test_type_system_soundness_laws() -> None:
    lattice = CarrierLattice(type_parents={"int": ["float"], "float": ["object"], "str": ["object"]})

    # 1. Callable ellipsis subtyping: Callable[..., int] is NOT <: Callable[[int, str], int]
    assert not lattice.is_subtype("Callable[..., int]", "Callable[[int, str], int]")
    assert lattice.is_subtype("Callable[[int, str], int]", "Callable[..., int]")
    assert lattice.is_subtype("Callable[[int, str], int]", "Callable[..., float]")
    assert not lattice.is_subtype("Callable[[int, str], str]", "Callable[..., int]")

    # 2. Strict superset_of rejects absent producer property when consumer requires columns
    sup_law = PropertyLawSpec(law="superset_of")
    assert not PropertyAlgebra.unify_property("cols", None, ["x"], sup_law, UnificationEnv(), strict=True)
    assert PropertyAlgebra.unify_property("cols", None, ["x"], sup_law, UnificationEnv(), strict=False)
    assert PropertyAlgebra.unify_property("cols", ["x", "y"], ["x"], sup_law, UnificationEnv(), strict=True)

    # 3. Kleene 3-valued logic on evaluate_relational_invariants
    st_u, _ = RefinementAlgebra.evaluate_relational_invariants(
        {"lo": ["lt:@hi"]},
        {"lo": 5},  # hi is unbound -> UNDECIDED, never SAT
    )
    assert st_u == REFINEMENT_UNDECIDED
    st_nonnum, _ = RefinementAlgebra.evaluate_relational_invariants(
        {"lo": ["lt:@hi"]},
        {"lo": 5, "hi": "unknown"},
    )
    assert st_nonnum == REFINEMENT_UNDECIDED
    st_bad, _ = RefinementAlgebra.evaluate_relational_invariants(
        {"lo": ["lt:@hi"]},
        {"lo": 10, "hi": 5},
    )
    assert st_bad == REFINEMENT_UNSAT
    st_ok, _ = RefinementAlgebra.evaluate_relational_invariants(
        {"lo": ["lt:@hi"]},
        {"lo": 2, "hi": 5},
    )
    assert st_ok == REFINEMENT_SAT

    # 4. ShapeAlgebra symbolic equivalence classes (M == M enforces A == B)
    s_mm = ShapeAlgebra.parse("Shape[M, M]")
    s_ab = ShapeAlgebra.parse("Shape[A, B]")
    assert s_mm is not None and s_ab is not None
    sym_eq: Dict[str, str] = {}
    ok1, env1 = ShapeAlgebra.unify(s_mm, s_ab, env={}, sym_eq=sym_eq)
    assert ok1
    # Binding A=3, B=4 must now FAIL because A and B are equivalent
    ok_bad, _, _ = PropertyAlgebra.propagate_shape_operation(
        "unify", ["Shape[A, B]", "Shape[3, 4]"], env=env1, sym_eq=dict(sym_eq)
    )
    assert not ok_bad
    ok_good, _, env2 = PropertyAlgebra.propagate_shape_operation(
        "unify", ["Shape[A, B]", "Shape[3, 3]"], env=env1, sym_eq=dict(sym_eq)
    )
    assert ok_good and env2["A"] == 3 and env2["B"] == 3

    # Exercise broadcast, contract, validate_axis via PropertyAlgebra
    ok_bc, fmt_bc, _ = PropertyAlgebra.propagate_shape_operation("broadcast", ["Shape[2, 1, 4]", "Shape[3, 4]"])
    assert ok_bc and fmt_bc == "Shape[2, 3, 4]"
    ok_ct, fmt_ct, _ = PropertyAlgebra.propagate_shape_operation("contract", ["Shape[2, 5]", "Shape[5, 7]"])
    assert ok_ct and fmt_ct == "Shape[2, 7]"
    ok_ax, _, _ = PropertyAlgebra.propagate_shape_operation("validate_axis", ["Shape[2, 3, 4]"], axis=-1)
    assert ok_ax
    bad_ax, _, _ = PropertyAlgebra.propagate_shape_operation("validate_axis", ["Shape[2, 3, 4]"], axis=3)
    assert not bad_ax

    # 5. Var-to-var bound propagation in CarrierLattice
    lo_b: Dict[str, Any] = {}
    hi_b: Dict[str, Any] = {}
    from type_system import parse_carrier
    assert lattice._bind_var_lower("T1", parse_carrier("int"), lo_b, hi_b)
    assert lattice._bind_var_upper("T2", parse_carrier("str"), lo_b, hi_b)
    # T1 <: T2 must conflict because int is NOT <: str
    assert not lattice._bind_var_upper("T1", parse_carrier("T2"), lo_b, hi_b)


def test_entailment_fails_closed_and_j1_safety_refusals_preserved() -> None:
    m_op = _morph(
        "ALPHA_OP",
        "{out} = alpha_op({x})",
        {"x": _slot("float", invariants=["gt:0"])},
        {"out": _slot("float")},
        mod="alpha_mod",
        prim_dom="x",
        prim_cod="out",
    )
    m_other = _morph(
        "BETA_OP",
        "{out} = beta_op({x})",
        {"x": _slot("float")},
        {"out": _slot("float")},
        mod="beta_mod",
        prim_dom="x",
        prim_cod="out",
    )
    dummy_step = DerivationStep(
        intent_term_id="t1",
        morphism=m_op,
        morphism_id="ALPHA_OP",
        is_coercion=False,
        domain_wiring={"x": "x"},
        output_var="out",
        codomain_sig=ObjectSignature(carrier="float", module="alpha_mod"),
        step_cost=0.0,
    )

    def _raising_entail(_p: str, _s: str):
        raise RuntimeError("verifier crashed")

    stub_emb = lambda texts, **_kw: [[1.0, 0.0] for _ in texts]
    pipe_exc = StrataPipeline.from_modules(
        [{"module": "alpha_mod", "morphisms": [m_op.model_dump()]}],
        embed_fn=stub_emb,
        entailment_verify_fn=_raising_entail,
    )
    ok_exc, reason_exc = pipe_exc._verify_semantic_entailment("run alpha", [dummy_step], term_by_id={})
    assert ok_exc is False
    assert "verifier failed" in reason_exc.lower()

    # Malformed non-boolean JSON from LLM entailment must fail closed
    pipe_bad = StrataPipeline.from_modules(
        [{"module": "alpha_mod", "morphisms": [m_op.model_dump()]}],
        has_llm=True,
        embed_fn=stub_emb,
        generate_fn=lambda _u, _sch=None, _s="": '{"note": "looks fine"}',
    )
    ok_bad, reason_bad = pipe_bad._verify_semantic_entailment("run alpha", [dummy_step], term_by_id={})
    assert ok_bad is False
    assert "malformed" in reason_bad.lower()

    # Explicit required_modules must NOT silently widen to unloaded/other module when term has no conflicting module_hint
    decomp_resp = json.dumps(
        {
            "required_modules": ["alpha_mod"],
            "terms": [
                {"id": "t1", "kind": "call", "intent": "run alpha op", "outputs": ["r1"]},
                {"id": "t2", "kind": "call", "intent": "run beta op", "inputs": ["r1"], "outputs": ["r2"]},
            ],
        }
    )
    seen_beta_hits: List[str] = []

    def _sep_emb(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            out.append([0.0, 1.0] if "beta" in tl else [1.0, 0.0])
        return out

    pipe_scope = StrataPipeline.from_modules(
        [
            {"module": "alpha_mod", "morphisms": [m_op.model_dump()]},
            {"module": "beta_mod", "morphisms": [m_other.model_dump()]},
        ],
        embed_fn=_sep_emb,
        generate_fn=lambda _u, _sch=None, _s="": decomp_resp,
    )
    res_scope = pipe_scope.run("run alpha op then run beta op", execute=False)
    assert not res_scope.ok
    assert all("beta_op" not in (res_scope.code or "").lower() for _ in [0])
    assert not seen_beta_hits


def test_honest_schema_closed_provenance() -> None:
    # external_asset must reject schema_closed provenance
    with pytest.raises(ValidationError):
        TermArg(value="x.csv", provenance="schema_closed", value_class="external_asset")

    m_op = _morph(
        "MODE_OP",
        "{res} = mode_op(mode={mode}, flag={flag})",
        {
            "mode": _slot("str", value_class="enum", required=True, enum_values=["FAST", "FULL"]),
            "flag": _slot("bool", value_class="literal", required=True),
        },
        {"res": _slot("int", value_class="data")},
        mod="mode_mod",
        prim_cod="res",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="run mode operation now",  # neither 'FAST'/'FULL' nor boolean keyword appears literally
        terms=[IntentTerm(id="t1", kind="call", intent="run mode op", outputs=["r1"])],
    )
    cands = {"t1": [CandidateMatch(morphism=m_op, morphism_id="MODE_OP", module="mode_mod", score=0.95, match_mode="dense")]}

    def _gen(_u: str, _sch=None, _s="") -> str:
        return json.dumps({"t1": {"mode": "FAST", "flag": True}})

    binder = SchemaGroundedBinder(_gen, grounding_mode="schema_aware")
    res = binder.bind(prog, cands)
    params = res.program.terms[0].params
    # Bare ungrounded enum/bool absent from the prompt must NOT bypass grounding
    assert "mode" not in params
    assert "flag" not in params

    # Explicit TermArg with honest schema_closed provenance preserves SCHEMA_CLOSED during lowering
    prog_closed = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="run mode operation now",
        terms=[
            IntentTerm(
                id="t1",
                kind="call",
                intent="run mode op",
                outputs=["r1"],
                params={
                    "mode": TermArg(value="FAST", provenance="schema_closed", value_class="enum"),
                    "flag": TermArg(value=True, provenance="schema_closed", value_class="literal"),
                },
            )
        ],
    )
    lattice = CarrierLattice()
    planner = CategoricalPlanner(coercion_graph=CoercionSubcategory(edges=[], lattice=lattice), lattice=lattice, morphisms=[m_op])
    dres = planner.derive(prog_closed, cands)
    assert dres.ok and dres.chosen_derivation is not None
    lres = lower_and_emit(dres.chosen_derivation, prog_closed)
    assert lres.ok
    st = lres.steps[0]
    assert st.param_provenance["mode"] == "SCHEMA_CLOSED"
    assert st.param_provenance["flag"] == "SCHEMA_CLOSED"
