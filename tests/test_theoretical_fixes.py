"""Deterministic regression tests for domain-agnostic theoretical fixes (Steps 1-7)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from benchmarks.external_ds1000 import (
    extract_ds1000_formal_setup_witness,
    extract_ds1000_initial_context,
)
from categorical_planner import CategoricalPlanner, DerivationStep
from coercion_graph import CarrierLattice, CoercionSubcategory, ObjectSignature, signatures_unify
from frontends.neural_frontend import SchemaGroundedBinder, _is_grounded_in_prompt
from gevr_sandbox import GEVRSandbox
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch
from schema import MorphismSpec, SlotSpec, validate_enum_slot_value
from strata_pipeline import StrataPipeline, _find_minimal_pair_modifier_contrasts

ROOT_DIR = Path(__file__).resolve().parent.parent


def _bow_embed(texts, *, mode="document"):
    """Deterministic unit-norm hashed bag-of-words embedder for fast offline retrieval tests."""
    out = []
    for txt in texts:
        vec = [0.0] * 128
        for w in "".join(c.lower() if c.isalnum() else " " for c in str(txt)).split():
            h = int(hashlib.md5(w.encode()).hexdigest(), 16) % 128
            vec[h] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


def test_compact_micro_catalog_visibility_and_full_universe_exclusion(compiled_universe):
    pipe_full = StrataPipeline.from_compiled_universe(compiled_universe)
    assert pipe_full._format_compact_catalog_signatures(16) == []

    aeth = json.loads((ROOT_DIR / "benchmarks" / "fixtures" / "aetheris" / "aetheris.json").read_text(encoding="utf-8"))
    pipe_aeth = StrataPipeline.from_modules([aeth])
    hdrs = pipe_aeth._format_compact_catalog_signatures(16)
    assert len(hdrs) == len(aeth["morphisms"])
    assert all(h.startswith("- AETHERIS_") and "(" in h and ")" in h for h in hdrs)
    assert all("ModulatorBank" not in h for h in hdrs)


def test_stage2_multiset_conservation_normalized_spans_and_unit_suffixes():
    m_phys = MorphismSpec(
        morphism_id="physics.travel_time",
        module_name="physics",
        docstring="Compute travel time over distance.",
        code_template="{res} = travel({distance_in_light_years}, {speed_of_light})",
        domain={
            "distance_in_light_years": SlotSpec(carrier="float", value_class="literal", required=True),
            "speed_of_light": SlotSpec(
                carrier="float",
                value_class="literal",
                required=False,
                default_value=299792458.0,
            ),
        },
        codomain={"res": SlotSpec(carrier="float", value_class="data", required=True)},
    )
    prog_phys = ProgramTerm(
        raw_prompt="How long does light take to travel 4 light years?",
        source_mode="slm_compiled",
        terms=[IntentTerm(id="n1", kind="call", intent="compute travel time", params={})],
    )
    binder_phys = SchemaGroundedBinder(
        lambda u, s, sp: json.dumps({"n1": {"distance_in_light_years": 4, "speed_of_light": 4}})
    )
    res_phys = binder_phys.bind(prog_phys, {"n1": [m_phys]})
    p_n1 = res_phys.program.terms[0].params
    assert p_n1["distance_in_light_years"].value == 4
    assert "speed_of_light" not in p_n1

    # Two independent occurrences in the prompt support binding both slots.
    prog_grid = ProgramTerm(
        raw_prompt="Build a 10 by 10 grid.",
        source_mode="slm_compiled",
        terms=[IntentTerm(id="n1", kind="call", intent="grid", params={})],
    )
    m_grid = MorphismSpec(
        morphism_id="grid.make",
        module_name="grid",
        docstring="Build grid",
        code_template="{res} = grid({rows}, {cols})",
        domain={
            "rows": SlotSpec(carrier="int", value_class="literal", required=True),
            "cols": SlotSpec(carrier="int", value_class="literal", required=False, default_value=1),
        },
        codomain={"res": SlotSpec(carrier="any", value_class="data", required=True)},
    )
    binder_grid = SchemaGroundedBinder(lambda u, s, sp: json.dumps({"n1": {"rows": 10, "cols": 10}}))
    res_grid = binder_grid.bind(prog_grid, {"n1": [m_grid]})
    assert res_grid.program.terms[0].params["cols"].value == 10

    assert _is_grounded_in_prompt("pasta carbonara", "Find recipe for pasta carbonara!", allow_normalized_span=True)
    assert _is_grounded_in_prompt(["9♠", "J♠", "10♠"], "Hand 9♠, J♠, 10♠ wins", allow_normalized_span=True)
    assert not _is_grounded_in_prompt("target", "encode the target column", require_syntactic_identifier=True)

    aeth = json.loads((ROOT_DIR / "benchmarks" / "fixtures" / "aetheris" / "aetheris.json").read_text(encoding="utf-8"))
    m_sweep = [MorphismSpec(**m) for m in aeth["morphisms"] if m["morphism_id"] == "AETHERIS_SWEEP_FRINGE_INTERFEROGRAM"][0]
    prog_aeth = ProgramTerm(
        raw_prompt="sweep fringe interferogram over 65.0 pm with 1024 frames",
        source_mode="slm_compiled",
        terms=[
            IntentTerm(
                id="n4",
                kind="call",
                intent="sweep fringe",
                params={"span": TermArg(value="65.0 pm", provenance="prompt", value_class="literal")},
            )
        ],
    )
    binder_aeth = SchemaGroundedBinder(lambda u, s, sp: json.dumps({"n4": {"span_pm": None, "frames": 1024}}))
    res_aeth = binder_aeth.bind(prog_aeth, {"n4": [m_sweep]})
    assert res_aeth.program.terms[0].params["span_pm"].value == 65.0


def test_dynamic_subcapability_and_mixed_domain_scoping(compiled_universe):
    pipe_full = StrataPipeline.from_compiled_universe(compiled_universe)
    prog_aes = ProgramTerm(
        raw_prompt="encrypt payload with AES-GCM",
        source_mode="slm_compiled",
        required_modules=["aes"],
        terms=[IntentTerm(id="n1", kind="call", intent="encrypt aes", params={})],
    )
    unavail, allowed, _, _ = pipe_full._resolve_module_constraints(prog_aes)
    assert unavail is None
    assert allowed is not None and "cryptography" in allowed

    mods = {
        m["module"]: m
        for m in (
            json.loads(fp.read_text(encoding="utf-8"))
            for fp in sorted((ROOT_DIR / "modules").glob("*.json"))
        )
    }
    pipe_pillow_only = StrataPipeline.from_modules([mods["python_core"], mods["pillow"]])
    unavail_cv2, _, _, _ = pipe_pillow_only._resolve_module_constraints(
        ProgramTerm(
            raw_prompt="using cv2 blur image",
            source_mode="slm_compiled",
            required_modules=["cv2"],
            terms=[IntentTerm(id="n1", kind="call", intent="blur", params={})],
        )
    )
    assert unavail_cv2 is not None and "cv2" in unavail_cv2

    pipe_mixed = StrataPipeline.from_modules(
        [mods["python_core"], mods["numpy"], mods["pandas"], mods["sqlite3"]],
        has_llm=True,
        embed_fn=_bow_embed,
        generate_fn=lambda u, s, sp: (
            json.dumps({"entailed": True, "mismatch_reason": None})
            if "entail" in sp.lower()
            else json.dumps({
                "required_modules": ["sqlite3"],
                "assets": {"db_file": "out.db"},
                "terms": [
                    {
                        "id": "n1",
                        "kind": "call",
                        "intent": "generate linspace numerical grid array",
                        "inputs": [],
                        "outputs": ["arr"],
                        "params": {"start": 0.0, "stop": 10.0, "num": 5},
                    },
                    {
                        "id": "n2",
                        "kind": "call",
                        "intent": "Opens a connection to the SQLite database file on disk.",
                        "inputs": [],
                        "outputs": ["conn"],
                        "params": {"database": "$db_file"},
                    },
                ],
                "deliverable": "conn",
            })
        ),
    )
    res_mx = pipe_mixed.run("generate numerical grid array and connect to sqlite out.db", execute=False)
    assert any("mixed-domain" in w for w in res_mx.warnings)


def test_carrier_preserving_enum_and_manifest_typing_hygiene(compiled_universe):
    mods = {
        m["module"]: m
        for m in (
            json.loads(fp.read_text(encoding="utf-8"))
            for fp in sorted((ROOT_DIR / "modules").glob("*.json"))
        )
    }
    pd_median = [m for m in mods["pandas"]["morphisms"] if m["morphism_id"] == "PD_MEDIAN"][0]
    ok_ax, val_ax = validate_enum_slot_value("0", SlotSpec(**pd_median["domain"]["axis"]))
    assert ok_ax and val_ax == 0 and isinstance(val_ax, int)
    ok_no, val_no = validate_enum_slot_value("True", SlotSpec(**pd_median["domain"]["numeric_only"]))
    assert ok_no and val_no is True

    pipe_full = StrataPipeline.from_compiled_universe(compiled_universe)
    lattice = pipe_full.lattice
    le_fit = [m for m in mods["sklearn"]["morphisms"] if m["morphism_id"] == "sklearn.preprocessing.LabelEncoder.fit_transform"][0]
    le_sig = ObjectSignature.from_slot(SlotSpec(**le_fit["domain"]["y"]), "sklearn")
    df_sig = ObjectSignature(
        carrier="DataFrame",
        module="pandas",
        rank=2,
        typestate="pandas::dataframe_2d_generic",
        rank_polymorphic=False,
    )
    assert not signatures_unify(df_sig, le_sig, lattice)

    proj = pipe_full.scheme_universe.project_for_universe(pipe_full.loaded_modules, lattice, ["DataFrame"])
    idx_sel = [m for m in proj if "ALG_INDEX_SELECT" in m.morphism_id]
    assert idx_sel
    assert not signatures_unify(
        df_sig,
        ObjectSignature.from_slot(idx_sel[0].domain["key"], "algebraic_schemes"),
        lattice,
    )


def test_tuple_product_guarded_against_single_output_binary_composition():
    m_step = MorphismSpec(
        morphism_id="mock.make_val",
        module_name="mock",
        docstring="Produce value.",
        code_template="{out} = make_val({x})",
        domain={"x": SlotSpec(carrier="int", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="int", value_class="data", required=True)},
    )
    m_pair = MorphismSpec(
        morphism_id="ALG_TUPLE_PAIR",
        module_name="algebraic_schemes",
        docstring="Pair two values into a tuple.",
        code_template="{out} = ({a}, {b})",
        domain={
            "a": SlotSpec(carrier="any", value_class="data", required=True),
            "b": SlotSpec(carrier="any", value_class="data", required=True),
        },
        codomain={"out": SlotSpec(carrier="tuple", value_class="data", required=True)},
    )
    lattice = CarrierLattice()
    planner = CategoricalPlanner(CoercionSubcategory.build([m_step, m_pair], lattice), lattice)
    prog = ProgramTerm(
        raw_prompt="compute single result from x given unused z",
        source_mode="slm_compiled",
        initial_context={"x": "int", "z": "int"},
        terms=[IntentTerm(id="n1", kind="call", intent="make val", inputs=["x"], outputs=["r"])],
        deliverable="r",
    )
    res = planner.derive(
        prog,
        {
            "n1": [
                CandidateMatch(
                    morphism=m_step,
                    morphism_id=m_step.morphism_id,
                    module=m_step.module_name,
                    score=0.95,
                    match_mode="exact",
                )
            ]
        },
        initial_env={
            "x": ObjectSignature(carrier="int"),
            "z": ObjectSignature(carrier="int"),
        },
    )
    assert res.ok and res.chosen_derivation is not None
    assert not any(st.morphism_id == "ALG_TUPLE_PAIR" for st in res.chosen_derivation.steps)


def test_ds1000_formal_setup_witness_and_proper_noun_entailment_filter():
    ds_prompt = """Problem:
A:
<code>
import numpy as np
x = 10 * np.random.randn(10)
y = x
</code>
result = ... # put solution
BEGIN SOLUTION
<code>"""
    g0 = extract_ds1000_initial_context("", ds_prompt)
    assert g0.get("x") == "ndarray" and g0.get("y") == "ndarray"

    witness = extract_ds1000_formal_setup_witness(ds_prompt, "result")
    assert witness is not None
    sb = GEVRSandbox(default_timeout=4.0)
    bad = sb.execute(f"{witness[0]}\nresult = x.scatter(x, y)\n{witness[1]}")
    assert not bad.get("success", False)

    # Setup relying on external fixture helper `load_data()` must safely return None.
    ext_prompt = "<code>\nimport numpy as np\nX = load_data()\n</code>"
    assert extract_ds1000_formal_setup_witness(ext_prompt, "res") is None

    st_prop = DerivationStep(
        intent_term_id="n1",
        morphism=MorphismSpec(
            morphism_id="places.height",
            module_name="places",
            docstring="Find the height of a specific building.",
            code_template="{r} = h()",
            domain={},
            codomain={"r": SlotSpec(carrier="float", value_class="data", required=True)},
        ),
        morphism_id="places.height",
        is_coercion=False,
        domain_wiring={},
        output_var="r",
        codomain_sig=ObjectSignature(carrier="float"),
        step_cost=0.1,
    )
    assert _find_minimal_pair_modifier_contrasts("How tall is the Empire State Building?", [st_prop]) == []

    st_fin = DerivationStep(
        intent_term_id="n1",
        morphism=MorphismSpec(
            morphism_id="fin.irr",
            module_name="fin",
            docstring="Compute internal rate of return.",
            code_template="{r} = irr()",
            domain={},
            codomain={"r": SlotSpec(carrier="float", value_class="data", required=True)},
        ),
        morphism_id="fin.irr",
        is_coercion=False,
        domain_wiring={},
        output_var="r",
        codomain_sig=ObjectSignature(carrier="float"),
        step_cost=0.1,
    )
    assert ("external rate", "internal rate") in _find_minimal_pair_modifier_contrasts(
        "Compute external rate of return", [st_fin]
    )
