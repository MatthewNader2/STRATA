"""
tests/test_core_upgrades_and_fairness.py — Deterministic unit tests for STRATA core
upgrades (Steps 1-8). Zero LLM / GPU benchmark calls.
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace

from coercion_graph import ObjectSignature
from drivers import (
    active_language_context,
    get_active_language_backend,
    get_language_backend,
    get_language_driver,
)
from drivers.python.clobber_check import check_input_var_clobber
from drivers.python.unicode_sanitize import strip_reasoning_blocks
from frontends.grounding_canon import (
    EVIDENCE_MAP_FIELD,
    build_sibling_evidence_schema,
    extract_canonical_span_binding,
)
from intent_ir import IntentTerm, ProgramTerm, TermArg
from pipeline.entailment_repair import (
    detect_duplicate_identical_calls,
    extract_explicit_prompt_literals,
    find_unrepresented_explicit_literals,
    format_entailment_repair_feedback,
)
from pipeline.refusal_policy import should_override_under_specified_with_ood
from pipeline.schema_probing import apply_live_asset_schema_probes, format_probed_schema_hints
from planner.macro_schemes import MacroSchemeBank, promote_derivation_to_macro
from schema import FormatSpec, ModuleManifest, MorphismSpec, SchemaProbeSpec, SlotSpec
from strata_pipeline import StrataPipeline
from type_system import (
    CarrierLattice,
    EffectRowAlgebra,
    FractionalPermissionTable,
)
from witness_synthesizer import synthesize_type_directed_script_witness


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_refusal_policy_lower_and_upper_gray_bands() -> None:
    calls = []

    def _entail_true(prompt, steps, term_by_id=None, operation_only=False):
        calls.append(("true", operation_only))
        return True, "ok"

    def _entail_false(prompt, steps, term_by_id=None, operation_only=False):
        calls.append(("false", operation_only))
        return False, "unentailed"

    # Lower conformal gray band [tau_low=0.30, tau_pre=0.50): entailed vague query keeps UNDER_SPECIFIED
    assert (
        should_override_under_specified_with_ood(
            max_rr_pre=0.40,
            tau_pre=0.50,
            tau_low_pre=0.30,
            tau_ent_upper_pre=0.75,
            prompt="make a game",
            top_steps_pre=[object()],
            pre_term_map={},
            can_entail_check=True,
            verify_entailment_fn=_entail_true,
        )
        is False
    )
    # Lower conformal gray band unentailed -> OUT_OF_UNIVERSE
    assert (
        should_override_under_specified_with_ood(
            max_rr_pre=0.40,
            tau_pre=0.50,
            tau_low_pre=0.30,
            tau_ent_upper_pre=0.75,
            prompt="book a flight",
            top_steps_pre=[object()],
            pre_term_map={},
            can_entail_check=True,
            verify_entailment_fn=_entail_false,
        )
        is True
    )
    # Below tau_low -> immediate OUT_OF_UNIVERSE without calling LLM
    n_before = len(calls)
    assert (
        should_override_under_specified_with_ood(
            max_rr_pre=0.10,
            tau_pre=0.50,
            tau_low_pre=0.30,
            tau_ent_upper_pre=0.75,
            prompt="unrelated",
            top_steps_pre=[object()],
            pre_term_map={},
            can_entail_check=True,
            verify_entailment_fn=_entail_true,
        )
        is True
    )
    assert len(calls) == n_before
    # Above tau_pre but uncalibrated small universe + unentailed -> OUT_OF_UNIVERSE
    assert (
        should_override_under_specified_with_ood(
            max_rr_pre=0.90,
            tau_pre=0.50,
            tau_low_pre=0.30,
            tau_ent_upper_pre=0.75,
            prompt="irrelevant query",
            top_steps_pre=[object()],
            pre_term_map={},
            can_entail_check=True,
            verify_entailment_fn=_entail_false,
            has_conformal_support=False,
        )
        is True
    )


def test_evidence_backed_canonical_span_binding() -> None:
    sib_sch = build_sibling_evidence_schema(["gender", "detailed"])
    assert sib_sch["type"] == ["object", "null"]
    assert "gender" in sib_sch["properties"]
    assert EVIDENCE_MAP_FIELD not in sib_sch["properties"]

    val, span, ok = extract_canonical_span_binding(
        "women",
        {"gender": "woman"},
        "gender",
        "find the top woman tennis player",
        span_in_prompt_fn=lambda sp, p: sp.lower() in p.lower(),
        normalize_span_fn=lambda s: s.strip().lower(),
    )
    assert val == "women" and span == "woman" and ok is True

    # Fabricated span not in prompt fails verification
    _, _, ok_bad = extract_canonical_span_binding(
        "women",
        {"gender": "fabricated_token"},
        "gender",
        "find the top tennis player",
        span_in_prompt_fn=lambda sp, p: sp.lower() in p.lower(),
        normalize_span_fn=lambda s: s.strip().lower(),
    )
    assert ok_bad is False


def test_entailment_repair_literals_and_duplicate_calls() -> None:
    prompt = 'Create window "Snake Game" at 800 x 600 loading "data/in.csv" with label \'Score: 0\''
    ext = extract_explicit_prompt_literals(prompt, external_assets=["data/in.csv"])
    assert "Snake Game" in ext["strings"]
    assert "Score: 0" in ext["strings"]
    assert "data/in.csv" not in ext["strings"]
    assert 800.0 in ext["numbers"] and 600.0 in ext["numbers"]

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt=prompt,
        terms=[IntentTerm(id="t1", kind="call", intent="win", outputs=["w"])],
    )
    missing = find_unrepresented_explicit_literals(
        prompt, prog, 'w = make_window(title="Snake Game")', external_assets=["data/in.csv"]
    )
    assert missing == ["Score: 0"]

    steps = [
        SimpleNamespace(is_coercion=False, morphism_id="SAMPLE_OP", intent_term_id="t1", bound_args={"k": 1}),
        SimpleNamespace(is_coercion=False, morphism_id="SAMPLE_OP", intent_term_id="t2", bound_args={"k": 1}),
    ]
    dups = detect_duplicate_identical_calls(steps)
    assert len(dups) == 1 and "SAMPLE_OP" in dups[0]

    msg = format_entailment_repair_feedback(
        entailment_reason="missing trailing step",
        missing_quoted_literals=missing,
        duplicate_calls=dups,
    )
    assert "Score: 0" in msg and "SAMPLE_OP" in msg


def test_live_asset_schema_probing_inside_workspace() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        csv_p = Path(tmpd) / "tbl.csv"
        csv_p.write_text("col_a,col_b,col_c\n1,2,3\n", encoding="utf-8")
        json_p = Path(tmpd) / "cfg.json"
        json_p.write_text(json.dumps({"alpha": 1, "beta": 2}), encoding="utf-8")
        db_p = Path(tmpd) / "store.db"
        conn = sqlite3.connect(db_p)
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()

        lattice = CarrierLattice(
            formats={
                "csv_fmt": FormatSpec(
                    format_id="csv_fmt",
                    modality="tabular",
                    extensions=[".csv"],
                    schema_probe=SchemaProbeSpec(kind="delimited_header", property_name="columns"),
                ),
                "json_fmt": FormatSpec(
                    format_id="json_fmt",
                    modality="structured",
                    extensions=[".json"],
                    schema_probe=SchemaProbeSpec(kind="json_keys", property_name="keys"),
                ),
                "db_fmt": FormatSpec(
                    format_id="db_fmt",
                    modality="database",
                    extensions=[".db"],
                    schema_probe=SchemaProbeSpec(kind="sqlite_catalog", property_name="tables"),
                ),
            }
        )
        prog = ProgramTerm(
            source_mode="slm_compiled",
            raw_prompt="load tbl.csv cfg.json store.db",
            assets={
                "a_csv": TermArg(value="tbl.csv", provenance="prompt", value_class="external_asset"),
                "a_json": TermArg(value="cfg.json", provenance="prompt", value_class="external_asset"),
                "a_db": TermArg(value="store.db", provenance="prompt", value_class="external_asset"),
            },
            terms=[],
        )
        env = {}
        probed = apply_live_asset_schema_probes(prog, env, lattice=lattice, workspace_root=tmpd)
        assert probed["a_csv"]["columns"] == ("col_a", "col_b", "col_c")
        assert set(probed["a_json"]["keys"]) == {"alpha", "beta"}
        assert probed["a_db"]["tables"] == ("items",)
        assert "col_a" in format_probed_schema_hints(probed)


def test_witness_setup_validation_and_script_extraction() -> None:
    drv = get_language_driver(None)
    ok_bad, msg_bad = drv.validate_witness_setup("x = Image.new('RGB', (4, 4))")
    assert ok_bad is False and "Image" in msg_bad

    ok_good, _ = drv.validate_witness_setup("import math\nx = math.sqrt(4)")
    assert ok_good is True

    script_prompt = "Compute sum of df.\n<code>\nimport pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})\n</code>"
    ws = drv.extract_script_setup_witness(script_prompt, "result")
    assert ws is not None
    assert "pd.DataFrame" in ws[0] and "result" in ws[1]

    # Script witness synthesizer rejects untyped `any` inputs rather than fabricating bogus values
    assert synthesize_type_directed_script_witness(
        target_var="out",
        initial_env={"x": ObjectSignature(carrier="any")},
        morphisms=[],
        lattice=CarrierLattice(),
        driver=drv,
    ) is None


def test_ccc_callable_join_effects_aliases_and_macro_promotion() -> None:
    lat = CarrierLattice(type_parents={"dog": ["animal"], "puppy": ["dog"]})
    # Contravariant param (meet(animal, dog)=dog), covariant return (join(puppy, dog)=dog)
    j = lat.join_carriers("Callable[[animal], puppy]", "Callable[[dog], dog]")
    assert "dog" in j.lower()

    # Plotkin-Pretnar effect handler discharge
    out_eff = EffectRowAlgebra.handle(["io", "exception", "alloc"], ["exception"], ["log"])
    assert out_eff == ("alloc", "io", "log")
    chained = EffectRowAlgebra.compose_handlers(["io", "exception"], [(["exception"], []), (["io"], ["pure_ret"])])
    assert chained == ("pure_ret",)

    # Alias-aware + region-scoped fractional permissions
    ft = FractionalPermissionTable().enter_region("r1").acquire("h")
    assert ft.can_mut_borrow("h") is True
    ft_esc, escaping = ft.exit_region("r1")
    assert ft_esc is None and escaping == ("h",)

    ft_alias = ft.register_alias("h_alias", "h")
    ft_split = ft_alias.split_shared("h", "h_r")
    assert ft_split is not None
    assert ft_split.can_mut_borrow("h_alias") is False
    ft_joined = ft_split.join_shared("h_r")
    assert ft_joined.can_mut_borrow("h_alias") is True
    ft_rel = ft_joined.release("h")
    assert ft_rel is not None
    ft_done, esc2 = ft_rel.exit_region("r1")
    assert ft_done is not None and esc2 == ()

    # Verified macro promotion
    m1 = MorphismSpec(
        morphism_id="INC",
        module_name="demo",
        docstring="Increment",
        code_template="{y} = {x} + 1",
        domain={"x": SlotSpec(carrier="int", value_class="data")},
        codomain={"y": SlotSpec(carrier="int", value_class="data")},
        primary_domain_slot="x",
        primary_codomain_slot="y",
        effect_rows=["alloc"],
        mutation_type="alloc",
    )
    m2 = MorphismSpec(
        morphism_id="DBL",
        module_name="demo",
        docstring="Double",
        code_template="{z} = {y} * 2",
        domain={"y": SlotSpec(carrier="int", value_class="data")},
        codomain={"z": SlotSpec(carrier="int", value_class="data")},
        primary_domain_slot="y",
        primary_codomain_slot="z",
        handled_effects=["alloc"],
        mutation_type="pure",
    )
    fake_deriv = SimpleNamespace(
        steps=[
            SimpleNamespace(morphism=m1, domain_wiring={"x": "inp"}, output_var="tmp", codomain_sig=ObjectSignature(carrier="int"), is_coercion=False),
            SimpleNamespace(morphism=m2, domain_wiring={"y": "tmp"}, output_var="res", codomain_sig=ObjectSignature(carrier="int"), is_coercion=False),
        ]
    )
    macro = promote_derivation_to_macro(fake_deriv, "INC_THEN_DBL")
    assert list(macro.domain.keys()) == ["inp"]
    assert list(macro.codomain.keys()) == ["res"]
    assert macro.effect_rows == []
    bank = MacroSchemeBank()
    bank.register(macro)
    assert len(bank) == 1 and bank.get("INC_THEN_DBL") is macro


def test_drivers_unified_exports_and_relocated_elaborator_helpers() -> None:
    assert callable(get_active_language_backend)
    assert callable(get_language_backend)
    assert callable(active_language_context)
    assert callable(check_input_var_clobber)
    assert strip_reasoning_blocks("<think>hmm</think>\nx = 1").strip() == "x = 1"


def test_multilang_fixture_suite_profile0_runs() -> None:
    tasks_path = ROOT_DIR / "benchmarks" / "multilang_tasks.json"
    data = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    assert len(tasks) >= 10
    for task in tasks:
        if task["id"] == "ifc_secret_leak_refusal":
            # Audited coercion fixture intentionally sets requires_intent=False; documented in BENCHMARK_FAIRNESS_AUDIT.md
            continue
        manifests = [
            ModuleManifest.model_validate(json.loads((ROOT_DIR / mp).read_text(encoding="utf-8")))
            for mp in task["manifests"]
        ]
        lang_spec = next((m.language_spec for m in manifests if m.language_spec is not None), None)
        pipe = StrataPipeline.from_modules(manifests, has_llm=False, language_spec=lang_spec)
        res = pipe.run(task["formal_program"], execute=False)
        if task["expected"] == "synthesize":
            assert res.ok, f"Multilang task {task['id']} failed unexpectedly: {res.refusal_kind} {res.error}"
        else:
            assert not res.ok, f"Multilang refusal task {task['id']} unexpectedly synthesized: {res.code}"
