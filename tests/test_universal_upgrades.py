"""Unit tests for STRATA's universal Deliverable-2-inspired upgrades."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from src.coercion_graph import ObjectSignature, PrerequisiteGraph
from src.config import settings
from src.constrained_decoder import (
    PrefixTrieTokenMasker,
    StructuredGrammarEngine,
    TypeConstraintOracle,
    build_llama_type_constrained_processor,
)
from src.drivers.python_driver import PythonLanguageDriver
from src.exemplar_bank import UniverseExemplarBank
from src.frontends.neural_frontend import compile_neural_program_term
from src.hole_synthesizer import synthesize_typed_hole
from src.inference import (
    _canonicalize_schema_for_grammar,
    _model_requires_custom_code,
    _select_best_gguf_file,
    resolve_trust_remote_code,
)
from src.type_system import CarrierLattice
from scripts.contract_test_manifests import check_morphism_signature


# ---------------------------------------------------------------------------
# 1. Canonical Grammar Schema Normalization (XGrammar-style cache reuse)
# ---------------------------------------------------------------------------
def test_canonical_schema_normalization_merges_descriptions():
    s1 = {
        "type": "object",
        "title": "Schema One",
        "required": ["alpha"],
        "properties": {"alpha": {"type": "string", "description": "First doc"}},
    }
    s2 = {
        "type": "object",
        "title": "Schema Two",
        "$comment": "Different meta",
        "required": ["alpha"],
        "properties": {"alpha": {"type": "string", "description": "Completely different doc"}},
    }
    assert _canonicalize_schema_for_grammar(s1) == _canonicalize_schema_for_grammar(s2)
    eng = StructuredGrammarEngine(backend="llama_gbnf")
    k1, _ = eng.canonical_schema_key(s1)
    k2, _ = eng.canonical_schema_key(s2)
    assert k1 == k2
    assert eng.active_backend == "llama_gbnf"


# ---------------------------------------------------------------------------
# 2. Type-Constrained Incremental Decoding & Deadlock Safety
# ---------------------------------------------------------------------------
def test_prefix_trie_token_masker_and_deadlock_safety():
    vocab = ["read", "write", "run", "xyz", "(", ")", " ", "\n", "rea", "d_csv"]
    masker = PrefixTrieTokenMasker(vocab)
    scores = np.zeros(len(vocab), dtype=np.float32)

    # At empty prefix, only prefixes leading to {"read", "run"} survive.
    out = masker.apply(scores, "attr:obj", ("read", "run"), "")
    assert np.isfinite(out[vocab.index("read")])
    assert np.isfinite(out[vocab.index("run")])
    assert np.isfinite(out[vocab.index("rea")])
    assert np.isneginf(out[vocab.index("write")])
    assert np.isneginf(out[vocab.index("xyz")])
    assert np.isneginf(out[vocab.index("(")])

    # Exact completed match allows boundary tokens like "(".
    out_done = masker.apply(scores, "attr:obj", ("read", "run"), "read")
    assert np.isfinite(out_done[vocab.index("(")])

    # Deadlock safety: if no vocab token can match remainder, logits pass through unchanged.
    scores2 = np.arange(len(vocab), dtype=np.float32)
    out_safe = masker.apply(scores2, "attr:obj", ("zzzz_impossible",), "z")
    assert np.array_equal(out_safe, scores2)
    assert masker.safety_bypass_count >= 1


def test_python_driver_inspect_decoding_prefix_imports_and_typed_attr():
    class _StubIndex:
        allowed_import_roots = {"math", "acme_mod"}
        core_stdlib_modules = {"math"}
        import_root_to_modules = {"acme_mod": {"acme_mod"}}
        alias_to_module = {"acme_mod": "acme_mod"}
        symbol_to_morphisms = {
            "transform": [
                {
                    "code_template": "{out} = {obj}.transform({x})",
                    "domain": {"obj": {"carrier": "AcmeObj"}, "x": {"carrier": "int"}},
                }
            ]
        }

    drv = PythonLanguageDriver()
    lat = CarrierLattice(type_parents={"AcmeObj": ["object"]})
    oracle = TypeConstraintOracle(
        drv,
        {"ctx_obj": ObjectSignature(carrier="AcmeObj")},
        _StubIndex(),
        lat,
    )

    # Import clause constrains to allowed import roots.
    imp_q = oracle.allowed_next_symbols("import ac")
    assert imp_q is not None and imp_q[0] == "import"
    assert "acme_mod" in imp_q[1] and imp_q[2] == "ac"

    # Typed receiver constrains attributes to declared carrier methods + safe pure methods.
    attr_q = oracle.allowed_next_symbols("y = ctx_obj.tr")
    assert attr_q is not None and attr_q[0] == "attr:acmeobj"
    assert "transform" in attr_q[1] and attr_q[2] == "tr"

    # Unknown receiver passes through unconstrained (gradual typing).
    assert oracle.allowed_next_symbols("y = mystery_var.foo") is None


def test_build_llama_type_constrained_processor_skips_prompt_tokens():
    class _DummyLLM:
        def n_vocab(self):
            return 5

        def detokenize(self, ids):
            table = {0: "import ", 1: "acme", 2: "badpkg", 3: " ", 4: "x"}
            return "".join(table.get(i, "") for i in ids).encode("utf-8")

    class _Oracle:
        def allowed_next_symbols(self, prefix_text):
            if prefix_text.startswith("import "):
                return ("import", ("acme",), "")
            return None

    proc = build_llama_type_constrained_processor(_DummyLLM(), _Oracle())
    assert proc is not None
    # Step 0 captures prompt offset without masking.
    s0 = np.zeros(5, dtype=np.float32)
    out0 = proc(np.array([4, 4], dtype=np.int32), s0)
    assert np.all(np.isfinite(out0))
    # Step 1 after generated token `import ` masks `badpkg`.
    out1 = proc(np.array([4, 4, 0], dtype=np.int32), s0)
    assert np.isfinite(out1[1])
    assert np.isneginf(out1[2])


# ---------------------------------------------------------------------------
# 3. Neural-Weighted Shannon-MDL Typed Hole Search (CAV 2024 style)
# ---------------------------------------------------------------------------
def test_weighted_hole_search_prefers_high_prior_candidate():
    def _scorer(_q, exprs):
        # Strongly prefer `x >= 0` over all other candidates.
        return [0.95 if e.strip() == "x >= 0" else 0.01 for e in exprs]

    res = synthesize_typed_hole(
        {"bound_vars": ["x"], "expected_carrier": "bool", "description": "non-negative predicate"},
        {"x": "int"},
        "check that x is non-negative",
        choice_scorer_fn=_scorer,
        enable_weighted_search=True,
    )
    assert res is not None and res.ok
    assert res.expr.strip() == "x >= 0"


# ---------------------------------------------------------------------------
# 4. Zero-Leakage Universe-Derived Dynamic Few-Shot Exemplar Bank
# ---------------------------------------------------------------------------
def test_exemplar_bank_synthesizes_1step_and_2step_and_retrieves():
    morphs = [
        {
            "morphism_id": "SYNTH_OPEN",
            "module_name": "synth_lab",
            "docstring": "Open sensor stream from path",
            "domain": {"src": {"carrier": "str", "value_class": "external_asset", "required": True}},
            "codomain": {"stream": {"carrier": "SynthStream", "required": True}},
            "primary_codomain_slot": "stream",
        },
        {
            "morphism_id": "SYNTH_CALIBRATE",
            "module_name": "synth_lab",
            "docstring": "Calibrate sensor stream gain factor",
            "domain": {
                "stream": {"carrier": "SynthStream", "value_class": "data", "required": True},
                "gain": {"carrier": "float", "value_class": "literal", "required": True},
            },
            "codomain": {"calibrated": {"carrier": "SynthStream", "required": True}},
            "primary_codomain_slot": "calibrated",
        },
    ]
    bank = UniverseExemplarBank.from_universe(morphs, CarrierLattice())
    assert any(e.step_count == 1 for e in bank.exemplars)
    assert any(e.step_count == 2 for e in bank.exemplars)
    few = bank.retrieve_few_shot("calibrate sensor stream gain", k=2)
    assert len(few) == 4  # 2 user/assistant pairs (diverse 2-step + 1-step)
    assert json.loads(few[1]["content"])["terms"]

    # Ensure compile_neural_program_term accepts and forwards dynamic_few_shot.
    captured = {}

    def _fake_gen(u, sch, s, few_shot=None, **kw):
        captured["few_shot"] = few_shot
        return json.dumps({
            "assets": {},
            "required_modules": [],
            "terms": [{"id": "n1", "kind": "call", "intent": "calibrate", "inputs": [], "outputs": ["r1"], "params": {"gain": 2.0}}],
            "deliverable": "r1",
            "ambiguities": [],
        })

    fe = compile_neural_program_term("calibrate gain 2.0", _fake_gen, dynamic_few_shot=few)
    assert fe.ok
    assert captured["few_shot"] == few


# ---------------------------------------------------------------------------
# 5. TYGAR Coarse-to-Fine Abstraction Pruning in PrerequisiteGraph
# ---------------------------------------------------------------------------
def _make_chain_edge(mid: str, src_car: str, dst_car: str, src_st: str, dst_st: str):
    return {
        "morphism_id": mid,
        "module_name": "tygar_mod",
        "prerequisite_safe": True,
        "effects": [],
        "mutation_type": "pure",
        "domain": {"x": {"carrier": src_car, "typestate": src_st, "value_class": "data", "resource_mode": "value", "required": True}},
        "codomain": {"y": {"carrier": dst_car, "typestate": dst_st, "value_class": "data", "resource_mode": "value", "required": True}},
    }


def test_tygar_prerequisite_3hop_and_unreachable_pruning(monkeypatch):
    morphs = [
        _make_chain_edge("STEP1", "S0", "S1", "tygar_mod::s0", "tygar_mod::s1"),
        _make_chain_edge("STEP2", "S1", "S2", "tygar_mod::s1", "tygar_mod::s2"),
        _make_chain_edge("STEP3", "S2", "S3", "tygar_mod::s2", "tygar_mod::s3"),
        _make_chain_edge("DEAD1", "X0", "X1", "tygar_mod::x0", "tygar_mod::x1"),
    ]
    lat = CarrierLattice(type_parents={"S0": ["object"], "S1": ["object"], "S2": ["object"], "S3": ["object"], "X0": ["object"], "X1": ["object"]})
    pg = PrerequisiteGraph.build(morphs, lat)
    src = ObjectSignature(carrier="S0", typestate="tygar_mod::s0", module="tygar_mod")
    dst = ObjectSignature(carrier="S3", typestate="tygar_mod::s3", module="tygar_mod")

    monkeypatch.setattr(settings, "enable_tygar_abstraction", True)
    paths = pg.find_prerequisites(src, dst, max_hops=3)
    assert len(paths) == 1
    assert paths[0].morphism_ids == ("STEP1", "STEP2", "STEP3")

    # Unreachable carrier fast-prune returns empty cleanly.
    dead = ObjectSignature(carrier="X0", typestate="tygar_mod::x0", module="tygar_mod")
    assert pg.find_prerequisites(dead, dst, max_hops=3) == []

    # Tie refusal invariant remains strictly intact.
    morphs_tie = morphs + [_make_chain_edge("STEP3_ALT", "S2", "S3", "tygar_mod::s2", "tygar_mod::s3")]
    pg_tie = PrerequisiteGraph.build(morphs_tie, lat)
    assert pg_tie.find_prerequisites(src, dst, max_hops=3) == []


# ---------------------------------------------------------------------------
# 6. Safe trust_remote_code & Dynamic GGUF Precision Selector
# ---------------------------------------------------------------------------
def test_trust_remote_code_and_gguf_selector(tmp_path, monkeypatch):
    native_dir = tmp_path / "native_model"
    native_dir.mkdir()
    (native_dir / "config.json").write_text(json.dumps({"architectures": ["BertModel"]}), encoding="utf-8")
    assert not _model_requires_custom_code(str(native_dir))
    assert resolve_trust_remote_code(str(native_dir)) is False

    custom_dir = tmp_path / "custom_model"
    custom_dir.mkdir()
    (custom_dir / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "modeling.Custom"}}), encoding="utf-8")
    assert _model_requires_custom_code(str(custom_dir))
    monkeypatch.setattr(settings, "allow_remote_model_code", False)
    with pytest.raises(PermissionError):
        resolve_trust_remote_code(str(custom_dir))

    llm_dir = tmp_path / "llms"
    llm_dir.mkdir()
    (llm_dir / "tiny-q4_k_m.gguf").write_bytes(b"0" * 1024)
    (llm_dir / "tiny-q8_0.gguf").write_bytes(b"0" * 2048)
    monkeypatch.setattr(settings, "llm_quant_preference", "auto")
    chosen = _select_best_gguf_file(str(llm_dir), "cpu", 4096)
    assert chosen.endswith("tiny-q8_0.gguf")
    monkeypatch.setattr(settings, "llm_quant_preference", "q4")
    chosen_q4 = _select_best_gguf_file(str(llm_dir), "cpu", 4096)
    assert chosen_q4.endswith("tiny-q4_k_m.gguf")


# ---------------------------------------------------------------------------
# 7. Live Manifest Contract Verifier Unit Tests
# ---------------------------------------------------------------------------
def test_contract_test_manifests_detects_bad_kw_and_arity():
    good = {
        "morphism_id": "STD_ROUND",
        "module_name": "python_core",
        "dependencies": ["import math"],
        "domain": {"x": {"carrier": "float"}},
        "codomain": {"out": {"carrier": "int"}},
        "code_template": "{out} = math.floor({x})",
    }
    assert check_morphism_signature(good)["status"] == "PASS"

    bad_kw = {
        "morphism_id": "STD_BAD_KW",
        "module_name": "python_core",
        "dependencies": ["import math"],
        "domain": {"a": {"carrier": "float"}, "b": {"carrier": "float"}},
        "codomain": {"out": {"carrier": "bool"}},
        "code_template": "{out} = math.isclose({a}, {b}, nonexistent_flag=True)",
    }
    assert check_morphism_signature(bad_kw)["status"] == "FAIL_UNKNOWN_KW"

    bad_arity = {
        "morphism_id": "STD_BAD_ARITY",
        "module_name": "python_core",
        "dependencies": ["import math"],
        "domain": {"a": {"carrier": "float"}, "b": {"carrier": "float"}, "c": {"carrier": "float"}},
        "codomain": {"out": {"carrier": "int"}},
        "code_template": "{out} = math.floor({a}, {b}, {c})",
    }
    assert check_morphism_signature(bad_arity)["status"] == "FAIL_ARITY"


def test_python_driver_runtime_carrier_resolution_dynamic_and_static():
    import types

    class _DynamicFrame:
        def __getattr__(self, name):
            return name

    class _StaticArr:
        shape = (2, 2)
        T = None

        def reshape(self, *args):
            return self

    fake_mod_name = "_strata_test_runtime_mod"
    fake_mod = types.ModuleType(fake_mod_name)
    fake_mod.DynamicFrame = _DynamicFrame
    fake_mod.StaticArr = _StaticArr
    sys.modules[fake_mod_name] = fake_mod
    try:
        class _StubIndex:
            allowed_import_roots = {fake_mod_name}
            core_stdlib_modules = set()
            import_root_to_modules = {fake_mod_name: {fake_mod_name}}
            alias_to_module = {}
            symbol_to_morphisms = {}

        drv = PythonLanguageDriver()
        lat = CarrierLattice(type_parents={})

        # Dynamic `__getattr__` class must pass through unconstrained (gradual typing).
        dyn_oracle = TypeConstraintOracle(
            drv, {"df": ObjectSignature(carrier="DynamicFrame")}, _StubIndex(), lat
        )
        assert dyn_oracle.allowed_next_symbols("y = df.my_col") is None

        # Static class exposes exact ground-truth runtime attributes (`shape`, `T`, `reshape`).
        stat_oracle = TypeConstraintOracle(
            drv, {"arr": ObjectSignature(carrier="StaticArr")}, _StubIndex(), lat
        )
        res = stat_oracle.allowed_next_symbols("y = arr.sh")
        assert res is not None and res[0] == "attr:staticarr"
        assert "shape" in res[1] and "T" in res[1] and "reshape" in res[1]
        assert res[2] == "sh"

        # Real numpy.ndarray / pandas.DataFrame if installed in the runtime environment.
        real_roots = set()
        try:
            import numpy as _np  # noqa: F401
            real_roots.add("numpy")
        except ImportError:
            _np = None
        try:
            import pandas as _pd  # noqa: F401
            real_roots.add("pandas")
        except ImportError:
            _pd = None
        if real_roots:
            class _RealIndex:
                allowed_import_roots = real_roots
                core_stdlib_modules = set()
                import_root_to_modules = {}
                alias_to_module = {}
                symbol_to_morphisms = {}

            if _np is not None:
                np_oracle = TypeConstraintOracle(
                    drv, {"a": ObjectSignature(carrier="ndarray")}, _RealIndex(), lat
                )
                np_res = np_oracle.allowed_next_symbols("y = a.")
                assert np_res is not None
                assert "shape" in np_res[1] and "T" in np_res[1] and "astype" in np_res[1]
            if _pd is not None:
                pd_oracle = TypeConstraintOracle(
                    drv, {"df": ObjectSignature(carrier="DataFrame")}, _RealIndex(), lat
                )
                assert pd_oracle.allowed_next_symbols("y = df.some_col") is None
    finally:
        sys.modules.pop(fake_mod_name, None)


def test_prefix_trie_token_masker_array_and_list_parity_large_vocab():
    base = ["read", "write", "run", "reshape", "shape", "T", "(", ")", " ", "\n", "re", "sh", "ape"]
    vocab = base + [f"tok_{i}" for i in range(5000)]
    masker = PrefixTrieTokenMasker(vocab)

    scores_np = np.arange(len(vocab), dtype=np.float32)
    scores_list = [float(i) for i in range(len(vocab))]

    out_np = masker.apply(scores_np, "attr:arr", ("reshape", "shape", "T"), "re")
    out_list = masker.apply(scores_list, "attr:arr", ("reshape", "shape", "T"), "re")

    # With partial_prefix="re", only remainder "shape" is legal ("sh", "shape").
    assert np.isfinite(out_np[vocab.index("sh")])
    assert np.isfinite(out_np[vocab.index("shape")])
    assert np.isneginf(out_np[vocab.index("reshape")])
    assert np.isneginf(out_np[vocab.index("re")])
    assert np.isneginf(out_np[vocab.index("write")])
    assert np.isneginf(out_np[vocab.index("(")])
    assert np.isneginf(out_np[vocab.index("tok_123")])
    assert all(
        (np.isneginf(out_np[i]) and out_list[i] == float("-inf"))
        or (np.isfinite(out_np[i]) and float(out_np[i]) == out_list[i])
        for i in range(len(vocab))
    )

    # Deadlock bypass preserves scores cleanly for both ndarray and list.
    out_np_bp = masker.apply(scores_np, "attr:arr", ("zzzz_impossible",), "z")
    out_list_bp = masker.apply(scores_list, "attr:arr", ("zzzz_impossible",), "z")
    assert np.array_equal(out_np_bp, scores_np)
    assert out_list_bp == scores_list


# ---------------------------------------------------------------------------
# 8. Closed-World Non-Vacuity Invariant (Reject Constant-Only Judgment 1 Plans)
# ---------------------------------------------------------------------------
def test_judgment1_rejects_vacuous_constant_only_program():
    from src.intent_ir import IntentTerm, ProgramTerm
    from src.strata_pipeline import StrataPipeline, _program_has_grounded_computation

    vacuous_none = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="What is the best way to reduce CO2 emissions?",
        terms=[IntentTerm(id="n1", kind="expr", intent="answer", expr="None", outputs=["r1"])],
    )
    vacuous_math = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Calculate area of triangle base 10 height 5",
        terms=[IntentTerm(id="n1", kind="expr", intent="area", expr="0.5 * 10 * 5", outputs=["r1"])],
    )
    grounded_ctx = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Return length of a",
        terms=[IntentTerm(id="n1", kind="expr", intent="length", expr="len(a)", outputs=["r1"])],
    )
    grounded_call = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Run foo",
        terms=[IntentTerm(id="n1", kind="call", intent="run foo", outputs=["r1"])],
    )

    assert not _program_has_grounded_computation(vacuous_none, set())
    assert not _program_has_grounded_computation(vacuous_math, set())
    assert _program_has_grounded_computation(grounded_ctx, {"a"})
    assert _program_has_grounded_computation(grounded_call, set())

    # End-to-end StrataPipeline refuses vacuous constant-only SLM output and retries when max_repair > 0.
    calls = []

    def _stub_llm(user_input, _schema, _sys_prompt, **_kw):
        calls.append(str(user_input))
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [
                    {
                        "id": "n1",
                        "kind": "expr",
                        "intent": "constant answer",
                        "module_hint": None,
                        "inputs": [],
                        "outputs": ["r1"],
                        "params": {},
                        "expr": "0.5 * 10 * 5",
                    }
                ],
                "deliverable": "r1",
                "ambiguities": [],
            }
        )

    pipe = StrataPipeline(
        morphisms=[],
        lattice=CarrierLattice(),
        has_llm=True,
        generate_fn=_stub_llm,
        max_repair_turns=1,
        enable_bidirectional_elaboration=False,
    )
    res = pipe.run("Calculate the area of a triangle", execute=False)
    assert not res.ok
    assert res.refusal_kind == "OUT_OF_UNIVERSE"
    assert res.certificate_tier != "CERTIFIED_SMC"
    assert len(calls) == 2
    assert "Constant-only expression rejected" in calls[1]


# ---------------------------------------------------------------------------
# 9. BFCL Nested-Dict Candidate Matching, In-Place Input Clobber & Multimodal Loader
# ---------------------------------------------------------------------------
def test_bfcl_nested_dict_candidate_matching():
    from benchmarks.external_bfcl import _values_match

    # BFCL nested candidate list style (e.g. simple_260).
    assert _values_match(
        {"height": 12, "width": 20},
        {"width": [20], "height": [12]},
    )
    assert not _values_match(
        {"height": 99, "width": 20},
        {"width": [20], "height": [12]},
    )
    # Extra unexpected key must fail.
    assert not _values_match(
        {"height": 12, "width": 20, "depth": 5},
        {"width": [20], "height": [12]},
    )
    # Optional key omission (`""` or `None` in candidate list) passes.
    assert _values_match(
        {"width": 20},
        {"width": [20], "height": [12, ""]},
    )
    # Literal list-valued dict field still matches directly.
    assert _values_match({"tags": ["a", "b"]}, {"tags": ["a", "b"]})


def test_inplace_target_var_clobber_detection_and_stripping():
    from src.bidirectional_elaborator import BidirectionalElaborator
    from src.strata_pipeline import StrataPipeline
    from src.universe_db import load_compiled_universe

    cu = load_compiled_universe(str(ROOT_DIR / "modules" / "universe.db"))
    pipe_el = StrataPipeline.from_compiled_universe(cu, has_llm=False)
    elab = BidirectionalElaborator(
        pipe_el._ensure_signature_index(),
        pipe_el.coercion_graph,
        pipe_el.lattice,
        unit_algebra=pipe_el.unit_algebra,
        retriever=pipe_el.retriever,
    )

    # Pre-read pure-fixture clobber on in-place target_var (`df = pd.DataFrame(...)`) is flagged.
    clob_code = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})\ndf = df.dropna()\n"
    r_flag = elab.elaborate_and_verify(
        clob_code,
        initial_env={"df": "DataFrame"},
        target_var="df",
        strip_pure_fixture_clobbers=False,
    )
    assert not r_flag.ok and r_flag.refusal_kind == "INPUT_VAR_CLOBBERED"

    # With stripping enabled, the pure fixture line is removed and the genuine transform passes.
    r_strip = elab.elaborate_and_verify(
        clob_code,
        initial_env={"df": "DataFrame"},
        target_var="df",
        strip_pure_fixture_clobbers=True,
    )
    assert r_strip.ok
    assert "df" in r_strip.stripped_fixture_vars

    # Legitimate read-then-update (`df = df.dropna()`) is NOT flagged.
    r_ok = elab.elaborate_and_verify(
        "import pandas as pd\ndf = df.dropna()\n",
        initial_env={"df": "DataFrame"},
        target_var="df",
        strip_pure_fixture_clobbers=False,
    )
    assert r_ok.ok

    # Distinct target_var (`result = pd.DataFrame(...)`) is NOT flagged as clobbering `df`.
    r_dist = elab.elaborate_and_verify(
        "import pandas as pd\nresult = pd.DataFrame({'a': [1]})\n",
        initial_env={"df": "DataFrame"},
        target_var="result",
        strip_pure_fixture_clobbers=False,
    )
    assert r_dist.ok


def test_build_embedder_config_kwargs_disables_unused_modalities(tmp_path):
    from src.inference import _build_embedder_config_kwargs

    mm_dir = tmp_path / "mm_emb"
    mm_dir.mkdir()
    (mm_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {"num_hidden_layers": 18, "hidden_size": 768},
                "vision_config": {"num_hidden_layers": 12},
                "audio_config": {"num_hidden_layers": 12},
            }
        ),
        encoding="utf-8",
    )
    assert _build_embedder_config_kwargs(str(mm_dir)) == {
        "vision_config": None,
        "audio_config": None,
    }

    txt_dir = tmp_path / "txt_emb"
    txt_dir.mkdir()
    (txt_dir / "config.json").write_text(
        json.dumps({"num_hidden_layers": 24, "hidden_size": 768}),
        encoding="utf-8",
    )
    assert _build_embedder_config_kwargs(str(txt_dir)) == {}


# ---------------------------------------------------------------------------
# 10. CEGIS Semantic-Entailment Repair & Entry-Term Feasibility Guards
# ---------------------------------------------------------------------------
def test_cegis_entailment_repair_feeds_counterexample_to_stage1():
    from src.schema import MorphismSpec, SlotSpec
    from src.strata_pipeline import StrataPipeline

    op_a = MorphismSpec(
        morphism_id="ACME_STEP_A",
        module_name="acme_mod",
        docstring="Perform step alpha transformation.",
        code_template="{out} = acme_alpha()",
        dependencies=[],
        domain={},
        codomain={"out": SlotSpec(carrier="int", value_class="data", resource_mode="value", required=True)},
    )
    op_b = MorphismSpec(
        morphism_id="ACME_STEP_B",
        module_name="acme_mod",
        docstring="Perform step beta transformation.",
        code_template="{out} = acme_beta({x})",
        dependencies=[],
        domain={"x": SlotSpec(carrier="int", value_class="data", resource_mode="value", required=True)},
        codomain={"out": SlotSpec(carrier="int", value_class="data", resource_mode="value", required=True)},
    )

    # Case 1: attempt 0 fails entailment -> counterexample fed back -> attempt 1 succeeds.
    prompts_seen = []

    def _stub_llm(user_input, _schema, _sys_prompt, **_kw):
        prompts_seen.append(str(user_input))
        terms = [
            {
                "id": "n1",
                "kind": "call",
                "intent": "perform step alpha transformation",
                "module_hint": "acme_mod",
                "inputs": [],
                "outputs": ["v1"],
                "params": {},
            }
        ]
        if len(prompts_seen) >= 2:
            terms.append(
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": "perform step beta transformation",
                    "module_hint": "acme_mod",
                    "inputs": ["v1"],
                    "outputs": ["v2"],
                    "params": {},
                }
            )
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": terms,
                "deliverable": terms[-1]["outputs"][0],
                "ambiguities": [],
            }
        )

    ent_calls = []

    def _entail_recover(_prompt, _summary):
        ent_calls.append(1)
        if len(ent_calls) == 1:
            return (False, "missing step B")
        return (True, "ok")

    def _stub_embed(texts, **_kw):
        vecs = []
        for t in texts:
            tl = str(t).lower()
            v = [
                1.0 if "alpha" in tl else 0.0,
                1.0 if "beta" in tl else 0.0,
                0.2,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vecs.append([x / norm for x in v])
        return vecs

    def _stub_rerank(query, docs):
        ql = str(query).lower()
        return [0.75 if (("alpha" in ql and "alpha" in str(d).lower()) or ("beta" in ql and "beta" in str(d).lower())) else 0.1 for d in docs]

    pipe = StrataPipeline(
        morphisms=[op_a, op_b],
        lattice=CarrierLattice(),
        has_llm=True,
        generate_fn=_stub_llm,
        embed_fn=_stub_embed,
        rerank_fn=_stub_rerank,
        entailment_verify_fn=_entail_recover,
        max_repair_turns=2,
        enable_bidirectional_elaboration=False,
    )
    res = pipe.run("perform step alpha transformation and perform step beta transformation", execute=False)
    assert res.ok
    assert len(prompts_seen) == 2
    assert "missing step B" in prompts_seen[1]

    # Case 2: persistent entailment mismatch is bounded to 1 retry and refuses OUT_OF_UNIVERSE.
    prompts_fail = []

    def _stub_llm_fail(user_input, _schema, _sys_prompt, **_kw):
        prompts_fail.append(str(user_input))
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [
                    {
                        "id": "n1",
                        "kind": "call",
                        "intent": "perform step alpha transformation",
                        "module_hint": "acme_mod",
                        "inputs": [],
                        "outputs": ["v1"],
                        "params": {},
                    }
                ],
                "deliverable": "v1",
                "ambiguities": [],
            }
        )

    pipe_fail = StrataPipeline(
        morphisms=[op_a, op_b],
        lattice=CarrierLattice(),
        has_llm=True,
        generate_fn=_stub_llm_fail,
        embed_fn=_stub_embed,
        rerank_fn=_stub_rerank,
        entailment_verify_fn=lambda _p, _s: (False, "always missing step B"),
        max_repair_turns=3,
        enable_bidirectional_elaboration=False,
    )
    res_fail = pipe_fail.run("perform step alpha transformation and missing op", execute=False)
    assert not res_fail.ok
    assert res_fail.refusal_kind == "OUT_OF_UNIVERSE"
    assert len(prompts_fail) == 2


def test_entry_term_feasibility_rejects_coercion_and_non_asset_for_asset_input():
    from src.intent_ir import IntentTerm
    from src.morphism_retriever import MorphismRetriever, _PreparedTermQuery
    from src.schema import CoercionSpec, MorphismSpec, SlotSpec

    pure_coercion = MorphismSpec(
        morphism_id="CORE_BYTES_TO_STR",
        module_name="python_core",
        docstring="Decode raw bytes into UTF-8 string.",
        code_template="{out} = {b}.decode('utf-8')",
        dependencies=[],
        domain={"b": SlotSpec(carrier="bytes", value_class="data", resource_mode="value", required=True)},
        codomain={"out": SlotSpec(carrier="str", value_class="data", resource_mode="value", required=True)},
        coercion_spec=CoercionSpec(is_coercion=True, delta_axes=["carrier"], cost_tier=0.01, lossy=False),
    )
    non_asset_op = MorphismSpec(
        morphism_id="ACME_COMPUTE",
        module_name="acme_mod",
        docstring="Compute value from bytes.",
        code_template="{out} = acme_compute({b})",
        dependencies=[],
        domain={"b": SlotSpec(carrier="bytes", value_class="data", resource_mode="value", required=True)},
        codomain={"out": SlotSpec(carrier="str", value_class="data", resource_mode="value", required=True)},
    )
    asset_op = MorphismSpec(
        morphism_id="ACME_READ_FILE",
        module_name="acme_mod",
        docstring="Read file from path.",
        code_template="{out} = acme_read({fp})",
        dependencies=[],
        domain={"fp": SlotSpec(carrier="File[Tabular, CSV]", value_class="external_asset", resource_mode="value", required=True)},
        codomain={"out": SlotSpec(carrier="DataFrame", value_class="data", resource_mode="value", required=True)},
    )

    ret = MorphismRetriever([pure_coercion, non_asset_op, asset_op], lattice=CarrierLattice())

    # 1. Pure coercion is infeasible as empty-env entry term even when bytes is a unit prerequisite.
    prep_entry = _PreparedTermQuery(
        term=IntentTerm(id="n1", kind="call", intent="read file", outputs=["v1"]),
        source_mode="slm_compiled",
        top_k=5,
        hint_mod="",
        strict_l="",
        allowed_l=None,
        requires_asset_slot=False,
        paths_clean=[],
        use_format_filter=False,
        query="read file",
        unique_q_tokens=["read", "file"],
        total_q_idf=2.0,
        is_entry_term=True,
        initial_env_carriers=(),
        unit_prereq_carriers=("bytes",),
    )
    assert not ret._is_morphism_type_feasible(pure_coercion, prep_entry)
    assert ret._is_morphism_type_feasible(non_asset_op, prep_entry)

    # 2. When term explicitly consumes an external_asset input, non-asset morphisms are rejected.
    prep_asset = _PreparedTermQuery(
        term=IntentTerm(id="n1", kind="call", intent="read file", inputs=["f1"], outputs=["v1"]),
        source_mode="slm_compiled",
        top_k=5,
        hint_mod="",
        strict_l="",
        allowed_l=None,
        requires_asset_slot=True,
        paths_clean=["input.csv"],
        use_format_filter=False,
        query="read file",
        unique_q_tokens=["read", "file"],
        total_q_idf=2.0,
        is_entry_term=True,
        initial_env_carriers=(),
        unit_prereq_carriers=("bytes",),
    )
    assert not ret._is_morphism_type_feasible(pure_coercion, prep_asset)
    assert not ret._is_morphism_type_feasible(non_asset_op, prep_asset)
    assert ret._is_morphism_type_feasible(asset_op, prep_asset)


# ---------------------------------------------------------------------------
# Regression tests: underspecified clarify questions, pygame rect/coord lists, sys floor
# ---------------------------------------------------------------------------
def test_compute_underspecified_questions_from_missing_params_and_warnings():
    from src.pipeline.spec_completion import compute_underspecified_questions

    qs = compute_underspecified_questions(
        "n3:PYGAME_SET_MODE.size:missing_required_param; n3:PYGAME_SURFACE_CREATE.size:missing_required_param",
        warnings=[
            "Rejected ungrounded Stage-2 binding 'n3.size'=[800, 600] absent from user prompt.",
            "Rejected ungrounded Stage-2 binding 'n7.color'=[0, 255, 0] absent from user prompt.",
        ],
    )
    assert len(qs) >= 2
    axes = [q.slot_or_axis for q in qs]
    assert "PYGAME_SET_MODE.size" in axes
    assert "n7.color" in axes
    q_size = next(q for q in qs if q.slot_or_axis == "PYGAME_SET_MODE.size")
    assert q_size.options == ("[800, 600]",)
    assert q_size.info_gain_bits == 1.0


def test_pygame_rect_and_blit_accept_sequence_carriers_in_j2():
    from src.config import resolve_profile_spec
    from src.profile_adapters import build_strata_pipeline_for_profile
    from src.universe_db import load_compiled_universe

    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    pipe = build_strata_pipeline_for_profile(compiled, resolve_profile_spec("0"))
    u_idx = pipe._ensure_signature_index()
    code = (
        "import pygame\n"
        "pygame.init()\n"
        "dis = pygame.display.set_mode((800, 600))\n"
        "surf = pygame.Surface((20, 20))\n"
        "pygame.draw.rect(dis, (0, 255, 0), [10, 20, 10, 10])\n"
        "dis.blit(surf, [10, 20])\n"
        "pygame.quit()\n"
    )
    res = pipe.language_driver.elaborate_code(
        code,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=False,
    )
    assert res.ok, f"Expected pygame list rect/coord to pass J2, got: {res.refusal_kind} {res.diagnostics}"


def test_security_policy_still_blocks_sys_and_driver_marks_repairable():
    from src.drivers.python.security_policy import SecurityPolicy

    policy = SecurityPolicy()
    allowed, reason = policy.is_module_allowed("sys")
    assert not allowed
    assert "sys" in reason

    drv = PythonLanguageDriver()
    ok_rep, msg = drv.is_repairable_boilerplate_security_violation(
        ["Line 2: Module 'sys' is blocked by the non-overridable engine security floor."]
    )
    assert ok_rep and "sys" in msg
    ok_sub, _ = drv.is_repairable_boilerplate_security_violation(
        ["Line 2: Module 'subprocess' is blocked by the non-overridable engine security floor."]
    )
    assert not ok_sub
    ok_mix, _ = drv.is_repairable_boilerplate_security_violation(
        [
            "Line 2: Module 'sys' is blocked by the non-overridable engine security floor.",
            "Line 3: Module 'subprocess' is blocked by the non-overridable engine security floor.",
        ]
    )
    assert not ok_mix


# ---------------------------------------------------------------------------
# Regression tests: case-insensitive open-world class resolution,
# deterministic llama.cpp reset, and cold-branch static defect audit
# ---------------------------------------------------------------------------
def test_open_world_resolves_pygame_rect_clamp_ip_and_catches_cold_branch_random():
    from src.config import resolve_profile_spec
    from src.profile_adapters import build_strata_pipeline_for_profile
    from src.universe_db import load_compiled_universe
    from benchmarks.process_telemetry import audit_cold_branch_static_defects

    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    pipe = build_strata_pipeline_for_profile(compiled, resolve_profile_spec("0"))
    u_idx = pipe._ensure_signature_index()

    # 1. Valid pygame.Rect.clamp_ip + case-insensitive runtime resolution in open-world J2
    ok_code = (
        "import pygame\n"
        "pygame.init()\n"
        "r = pygame.Rect(400, 300, 20, 20)\n"
        "b = pygame.Rect(0, 0, 800, 600)\n"
        "r.clamp_ip(b)\n"
        "pygame.quit()\n"
    )
    res_ok = pipe.language_driver.elaborate_code(
        ok_code,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=True,
    )
    assert res_ok.ok, f"Expected Rect.clamp_ip to pass J2, got {res_ok.refusal_kind}: {res_ok.diagnostics}"

    # 2. Cold-branch missing import `random` inside unexecuted collision branch MUST still be caught
    buggy_code = (
        "import pygame\n"
        "r = pygame.Rect(400, 300, 20, 20)\n"
        "f = pygame.Rect(200, 200, 20, 20)\n"
        "b = pygame.Rect(0, 0, 800, 600)\n"
        "r.clamp_ip(b)\n"
        "if r.colliderect(f):\n"
        "    f.x = random.randint(0, 780)\n"
    )
    audit = audit_cold_branch_static_defects(
        buggy_code,
        pipe.language_driver,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=True,
    )
    assert not audit["static_clean"]
    assert audit["has_undefined_name"]
    assert any("random" in d for d in audit["diagnostics"])


def test_open_world_runtime_class_resolution_case_insensitive_and_closed_strict():
    from src.config import resolve_profile_spec
    from src.profile_adapters import build_strata_pipeline_for_profile
    from src.universe_db import load_compiled_universe

    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    pipe = build_strata_pipeline_for_profile(compiled, resolve_profile_spec("0"))
    u_idx = pipe._ensure_signature_index()
    elab = pipe.language_driver.build_elaborator if hasattr(pipe.language_driver, "build_elaborator") else None
    del elab

    from src.drivers.python.bidirectional_elaborator import BidirectionalElaborator

    be = BidirectionalElaborator(u_idx, pipe.coercion_graph, pipe.lattice, unit_algebra=pipe.unit_algebra)
    resolved = be._resolve_runtime_class("pygame", "rect")
    assert isinstance(resolved, type) and resolved.__name__ == "Rect"

    # Closed-universe still rejects an undeclared method on Rect
    bad_closed = (
        "import pygame\n"
        "r = pygame.Rect(0, 0, 10, 10)\n"
        "r.nonexistent_strata_method()\n"
    )
    res_closed = pipe.language_driver.elaborate_code(
        bad_closed,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=False,
    )
    assert not res_closed.ok
    assert res_closed.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL"




def test_call_llama_resets_state_when_seed_provided():
    import threading
    from src.inference import _call_llama_chat_no_think

    class _DummyLLM:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "ok"}}]}

    dummy = _DummyLLM()
    _call_llama_chat_no_think(
        dummy,
        threading.Lock(),
        {"messages": [{"role": "user", "content": "hi"}], "seed": 42},
        disable_thinking_override=False,
    )
    assert dummy.reset_calls == 1

    _call_llama_chat_no_think(
        dummy,
        threading.Lock(),
        {"messages": [{"role": "user", "content": "hi"}]},
        disable_thinking_override=False,
    )
    assert dummy.reset_calls == 1


def test_open_world_module_submodule_callable_fallback_and_closed_strict():
    from src.config import resolve_profile_spec
    from src.profile_adapters import build_strata_pipeline_for_profile
    from src.universe_db import load_compiled_universe
    from benchmarks.process_telemetry import audit_cold_branch_static_defects

    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    pipe = build_strata_pipeline_for_profile(compiled, resolve_profile_spec("0"))
    u_idx = pipe._ensure_signature_index()

    valid_code = (
        "import pygame\n"
        "pygame.init()\n"
        "if not pygame.font.get_init():\n"
        "    pygame.font.init()\n"
        "f = pygame.font.Font(None, 24)\n"
        "pygame.quit()\n"
    )
    # 1. Passes open-world J2 and cold-branch static audit
    res_open = pipe.language_driver.elaborate_code(
        valid_code,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=True,
    )
    assert res_open.ok, f"Expected pygame.font.Font/get_init to pass open-world J2, got {res_open.refusal_kind}: {res_open.diagnostics}"
    audit = audit_cold_branch_static_defects(
        valid_code,
        pipe.language_driver,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=True,
    )
    assert audit["static_clean"], f"Expected clean cold-branch audit, got {audit['diagnostics']}"

    # 2. Hallucinated submodule function still rejected even in open-world mode
    bad_open = (
        "import pygame\n"
        "pygame.font.nonexistent_strata_fn()\n"
    )
    res_bad_open = pipe.language_driver.elaborate_code(
        bad_open,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=True,
    )
    assert not res_bad_open.ok
    assert res_bad_open.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL"

    # 3. Closed-universe still strictly rejects undeclared pygame.font.get_init
    res_closed = pipe.language_driver.elaborate_code(
        valid_code,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        allow_external_open_world=False,
    )
    assert not res_closed.ok
    assert res_closed.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL"


# ---------------------------------------------------------------------------
# Regression tests: P0-1, P0-2, P1-1, P1-2, P1-3 root-cause fixes
# ---------------------------------------------------------------------------
def test_residual_selector_demotes_import_only_stub():
    from src.pipeline.residual_selector import ResidualCandidate, VerifiedResidualSelector

    drv = PythonLanguageDriver()
    stub_code = "import numpy as np\nimport pandas as pd\n"
    real_code = "import numpy as np\nresult = np.arange(5)\n"
    assert not drv.has_executable_body(stub_code)
    assert drv.has_executable_body(real_code)
    assert not drv.has_executable_body("def task_func(x):\n    '''doc'''\n    pass\n", function_name="task_func")
    assert drv.has_executable_body("def task_func(x):\n    return x + 1\n", function_name="task_func")

    c_stub = ResidualCandidate(
        code=stub_code,
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=drv.has_executable_body(stub_code),
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
        mdl_cost=len(stub_code) * 1e-4,
    )
    c_real = ResidualCandidate(
        code=real_code,
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=drv.has_executable_body(real_code),
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
        mdl_cost=len(real_code) * 1e-4,
    )
    picked = VerifiedResidualSelector.select_best([c_stub, c_real])
    assert picked is not None and picked.code == real_code


def test_optional_none_tuple_return_accepted_in_j2_and_bcb_extractor():
    from benchmarks.external_bigcodebench import _normalize_bcb_return_carrier, extract_bcb_return_spec
    from src.config import resolve_profile_spec
    from src.profile_adapters import build_strata_pipeline_for_profile
    from src.universe_db import load_compiled_universe

    assert _normalize_bcb_return_carrier("Optional[plt.Axes]") == "Union[Axes, None]"
    arity, cars = extract_bcb_return_spec(
        "def task_func(x):\n"
        "    '''\n"
        "    Returns:\n"
        "        tuple: (pd.DataFrame, Optional[plt.Axes])\n"
        "    '''\n",
    )
    assert arity == 2
    assert "None" in cars[1]
    arity_p, cars_p = extract_bcb_return_spec(
        "def task_func(x):\n"
        "    '''\n"
        "    Returns:\n"
        "        DataFrame: result table.\n"
        "        Axes: plot axes or None if empty.\n"
        "    '''\n",
    )
    assert arity_p == 2
    assert "None" in cars_p[1]

    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    pipe = build_strata_pipeline_for_profile(compiled, resolve_profile_spec("0"))
    u_idx = pipe._ensure_signature_index()
    code = (
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "def task_func(flag):\n"
        "    df = pd.DataFrame({'a': [1, 2]})\n"
        "    if not flag:\n"
        "        return df, None\n"
        "    fig, ax = plt.subplots()\n"
        "    return df, ax\n"
    )
    res = pipe.language_driver.elaborate_code(
        code,
        universe_index=u_idx,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
        unit_algebra=pipe.unit_algebra,
        function_name="task_func",
        function_params=["flag"],
        expected_return_arity=2,
        expected_return_carriers=["DataFrame", "Axes"],
        allow_external_open_world=True,
    )
    assert res.ok, f"Expected multi-return None tuple to pass J2, got {res.refusal_kind}: {res.diagnostics}"


def test_retriever_rejects_object_slot_on_empty_env_entry():
    from src.morphism_retriever import MorphismRetriever, _PreparedTermQuery
    from src.intent_ir import IntentTerm
    from src.schema import MorphismSpec, SlotSpec

    getattr_op = MorphismSpec(
        morphism_id="PYTHON_GETATTR",
        module_name="python_core",
        docstring="Read a named attribute field from an object.",
        code_template="{out} = getattr({obj}, {attr})",
        dependencies=[],
        domain={
            "obj": SlotSpec(carrier="object", value_class="data", resource_mode="value", required=True),
            "attr": SlotSpec(carrier="str", value_class="literal", resource_mode="value", required=True),
        },
        codomain={"out": SlotSpec(carrier="any", value_class="data", resource_mode="value", required=True)},
    )
    ret = MorphismRetriever([getattr_op], lattice=CarrierLattice())
    prep = _PreparedTermQuery(
        term=IntentTerm(id="n1", kind="call", intent="read file", outputs=["v1"]),
        source_mode="slm_compiled",
        top_k=5,
        hint_mod="",
        strict_l="",
        allowed_l=None,
        requires_asset_slot=False,
        paths_clean=[],
        use_format_filter=False,
        query="read file",
        unique_q_tokens=["read", "file"],
        total_q_idf=2.0,
        is_entry_term=True,
        initial_env_carriers=(),
        unit_prereq_carriers=("bytes",),
    )
    assert not ret._is_morphism_type_feasible(getattr_op, prep)


def test_coalesce_pure_calls_merges_list_slot_and_subsumption():
    from src.categorical_planner import CandidateDerivation, DerivationStep
    from src.intent_ir import IntentTerm, ProgramTerm, TermArg
    from src.schema import MorphismSpec, SlotSpec
    from src.strata_pipeline import _coalesce_redundant_pure_calls

    m_fetch = MorphismSpec(
        morphism_id="EMP_FETCH",
        module_name="hr",
        docstring="Fetch employee fields.",
        code_template="{out} = emp.fetch(id={eid}, fields={fields})",
        dependencies=[],
        mutation_type="pure",
        effects=[],
        domain={
            "eid": SlotSpec(carrier="int", value_class="literal", resource_mode="value", required=True),
            "fields": SlotSpec(carrier="list[str]", value_class="literal", resource_mode="value", required=True),
        },
        codomain={"out": SlotSpec(carrier="dict", value_class="data", resource_mode="value", required=True)},
    )
    prog_list = ProgramTerm(
        raw_prompt="fetch personal info and job history",
        source_mode="slm_compiled",
        terms=[
            IntentTerm(
                id="n1", kind="call", intent="fetch personal info", outputs=["r1"],
                params={"eid": TermArg(value=345, provenance="prompt"), "fields": TermArg(value=["Personal Info"], provenance="prompt")},
            ),
            IntentTerm(
                id="n2", kind="call", intent="fetch job history", outputs=["r2"],
                params={"eid": TermArg(value=345, provenance="prompt"), "fields": TermArg(value=["Job History"], provenance="prompt")},
            ),
        ],
    )
    deriv_list = CandidateDerivation(
        total_cost=0.2,
        steps=(
            DerivationStep(intent_term_id="n1", kind="call", morphism_id="EMP_FETCH", morphism=m_fetch, is_coercion=False, codomain_sig=ObjectSignature(carrier="dict"), step_cost=0.1, output_var="r1", domain_wiring={}),
            DerivationStep(intent_term_id="n2", kind="call", morphism_id="EMP_FETCH", morphism=m_fetch, is_coercion=False, codomain_sig=ObjectSignature(carrier="dict"), step_cost=0.1, output_var="r2", domain_wiring={}),
        )
    )
    d_out, p_out, _ = _coalesce_redundant_pure_calls(deriv_list, prog_list, CarrierLattice())
    assert len(d_out.steps) == 1
    assert p_out.terms[0].params["fields"].value == ["Personal Info", "Job History"]

    m_era = MorphismSpec(
        morphism_id="GEO_ERA",
        module_name="geo",
        docstring="Get era.",
        code_template="{out} = geo.get_era(era_name={era_name}, calculate_years_ago={calc})",
        dependencies=[],
        mutation_type="pure",
        effects=[],
        domain={
            "era_name": SlotSpec(carrier="str", value_class="literal", resource_mode="value", required=True),
            "calc": SlotSpec(carrier="bool", value_class="literal", resource_mode="value", required=False),
        },
        codomain={"out": SlotSpec(carrier="dict", value_class="data", resource_mode="value", required=True)},
    )
    prog_sub = ProgramTerm(
        raw_prompt="get ice age era years ago",
        source_mode="slm_compiled",
        terms=[
            IntentTerm(
                id="n1", kind="call", intent="get era", outputs=["r1"],
                params={"era_name": TermArg(value="Ice age", provenance="prompt")},
            ),
            IntentTerm(
                id="n2", kind="call", intent="get era years ago", outputs=["r2"],
                params={"era_name": TermArg(value="Ice age", provenance="prompt"), "calc": TermArg(value=True, provenance="prompt")},
            ),
        ],
    )
    deriv_sub = CandidateDerivation(
        total_cost=0.2,
        steps=(
            DerivationStep(intent_term_id="n1", kind="call", morphism_id="GEO_ERA", morphism=m_era, is_coercion=False, codomain_sig=ObjectSignature(carrier="dict"), step_cost=0.1, output_var="r1", domain_wiring={}),
            DerivationStep(intent_term_id="n2", kind="call", morphism_id="GEO_ERA", morphism=m_era, is_coercion=False, codomain_sig=ObjectSignature(carrier="dict"), step_cost=0.1, output_var="r2", domain_wiring={}),
        )
    )
    d_sub, p_sub, _ = _coalesce_redundant_pure_calls(deriv_sub, prog_sub, CarrierLattice())
    assert len(d_sub.steps) == 1
    assert p_sub.terms[0].params["calc"].value is True

    # BFCL simple_90 pattern: schema_closed enum list slot coalescing
    prog_bfcl = ProgramTerm(
        raw_prompt="fetch personal info and job history for employee 345",
        source_mode="slm_compiled",
        terms=[
            IntentTerm(
                id="n1", kind="call", intent="fetch personal info", outputs=["r1"],
                params={"eid": TermArg(value=345, provenance="prompt"), "fields": TermArg(value=["Personal Info"], provenance="schema_closed")},
            ),
            IntentTerm(
                id="n2", kind="call", intent="fetch job history", outputs=["r2"],
                params={"eid": TermArg(value=345, provenance="prompt"), "fields": TermArg(value=["Job History"], provenance="schema_closed")},
            ),
        ],
    )
    deriv_bfcl = CandidateDerivation(
        total_cost=0.2,
        steps=(
            DerivationStep(intent_term_id="n1", kind="call", morphism_id="EMP_FETCH", morphism=m_fetch, is_coercion=False, codomain_sig=ObjectSignature(carrier="dict"), step_cost=0.1, output_var="r1", domain_wiring={}),
            DerivationStep(intent_term_id="n2", kind="call", morphism_id="EMP_FETCH", morphism=m_fetch, is_coercion=False, codomain_sig=ObjectSignature(carrier="dict"), step_cost=0.1, output_var="r2", domain_wiring={}),
        )
    )
    d_bfcl, p_bfcl, _ = _coalesce_redundant_pure_calls(deriv_bfcl, prog_bfcl, CarrierLattice())
    assert len(d_bfcl.steps) == 1
    assert p_bfcl.terms[0].params["fields"].value == ["Personal Info", "Job History"]


def test_empty_env_entry_hard_filters_infeasible_getattr():
    from src.intent_ir import IntentTerm
    from src.morphism_retriever import MorphismRetriever, _PreparedTermQuery
    from src.schema import MorphismSpec, SlotSpec

    getattr_op = MorphismSpec(
        morphism_id="PYTHON_GETATTR",
        module_name="python_core",
        docstring="Read a named attribute field from an object.",
        code_template="{out} = getattr({obj}, {attr})",
        dependencies=[],
        domain={
            "obj": SlotSpec(carrier="object", value_class="data", resource_mode="value", required=True),
            "attr": SlotSpec(carrier="str", value_class="literal", resource_mode="value", required=True),
        },
        codomain={"out": SlotSpec(carrier="any", value_class="data", resource_mode="value", required=True)},
    )
    read_bytes_op = MorphismSpec(
        morphism_id="PATH_READ_BYTES",
        module_name="pathlib",
        docstring="Read raw bytes from a file path.",
        code_template="{out} = open({fp}, 'rb').read()",
        dependencies=[],
        domain={
            "fp": SlotSpec(carrier="FilePath", value_class="external_asset", resource_mode="value", required=True),
        },
        codomain={"out": SlotSpec(carrier="bytes", value_class="data", resource_mode="value", required=True)},
    )
    ret = MorphismRetriever([getattr_op, read_bytes_op], lattice=CarrierLattice())
    prep = _PreparedTermQuery(
        term=IntentTerm(id="n1", kind="call", intent="read input.csv bytes", outputs=["v1"]),
        source_mode="slm_compiled",
        top_k=5,
        hint_mod="",
        strict_l="",
        allowed_l=None,
        requires_asset_slot=True,
        paths_clean=["input.csv"],
        use_format_filter=False,
        query="read input.csv bytes",
        unique_q_tokens=["read", "input", "bytes"],
        total_q_idf=3.0,
        is_entry_term=True,
        initial_env_carriers=(),
        unit_prereq_carriers=("bytes",),
    )
    assert not ret._is_morphism_type_feasible(getattr_op, prep)
    assert ret._is_morphism_type_feasible(read_bytes_op, prep)
    rows, err = ret._build_pool_from_dense_scores(prep, [0.9, 0.85])
    assert err is None and rows is not None
    mids = [r["mid"] for r in rows]
    assert "PATH_READ_BYTES" in mids
    assert "PYTHON_GETATTR" not in mids


def test_identity_shortcut_disables_logits_processor_and_has_contract_prompt():
    drv = PythonLanguageDriver()
    id_prompt = drv.build_identity_system_prompt()
    assert "exact function signature" in id_prompt.lower()
    src = (ROOT_DIR / "src" / "strata_pipeline.py").read_text(encoding="utf-8")
    assert "use_logits_processor=False" in src
