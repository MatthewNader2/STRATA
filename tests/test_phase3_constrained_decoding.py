"""Phase 3 micro-tests: constrained decoding, LogitsProcessorList contract, incremental prefix buffer, and driver module-alias masking."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from bidirectional_elaborator import UniverseSignatureIndex
from coercion_graph import CarrierLattice
from constrained_decoder import (
    DEFAULT_GRAMMAR_ENGINE,
    StructuredGrammarEngine,
    TypeConstraintOracle,
    _llm_vocab_cache_key,
    build_llama_type_constrained_processor,
)
from drivers.python_driver import PythonLanguageDriver
import inference as inf_mod


def test_llama_logits_processor_is_iterable_and_callable_with_llama_cpp():
    class _DummyLLM:
        model_path = "/tmp/phase3_iter_dummy.gguf"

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
    # Must be iterable for llama_cpp ctypes loop AND callable directly.
    assert len(list(proc)) == 1
    assert callable(proc)
    assert hasattr(proc, "masker")

    s0 = np.zeros(5, dtype=np.float32)
    out0 = proc(np.array([4, 4], dtype=np.int32), s0)
    assert np.all(np.isfinite(out0))
    out1 = proc(np.array([4, 4, 0], dtype=np.int32), s0)
    assert np.isfinite(out1[1])
    assert np.isneginf(out1[2])

    # _generate_llama_with_optional_schema must normalize a bare callable into a list/LogitsProcessorList.
    captured = {}

    class _FakeLlama:
        def create_chat_completion(self, messages, logits_processor=None, **kwargs):
            captured["logits_processor"] = logits_processor
            return {"choices": [{"message": {"content": "ok"}}]}

    out_txt = inf_mod._generate_llama_with_optional_schema(
        _FakeLlama(),
        threading.Lock(),
        [{"role": "user", "content": "hi"}],
        {},
        None,
        logits_processor=lambda ids, scores: scores,
    )
    assert out_txt == "ok"
    lp_arg = captured["logits_processor"]
    assert lp_arg is not None
    assert len(list(lp_arg)) == 1
    assert callable(lp_arg[0])


def test_incremental_prefix_buffer_preserves_context_past_160_tokens_and_resets():
    # Tokens: 0="import numpy as np\n", 1="a = 1\n", 2="x = np.", 3="nan", 4="NAN", 5="p"
    table = {0: "import numpy as np\n", 1: "a = 1\n", 2: "x = np.", 3: "nan", 4: "NAN", 5: "p"}

    class _DummyLLM:
        model_path = "/tmp/phase3_buf_dummy.gguf"

        def n_vocab(self):
            return len(table)

        def detokenize(self, ids):
            return "".join(table.get(i, "") for i in ids).encode("utf-8")

    sig_index = UniverseSignatureIndex.build(
        morphisms=[],
        loaded_modules=["numpy"],
        module_aliases={"numpy": ["np"]},
    )
    oracle = TypeConstraintOracle(
        PythonLanguageDriver(),
        {},
        sig_index,
        CarrierLattice(type_parents={}),
    )

    proc = build_llama_type_constrained_processor(_DummyLLM(), oracle)
    assert proc is not None
    scores = np.zeros(len(table), dtype=np.float32)

    # Step 0 captures prompt offset (2 prompt tokens).
    proc(np.array([5, 5], dtype=np.int32), scores)
    # Generate `import numpy as np\n` + 200 filler lines + `x = np.`.
    ids = [5, 5, 0] + [1] * 200
    proc(np.array(ids, dtype=np.int32), scores)
    out = proc(np.array(ids + [2], dtype=np.int32), scores)
    # With full prefix preserved past 160 tokens, `np` alias resolves to `mod:numpy`,
    # allowing `nan` while masking removed `NAN` (NumPy 2.x).
    full_q = oracle.allowed_next_symbols("import numpy as np\n" + "a = 1\n" * 200 + "x = np.")
    assert full_q is not None and full_q[0] == "mod:numpy"
    assert "nan" in full_q[1]
    assert np.isfinite(out[3])
    if "NAN" not in full_q[1]:
        assert np.isneginf(out[4])

    # A fresh processor built for a retry resets base_len cleanly for a shorter prompt.
    proc_retry = build_llama_type_constrained_processor(_DummyLLM(), oracle)
    assert proc_retry is not None
    assert proc_retry.masker is proc.masker  # Reuses cached vocab masker
    proc_retry(np.array([5], dtype=np.int32), scores)
    out_r = proc_retry(np.array([5, 0, 2], dtype=np.int32), scores)
    assert np.isfinite(out_r[3])
    if "NAN" not in full_q[1]:
        assert np.isneginf(out_r[4])


def test_vocab_masker_cache_no_id_collision():
    class _LLM_A:
        model_path = "/tmp/model_same.gguf"

        def n_vocab(self):
            return 4

        def detokenize(self, ids):
            return ["a", "b", "c", "d"][ids[0]].encode("utf-8")

    class _LLM_B:
        model_path = "/tmp/model_same.gguf"

        def n_vocab(self):
            return 4

        def detokenize(self, ids):
            return ["w", "x", "y", "z"][ids[0]].encode("utf-8")

    k_a = _llm_vocab_cache_key(_LLM_A())
    k_b = _llm_vocab_cache_key(_LLM_B())
    assert k_a is not None and k_b is not None
    assert k_a != k_b


def test_python_driver_core_value_methods_list_does_not_crash_and_module_alias_masking():
    # LanguageSpec.core_value_methods is a List[str], NOT a dict.
    backend = SimpleNamespace(spec=SimpleNamespace(core_value_methods=["custom_safe_op"]))
    drv = PythonLanguageDriver()
    drv._backend = backend  # type: ignore[attr-defined]
    drv.backend = backend  # type: ignore[attr-defined]

    class _StubIndex:
        allowed_import_roots = {"numpy"}
        core_stdlib_modules = {"math"}
        import_root_to_modules = {"numpy": {"numpy"}}
        alias_to_module = {"np": "numpy"}
        symbol_to_morphisms = {}

    lat = CarrierLattice(type_parents={})
    # 1. Unknown manifest-only carrier with list core_value_methods must NOT raise AttributeError.
    q_val = drv.inspect_decoding_prefix(
        "y = obj.cu",
        {"obj": SimpleNamespace(carrier="OpaqueCustomType")},
        _StubIndex(),
        lat,
    )
    assert q_val is not None
    assert "custom_safe_op" in q_val[1]
    assert q_val[2] == "cu"

    # 2. Module alias access (`np.NA`) must constrain to `mod:numpy` attrs.
    q_mod = drv.inspect_decoding_prefix(
        "import numpy as np\nx = np.NA",
        {},
        _StubIndex(),
        lat,
    )
    assert q_mod is not None
    assert q_mod[0] == "mod:numpy"
    assert "nan" in q_mod[1]
    assert q_mod[2] == "NA"


def test_structured_grammar_engine_single_source_and_honest_backend():
    eng_auto = StructuredGrammarEngine(backend="auto")
    eng_xg = StructuredGrammarEngine(backend="xgrammar")
    assert eng_auto.active_backend == "llama_gbnf"
    assert eng_xg.active_backend == "llama_gbnf"

    s1 = {"type": "object", "title": "A", "properties": {"x": {"type": "string", "description": "d1"}}}
    s2 = {"type": "object", "title": "B", "properties": {"x": {"type": "string", "description": "d2"}}}
    assert inf_mod._canonicalize_schema_for_grammar(s1) == StructuredGrammarEngine.canonicalize_schema(s2)

    # Clear & verify inference delegates to DEFAULT_GRAMMAR_ENGINE cache stats.
    inf_mod.clear_gbnf_grammar_cache()
    assert DEFAULT_GRAMMAR_ENGINE.stats()["size"] == 0
    assert inf_mod.get_gbnf_grammar_cache_stats() == {"hits": 0, "misses": 0, "size": 0}
