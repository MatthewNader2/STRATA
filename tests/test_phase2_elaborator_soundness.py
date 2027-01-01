"""Phase 2 micro-tests: Judgment 2 (BidirectionalElaborator) soundness,
overload/kwarg/invariant checks, non-nullable None return, static attribute-read
and uninitialized typestate checks, honest Certificate Lattice, and gradual
Dynamic -> Verified schema guards."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex
from categorical_planner import DerivationStep
from coercion_graph import CoercionSubcategory, ObjectSignature
from derivation_lowerer import lower_and_emit
from drivers import ExternalCommandDriver
from intent_ir import IntentTerm, ProgramTerm
from schema import LanguageSpec, MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice, PropertyLawSpec


def _load_manifest(name: str) -> Dict[str, Any]:
    return json.loads((ROOT / "modules" / f"{name}.json").read_text(encoding="utf-8"))


def _slot(
    carrier: str,
    *,
    value_class: str = "data",
    required: bool = True,
    invariants: Optional[List[str]] = None,
    properties: Optional[Dict[str, Any]] = None,
    property_polymorphic: bool = False,
) -> SlotSpec:
    return SlotSpec(
        carrier=carrier,
        typestate="any",
        value_class=value_class,
        required=required,
        invariants=invariants or [],
        properties=properties or {},
        property_polymorphic=property_polymorphic,
        description="",
    )


def test_elaborator_emits_type_mismatch_on_uncoercible_args_and_kwargs() -> None:
    m_op = MorphismSpec(
        morphism_id="MATH_SCALE",
        module_name="math_mod",
        docstring="Scale integer value by positive alpha.",
        code_template="{out} = math_scale({x}, alpha={alpha})",
        dependencies=[],
        domain={
            "x": _slot("int", value_class="data"),
            "alpha": _slot("float", value_class="literal", invariants=["gt:0"]),
        },
        codomain={"out": _slot("float", value_class="data")},
        primary_codomain_slot="out",
        effects=[],
        mutation_type="pure",
    )
    lattice = CarrierLattice(type_parents={"int": ["object"], "str": ["object"], "float": ["object"]})
    sig_idx = UniverseSignatureIndex.build([m_op], loaded_modules=["math_mod"])
    elab = BidirectionalElaborator(sig_idx, CoercionSubcategory(edges=[], lattice=lattice), lattice)

    # Positional incompatible carrier (`str` -> `int`) with no coercion -> TYPE_MISMATCH
    res_pos = elab.elaborate_and_verify("r = math_scale('oops', alpha=2.0)")
    assert not res_pos.ok
    assert any("TYPE_MISMATCH" in d or res_pos.refusal_kind == "TYPE_MISMATCH" for d in [res_pos.refusal_kind or ""])
    assert any("Positional argument 0" in d for d in res_pos.diagnostics)

    # Keyword incompatible carrier (`str` -> `int`) -> TYPE_MISMATCH
    res_kw = elab.elaborate_and_verify("r = math_scale(x='oops', alpha=2.0)")
    assert not res_kw.ok
    assert any("Keyword argument 'x'" in d for d in res_kw.diagnostics)

    # Keyword refinement invariant violation (`alpha=-1.0`, gt:0) -> REFINEMENT_VIOLATION
    res_inv_kw = elab.elaborate_and_verify("r = math_scale(5, alpha=-1.0)")
    assert not res_inv_kw.ok
    assert res_inv_kw.refusal_kind == "REFINEMENT_VIOLATION" or any("invariant" in d.lower() for d in res_inv_kw.diagnostics)

    # Positional refinement invariant violation (no `({slot}` template substring dependency!)
    m_pos_inv = MorphismSpec(
        morphism_id="POS_ONLY_INV",
        module_name="math_mod",
        docstring="Op with second positional invariant.",
        code_template="{out} = pos_inv({a}, {b})",
        dependencies=[],
        domain={
            "a": _slot("int", value_class="data"),
            "b": _slot("float", value_class="literal", invariants=["gt:0"]),
        },
        codomain={"out": _slot("float", value_class="data")},
        primary_codomain_slot="out",
        effects=[],
        mutation_type="pure",
    )
    sig_idx2 = UniverseSignatureIndex.build([m_pos_inv], loaded_modules=["math_mod"])
    elab2 = BidirectionalElaborator(sig_idx2, CoercionSubcategory(edges=[], lattice=lattice), lattice)
    res_inv_pos = elab2.elaborate_and_verify("r = pos_inv(3, -5.0)")
    assert not res_inv_pos.ok
    assert res_inv_pos.refusal_kind == "REFINEMENT_VIOLATION"


def test_elaborator_catches_invalid_runtime_kwarg_on_receiver() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    mods = [_load_manifest("python_core"), _load_manifest("numpy"), _load_manifest("pandas"), _load_manifest("matplotlib")]
    morphs = [MorphismSpec(**m) for mod in mods for m in mod.get("morphisms", [])]
    type_parents: Dict[str, List[str]] = {}
    for mod in mods:
        for k, v in (mod.get("type_parents") or {}).items():
            type_parents[k] = list(v) if isinstance(v, list) else [str(v)]
    lattice = CarrierLattice(type_parents=type_parents)
    sig_idx = UniverseSignatureIndex.build(morphs, loaded_modules=[mod["module"] for mod in mods])
    elab = BidirectionalElaborator(sig_idx, CoercionSubcategory(edges=[], lattice=lattice), lattice)

    # BigCodeBench_138 repro: Series.value_counts(subset=...) rejected via overload / runtime kwarg check
    code_bad = (
        "import pandas as pd\n"
        "def task_func(df, letters):\n"
        "    s = df['Letters']\n"
        "    return s.value_counts(subset=letters, normalize=False)\n"
    )
    res_bad = elab.elaborate_and_verify(
        code_bad,
        initial_env={"df": ObjectSignature(carrier="DataFrame", module="pandas"), "letters": ObjectSignature(carrier="list")},
        function_name="task_func",
        function_params=["df", "letters"],
        is_function_body=False,
    )
    assert not res_bad.ok
    assert any("subset" in d for d in res_bad.diagnostics), res_bad.diagnostics

    # Direct typed Series receiver catches unexpected kwarg 'subset' as INVALID_KWARG via live signature inspection
    res_ser_kw = elab.elaborate_and_verify(
        "def task_func(s, letters):\n    return s.value_counts(subset=letters, normalize=False)\n",
        initial_env={"s": ObjectSignature(carrier="Series", module="pandas"), "letters": ObjectSignature(carrier="list")},
        function_name="task_func",
        function_params=["s", "letters"],
        is_function_body=False,
    )
    assert not res_ser_kw.ok
    assert any("subset" in d and "Unexpected keyword argument" in d for d in res_ser_kw.diagnostics), res_ser_kw.diagnostics

    # ax.plot(x, label='ok') accepts **kwargs -> must pass cleanly
    code_ok = (
        "import matplotlib.pyplot as plt\n"
        "def plot_fn(x):\n"
        "    fig, ax = plt.subplots()\n"
        "    ax.plot(x, label='ok')\n"
        "    return ax\n"
    )
    res_ok = elab.elaborate_and_verify(
        code_ok,
        initial_env={"x": ObjectSignature(carrier="list")},
        function_name="plot_fn",
        function_params=["x"],
        is_function_body=False,
    )
    assert res_ok.ok, res_ok.diagnostics


def test_elaborator_rejects_non_nullable_none_return() -> None:
    mods = [_load_manifest("python_core"), _load_manifest("pandas")]
    morphs = [MorphismSpec(**m) for mod in mods for m in mod.get("morphisms", [])]
    lattice = CarrierLattice(type_parents={"DataFrame": ["object"]})
    sig_idx = UniverseSignatureIndex.build(morphs, loaded_modules=["python_core", "pandas"])
    elab = BidirectionalElaborator(sig_idx, CoercionSubcategory(edges=[], lattice=lattice), lattice)

    src = "def f(x):\n    return None\n"
    res_bad = elab.elaborate_and_verify(
        src,
        function_name="f",
        function_params=["x"],
        expected_return_carriers=["DataFrame"],
        is_function_body=False,
    )
    assert not res_bad.ok
    assert res_bad.refusal_kind == "RETURN_TYPE_MISMATCH"

    res_ok = elab.elaborate_and_verify(
        src,
        function_name="f",
        function_params=["x"],
        expected_return_carriers=["Optional[DataFrame]"],
        is_function_body=False,
    )
    assert res_ok.ok, res_ok.diagnostics


def test_elaborator_catches_module_attr_and_unfitted_typestate_attr() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    mods = [_load_manifest("python_core"), _load_manifest("numpy"), _load_manifest("sklearn")]
    morphs = [MorphismSpec(**m) for mod in mods for m in mod.get("morphisms", [])]
    type_parents: Dict[str, List[str]] = {}
    state_parents: Dict[str, List[str]] = {}
    for mod in mods:
        for k, v in (mod.get("type_parents") or {}).items():
            type_parents[k] = list(v) if isinstance(v, list) else [str(v)]
        for k, v in (mod.get("state_parents") or {}).items():
            state_parents[k] = list(v) if isinstance(v, list) else [str(v)]
    lattice = CarrierLattice(type_parents=type_parents, state_parents=state_parents)
    sig_idx = UniverseSignatureIndex.build(morphs, loaded_modules=[mod["module"] for mod in mods])
    elab = BidirectionalElaborator(sig_idx, CoercionSubcategory(edges=[], lattice=lattice), lattice)

    # 1. ds1000_pandas_197 repro: np.NAN rejected statically (only when removed in NumPy 2.x)
    import numpy as np
    if not hasattr(np, "NAN"):
        r_nan_bad = elab.elaborate_and_verify("import numpy as np\nx = np.NAN\n")
        assert not r_nan_bad.ok
        assert any("np.NAN" in d for d in r_nan_bad.diagnostics), r_nan_bad.diagnostics
    r_nan_ok = elab.elaborate_and_verify("import numpy as np\nx = np.nan\n")
    assert r_nan_ok.ok, r_nan_ok.diagnostics

    # 2. ds1000_sklearn_862 repro: bare KMeans(...).cluster_centers_ rejected statically
    r_unfit = elab.elaborate_and_verify(
        "from sklearn.cluster import KMeans\n"
        "def run_km(X):\n"
        "    km = KMeans(n_clusters=2, random_state=0)\n"
        "    return km.cluster_centers_\n",
        initial_env={"X": ObjectSignature(carrier="ndarray", module="numpy")},
        function_name="run_km",
        function_params=["X"],
    )
    assert not r_unfit.ok
    assert r_unfit.refusal_kind == "TYPESTATE_MISMATCH" or any("cluster_centers_" in d for d in r_unfit.diagnostics), r_unfit.diagnostics

    # Pre-transition init parameter attribute `km.n_clusters` passes cleanly
    r_param_ok = elab.elaborate_and_verify(
        "from sklearn.cluster import KMeans\n"
        "def run_km(X):\n"
        "    km = KMeans(n_clusters=2, random_state=0)\n"
        "    return km.n_clusters\n",
        initial_env={"X": ObjectSignature(carrier="ndarray", module="numpy")},
        function_name="run_km",
        function_params=["X"],
    )
    assert r_param_ok.ok, r_param_ok.diagnostics

    # After `.fit(X)`, `km.cluster_centers_` passes cleanly
    r_fit_ok = elab.elaborate_and_verify(
        "from sklearn.cluster import KMeans\n"
        "def run_km(X):\n"
        "    km = KMeans(n_clusters=2, random_state=0)\n"
        "    km.fit(X)\n"
        "    return km.cluster_centers_\n",
        initial_env={"X": ObjectSignature(carrier="ndarray", module="numpy")},
        function_name="run_km",
        function_params=["X"],
    )
    assert r_fit_ok.ok, r_fit_ok.diagnostics


def test_honest_certificate_lattice_and_no_waived_intrinsic_witness_crash() -> None:
    # 1. ExternalCommandDriver returns SYNTAX_ONLY, never BOUNDARY_VERIFIED
    ext_spec = LanguageSpec(name="mocklang", file_extension=".ml", ast_backend="external", line_comment="//")
    ext_drv = ExternalCommandDriver(ext_spec)
    ext_out = ext_drv.elaborate_code(
        "```mocklang\nlet x = 1\n```",
        universe_index=None,
        coercion_graph=None,
        lattice=None,
    )
    assert ext_out.ok
    assert ext_out.certificate_tier == "SYNTAX_ONLY"

    # 2. Opt-in open-world external import -> OPEN_WORLD_UNVERIFIED; default closed-world -> refused
    mods = [_load_manifest("python_core"), _load_manifest("numpy")]
    morphs = [MorphismSpec(**m) for mod in mods for m in mod.get("morphisms", [])]
    lattice = CarrierLattice(type_parents={"ndarray": ["object"]})
    sig_idx = UniverseSignatureIndex.build(morphs, loaded_modules=["python_core", "numpy"])
    elab = BidirectionalElaborator(sig_idx, CoercionSubcategory(edges=[], lattice=lattice), lattice)

    ext_code = "import some_unloaded_pkg\nx = some_unloaded_pkg.do_work(1)\n"
    res_closed = elab.elaborate_and_verify(ext_code, allow_external_open_world=False)
    assert not res_closed.ok
    assert res_closed.refusal_kind == "UNAVAILABLE_DOMAIN"

    res_open = elab.elaborate_and_verify(ext_code, allow_external_open_world=True)
    assert res_open.ok
    assert res_open.certificate_tier == "OPEN_WORLD_UNVERIFIED"
    assert res_open.used_open_world_external is True

    # 3. Synthetic witness raising intrinsic TypeError/ZeroDivisionError on final attempt MUST refuse WITNESS_FAILED
    pipe = StrataPipeline.from_modules(
        mods,
        has_llm=True,
        embed_fn=lambda texts, **_k: [[1.0, 0.0] for _ in texts],
        generate_fn=lambda _u, _sch=None, _s="": "```python\ndef broken_fn(x):\n    return x / 0\n```",
        sandbox_exec_fn=lambda _c, **_kw: {"success": False, "error": "ZeroDivisionError: division by zero"},
    )
    res_w = pipe.run(
        "write broken_fn(x) using numpy",
        function_name="broken_fn",
        function_params=["x"],
        synthesis_mode="open_assisted",
    )
    assert not res_w.ok
    assert res_w.refusal_kind == "WITNESS_FAILED", f"Expected WITNESS_FAILED, got {res_w.refusal_kind}: {res_w.error}"


def test_gradual_schema_guard_emitted_at_dynamic_to_verified_boundary() -> None:
    m_req = MorphismSpec(
        morphism_id="REQUIRE_COLS",
        module_name="tbl_mod",
        docstring="Consume a verified table requiring columns X and Y.",
        code_template="{out} = consume({tbl})",
        dependencies=[],
        domain={
            "tbl": _slot(
                "Table",
                value_class="data",
                properties={"columns": ["X", "Y"]},
                property_polymorphic=False,
            ),
        },
        codomain={"out": _slot("Table", value_class="data")},
        primary_domain_slot="tbl",
        primary_codomain_slot="out",
        effects=[],
        mutation_type="pure",
    )
    prog = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="consume dynamic table",
        initial_context={"raw_tbl": "any"},
        terms=[
            IntentTerm(id="t1", kind="call", intent="consume", inputs=["raw_tbl"], outputs=["o1"]),
            IntentTerm(id="t2", kind="call", intent="consume", inputs=["raw_tbl"], outputs=["o2"]),
        ],
        deliverable="o2",
    )
    from categorical_planner import CandidateDerivation
    deriv = CandidateDerivation(
        steps=(
            DerivationStep(
                intent_term_id="t1",
                morphism=m_req,
                morphism_id="REQUIRE_COLS",
                is_coercion=False,
                domain_wiring={"tbl": "raw_tbl"},
                output_var="o1",
                codomain_sig=ObjectSignature(carrier="Table", module="tbl_mod"),
                step_cost=0.0,
            ),
            DerivationStep(
                intent_term_id="t2",
                morphism=m_req,
                morphism_id="REQUIRE_COLS",
                is_coercion=False,
                domain_wiring={"tbl": "raw_tbl"},
                output_var="o2",
                codomain_sig=ObjectSignature(carrier="Table", module="tbl_mod"),
                step_cost=0.0,
            ),
        ),
        total_cost=0.0,
    )
    lattice = CarrierLattice(
        type_parents={"Table": ["object"]},
        property_schema={"columns": PropertyLawSpec(law="superset_of")},
    )
    from language_backend import PythonASTBackend
    lres = lower_and_emit(deriv, prog, language_backend=PythonASTBackend(None), lattice=lattice)
    assert lres.ok, lres.error
    # Guard emitted ONCE for raw_tbl before first use, not duplicated on second use
    assert lres.code.count("KeyError") == 1, lres.code
    assert "'X'" in lres.code and "'Y'" in lres.code
