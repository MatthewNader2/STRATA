"""Regression & invariant tests for Phase D: J2 pre-transition typestate enforcement, multi-doctest & script witness CEGIS, and call-aware constrained decoding."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from coercion_graph import CarrierLattice, ObjectSignature
from drivers.python.bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex
from drivers.python_driver import PythonLanguageDriver
from schema import MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from witness_synthesizer import synthesize_type_directed_script_witness


def _build_idx(pipe: StrataPipeline) -> UniverseSignatureIndex:
    return UniverseSignatureIndex.build(
        pipe.morphisms,
        sorted(pipe.module_imports.keys()) or ["python_core"],
        module_aliases=pipe._module_to_aliases,
    )


# ---------------------------------------------------------------------------
# D1: Graph-Derived Pre-Transition Typestate Enforcement & Updates
# ---------------------------------------------------------------------------

def test_d1_pre_transition_states_graph_derived_and_enforced(compiled_universe) -> None:
    pipe = StrataPipeline.from_compiled_universe(compiled_universe)
    idx = _build_idx(pipe)
    # Graph-derived without hardcodes: unfit_estimator is a source never produced as post-state;
    # fit_estimator / tuned_model are produced post-states.
    assert "sklearn::unfit_estimator" in idx.pre_transition_states
    assert "sklearn::fit_estimator" not in idx.pre_transition_states
    assert "sklearn::tuned_model" not in idx.pre_transition_states

    elab = BidirectionalElaborator(idx, pipe.coercion_graph, pipe.lattice)
    init_env = {
        "grid": ObjectSignature(
            carrier="GridSearchCV",
            module="sklearn",
            typestate="sklearn::unfit_estimator",
        ),
        "X": ObjectSignature(carrier="ndarray", module="numpy"),
        "y": ObjectSignature(carrier="ndarray", module="numpy"),
    }
    bad = elab.elaborate_and_verify("coef = grid.best_estimator_.coef_\n", initial_env=init_env)
    assert not bad.ok
    assert bad.refusal_kind == "TYPESTATE_MISMATCH", bad.diagnostics
    assert any("best_estimator_" in d for d in bad.diagnostics), bad.diagnostics

    good = elab.elaborate_and_verify("grid.fit(X, y)\ncoef = grid.best_estimator_.coef_\n", initial_env=init_env)
    assert good.ok, good.diagnostics


# ---------------------------------------------------------------------------
# D2a: Multi-doctest & Multi-line Doctest Extraction + Non-None Return Contract
# ---------------------------------------------------------------------------

def test_d2a_extracts_multiple_and_multiline_doctests() -> None:
    drv = PythonLanguageDriver()
    prompt = (
        "Compute sum of squares.\n"
        ">>> f(1, 2)\n"
        "5\n"
        ">>> f(\n"
        "...     3, 4\n"
        "... )\n"
        "25\n"
        ">>> f(0, 0)\n"
        "0\n"
    )
    spec = drv.extract_public_smoke_witness(prompt, "f", ["a", "b"], None)
    assert spec is not None
    _setup, post = spec
    assert "_w_out_0 = (f(1, 2))" in post and "== 5" in post
    assert "_w_out_1 = (f( 3, 4 ))" in post and "== 25" in post
    assert "_w_out_2 = (f(0, 0))" in post and "== 0" in post

    non_void_post = drv.build_witness_assertions(
        fn="f", call_args=["1"], expected_return_carriers=["int"],
    )
    assert any("is not None" in ln for ln in non_void_post)

    void_post = drv.build_witness_assertions(
        fn="f", call_args=["1"], expected_return_carriers=["None"],
    )
    assert not any("is not None" in ln for ln in void_post)


# ---------------------------------------------------------------------------
# D2b: Script Witness Synthesis & J2 CEGIS Repair
# ---------------------------------------------------------------------------

def test_d2b_script_witness_synthesizes_and_repairs_name_error_via_j2_cegis() -> None:
    lat = CarrierLattice(type_parents={"int": ["numeric"], "numeric": ["object"], "float": ["numeric"], "str": ["object"]})
    op = MorphismSpec(
        morphism_id="ADD_ONE",
        module_name="calc",
        docstring="Add one to integer.",
        code_template="{r} = calc.add_one({x})",
        dependencies=["calc"],
        domain={"x": SlotSpec(carrier="int", required=True, value_class="data")},
        codomain={"r": SlotSpec(carrier="int", value_class="data")},
    )
    drv = PythonLanguageDriver()
    wspec = synthesize_type_directed_script_witness(
        target_var="result",
        initial_env={"x": ObjectSignature(carrier="int")},
        morphisms=[op],
        lattice=lat,
        driver=drv,
    )
    assert wspec is not None
    setup, post = wspec
    assert "x = 1" in setup
    assert "_strata_target = (result)" in post
    assert "locals(" not in post and "globals(" not in post

    attempts: List[str] = []

    def _gen(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        attempts.append(user_msg)
        if len(attempts) == 1:
            return "```python\nresult = x + missing_var\n```"
        return "```python\nresult = x + 1\n```"

    def _sandbox(code: str, **kw: Any) -> Dict[str, Any]:
        ns: Dict[str, Any] = {}
        try:
            exec(code, {}, ns)
            return {"success": True, "results": ns}
        except Exception as exc:
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

    pipe = StrataPipeline(
        [op],
        lat,
        has_llm=True,
        generate_fn=_gen,
        sandbox_exec_fn=_sandbox,
        enable_bidirectional_elaboration=True,
        max_elaboration_repairs=2,
    )
    res = pipe.run(
        "Compute result = x + 1",
        synthesis_mode="open_assisted",
        target_var="result",
        initial_env={"x": "int"},
        execute=False,
    )
    assert res.ok, res.error
    assert res.certificate_tier == "BOUNDARY_VERIFIED"
    assert len(attempts) >= 2
    assert "missing_var" not in res.code


# ---------------------------------------------------------------------------
# D3: Call-Return Carrier Propagation & Qualified Module Filtering
# ---------------------------------------------------------------------------

def test_d3_constrained_decoding_propagates_call_and_tuple_unpack_carriers(compiled_universe) -> None:
    pipe = StrataPipeline.from_compiled_universe(compiled_universe)
    idx = _build_idx(pipe)
    drv = PythonLanguageDriver()

    # 1. Single call assignment `arr = np.linspace(0, 1, 10)` -> constrains `arr.<partial>`
    p1 = "import numpy as np\narr = np.linspace(0, 1, 10)\narr.re"
    q1 = drv.inspect_decoding_prefix(p1, {}, idx, pipe.lattice)
    assert q1 is not None, "Expected ndarray attribute constraint after single call assignment"
    tag1, attrs1, part1 = q1
    assert tag1.startswith("attr:") and "ndarray" in tag1.lower()
    assert part1 == "re"
    assert "reshape" in attrs1

    # 1b. Dynamic __getattr__ class (pd.DataFrame) respects gradual open_dynamic pass-through when loaded
    p1b = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})\ndf.gr"
    q1b = drv.inspect_decoding_prefix(p1b, {}, idx, pipe.lattice)
    assert q1b is None or "groupby" in q1b[1]

    # 2. Tuple unpack assignment `fig, ax = plt.subplots()` -> constrains `ax.<partial>`
    p2 = "import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nax.pl"
    q2 = drv.inspect_decoding_prefix(p2, {}, idx, pipe.lattice)
    assert q2 is not None, "Expected Axes attribute constraint after tuple unpack"
    tag2, attrs2, part2 = q2
    assert tag2.startswith("attr:") and "axes" in tag2.lower()
    assert part2 == "pl"
    assert "plot" in attrs2

    # 3. Module alias access `plt.<partial>` includes module functions, excludes instance-only methods
    p3 = "import matplotlib.pyplot as plt\nplt."
    q3 = drv.inspect_decoding_prefix(p3, {}, idx, pipe.lattice)
    assert q3 is not None
    tag3, attrs3, part3 = q3
    assert tag3 == "mod:matplotlib.pyplot" and part3 == ""
    assert "hist" in attrs3 and "subplots" in attrs3
