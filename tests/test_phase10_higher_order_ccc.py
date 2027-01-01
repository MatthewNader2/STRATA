from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from certificates import verify_certificate
from intent_ir import IntentTerm, ProgramTerm, TermArg
from strata_pipeline import StrataPipeline
from type_system import (
    CarrierLattice,
    exponential_nesting_depth,
    exponential_order,
    format_exponential_carrier,
    instantiate_exponential,
    parse_exponential_carrier,
)


def test_exponential_parsing_order_nesting_and_substitution():
    # Right-associative curried arrows.
    curried = parse_exponential_carrier("int -> float -> str")
    assert curried is not None
    assert curried.param_carriers == ("int",)
    assert curried.return_carrier == "float -> str"
    assert exponential_order("int") == 0
    assert exponential_order("int -> float") == 1
    assert exponential_order("int -> float -> str") == 1
    assert exponential_order("(int -> float) -> str") == 2
    assert exponential_order("((int -> float) -> str) -> bool") == 3
    assert exponential_order("(((int -> float) -> str) -> bool) -> int") == 4
    assert exponential_nesting_depth("int") == 0
    assert exponential_nesting_depth("int -> float") == 1
    assert exponential_nesting_depth("(int -> float) -> str") == 2
    assert exponential_nesting_depth("((int -> float) -> str) -> bool") == 3

    # Recursive substitution across nested arrows and generic brackets.
    ho = parse_exponential_carrier("(A -> B) -> Result<Vec<B>, E>")
    assert ho is not None
    inst = instantiate_exponential(ho, {"A": "i32", "B": "String", "E": "IoError"})
    assert format_exponential_carrier(inst) == "(i32 -> String) -> Result<Vec<String>, IoError>"


def test_kth_order_polarity_flipping_subtyping():
    # Dog <: Animal
    lat = CarrierLattice(type_parents={"Dog": {"Animal"}})

    # Order 0 (covariant): Dog <: Animal, Animal </: Dog
    assert lat.is_subtype("Dog", "Animal") is True
    assert lat.is_subtype("Animal", "Dog") is False

    # Order 1 (domain contravariant, codomain covariant):
    # (Animal -> Dog) <: (Dog -> Animal)
    assert lat.is_subtype("Animal -> Dog", "Dog -> Animal") is True
    assert lat.is_subtype("Dog -> Animal", "Animal -> Dog") is False

    # Order 2 (domain flipped twice => covariant in inner arg!):
    # ((Dog -> int) -> int) <: ((Animal -> int) -> int)
    assert lat.is_subtype("(Dog -> int) -> int", "(Animal -> int) -> int") is True
    assert lat.is_subtype("(Animal -> int) -> int", "(Dog -> int) -> int") is False

    # Order 3 (domain flipped three times => contravariant in innermost arg!):
    # (((Animal -> int) -> int) -> int) <: (((Dog -> int) -> int) -> int)
    assert lat.is_subtype("((Animal -> int) -> int) -> int", "((Dog -> int) -> int) -> int") is True
    assert lat.is_subtype("((Dog -> int) -> int) -> int", "((Animal -> int) -> int) -> int") is False


def _python_ccc_manifest() -> dict:
    return {
        "module": "py_ccc",
        "version": "1.0.0",
        "is_core": True,
        "language_spec": {
            "name": "python",
            "file_extension": ".py",
            "ast_backend": "python_ast",
            "driver": "python",
            "lambda_template": "lambda {params}: {body}",
        },
        "types": {
            "any": {"parent": None, "kind": "top"},
            "int": {"parent": "any"},
            "str": {"parent": "any"},
            "Handle": {"parent": "any"},
            "void": {"parent": "any", "kind": "void"},
        },
        "morphisms": [
            {
                "morphism_id": "DOUBLE",
                "module_name": "py_ccc",
                "docstring": "Double an integer value.",
                "code_template": "{out} = ({x}) * 2",
                "domain": {"x": {"carrier": "int", "slot_role": "data_input"}},
                "codomain": {"out": {"carrier": "int", "slot_role": "data_output"}},
            },
            {
                "morphism_id": "APPLY_INT",
                "module_name": "py_ccc",
                "docstring": "Apply a first-order callback int -> int to an integer.",
                "code_template": "{out} = ({cb})({val})",
                "domain": {
                    "cb": {"carrier": "int -> int", "slot_role": "functional_operator"},
                    "val": {"carrier": "int", "value_class": "literal", "slot_role": "config"},
                },
                "codomain": {"out": {"carrier": "int", "slot_role": "data_output"}},
            },
            {
                "morphism_id": "APPLY_HO",
                "module_name": "py_ccc",
                "docstring": "Apply a 2nd-order combinator (int -> int) -> int to a function.",
                "code_template": "{out} = ({comb})({fn})",
                "domain": {
                    "comb": {"carrier": "(int -> int) -> int", "slot_role": "functional_operator"},
                    "fn": {"carrier": "int -> int", "slot_role": "functional_operator"},
                },
                "codomain": {"out": {"carrier": "int", "slot_role": "data_output"}},
            },
            {
                "morphism_id": "OPEN_H",
                "module_name": "py_ccc",
                "docstring": "Open linear Handle.",
                "code_template": "{h} = object()",
                "domain": {},
                "codomain": {"h": {"carrier": "Handle", "resource_mode": "acquire"}},
            },
            {
                "morphism_id": "CLOSE_H",
                "module_name": "py_ccc",
                "docstring": "Close linear Handle.",
                "code_template": "del {h}",
                "domain": {"h": {"carrier": "Handle", "resource_mode": "release"}},
                "codomain": {"out": {"carrier": "void"}},
            },
        ],
    }


def test_python_ccc_lambda_synthesis_execution_and_certificate_replay():
    pipe = StrataPipeline.from_modules([_python_ccc_manifest()])
    prog = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="define lambda callback and apply to 21",
        terms=[
            IntentTerm(
                id="lam1",
                kind="lambda",
                intent="double callback",
                lambda_params={"n": "int"},
                return_carrier="int",
                outputs=["f"],
                body=[
                    IntentTerm(
                        id="b1",
                        kind="call",
                        intent="DOUBLE",
                        inputs=["n"],
                        outputs=["y"],
                    )
                ],
            ),
            IntentTerm(
                id="c1",
                kind="call",
                intent="APPLY_INT",
                inputs=["f"],
                outputs=["res"],
                params={"val": TermArg(value=21, provenance="prompt", value_class="literal")},
            ),
        ],
        deliverable="res",
    )
    res = pipe.run(prog.raw_prompt, program_override=prog, execute=False)
    assert res.ok, f"{res.refusal_kind}: {res.error}"
    assert "f = lambda n: (n) * 2" in res.code
    assert res.derivation.max_order == 1

    ns: dict = {}
    exec(compile(res.code, "<ccc_test>", "exec"), ns)
    assert ns["res"] == 42

    ver = verify_certificate(res.certificate, morphisms=pipe.morphisms, lattice=pipe.lattice, require_certified=True)
    assert ver.ok is True and ver.strict_certified is True

    # 2nd-order lambda: (int -> int) -> int
    prog_ho = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="2nd order combinator",
        terms=[
            IntentTerm(
                id="lam_f",
                kind="lambda",
                intent="double",
                lambda_params={"n": "int"},
                return_carrier="int",
                outputs=["f"],
                body=[IntentTerm(id="bf", kind="call", intent="DOUBLE", inputs=["n"], outputs=["y"])],
            ),
            IntentTerm(
                id="lam_comb",
                kind="lambda",
                intent="apply callback to 5",
                lambda_params={"cb": "int -> int"},
                return_carrier="int",
                outputs=["comb"],
                body=[
                    IntentTerm(
                        id="bc",
                        kind="call",
                        intent="APPLY_INT",
                        inputs=["cb"],
                        outputs=["z"],
                        params={"val": TermArg(value=5, provenance="prompt", value_class="literal")},
                    )
                ],
            ),
            IntentTerm(
                id="call_ho",
                kind="call",
                intent="APPLY_HO",
                inputs=["comb", "f"],
                outputs=["out"],
            ),
        ],
        deliverable="out",
    )
    res_ho = pipe.run(prog_ho.raw_prompt, program_override=prog_ho, execute=False)
    assert res_ho.ok, f"{res_ho.refusal_kind}: {res_ho.error}"
    assert res_ho.derivation.max_order == 2
    ns_ho: dict = {}
    exec(compile(res_ho.code, "<ccc_ho>", "exec"), ns_ho)
    assert ns_ho["out"] == 10


def test_multilanguage_closure_rendering_react_ts_and_rust():
    def _make_lang_mod(lang_name: str, ext: str, lam_tpl: str, term: str, assign: str) -> dict:
        return {
            "module": f"{lang_name}_ui",
            "version": "1.0.0",
            "is_core": True,
            "language_spec": {
                "name": lang_name,
                "file_extension": ext,
                "driver": "lexical",
                "ast_backend": "lexical",
                "assignment_operator": assign,
                "statement_terminator": term,
                "lambda_template": lam_tpl,
                "line_comment": "//",
                "null_literal": "null",
                "bool_literals": ["true", "false"],
                "noop_statement": "",
                "return_keyword": "return",
                "block_suffix": "{",
            },
            "types": {"any": {"parent": None, "kind": "top"}, "Event": {"parent": "any"}, "Unit": {"parent": "any"}},
            "morphisms": [
                {
                    "morphism_id": "HANDLE_EVT",
                    "module_name": f"{lang_name}_ui",
                    "docstring": "Handle click event.",
                    "code_template": f"{{out}} {assign} dispatch({{e}}){term}",
                    "domain": {"e": {"carrier": "Event", "slot_role": "data_input"}},
                    "codomain": {"out": {"carrier": "Unit", "slot_role": "data_output"}},
                }
            ],
        }

    for lang_name, ext, lam_tpl, term, expected_frag in (
        ("typescript", ".tsx", "({params}) => {body}", ";", "cb = (evt) => dispatch(evt);"),
        ("rust", ".rs", "|{params}| {body}", ";", "cb = |evt| dispatch(evt);"),
    ):
        pipe = StrataPipeline.from_modules([_make_lang_mod(lang_name, ext, lam_tpl, term, "=")])
        prog = ProgramTerm(
            source_mode="formal_syntax",
            raw_prompt="event callback",
            terms=[
                IntentTerm(
                    id="lam_evt",
                    kind="lambda",
                    intent="event handler",
                    lambda_params={"evt": "Event"},
                    return_carrier="Unit",
                    outputs=["cb"],
                    body=[IntentTerm(id="b1", kind="call", intent="HANDLE_EVT", inputs=["evt"], outputs=["u"])],
                )
            ],
            deliverable="cb",
        )
        res = pipe.run(prog.raw_prompt, program_override=prog, execute=False)
        assert res.ok, f"{lang_name} failed: {res.refusal_kind} / {res.error}"
        assert expected_frag in res.code


def test_linear_closure_capture_soundness():
    pipe = StrataPipeline.from_modules([_python_ccc_manifest()])

    # 1. Inner unclosed handle inside lambda -> UNCLOSED_LAMBDA_RESOURCE
    prog_leak = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="leaky closure",
        terms=[
            IntentTerm(
                id="lam_leak",
                kind="lambda",
                intent="leak handle",
                lambda_params={"n": "int"},
                outputs=["f"],
                body=[IntentTerm(id="oh", kind="call", intent="OPEN_H", outputs=["h"])],
            )
        ],
        deliverable="f",
    )
    r_leak = pipe.run(prog_leak.raw_prompt, program_override=prog_leak, execute=False)
    assert r_leak.ok is False
    assert r_leak.refusal_kind == "UNCLOSED_LAMBDA_RESOURCE"

    # 2. Closure attempting to release an outer linear handle -> LINEAR_CLOSURE_CAPTURE_VIOLATION
    prog_cap = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="capture consume",
        terms=[
            IntentTerm(id="oh", kind="call", intent="OPEN_H", outputs=["h"]),
            IntentTerm(
                id="lam_cap",
                kind="lambda",
                intent="consume outer handle",
                lambda_params={"n": "int"},
                inputs=["h"],
                outputs=["f"],
                body=[IntentTerm(id="ch", kind="call", intent="CLOSE_H", inputs=["h"], outputs=["u"])],
            ),
            IntentTerm(id="ch_outer", kind="call", intent="CLOSE_H", inputs=["h"], outputs=["u2"]),
        ],
        deliverable="f",
    )
    r_cap = pipe.run(prog_cap.raw_prompt, program_override=prog_cap, execute=False)
    assert r_cap.ok is False
    assert r_cap.refusal_kind == "LINEAR_CLOSURE_CAPTURE_VIOLATION"
