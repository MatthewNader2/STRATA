"""Tests for DerivationLowerer: refinement/enum/carrier enforcement, condition remap, asset channels, LanguageSpec lowering."""
from __future__ import annotations

from typing import Any, Dict

from derivation_lowerer import _clean_ir_condition, lower_and_emit
from language_backend import LexicalLanguageBackend, get_active_language_spec, set_active_language_spec
from schema import LanguageSpec
from strata_pipeline import StrataPipeline


def test_lowerer_refinement_enum_and_carrier_enforcement(profile0_pipeline) -> None:
    bad_k = profile0_pipeline.run(
        "a = numpy::NUMPY_ZEROS_1D(length=6)\nb = numpy::NUMPY_RESHAPE_NCOL(array=$a, n_columns=0)"
    )
    assert not bad_k.ok and bad_k.refusal_kind == "REFINEMENT_VIOLATION"

    bad_enum = profile0_pipeline.run('img = cv2::CV2_IMREAD(image_path=@"input.png", flags=999)')
    assert not bad_enum.ok and bad_enum.refusal_kind == "INVALID_ENUM_VALUE"

    bad_type = profile0_pipeline.run('img = cv2::CV2_IMREAD(image_path=@"input.png", flags="not_an_int")')
    assert not bad_type.ok and bad_type.refusal_kind == "TYPE_MISMATCH"

    bad_echo = profile0_pipeline.run(
        'a = numpy::NUMPY_ZEROS_1D(length="n")'
    )
    assert not bad_echo.ok and bad_echo.refusal_kind == "TYPE_MISMATCH"


def test_lowerer_condition_var_remap_substitution_and_reserved_keywords() -> None:
    out = _clean_ir_condition(
        "$flag and flag != 'flag' and obj.flag",
        var_remap={"flag": "flag_1", "and": "SHOULD_NOT_REPLACE"},
        reserved_keywords={"and", "not"},
    )
    assert out == "flag_1 and flag_1 != 'flag' and obj.flag"

    backend = LexicalLanguageBackend(
        LanguageSpec(name="python", ast_backend="lexical", assignment_operator="=", line_comment="#")
    )
    assert backend.extract_lhs_placeholders(
        "{data}.to_csv({filepath}, index=False)", ["data", "filepath", "output_var"]
    ) == ["output_var"]
    assert backend.extract_lhs_placeholders(
        "pd.read_sql(sql={sql}, con={con})", ["sql", "con", "output_var"]
    ) == ["output_var"]
    assert backend.extract_lhs_placeholders(
        "{fig}.savefig({fname}, dpi=150)", ["fig", "fname", "output_var"]
    ) == ["output_var"]
    assert backend.extract_lhs_placeholders(
        "{fig}, {ax} = plt.subplots(figsize=({w}, {h}))", ["fig", "ax", "w", "h"]
    ) == ["fig", "ax"]


def test_input_assets_vs_egress_paths_separation(profile0_pipeline) -> None:
    res = profile0_pipeline.run(
        'img = cv2::CV2_IMREAD(image_path=@"input.png", flags=1)\n'
        "gray = cv2::CV2_CVT_COLOR_BGR2GRAY(src=$img)\n"
        "edges = cv2::CV2_CANNY(src=$gray, threshold1=50.0, threshold2=150.0)\n"
        'out = cv2::CV2_IMWRITE(output_path=@"edges_out.png", image=$edges)'
    )
    assert res.ok and res.derivation is not None and res.program is not None
    low = lower_and_emit(res.derivation, res.program)
    assert low.ok
    assert "input.png" in low.input_assets
    assert "edges_out.png" in low.egress_paths
    assert "edges_out.png" not in low.input_assets


def test_non_python_language_spec_lowering_and_restoration() -> None:
    rust_core: Dict[str, Any] = {
        "module": "rust_core",
        "is_core": True,
        "language_spec": {
            "name": "rust",
            "file_extension": ".rs",
            "ast_backend": "lexical",
            "assignment_operator": "=",
            "statement_terminator": ";",
            "line_comment": "//",
            "dependency_prefixes": ["use "],
            "loop_keyword": "for",
            "loop_in_keyword": "in",
            "block_suffix": "{",
            "null_literal": "None",
            "bool_literals": ["true", "false"],
            "noop_statement": "()",
            "return_keyword": "return",
            "reserved_keywords": ["let", "fn", "match"],
        },
        "morphisms": [
            {
                "morphism_id": "RUST_INIT_FLAG",
                "docstring": "Initialize boolean flag.",
                "code_template": "let {out} = true;",
                "dependencies": ["std::io"],
                "domain": {},
                "codomain": {"out": {"carrier": "bool"}},
            }
        ],
    }
    prev = get_active_language_spec()
    try:
        pipe = StrataPipeline.from_modules([rust_core])
        res = pipe.run("ok_flag = rust_core::RUST_INIT_FLAG()", execute=False)
        assert res.ok, res.error
        assert "use std::io;" in res.code
        assert "let ok_flag = true;" in res.code
        assert get_active_language_spec() == prev
    finally:
        set_active_language_spec(prev)
