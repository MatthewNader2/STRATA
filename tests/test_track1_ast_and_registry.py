"""
tests/test_track1_ast_and_registry.py — Micro-tests for Track 1 Phase 1.4:
Single-Source Reflected Builtin Registry, tokenize Prefix Oracle, and AST Identifier Ops.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from coercion_graph import ObjectSignature
from drivers.python.bidirectional_elaborator import BidirectionalElaborator
from drivers.python_driver import PythonLanguageDriver
from language_backend import PythonASTBackend


def test_tokenize_prefix_oracle_handles_strings_escapes_comments_and_attrs() -> None:
    drv = PythonLanguageDriver()
    sig_idx = SimpleNamespace(
        allowed_import_roots={"numpy", "pandas"},
        core_stdlib_modules={"math"},
        import_root_to_modules={"numpy": {"numpy"}, "pandas": {"pandas"}},
        alias_to_module={},
        symbol_to_morphisms={},
    )
    env = {"arr": ObjectSignature(carrier="list")}

    # Escaped quote closes properly, trailing attr site detected
    res_esc = drv.inspect_decoding_prefix('x = "a\\"b"; arr.', env, sig_idx, None)
    assert res_esc is not None and res_esc[0].startswith("attr:")

    # Unclosed triple-quoted string returns None (must NOT constrain inside string!)
    res_triple = drv.inspect_decoding_prefix('doc = """\narr.', env, sig_idx, None)
    assert res_triple is None

    # '#' inside string literal does NOT disable attribute constraining after the string closes
    res_hash_str = drv.inspect_decoding_prefix('s = "# hi"; arr.', env, sig_idx, None)
    assert res_hash_str is not None and res_hash_str[0].startswith("attr:")

    # Real comment line returns None
    res_comment = drv.inspect_decoding_prefix("# arr.", env, sig_idx, None)
    assert res_comment is None

    # Import clause via token stream
    res_imp = drv.inspect_decoding_prefix("import nu", env, sig_idx, None)
    assert res_imp == ("import", ("numpy", "pandas"), "nu")


def test_ast_identifier_extraction_and_safe_renaming() -> None:
    drv = PythonLanguageDriver()

    # Strings, keywords, and member attributes are NOT treated as free variable identifiers
    refs = drv.extract_referenced_identifiers('if x > 0 and obj.secret_attr == "ignored_var": y')
    assert "x" in refs and "obj" in refs and "y" in refs
    assert "secret_attr" not in refs
    assert "ignored_var" not in refs
    assert "if" not in refs and "and" not in refs

    # Renaming preserves string literals, comments, and .attr member accesses
    src = 'v1 + obj.v1 + len("v1") # v1'
    renamed = drv.rename_identifiers(src, {"v1": "s1_v1"})
    assert renamed == 's1_v1 + obj.v1 + len("v1") # v1'


def test_single_source_reflected_builtin_registry_consistency() -> None:
    be = PythonASTBackend(None)
    drv = PythonLanguageDriver()
    elab = BidirectionalElaborator.__new__(BidirectionalElaborator)
    elab.backend = be

    assert "len" in be.pure_safe_builtins
    assert "open" not in be.safe_builtins
    assert "eval" not in be.safe_builtins
    assert "split" in be.pure_value_methods
    assert "list" in be.core_carrier_names
    assert "dict" in be.core_carrier_names
    assert drv.backend.pure_safe_builtins == be.pure_safe_builtins
    assert drv.backend.pure_value_methods == be.pure_value_methods
    assert elab.backend.core_carrier_names == be.core_carrier_names
