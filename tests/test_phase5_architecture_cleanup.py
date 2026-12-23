"""Phase 5 micro-tests: GNN archival, thread-isolated language context, driver isolation, hardcode purge, and atomic DB writes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from typing import Any

import pytest

from config import StrataSettings
import drivers.python.bidirectional_elaborator as dp_elab
import drivers.python.gevr_sandbox as dp_sb
import drivers.python.introspector as dp_intro
import drivers.python.security_policy as dp_sec
import inference as inf_mod
from language_backend import (
    LexicalLanguageBackend,
    PythonASTBackend,
    active_language_context,
    get_active_language_backend,
)
import universe_db as udb_mod


ROOT = Path(__file__).resolve().parent.parent


def test_gnn_moved_to_experiments_and_absent_from_src() -> None:
    assert not (ROOT / "src" / "gnn").exists()
    assert (ROOT / "experiments" / "gnn" / "strata_adapter.py").is_file()
    assert (ROOT / "experiments" / "gnn" / "model.py").is_file()


def test_active_language_context_is_thread_isolated() -> None:
    py_spec = {"ast_backend": "python_ast", "language": "python"}
    lex_spec = {"ast_backend": "lexical", "language": "rust"}
    barrier = threading.Barrier(2)

    def _run_py() -> tuple[bool, bool]:
        with active_language_context(py_spec):
            barrier.wait(timeout=5.0)
            inside = isinstance(get_active_language_backend(), PythonASTBackend)
        outside = isinstance(get_active_language_backend(), LexicalLanguageBackend)
        return inside, outside

    def _run_lex() -> tuple[bool, bool]:
        with active_language_context(lex_spec):
            barrier.wait(timeout=5.0)
            inside = not isinstance(get_active_language_backend(), PythonASTBackend)
        outside = not isinstance(get_active_language_backend(), PythonASTBackend)
        return inside, outside

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_py = pool.submit(_run_py)
        f_lex = pool.submit(_run_lex)
        assert f_py.result(timeout=5.0) == (True, True)
        assert f_lex.result(timeout=5.0) == (True, True)


def test_python_only_modules_isolated_under_drivers_python_with_shims() -> None:
    for name in (
        "bidirectional_elaborator.py",
        "security_policy.py",
        "introspector.py",
        "gevr_sandbox.py",
    ):
        assert (ROOT / "src" / "drivers" / "python" / name).is_file()

    import bidirectional_elaborator as leg_elab
    import gevr_sandbox as leg_sb
    import introspector as leg_intro
    import security_policy as leg_sec

    assert leg_elab.BidirectionalElaborator is dp_elab.BidirectionalElaborator
    assert leg_sec.SecurityPolicy is dp_sec.SecurityPolicy
    assert leg_sb.GEVRSandbox is dp_sb.GEVRSandbox
    assert leg_intro.introspect_python_target is dp_intro.introspect_python_target


def test_hardcodes_purged_from_config_inference_and_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Config default preferred_embedders must be empty (no hardcoded model brands).
    assert StrataSettings().preferred_embedders == []

    # 2. _discover_local_embedders ranks native PyTorch embedder ahead of auto_map remote-code embedder.
    emb_dir = tmp_path / "embeddings"
    remote_dir = emb_dir / "aaa-remote-model"
    native_dir = emb_dir / "zzz-native-model"
    remote_dir.mkdir(parents=True)
    native_dir.mkdir(parents=True)
    (remote_dir / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModel": "custom.Model"}, "num_hidden_layers": 2, "hidden_size": 128}),
        encoding="utf-8",
    )
    (native_dir / "config.json").write_text(
        json.dumps({"num_hidden_layers": 12, "hidden_size": 768}),
        encoding="utf-8",
    )
    monkeypatch.setattr(inf_mod, "MODELS_DIR", str(tmp_path))
    discovered = inf_mod._discover_local_embedders()
    assert discovered == ["zzz-native-model", "aaa-remote-model"]

    # 3. _normalize_json_to_schema honors schema default / enum[0] (no hardcoded "call" override).
    sch_no_def: dict[str, Any] = {"type": "string", "enum": ["alpha", "call", "beta"]}
    assert inf_mod._normalize_json_to_schema(None, sch_no_def) == "alpha"
    sch_with_def: dict[str, Any] = {"type": "string", "enum": ["alpha", "call", "beta"], "default": "beta"}
    assert inf_mod._normalize_json_to_schema(None, sch_with_def) == "beta"

    # 4. src/reranker.py must contain no "valen" model-brand literal.
    rr_src = (ROOT / "src" / "reranker.py").read_text(encoding="utf-8").lower()
    assert "valen" not in rr_src


def test_ensure_universe_compiled_is_atomic_on_compile_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mods_dir = tmp_path / "modules"
    mods_dir.mkdir()
    (mods_dir / "tiny.json").write_text(
        json.dumps({"module": "tiny", "is_core": True, "morphisms": []}),
        encoding="utf-8",
    )
    target_db = tmp_path / "universe.db"
    sentinel = b"INTACT_ORIGINAL_DB_SENTINEL"
    target_db.write_bytes(sentinel)

    import tools.compile_universe as cu_mod

    def _boom(**_kw: Any) -> int:
        raise RuntimeError("simulated compile crash")

    monkeypatch.setattr(cu_mod, "compile_database", _boom)
    with pytest.raises(RuntimeError, match="simulated compile crash"):
        udb_mod.ensure_universe_compiled(modules_dir=mods_dir, db_path=target_db)

    assert target_db.exists()
    assert target_db.read_bytes() == sentinel
    leftover_tmps = [p.name for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert leftover_tmps == []
