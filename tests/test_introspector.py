"""Tests for library-agnostic Python API introspection (`src/introspector.py` and CLI `introspect`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from introspector import introspect_python_target, merge_introspected_morphisms
from schema import ModuleManifest
from scripts.audit_modules import find_unbound_template_symbols
from strata_pipeline import StrataPipeline


def test_introspect_stdlib_module_and_live_synthesis(tmp_path: Path) -> None:
    core_manifest = json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))
    generated = introspect_python_target(
        "statistics",
        ["mean", "median", "stdev"],
        import_alias="stats",
        codomain_carrier="float",
    )
    assert len(generated) == 3
    mids = {m["morphism_id"] for m in generated}
    assert mids == {"STATISTICS_MEAN", "STATISTICS_MEDIAN", "STATISTICS_STDEV"}

    for m in generated:
        free, err = find_unbound_template_symbols(m)
        assert err is None and free == [], f"Unbound symbols for {m['morphism_id']}: {free} ({err})"
        for slot in list(m["domain"].values()) + list(m["codomain"].values()):
            assert {"carrier", "typestate", "accepted_states", "properties", "property_polymorphic", "invariants", "value_class", "resource_mode"} <= set(slot.keys())

    stats_manifest = {
        "module": "statistics",
        "version": "1.0.0",
        "description": "Introspected statistics test manifest.",
        "is_core": False,
        "aliases": ["stats"],
        "imports": ["python_core"],
        "types": {},
        "morphisms": [],
    }
    m_path = tmp_path / "statistics.json"
    m_path.write_text(json.dumps(stats_manifest), encoding="utf-8")

    dry_cnt, dry_ids = merge_introspected_morphisms(m_path, generated, dry_run=True)
    assert dry_cnt == 3 and len(dry_ids) == 3
    assert len(json.loads(m_path.read_text(encoding="utf-8"))["morphisms"]) == 0

    added_cnt, added_ids = merge_introspected_morphisms(m_path, generated, dry_run=False)
    assert added_cnt == 3 and len(added_ids) == 3
    # Deduplication on second merge
    dup_cnt, _ = merge_introspected_morphisms(m_path, generated, dry_run=False)
    assert dup_cnt == 0

    loaded_stats = json.loads(m_path.read_text(encoding="utf-8"))
    ModuleManifest(**loaded_stats)

    pipe = StrataPipeline.from_modules([core_manifest, loaded_stats])
    res = pipe.run(
        "m = statistics::STATISTICS_MEAN(data=xs)",
        initial_env={"xs": "list"},
        function_name="f",
        function_params=["xs"],
    )
    assert res.ok and res.code and "stats.mean" in res.code

    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "strata_cli.py"),
            "introspect",
            "--module",
            "math",
            "--symbols",
            "gcd,factorial",
            "--codomain-carrier",
            "int",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rows = json.loads(cli_proc.stdout)
    assert [r["morphism_id"] for r in cli_rows] == ["MATH_GCD", "MATH_FACTORIAL"]
