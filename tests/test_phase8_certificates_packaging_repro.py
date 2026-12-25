from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import strata
from certificates import (
    CERTIFICATE_SCHEMA_VERSION,
    build_derivation_certificate,
    compute_universe_digest,
    seal_certificate_hash,
    verify_certificate,
)
from scripts.generate_readme_figures import generate_figures_from_results
from strata_pipeline import StrataPipeline
from universe_db import load_compiled_universe


def _build_minimal_math_pipeline():
    mods = [
        {
            "module": "python_core",
            "version": "1.0",
            "is_core": True,
            "morphisms": [
                {
                    "morphism_id": "CORE_FLOOR",
                    "module_name": "python_core",
                    "docstring": "Compute floor of a float.",
                    "dependencies": ["import math"],
                    "code_template": "{out} = math.floor({x})",
                    "domain": {"x": {"carrier": "float", "slot_role": "data_input"}},
                    "codomain": {"out": {"carrier": "int", "slot_role": "data_output"}},
                }
            ],
        }
    ]
    return StrataPipeline.from_modules(mods)


def test_strata_facade_exports():
    assert strata.__version__ == "0.1.0-alpha"
    assert strata.StrataPipeline.__name__ == "StrataPipeline"
    assert strata.verify_certificate.__name__ == "verify_certificate"
    assert strata.CERTIFICATE_SCHEMA_VERSION == CERTIFICATE_SCHEMA_VERSION


def test_certificate_smc_roundtrip_and_tamper_detection():
    pipe = _build_minimal_math_pipeline()
    res = pipe.run("CORE_FLOOR(x=3.7)", execute=False)
    assert res.ok and res.certificate_tier == "CERTIFIED_SMC"
    cert = res.certificate
    assert cert is not None
    assert cert["schema_version"] == CERTIFICATE_SCHEMA_VERSION

    ver = verify_certificate(
        cert,
        morphisms=pipe.morphisms,
        lattice=pipe.lattice,
        require_certified=True,
    )
    assert ver.ok is True
    assert ver.strict_certified is True
    assert ver.errors == ()

    # Tamper code without resealing -> both code hash & cert hash fail.
    tampered_code = copy.deepcopy(cert)
    tampered_code["code"] = "out = 999"
    v_tc = verify_certificate(tampered_code, morphisms=pipe.morphisms, lattice=pipe.lattice)
    assert v_tc.ok is False
    assert "TAMPERED_CODE_HASH" in v_tc.errors
    assert "TAMPERED_CERTIFICATE_HASH" in v_tc.errors

    # Tamper universe -> digest mismatch.
    v_um = verify_certificate(cert, morphisms=[], lattice=pipe.lattice)
    assert v_um.ok is False
    assert "UNIVERSE_DIGEST_MISMATCH" in v_um.errors

    # Forged empty derivation with valid hashes -> rejected as EMPTY_DERIVATION.
    forged_empty = seal_certificate_hash(
        {
            **cert,
            "derivation_steps": [],
        }
    )
    v_fe = verify_certificate(forged_empty, morphisms=pipe.morphisms, lattice=pipe.lattice, require_certified=True)
    assert v_fe.ok is False
    assert "EMPTY_DERIVATION" in v_fe.errors

    # Forged unknown morphism ID with valid hashes -> rejected.
    forged_unknown = seal_certificate_hash(
        {
            **cert,
            "derivation_steps": [{"kind": "call", "morphism_id": "GHOST_OP", "is_core_expr": False}],
        }
    )
    v_fu = verify_certificate(forged_unknown, morphisms=pipe.morphisms, lattice=pipe.lattice, require_certified=True)
    assert v_fu.ok is False
    assert "UNKNOWN_MORPHISM_ID:GHOST_OP" in v_fu.errors


def test_boundary_verified_and_refused_certificate_replay():
    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    lang_id = "python"
    good_code = "import numpy as np\narr = np.array([1.0, 2.0, 3.0])\nresult = np.mean(arr)"
    good_res = SimpleNamespace(
        ok=True,
        certificate_tier="BOUNDARY_VERIFIED",
        code=good_code,
        refusal_kind=None,
        coercion_count=0,
        derivation=None,
        lowered_steps=(),
    )
    good_cert = build_derivation_certificate(good_res, morphisms=compiled.morphisms, language=lang_id)
    v_good = verify_certificate(good_cert, db_path=ROOT_DIR / "modules" / "universe.db", require_certified=True)
    assert v_good.ok is True
    assert v_good.strict_certified is True

    # Out-of-universe symbol fails BOUNDARY_VERIFIED replay even with valid hashes.
    bad_code = "import nonexistent_vendor_xyz\nresult = nonexistent_vendor_xyz.do_magic()"
    bad_res = SimpleNamespace(
        ok=True,
        certificate_tier="BOUNDARY_VERIFIED",
        code=bad_code,
        refusal_kind=None,
        coercion_count=0,
        derivation=None,
        lowered_steps=(),
    )
    bad_cert = build_derivation_certificate(bad_res, morphisms=compiled.morphisms, language=lang_id)
    v_bad = verify_certificate(bad_cert, db_path=ROOT_DIR / "modules" / "universe.db", require_certified=True)
    assert v_bad.ok is False
    assert v_bad.strict_certified is False

    # REFUSED passes structural verification but fails require_certified=True.
    ref_res = SimpleNamespace(
        ok=False,
        certificate_tier="REFUSED",
        code="",
        refusal_kind="OUT_OF_UNIVERSE",
        coercion_count=0,
        derivation=None,
        lowered_steps=(),
    )
    ref_cert = build_derivation_certificate(ref_res, morphisms=compiled.morphisms, language=lang_id)
    v_ref = verify_certificate(ref_cert, db_path=ROOT_DIR / "modules" / "universe.db")
    assert v_ref.ok is True
    assert v_ref.strict_certified is False
    v_ref_strict = verify_certificate(ref_cert, db_path=ROOT_DIR / "modules" / "universe.db", require_certified=True)
    assert v_ref_strict.ok is False
    assert "NOT_STRICTLY_CERTIFIED" in v_ref_strict.errors


def test_cli_verify_cert_roundtrip_and_tamper_exit_code(tmp_path: Path):
    pipe = _build_minimal_math_pipeline()
    compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    assert compute_universe_digest(compiled.morphisms, "python") != compute_universe_digest(pipe.morphisms, "python")

    cert_file = tmp_path / "cert.json"
    bad_file = tmp_path / "cert_bad.json"
    ref_res = SimpleNamespace(
        ok=True,
        certificate_tier="BOUNDARY_VERIFIED",
        code="import numpy as np\narr = np.array([1.0, 2.0])\nresult = np.mean(arr)",
        refusal_kind=None,
        coercion_count=0,
        derivation=None,
        lowered_steps=(),
    )
    cert = build_derivation_certificate(ref_res, morphisms=compiled.morphisms, language="python")
    cert_file.write_text(json.dumps(cert, indent=2), encoding="utf-8")

    ok_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "strata",
            "verify-cert",
            str(cert_file),
            "--db",
            str(ROOT_DIR / "modules" / "universe.db"),
            "--require-certified",
            "--json",
        ],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    assert json.loads(ok_proc.stdout)["strict_certified"] is True

    tampered = copy.deepcopy(cert)
    tampered["code"] = "result = 42"
    bad_file.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "strata",
            "verify-cert",
            str(bad_file),
            "--db",
            str(ROOT_DIR / "modules" / "universe.db"),
        ],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode == 1


def test_data_driven_figure_generator_writes_provenance_ledger(tmp_path: Path):
    res_dir = tmp_path / "suite_a"
    res_dir.mkdir(parents=True)
    res_json = res_dir / "results_strata_O_demo.json"
    res_json.write_text(
        json.dumps(
            {
                "benchmark": "demo_suite",
                "arm": "strata_O_rr",
                "model_display": "STRATA Demo 7B",
                "family": "STRATA",
                "params_b": 7.6,
                "quant": "Q4_K_M",
                "seed": 42,
                "run_summary": {
                    "n_tasks": 10,
                    "pass_rate": 0.6,
                    "acceptable_rate": 0.8,
                    "latency_ms": {"mean_wall_ms": 1000.0, "mean_non_llm_wall_ms": 100.0},
                    "tokens": {"total_all": 5000},
                    "process_resources": {"peak_proc_vram_mb": 4096.0, "peak_proc_rss_mb": 2048.0},
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "figs"
    generated, ledger_path = generate_figures_from_results([res_dir], out_dir)
    assert len(generated) == 4
    for fp in generated:
        assert fp.is_file() and fp.stat().st_size > 1000
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["schema_version"] == "strata_figure_sources_v1"
    assert len(ledger["sources"]) == 1
    assert len(ledger["sources"][0]["sha256"]) == 64
    assert ledger["sources"][0]["quant"] == "Q4_K_M"
    assert ledger["sources"][0]["acceptable_rate_pct"] == 80.0


def test_active_docs_have_no_host_paths_or_legacy_nstl_env_vars():
    docs_dir = ROOT_DIR / "docs"
    forbidden = ("/media/matthew", ".gemini/antigravity/brain", "NSTL_")
    offenders = []
    for md in sorted(docs_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for tok in forbidden:
            if tok in text:
                offenders.append(f"{md.name}: {tok}")
    assert offenders == []


def test_residual_hardcode_eliminations_multilang_and_ast_scan():
    import ast
    import re
    from categorical_planner import _literal_value_matches_carrier
    from type_system import CarrierLattice, parse_exponential_carrier

    # 1. Bracket-depth-0 arrow parsing across Python/Rust/TS generic syntax.
    assert parse_exponential_carrier("Option<fn(i32) -> i32>") is None
    assert parse_exponential_carrier("Future[int -> str]") is None
    assert parse_exponential_carrier("Result<A -> B, Error>") is None
    top_exp = parse_exponential_carrier("(i32, f64) -> Result<String, Error>")
    assert top_exp is not None
    assert top_exp.param_carriers == ("i32", "f64")
    assert top_exp.return_carrier == "Result<String, Error>"

    # 2. Lattice-driven string literal compatibility for custom target-language carriers.
    lat = CarrierLattice(type_parents={"HtmlText": {"str"}, "ndarray": {"object"}})
    assert _literal_value_matches_carrier("hello", {"carrier": "HtmlText"}, lat) is True
    assert _literal_value_matches_carrier("hello", {"carrier": "ndarray"}, lat) is False

    # 3. Zero domain/library/model names in non-docstring string literals across src/.
    banned_rx = re.compile(
        r"\b(pandas|numpy|cv2|pygame|matplotlib|sklearn|requests|pillow|cryptography|"
        r"cryopulse|aetheris|roboguard|qwen|jina|gemma|valen)\b",
        re.IGNORECASE,
    )
    hits = []
    for py_file in sorted((ROOT_DIR / "src").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        docs = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                    docs.add(id(n.body[0].value))
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                m = banned_rx.findall(n.value)
                if m:
                    hits.append(f"{py_file.relative_to(ROOT_DIR)}:{n.lineno}:{sorted(set(x.lower() for x in m))}")
    assert hits == []
