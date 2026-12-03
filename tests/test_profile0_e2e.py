"""End-to-end Profile 0 execution, compiled-universe equivalence, embedding cache, hot-swap universes, and static gates."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

from embedding_cache import DenseVectorIndex, get_shared_embedding_cache, wrap_persistent_embed_fn
from schema import ModuleManifest
from strata_pipeline import StrataPipeline
from tests.conftest import ROOT_DIR
from universe_db import load_compiled_universe

DB_PATH = ROOT_DIR / "modules" / "universe.db"
FIXTURES = ROOT_DIR / "benchmarks" / "fixtures"


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_compiled_universe_v7_fast_vs_validated_exact_equivalence(compiled_universe) -> None:
    fast = load_compiled_universe(DB_PATH)
    strict = load_compiled_universe(DB_PATH, validate=True)
    assert len(fast.morphisms) == len(strict.morphisms) >= 1000
    assert [m.model_dump() for m in fast.morphisms] == [m.model_dump() for m in strict.morphisms]
    def _dump(slot):
        return None if slot is None else slot.model_dump()

    for mf, ms in zip(fast.morphisms, strict.morphisms):
        assert _dump(mf.primary_input) == _dump(ms.primary_input), mf.morphism_id
        assert _dump(mf.primary_output) == _dump(ms.primary_output), mf.morphism_id
    assert fast.precomputed_type_ancestors
    assert fast.precomputed_coercion_paths
    assert fast.precomputed_bm25


def _fake_embed_factory(calls: List[List[str]]):
    def _embed(texts, *, mode: str = "document"):
        texts = list(texts)
        if mode == "document":
            calls.append(texts)
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            out.append([(b - 127.5) / 127.5 for b in h[:16]])
        return out

    return _embed


def test_persistent_embedding_cache_roundtrip_and_hotswap_delta(tmp_path) -> None:
    calls: List[List[str]] = []
    db = tmp_path / "emb_cache.db"
    wrapped = wrap_persistent_embed_fn(_fake_embed_factory(calls), "test_emb", dim=16, cache_path=db)
    cache = get_shared_embedding_cache(db)

    docs = [f"doc number {i}" for i in range(10)]
    first = wrapped(docs, mode="document")
    assert len(calls) == 1 and calls[0] == docs
    assert cache.stats()["rows"] == 10

    second = wrapped(docs, mode="document")
    assert len(calls) == 1
    for a, b in zip(first, second):
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
        assert cos > 0.9999

    extra = [f"new doc {i}" for i in range(3)]
    wrapped(docs + extra, mode="document")
    assert len(calls) == 2 and calls[1] == extra
    assert cache.stats()["rows"] == 13

    vecs = first
    queries = [first[0], first[3], [0.1] * 16]
    scores = DenseVectorIndex(vecs).score_queries_batch(queries)

    def unit(v):
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    for qi, q in enumerate(queries):
        for di, d in enumerate(vecs):
            manual = sum(x * y for x, y in zip(unit(q), unit(d)))
            assert abs(scores[qi][di] - manual) < 1e-5


def test_profile0_cv2_sqlite_matplotlib_and_pygame_ambient_execute_cleanly(profile0_pipeline) -> None:
    edges = profile0_pipeline.run(
        'img = cv2::CV2_IMREAD(image_path=@"input.png", flags=1)\n'
        "gray = cv2::CV2_CVT_COLOR_BGR2GRAY(src=$img)\n"
        "blur = cv2::CV2_GAUSSIAN_BLUR(src=$gray, ksize=(5, 5), sigma_x=1.5)\n"
        "edges = cv2::CV2_CANNY(src=$blur, threshold1=50.0, threshold2=150.0)\n"
        'out = cv2::CV2_IMWRITE(output_path=@"edges_out.png", image=$edges)',
        execute=True,
    )
    assert edges.ok and edges.sandbox_result and edges.sandbox_result["success"] is True

    bridge = profile0_pipeline.run(
        'img = cv2::CV2_IMREAD(image_path=@"input.png", flags=1)\n'
        "edges = cv2::CV2_CANNY(src=$img, threshold1=50.0, threshold2=150.0)",
        execute=True,
    )
    assert bridge.ok and bridge.coercion_count == 1
    assert bridge.sandbox_result and bridge.sandbox_result["success"] is True

    cross = profile0_pipeline.run(
        'pil_img = pillow::PILLOW_IMAGE_OPEN(image_path=@"input.png")\n'
        "edges = cv2::CV2_CANNY(src=$pil_img, threshold1=50.0, threshold2=150.0)",
        execute=True,
    )
    assert cross.ok and cross.coercion_count >= 1
    assert cross.sandbox_result and cross.sandbox_result["success"] is True

    sql = profile0_pipeline.run(
        "db = sqlite3::SQLITE_CONNECT_MEMORY()\n"
        'df = pandas::PD_READ_SQL(sql="SELECT 1 AS a, 2 AS b", con=$db)\n'
        "done = sqlite3::SQLITE_CLOSE(connection=$db)",
        execute=True,
    )
    assert sql.ok and sql.sandbox_result and sql.sandbox_result["success"] is True

    mpl = profile0_pipeline.run(
        "arr = numpy::NUMPY_LINSPACE(start=0.0, stop=10.0, num=20)\n"
        "fig, ax = matplotlib::matplotlib_plt_subplots_single()\n"
        "matplotlib::matplotlib_ax_plot(ax=$ax, y=$arr)\n"
        "matplotlib::matplotlib_ax_legend(ax=$ax)\n"
        "matplotlib::matplotlib_plt_close(fig=$fig)",
        execute=True,
    )
    assert mpl.ok and mpl.sandbox_result and mpl.sandbox_result["success"] is True

    pg_ok = profile0_pipeline.run("s = pygame::PYGAME_INIT()\npygame::PYGAME_QUIT()", execute=True)
    assert pg_ok.ok and pg_ok.sandbox_result and pg_ok.sandbox_result["success"] is True

    pg_leak = profile0_pipeline.run("s = pygame::PYGAME_INIT()")
    assert not pg_leak.ok and pg_leak.refusal_kind == "UNCLOSED_RESOURCE"


def test_hotswapped_custom_org_universe_and_blind_fixtures() -> None:
    core = _load(ROOT_DIR / "modules" / "python_core.json")
    cryo = _load(FIXTURES / "cryopulse" / "cryopulse.json")
    ae = _load(FIXTURES / "aetheris" / "aetheris.json")
    pipe = StrataPipeline.from_modules([core, cryo, ae])

    ok = pipe.run(
        'b = aetheris::AETHERIS_MOUNT_OPTICAL_TABLE(rack_id="R1", wavelength_nm=1550.0)\n'
        "drift = aetheris::AETHERIS_MEASURE_BENCH_DRIFT(bench=$b)\n"
        "done = aetheris::AETHERIS_PARK_OPTICAL_TABLE(bench=$b)"
    )
    assert ok.ok

    ae_leak = pipe.run(
        'b = aetheris::AETHERIS_MOUNT_OPTICAL_TABLE(rack_id="R1", wavelength_nm=1550.0)\n'
        "drift = aetheris::AETHERIS_MEASURE_BENCH_DRIFT(bench=$b)"
    )
    assert not ae_leak.ok and ae_leak.refusal_kind == "UNCLOSED_RESOURCE"

    cp_leak = pipe.run(
        'v = cryopulse::CRYOPULSE_OPEN_CRYO_VESSEL(chamber_tag="DR-1", target_mk=12.0)\n'
        'c = cryopulse::CRYOPULSE_ENERGIZE_FLUX_COIL(vessel=$v, rail_id="R1", bias_ua=30.0)'
    )
    assert not cp_leak.ok and cp_leak.refusal_kind == "UNCLOSED_RESOURCE"

    def m(mid: str, tmpl: str, dom: Dict[str, Any], cod: Dict[str, Any]) -> Dict[str, Any]:
        return {"morphism_id": mid, "docstring": mid.lower(), "code_template": tmpl, "domain": dom, "codomain": cod}

    acme = {
        "module": "acme_bio",
        "morphisms": [
            m("LOAD_SAMPLE", "{s} = load_sample()", {}, {"s": {"carrier": "Sample", "typestate": "acme_bio::raw"}}),
            m(
                "NORMALIZE_ASSAY",
                "{n} = normalize({s})",
                {"s": {"carrier": "Sample", "typestate": "acme_bio::raw"}},
                {"n": {"carrier": "Sample", "typestate": "acme_bio::normalized"}},
            ),
            m(
                "EXPORT_REPORT",
                "export_report({n})",
                {"n": {"carrier": "Sample", "typestate": "acme_bio::normalized"}},
                {},
            ),
        ],
    }
    org = StrataPipeline.from_modules([core, acme])
    good = org.run(
        "s = acme_bio::LOAD_SAMPLE()\nn = acme_bio::NORMALIZE_ASSAY(s=$s)\nacme_bio::EXPORT_REPORT(n=$n)"
    )
    assert good.ok
    skip = org.run("s = acme_bio::LOAD_SAMPLE()\nacme_bio::EXPORT_REPORT(n=$s)")
    assert not skip.ok  # typestate: raw sample cannot be exported before normalization


def test_all_manifests_schema_valid_and_static_gates_pass() -> None:
    paths = sorted((ROOT_DIR / "modules").glob("*.json")) + [
        FIXTURES / "cryopulse" / "cryopulse.json",
        FIXTURES / "aetheris" / "aetheris.json",
    ]
    assert len(paths) >= 15
    for p in paths:
        ModuleManifest(**_load(p))

    for cmd in (
        ["scripts/check_static.py"],
        ["scripts/lint_modules.py", "--include-fixtures"],
        ["scripts/audit_modules.py", "--strict-five-axis", "--strict-neutral", "--include-fixtures"],
    ):
        res = subprocess.run([sys.executable, *cmd], cwd=str(ROOT_DIR), capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{cmd}\n{res.stdout}\n{res.stderr}"
