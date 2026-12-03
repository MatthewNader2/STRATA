"""
tests/test_multilanguage_proof.py — Non-Python Multi-Language Proof-of-Theory Tests.

Verifies that STRATA's frozen kernel (`src/`) synthesizes, type-checks, enforces linear
handles, ambient capabilities, Tier-1 coercions, and numeric/enum refinements cleanly
across completely non-Python universes (`rust_core`+`rust_analytics` compiled via `rustc`,
and `html_core`+`html_components` parsed via `html.parser.HTMLParser`) with zero edits
to `src/` or Python manifests.
"""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from src.strata_pipeline import StrataPipeline


ROOT_DIR = Path(__file__).resolve().parent.parent
RUST_DIR = ROOT_DIR / "benchmarks" / "fixtures" / "multilang" / "rust"
HTML_DIR = ROOT_DIR / "benchmarks" / "fixtures" / "multilang" / "html"


def _load_dir_manifests(d: Path):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


class _TagBalanceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack = []
        self.seen_tags = []
        self.doctype_seen = False

    def handle_decl(self, decl: str) -> None:
        if decl.strip().lower().startswith("doctype html"):
            self.doctype_seen = True

    def handle_starttag(self, tag: str, attrs) -> None:
        self.seen_tags.append(tag.lower())
        if tag.lower() not in ("meta", "br", "hr", "img", "input"):
            self.stack.append(tag.lower())

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        assert self.stack and self.stack[-1] == t, f"Mismatched closing </{t}> (stack={self.stack})"
        self.stack.pop()


def test_rust_universe_synthesis_coercion_linear_safety_and_rustc_execution() -> None:
    pipe = StrataPipeline.from_modules(_load_dir_manifests(RUST_DIR))
    assert not pipe.language_backend.is_python_ast
    assert pipe.language_backend.name == "rust"

    prog = """
v1 = RUST_VEC_CREATE(values=[2, 3, 5])
s1 = RUST_SLICE_SUM(slice=$v1, scale=4)
b1 = RUST_BUF_OPEN(capacity=8)
b2 = RUST_BUF_PUSH_TOTAL(buf=$b1, value=$s1)
RUST_BUF_PRINT_FIRST(buf=$b1)
RUST_BUF_DROP(buf=$b1)
"""
    res = pipe.run(prog, execute=False)
    assert res.ok, f"Rust synthesis failed unexpectedly: {res.refusal_kind} / {res.error}"
    assert res.refusal_kind is None
    assert "let v1: Vec<i64> = vec![2, 3, 5];" in res.code
    assert "&v1;" in res.code  # Automatic Tier-1 RUST_VEC_TO_SLICE coercion
    assert "drop(b1);" in res.code
    assert "import " not in res.code

    rustc_bin = shutil.which("rustc")
    assert rustc_bin is not None, "rustc compiler expected on PATH for Rust native proof"
    with tempfile.TemporaryDirectory() as td:
        rs_file = Path(td) / "strata_proof.rs"
        exe_file = Path(td) / "strata_proof"
        rs_file.write_text("fn main() {\n" + res.code + "\n}\n", encoding="utf-8")
        c_proc = subprocess.run([rustc_bin, str(rs_file), "-o", str(exe_file)], capture_output=True, text=True)
        assert c_proc.returncode == 0, f"rustc failed: {c_proc.stderr}"
        run_proc = subprocess.run([str(exe_file)], capture_output=True, text=True)
        assert run_proc.returncode == 0
        assert run_proc.stdout.strip() == "RESULT=40"


def test_rust_universe_adversarial_linear_and_refinement_soundness() -> None:
    pipe = StrataPipeline.from_modules(_load_dir_manifests(RUST_DIR))

    # 1. Missing drop -> linear leak UNCLOSED_RESOURCE
    leak_prog = """
v1 = RUST_VEC_CREATE(values=[1, 2])
s1 = RUST_SLICE_SUM(slice=$v1, scale=3)
b1 = RUST_BUF_OPEN(capacity=8)
b2 = RUST_BUF_PUSH_TOTAL(buf=$b1, value=$s1)
"""
    r_leak = pipe.run(leak_prog, execute=False)
    assert not r_leak.ok
    assert r_leak.refusal_kind == "UNCLOSED_RESOURCE"

    # 2. Dereference after drop -> USE_AFTER_RELEASE
    uaf_prog = """
v1 = RUST_VEC_CREATE(values=[1, 2])
s1 = RUST_SLICE_SUM(slice=$v1, scale=3)
b1 = RUST_BUF_OPEN(capacity=8)
b2 = RUST_BUF_PUSH_TOTAL(buf=$b1, value=$s1)
RUST_BUF_DROP(buf=$b1)
RUST_BUF_PRINT_FIRST(buf=$b1)
"""
    r_uaf = pipe.run(uaf_prog, execute=False)
    assert not r_uaf.ok
    assert r_uaf.refusal_kind in ("USE_AFTER_RELEASE", "UNCOMPOSABLE_TYPES")

    # 3. Scale out of bounds (min=1) -> REFINEMENT_VIOLATION
    ref_prog = """
v1 = RUST_VEC_CREATE(values=[1, 2])
s1 = RUST_SLICE_SUM(slice=$v1, scale=0)
"""
    r_ref = pipe.run(ref_prog, execute=False)
    assert not r_ref.ok
    assert r_ref.refusal_kind == "REFINEMENT_VIOLATION"


def test_html5_universe_synthesis_ambient_safety_and_markup_validity() -> None:
    pipe = StrataPipeline.from_modules(_load_dir_manifests(HTML_DIR))
    assert not pipe.language_backend.is_python_ast
    assert pipe.language_backend.name == "html"

    ok_prog = """
HTML_DOC_OPEN(title="STRATA Proof", lang="en")
HTML_HEADING(level=1, text="Verified")
HTML_CARD(heading="Proof", body="Non-Python Universe", theme="dark")
HTML_DOC_CLOSE()
"""
    res = pipe.run(ok_prog, execute=False)
    assert res.ok, f"HTML5 synthesis failed unexpectedly: {res.refusal_kind} / {res.error}"

    parser = _TagBalanceParser()
    parser.feed(res.code)
    parser.close()
    assert parser.doctype_seen
    assert parser.stack == []
    assert {"html", "head", "title", "body", "h1", "article", "h2", "p"}.issubset(set(parser.seen_tags))

    # 1. Missing HTML_DOC_CLOSE -> ambient resource leak (UNCLOSED_RESOURCE)
    leak_html = """
HTML_DOC_OPEN(title="STRATA Proof", lang="en")
HTML_HEADING(level=1, text="Leaked")
"""
    r_leak = pipe.run(leak_html, execute=False)
    assert not r_leak.ok
    assert r_leak.refusal_kind == "UNCLOSED_RESOURCE"

    # 2. Heading before HTML_DOC_OPEN -> ambient capability not acquired
    order_html = """
HTML_HEADING(level=1, text="Premature")
HTML_DOC_OPEN(title="STRATA Proof", lang="en")
HTML_DOC_CLOSE()
"""
    r_order = pipe.run(order_html, execute=False)
    assert not r_order.ok
    assert r_order.refusal_kind == "UNCOMPOSABLE_TYPES"

    # 3. Heading level 7 (max=6) -> REFINEMENT_VIOLATION
    ref_html = """
HTML_DOC_OPEN(title="STRATA Proof", lang="en")
HTML_HEADING(level=7, text="Too Deep")
HTML_DOC_CLOSE()
"""
    r_ref = pipe.run(ref_html, execute=False)
    assert not r_ref.ok
    assert r_ref.refusal_kind == "REFINEMENT_VIOLATION"

    # 4. Invalid card theme enum -> INVALID_ENUM_VALUE
    enum_html = """
HTML_DOC_OPEN(title="STRATA Proof", lang="en")
HTML_CARD(heading="Bad", body="Theme", theme="neon")
HTML_DOC_CLOSE()
"""
    r_enum = pipe.run(enum_html, execute=False)
    assert not r_enum.ok
    assert r_enum.refusal_kind == "INVALID_ENUM_VALUE"
