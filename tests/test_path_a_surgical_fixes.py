"""Focused regression tests for Path A surgical fixes."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_modules import audit_directory
from categorical_planner import CategoricalPlanner, ObjectSignature, signatures_unify
from coercion_graph import CoercionSubcategory
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch, MorphismRetriever
from type_system import CarrierLattice
from universe_db import load_compiled_universe


def _load_real_universe():
    u = load_compiled_universe(str(ROOT / "modules" / "universe.db"))
    lat = CarrierLattice(
        type_parents=u.type_parents,
        state_parents=u.state_parents,
        formats=u.formats,
        type_variances=u.type_variances,
        variadic_variances=u.variadic_variances,
    )
    by_id = {m.morphism_id: m for m in u.morphisms}
    cg = CoercionSubcategory.build(u.morphisms, lat)
    return u, lat, by_id, cg


def test_pathlib_receiver_and_codomain_not_external_asset():
    """No pathlib method receiver or codomain slot may be tagged external_asset."""
    data = json.loads((ROOT / "modules" / "pathlib.json").read_text(encoding="utf-8"))
    for m in data["morphisms"]:
        tmpl = str(m.get("code_template") or "")
        for sn, sv in (m.get("domain") or {}).items():
            if not isinstance(sv, dict):
                continue
            car = str(sv.get("carrier") or "").strip().lower()
            if sv.get("value_class") == "external_asset" and car not in ("str", "string"):
                assert not re.search(
                    r"\{" + re.escape(sn) + r"\}\s*\.", tmpl
                ), f"{m['morphism_id']}.{sn} is a receiver wrongly tagged external_asset"
        for sn, sv in (m.get("codomain") or {}).items():
            if isinstance(sv, dict):
                assert sv.get("value_class") != "external_asset", (
                    f"{m['morphism_id']}.codomain.{sn} wrongly tagged external_asset"
                )


def test_audit_modules_catches_synthetic_receiver_external_asset(tmp_path: Path):
    """audit_modules.py must flag non-string receiver slots marked external_asset."""
    mod = {
        "module_name": "synth_bad_recv",
        "description": "Synthetic receiver external_asset check.",
        "imports": [],
        "depends_on": [],
        "typestates": {
            "handle": {
                "parent": None,
                "carrier": "FakeHandle",
                "description": "Synthetic handle state.",
            }
        },
        "morphisms": [
            {
                "morphism_id": "FAKE_READ",
                "module_name": "synth_bad_recv",
                "docstring": "Read text from handle.",
                "code_template": "{out} = {h}.read_all()",
                "code_templates": {},
                "dependencies": [],
                "domain": {
                    "h": {
                        "carrier": "FakeHandle",
                        "typestate": "synth_bad_recv::handle",
                        "accepted_states": [],
                        "properties": {"rank": 0},
                        "property_polymorphic": False,
                        "invariants": [],
                        "value_class": "external_asset",
                        "resource_mode": "value",
                        "required": True,
                        "description": "Receiver handle.",
                    }
                },
                "codomain": {
                    "out": {
                        "carrier": "str",
                        "typestate": "any",
                        "accepted_states": [],
                        "properties": {"rank": 0, "dtype": "string"},
                        "property_polymorphic": False,
                        "invariants": [],
                        "value_class": "data",
                        "resource_mode": "value",
                        "required": True,
                        "description": "Read payload.",
                    }
                },
                "primary_domain_slot": "h",
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
                "is_context_manager": False,
            }
        ],
    }
    (tmp_path / "synth_bad_recv.json").write_text(json.dumps(mod), encoding="utf-8")
    rep = audit_directory(tmp_path, include_fixtures=False)
    assert rep["totals"].get("receiver_external_asset_violations", 0) == 1
    assert any("FAKE_READ.h" in err for err in rep["schema_errors"])


def test_pd_column_extract_unifies_dropna_to_series_normalize():
    """PD_DROPNA -> PD_COLUMN_EXTRACT -> PD_SERIES_NORMALIZE must unify cleanly."""
    _u, lat, by_id, _cg = _load_real_universe()
    df_out = ObjectSignature.from_slot(by_id["PD_DROPNA"].codomain["output_var"], "pandas")
    ext_in = ObjectSignature.from_slot(by_id["PD_COLUMN_EXTRACT"].domain["table"], "pandas")
    ext_out = ObjectSignature.from_slot(by_id["PD_COLUMN_EXTRACT"].codomain["output_var"], "pandas")
    norm_in = ObjectSignature.from_slot(by_id["PD_SERIES_NORMALIZE"].domain["series"], "pandas")
    assert signatures_unify(df_out, ext_in, lat)
    assert signatures_unify(ext_out, norm_in, lat)


def test_asset_prereq_auto_connects_and_closes_sqlite_for_pd_to_sql():
    """_match_asset_prereq must bridge metrics.db -> SQLITE_CONNECT -> PD_TO_SQL.con and auto-close."""
    u, lat, by_id, cg = _load_real_universe()
    planner = CategoricalPlanner(
        cg,
        lat,
        morphisms=u.morphisms,
        enable_prerequisite_planning=True,
        max_prerequisite_hops=2,
    )
    assert len(planner.morphisms) == len(u.morphisms)
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="load csv",
        inputs=[],
        outputs=["df"],
        params={"filepath": TermArg(value="input.csv", value_class="external_asset", provenance="prompt")},
    )
    t2 = IntentTerm(
        id="n2",
        kind="call",
        intent="write table to sqlite",
        inputs=["df"],
        outputs=[],
        params={
            "name": TermArg(value="clean_data", value_class="literal", provenance="prompt"),
            "db_path": TermArg(value="metrics.db", value_class="external_asset", provenance="prompt"),
        },
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load input.csv and save to metrics.db table clean_data",
        terms=[t1, t2],
        assets={
            "input.csv": TermArg(value="input.csv", value_class="external_asset", provenance="prompt"),
            "metrics.db": TermArg(value="metrics.db", value_class="external_asset", provenance="prompt"),
        },
    )
    cands = {
        "n1": [CandidateMatch(morphism=by_id["PD_READ_CSV"], morphism_id="PD_READ_CSV", module="pandas", score=0.9, match_mode="hybrid")],
        "n2": [CandidateMatch(morphism=by_id["PD_TO_SQL"], morphism_id="PD_TO_SQL", module="pandas", score=0.9, match_mode="hybrid")],
    }
    res = planner.derive(prog, cands)
    assert res.ok, f"Expected asset-prereq derivation to succeed, got {res.refusal_kind}: {res.reason}"
    mids = [s.morphism_id for s in res.chosen_derivation.steps]
    assert "PD_READ_CSV" in mids
    assert "SQLITE_CONNECT" in mids
    assert "PD_TO_SQL" in mids
    assert "SQLITE_CLOSE" in mids


def test_retriever_binds_orphan_prompt_asset_mentioned_in_entry_intent():
    """Orphan prompt-grounded asset in prog.assets must bind to entry term when mentioned verbatim."""
    u, lat, _by_id, _cg = _load_real_universe()

    def _dummy_embed(texts, *, mode="document"):
        # Simple deterministic bag-of-words-like embedding so retriever runs offline
        out = []
        for txt in texts:
            tl = str(txt or "").lower()
            out.append([
                1.0 if "csv" in tl else 0.0,
                1.0 if "read" in tl or "load" in tl else 0.0,
                1.0 if "dataframe" in tl or "tabular" in tl else 0.0,
                1.0 if "sqlite" in tl else 0.0,
                1.0 if "pygame" in tl else 0.0,
            ])
        return out

    ret = MorphismRetriever(u.morphisms, embed_fn=_dummy_embed, lattice=lat, precomputed_bm25=u.precomputed_bm25)
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="load a csv file named 'input.csv'",
        inputs=[],
        outputs=["df"],
        params={"filename": TermArg(value=None, value_class="external_asset", provenance="missing")},
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load a csv file named 'input.csv'",
        terms=[t1],
        assets={
            "input.csv": TermArg(value=None, value_class="external_asset", provenance="missing"),
            "asset_1": TermArg(value="input.csv", value_class="external_asset", provenance="prompt"),
        },
    )
    res = ret.retrieve_program_with_diagnostics(prog, top_k=5)
    cands = [c.morphism_id for c in res.candidates_by_term.get("n1", [])]
    assert "PD_READ_CSV" in cands, f"Expected PD_READ_CSV to survive orphan asset binding, got {cands}"


def test_parsimony_tie_breaker_preserves_genuine_cross_module_ambiguity():
    """Same-domain parsimony must NEVER suppress genuine cross-module ambiguity."""
    u, lat, by_id, cg = _load_real_universe()
    planner = CategoricalPlanner(cg, lat, morphisms=u.morphisms, ambiguity_temperature=0.5)
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="transform data",
        inputs=[],
        outputs=["x"],
        params={},
    )
    prog = ProgramTerm(source_mode="slm_compiled", raw_prompt="transform data", terms=[t1])
    # Pick two zero-input / unit-compatible morphisms from two distinct modules with identical score
    m_a = by_id["PYGAME_CLOCK_INIT"]
    m_b = by_id["PATH_CWD"]
    cands = {
        "n1": [
            CandidateMatch(morphism=m_a, morphism_id=m_a.morphism_id, module=m_a.module_name, score=0.75, match_mode="hybrid"),
            CandidateMatch(morphism=m_b, morphism_id=m_b.morphism_id, module=m_b.module_name, score=0.75, match_mode="hybrid"),
        ]
    }
    res = planner.derive(prog, cands)
    assert not res.ok
    assert res.refusal_kind == "AMBIGUITY"
