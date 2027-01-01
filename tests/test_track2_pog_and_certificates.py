"""
tests/test_track2_pog_and_certificates.py — Micro-tests for Layer P (POG, Topological CEGIS, Cert v2).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assurance import (
    SYNTAX_VALID,
    TYPES_VERIFIED,
    WITNESS_PASSED,
    AssuranceLattice,
)
from certificates import (
    CERTIFICATE_SCHEMA_VERSION,
    build_derivation_certificate,
    seal_certificate_hash,
    verify_certificate,
)
from dynamic_budget import MonotoneProgressGuard, classify_error_severity
from proof_obligations import ProofObligationGraph
from type_system import CarrierLattice


def test_pog_dag_acyclicity_topological_priorities_and_cutset() -> None:
    pog = ProofObligationGraph.from_canonical_template()
    ok_acyc, err = pog.validate_acyclic()
    assert ok_acyc and err is None

    # DAG-derived priority strictly preserves 5-layer ordering without magic integers
    assert classify_error_severity("SYNTAX_ERROR") > classify_error_severity("OUT_OF_UNIVERSE")
    assert classify_error_severity("OUT_OF_UNIVERSE") > classify_error_severity("TYPE_MISMATCH")
    assert classify_error_severity("TYPE_MISMATCH") > classify_error_severity("ENTAILMENT_MISMATCH")
    assert classify_error_severity("ENTAILMENT_MISMATCH") > classify_error_severity("WITNESS_FAILED")
    assert classify_error_severity("WITNESS_FAILED") >= 1

    # Minimal root-cause cutset: root failure masks downstream failures
    pog.set_status(SYNTAX_VALID, "FAILED", refusal_kind="SYNTAX_ERROR", diagnostic="bad syntax")
    pog.set_status(TYPES_VERIFIED, "FAILED", refusal_kind="TYPE_MISMATCH", diagnostic="downstream")
    pog.set_status(WITNESS_PASSED, "FAILED", refusal_kind="WITNESS_FAILED", diagnostic="downstream")
    cut = pog.failed_cutset()
    assert [ob.obligation_id for ob in cut] == [SYNTAX_VALID]

    # MonotoneProgressGuard accepts strict rank descent from root cutset -> witness cutset
    guard = MonotoneProgressGuard(max_repairs=3)
    go1, r1 = guard.should_continue(refusal_kind="SYNTAX_ERROR", error_count=1, pog=pog)
    assert go1 and r1 == "initial_repair"

    pog2 = ProofObligationGraph.from_canonical_template()
    pog2.set_status(WITNESS_PASSED, "FAILED", refusal_kind="WITNESS_FAILED", diagnostic="assert fail")
    go2, r2 = guard.should_continue(refusal_kind="WITNESS_FAILED", error_count=1, pog=pog2)
    assert go2 and r2 == "strict_progress"

    # Exact oscillation halts immediately
    go3, r3 = guard.should_continue(refusal_kind="WITNESS_FAILED", error_count=1, pog=pog2)
    assert not go3 and r3 == "oscillation_detected"


def test_certificate_v2_seal_tamper_detection_and_v1_backward_compat() -> None:
    assert CERTIFICATE_SCHEMA_VERSION == "strata_certificate_v2"
    lat = CarrierLattice(type_parents={"int": {"any"}}, state_parents={}, top_types=["any"])
    res_ref = SimpleNamespace(
        ok=False,
        certificate_tier="REFUSED",
        code="",
        derivation=None,
        lowered_steps=(),
        refusal_kind="TYPE_MISMATCH",
        error="Type mismatch on input slot",
        coercion_count=0,
        sandbox_result=None,
        dynamic_budget=None,
        assurance_vector=AssuranceLattice.bottom().to_dict(),
        session_probed_morphisms=("SESSION_LOCAL_HELPER",),
    )
    cert_v2 = build_derivation_certificate(
        res_ref,
        morphisms=[],
        language="python",
        modules=[],
        prompt="bad task",
        smt_witnesses=[{"query": "a <= 1", "entailed": True}],
        metamorphic_summary={"hard_passed": True, "soft_passed": 1, "soft_total": 1},
    )

    assert cert_v2["schema_version"] == "strata_certificate_v2"
    assert cert_v2["session_probed_morphisms"] == ["SESSION_LOCAL_HELPER"]

    ver_ok = verify_certificate(cert_v2, morphisms=[], lattice=lat, verify_universe=True)
    assert ver_ok.ok, ver_ok.errors
    assert ver_ok.checks["pog_valid"] is True
    assert ver_ok.checks["pog_consistent_with_assurance"] is True
    assert ver_ok.checks["session_provenance_recorded"] is True

    # Tampered POG digest must fail verification
    tampered = copy.deepcopy(cert_v2)
    tampered["proof_obligation_graph"]["obligations"][0]["status"] = "DISCHARGED"
    tampered = seal_certificate_hash(tampered)
    ver_tampered = verify_certificate(tampered, morphisms=[], lattice=lat, verify_universe=True)
    assert not ver_tampered.ok
    assert "TAMPERED_POG_DIGEST" in ver_tampered.errors

    # Tampered session_probed_morphisms breaks certificate_sha256
    tampered_sess = copy.deepcopy(cert_v2)
    tampered_sess["session_probed_morphisms"] = []
    ver_sess = verify_certificate(tampered_sess, morphisms=[], lattice=lat, verify_universe=True)
    assert not ver_sess.ok
    assert "TAMPERED_CERTIFICATE_HASH" in ver_sess.errors

    # Legacy strata_certificate_v1 payload verifies cleanly
    v1_payload = {
        k: v
        for k, v in cert_v2.items()
        if k not in (
            "proof_obligation_graph",
            "pog_sha256",
            "smt_witnesses",
            "metamorphic_summary",
            "effect_row",
            "session_probed_morphisms",
            "certificate_sha256",
        )
    }
    v1_payload["schema_version"] = "strata_certificate_v1"
    v1_cert = seal_certificate_hash(v1_payload)
    ver_v1 = verify_certificate(v1_cert, morphisms=[], lattice=lat, verify_universe=True)
    assert ver_v1.ok, ver_v1.errors
