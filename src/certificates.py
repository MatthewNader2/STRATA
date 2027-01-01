"""
src/certificates.py — Replayable `strata_certificate_v1` Proof Certificates & Zero-LLM Verifier.

Language-agnostic, deterministic verification module that binds every synthesis output
(`CERTIFIED_SMC`, `BOUNDARY_VERIFIED`, `REFUSED`, `OPEN_WORLD_UNVERIFIED`, `SYNTAX_ONLY`)
to SHA-256 hashes over the canonical payload, emitted code, and compiled universe snapshot.
Zero LLM, embedder, reranker, or network calls are required to verify a certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

try:
    from .assurance import AssuranceLattice, AssuranceVector
    from .coercion_graph import CoercionSubcategory
    from .drivers import get_language_driver
    from .proof_obligations import ProofObligationGraph
    from .schema import get_attr
    from .type_system import CarrierLattice, UnitAlgebra
    from .universe_db import load_compiled_universe
except (ImportError, ValueError):
    from assurance import AssuranceLattice, AssuranceVector
    from coercion_graph import CoercionSubcategory
    from drivers import get_language_driver
    from proof_obligations import ProofObligationGraph
    from schema import get_attr
    from type_system import CarrierLattice, UnitAlgebra
    from universe_db import load_compiled_universe

CERTIFICATE_SCHEMA_VERSION = "strata_certificate_v2"
SUPPORTED_CERTIFICATE_VERSIONS = ("strata_certificate_v1", "strata_certificate_v2")
KNOWN_CERTIFICATE_TIERS = (
    "CERTIFIED_SMC",
    "COMPILER_VERIFIED",
    "BOUNDARY_VERIFIED",
    "REFUSED",
    "OPEN_WORLD_UNVERIFIED",
    "SYNTAX_ONLY",
)


@dataclass(frozen=True)
class CertificateVerificationResult:
    """Structured outcome of zero-LLM deterministic certificate replay verification."""

    ok: bool
    strict_certified: bool
    certificate_tier: str
    checks: Dict[str, bool]
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]
    universe_digest: str
    code_sha256: str
    assurance_vector: Optional[Dict[str, Any]] = None


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_slot_carriers(slot_map: Any) -> List[Tuple[str, str]]:
    if not isinstance(slot_map, dict):
        return []
    out: List[Tuple[str, str]] = []
    for k, v in sorted(slot_map.items(), key=lambda kv: str(kv[0])):
        carrier = str(get_attr(v, "carrier", "") or "")
        out.append((str(k), carrier))
    return out


def compute_universe_digest(morphisms: Sequence[Any], language: str = "python") -> str:
    """Compute a deterministic SHA-256 digest identifying the active morphism universe."""
    entries: List[Dict[str, Any]] = []
    for morph in morphisms or ():
        mid = str(get_attr(morph, "morphism_id", "") or "")
        mod = str(get_attr(morph, "module_name", "") or "")
        tmpl = str(get_attr(morph, "code_template", "") or "")
        deps = sorted(str(d) for d in (get_attr(morph, "dependencies", None) or ()))
        dom = _extract_slot_carriers(get_attr(morph, "domain", None))
        cod = _extract_slot_carriers(get_attr(morph, "codomain", None))
        entries.append(
            {
                "module_name": mod,
                "morphism_id": mid,
                "code_template": tmpl,
                "dependencies": deps,
                "domain": dom,
                "codomain": cod,
            }
        )
    entries.sort(key=lambda e: (e["module_name"], e["morphism_id"], e["code_template"]))
    payload = {
        "language": str(language or "python").strip().lower(),
        "morphisms": entries,
    }
    return _sha256_hex(_canonical_json_bytes(payload))


def _serialize_derivation_step(step: Any) -> Dict[str, Any]:
    cod_sig = getattr(step, "codomain_sig", None)
    return {
        "kind": str(getattr(step, "kind", "call") or "call"),
        "morphism_id": str(getattr(step, "morphism_id", "") or ""),
        "is_coercion": bool(getattr(step, "is_coercion", False)),
        "is_prerequisite": bool(getattr(step, "is_prerequisite", False)),
        "is_core_expr": bool(getattr(step, "is_core_expr", False)),
        "core_expr": getattr(step, "core_expr", None),
        "domain_wiring": {str(k): str(v) for k, v in sorted((getattr(step, "domain_wiring", None) or {}).items())},
        "output_var": str(getattr(step, "output_var", "") or ""),
        "output_vars": {str(k): str(v) for k, v in sorted((getattr(step, "output_vars", None) or {}).items())},
        "codomain_carrier": str(getattr(cod_sig, "carrier", "") or "") if cod_sig is not None else "",
        "codomain_typestate": str(getattr(cod_sig, "typestate", "") or "") if cod_sig is not None else "",
        "step_cost": float(getattr(step, "step_cost", 0.0) or 0.0),
        "condition": getattr(step, "condition", None),
        "fmap_container": getattr(step, "fmap_container", None),
        "fmap_slot": getattr(step, "fmap_slot", None),
        "prereq_params": dict(getattr(step, "prereq_params", None) or {}),
        "lambda_params": [[str(k), str(v)] for k, v in (getattr(step, "lambda_params", None) or ())],
        "body_steps": [_serialize_derivation_step(s) for s in (getattr(step, "body_steps", None) or ())],
        "else_steps": [_serialize_derivation_step(s) for s in (getattr(step, "else_steps", None) or ())],
    }


def _collect_call_morphism_ids(steps: Sequence[Dict[str, Any]], out: List[str]) -> None:
    for st in steps:
        if not isinstance(st, dict):
            continue
        if str(st.get("kind") or "call") == "call" and not bool(st.get("is_core_expr", False)):
            mid = str(st.get("morphism_id") or "").strip()
            if mid:
                out.append(mid)
        _collect_call_morphism_ids(st.get("body_steps") or (), out)
        _collect_call_morphism_ids(st.get("else_steps") or (), out)


def _normalize_initial_env_map(initial_env: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not initial_env:
        return {}
    out: Dict[str, str] = {}
    for k, v in sorted(initial_env.items(), key=lambda kv: str(kv[0])):
        if isinstance(v, str):
            out[str(k)] = v
        else:
            out[str(k)] = str(getattr(v, "carrier", v) or "")
    return out


def seal_certificate_hash(unsigned_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Attach canonical `certificate_sha256` over a certificate payload without hash field."""
    clean = {k: v for k, v in unsigned_payload.items() if k != "certificate_sha256"}
    clean["certificate_sha256"] = _sha256_hex(_canonical_json_bytes(clean))
    return clean


def build_derivation_certificate(
    result: Any,
    *,
    morphisms: Sequence[Any],
    language: str = "python",
    modules: Optional[Sequence[str]] = None,
    prompt: str = "",
    initial_env: Optional[Dict[str, Any]] = None,
    active_axes: Optional[Sequence[str]] = None,
    assurance_vector: Optional[Dict[str, Any]] = None,
    proof_obligation_graph: Optional[Any] = None,
    smt_witnesses: Optional[Sequence[Dict[str, Any]]] = None,
    metamorphic_summary: Optional[Dict[str, Any]] = None,
    effect_row: Optional[Any] = None,
    session_probed_morphisms: Optional[Sequence[str]] = None,
    degraded_components: Optional[Sequence[str]] = None,
    constrained_decoding_active: Optional[bool] = None,
    hybrid_j1_anchor_steps: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a replayable, hash-sealed `strata_certificate_v2` dictionary for a `PipelineRunResult`."""
    lang = str(language or "python").strip().lower()
    code = str(getattr(result, "code", "") or "")
    deriv = getattr(result, "derivation", None)
    raw_steps = list(getattr(deriv, "steps", None) or ()) if deriv is not None else []
    ser_steps = [_serialize_derivation_step(s) for s in raw_steps]
    lowered_out: List[Dict[str, str]] = []
    for ls in (getattr(result, "lowered_steps", None) or ()):
        lowered_out.append(
            {
                "morphism_id": str(getattr(ls, "morphism_id", "") or ""),
                "code": str(getattr(ls, "code", "") or ""),
                "output_var": str(getattr(ls, "output_var", "") or ""),
            }
        )
    mod_list = (
        sorted({str(m).strip() for m in modules if str(m).strip()})
        if modules is not None
        else sorted(
            {
                str(get_attr(m, "module_name", "") or "").strip()
                for m in morphisms
                if str(get_attr(m, "module_name", "") or "").strip()
            }
        )
    )
    tier = str(getattr(result, "certificate_tier", "REFUSED") or "REFUSED")
    max_order = int(getattr(deriv, "max_order", 0) or 0) if deriv is not None else 0
    eff_axes = sorted(
        {
            str(a).strip().lower()
            for a in (active_axes if active_axes is not None else (getattr(deriv, "active_axes", None) or ()))
            if str(a).strip()
        }
    )
    raw_av = assurance_vector if assurance_vector is not None else getattr(result, "assurance_vector", None)
    if isinstance(raw_av, dict):
        av_obj = AssuranceVector.from_dict(raw_av)
    else:
        av_obj = AssuranceLattice.from_tier(
            tier,
            active_axes=eff_axes,
            max_order=max_order,
            sandbox_executed=bool(getattr(result, "sandbox_result", None)),
        )
    eff_av = av_obj.to_dict()

    if isinstance(proof_obligation_graph, ProofObligationGraph):
        pog_obj = proof_obligation_graph
    elif isinstance(proof_obligation_graph, dict):
        pog_obj = ProofObligationGraph.from_dict(proof_obligation_graph)
    else:
        pog_obj = ProofObligationGraph.from_assurance_vector(
            av_obj,
            refusal_kind=getattr(result, "refusal_kind", None),
            diagnostic=str(getattr(result, "error", "") or ""),
        )
    pog_dict = pog_obj.to_dict()
    pog_sha = pog_obj.digest()
    if effect_row is not None and hasattr(effect_row, "to_dict"):
        eff_row_dict: Optional[Dict[str, Any]] = effect_row.to_dict()
    elif isinstance(effect_row, dict):
        eff_row_dict = dict(effect_row)
    else:
        eff_row_dict = None
    sess_probed = list(
        session_probed_morphisms
        if session_probed_morphisms is not None
        else (getattr(result, "session_probed_morphisms", None) or ())
    )
    degraded_list = list(
        degraded_components
        if degraded_components is not None
        else (getattr(result, "degraded_components", None) or ())
    )
    constr_active = bool(
        constrained_decoding_active
        if constrained_decoding_active is not None
        else getattr(result, "constrained_decoding_active", False)
    )
    hybrid_anchors = list(
        hybrid_j1_anchor_steps
        if hybrid_j1_anchor_steps is not None
        else (getattr(result, "hybrid_j1_anchor_steps", None) or ())
    )
    tool_exts = list(getattr(result, "tool_extensions_enabled", None) or ())
    assumptions_list = list(getattr(result, "assumptions", None) or ())
    payload: Dict[str, Any] = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "certificate_tier": tier,
        "ok": bool(getattr(result, "ok", False)),
        "language": lang,
        "modules": mod_list,
        "universe_digest": compute_universe_digest(morphisms, language=lang),
        "code": code,
        "code_sha256": _sha256_hex(code.encode("utf-8")),
        "prompt_sha256": _sha256_hex(str(prompt or "").encode("utf-8")),
        "initial_env": _normalize_initial_env_map(initial_env),
        "refusal_kind": getattr(result, "refusal_kind", None),
        "coercion_count": int(getattr(result, "coercion_count", 0) or 0),
        "max_order": max_order,
        "active_axes": eff_axes,
        "assurance_vector": eff_av,
        "proof_obligation_graph": pog_dict,
        "pog_sha256": pog_sha,
        "tool_extensions_enabled": tool_exts,
        "assumption_scoped": bool(tier == "ASSUMPTION_SCOPED"),
        "assumptions": assumptions_list,
        "smt_witnesses": list(smt_witnesses or ()),
        "metamorphic_summary": dict(metamorphic_summary) if isinstance(metamorphic_summary, dict) else None,
        "effect_row": eff_row_dict,
        "session_probed_morphisms": sess_probed,
        "degraded_components": degraded_list,
        "constrained_decoding_active": constr_active,
        "hybrid_j1_anchor_steps": hybrid_anchors,
        "dynamic_budget": getattr(result, "dynamic_budget", None),
        "derivation_steps": ser_steps,
        "lowered_steps": lowered_out,
    }
    return seal_certificate_hash(payload)


def _load_verification_context(
    *,
    db_path: Optional[Union[str, Path]] = None,
    morphisms: Optional[Sequence[Any]] = None,
    lattice: Any = None,
    modules: Optional[Sequence[Any]] = None,
    language_spec: Any = None,
    units: Optional[Dict[str, Any]] = None,
    module_aliases: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    if morphisms is not None:
        active_morphs = list(morphisms)
        active_lat = lattice if lattice is not None else CarrierLattice()
        active_units = dict(units or {})
        active_aliases = dict(module_aliases or {})
        active_spec = language_spec
    elif modules is not None:
        active_morphs = []
        active_units = dict(units or {})
        active_aliases = dict(module_aliases or {})
        active_spec = language_spec
        type_parents: Dict[str, Set[str]] = {}
        state_parents: Dict[str, Set[str]] = {}
        top_types: List[str] = []
        type_variances: Dict[str, List[str]] = {}
        formats_map: Dict[str, Any] = {}
        prop_schema_map: Dict[str, Any] = {}
        axis_schema_map: Dict[str, Any] = {}
        eff_grades_map: Dict[str, Any] = {}
        for mod in modules:
            m_name = str(get_attr(mod, "module", "") or get_attr(mod, "module_name", "") or "").strip()
            for morph in (get_attr(mod, "morphisms", None) or ()):
                active_morphs.append(morph)
            if active_spec is None:
                cand_spec = get_attr(mod, "language_spec", None)
                if cand_spec is not None:
                    active_spec = cand_spec
            m_units = get_attr(mod, "units", None)
            if isinstance(m_units, dict):
                active_units.update(m_units)
            m_aliases = get_attr(mod, "aliases", None)
            if m_name and isinstance(m_aliases, list):
                active_aliases[m_name.lower()] = [str(a) for a in m_aliases]
            m_types = get_attr(mod, "types", None)
            if isinstance(m_types, dict):
                for tname, tdef in m_types.items():
                    tl = str(tname or "").strip().lower()
                    if not tl:
                        continue
                    parent = get_attr(tdef, "parent", None) if not isinstance(tdef, dict) else tdef.get("parent")
                    parents = get_attr(tdef, "parents", None) if not isinstance(tdef, dict) else tdef.get("parents")
                    for p in ([parent] if parent else []) + (list(parents) if isinstance(parents, (list, tuple)) else []):
                        pl = str(p or "").strip().lower()
                        if pl:
                            type_parents.setdefault(tl, set()).add(pl)
                    var = get_attr(tdef, "variance", None) if not isinstance(tdef, dict) else tdef.get("variance")
                    if isinstance(var, (list, tuple)) and var:
                        type_variances[tl] = [str(v) for v in var]
            m_tops = get_attr(mod, "top_types", None)
            if isinstance(m_tops, (list, tuple)):
                for tt in m_tops:
                    tts = str(tt or "").strip().lower()
                    if tts and tts not in top_types:
                        top_types.append(tts)
            m_ts = get_attr(mod, "typestates", None)
            ts_states = (
                m_ts.get("states") if isinstance(m_ts, dict) else get_attr(m_ts, "states", None)
            )
            if isinstance(ts_states, list):
                for st in ts_states:
                    sn = str(get_attr(st, "name", "") or "").strip().lower()
                    sp = str(get_attr(st, "parent_state", "") or "").strip().lower()
                    if sn and sp:
                        state_parents.setdefault(sn, set()).add(sp)
            m_fmts = get_attr(mod, "formats", None)
            if isinstance(m_fmts, dict):
                formats_map.update(m_fmts)
            m_ps = get_attr(mod, "property_schema", None)
            if isinstance(m_ps, dict):
                prop_schema_map.update(m_ps)
            m_as = get_attr(mod, "axis_schema", None)
            if isinstance(m_as, dict):
                axis_schema_map.update(m_as)
            m_eg = get_attr(mod, "effect_grades", None)
            if isinstance(m_eg, dict):
                eff_grades_map.update(m_eg)
        active_lat = (
            lattice
            if lattice is not None
            else CarrierLattice(
                type_parents=type_parents,
                state_parents=state_parents,
                top_types=top_types,
                type_variances=type_variances,
                formats=formats_map,
                property_schema=prop_schema_map or None,
                axis_schema=axis_schema_map or None,
                effect_grades=eff_grades_map or None,
            )
        )
    else:
        compiled = load_compiled_universe(db_path or "modules/universe.db")
        active_morphs = list(compiled.morphisms)
        active_lat = (
            lattice
            if lattice is not None
            else CarrierLattice(
                type_parents=compiled.type_parents,
                state_parents=compiled.state_parents,
                top_types=compiled.top_types,
                type_variances=compiled.type_variances,
                variadic_variances=compiled.variadic_variances,
                formats=compiled.formats,
                precomputed_type_ancestors=compiled.precomputed_type_ancestors,
                precomputed_state_ancestors=compiled.precomputed_state_ancestors,
                precomputed_type_lubs=compiled.precomputed_type_lubs,
                axis_schema=getattr(compiled, "axis_schema", None) or None,
            )
        )
        active_units = dict(compiled.units or {})
        active_aliases = dict(compiled.module_aliases or {})
        active_spec = language_spec if language_spec is not None else compiled.language_spec

    loaded_mods: Set[str] = {
        str(get_attr(m, "module_name", "") or "").strip()
        for m in active_morphs
        if str(get_attr(m, "module_name", "") or "").strip()
    }
    return {
        "morphisms": active_morphs,
        "lattice": active_lat,
        "units": active_units,
        "module_aliases": active_aliases,
        "language_spec": active_spec,
        "loaded_modules": loaded_mods,
    }


def verify_certificate(
    cert: Dict[str, Any],
    *,
    db_path: Optional[Union[str, Path]] = None,
    morphisms: Optional[Sequence[Any]] = None,
    lattice: Any = None,
    modules: Optional[Sequence[Any]] = None,
    language_spec: Any = None,
    units: Optional[Dict[str, Any]] = None,
    module_aliases: Optional[Dict[str, List[str]]] = None,
    verify_universe: bool = True,
    require_certified: bool = False,
) -> CertificateVerificationResult:
    """
    Independently verify a `strata_certificate_v1` JSON payload with zero LLM/embedder/network access.
    Checks schema, cryptographic integrity hashes, universe digest, derivation step closure,
    target-language syntax, and static boundary elaboration where supported by the active driver.
    """
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {}

    if not isinstance(cert, dict):
        return CertificateVerificationResult(
            ok=False,
            strict_certified=False,
            certificate_tier="UNKNOWN",
            checks={"schema_valid": False},
            errors=("INVALID_CERTIFICATE_OBJECT",),
            warnings=(),
            universe_digest="",
            code_sha256="",
        )

    tier = str(cert.get("certificate_tier") or "UNKNOWN").strip()
    schema_ver = cert.get("schema_version")
    schema_ok = schema_ver in SUPPORTED_CERTIFICATE_VERSIONS
    checks["schema_valid"] = schema_ok
    if not schema_ok:
        errors.append(f"INVALID_SCHEMA_VERSION:{schema_ver!r}")

    unsigned = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    expected_cert_hash = _sha256_hex(_canonical_json_bytes(unsigned))
    cert_hash_ok = bool(cert.get("certificate_sha256")) and cert.get("certificate_sha256") == expected_cert_hash
    checks["certificate_hash_valid"] = cert_hash_ok
    if not cert_hash_ok:
        errors.append("TAMPERED_CERTIFICATE_HASH")

    code = str(cert.get("code") or "")
    expected_code_hash = _sha256_hex(code.encode("utf-8"))
    code_hash_ok = bool(cert.get("code_sha256")) and cert.get("code_sha256") == expected_code_hash
    checks["code_hash_valid"] = code_hash_ok
    if not code_hash_ok:
        errors.append("TAMPERED_CODE_HASH")

    lang = str(cert.get("language") or "python").strip().lower()
    ctx = _load_verification_context(
        db_path=db_path,
        morphisms=morphisms,
        lattice=lattice,
        modules=modules,
        language_spec=language_spec,
        units=units,
        module_aliases=module_aliases,
    )
    active_morphs = ctx["morphisms"]
    active_lat = ctx["lattice"]
    actual_univ_digest = compute_universe_digest(active_morphs, language=lang)
    univ_ok = actual_univ_digest == str(cert.get("universe_digest") or "")
    checks["universe_digest_valid"] = univ_ok
    if verify_universe and not univ_ok:
        errors.append("UNIVERSE_DIGEST_MISMATCH")
    elif not verify_universe and not univ_ok:
        warnings.append("UNIVERSE_DIGEST_SKIPPED_MISMATCH")

    morphism_by_id = {
        str(get_attr(m, "morphism_id", "") or ""): m
        for m in active_morphs
        if str(get_attr(m, "morphism_id", "") or "")
    }
    driver = get_language_driver(ctx["language_spec"])
    strict_certified = False

    def _run_boundary_elaboration(target_code: str) -> Any:
        core_stdlib = driver.backend.core_stdlib_modules() if driver.backend is not None else None
        sig_index = driver.build_signature_index(
            active_morphs,
            ctx["loaded_modules"],
            module_aliases=ctx["module_aliases"] or None,
            core_stdlib_modules=core_stdlib or None,
        )
        cg = CoercionSubcategory.build(active_morphs, active_lat)
        ua = UnitAlgebra(ctx["units"])
        init_env = dict(cert.get("initial_env") or {}) or None
        fence = driver.primary_fence
        return driver.elaborate_code(
            f"{fence}\n{target_code}\n```",
            universe_index=sig_index,
            coercion_graph=cg,
            lattice=active_lat,
            unit_algebra=ua,
            initial_env=init_env,
            allow_external_open_world=False,
        )

    if tier == "CERTIFIED_SMC":
        ok_flag = cert.get("ok") is True and bool(code.strip())
        steps = list(cert.get("derivation_steps") or ())
        steps_present = len(steps) > 0
        checks["derivation_non_empty"] = steps_present
        if not ok_flag or not steps_present:
            errors.append("EMPTY_DERIVATION")
        call_ids: List[str] = []
        _collect_call_morphism_ids(steps, call_ids)
        missing_mids = sorted({mid for mid in call_ids if mid not in morphism_by_id})
        checks["morphisms_in_universe"] = len(missing_mids) == 0
        for mid in missing_mids:
            errors.append(f"UNKNOWN_MORPHISM_ID:{mid}")
        syn_ok, syn_err = driver.check_syntax(code) if code.strip() else (False, "Empty code")
        checks["syntax_valid"] = bool(syn_ok)
        if not syn_ok:
            errors.append(f"SYNTAX_ERROR:{syn_err or 'invalid syntax'}")

        # Real replay: static security policy check
        allowed_roots: Set[str] = set()
        for mid in call_ids:
            m_obj = morphism_by_id.get(mid)
            if m_obj is None:
                continue
            mod_nm = str(get_attr(m_obj, "module_name", "") or "").strip()
            if mod_nm:
                allowed_roots.add(mod_nm.split(".", 1)[0])
        sec_ok, sec_err = driver.validate_security(code) if code.strip() else (False, "Empty code")
        checks["security_valid"] = bool(sec_ok)
        if not sec_ok:
            errors.append(f"SECURITY_VIOLATION:{sec_err or 'policy denied'}")

        # Real replay: verify emitted code matches declared derivation steps
        match_ok, match_err = (
            driver.verify_code_matches_derivation(code, steps, morphism_by_id)
            if (steps_present and len(missing_mids) == 0 and bool(syn_ok))
            else (False, "PREREQUISITE_FAILED")
        )
        checks["code_matches_derivation"] = bool(match_ok)
        if not match_ok and match_err != "PREREQUISITE_FAILED":
            errors.append(f"CODE_DERIVATION_MISMATCH:{match_err}")

        # Real replay: scope & linear resource closure check over derivation steps
        replay_env: Set[str] = set((cert.get("initial_env") or {}).keys())
        open_linear_vars: Set[str] = set()
        scope_errors: List[str] = []

        def _replay_steps(seq: Sequence[Any], env_set: Set[str], lin_set: Set[str]) -> None:
            for st in seq:
                if not isinstance(st, dict):
                    continue
                kind = str(st.get("kind") or "call")
                if kind == "call":
                    mid = str(st.get("morphism_id") or "")
                    m_obj = morphism_by_id.get(mid) if mid else None
                    wiring = st.get("domain_wiring") or {}
                    dom = (get_attr(m_obj, "domain", None) or {}) if m_obj is not None else {}
                    if isinstance(wiring, dict):
                        for sk, sv in wiring.items():
                            if not isinstance(sv, str) or not sv.strip():
                                continue
                            s_tok = sv.strip()
                            slot_obj = dom.get(sk) if isinstance(dom, dict) else None
                            rmode = str(get_attr(slot_obj, "resource_mode", "value") or "value").strip().lower()
                            if rmode in ("consume", "linear", "move") and s_tok in lin_set:
                                lin_set.discard(s_tok)
                    out_v = str(st.get("output_var") or "").strip()
                    if out_v:
                        env_set.add(out_v)
                        if m_obj is not None:
                            cod = get_attr(m_obj, "codomain", None) or {}
                            if isinstance(cod, dict):
                                for c_slot in cod.values():
                                    crm = str(get_attr(c_slot, "resource_mode", "value") or "value").strip().lower()
                                    if crm in ("linear", "owned", "affine_linear"):
                                        lin_set.add(out_v)
                    for ov in (st.get("output_vars") or {}).values() if isinstance(st.get("output_vars"), dict) else ():
                        if ov:
                            env_set.add(str(ov).strip())
                elif kind == "loop":
                    body = st.get("body_steps") or ()
                    body_lin = set()
                    _replay_steps(body, set(env_set), body_lin)
                    if body_lin:
                        scope_errors.append(f"UNBALANCED_LOOP_RESOURCES:{sorted(body_lin)}")
                elif kind == "branch":
                    b_lin = set()
                    e_lin = set()
                    _replay_steps(st.get("body_steps") or (), set(env_set), b_lin)
                    _replay_steps(st.get("else_steps") or (), set(env_set), e_lin)
                    if b_lin != e_lin:
                        scope_errors.append("UNBALANCED_BRANCH_RESOURCES")

        _replay_steps(steps, replay_env, open_linear_vars)
        lin_closed = (len(open_linear_vars) == 0) and (len(scope_errors) == 0)
        checks["linear_resources_closed"] = lin_closed
        for se in scope_errors:
            errors.append(se)
        if open_linear_vars:
            errors.append(f"UNCLOSED_RESOURCE:{sorted(open_linear_vars)}")

        strict_certified = (
            ok_flag
            and steps_present
            and len(missing_mids) == 0
            and bool(syn_ok)
            and bool(sec_ok)
            and bool(match_ok)
            and lin_closed
            and schema_ok
            and cert_hash_ok
            and code_hash_ok
            and (univ_ok or not verify_universe)
        )
    elif tier == "COMPILER_VERIFIED":
        ok_flag = cert.get("ok") is True and bool(code.strip())
        if not ok_flag:
            checks["compiler_replay"] = False
            errors.append("EMPTY_COMPILER_CODE")
        else:
            syn_ok, syn_err = driver.check_syntax(code)
            checks["syntax_valid"] = bool(syn_ok)
            if not syn_ok:
                errors.append(f"SYNTAX_ERROR:{syn_err or 'invalid syntax'}")
            tc_fn = getattr(driver, "type_check", None)
            if callable(tc_fn):
                tc_ok, tc_diags, ran_tc = tc_fn(code)
                if ran_tc:
                    checks["compiler_replay"] = bool(tc_ok)
                    if not tc_ok:
                        first_d = tc_diags[0].format_short() if tc_diags else "non-zero exit"
                        errors.append(f"COMPILER_REPLAY_FAILED:{first_d}")
                else:
                    checks["compiler_replay"] = False
                    errors.append("COMPILER_UNAVAILABLE")
            else:
                checks["compiler_replay"] = False
                errors.append("COMPILER_DRIVER_UNSUPPORTED")
            strict_certified = (
                ok_flag
                and bool(syn_ok)
                and bool(checks["compiler_replay"])
                and schema_ok
                and cert_hash_ok
                and code_hash_ok
                and (univ_ok or not verify_universe)
            )
    elif tier == "BOUNDARY_VERIFIED":
        ok_flag = cert.get("ok") is True and bool(code.strip())
        if not ok_flag:
            checks["boundary_replay"] = False
            errors.append("EMPTY_BOUNDARY_CODE")
        else:
            syn_ok, syn_err = driver.check_syntax(code)
            checks["syntax_valid"] = bool(syn_ok)
            if not syn_ok:
                errors.append(f"SYNTAX_ERROR:{syn_err or 'invalid syntax'}")
            try:
                elab = _run_boundary_elaboration(code)
                elab_ok = bool(elab.ok) and str(getattr(elab, "certificate_tier", "") or "") == "BOUNDARY_VERIFIED"
                checks["boundary_replay"] = elab_ok
                if not elab_ok:
                    rk = getattr(elab, "refusal_kind", None) or "BOUNDARY_REPLAY_FAILED"
                    errors.append(str(rk))
                strict_certified = (
                    ok_flag
                    and bool(syn_ok)
                    and elab_ok
                    and schema_ok
                    and cert_hash_ok
                    and code_hash_ok
                    and (univ_ok or not verify_universe)
                )
            except Exception as exc:
                checks["boundary_replay"] = False
                errors.append(f"BOUNDARY_REPLAY_ERROR:{exc}")
    elif tier == "ASSUMPTION_SCOPED":
        ok_flag = cert.get("ok") is True and bool(code.strip())
        assump = list(cert.get("assumptions") or ())
        has_assumptions = len(assump) > 0 and bool(cert.get("assumption_scoped", False))
        checks["assumptions_recorded"] = has_assumptions
        if not has_assumptions:
            errors.append("MISSING_ASSUMPTION_LEDGER")
        syn_ok, syn_err = driver.check_syntax(code) if code.strip() else (False, "Empty code")
        checks["syntax_valid"] = bool(syn_ok)
        if not syn_ok:
            errors.append(f"SYNTAX_ERROR:{syn_err or 'invalid syntax'}")
        sec_ok, sec_err = driver.validate_security(code) if code.strip() else (False, "Empty code")
        checks["security_valid"] = bool(sec_ok)
        if not sec_ok:
            errors.append(f"SECURITY_VIOLATION:{sec_err or 'policy denied'}")
        # ASSUMPTION_SCOPED is explicitly NEVER strict_certified (relative to unstated user intent).
        strict_certified = False
    elif tier == "REFUSED":
        ref_ok = (cert.get("ok") is False) and (not code.strip())
        checks["refusal_consistent"] = ref_ok
        if not ref_ok:
            errors.append("REFUSED_WITH_CODE")
        strict_certified = False
    elif tier in ("OPEN_WORLD_UNVERIFIED", "SYNTAX_ONLY"):
        syn_ok, syn_err = driver.check_syntax(code) if code.strip() else (False, "Empty code")
        checks["syntax_valid"] = bool(syn_ok)
        if not syn_ok:
            errors.append(f"SYNTAX_ERROR:{syn_err or 'invalid syntax'}")
        strict_certified = False
    else:
        errors.append(f"UNKNOWN_CERTIFICATE_TIER:{tier}")

    av_out: Optional[Dict[str, Any]] = None
    av_obj: Optional[AssuranceVector] = None
    raw_cert_av = cert.get("assurance_vector")
    if isinstance(raw_cert_av, dict):
        av_obj = AssuranceVector.from_dict(raw_cert_av)
        av_ok = av_obj.canonical_tier() == tier and (tier != "REFUSED" or av_obj.refused)
        checks["assurance_vector_consistent"] = av_ok
        if not av_ok:
            errors.append("ASSURANCE_VECTOR_TIER_MISMATCH")
        av_out = av_obj.to_dict()

    if schema_ver == "strata_certificate_v2":
        raw_pog = cert.get("proof_obligation_graph")
        if isinstance(raw_pog, dict):
            pog_obj = ProofObligationGraph.from_dict(raw_pog)
            acyc_ok, _ = pog_obj.validate_acyclic()
            dig_ok = bool(cert.get("pog_sha256")) and cert.get("pog_sha256") == pog_obj.digest()
            checks["pog_valid"] = bool(acyc_ok and dig_ok)
            if not acyc_ok:
                errors.append("INVALID_POG_CYCLE")
            if not dig_ok:
                errors.append("TAMPERED_POG_DIGEST")
            if av_obj is not None:
                if not av_obj.refused:
                    cons_ok = not pog_obj.has_failures()
                else:
                    cons_ok = pog_obj.to_assurance_vector().canonical_tier() != "CERTIFIED_SMC"
                checks["pog_consistent_with_assurance"] = cons_ok
                if not cons_ok:
                    errors.append("POG_ASSURANCE_MISMATCH")
        else:
            checks["pog_valid"] = False
            errors.append("MISSING_POG")
        checks["session_provenance_recorded"] = isinstance(cert.get("session_probed_morphisms"), list)

    if require_certified and not strict_certified:
        errors.append("NOT_STRICTLY_CERTIFIED")

    return CertificateVerificationResult(
        ok=(len(errors) == 0),
        strict_certified=strict_certified,
        certificate_tier=tier,
        checks=checks,
        errors=tuple(errors),
        warnings=tuple(warnings),
        universe_digest=actual_univ_digest,
        code_sha256=expected_code_hash,
        assurance_vector=av_out,
    )


__all__ = [
    "CERTIFICATE_SCHEMA_VERSION",
    "CertificateVerificationResult",
    "KNOWN_CERTIFICATE_TIERS",
    "SUPPORTED_CERTIFICATE_VERSIONS",
    "build_derivation_certificate",
    "compute_universe_digest",
    "seal_certificate_hash",
    "verify_certificate",
]
