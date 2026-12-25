"""
src/strata_pipeline.py — Unified STRATA synthesis pipeline runner.

Connects:
  Layer 0: Unified ProgramTerm Frontend (formal syntax for model-free profiles; neural frontend otherwise)
  Layer 1: Per-Subgoal Morphism Retrieval over manifest signatures and docstrings
  Layer 2: Categorical Derivation Planning with Coherent Cross-Module Coercions & Linear Resource Checks
  Layer 3: Pure Algebraic Derivation Lowering & LanguageBackend Code Emission
  Layer 4/5: Declarative Module Runtime Setups & Optional Sandboxed Execution
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import importlib
import inspect
import json
import logging
import math
import os
import re
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

logger = logging.getLogger(__name__)

try:
    from .assurance import AssuranceLattice
    from .behavioral_oracle import (
        BehavioralOracleSpec,
        filter_behavioral_oracle,
        rank_candidates_with_oracle,
        synthesize_behavioral_oracle,
    )
    from .categorical_planner import (
        CandidateDerivation,
        CategoricalPlanner,
        DerivationResult,
        DerivationStep,
        ProtocolBridgeGap,
    )
    from .coercion_graph import (
        CarrierLattice,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        build_carrier_entry_prototypes,
    )
    from .config import effective_allow_estimated_scalars, settings
    from .conformal_calibrator import analytical_conformal_band
    from .constrained_decoder import TypeConstraintOracle
    from .contract_ir import FormalContractSpec, synthesize_formal_contract
    from .derivation_lowerer import LoweredStep, lower_and_emit
    from .drivers import ElaborationOutcome, LanguageDriver, get_language_driver
    from .dynamic_budget import (
        MonotoneProgressGuard,
        compute_beam_budget,
        compute_cegis_ceiling,
        compute_dynamic_budget,
    )
    from .exemplar_bank import UniverseExemplarBank
    from .frontends import compile_hierarchical_program_term, compile_prompt_to_term, parse_formal_term
    from .frontends.neural_frontend import _count_structural_clauses
    from .intent_ir import IntentTerm, ProgramTerm, TermArg
    from .language_backend import (
        active_language_context,
        get_active_language_backend,
    )
    from .morphism_retriever import CandidateMatch, MorphismRetriever, _tokenize_bm25, build_morphism_document
    from .scheme_db import (
        SCHEME_MODULE_NAME,
        CompiledSchemeUniverse,
        ensure_schemes_compiled,
        load_compiled_schemes,
    )
    from .schema import (
        CORE_STDLIB_MODULES,
        TOP_CARRIERS,
        VOID_CARRIERS,
        ModuleManifest,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
        normalize_typestate,
    )
    from .schema_provider import probe_program_asset_schemas
    from .smt_refinement import SMTRefinementEngine
    from .token_budget import (
        allocate_context_budget,
        fit_items_to_token_budget,
        fit_text_to_token_budget,
        resolve_context_window,
    )
    from .type_system import REFINEMENT_SAT, RefinementAlgebra, UnitAlgebra, parse_carrier
    from .utils import extract_json_object
    from .witness_synthesizer import synthesize_type_directed_script_witness, synthesize_type_directed_witness
except (ImportError, ValueError):
    from assurance import AssuranceLattice
    from behavioral_oracle import (
        BehavioralOracleSpec,
        filter_behavioral_oracle,
        rank_candidates_with_oracle,
        synthesize_behavioral_oracle,
    )
    from categorical_planner import (
        CandidateDerivation,
        CategoricalPlanner,
        DerivationResult,
        DerivationStep,
        ProtocolBridgeGap,
    )
    from coercion_graph import (
        CarrierLattice,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        build_carrier_entry_prototypes,
    )
    from config import effective_allow_estimated_scalars, settings
    from conformal_calibrator import analytical_conformal_band
    from constrained_decoder import TypeConstraintOracle
    from contract_ir import FormalContractSpec, synthesize_formal_contract
    from derivation_lowerer import LoweredStep, lower_and_emit
    from drivers import ElaborationOutcome, LanguageDriver, get_language_driver
    from dynamic_budget import (
        MonotoneProgressGuard,
        compute_beam_budget,
        compute_cegis_ceiling,
        compute_dynamic_budget,
    )
    from exemplar_bank import UniverseExemplarBank
    from frontends import compile_hierarchical_program_term, compile_prompt_to_term, parse_formal_term
    from frontends.neural_frontend import _count_structural_clauses
    from intent_ir import IntentTerm, ProgramTerm, TermArg
    from language_backend import (
        active_language_context,
        get_active_language_backend,
    )
    from morphism_retriever import CandidateMatch, MorphismRetriever, _tokenize_bm25, build_morphism_document
    from scheme_db import (
        SCHEME_MODULE_NAME,
        CompiledSchemeUniverse,
        ensure_schemes_compiled,
        load_compiled_schemes,
    )
    from schema import (
        CORE_STDLIB_MODULES,
        TOP_CARRIERS,
        VOID_CARRIERS,
        ModuleManifest,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
        normalize_typestate,
    )
    from schema_provider import probe_program_asset_schemas
    from smt_refinement import SMTRefinementEngine
    from token_budget import (
        allocate_context_budget,
        fit_items_to_token_budget,
        fit_text_to_token_budget,
        resolve_context_window,
    )
    from type_system import REFINEMENT_SAT, RefinementAlgebra, UnitAlgebra, parse_carrier
    from utils import extract_json_object
    from witness_synthesizer import synthesize_type_directed_script_witness, synthesize_type_directed_witness


@dataclass(frozen=True)
class PipelineRunResult:
    ok: bool
    certificate_tier: str = "REFUSED"
    stage_failed: Optional[str] = None
    refusal_kind: Optional[str] = None
    error: Optional[str] = None
    warnings: Tuple[str, ...] = ()
    program: Optional[ProgramTerm] = None
    derivation: Optional[CandidateDerivation] = None
    derivation_candidates: Tuple[CandidateDerivation, ...] = ()
    lowered_steps: Tuple[LoweredStep, ...] = ()
    code: str = ""
    coercion_count: int = 0
    runtime_setups: Tuple[Dict[str, Any], ...] = ()
    sandbox_result: Optional[Dict[str, Any]] = None
    layer_timings_ms: Dict[str, float] = field(default_factory=dict)
    certificate: Optional[Dict[str, Any]] = None
    dynamic_budget: Optional[Dict[str, Any]] = None
    assurance_vector: Optional[Dict[str, Any]] = None
    session_probed_morphisms: Tuple[str, ...] = ()


def _count_coercions(steps: Iterable[DerivationStep]) -> int:
    total = 0
    for step in steps:
        if step.is_coercion:
            total += 1
        if step.body_steps:
            total += _count_coercions(step.body_steps)
        if step.else_steps:
            total += _count_coercions(step.else_steps)
    return total


def _iter_leaf_steps(steps: Iterable[DerivationStep]) -> Iterable[DerivationStep]:
    for step in steps:
        if step.kind == "call":
            yield step
        if step.body_steps:
            yield from _iter_leaf_steps(step.body_steps)
        if step.else_steps:
            yield from _iter_leaf_steps(step.else_steps)


def _iter_all_steps(steps: Iterable[DerivationStep]) -> Iterable[DerivationStep]:
    for step in steps:
        yield step
        if step.body_steps:
            yield from _iter_all_steps(step.body_steps)
        if step.else_steps:
            yield from _iter_all_steps(step.else_steps)


def _program_has_grounded_computation(program: ProgramTerm, env_keys: Set[str]) -> bool:
    """
    Closed-world non-vacuity check for Judgment 1:
    Returns True iff `program` invokes at least one `kind == "call"` term, OR
    `env_keys` is non-empty and at least one `expr`/`bind` leaf term references
    a pre-bound context variable in `env_keys`.
    """
    def _walk(terms: Iterable[Any]) -> bool:
        for t in terms:
            kind = str(getattr(t, "kind", "call") or "call").strip().lower()
            if kind == "call":
                return True
            if kind in ("loop", "branch", "lambda"):
                if _walk(getattr(t, "body", None) or ()) or _walk(getattr(t, "else_body", None) or ()):
                    return True
                continue
            if env_keys and kind in ("expr", "bind"):
                for inp in (getattr(t, "inputs", None) or ()):
                    if str(inp or "").strip() in env_keys:
                        return True
                params = getattr(t, "params", None) or {}
                if isinstance(params, dict):
                    for pv in params.values():
                        val = getattr(pv, "value", pv)
                        if isinstance(val, str) and val.strip() in env_keys:
                            return True
                expr_txt = str(getattr(t, "expr", None) or "")
                if expr_txt:
                    if get_language_driver(None).extract_referenced_identifiers(expr_txt) & env_keys:
                        return True
        return False

    return _walk(getattr(program, "terms", None) or ())


def _tokenize_prompt_words(text: str) -> Set[str]:
    """Tokenize text into lowercased identifier and alphanumeric word segments."""
    low = str(text or "").lower()
    tokens: Set[str] = set()
    buf_ident: List[str] = []
    buf_alnum: List[str] = []
    for ch in low:
        if ch.isalnum() or ch in ("_", "-"):
            buf_ident.append(ch)
        else:
            if buf_ident:
                tokens.add("".join(buf_ident))
                buf_ident.clear()
        if ch.isalnum():
            buf_alnum.append(ch)
        else:
            if buf_alnum:
                tokens.add("".join(buf_alnum))
                buf_alnum.clear()
    if buf_ident:
        tokens.add("".join(buf_ident))
    if buf_alnum:
        tokens.add("".join(buf_alnum))
    return tokens


def _extract_dep_roots_plain(deps: Iterable[Any], backend: Any = None) -> Set[str]:
    """Extract lowercased top-level module roots from dependency specs via active LanguageBackend."""
    be = backend if backend is not None else get_active_language_backend()
    roots: Set[str] = set()
    for raw_dep in deps or ():
        d_roots, _, _ = be.parse_dependency_spec(str(raw_dep or ""))
        for r in d_roots:
            if r:
                roots.add(r)
    return roots


def _count_prompt_numeric_tokens(prompt: str) -> int:
    """Count distinct digit runs in `prompt`."""
    s = str(prompt or "")
    count = 0
    in_num = False
    for ch in s:
        if ch.isdigit():
            if not in_num:
                count += 1
                in_num = True
        elif ch not in (".", ","):
            in_num = False
    return count


def _format_repair_candidate_hints(cands_by_term: Dict[str, List[Any]], pre_sigs: Iterable[str]) -> str:
    """Build compact typed operation signatures for failed/matched terms to guide Stage-1 repair."""
    lines: List[str] = []
    for tid, cands in list((cands_by_term or {}).items())[:6]:
        if not cands:
            continue
        c_strs: List[str] = []
        for cm in cands[:2]:
            morph = get_attr(cm, "morphism", cm)
            mid = str(get_attr(morph, "morphism_id", None) or get_attr(cm, "morphism_id", "")).strip()
            raw_dom = get_attr(morph, "domain", {}) or {}
            dom_s = ", ".join(
                f"{sk}:{str(get_attr(sv, 'carrier', None) or 'any')}{'*' if get_attr(sv, 'required', True) and get_attr(sv, 'default_value', None) is None else ''}"
                for sk, sv in list(raw_dom.items())[:5]
            )
            raw_cod = get_attr(morph, "codomain", {}) or {}
            cod_s = ", ".join(str(get_attr(sv, "carrier", None) or "any") for sv in list(raw_cod.values())[:2]) or "Unit"
            c_strs.append(f"{mid}({dom_s}) -> {cod_s}")
        if c_strs:
            lines.append(f"  {tid}: " + " | ".join(c_strs))
    if not lines and pre_sigs:
        for ps in list(pre_sigs)[:8]:
            lines.append(f"  {ps}")
    return "\n".join(lines)


def _should_repair_under_specified(
    reason: Optional[str],
    cands_by_term: Dict[str, List[Any]],
    prompt: str,
    allow_estimated: Optional[bool],
    lattice: Any = None,
) -> bool:
    """Permit one repair turn on UNDER_SPECIFIED only when missing slot is computable or estimation is enabled."""
    if allow_estimated:
        return True
    if _count_prompt_numeric_tokens(prompt) < 2:
        return False
    msg = str(reason or "")
    for part in msg.split(";"):
        head = part.split(":", 2)[1].strip() if part.count(":") >= 2 else ""
        if "." in head:
            mid, slot = head.rsplit(".", 1)
            for cands in (cands_by_term or {}).values():
                for cm in cands:
                    morph = get_attr(cm, "morphism", cm)
                    if str(get_attr(morph, "morphism_id", "")).strip() == mid:
                        raw_dom = get_attr(morph, "domain", {}) or {}
                        sobj = raw_dom.get(slot)
                        car = str(get_attr(sobj, "carrier", "") or "").strip().lower()
                        if lattice is not None:
                            if car and lattice.is_subtype(car, "numeric"):
                                return True
                        elif car and get_active_language_backend()._is_numeric_carrier(car, None):
                            return True
    return False


_ENTAILMENT_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["entailed"],
    "additionalProperties": False,
    "properties": {
        "entailed": {"type": "boolean"},
        "mismatch_reason": {"type": ["string", "null"]},
    },
}

def _collect_bound_prompt_literals(program: ProgramTerm) -> Tuple[Dict[str, int], List[float]]:
    """Collect prompt-grounded literal multisets (including external assets) already consumed across `program`."""
    used_strs: Dict[str, int] = {}
    used_nums: List[float] = []
    for t in program.flatten_terms():
        for pv in (t.params or {}).values():
            if (
                pv is None
                or pv.value is None
                or isinstance(pv.value, bool)
                or str(pv.provenance or "").strip().lower() != "prompt"
            ):
                continue
            val = pv.value
            if isinstance(val, (int, float)):
                fval = float(val)
                if math.isfinite(fval):
                    used_nums.append(fval)
                continue
            s_tok = str(val).strip().lower()
            if not s_tok:
                continue
            try:
                f_parsed = float(s_tok.replace(",", ""))
                if math.isfinite(f_parsed):
                    used_nums.append(f_parsed)
                    continue
            except ValueError:
                pass
            used_strs[s_tok] = used_strs.get(s_tok, 0) + 1
    return used_strs, used_nums


def _eta_contract_phantom_asset_loaders(
    program: ProgramTerm,
    cands_by_term: Dict[str, List[Any]],
    h0_thresholds: Dict[str, float],
    normalized_env: Dict[str, ObjectSignature],
    lattice: Any,
) -> Tuple[ProgramTerm, Dict[str, List[Any]], Dict[str, float], List[str]]:
    """
    Open-context eta-contraction: when NO external assets exist in `program.grounded_assets()`
    and a multi-step open-context program begins with a phantom file-loader step whose retrieved
    candidates ALL require an ungrounded `external_asset` while emitting a carrier already bound
    in `normalized_env` (`Gamma_0`), eliminate the phantom loader and rewire consumers directly to
    the matching pre-bound variable.
    """
    warns: List[str] = []
    if (
        program.source_mode != "slm_compiled"
        or not normalized_env
        or program.grounded_assets()
        or len(program.terms) < 2
        or any(t.kind != "call" for t in program.terms)
    ):
        return program, cands_by_term, h0_thresholds, warns

    concrete_env: List[Tuple[str, ObjectSignature]] = [
        (gvar, gsig)
        for gvar, gsig in normalized_env.items()
        if not getattr(gsig, "is_type_var", False)
        and (gsig.carrier or "").strip().lower() not in TOP_CARRIERS
    ]
    if not concrete_env:
        return program, cands_by_term, h0_thresholds, warns

    def _has_req_asset(m_obj: Any) -> bool:
        r_dom = get_attr(m_obj, "domain", None) or {}
        if not isinstance(r_dom, dict):
            return False
        return any(
            derive_value_class(sv) == "external_asset"
            and bool(get_attr(sv, "required", True))
            and get_attr(sv, "default_value", None) is None
            for sv in r_dom.values()
        )

    def _matching_env_var(m_obj: Any) -> Optional[str]:
        r_cod = get_attr(m_obj, "codomain", None) or {}
        if not isinstance(r_cod, dict) or not r_cod:
            return None
        for sv in r_cod.values():
            c_car = str(get_attr(sv, "carrier", None) or "").strip()
            c_car_l = c_car.lower()
            if not c_car or c_car_l in TOP_CARRIERS:
                continue
            for gvar, gsig in concrete_env:
                g_car = (gsig.carrier or "").strip()
                g_car_l = g_car.lower()
                if g_car_l == c_car_l:
                    return gvar
                if lattice is not None and (
                    lattice.is_subtype(g_car, c_car) or lattice.is_subtype(c_car, g_car)
                ):
                    return gvar
        return None

    rewire: Dict[str, str] = {}
    dropped_ids: Set[str] = set()
    kept_terms: List[IntentTerm] = []

    for idx, term in enumerate(program.terms):
        rem_possible = len(program.terms) - len(dropped_ids)
        cands = cands_by_term.get(term.id) or []
        matched_gvar: Optional[str] = None
        if rem_possible >= 2 and cands and all(_has_req_asset(get_attr(cm, "morphism", cm)) for cm in cands):
            for cm in cands:
                matched_gvar = _matching_env_var(get_attr(cm, "morphism", cm))
                if matched_gvar is not None:
                    break
        if matched_gvar is not None:
            dropped_ids.add(term.id)
            rewire[term.id] = matched_gvar
            for ovar in (term.outputs or ()):
                if str(ovar).strip():
                    rewire[str(ovar).strip()] = matched_gvar
            warns.append(
                f"Eliminated phantom ungrounded asset-loader term '{term.id}'; rewired downstream references to pre-bound Gamma_0 variable '{matched_gvar}'."
            )
            continue
        cur_t = term
        if rewire and cur_t.inputs:
            new_inps: List[str] = []
            for inp in cur_t.inputs:
                mapped = rewire.get(inp, inp)
                if mapped not in new_inps:
                    new_inps.append(mapped)
            cur_t = cur_t.model_copy(update={"inputs": new_inps})
        kept_terms.append(cur_t)

    if not dropped_ids or not kept_terms:
        return program, cands_by_term, h0_thresholds, []

    new_deliv = program.deliverable
    if new_deliv and new_deliv in rewire:
        new_deliv = kept_terms[-1].outputs[0] if kept_terms[-1].outputs else None
    new_prog = program.model_copy(update={"terms": kept_terms, "deliverable": new_deliv})
    new_cands = {k: v for k, v in cands_by_term.items() if k not in dropped_ids}
    new_h0 = {k: v for k, v in h0_thresholds.items() if k not in dropped_ids}
    return new_prog, new_cands, new_h0, warns


def _prune_unentailed_disconnected_terms(
    program: ProgramTerm,
    cands_by_term: Dict[str, List[Any]],
    h0_thresholds: Dict[str, float],
    retriever: Any,
) -> Tuple[ProgramTerm, Dict[str, List[Any]], Dict[str, float], List[str]]:
    """
    Remove disconnected distractor call terms in multi-term SLM programs when cross-encoder
    entailment against `raw_prompt` shows >= 1 strongly entailed term alongside strictly
    unentailed, non-lifecycle disconnected candidates.
    """
    warns: List[str] = []
    if (
        program.source_mode != "slm_compiled"
        or len(program.terms) < 2
        or not (program.raw_prompt or "").strip()
        or retriever is None
    ):
        return program, cands_by_term, h0_thresholds, warns

    if (
        getattr(retriever, "rerank_entailment_fn", None) is None
        and getattr(retriever, "rerank_fn", None) is None
        and getattr(retriever, "rerank_batch_fn", None) is None
    ):
        return program, cands_by_term, h0_thresholds, warns

    scored_terms: List[IntentTerm] = [
        t for t in program.terms if t.kind == "call" and cands_by_term.get(t.id)
    ]
    if len(scored_terms) < 2:
        return program, cands_by_term, h0_thresholds, warns

    docs = [
        build_morphism_document(get_attr(cands_by_term[t.id][0], "morphism", cands_by_term[t.id][0]))
        for t in scored_terms
    ]
    _ent_fn = getattr(retriever, "_run_reranker_entailment", None) or retriever._run_reranker_single
    raw_scores = _ent_fn(program.raw_prompt, docs)
    if raw_scores is None or len(raw_scores) != len(scored_terms):
        return program, cands_by_term, h0_thresholds, warns

    eff_alpha = float(getattr(settings, "conformal_alpha", 0.05))
    if hasattr(retriever, "effective_rerank_threshold"):
        tau_h0 = float(retriever.effective_rerank_threshold())
    else:
        tau_conf = getattr(retriever, "_conformal_threshold", None)
        tau_h0 = float(tau_conf if tau_conf is not None else getattr(retriever, "ood_rerank_threshold", 0.5))
    if hasattr(retriever, "effective_rerank_low_threshold"):
        tau_lo = float(retriever.effective_rerank_low_threshold())
    else:
        tau_lo = analytical_conformal_band(tau_h0, eff_alpha).tau_low
    rel_margin = max(0.0, tau_h0 - tau_lo)

    scores = [float(s) for s in raw_scores]
    max_score = max(scores)
    if max_score < tau_h0:
        return program, cands_by_term, h0_thresholds, warns

    def _collect_produced(t: IntentTerm) -> Set[str]:
        out: Set[str] = {t.id} if t.id else set()
        for ov in (t.outputs or ()):
            s = str(ov).strip()
            if s:
                out.add(s)
        for sub in list(t.body or ()) + list(t.else_body or ()):
            out.update(_collect_produced(sub))
        return out

    def _collect_referenced(t: IntentTerm) -> Set[str]:
        refs: Set[str] = {str(iv).strip() for iv in (t.inputs or ()) if str(iv).strip()}
        if t.condition:
            refs.update(get_language_driver(None).extract_referenced_identifiers(str(t.condition)))
        for sub in list(t.body or ()) + list(t.else_body or ()):
            refs.update(_collect_referenced(sub))
        return refs

    def _is_lifecycle_morphism(m_obj: Any) -> bool:
        if get_attr(m_obj, "ambient_effects", None):
            return True
        for side_name in ("domain", "codomain"):
            side = get_attr(m_obj, side_name, None) or {}
            if isinstance(side, dict):
                for sv in side.values():
                    rm = str(get_attr(sv, "resource_mode", None) or "value").strip().lower()
                    if rm in ("acquire", "release"):
                        return True
        return False

    prod_by_idx = [_collect_produced(t) for t in program.terms]
    refs_by_idx = [_collect_referenced(t) for t in program.terms]
    score_by_id = {t.id: sc for t, sc in zip(scored_terms, scores)}

    def _content_tokens(text: str) -> Set[str]:
        return {tok for tok in _tokenize_bm25(str(text or "")) if len(tok) >= 4 or (len(tok) >= 2 and not tok.isascii())}

    prompt_tokens = _content_tokens(program.raw_prompt)

    pruned_ids: Set[str] = set()
    pruned_outputs: Set[str] = set()
    for idx, t in enumerate(program.terms):
        if t.id not in score_by_id:
            continue
        sc = score_by_id[t.id]
        if sc >= tau_h0 or sc > (max_score - rel_margin):
            continue
        inps_i = {str(iv).strip() for iv in (t.inputs or ()) if str(iv).strip()}
        outs_i = prod_by_idx[idx]
        prod_others: Set[str] = set()
        refs_others: Set[str] = set()
        for j in range(len(program.terms)):
            if j != idx:
                prod_others.update(prod_by_idx[j])
                refs_others.update(refs_by_idx[j])
        if (inps_i & prod_others) or (outs_i & refs_others):
            continue
        if _content_tokens(t.intent) & prompt_tokens:
            continue
        if any(
            pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None
            for pv in (t.params or {}).values()
        ):
            continue
        top_m = get_attr(cands_by_term[t.id][0], "morphism", cands_by_term[t.id][0])
        if _is_lifecycle_morphism(top_m):
            continue
        pruned_ids.add(t.id)
        pruned_outputs.update(outs_i)
        warns.append(
            f"Pruned disconnected unentailed distractor term '{t.id}' ({t.intent!r}; prompt_entailment={sc:.3f} vs max={max_score:.3f})."
        )

    if not pruned_ids or len(pruned_ids) >= len(program.terms):
        return program, cands_by_term, h0_thresholds, []

    kept_terms = [t for t in program.terms if t.id not in pruned_ids]
    new_deliv = program.deliverable
    if new_deliv and new_deliv in pruned_outputs:
        new_deliv = kept_terms[-1].outputs[0] if kept_terms[-1].outputs else None
    new_prog = program.model_copy(update={"terms": kept_terms, "deliverable": new_deliv})
    new_cands = {k: v for k, v in cands_by_term.items() if k not in pruned_ids}
    new_h0 = {k: v for k, v in h0_thresholds.items() if k not in pruned_ids}
    return new_prog, new_cands, new_h0, warns


def _collect_term_produced_vars(term: IntentTerm) -> Set[str]:
    out: Set[str] = {term.id} if term.id else set()
    for ov in (term.outputs or ()):
        s = str(ov).strip()
        if s:
            out.add(s)
    for sub in list(term.body or ()) + list(term.else_body or ()):
        out.update(_collect_term_produced_vars(sub))
    return out


def _collect_term_referenced_vars(term: IntentTerm) -> Set[str]:
    refs: Set[str] = {str(iv).strip() for iv in (term.inputs or ()) if str(iv).strip()}
    if term.condition:
        refs.update(get_language_driver(None).extract_referenced_identifiers(str(term.condition)))
    for sub in list(term.body or ()) + list(term.else_body or ()):
        refs.update(_collect_term_referenced_vars(sub))
    return refs


def _intent_content_tokens(text: str) -> Set[str]:
    return {
        tok for tok in _tokenize_bm25(str(text or ""))
        if len(tok) >= 2 and not tok.isdigit()
    }


def _eta_contract_unentailed_terminal_sinks(
    program: ProgramTerm,
    ret_res: Any,
) -> Tuple[ProgramTerm, Any, List[str]]:
    """
    Graph-theoretic eta-contraction for vacuous terminal sink call nodes flagged by H_0.
    Contracts OOD terms only when EVERY OOD term is an unparameterized topological sink
    whose inputs all come from surviving terms (no assets) and whose intent shares zero
    content tokens with the user prompt, leaving >= 1 surviving term and zero OOD terms.
    """
    if (
        program.source_mode != "slm_compiled"
        or len(program.terms) < 2
        or not getattr(ret_res, "ood_terms", None)
        or not (program.raw_prompt or "").strip()
    ):
        return program, ret_res, []

    ood_ids = set(ret_res.ood_terms.keys())
    surviving_terms = [t for t in program.terms if t.id not in ood_ids]
    if not surviving_terms:
        return program, ret_res, []

    produced_by_surviving: Set[str] = set()
    for t in surviving_terms:
        produced_by_surviving.update(_collect_term_produced_vars(t))

    asset_keys = set(program.grounded_assets().keys())
    prompt_tokens = _intent_content_tokens(program.raw_prompt)
    prod_by_idx = [_collect_term_produced_vars(t) for t in program.terms]
    refs_by_idx = [_collect_term_referenced_vars(t) for t in program.terms]

    contractable: List[Tuple[int, IntentTerm, List[str]]] = []
    for idx, t in enumerate(program.terms):
        if t.id not in ood_ids:
            continue
        if t.kind != "call":
            return program, ret_res, []
        if any(pv.value is not None for pv in (t.params or {}).values()):
            return program, ret_res, []
        inps = [str(iv).strip() for iv in (t.inputs or ()) if str(iv).strip()]
        if not inps or (set(inps) & asset_keys) or not all(iv in produced_by_surviving for iv in inps):
            return program, ret_res, []
        refs_others: Set[str] = set()
        for j in range(len(program.terms)):
            if j != idx:
                refs_others.update(refs_by_idx[j])
        if prod_by_idx[idx] & refs_others:
            return program, ret_res, []
        if _intent_content_tokens(t.intent) & prompt_tokens:
            return program, ret_res, []
        contractable.append((idx, t, inps))

    if len(contractable) != len(ood_ids):
        return program, ret_res, []

    contract_ids = {t.id for _, t, _ in contractable}
    sink_to_in: Dict[str, str] = {}
    warns: List[str] = []
    for idx, t, inps in contractable:
        fallback_in = inps[-1]
        for out_sym in prod_by_idx[idx]:
            sink_to_in[out_sym] = fallback_in
        warns.append(
            f"Eta-contracted unentailed vacuous terminal sink '{t.id}' ({t.intent!r}) -> deliverable '{fallback_in}'."
        )

    kept_terms = [t for t in program.terms if t.id not in contract_ids]
    new_deliv = program.deliverable
    if new_deliv and new_deliv in sink_to_in:
        candidate_deliv = sink_to_in[new_deliv]
        if candidate_deliv in produced_by_surviving:
            new_deliv = candidate_deliv
        elif kept_terms[-1].outputs:
            new_deliv = kept_terms[-1].outputs[0]
        else:
            new_deliv = None

    new_prog = program.model_copy(update={"terms": kept_terms, "deliverable": new_deliv})
    new_ret = replace(
        ret_res,
        candidates_by_term={k: v for k, v in ret_res.candidates_by_term.items() if k not in contract_ids},
        ood_terms={k: v for k, v in ret_res.ood_terms.items() if k not in contract_ids},
        h0_thresholds={k: v for k, v in ret_res.h0_thresholds.items() if k not in contract_ids},
    )
    return new_prog, new_ret, warns


def _is_pure_morphism(m_obj: Any) -> bool:
    if m_obj is None:
        return False
    if get_attr(m_obj, "ambient_effects", None):
        return False
    if bool(get_attr(m_obj, "stateful_allocation", False)):
        return False
    if bool(get_attr(m_obj, "writes_sink", False)):
        return False
    for side_name in ("domain", "codomain"):
        side = get_attr(m_obj, side_name, None) or {}
        if isinstance(side, dict):
            for sv in side.values():
                rm = str(get_attr(sv, "resource_mode", None) or "value").strip().lower()
                if rm != "value":
                    return False
    return True


def _collect_step_referenced_vars(steps: Sequence[DerivationStep]) -> Set[str]:
    refs: Set[str] = set()
    for st in steps:
        for src in (st.domain_wiring or {}).values():
            s = str(src).strip()
            if s:
                refs.add(s)
        if st.condition:
            refs.update(get_language_driver(None).extract_referenced_identifiers(str(st.condition)))
        if st.body_steps:
            refs.update(_collect_step_referenced_vars(st.body_steps))
        if st.else_steps:
            refs.update(_collect_step_referenced_vars(st.else_steps))
    return refs


def _is_list_carrier(carrier: Any, lattice: Any = None) -> bool:
    s = str(carrier or "").strip()
    if not s:
        return False
    return get_active_language_backend()._is_sequence_carrier(s, lattice)


def _coalesce_redundant_pure_calls(
    derivation: CandidateDerivation,
    program: ProgramTerm,
    lattice: Any,
) -> Tuple[CandidateDerivation, ProgramTerm, List[str]]:
    """
    Pure-call idempotent deduplication, list-slot monoid coalescing, and single-slot
    refinement substring deduplication across independent parallel leaf call steps.
    """
    if program.source_mode != "slm_compiled" or len(derivation.steps) < 2:
        return derivation, program, []

    referenced_vars = _collect_step_referenced_vars(derivation.steps)
    term_by_id: Dict[str, IntentTerm] = {t.id: t for t in program.terms}
    prompt_low = str(program.raw_prompt or "").lower()

    def _aligned_prompt_params(st: DerivationStep, t_obj: IntentTerm) -> Optional[Tuple[Dict[str, Any], Dict[str, str], Dict[str, Any]]]:
        raw_dom = get_attr(st.morphism, "domain", None) or {}
        if not isinstance(raw_dom, dict):
            return None
        d_smap = get_attr(st.morphism, "domain_slot_map", None)
        aligned = align_term_params_to_domain(t_obj.params, raw_dom, d_smap if isinstance(d_smap, dict) else None)
        prompt_keys = {
            pk for pk, pv in (t_obj.params or {}).items()
            if pv is not None and pv.value is not None and pv.provenance == "prompt"
        }
        mapped_prompt_keys = {pk for pk in aligned.values() if pk in prompt_keys}
        if mapped_prompt_keys != prompt_keys:
            return None
        slot_vals: Dict[str, Any] = {}
        slot_to_pk: Dict[str, str] = {}
        for sk, pk in aligned.items():
            pv = t_obj.params.get(pk)
            if pv is not None and pv.value is not None and pv.provenance == "prompt":
                slot_vals[sk] = pv.value
                slot_to_pk[sk] = pk
        return slot_vals, slot_to_pk, raw_dom

    kept_steps: List[DerivationStep] = []
    kept_meta: List[Optional[Tuple[Dict[str, Any], Dict[str, str], Dict[str, Any], str]]] = []
    dropped_term_ids: Set[str] = set()
    dropped_out_to_kept: Dict[str, str] = {}
    term_params_overrides: Dict[str, Dict[str, TermArg]] = {}
    warns: List[str] = []

    for st in derivation.steps:
        eligible = (
            not st.is_coercion
            and not st.is_prerequisite
            and st.kind == "call"
            and bool(st.morphism_id)
            and _is_pure_morphism(st.morphism)
            and (not st.output_var or st.output_var not in referenced_vars)
            and st.intent_term_id in term_by_id
        )
        cur_meta: Optional[Tuple[Dict[str, Any], Dict[str, str], Dict[str, Any], str]] = None
        if eligible:
            t_cur = term_by_id[st.intent_term_id]
            ap_cur = _aligned_prompt_params(st, t_cur)
            if ap_cur is not None:
                s_vals, s_pks, r_dom = ap_cur
                cur_meta = (s_vals, s_pks, r_dom, st.intent_term_id)

        merged = False
        if cur_meta is not None:
            vals_j, _pks_j, raw_dom, tid_j = cur_meta
            for k_idx, prev_st in enumerate(kept_steps):
                prev_m = kept_meta[k_idx]
                if prev_m is None:
                    continue
                if prev_st.morphism_id != st.morphism_id:
                    continue
                if (prev_st.domain_wiring or {}) != (st.domain_wiring or {}):
                    continue
                vals_i, pks_i, dom_i, tid_i = prev_m
                all_keys = set(vals_i) | set(vals_j)
                diff_keys = [
                    sk for sk in all_keys
                    if (sk in vals_i) != (sk in vals_j) or vals_i.get(sk) != vals_j.get(sk)
                ]

                if not diff_keys:
                    # Case A: Exact idempotent duplicate
                    merged = True
                    warns.append(
                        f"Deduplicated exact idempotent pure call '{tid_j}' ({st.morphism_id}) into '{tid_i}'."
                    )
                elif len(diff_keys) == 1:
                    sk = diff_keys[0]
                    slot_def = dom_i.get(sk) if sk in dom_i else raw_dom.get(sk)
                    slot_carrier = get_attr(slot_def, "carrier", None) if slot_def is not None else None
                    if (
                        slot_def is not None
                        and _is_list_carrier(slot_carrier, lattice)
                        and sk in vals_i
                        and sk in vals_j
                        and isinstance(vals_i[sk], list)
                        and isinstance(vals_j[sk], list)
                    ):
                        # Case B: List-slot monoid coalescing
                        merged_list = list(vals_i[sk]) + [x for x in vals_j[sk] if x not in vals_i[sk]]
                        vals_i[sk] = merged_list
                        pk_i = pks_i.get(sk, sk)
                        base_params = term_params_overrides.setdefault(tid_i, dict(term_by_id[tid_i].params))
                        orig_arg = base_params.get(pk_i)
                        base_params[pk_i] = TermArg(
                            value=merged_list,
                            provenance="prompt",
                            value_class=(orig_arg.value_class if orig_arg is not None else derive_value_class(slot_def)),
                        )
                        merged = True
                        warns.append(
                            f"Coalesced list-slot monoid '{sk}' on pure call '{tid_j}' ({st.morphism_id}) into '{tid_i}'."
                        )
                    elif (
                        slot_def is not None
                        and not _is_list_carrier(slot_carrier, lattice)
                        and derive_value_class(slot_def) not in ("identifier", "external_asset")
                        and sk in vals_i
                        and sk in vals_j
                        and isinstance(vals_i[sk], str)
                        and isinstance(vals_j[sk], str)
                    ):
                        # Case C: Single-slot refinement substring duplicate
                        norm_a = " ".join(_tokenize_bm25(vals_i[sk]))
                        norm_b = " ".join(_tokenize_bm25(vals_j[sk]))
                        if norm_a and norm_b and (norm_a in norm_b or norm_b in norm_a):
                            in_p_a = vals_i[sk].strip().lower() in prompt_low
                            in_p_b = vals_j[sk].strip().lower() in prompt_low
                            if in_p_b and not in_p_a:
                                vals_i[sk] = vals_j[sk]
                                pk_i = pks_i.get(sk, sk)
                                base_params = term_params_overrides.setdefault(tid_i, dict(term_by_id[tid_i].params))
                                orig_arg = base_params.get(pk_i)
                                base_params[pk_i] = TermArg(
                                    value=vals_j[sk],
                                    provenance="prompt",
                                    value_class=(orig_arg.value_class if orig_arg is not None else derive_value_class(slot_def)),
                                )
                            merged = True
                            warns.append(
                                f"Deduplicated refinement-substring pure call '{tid_j}' ({st.morphism_id}, slot='{sk}') into '{tid_i}'."
                            )
                if merged:
                    dropped_term_ids.add(tid_j)
                    if st.output_var and prev_st.output_var:
                        dropped_out_to_kept[st.output_var] = prev_st.output_var
                    if prev_st.output_var:
                        dropped_out_to_kept[tid_j] = prev_st.output_var
                    break

        if not merged:
            kept_steps.append(st)
            kept_meta.append(cur_meta)

    if not dropped_term_ids and not term_params_overrides:
        return derivation, program, []

    new_terms: List[IntentTerm] = []
    for t in program.terms:
        if t.id in dropped_term_ids:
            continue
        if t.id in term_params_overrides:
            new_terms.append(t.model_copy(update={"params": term_params_overrides[t.id]}))
        else:
            new_terms.append(t)

    new_deliv = program.deliverable
    if new_deliv and new_deliv in dropped_out_to_kept:
        new_deliv = dropped_out_to_kept[new_deliv]

    new_prog = program.model_copy(update={"terms": new_terms, "deliverable": new_deliv})
    new_deriv = replace(derivation, steps=tuple(kept_steps))
    return new_deriv, new_prog, warns


_DEFAULT_SCHEME_UNIVERSE_CACHE: Dict[
    Tuple[str, str],
    Tuple[Tuple[Tuple[str, int, int], ...], CompiledSchemeUniverse],
] = {}


class StrataPipeline:
    """Single canonical, hot-swappable pipeline orchestrator over a compiled categorical universe."""

    def __init__(
        self,
        morphisms: Iterable[Any],
        lattice: Any,
        *,
        has_llm: bool = False,
        generate_fn: Optional[Callable[..., str]] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        rerank_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        rerank_batch_fn: Optional[Callable[[Sequence[Tuple[str, List[str]]]], List[List[float]]]] = None,
        rerank_entailment_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        choice_scorer_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        choice_scorer_weight: Optional[float] = None,
        entailment_verify_fn: Optional[Callable[[str, str], Tuple[bool, str]]] = None,
        path_completer_fn: Optional[Callable[[str, str, str], List[str]]] = None,
        schema_bind_fn: Optional[Callable[..., Any]] = None,
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        module_runtime_setups: Optional[Dict[str, Dict[str, Any]]] = None,
        module_imports: Optional[Dict[str, List[str]]] = None,
        module_aliases: Optional[Dict[str, List[str]]] = None,
        core_modules: Optional[Iterable[str]] = None,
        pure_methods_by_module: Optional[Dict[str, Iterable[str]]] = None,
        language_spec: Optional[Any] = None,
        units: Optional[Dict[str, Any]] = None,
        max_coercion_hops: Optional[int] = None,
        enable_prerequisite_planning: Optional[bool] = None,
        max_prerequisite_hops: Optional[int] = None,
        enable_stage1_preretrieval: Optional[bool] = None,
        max_repair_turns: Optional[int] = None,
        enable_bidirectional_elaboration: Optional[bool] = None,
        max_elaboration_repairs: Optional[int] = None,
        allow_model_estimated_scalars: Optional[bool] = None,
        enable_dynamic_contract_synthesis: Optional[bool] = None,
        enable_behavioral_oracle: Optional[bool] = None,
        enable_micro_universe_injection: Optional[bool] = None,
        contract_generate_fn: Optional[Callable[..., str]] = None,
        oracle_generate_fn: Optional[Callable[..., str]] = None,
        precomputed_coercion_paths: Optional[Dict[Tuple[str, str, bool], List[Tuple[str, ...]]]] = None,
        precomputed_bm25: Optional[Dict[str, Any]] = None,
        scheme_universe: Optional[CompiledSchemeUniverse] = None,
    ) -> None:
        self.morphisms: List[Any] = list(morphisms)
        if lattice is not None and hasattr(lattice, "validate_acyclic"):
            cycles = lattice.validate_acyclic()
            if cycles:
                raise ValueError("; ".join(cycles))
        self.lattice = lattice
        self.unit_algebra = UnitAlgebra(units)
        self.has_llm = bool(has_llm)
        self.enable_stage1_preretrieval = (
            bool(settings.enable_stage1_preretrieval)
            if enable_stage1_preretrieval is None
            else bool(enable_stage1_preretrieval)
        )
        self._explicit_max_repair_turns = max_repair_turns is not None
        self.max_repair_turns = max(
            0,
            int(settings.max_repair_turns if max_repair_turns is None else max_repair_turns),
        )
        self.enable_bidirectional_elaboration = (
            bool(settings.enable_bidirectional_elaboration)
            if enable_bidirectional_elaboration is None
            else bool(enable_bidirectional_elaboration)
        )
        self._explicit_max_elaboration_repairs = max_elaboration_repairs is not None
        self.max_elaboration_repairs = max(
            0,
            int(settings.max_elaboration_repairs if max_elaboration_repairs is None else max_elaboration_repairs),
        )
        self.allow_model_estimated_scalars = allow_model_estimated_scalars
        self._enable_dynamic_contract_synthesis = enable_dynamic_contract_synthesis
        self._enable_behavioral_oracle = enable_behavioral_oracle
        self._enable_micro_universe_injection = enable_micro_universe_injection
        self.contract_generate_fn = contract_generate_fn
        self.oracle_generate_fn = oracle_generate_fn
        self._universe_sig_index: Optional[Any] = None
        self.generate_fn = generate_fn
        self.entailment_verify_fn = entailment_verify_fn
        self.schema_bind_fn = schema_bind_fn
        self.sandbox_exec_fn = sandbox_exec_fn
        self.language_spec = language_spec
        self.language_driver: LanguageDriver = get_language_driver(language_spec)
        self.language_backend = self.language_driver.backend if language_spec is not None else None
        self.module_runtime_setups: Dict[str, Dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (module_runtime_setups or {}).items()
            if str(k).strip() and isinstance(v, dict)
        }
        self.module_imports: Dict[str, List[str]] = {
            str(k).strip().lower(): [str(imp).strip().lower() for imp in v if str(imp).strip()]
            for k, v in (module_imports or {}).items()
            if str(k).strip() and isinstance(v, (list, tuple))
        }
        self.core_modules: Set[str] = {
            str(m).strip().lower() for m in (core_modules or ()) if str(m).strip()
        }
        self._declared_module_aliases: Dict[str, List[str]] = {
            str(k).strip().lower(): [str(a).strip().lower() for a in v if str(a).strip()]
            for k, v in (module_aliases or {}).items()
            if str(k).strip() and isinstance(v, (list, tuple))
        }
        self.loaded_modules: List[str] = sorted(
            {
                str(get_attr(m, "module_name", None) or "").strip().lower()
                for m in self.morphisms
                if str(get_attr(m, "module_name", None) or "").strip()
            }
            | set(self.module_imports.keys())
        )
        loaded_set: Set[str] = set(self.loaded_modules)
        self._alias_to_module, self._module_to_aliases = self._build_alias_maps(loaded_set)
        self._morphism_prefix_to_module: Dict[str, str] = self._build_morphism_prefix_map(loaded_set)
        self._subcapability_to_modules: Dict[str, Set[str]] = self._build_subcapability_map(loaded_set)
        self._carrier_prototypes: Dict[str, ObjectSignature] = build_carrier_entry_prototypes(self.morphisms, lattice)
        self.missing_imported_modules: Dict[str, List[str]] = {}
        self.import_warnings: Tuple[str, ...] = ()
        imp_warns: List[str] = []
        for mod, imps in sorted(self.module_imports.items()):
            missing = [imp for imp in imps if imp not in loaded_set]
            if missing:
                self.missing_imported_modules[mod] = missing
                imp_warns.append(
                    f"Module '{mod}' declares import(s) {missing} not present in loaded modules."
                )
        self.import_warnings = tuple(imp_warns)

        self.coercion_graph = CoercionSubcategory.build(
            self.morphisms,
            lattice,
            precomputed_paths=precomputed_coercion_paths,
        )
        eff_prereq = (
            bool(settings.enable_prerequisite_planning)
            if enable_prerequisite_planning is None
            else bool(enable_prerequisite_planning)
        )
        self.prerequisite_graph = (
            PrerequisiteGraph.build(self.morphisms, lattice) if eff_prereq else None
        )
        self.retriever = MorphismRetriever(
            self.morphisms,
            embed_fn=embed_fn,
            rerank_fn=rerank_fn,
            rerank_batch_fn=rerank_batch_fn,
            rerank_entailment_fn=rerank_entailment_fn,
            precomputed_bm25=precomputed_bm25,
            module_hint_bonus=settings.retrieval_module_hint_bonus,
            lattice=lattice,
        )
        if bool(getattr(settings, "enable_auto_conformal_calibration", True)) and (
            embed_fn is not None or rerank_fn is not None or rerank_batch_fn is not None or rerank_entailment_fn is not None
        ):
            cal = self.retriever.auto_calibrate_conformal(
                alpha=float(getattr(settings, "conformal_alpha", 0.05)),
                core_modules=self.core_modules,
                allow_small_universe=bool(getattr(settings, "enable_dynamic_small_universe_calibration", True)),
            )
            if cal and "cascade_band_low" in cal and "cascade_band_high" in cal:
                for fn in (rerank_fn, rerank_batch_fn, rerank_entailment_fn):
                    setter = getattr(fn, "set_dynamic_band", None)
                    if callable(setter):
                        setter(cal["cascade_band_low"], cal["cascade_band_high"])
                        break
            if cal and "tau_rerank" in cal and "tau_rerank_secondary" in cal:
                for fn in (rerank_batch_fn, rerank_fn, rerank_entailment_fn):
                    align_setter = getattr(fn, "set_secondary_alignment", None)
                    if callable(align_setter):
                        align_setter(cal["tau_rerank"], cal["tau_rerank_secondary"])
                        break
        self.pure_methods_by_module: Dict[str, List[str]] = {
            str(k).strip().lower(): [str(m).strip().lower() for m in (vs or ()) if str(m).strip()]
            for k, vs in (pure_methods_by_module or {}).items()
            if str(k).strip()
        }
        self.extra_pure_methods: Set[str] = {
            m for vs in self.pure_methods_by_module.values() for m in vs
        }
        _init_amb_temp = None
        if getattr(settings, "ambiguity_temperature", None) is None and hasattr(self.retriever, "effective_temperature"):
            _use_rr_init = bool(self.retriever.rerank_fn is not None or self.retriever.rerank_batch_fn is not None)
            _init_amb_temp = self.retriever.effective_temperature(use_rerank=_use_rr_init)
        self.planner = CategoricalPlanner(
            self.coercion_graph,
            lattice,
            choice_scorer_fn=choice_scorer_fn,
            choice_scorer_weight=choice_scorer_weight,
            path_completer_fn=path_completer_fn,
            max_coercion_hops=max_coercion_hops,
            ambiguity_temperature=_init_amb_temp,
            prerequisite_graph=self.prerequisite_graph,
            enable_prerequisite_planning=enable_prerequisite_planning,
            max_prerequisite_hops=max_prerequisite_hops,
            unit_algebra=self.unit_algebra,
            allow_model_estimated_scalars=allow_model_estimated_scalars,
            carrier_prototypes=self._carrier_prototypes,
            morphisms=self.morphisms,
            hole_generate_fn=generate_fn,
            core_modules=self.core_modules,
            extra_pure_methods=self.extra_pure_methods,
        )
        self.scheme_universe: Optional[CompiledSchemeUniverse] = scheme_universe
        self._scheme_view_cache: OrderedDict[Tuple[str, ...], Tuple[MorphismRetriever, CategoricalPlanner]] = OrderedDict()
        self._choice_scorer_fn = choice_scorer_fn
        self._choice_scorer_weight = choice_scorer_weight
        self._path_completer_fn = path_completer_fn
        self._max_coercion_hops = max_coercion_hops
        self._enable_prerequisite_planning = enable_prerequisite_planning
        self._max_prerequisite_hops = max_prerequisite_hops

    def _build_morphism_prefix_map(self, loaded_set: Set[str]) -> Dict[str, str]:
        """Map unambiguous dotted morphism namespace prefixes (e.g. `prob_dist` from `prob_dist.binomial`) to their loaded module."""
        prefix_mods: Dict[str, Set[str]] = {}
        for m in self.morphisms:
            mid = str(get_attr(m, "morphism_id", None) or "").strip()
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mid or not mod or mod not in loaded_set or "." not in mid:
                continue
            prefix = mid.split(".", 1)[0].strip().lower()
            if prefix:
                prefix_mods.setdefault(prefix, set()).add(mod)
        return {p: next(iter(mods)) for p, mods in prefix_mods.items() if len(mods) == 1}

    def _build_subcapability_map(self, loaded_set: Set[str]) -> Dict[str, Set[str]]:
        """
        Infer module sub-namespaces dynamically from declared dependencies and template chains
        (e.g. `<mod>.<subattr>.<fn>` or `from <mod>.<subattr> import ...`).
        """
        sub_to_mods: Dict[str, Set[str]] = {}
        for m in self.morphisms:
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mod or mod not in loaded_set or mod in self.core_modules:
                continue
            mod_refs: Set[str] = {mod} | set(self._module_to_aliases.get(mod, ()))
            be = self.language_backend or get_active_language_backend()
            for raw_dep in (get_attr(m, "dependencies", ()) or ()):
                ds = str(raw_dep or "").strip()
                if not ds:
                    continue
                _, sub_pairs, aliases_d = be.parse_dependency_spec(ds)
                for al_name in aliases_d:
                    mod_refs.add(al_name)
                for root_s, sub_s in sub_pairs:
                    if root_s in mod_refs and sub_s.isidentifier():
                        sub_to_mods.setdefault(sub_s, set()).add(mod)

            tmpl = str(get_attr(m, "code_template", None) or "")
            if "." in tmpl:
                cleaned = "".join(ch if (ch.isalnum() or ch in ("_", ".")) else " " for ch in tmpl)
                for tok in cleaned.split():
                    if tok.count(".") < 2:
                        continue
                    segs = tok.split(".")
                    if segs[0].lower() in mod_refs and segs[1].isidentifier():
                        sub_l = segs[1].lower()
                        if len(sub_l) >= 3:
                            sub_to_mods.setdefault(sub_l, set()).add(mod)

        # Register unambiguous morphism-ID capability tokens belonging exclusively to one loaded module
        mid_tok_to_mods: Dict[str, Set[str]] = {}
        for m in self.morphisms:
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mod or mod not in loaded_set or mod in self.core_modules:
                continue
            mid = str(get_attr(m, "morphism_id", None) or "").strip()
            if not mid:
                continue
            mod_refs_m = {mod} | set(self._module_to_aliases.get(mod, ()))
            norm_chars: List[str] = []
            for idx_c, ch in enumerate(mid):
                if ch.isalnum():
                    if (
                        idx_c > 0
                        and ch.isupper()
                        and mid[idx_c - 1].islower()
                    ):
                        norm_chars.append(" ")
                    norm_chars.append(ch.lower())
                else:
                    norm_chars.append(" ")
            for seg in "".join(norm_chars).split():
                if len(seg) >= 3 and not seg.isdigit() and seg not in mod_refs_m:
                    mid_tok_to_mods.setdefault(seg, set()).add(mod)
        for seg, mods_s in mid_tok_to_mods.items():
            if len(mods_s) == 1:
                sole_mod = next(iter(mods_s))
                aliased = self._alias_to_module.get(seg)
                if aliased is None or aliased == sole_mod:
                    sub_to_mods.setdefault(seg, set()).add(sole_mod)
        return sub_to_mods

    def _build_alias_maps(self, loaded_set: Set[str]) -> Tuple[Dict[str, str], Dict[str, Set[str]]]:
        """Build bidirectional module alias maps from loaded modules, manifest aliases, and morphism dependencies."""
        alias_to_mod: Dict[str, str] = {}
        mod_to_aliases: Dict[str, Set[str]] = {}

        for mod in sorted(loaded_set):
            alias_to_mod[mod] = mod
            mod_to_aliases.setdefault(mod, set()).add(mod)

        for mod, aliases in self._declared_module_aliases.items():
            if mod not in loaded_set:
                continue
            for al in aliases:
                alias_to_mod.setdefault(al, mod)
                mod_to_aliases.setdefault(mod, set()).add(al)

        mod_dep_counts: Dict[str, Dict[str, int]] = {}
        for m in self.morphisms:
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mod or mod not in loaded_set:
                continue
            deps = get_attr(m, "dependencies", ()) or ()
            counts = mod_dep_counts.setdefault(mod, {})
            for root in _extract_dep_roots_plain(deps, backend=self.language_backend):
                counts[root] = counts.get(root, 0) + 1

        for mod, counts in mod_dep_counts.items():
            if mod in self.core_modules or not counts:
                continue
            foreign_only = {r: cnt for r, cnt in counts.items() if r not in loaded_set}
            if foreign_only:
                top_pkg = max(foreign_only, key=lambda r: (foreign_only[r], r))
                if counts.get(mod, 0) == 0 and foreign_only[top_pkg] >= max(1, sum(foreign_only.values()) // 2):
                    alias_to_mod.setdefault(top_pkg, mod)
                    mod_to_aliases.setdefault(mod, set()).add(top_pkg)

        return alias_to_mod, mod_to_aliases

    def _resolve_module_constraints(
        self, program: ProgramTerm
    ) -> Tuple[Optional[str], Optional[Set[str]], Dict[str, str], List[str]]:
        """
        Resolve explicit user-specified module constraints into per-term strict filters,
        global allowed module subsets, or an unavailable-module refusal.
        """
        raw_prompt_low = str(program.raw_prompt or "").lower()
        prompt_tokens = _tokenize_prompt_words(program.raw_prompt)
        strict_modules_by_term: Dict[str, str] = {}
        warn_list: List[str] = []

        def _is_grounded_module_mention(raw_name: str, resolved_mod: Optional[str]) -> bool:
            name_l = str(raw_name or "").strip().lower()
            if name_l in prompt_tokens:
                return True
            if "-" in name_l:
                hyph_var = name_l.replace("-", " ")
                if hyph_var in prompt_tokens or (hyph_var and " " in hyph_var and hyph_var in raw_prompt_low):
                    return True
            if resolved_mod is not None:
                under_var = name_l.replace("_", " ")
                if under_var in prompt_tokens or (under_var and " " in under_var and under_var in raw_prompt_low):
                    return True
                for al in self._module_to_aliases.get(resolved_mod, ()):
                    if al in prompt_tokens:
                        return True
                    if " " in al and al in raw_prompt_low:
                        return True
            return False

        if program.source_mode == "formal_syntax":
            for term in program.flatten_terms():
                if term.kind != "call" or not term.module_hint:
                    continue
                hint_l = term.module_hint.strip().lower()
                resolved = self._alias_to_module.get(hint_l)
                if resolved is None:
                    return (
                        f"Explicitly specified module '{hint_l}' is not loaded (loaded: {self.loaded_modules}).",
                        None,
                        {},
                        warn_list,
                    )
                strict_modules_by_term[term.id] = resolved
            return None, None, strict_modules_by_term, warn_list

        required_resolved: Set[str] = set()
        unresolved_reqs: List[Tuple[str, str]] = []
        non_core_loaded_count = sum(1 for m in self.loaded_modules if m not in self.core_modules)
        term_hints_l = {
            str(t.module_hint or "").strip().lower()
            for t in program.flatten_terms()
            if getattr(t, "module_hint", None)
        }
        prompt_mentioned_non_core: Set[str] = set()
        if non_core_loaded_count > 5:
            for mod in self.loaded_modules:
                if mod not in self.core_modules and _is_grounded_module_mention(mod, mod):
                    prompt_mentioned_non_core.add(mod)

        resolved_by_mod: Dict[str, List[str]] = {}
        for req in (program.required_modules or ()):
            req_l = str(req or "").strip().lower()
            if not req_l:
                continue
            resolved = self._alias_to_module.get(req_l)
            if resolved is None:
                resolved = self._morphism_prefix_to_module.get(req_l)
            if resolved is None and len(req_l) >= 4:
                pref_matches = [mod for mod in self.loaded_modules if mod.startswith(req_l)]
                if len(pref_matches) == 1:
                    resolved = pref_matches[0]
            if resolved is None:
                stdlib_mods = (
                    self.language_backend.core_stdlib_modules()
                    if self.language_backend is not None and self.language_backend.core_stdlib_modules()
                    else set(CORE_STDLIB_MODULES)
                )
                if req_l in stdlib_mods:
                    mod_dir = os.fspath(settings.modules_dir or "modules")
                    has_dedicated_manifest = os.path.isfile(os.path.join(mod_dir, f"{req_l}.json"))
                    if not has_dedicated_manifest:
                        for cm in self.core_modules:
                            if cm in self.loaded_modules:
                                resolved = cm
                                break
            if resolved is not None:
                # Ignore an ungrounded non-core hallucination only if it is absent from both prompt and term hints
                # while another explicit non-core domain IS mentioned in the prompt.
                if (
                    non_core_loaded_count > 5
                    and resolved not in self.core_modules
                    and resolved not in term_hints_l
                    and req_l not in term_hints_l
                    and not _is_grounded_module_mention(req_l, resolved)
                    and prompt_mentioned_non_core
                    and resolved not in prompt_mentioned_non_core
                ):
                    warn_list.append(f"Ignored ungrounded required_module '{req}' absent from user prompt.")
                    continue
                required_resolved.add(resolved)
                resolved_by_mod.setdefault(resolved, []).append(str(req))
            else:
                unresolved_reqs.append((str(req), req_l))

        for req_raw, req_l in unresolved_reqs:
            sub_mods = self._subcapability_to_modules.get(req_l, set())
            if not sub_mods and len(req_l) >= 3:
                pref_sub_mods = {
                    m
                    for sub_k, smods in self._subcapability_to_modules.items()
                    if sub_k.startswith(req_l)
                    for m in smods
                }
                if len(pref_sub_mods) == 1:
                    sub_mods = pref_sub_mods
            if sub_mods:
                matched_parent: Optional[str] = None
                overlap_req = sorted(sub_mods & required_resolved)
                if overlap_req:
                    matched_parent = overlap_req[0]
                else:
                    prompt_matched = sorted(
                        m for m in sub_mods if _is_grounded_module_mention(m, m)
                    )
                    if prompt_matched:
                        matched_parent = prompt_matched[0]
                    elif len(sub_mods) == 1:
                        matched_parent = next(iter(sub_mods))
                if matched_parent is not None:
                    required_resolved.add(matched_parent)
                    warn_list.append(
                        f"Resolved module sub-capability '{req_raw}' under loaded module '{matched_parent}'."
                    )
                    continue

            if req_l not in self._morphism_prefix_to_module and not _is_grounded_module_mention(req_l, None):
                warn_list.append(f"Ignored ungrounded required_module '{req_raw}' absent from user prompt.")
                continue
            return (
                f"Explicitly requested module/library '{req_raw}' is not loaded (loaded: {self.loaded_modules}).",
                None,
                {},
                warn_list,
            )

        non_core_required = required_resolved - set(self.core_modules)
        if non_core_required:
            allowed_modules = set(required_resolved) | set(self.core_modules)
            for mod in self.loaded_modules:
                if mod in allowed_modules:
                    continue
                aliases_for_mod = set(self._module_to_aliases.get(mod, ()))
                aliases_for_mod.add(mod)
                for al in aliases_for_mod:
                    if al in prompt_tokens or (len(al) >= 3 and " " in al and al in raw_prompt_low):
                        allowed_modules.add(mod)
                        break
            return None, allowed_modules, strict_modules_by_term, warn_list

        return None, None, strict_modules_by_term, warn_list

    @staticmethod
    def _maybe_build_default_choice_scorer(
        *,
        compiled: Any = None,
        morphisms: Optional[Sequence[Any]] = None,
        lattice: Any = None,
        existing_scorer: Any = None,
    ) -> Any:
        """Lazily attach an optional GNNChoiceScorer when `enable_gnn_scorer` and checkpoint exist."""
        if existing_scorer is not None or not bool(getattr(settings, "enable_gnn_scorer", False)):
            return existing_scorer
        ckpt_raw = str(getattr(settings, "gnn_checkpoint_path", "") or "").strip()
        if not ckpt_raw:
            return existing_scorer
        ckpt_path = ckpt_raw if os.path.isabs(ckpt_raw) else os.path.join(os.fspath(settings.project_root), ckpt_raw)
        if not os.path.isfile(ckpt_path):
            return existing_scorer
        temp = float(getattr(settings, "gnn_scorer_temperature", 1.0) or 1.0)
        for mod_name in ("experiments.gnn.strata_adapter",):
            try:
                adapter_mod = importlib.import_module(mod_name)
                scorer_cls = getattr(adapter_mod, "GNNChoiceScorer", None)
                if scorer_cls is None:
                    continue
                if compiled is not None:
                    return scorer_cls.from_compiled_universe(compiled, ckpt_path=ckpt_path, temperature=temp)
                if morphisms is not None and lattice is not None:
                    return scorer_cls.from_morphisms(morphisms, lattice, ckpt_path=ckpt_path, temperature=temp)
            except Exception:
                continue
        return existing_scorer

    @staticmethod
    def _load_default_scheme_universe() -> Optional[CompiledSchemeUniverse]:
        if not bool(getattr(settings, "enable_algebraic_schemes", True)):
            return None
        try:
            proj_root = os.fspath(settings.project_root)
            schemes_dir = os.path.join(proj_root, "schemes")
            raw_db = str(getattr(settings, "schemes_db_path", "schemes/schemes.db") or "schemes/schemes.db")
            db_path = raw_db if os.path.isabs(raw_db) else os.path.join(proj_root, raw_db)

            def _scheme_stat_sig() -> Tuple[Tuple[str, int, int], ...]:
                entries: List[Tuple[str, int, int]] = []
                if os.path.isdir(schemes_dir):
                    for fname in sorted(os.listdir(schemes_dir)):
                        if fname.endswith(".json"):
                            fp = os.path.join(schemes_dir, fname)
                            try:
                                st = os.stat(fp)
                                entries.append((fname, int(st.st_mtime_ns), int(st.st_size)))
                            except OSError:
                                pass
                if os.path.isfile(db_path):
                    try:
                        st_db = os.stat(db_path)
                        entries.append(("__db__", int(st_db.st_mtime_ns), int(st_db.st_size)))
                    except OSError:
                        pass
                return tuple(entries)

            cache_key = (os.path.abspath(schemes_dir), os.path.abspath(db_path))
            sig_pre = _scheme_stat_sig()
            cached = _DEFAULT_SCHEME_UNIVERSE_CACHE.get(cache_key)
            if cached is not None and cached[0] == sig_pre:
                return cached[1]

            loaded: Optional[CompiledSchemeUniverse] = None
            if os.path.isdir(schemes_dir):
                compiled_p = ensure_schemes_compiled(schemes_dir=schemes_dir, db_path=db_path)
                if compiled_p is not None and os.path.isfile(compiled_p):
                    loaded = load_compiled_schemes(compiled_p)
            if loaded is None and os.path.isfile(db_path):
                loaded = load_compiled_schemes(db_path)
            if loaded is not None:
                _DEFAULT_SCHEME_UNIVERSE_CACHE[cache_key] = (_scheme_stat_sig(), loaded)
            return loaded
        except Exception:
            return None

    def _get_scheme_augmented_engines(
        self,
        active_carriers: Sequence[str],
    ) -> Tuple[MorphismRetriever, CategoricalPlanner, bool]:
        """Project trait-matched Algebraic Schemes into a cached (retriever, planner) pair."""
        if (
            self.scheme_universe is None
            or not bool(getattr(settings, "enable_algebraic_schemes", True))
        ):
            return self.retriever, self.planner, False

        proj = self.scheme_universe.project_for_universe(
            self.loaded_modules,
            self.lattice,
            active_carriers=list(active_carriers) if active_carriers else None,
        )
        if not proj:
            return self.retriever, self.planner, False

        cache_key = tuple(sorted(m.morphism_id for m in proj))
        cached = self._scheme_view_cache.get(cache_key)
        if cached is not None:
            self._scheme_view_cache.move_to_end(cache_key)
            return cached[0], cached[1], True

        aug_lattice = (
            self.scheme_universe.augment_lattice(self.lattice, self.loaded_modules)
            if self.lattice is not None
            else None
        )
        aug_morphs = list(self.morphisms) + list(proj)
        aug_coercion_graph = (
            CoercionSubcategory.build(aug_morphs, aug_lattice)
            if aug_lattice is not None
            else self.coercion_graph
        )
        aug_retriever = self.retriever.with_extra_morphisms(proj, lattice=aug_lattice)

        _aug_amb_temp = None
        if getattr(settings, "ambiguity_temperature", None) is None and hasattr(aug_retriever, "effective_temperature"):
            _use_rr_aug = bool(aug_retriever.rerank_fn is not None or aug_retriever.rerank_batch_fn is not None)
            _aug_amb_temp = aug_retriever.effective_temperature(use_rerank=_use_rr_aug)
        aug_planner = CategoricalPlanner(
            aug_coercion_graph,
            aug_lattice,
            choice_scorer_fn=self._choice_scorer_fn,
            choice_scorer_weight=self._choice_scorer_weight,
            path_completer_fn=self._path_completer_fn,
            max_coercion_hops=self._max_coercion_hops,
            ambiguity_temperature=_aug_amb_temp,
            prerequisite_graph=self.prerequisite_graph,
            enable_prerequisite_planning=self._enable_prerequisite_planning,
            max_prerequisite_hops=self._max_prerequisite_hops,
            unit_algebra=self.unit_algebra,
            allow_model_estimated_scalars=self.allow_model_estimated_scalars,
            carrier_prototypes=self._carrier_prototypes,
            morphisms=aug_morphs,
            hole_generate_fn=self.generate_fn,
            core_modules=self.core_modules,
            extra_pure_methods=self.extra_pure_methods,
        )
        self._scheme_view_cache[cache_key] = (aug_retriever, aug_planner)
        while len(self._scheme_view_cache) > 32:
            self._scheme_view_cache.popitem(last=False)
        return aug_retriever, aug_planner, True

    def _run_public_witness(
        self,
        candidate_code: str,
        witness_spec: Tuple[str, str],
        *,
        is_synthetic_witness: bool = False,
    ) -> Tuple[bool, str]:
        """Execute a public witness strictly through `sandbox_exec_fn` or active `LanguageDriver`."""
        setup_prefix, witness_assertions = witness_spec
        parts = [p for p in (setup_prefix, candidate_code, witness_assertions) if p and p.strip()]
        full_src = "\n\n".join(parts) + "\n"
        try:
            w_res = self.language_driver.execute_confined(
                full_src,
                sandbox_exec_fn=self.sandbox_exec_fn,
                timeout=4.0,
                input_assets=[],
                egress_paths=[],
                runtime_setups=[],
            )
        except Exception as exc:
            return False, f"Public witness execution raised error: {exc}"
        if isinstance(w_res, dict) and w_res.get("success", False):
            return True, ""
        return self.language_driver.classify_witness_failure(
            w_res, is_synthetic_witness=is_synthetic_witness
        )

    def _should_run_aux_synthesis(
        self,
        explicit_flag: Optional[bool],
        setting_name: str,
        dedicated_fn: Optional[Callable[..., str]],
    ) -> Optional[Callable[..., str]]:
        """
        Return the generator callable for optional Layer S / Layer M auxiliary synthesis,
        or None when disabled or when `self.generate_fn` lacks `supports_structured_aux_calls`
        (preventing unexpected extra calls on legacy mock lambdas).
        """
        if explicit_flag is False:
            return None
        if dedicated_fn is not None:
            return dedicated_fn
        if self.generate_fn is None:
            return None
        if explicit_flag is True:
            return self.generate_fn
        if bool(getattr(settings, setting_name, True)) and bool(
            getattr(self.generate_fn, "supports_structured_aux_calls", False)
        ):
            return self.generate_fn
        return None

    def _run_behavioral_oracle_probe(
        self,
        candidate_code: str,
        oracle_spec: BehavioralOracleSpec,
        *,
        function_name: str,
        function_params: Sequence[str],
        seed_inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """Execute a compiled Layer M metamorphic probe inside confined execution."""
        probe_code = self.language_driver.compile_metamorphic_probe(
            oracle_spec,
            function_name=function_name,
            function_params=function_params,
            seed_inputs=seed_inputs,
        )
        if not probe_code:
            return None
        full_src = f"{candidate_code}\n\n{probe_code}\n"
        try:
            p_res = self.language_driver.execute_confined(
                full_src,
                sandbox_exec_fn=self.sandbox_exec_fn,
                timeout=4.0,
                input_assets=[],
                egress_paths=[],
                runtime_setups=[],
            )
        except Exception:
            return None
        return self.language_driver.parse_metamorphic_probe_output(p_res)

    def inject_micro_universe(
        self,
        *,
        targets: Sequence[Any] = (),
        context_code: str = "",
        synthesis_mode: str = "open_assisted",
        generate_fn: Optional[Callable[..., str]] = None,
    ) -> Any:
        """
        Run Layer U live contract-probed micro-universe injection into an immutable
        session overlay. Strict `closed_verified` mode returns an empty overlay
        unless explicitly forced via `enable_micro_universe_injection=True`.
        """
        try:
            from .micro_universe import SessionOverlayUniverse, probe_and_synthesize_micro_universe
        except (ImportError, ValueError):
            from micro_universe import SessionOverlayUniverse, probe_and_synthesize_micro_universe

        mode_l = str(synthesis_mode or "open_assisted").strip().lower()
        if self._enable_micro_universe_injection is False:
            return SessionOverlayUniverse()
        if mode_l == "closed_verified" and self._enable_micro_universe_injection is not True:
            return SessionOverlayUniverse()
        if self._enable_micro_universe_injection is None and not bool(
            getattr(settings, "enable_micro_universe_injection", False)
        ):
            return SessionOverlayUniverse()

        existing_ids = {
            str(get_attr(m, "morphism_id", "") or "")
            for m in self.morphisms
            if str(get_attr(m, "morphism_id", "") or "")
        }
        return probe_and_synthesize_micro_universe(
            driver=self.language_driver,
            lattice=self.lattice,
            targets=targets,
            context_code=context_code,
            generate_fn=generate_fn,
            sandbox_exec_fn=self.sandbox_exec_fn,
            existing_morphism_ids=existing_ids,
        )

    @classmethod
    def from_modules(cls, modules: Iterable[Any], **kwargs: Any) -> "StrataPipeline":
        """Build a live pipeline directly from any collection of ModuleManifest / module JSON dicts."""
        type_parents: Dict[str, Set[str]] = {}
        state_parents: Dict[str, Set[str]] = {}
        top_types: List[str] = []
        type_variances: Dict[str, List[str]] = {}
        variadic_variances: Dict[str, str] = {}
        formats_map: Dict[str, Any] = {}
        units_map: Dict[str, Any] = {}
        all_morphisms: List[Any] = []
        manifest_traits: List[Dict[str, Any]] = []
        setups: Dict[str, Dict[str, Any]] = {}
        imports_map: Dict[str, List[str]] = {}
        aliases_map: Dict[str, List[str]] = {}
        core_set: Set[str] = set()
        prop_schema_map: Dict[str, Any] = {}
        axis_schema_map: Dict[str, Any] = {}
        eff_grades_map: Dict[str, Any] = {}
        pure_methods_map: Dict[str, List[str]] = {}
        lang_spec: Any = kwargs.pop("language_spec", None)
        core_lang_spec: Any = None
        fallback_lang_spec: Any = None

        parsed_manifests_list: List[Any] = [
            raw_mod if isinstance(raw_mod, ModuleManifest) else ModuleManifest(**raw_mod)
            for raw_mod in modules
        ]
        declared_types_set: Set[str] = {
            str(t).strip().lower()
            for mf in parsed_manifests_list
            if isinstance(mf.types, dict)
            for t in mf.types
            if str(t).strip()
        } - set(TOP_CARRIERS) - set(VOID_CARRIERS)

        def _add_type_parent(child: str, parent: str, mod_l: str) -> None:
            child_l = str(child or "").strip().lower()
            parent_l = str(parent or "").strip().lower()
            if not child_l or not parent_l:
                return
            type_parents.setdefault(child_l, set()).add(parent_l)
            if "::" not in child_l and mod_l:
                type_parents.setdefault(f"{mod_l}::{child_l}", set()).add(parent_l)

        for manifest in parsed_manifests_list:
            mod = str(manifest.module or "").strip().lower()
            if mod:
                imports_map[mod] = [str(i).strip().lower() for i in (manifest.imports or ()) if str(i).strip()]
                aliases_map[mod] = [str(a).strip().lower() for a in (manifest.aliases or ()) if str(a).strip()]
                if manifest.is_core:
                    core_set.add(mod)
                for pk, pspec in (getattr(manifest, "property_schema", None) or {}).items():
                    pk_l = str(pk or "").strip().lower()
                    if pk_l:
                        prop_schema_map[pk_l] = pspec
                for ak, aspec in (getattr(manifest, "axis_schema", None) or {}).items():
                    ak_l = str(ak or "").strip().lower()
                    if ak_l:
                        axis_schema_map[ak_l] = aspec
                for ek, eg in (getattr(manifest, "effect_grades", None) or {}).items():
                    ek_l = str(ek or "").strip().lower()
                    if ek_l and eg:
                        eff_grades_map[ek_l] = eg
                pm_vals = [
                    str(x).strip()
                    for x in (getattr(manifest, "pure_methods", None) or ())
                    if str(x).strip()
                ]
                if pm_vals:
                    pure_methods_map[mod] = pm_vals
                is_c = bool(manifest.is_core)
                for ti in (getattr(manifest, "trait_instances", None) or ()):
                    manifest_traits.append({
                        "carrier": ti.carrier,
                        "trait": ti.trait,
                        "module_hint": None if is_c else mod,
                        "priority": int(ti.priority),
                    })
            if manifest.runtime_setup is not None and mod:
                setups[mod] = manifest.runtime_setup.model_dump()
            if manifest.language_spec is not None:
                for head, v_list in (manifest.language_spec.generic_variance_defaults or {}).items():
                    h_l = str(head or "").strip().lower()
                    if h_l and isinstance(v_list, (list, tuple)) and h_l not in type_variances:
                        type_variances[h_l] = [str(x).strip() for x in v_list]
                if manifest.is_core and core_lang_spec is None:
                    core_lang_spec = manifest.language_spec
                elif fallback_lang_spec is None and mod:
                    fallback_lang_spec = manifest.language_spec

            for fk, fobj in (manifest.formats or {}).items():
                formats_map[str(getattr(fobj, "format_id", None) or fk).strip().lower()] = fobj
            for uk, uobj in (manifest.units or {}).items():
                sym = str(getattr(uobj, "symbol", None) or uk).strip()
                if sym:
                    units_map[sym] = uobj

            for tt in (manifest.top_types or ()):
                tt_s = str(tt or "").strip().lower()
                if tt_s:
                    top_types.append(tt_s)

            raw_types = manifest.types or {}
            if isinstance(raw_types, dict):
                kind_candidates: List[Tuple[str, str]] = []
                for tname, tinfo in raw_types.items():
                    t_l = str(tname or "").strip().lower()
                    if isinstance(tinfo, dict):
                        for par in (tinfo.get("parents") or ()):
                            _add_type_parent(str(tname), str(par), mod)
                        for k_p in ("parent", "parent_type"):
                            if tinfo.get(k_p):
                                _add_type_parent(str(tname), str(tinfo[k_p]), mod)
                        kind_raw = str(tinfo.get("kind") or "").strip().lower()
                        if (
                            kind_raw
                            and kind_raw in declared_types_set
                            and kind_raw != t_l
                        ):
                            kind_candidates.append((str(tname), kind_raw))
                        raw_var = tinfo.get("variance") if tinfo.get("variance") is not None else tinfo.get("variances")
                        if isinstance(raw_var, (list, tuple)) and t_l:
                            type_variances[t_l] = [str(x).strip() for x in raw_var]
                        raw_vv = tinfo.get("variadic_variance")
                        if raw_vv is not None and str(raw_vv).strip() and t_l:
                            variadic_variances[t_l] = str(raw_vv).strip()
                for child_raw, kind_par in kind_candidates:
                    c_l = child_raw.strip().lower()
                    # Only add kind edge when acyclic wrt existing type_parents
                    visited: Set[str] = {kind_par}
                    q_chk: List[str] = [kind_par]
                    creates_cycle = False
                    while q_chk:
                        cur_n = q_chk.pop(0)
                        for p_n in type_parents.get(cur_n, ()):
                            if p_n == c_l:
                                creates_cycle = True
                                break
                            if p_n not in visited:
                                visited.add(p_n)
                                q_chk.append(p_n)
                        if creates_cycle:
                            break
                    if not creates_cycle:
                        _add_type_parent(child_raw, kind_par, mod)

            ts_block = manifest.typestates
            states_seq = list(getattr(ts_block, "states", []) or []) if ts_block is not None else []
            for st_item in states_seq:
                sname = st_item.get("name") if isinstance(st_item, dict) else getattr(st_item, "name", None)
                sparent = (
                    st_item.get("parent_state")
                    if isinstance(st_item, dict)
                    else getattr(st_item, "parent_state", None)
                )
                if sname and sparent:
                    sn = normalize_typestate(str(sname), mod)
                    sp_vals = sparent if isinstance(sparent, (list, tuple, set)) else (sparent,)
                    for sp_raw in sp_vals:
                        sp = normalize_typestate(str(sp_raw), mod)
                        if sn != "any" and sp != "any":
                            state_parents.setdefault(sn, set()).add(sp)

            for morph in (manifest.morphisms or ()):
                m_copy = morph.model_copy(deep=True) if hasattr(morph, "model_copy") else morph
                if mod and not getattr(m_copy, "module_name", None):
                    m_copy.module_name = mod
                all_morphisms.append(m_copy)

        if lang_spec is None:
            lang_spec = core_lang_spec or fallback_lang_spec

        lattice = CarrierLattice(
            type_parents=type_parents,
            state_parents=state_parents,
            top_types=top_types,
            type_variances=type_variances,
            variadic_variances=variadic_variances,
            formats=formats_map,
            type_aliases=getattr(lang_spec, "type_aliases", None),
            property_schema=prop_schema_map,
            axis_schema=axis_schema_map,
            effect_grades=eff_grades_map,
        )
        if kwargs.get("choice_scorer_fn") is None:
            auto_scorer = cls._maybe_build_default_choice_scorer(
                morphisms=all_morphisms,
                lattice=lattice,
                existing_scorer=None,
            )
            if auto_scorer is not None:
                kwargs["choice_scorer_fn"] = auto_scorer
                kwargs.setdefault("choice_scorer_weight", float(getattr(settings, "gnn_scorer_weight", 1.0)))
        if "scheme_universe" not in kwargs:
            kwargs["scheme_universe"] = cls._load_default_scheme_universe()
        if kwargs.get("scheme_universe") is not None and manifest_traits:
            kwargs["scheme_universe"] = kwargs["scheme_universe"].with_trait_instances(manifest_traits)
        return cls(
            all_morphisms,
            lattice,
            module_runtime_setups=setups,
            module_imports=imports_map,
            module_aliases=aliases_map,
            core_modules=core_set,
            pure_methods_by_module=pure_methods_map,
            language_spec=lang_spec,
            units=units_map,
            **kwargs,
        )

    @classmethod
    def from_compiled_universe(cls, compiled: Any, **kwargs: Any) -> "StrataPipeline":
        """Build a live pipeline from a compiled CompiledUniverse snapshot."""
        morphisms = list(getattr(compiled, "morphisms", ()) or ())
        tp = getattr(compiled, "type_parents", None) or {}
        sp = getattr(compiled, "state_parents", None) or {}
        tt = getattr(compiled, "top_types", None) or ()
        tv = getattr(compiled, "type_variances", None) or {}
        vv = getattr(compiled, "variadic_variances", None) or {}
        fmts = getattr(compiled, "formats", None) or {}
        units_map = getattr(compiled, "units", None) or {}
        setups = dict(getattr(compiled, "module_runtime_setups", None) or {})
        imports_map = dict(getattr(compiled, "module_imports", None) or {})
        aliases_map = dict(getattr(compiled, "module_aliases", None) or {})
        core_set = set(getattr(compiled, "core_modules", None) or ())
        lang_spec = kwargs.pop("language_spec", getattr(compiled, "language_spec", None))
        pre_type_ancs = getattr(compiled, "precomputed_type_ancestors", None) or {}
        pre_state_ancs = getattr(compiled, "precomputed_state_ancestors", None) or {}
        pre_type_lubs = getattr(compiled, "precomputed_type_lubs", None) or {}
        pre_coercions = getattr(compiled, "precomputed_coercion_paths", None) or {}
        pre_bm25 = getattr(compiled, "precomputed_bm25", None)
        lattice = CarrierLattice(
            type_parents=tp,
            state_parents=sp,
            top_types=tt,
            type_variances=tv,
            variadic_variances=vv,
            formats=fmts,
            precomputed_type_ancestors=pre_type_ancs,
            precomputed_state_ancestors=pre_state_ancs,
            precomputed_type_lubs=pre_type_lubs,
            type_aliases=getattr(lang_spec, "type_aliases", None),
            property_schema=getattr(compiled, "property_schema", None),
            axis_schema=getattr(compiled, "axis_schema", None),
            effect_grades=getattr(compiled, "effect_grades", None),
        )
        if kwargs.get("choice_scorer_fn") is None:
            auto_scorer = cls._maybe_build_default_choice_scorer(
                compiled=compiled,
                existing_scorer=None,
            )
            if auto_scorer is not None:
                kwargs["choice_scorer_fn"] = auto_scorer
                kwargs.setdefault("choice_scorer_weight", float(getattr(settings, "gnn_scorer_weight", 1.0)))
        if "scheme_universe" not in kwargs:
            kwargs["scheme_universe"] = cls._load_default_scheme_universe()
        compiled_traits = getattr(compiled, "trait_instances", None) or ()
        if kwargs.get("scheme_universe") is not None and compiled_traits:
            kwargs["scheme_universe"] = kwargs["scheme_universe"].with_trait_instances(compiled_traits)
        return cls(
            morphisms,
            lattice,
            module_runtime_setups=setups,
            module_imports=imports_map,
            module_aliases=aliases_map,
            core_modules=core_set,
            pure_methods_by_module=getattr(compiled, "pure_methods_by_module", None),
            language_spec=lang_spec,
            units=units_map,
            precomputed_coercion_paths=pre_coercions,
            precomputed_bm25=pre_bm25,
            **kwargs,
        )

    @classmethod
    def from_modules_dir(cls, modules_dir: Union[str, os.PathLike[str]], **kwargs: Any) -> "StrataPipeline":
        """Load all *.json manifests from a directory into a live hot-swappable pipeline."""
        root_dir = os.fspath(modules_dir)
        raw_modules: List[Dict[str, Any]] = []
        if os.path.isdir(root_dir):
            for fname in sorted(os.listdir(root_dir)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(root_dir, fname)
                if os.path.isfile(fpath):
                    with open(fpath, "r", encoding="utf-8") as fh:
                        raw_modules.append(json.load(fh))
        return cls.from_modules(raw_modules, **kwargs)

    def _ensure_signature_index(self) -> Any:
        if self._universe_sig_index is None:
            core_stdlib = (
                self.language_backend.core_stdlib_modules()
                if self.language_backend is not None and self.language_backend.core_stdlib_modules()
                else None
            )
            self._universe_sig_index = self.language_driver.build_signature_index(
                self.morphisms,
                self.loaded_modules,
                module_aliases=self._declared_module_aliases,
                carrier_prototypes=self._carrier_prototypes,
                core_stdlib_modules=core_stdlib,
            )
        return self._universe_sig_index

    def _solve_typed_hole(
        self,
        *,
        intent: str,
        inputs: Sequence[str] = (),
        output_var: Optional[str] = None,
        initial_env: Optional[Dict[str, ObjectSignature]] = None,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Delegate a `strata_hole(...)` inside Mode B directly to Judgment 1 synthesis."""
        out_sym = str(output_var or "_hole_out").strip() or "_hole_out"
        in_syms = [str(x).strip() for x in inputs if str(x).strip()]
        init_ctx = {
            k: (v.carrier if isinstance(v, ObjectSignature) else str(v))
            for k, v in (initial_env or {}).items()
        }
        term = IntentTerm(
            id="h1",
            kind="call",
            intent=str(intent or "").strip(),
            inputs=in_syms,
            outputs=[out_sym],
            params={},
        )
        prog = ProgramTerm(
            source_mode="slm_compiled",
            raw_prompt=str(intent or ""),
            terms=[term],
            assets={},
            required_modules=[],
            deliverable=out_sym,
            initial_context=init_ctx,
        )
        env_cars = tuple(
            v.carrier for v in (initial_env or {}).values() if isinstance(v, ObjectSignature) and v.carrier
        )
        unit_cars = (
            self.prerequisite_graph.unit_carrier_heads
            if self.prerequisite_graph is not None
            else ()
        )
        ret_res = self.retriever.retrieve_program_with_diagnostics(
            prog,
            top_k=8,
            allowed_modules=allowed_modules,
            initial_env_carriers=env_cars,
            unit_prereq_carriers=unit_cars,
        )
        cands_by_term = dict(ret_res.candidates_by_term)
        h0_map = dict(ret_res.h0_thresholds)
        if self.retriever.embed_fn is None and (ret_res.missing_terms or not cands_by_term.get("h1")):
            sugg = self.retriever.suggest_for_symbol(
                str(intent or ""), top_k=8, allowed_modules=allowed_modules
            )
            if sugg:
                q_toks = list(dict.fromkeys(_tokenize_bm25(str(intent or ""))))
                q_idf = sum(self.retriever._idf.get(tok, self.retriever._oov_idf) for tok in q_toks)
                id_to_idx = {mid: idx for idx, mid in enumerate(self.retriever._morphism_ids)}
                bm25_rows: List[Tuple[Any, str, str, float, float]] = []
                max_bm25 = 0.0
                for m_s in sugg:
                    mid_s = str(get_attr(m_s, "morphism_id", None) or "")
                    mod_s = str(get_attr(m_s, "module_name", None) or "")
                    r_idx = id_to_idx.get(mid_s)
                    if r_idx is not None:
                        b_raw, cov_raw, _ = self.retriever._score_bm25_coverage_and_count(q_toks, q_idf, r_idx)
                    else:
                        b_raw, cov_raw = 0.0, 0.0
                    if b_raw > max_bm25:
                        max_bm25 = b_raw
                    bm25_rows.append((m_s, mid_s, mod_s, float(b_raw), float(cov_raw)))
                scored_sugg: List[CandidateMatch] = []
                for m_s, mid_s, mod_s, b_raw, cov_raw in bm25_rows:
                    b_norm = (b_raw / max_bm25) if max_bm25 > 0.0 else 0.0
                    sc_val = max(1e-3, min(0.999, math.sqrt(max(1e-4, b_norm) * max(1e-4, cov_raw))))
                    scored_sugg.append(
                        CandidateMatch(
                            morphism=m_s,
                            morphism_id=mid_s,
                            module=mod_s,
                            score=sc_val,
                            dense_score=sc_val,
                            bm25_score=b_raw,
                            match_mode="bm25",
                            rerank_score=sc_val,
                        )
                    )
                scored_sugg.sort(key=lambda c: c.score, reverse=True)
                cands_by_term["h1"] = scored_sugg
                h0_map["h1"] = 0.0
                ret_res = None  # resolved via lexical BM25 fallback
        if ret_res is not None:
            if ret_res.ood_terms:
                return {
                    "ok": False,
                    "refusal_kind": "OUT_OF_UNIVERSE",
                    "error": "; ".join(ret_res.ood_terms.values()),
                }
            if ret_res.missing_terms:
                return {
                    "ok": False,
                    "refusal_kind": "NO_MATCHING_OPERATION",
                    "error": ", ".join(ret_res.missing_terms),
                }
        deriv_res = self.planner.derive(
            prog,
            cands_by_term,
            allowed_modules=allowed_modules,
            h0_thresholds=h0_map,
            initial_env=initial_env or None,
        )
        if not deriv_res.ok or deriv_res.chosen_derivation is None:
            return {
                "ok": False,
                "refusal_kind": deriv_res.refusal_kind or "UNCOMPOSABLE_TYPES",
                "error": deriv_res.reason,
            }
        l_res = lower_and_emit(
            deriv_res.chosen_derivation,
            prog,
            language_backend=self.language_backend,
            unit_algebra=self.unit_algebra,
            lattice=self.lattice,
            allow_model_estimated_scalars=self.allow_model_estimated_scalars,
        )
        if not l_res.ok:
            return {
                "ok": False,
                "refusal_kind": l_res.refusal_kind or "ELABORATION_ERROR",
                "error": l_res.error,
            }
        cod_sig = (
            deriv_res.chosen_derivation.steps[-1].codomain_sig
            if deriv_res.chosen_derivation.steps
            else None
        )
        return {
            "ok": True,
            "code": l_res.code,
            "codomain_sig": cod_sig,
        }

    def _verify_semantic_entailment(
        self,
        prompt: str,
        non_coercion_steps: Sequence[DerivationStep],
        *,
        term_by_id: Optional[Dict[str, IntentTerm]] = None,
        operation_only: bool = False,
    ) -> Tuple[bool, str]:
        """Compositional step-count-agnostic entailment check (decision model or GBNF LLM)."""
        if not non_coercion_steps:
            return True, ""
        if self.entailment_verify_fn is None and (not self.has_llm or self.generate_fn is None):
            return True, ""
        op_lines: List[str] = []
        _ent_budget = allocate_context_budget(
            prompt,
            n_ctx=resolve_context_window(self.generate_fn),
            n_items=max(1, len(non_coercion_steps)),
        )
        for idx, st in enumerate(non_coercion_steps, start=1):
            morph = st.morphism
            raw_doc = " ".join(str(get_attr(morph, "docstring", None) or "").split())
            doc = fit_text_to_token_budget(raw_doc, _ent_budget.per_item_tokens)
            raw_dom = get_attr(morph, "domain", {}) or {}
            bound_parts: List[str] = []
            t_obj = term_by_id.get(st.intent_term_id) if (term_by_id is not None and st.intent_term_id) else None
            t_pmap = dict(t_obj.params) if (t_obj is not None and t_obj.params) else {}
            if not operation_only and isinstance(raw_dom, dict):
                for sk in list(raw_dom.keys())[:6]:
                    sk_s = str(sk)
                    if sk_s in t_pmap and getattr(t_pmap[sk_s], "value", None) is not None:
                        bound_parts.append(f"{sk_s}={getattr(t_pmap[sk_s], 'value', None)!r}")
                    elif sk_s in st.prereq_params and st.prereq_params[sk_s] is not None:
                        bound_parts.append(f"{sk_s}={st.prereq_params[sk_s]!r}")
                    else:
                        bound_parts.append(sk_s)
            subgoal_tag = (
                f" [for subgoal: {str(t_obj.intent).strip()}]"
                if (t_obj is not None and getattr(t_obj, "intent", None))
                else ""
            )
            sig_args = f"({', '.join(bound_parts)})" if not operation_only else ""
            op_lines.append(f"{idx}. {st.morphism_id}{sig_args}{subgoal_tag}: {doc}")
        if self.entailment_verify_fn is not None:
            try:
                sig_ev = inspect.signature(self.entailment_verify_fn)
                accepts_op_only = "operation_only" in sig_ev.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_ev.parameters.values()
                )
                if accepts_op_only:
                    return self.entailment_verify_fn(prompt.strip(), "\n".join(op_lines), operation_only=operation_only)
                return self.entailment_verify_fn(prompt.strip(), "\n".join(op_lines))
            except Exception as exc:
                logger.warning("[ENTAILMENT] Custom entailment verifier failed closed: %s", exc)
                return False, f"Semantic entailment verifier failed: {exc}"
        if operation_only:
            user_msg = (
                f"User request: {prompt.strip()}\n\n"
                f"Candidate operation(s) ({len(op_lines)}):\n" + "\n".join(op_lines) + "\n"
                + "\nIgnore any missing or unprovided parameter values. Does the user request actually ask "
                "for these candidate operation(s)/domain (even if required arguments are missing)? "
                "Return {\"entailed\": true} if the operation itself matches what the user wants to do, "
                "or {\"entailed\": false, \"mismatch_reason\": \"...\"} if the operation is irrelevant or "
                "incompatible with the user's intent."
            )
        else:
            user_msg = (
                f"User request: {prompt.strip()}\n\n"
                f"Candidate operation pipeline ({len(op_lines)} step(s)):\n" + "\n".join(op_lines) + "\n"
                + "\nDo these candidate operation(s), taken together as a pipeline, match the user request's "
                "requested actions, direction/polarity, and deliverable (without substituting an opposite or incompatible operation)? "
                "Return {\"entailed\": true/false, \"mismatch_reason\": \"...\"}."
            )
        sys_msg = (
            "You verify compositional semantic entailment between a user request and a candidate API pipeline. "
            "Respond ONLY with JSON matching the schema."
        )
        try:
            raw_out = self.generate_fn(user_msg, _ENTAILMENT_JSON_SCHEMA, sys_msg)
        except Exception as exc:
            if operation_only:
                logger.warning("[ENTAILMENT] Operation-only refusal check unavailable; preserving original refusal: %s", exc)
                return True, ""
            logger.warning("[ENTAILMENT] LLM entailment call failed closed: %s", exc)
            return False, f"Semantic entailment verifier failed: {exc}"
        parsed = extract_json_object(str(raw_out or ""))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("entailed"), bool):
            if operation_only:
                logger.warning("[ENTAILMENT] Malformed operation-only refusal-check output; preserving original refusal.")
                return True, ""
            logger.warning("[ENTAILMENT] Malformed entailment verifier output; failing closed.")
            return False, "Semantic entailment verifier returned malformed or non-boolean JSON."
        if parsed["entailed"] is False:
            reason = str(parsed.get("mismatch_reason") or "").strip()
            return False, reason or "Candidate pipeline does not semantically entail the user request."
        return True, ""

    def _build_stage2_bind_kwargs(
        self,
        active_planner: CategoricalPlanner,
        *,
        prior_used_strings: Optional[Dict[str, int]] = None,
        prior_used_numbers: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        bind_kwargs: Dict[str, Any] = {"unit_algebra": self.unit_algebra}
        if self.schema_bind_fn is None:
            return bind_kwargs
        try:
            sig_params = inspect.signature(self.schema_bind_fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            if "allow_estimated_scalars" in sig_params or has_var_kw:
                bind_kwargs["allow_estimated_scalars"] = self.allow_model_estimated_scalars
            if "lattice" in sig_params or has_var_kw:
                bind_kwargs["lattice"] = getattr(active_planner, "lattice", self.lattice)
            if prior_used_strings is not None and ("prior_used_strings" in sig_params or has_var_kw):
                bind_kwargs["prior_used_strings"] = prior_used_strings
            if prior_used_numbers is not None and ("prior_used_numbers" in sig_params or has_var_kw):
                bind_kwargs["prior_used_numbers"] = list(prior_used_numbers)
        except (TypeError, ValueError):
            pass
        return bind_kwargs

    def _attempt_ceg_ppc(
        self,
        *,
        program: ProgramTerm,
        cands_by_term: Dict[str, List[CandidateMatch]],
        h0_thresholds_map: Dict[str, float],
        deriv_res: DerivationResult,
        active_planner: CategoricalPlanner,
        deriv_max: int,
        ret_allowed_modules: Optional[Set[str]],
        normalized_env: Dict[str, ObjectSignature],
    ) -> Optional[
        Tuple[
            ProgramTerm,
            Dict[str, List[CandidateMatch]],
            Dict[str, float],
            DerivationResult,
            List[str],
        ]
    ]:
        """
        Type-Directed Counterexample-Guided Protocol Path Completion (CEG-PPC).
        Splices a unique minimal-cost prerequisite bridge before the furthest blocked step
        and runs Stage-2 verbatim grounding strictly on the inserted bridge term(s).
        Preserves Theorems 1-4 via strict tie refusal and monotonic acceptance.
        """
        if deriv_res.ok or deriv_res.refusal_kind not in ("UNDER_SPECIFIED", "UNCOMPOSABLE_TYPES"):
            return None
        if program.source_mode != "slm_compiled" or self.schema_bind_fn is None:
            return None
        raw_gaps: Sequence[ProtocolBridgeGap] = tuple(getattr(deriv_res, "protocol_bridge_gaps", ()) or ())
        if not raw_gaps:
            return None
        if any(t.id.startswith("_proto_") for t in program.terms):
            return None

        term_idx_by_id: Dict[str, int] = {t.id: idx for idx, t in enumerate(program.terms)}
        valid_gaps = [
            g for g in raw_gaps
            if g.term_id in term_idx_by_id and bool(getattr(g.path, "edges", ()))
        ]
        if not valid_gaps:
            return None

        max_step_idx = max(g.term_index for g in valid_gaps)
        frontier_gaps = [g for g in valid_gaps if g.term_index == max_step_idx]
        if len({g.term_id for g in frontier_gaps}) != 1:
            return None

        dedup: Dict[Tuple[str, Tuple[str, ...]], ProtocolBridgeGap] = {}
        for g in frontier_gaps:
            g_key = (g.source_var, tuple(g.path.morphism_ids))
            prev_g = dedup.get(g_key)
            if prev_g is None or g.step_cost < prev_g.step_cost:
                dedup[g_key] = g

        ranked_gaps = sorted(
            dedup.values(),
            key=lambda g: (
                round(float(g.path.total_cost), 6),
                int(g.path.hop_count),
                round(float(g.step_cost), 6),
                g.source_var,
                g.path.morphism_ids,
            ),
        )
        best_cost = float(ranked_gaps[0].path.total_cost)
        best_hops = int(ranked_gaps[0].path.hop_count)
        tied_best = [
            g for g in ranked_gaps
            if abs(float(g.path.total_cost) - best_cost) <= 1e-9 and int(g.path.hop_count) == best_hops
        ]
        if len(tied_best) > 1:
            return None

        winning = ranked_gaps[0]
        target_idx = term_idx_by_id[winning.term_id]
        if target_idx > 0:
            prev_cands = cands_by_term.get(program.terms[target_idx - 1].id) or []
            if prev_cands and prev_cands[0].morphism_id == winning.path.morphism_ids[0]:
                return None

        bridge_terms: List[IntentTerm] = []
        bridge_cands: Dict[str, List[CandidateMatch]] = {}
        bridge_h0: Dict[str, float] = {}
        cur_in_var = winning.source_var
        for hop_i, p_edge in enumerate(winning.path.edges, start=1):
            b_id = f"_proto_{winning.term_id}_{hop_i}"
            b_out = f"_proto_out_{winning.term_id}_{hop_i}"
            b_intent = str(get_attr(p_edge.morphism, "docstring", "") or p_edge.morphism_id).strip()
            b_mod = str(p_edge.module or "").strip().lower() or None
            bridge_terms.append(
                IntentTerm(
                    id=b_id,
                    kind="call",
                    intent=b_intent,
                    inputs=[cur_in_var],
                    outputs=[b_out],
                    params={},
                    module_hint=b_mod,
                )
            )
            bridge_cands[b_id] = [
                CandidateMatch(
                    morphism=p_edge.morphism,
                    morphism_id=p_edge.morphism_id,
                    module=p_edge.module,
                    score=1.0,
                    match_mode="protocol_bridge",
                )
            ]
            bridge_h0[b_id] = 0.0
            cur_in_var = b_out

        bridge_program = program.model_copy(update={"terms": bridge_terms})
        ppc_warnings: List[str] = []
        prior_strs, prior_nums = _collect_bound_prompt_literals(program)
        bind_res = self.schema_bind_fn(
            bridge_program,
            bridge_cands,
            **self._build_stage2_bind_kwargs(
                active_planner,
                prior_used_strings=prior_strs,
                prior_used_numbers=prior_nums,
            ),
        )
        bound_bridge_terms = list(bridge_terms)
        if bind_res is not None:
            if getattr(bind_res, "program", None) is not None and len(bind_res.program.terms) == len(bridge_terms):
                bound_bridge_terms = list(bind_res.program.terms)
            ppc_warnings.extend(list(getattr(bind_res, "warnings", ()) or ()))

        orig_consumer = program.terms[target_idx]
        new_inputs: List[str] = []
        replaced_src = False
        for inp in (orig_consumer.inputs or ()):
            if inp == winning.source_var and not replaced_src:
                new_inputs.append(cur_in_var)
                replaced_src = True
            elif inp not in new_inputs:
                new_inputs.append(inp)
        if not replaced_src:
            new_inputs.append(cur_in_var)
        updated_consumer = orig_consumer.model_copy(update={"inputs": new_inputs})

        new_terms = (
            list(program.terms[:target_idx])
            + bound_bridge_terms
            + [updated_consumer]
            + list(program.terms[target_idx + 1:])
        )
        program_ppc = program.model_copy(update={"terms": new_terms})
        cands_ppc = dict(cands_by_term)
        cands_ppc.update(bridge_cands)
        h0_ppc = dict(h0_thresholds_map)
        h0_ppc.update(bridge_h0)

        deriv_res_ppc = active_planner.derive(
            program_ppc,
            cands_ppc,
            max_derivations=deriv_max,
            allowed_modules=ret_allowed_modules,
            h0_thresholds=h0_ppc,
            initial_env=normalized_env or None,
        )
        if deriv_res_ppc.ok and deriv_res_ppc.chosen_derivation is not None:
            chain_str = " -> ".join(winning.path.morphism_ids)
            ppc_warnings.append(
                f"CEG-PPC spliced protocol bridge [{chain_str}] before '{winning.term_id}' ({winning.consumer_morphism_id})."
            )
            return program_ppc, cands_ppc, h0_ppc, deriv_res_ppc, ppc_warnings
        if (
            not deriv_res_ppc.ok
            and deriv_res.refusal_kind == "UNCOMPOSABLE_TYPES"
            and deriv_res_ppc.refusal_kind == "UNDER_SPECIFIED"
        ):
            return program, cands_by_term, h0_thresholds_map, deriv_res_ppc, ppc_warnings
        return None

    def _ground_prerequisite_step_params(
        self,
        chosen: CandidateDerivation,
        program: ProgramTerm,
        active_planner: CategoricalPlanner,
    ) -> Tuple[CandidateDerivation, List[str]]:
        """
        Run a focused Stage-2 verbatim prompt-grounding pass over auto-inserted
        `is_prerequisite=True` steps that have unbound config slots.
        """
        if program.source_mode != "slm_compiled" or self.schema_bind_fn is None:
            return chosen, []

        p_terms: List[IntentTerm] = []
        p_cands: Dict[str, List[CandidateMatch]] = {}
        step_path_by_tid: Dict[str, Tuple[int, ...]] = {}
        step_obj_by_tid: Dict[str, DerivationStep] = {}

        def _collect_prereq_steps(step_seq: Sequence[DerivationStep], prefix: Tuple[int, ...]) -> None:
            for s_i, st in enumerate(step_seq):
                cur_path = prefix + (s_i,)
                if st.body_steps:
                    _collect_prereq_steps(st.body_steps, cur_path + (-1,))
                if st.else_steps:
                    _collect_prereq_steps(st.else_steps, cur_path + (-2,))
                if not st.is_prerequisite or st.morphism is None:
                    continue
                raw_dom = get_attr(st.morphism, "domain", {}) or {}
                if not isinstance(raw_dom, dict) or not raw_dom:
                    continue
                existing_params = dict(getattr(st, "prereq_params", None) or {})
                wired = set((st.domain_wiring or {}).keys())
                unbound_cfg = [
                    str(sk)
                    for sk, sv in raw_dom.items()
                    if str(sk) not in wired
                    and str(sk) not in existing_params
                    and get_attr(sv, "hole_spec", None) is None
                    and derive_value_class(sv) in ("literal", "enum", "identifier")
                ]
                if not unbound_cfg:
                    continue
                tid = f"_pbind_{'_'.join(str(x) for x in cur_path).replace('-', 'b')}"
                mod = str(get_attr(st.morphism, "module_name", None) or "").strip().lower()
                intent_s = str(get_attr(st.morphism, "docstring", "") or st.morphism_id).strip()
                p_terms.append(
                    IntentTerm(
                        id=tid,
                        kind="call",
                        intent=intent_s,
                        inputs=[],
                        outputs=[st.output_var],
                        params=existing_params,
                        module_hint=mod or None,
                    )
                )
                p_cands[tid] = [
                    CandidateMatch(
                        morphism=st.morphism,
                        morphism_id=st.morphism_id,
                        module=mod,
                        score=1.0,
                        match_mode="protocol_bridge",
                    )
                ]
                step_path_by_tid[tid] = cur_path
                step_obj_by_tid[tid] = st

        _collect_prereq_steps(chosen.steps, ())
        if not p_terms:
            return chosen, []

        prereq_program = program.model_copy(update={"terms": p_terms})
        prior_strs, prior_nums = _collect_bound_prompt_literals(program)
        bind_res = self.schema_bind_fn(
            prereq_program,
            p_cands,
            **self._build_stage2_bind_kwargs(
                active_planner,
                prior_used_strings=prior_strs,
                prior_used_numbers=prior_nums,
            ),
        )
        if bind_res is None or getattr(bind_res, "program", None) is None:
            return chosen, []

        bound_prog = bind_res.program
        warns = list(getattr(bind_res, "warnings", ()) or ())
        updates_by_path: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        for bt in (getattr(bound_prog, "terms", None) or ()):
            s_path = step_path_by_tid.get(bt.id)
            orig_st = step_obj_by_tid.get(bt.id)
            if s_path is None or orig_st is None or orig_st.morphism is None:
                continue
            raw_dom = get_attr(orig_st.morphism, "domain", {}) or {}
            merged_p = dict(getattr(orig_st, "prereq_params", None) or {})
            step_changed = False
            for pk, pv in (bt.params or {}).items():
                if (
                    pv is None
                    or pv.value is None
                    or pv.provenance != "prompt"
                    or getattr(pv, "value_class", None) == "external_asset"
                    or pk in merged_p
                ):
                    continue
                s_obj = raw_dom.get(pk) if isinstance(raw_dom, dict) else None
                if s_obj is not None:
                    try:
                        coerced_v = coerce_literal_for_slot(pv.value, s_obj, unit_algebra=self.unit_algebra)
                    except ValueError:
                        continue
                    if coerced_v is not None and not is_value_compatible_with_primitive_carrier(coerced_v, s_obj):
                        continue
                    ref_invs = get_attr(s_obj, "invariants", ()) or ()
                    if coerced_v is not None and ref_invs:
                        ev_s, _ = RefinementAlgebra.from_invariants(ref_invs).evaluate_literal(
                            coerced_v, enum_values=get_attr(s_obj, "enum_values", None) or None
                        )
                        if ev_s != REFINEMENT_SAT:
                            continue
                merged_p[pk] = pv
                step_changed = True
            if step_changed:
                updates_by_path[s_path] = merged_p

        if not updates_by_path:
            return chosen, warns

        def _apply_updates(step_seq: Sequence[DerivationStep], prefix: Tuple[int, ...]) -> Tuple[DerivationStep, ...]:
            out: List[DerivationStep] = []
            for s_i, st in enumerate(step_seq):
                cur_path = prefix + (s_i,)
                new_st = st
                if st.body_steps:
                    new_body = _apply_updates(st.body_steps, cur_path + (-1,))
                    if new_body is not st.body_steps:
                        new_st = replace(new_st, body_steps=new_body)
                if st.else_steps:
                    new_else = _apply_updates(st.else_steps, cur_path + (-2,))
                    if new_else is not st.else_steps:
                        new_st = replace(new_st, else_steps=new_else)
                if cur_path in updates_by_path:
                    new_st = replace(new_st, prereq_params=updates_by_path[cur_path])
                out.append(new_st)
            return tuple(out)

        return replace(chosen, steps=_apply_updates(chosen.steps, ())), warns

    def _run_skeleton_decomposition_elaboration(
        self,
        prompt: str,
        *,
        execute: bool,
        normalized_env: Dict[str, ObjectSignature],
        init_ctx: Dict[str, str],
        function_name: Optional[str],
        function_params: Iterable[str],
        function_defaults: Optional[Dict[str, Any]],
        target_var: Optional[str],
        expected_return_arity: Optional[int],
        expected_return_carriers: Sequence[str],
        is_function_body: bool,
        warnings_acc: List[str],
        candidate_verifier: Optional[Callable[[str], bool]] = None,
        public_spec: Optional[Tuple[str, str]] = None,
        allow_external_open_world: bool = False,
    ) -> Optional[PipelineRunResult]:
        """
        Bounded 2-level type-directed skeleton-first synthesis for open-assisted mode:
          Level 1: Synthesize shared state/interface skeleton with `STRATA_HOLE(id: contract)`.
          Level 2: Fill each typed hole locally (max depth = 2) and verify assembled code.
          Monotonically returns None to fall back to single-pass Tier 2 if assembly fails.
        """
        if self.generate_fn is None or function_name or target_var:
            return None
        sig_index = self._ensure_signature_index()
        cmt = self.language_driver.line_comment
        fence = self.language_driver.primary_fence
        lang_nm = self.language_driver.name
        card_morphs = self.retriever.pre_retrieve_morphisms(prompt, top_m=6)
        api_card = sig_index.format_api_card(card_morphs)

        skel_sys = (
            f"Design a typed architectural skeleton in {lang_nm} for the request.\n"
            f"Loaded modules: {', '.join(self.loaded_modules)}\n"
            + (f"\nAvailable APIs:\n{api_card}\n" if api_card else "")
            + "\nRules:\n"
            + f"1. Emit ONLY one {fence} ... ``` block defining shared types/signatures.\n"
            + f"2. Mark each distinct sub-component body with a single marker line: `{cmt} STRATA_HOLE(<hole_id>: <contract>)` (at most 6 holes).\n"
        )
        try:
            raw_skel = self.generate_fn(prompt, None, skel_sys)
        except Exception:
            return None
        skel_code = self.language_driver.extract_code_block(str(raw_skel or ""))
        if not skel_code.strip():
            return None

        hole_rx = re.compile(
            rf"^([ \t]*){re.escape(cmt)}\s*STRATA_HOLE\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^)\n]+)\)\s*$",
            re.MULTILINE,
        )
        matches = list(hole_rx.finditer(skel_code))
        if not matches or len(matches) > 6:
            return None

        pieces: List[str] = []
        last_pos = 0
        for m in matches:
            pieces.append(skel_code[last_pos : m.start()])
            indent, hid, hcontract = m.group(1), m.group(2), m.group(3).strip()
            hole_sys = (
                f"Implement ONLY the code body for typed hole `{hid}` ({hcontract}) in {lang_nm}.\n"
                + (f"Available APIs:\n{api_card}\n" if api_card else "")
                + f"Emit ONLY one {fence} ... ``` block containing valid statements matching the skeleton contract."
            )
            hole_user = f"Overall goal: {prompt}\n\nSkeleton:\n{fence}\n{skel_code}\n```\n\nFill hole `{hid}` ({hcontract}):"
            try:
                raw_hole = self.generate_fn(hole_user, None, hole_sys)
            except Exception:
                return None
            hole_body = self.language_driver.extract_code_block(str(raw_hole or "")).strip("\r\n")
            if not hole_body.strip():
                return None
            indented_body = "\n".join(
                (indent + ln) if ln.strip() else ""
                for ln in hole_body.splitlines()
            )
            pieces.append(indented_body)
            last_pos = m.end()
        pieces.append(skel_code[last_pos:])
        assembled_code = "".join(pieces)

        elab = self.language_driver.elaborate_code(
            f"{fence}\n{assembled_code}\n```",
            universe_index=sig_index,
            coercion_graph=self.coercion_graph,
            lattice=self.lattice,
            unit_algebra=self.unit_algebra,
            retriever=self.retriever,
            hole_solver_fn=self._solve_typed_hole,
            initial_env=normalized_env,
            function_name=function_name,
            function_params=list(function_params),
            function_defaults=function_defaults,
            target_var=target_var,
            expected_return_arity=expected_return_arity,
            expected_return_carriers=expected_return_carriers,
            is_function_body=is_function_body,
        )
        if not elab.ok:
            return None
        ok_syn, _ = self.language_driver.check_syntax(elab.code)
        if not ok_syn:
            return None
        if candidate_verifier is not None:
            try:
                if not bool(candidate_verifier(elab.code)):
                    return None
            except Exception:
                return None
        sb_res: Optional[Dict[str, Any]] = None
        sb_ms: Optional[float] = None
        if execute and self.sandbox_exec_fn is not None:
            t_sb0 = time.perf_counter()
            sb_res = self.sandbox_exec_fn(elab.code, runtime_setups=[], input_assets=[], egress_paths=[])
            sb_ms = round((time.perf_counter() - t_sb0) * 1000.0, 2)
            if not isinstance(sb_res, dict) or not sb_res.get("success", False):
                return None
        warnings_acc.append(f"Bounded 2-level typed skeleton synthesis filled {len(matches)} hole(s).")
        return PipelineRunResult(
            ok=True,
            certificate_tier="BOUNDARY_VERIFIED",
            warnings=tuple(dict.fromkeys(warnings_acc)),
            code=elab.code,
            coercion_count=elab.coercions_inserted,
            sandbox_result=sb_res,
            layer_timings_ms={"layer5_sandbox_ms": sb_ms} if sb_ms is not None else {},
        )

    def _run_bidirectional_elaboration(
        self,
        prompt: str,
        *,
        execute: bool,
        normalized_env: Dict[str, ObjectSignature],
        init_ctx: Dict[str, str],
        function_name: Optional[str],
        function_params: Iterable[str],
        function_defaults: Optional[Dict[str, Any]],
        target_var: Optional[str],
        expected_return_arity: Optional[int],
        expected_return_carriers: Sequence[str],
        is_function_body: bool,
        warnings_acc: List[str],
        allow_program_term_passthrough: bool = False,
        candidate_verifier: Optional[Callable[[str], bool]] = None,
        public_spec: Optional[Tuple[str, str]] = None,
        allow_external_open_world: bool = False,
        allowed_modules_override: Optional[Set[str]] = None,
        input_assets: Sequence[str] = (),
        egress_paths: Sequence[str] = (),
        require_grounded_assets: Sequence[str] = (),
    ) -> Optional[PipelineRunResult]:
        """
        Execute Judgment 2 (`lambda_STRATA` bidirectional typed elaboration) through
        the active `LanguageDriver`.
        """
        assert self.generate_fn is not None
        sig_index = self._ensure_signature_index()
        driver = self.language_driver

        prompt_toks = _tokenize_prompt_words(prompt)
        inferred_mods: Set[str] = {
            str(sig.module or "").strip().lower()
            for sig in normalized_env.values()
            if isinstance(sig, ObjectSignature) and str(sig.module or "").strip()
        }
        for tok in prompt_toks:
            mapped_mod = self._alias_to_module.get(tok)
            if mapped_mod:
                inferred_mods.add(mapped_mod)
        non_core_inferred = inferred_mods - set(self.core_modules)
        if allowed_modules_override is not None:
            scoped_modules: Optional[Set[str]] = {
                str(m).strip().lower() for m in allowed_modules_override if str(m).strip()
            } | set(self.core_modules)
        else:
            scoped_modules = (
                (non_core_inferred | set(self.core_modules)) if non_core_inferred else None
            )

        card_morphs = self.retriever.pre_retrieve_morphisms(
            prompt, top_m=6, allowed_modules=scoped_modules
        )
        extra_morphs: List[Any] = []
        fn_params_list = [str(p).strip() for p in function_params if str(p).strip()]
        fn_defs_map = dict(function_defaults or {})
        ctx_items = [f"{k}: {v}" for k, v in sorted(init_ctx.items())]

        goal_lines: List[str] = []
        if function_name:
            hdr_be = self.language_backend or get_active_language_backend()
            fn_hdr = hdr_be.format_function_header(function_name, fn_params_list, fn_defs_map)
            goal_lines.append(f"Goal function signature: {fn_hdr}")
            if expected_return_carriers:
                ret_desc = (
                    f"tuple of ({', '.join(expected_return_carriers)})"
                    if len(expected_return_carriers) >= 2
                    else str(expected_return_carriers[0])
                )
                goal_lines.append(
                    f"Expected return contract: {ret_desc} (do NOT add unimported carrier names as inline annotations on the function header)."
                )
            elif expected_return_arity and expected_return_arity <= -2:
                goal_lines.append(
                    f"Expected return contract: tuple of >= {abs(expected_return_arity)} items (do NOT add unimported type annotations to the function header)."
                )
            elif expected_return_arity and expected_return_arity >= 2:
                goal_lines.append(
                    f"Expected return contract: {expected_return_arity}-tuple (do NOT add unimported type annotations to the function header)."
                )
        if target_var and not is_function_body:
            goal_lines.append(f"Goal target variable: assign final result to `{target_var}`.")
        if ctx_items:
            goal_lines.append(f"Pre-bound variables in scope (read-before-write; do NOT re-initialize with example data): {', '.join(ctx_items)}")

        repair_feedback: Optional[str] = None
        last_elab = None
        last_valid_elab = None
        last_code = ""
        loaded_str = ", ".join(self.loaded_modules)
        j2_budget_mode = str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower()
        if self._explicit_max_elaboration_repairs or j2_budget_mode == "fixed":
            eff_elab_repairs = int(self.max_elaboration_repairs)
        else:
            eff_elab_repairs = compute_cegis_ceiling(
                _count_structural_clauses(prompt),
                base_repairs=int(self.max_elaboration_repairs),
                hard_cap=6,
            )
        j2_progress_guard = MonotoneProgressGuard(
            max_repairs=eff_elab_repairs,
            allow_non_strict_same_tier=1,
        )
        max_attempts = max(1, eff_elab_repairs + 1)
        best_of_k = max(1, int(getattr(settings, "elaboration_best_of_k", 1) or 1))
        using_synthetic_witness = False
        if candidate_verifier is not None:
            witness_spec: Optional[Tuple[str, str]] = None
        elif public_spec is not None:
            witness_spec = public_spec
        elif bool(getattr(settings, "enable_witness_cegis", True)):
            witness_spec = driver.extract_public_smoke_witness(
                prompt,
                function_name,
                fn_params_list,
                target_var,
                function_defaults=fn_defs_map,
                is_function_body=is_function_body,
            )
            if witness_spec is None and function_name:
                witness_spec = synthesize_type_directed_witness(
                    function_name=function_name,
                    function_params=fn_params_list,
                    function_defaults=fn_defs_map,
                    initial_env=normalized_env,
                    morphisms=self.morphisms,
                    lattice=self.lattice,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    driver=driver,
                )
                using_synthetic_witness = witness_spec is not None
            elif witness_spec is None and not function_name and target_var and normalized_env:
                witness_spec = synthesize_type_directed_script_witness(
                    target_var=target_var,
                    initial_env=normalized_env,
                    morphisms=self.morphisms,
                    lattice=self.lattice,
                    driver=driver,
                )
                using_synthetic_witness = witness_spec is not None
        else:
            witness_spec = None

        # Layer S (Dynamic Hoare Contract Synthesis) & Layer M (Metamorphic Behavioral Oracle)
        smt_engine = SMTRefinementEngine()
        doctest_io_samples = driver.extract_doctest_io_samples(
            prompt, function_name, fn_params_list
        )
        formal_contract = FormalContractSpec()
        contract_gen_fn = self._should_run_aux_synthesis(
            self._enable_dynamic_contract_synthesis,
            "enable_dynamic_contract_synthesis",
            self.contract_generate_fn,
        )
        if contract_gen_fn is not None and (witness_spec is not None or function_name or target_var):
            raw_contract = synthesize_formal_contract(
                prompt,
                generate_fn=contract_gen_fn,
                function_name=function_name,
                function_params=fn_params_list,
                target_var=target_var,
                initial_env={k: str(v) for k, v in (init_ctx or {}).items()},
            )
            if not raw_contract.is_empty():
                formal_contract = smt_engine.filter_sound_contract(
                    raw_contract,
                    witness_io_samples=doctest_io_samples,
                    result_var="result",
                )
                if not formal_contract.is_empty() and witness_spec is not None:
                    witness_spec = driver.wrap_witness_with_contract(
                        witness_spec,
                        formal_contract,
                        function_name=function_name,
                        function_params=fn_params_list,
                        target_var=target_var,
                        doctest_io_samples=doctest_io_samples,
                    )

        behavioral_oracle = BehavioralOracleSpec()
        oracle_gen_fn = self._should_run_aux_synthesis(
            self._enable_behavioral_oracle,
            "enable_behavioral_oracle",
            self.oracle_generate_fn,
        )
        if oracle_gen_fn is not None and function_name:
            raw_oracle = synthesize_behavioral_oracle(
                prompt,
                generate_fn=oracle_gen_fn,
                function_name=function_name,
                function_params=fn_params_list,
                contract=formal_contract if not formal_contract.is_empty() else None,
            )
            if not raw_oracle.is_empty():
                behavioral_oracle = filter_behavioral_oracle(
                    raw_oracle,
                    function_params=fn_params_list,
                    witness_io_samples=doctest_io_samples,
                    contract=formal_contract if not formal_contract.is_empty() else None,
                    smt_engine=smt_engine,
                )
        oracle_seed_inputs = doctest_io_samples[0][0] if doctest_io_samples else None

        for attempt_idx in range(max_attempts):
            seen_card_mids: Set[str] = set()
            merged_card_morphs: List[Any] = []
            for cm in list(extra_morphs) + list(card_morphs):
                mid = str(get_attr(cm, "morphism_id", "") or "")
                if mid and mid in seen_card_mids:
                    continue
                if mid:
                    seen_card_mids.add(mid)
                merged_card_morphs.append(cm)
            j2_n_ctx = resolve_context_window(self.generate_fn)
            j2_budget = allocate_context_budget(
                prompt,
                n_ctx=j2_n_ctx,
                system_prompt=repair_feedback or "",
                n_items=max(1, len(merged_card_morphs)),
            )
            fitted_card_morphs = fit_items_to_token_budget(
                merged_card_morphs,
                lambda m: sig_index.format_api_card([m]),
                j2_budget.api_card_tokens,
            )
            api_card = sig_index.format_api_card(fitted_card_morphs)
            if attempt_idx == 0 and not repair_feedback and not extra_morphs and not scoped_modules:
                # Threshold-gate Attempt 0 in open-world J2: keep only clean prompt unless
                # strong calibrated universe hits justify injecting signatures.
                api_card = ""
            api_header = (
                "Verified Universe API Signatures (repair guidance from loaded modules):\n"
                if repair_feedback
                else "Verified Universe API Signatures (prefer these exact call forms):\n"
            )
            sys_prompt = driver.build_elaboration_system_prompt(
                loaded_modules_str=loaded_str,
                goal_lines=goal_lines,
                api_card=api_card,
                api_header=api_header,
            )
            user_msg = str(prompt or "").strip()
            if repair_feedback:
                user_msg = (
                    f"{user_msg}\n\n"
                    f"[Formal Bidirectional Verification Diagnostic — fix ALL reported issues]\n"
                    f"{repair_feedback}"
                )

            j2_proc_builder: Optional[Callable[[Any], Optional[Any]]] = None
            j2_oracle: Optional[TypeConstraintOracle] = None
            if bool(getattr(settings, "enable_j2_type_constrained_decoding", True)):
                proc_builder = getattr(self.generate_fn, "build_type_logits_processor", None)
                if callable(proc_builder):
                    try:
                        j2_oracle = TypeConstraintOracle(
                            driver,
                            normalized_env,
                            sig_index,
                            self.lattice,
                            allowed_modules=scoped_modules,
                        )
                        j2_proc_builder = proc_builder
                    except Exception:
                        j2_proc_builder = None
                        j2_oracle = None

            def _call_j2_generate(
                u_msg: str,
                s_msg: str,
                *,
                disable_thinking: bool,
                max_toks: int,
                temperature: Optional[float] = None,
                seed: Optional[int] = None,
            ) -> str:
                j2_logits_processor: Optional[Any] = None
                if j2_proc_builder is not None and j2_oracle is not None:
                    try:
                        # Build a fresh processor per call so prompt offset and incremental
                        # buffer reset cleanly on retries/samples while reusing the cached masker.
                        j2_logits_processor = j2_proc_builder(j2_oracle)
                    except Exception:
                        j2_logits_processor = None
                try:
                    sig_g = inspect.signature(self.generate_fn)
                    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_g.parameters.values())
                    extra_g: Dict[str, Any] = {}
                    if "disable_thinking" in sig_g.parameters or has_varkw:
                        extra_g["disable_thinking"] = disable_thinking
                    if "max_tokens" in sig_g.parameters or has_varkw:
                        extra_g["max_tokens"] = max_toks
                    if temperature is not None and ("temperature" in sig_g.parameters or has_varkw):
                        extra_g["temperature"] = float(temperature)
                    if seed is not None and ("seed" in sig_g.parameters or has_varkw):
                        extra_g["seed"] = int(seed)
                    if j2_logits_processor is not None and ("logits_processor" in sig_g.parameters or has_varkw):
                        extra_g["logits_processor"] = j2_logits_processor
                    if extra_g:
                        return self.generate_fn(u_msg, None, s_msg, **extra_g)
                except (TypeError, ValueError):
                    pass
                return self.generate_fn(u_msg, None, s_msg)

            sample_budget = best_of_k if (attempt_idx == 0 and best_of_k > 1) else 1
            elab = None
            witness_err: Optional[str] = None
            best_ok_witness_fail: Optional[Tuple[ElaborationOutcome, str]] = None
            best_failed_elab: Optional[ElaborationOutcome] = None
            base_seed = getattr(settings, "llm_seed", None)
            accepted_sample = False
            oracle_ranked_cands: List[Tuple[ElaborationOutcome, Any]] = []
            for _sample_idx in range(sample_budget):
                s_temp = 0.0 if _sample_idx == 0 else 0.45
                s_seed = (int(base_seed) + _sample_idx * 97) if (_sample_idx > 0 and base_seed is not None) else base_seed
                try:
                    raw_out = _call_j2_generate(
                        user_msg,
                        sys_prompt,
                        disable_thinking=False,
                        max_toks=j2_budget.completion_tokens,
                        temperature=s_temp,
                        seed=s_seed,
                    )
                    if not driver.extract_code_block(raw_out).strip():
                        raw_out = _call_j2_generate(
                            user_msg,
                            sys_prompt,
                            disable_thinking=True,
                            max_toks=max(256, (j2_budget.completion_tokens * 3) // 4),
                            temperature=s_temp,
                            seed=s_seed,
                        )
                except Exception as gen_exc:
                    if elab is not None or last_valid_elab is not None or best_ok_witness_fail is not None or best_failed_elab is not None:
                        break
                    return PipelineRunResult(
                        ok=False,
                        stage_failed="elaboration",
                        refusal_kind="SLM_COMPILE_ERROR",
                        error=f"SLM generation failed: {gen_exc}",
                        warnings=tuple(dict.fromkeys(warnings_acc)),
                    )

                if allow_program_term_passthrough and attempt_idx == 0 and _sample_idx == 0:
                    stripped_out = driver.extract_code_block(raw_out).strip()
                    if stripped_out.startswith("{"):
                        try:
                            parsed_pt = json.loads(stripped_out)
                            if isinstance(parsed_pt, dict) and isinstance(parsed_pt.get("terms"), list):
                                return None
                        except Exception:
                            pass

                cand_elab = driver.elaborate_code(
                    raw_out,
                    universe_index=sig_index,
                    coercion_graph=self.coercion_graph,
                    lattice=self.lattice,
                    unit_algebra=self.unit_algebra,
                    retriever=self.retriever,
                    hole_solver_fn=self._solve_typed_hole,
                    initial_env=normalized_env,
                    function_name=function_name,
                    function_params=fn_params_list,
                    function_defaults=fn_defs_map,
                    target_var=target_var,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    is_function_body=is_function_body,
                    allow_external_open_world=allow_external_open_world,
                )
                has_clobber_diag = cand_elab.refusal_kind == "INPUT_VAR_CLOBBERED"
                if not cand_elab.ok and has_clobber_diag:
                    stripped_elab = driver.elaborate_code(
                        raw_out,
                        universe_index=sig_index,
                        coercion_graph=self.coercion_graph,
                        lattice=self.lattice,
                        unit_algebra=self.unit_algebra,
                        retriever=self.retriever,
                        hole_solver_fn=self._solve_typed_hole,
                        initial_env=normalized_env,
                        function_name=function_name,
                        function_params=fn_params_list,
                        function_defaults=fn_defs_map,
                        target_var=target_var,
                        expected_return_arity=expected_return_arity,
                        expected_return_carriers=expected_return_carriers,
                        is_function_body=is_function_body,
                        strip_pure_fixture_clobbers=True,
                        allow_external_open_world=allow_external_open_world,
                    )
                    if stripped_elab.ok or stripped_elab.stripped_fixture_vars or stripped_elab.refusal_kind != "INPUT_VAR_CLOBBERED":
                        cand_elab = stripped_elab
                        if cand_elab.stripped_fixture_vars:
                            warnings_acc.append(
                                "Open-context Gamma_0 hygiene stripped pre-read fixture clobbers: "
                                + ", ".join(cand_elab.stripped_fixture_vars)
                            )
                if cand_elab.ok:
                    compile_err: Optional[str] = None
                    compile_refusal_kind: Optional[str] = None
                    if str(getattr(cand_elab, "certificate_tier", "") or "") != "COMPILER_VERIFIED":
                        ok_syn, syn_err = driver.check_syntax(cand_elab.code)
                        if not ok_syn:
                            compile_err = syn_err or "Compiled code syntax error"
                            compile_refusal_kind = "SYNTAX_ERROR"
                    if compile_err is None and require_grounded_assets:
                        missing_req_assets = [
                            str(ap) for ap in require_grounded_assets
                            if str(ap).strip() and str(ap).strip() not in (cand_elab.code or "")
                        ]
                        if missing_req_assets:
                            compile_err = (
                                "Prompt-grounded external asset(s) missing from generated code: "
                                + ", ".join(missing_req_assets)
                            )
                            compile_refusal_kind = "MISSING_EXTERNAL_ASSET"
                    if compile_err is None and candidate_verifier is not None:
                        try:
                            if not bool(candidate_verifier(cand_elab.code)):
                                compile_err = "Candidate failed verifier check."
                                compile_refusal_kind = "VERIFIER_FAILED"
                        except Exception as cv_exc:
                            compile_err = f"Candidate verifier raised error: {cv_exc}"
                            compile_refusal_kind = "VERIFIER_FAILED"
                    if compile_err is not None:
                        cand_elab = ElaborationOutcome(
                            ok=False,
                            code="",
                            refusal_kind=compile_refusal_kind or "VERIFIER_FAILED",
                            diagnostics=[compile_err],
                            holes_filled=cand_elab.holes_filled,
                            coercions_inserted=cand_elab.coercions_inserted,
                            imports_elaborated=cand_elab.imports_elaborated,
                        )

                elab = cand_elab
                if cand_elab.ok:
                    if witness_spec is not None:
                        w_ok, w_err_msg = self._run_public_witness(
                            cand_elab.code,
                            witness_spec,
                            is_synthetic_witness=using_synthetic_witness,
                        )
                        if not w_ok:
                            if best_ok_witness_fail is None:
                                best_ok_witness_fail = (cand_elab, w_err_msg)
                            witness_err = w_err_msg
                            continue
                    if not behavioral_oracle.is_empty() and function_name:
                        o_res = self._run_behavioral_oracle_probe(
                            cand_elab.code,
                            behavioral_oracle,
                            function_name=function_name,
                            function_params=fn_params_list,
                            seed_inputs=oracle_seed_inputs,
                        )
                        if o_res is not None:
                            if not o_res.passed_hard:
                                ce_msg = (
                                    f"Metamorphic behavioral oracle failed: {o_res.counterexample}"
                                    if o_res.counterexample
                                    else f"Metamorphic behavioral oracle failed: {', '.join(o_res.hard_failures)}"
                                )
                                if best_ok_witness_fail is None:
                                    best_ok_witness_fail = (cand_elab, ce_msg)
                                witness_err = ce_msg
                                continue
                            if sample_budget > 1 and o_res.soft_total > 0:
                                oracle_ranked_cands.append((cand_elab, o_res))
                                if o_res.soft_passed == o_res.soft_total and not o_res.boundary_failures:
                                    last_valid_elab = cand_elab
                                    witness_err = None
                                    accepted_sample = True
                                    break
                                continue
                    last_valid_elab = cand_elab
                    witness_err = None
                    accepted_sample = True
                    break
                if (
                    best_failed_elab is None
                    or len(cand_elab.diagnostics) < len(best_failed_elab.diagnostics)
                ):
                    best_failed_elab = cand_elab

            if not accepted_sample and oracle_ranked_cands:
                top_elab, _top_ores = rank_candidates_with_oracle(oracle_ranked_cands)[0]
                elab = top_elab
                last_valid_elab = top_elab
                witness_err = None
                accepted_sample = True

            if not accepted_sample:
                if best_ok_witness_fail is not None:
                    elab, w_err_msg = best_ok_witness_fail
                    is_intrinsic_crash = driver.is_intrinsic_runtime_error(str(w_err_msg or ""))
                    if using_synthetic_witness and attempt_idx == max_attempts - 1 and not is_intrinsic_crash:
                        warnings_acc.append(
                            f"Type-directed synthetic witness skipped on final attempt: {fit_text_to_token_budget(w_err_msg, j2_budget.diagnostic_tokens)}"
                        )
                        last_valid_elab = elab
                        witness_err = None
                    else:
                        witness_err = w_err_msg
                elif best_failed_elab is not None:
                    elab = best_failed_elab

            assert elab is not None
            last_elab = elab
            if elab.ok and witness_err is None:
                last_code = elab.code
                break
            if elab.ok and witness_err is not None:
                fitted_w_err = fit_text_to_token_budget(witness_err, j2_budget.diagnostic_tokens)
                go_w, _ = j2_progress_guard.should_continue(
                    refusal_kind="WITNESS_FAILED",
                    error_count=1,
                    diagnostics=[fitted_w_err],
                )
                repair_feedback = f"- Dependent witness runtime check failed: {fitted_w_err}"
                if not go_w or attempt_idx == max_attempts - 1:
                    last_elab = ElaborationOutcome(
                        ok=False,
                        code="",
                        refusal_kind="WITNESS_FAILED",
                        diagnostics=[f"Dependent witness runtime check failed: {fitted_w_err}"],
                        holes_filled=elab.holes_filled,
                        coercions_inserted=elab.coercions_inserted,
                        imports_elaborated=elab.imports_elaborated,
                    )
                    break
                continue

            for sm in elab.suggested_morphisms:
                if sm not in extra_morphs:
                    extra_morphs.append(sm)
            ret_suggs: List[Any] = list(elab.suggested_morphisms)
            if (
                elab.refusal_kind in ("OUT_OF_UNIVERSE_SYMBOL", "TYPESTATE_MISMATCH", "TYPE_MISMATCH")
                and self.retriever is not None
                and elab.diagnostics
            ):
                diag_q = " ".join(elab.diagnostics[:3])
                for rm in self.retriever.pre_retrieve_morphisms(diag_q, top_m=4, allowed_modules=scoped_modules):
                    if rm not in extra_morphs:
                        extra_morphs.append(rm)
                    if rm not in ret_suggs:
                        ret_suggs.append(rm)
            fitted_ret_suggs = fit_items_to_token_budget(
                ret_suggs,
                lambda m: sig_index.format_api_card([m]),
                j2_budget.api_card_tokens,
            )
            fitted_diags = fit_items_to_token_budget(
                elab.diagnostics,
                str,
                j2_budget.diagnostic_tokens,
            )
            sugg_block = sig_index.format_api_card(fitted_ret_suggs)
            repair_feedback = "\n".join(f"- {d}" for d in fitted_diags)
            if sugg_block:
                repair_feedback += f"\nValid universe alternatives:\n{sugg_block}"
            if elab.refusal_kind == "SECURITY_VIOLATION":
                break
            go_e, _ = j2_progress_guard.should_continue(
                refusal_kind=elab.refusal_kind,
                error_count=max(1, len(elab.diagnostics)),
                diagnostics=fitted_diags,
            )
            if not go_e:
                break

        if (last_elab is None or not last_elab.ok) and witness_err is None and last_valid_elab is not None and last_valid_elab.ok:
            last_elab = last_valid_elab
            last_code = last_valid_elab.code

        warnings_tup = tuple(dict.fromkeys(warnings_acc))
        if last_elab is None or not last_elab.ok:
            r_kind = (last_elab.refusal_kind if last_elab else None) or "ELABORATION_ERROR"
            err_msg = "; ".join(last_elab.diagnostics) if (last_elab and last_elab.diagnostics) else "Elaboration failed."
            return PipelineRunResult(
                ok=False,
                stage_failed="elaboration",
                refusal_kind=r_kind,
                error=err_msg,
                warnings=warnings_tup,
            )

        sb_res: Optional[Dict[str, Any]] = None
        sb_ms: Optional[float] = None
        if execute and self.sandbox_exec_fn is not None:
            t_sb0 = time.perf_counter()
            j2_mods: Set[str] = set(inferred_mods)
            if scoped_modules:
                j2_mods.update(scoped_modules)
            for imp_m in (getattr(last_elab, "imports_elaborated", ()) or ()):
                imp_root = str(imp_m or "").strip().lower().split(".", 1)[0]
                if imp_root:
                    j2_mods.add(self._alias_to_module.get(imp_root, imp_root))
            j2_setups = [
                self.module_runtime_setups[m]
                for m in sorted(j2_mods)
                if m in self.module_runtime_setups
            ]
            sb_res = self.sandbox_exec_fn(
                last_code,
                runtime_setups=j2_setups,
                input_assets=list(input_assets),
                egress_paths=list(egress_paths),
            )
            sb_ms = round((time.perf_counter() - t_sb0) * 1000.0, 2)
            if not isinstance(sb_res, dict) or not sb_res.get("success", False):
                err_msg = (
                    str(sb_res.get("error") or sb_res.get("stderr") or "Sandbox execution failed")
                    if isinstance(sb_res, dict)
                    else "Sandbox execution returned invalid payload"
                )
                return PipelineRunResult(
                    ok=False,
                    stage_failed="sandbox",
                    refusal_kind="SANDBOX_ERROR",
                    error=err_msg,
                    warnings=warnings_tup,
                    code=last_code,
                    coercion_count=last_elab.coercions_inserted,
                    sandbox_result=sb_res if isinstance(sb_res, dict) else None,
                    layer_timings_ms={"layer5_sandbox_ms": sb_ms},
                )

        return PipelineRunResult(
            ok=True,
            certificate_tier=str(getattr(last_elab, "certificate_tier", "BOUNDARY_VERIFIED") or "BOUNDARY_VERIFIED"),
            warnings=warnings_tup,
            code=last_code,
            coercion_count=last_elab.coercions_inserted,
            sandbox_result=sb_res,
            layer_timings_ms={"layer5_sandbox_ms": sb_ms} if sb_ms is not None else {},
        )

    def build_certificate(
        self,
        result: PipelineRunResult,
        *,
        prompt: str = "",
        initial_env: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a replayable, hash-sealed `strata_certificate_v1` record for `result`."""
        try:
            from .certificates import build_derivation_certificate
        except (ImportError, ValueError):
            from certificates import build_derivation_certificate

        lang_id = str(getattr(self.language_driver, "name", None) or "python").strip().lower()
        mods = sorted(
            {
                str(get_attr(m, "module_name", "") or "").strip()
                for m in self.morphisms
                if str(get_attr(m, "module_name", "") or "").strip()
            }
        )
        active_axes = (
            self.lattice.active_axis_names()
            if self.lattice is not None and hasattr(self.lattice, "active_axis_names")
            else ()
        )
        return build_derivation_certificate(
            result,
            morphisms=self.morphisms,
            language=lang_id,
            modules=mods,
            prompt=prompt,
            initial_env=initial_env,
            active_axes=active_axes,
            assurance_vector=result.assurance_vector,
        )

    def run(
        self,
        prompt: str,
        *,
        execute: bool = False,
        top_k: Optional[int] = None,
        initial_env: Optional[Dict[str, Union[ObjectSignature, str]]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        return_vars: Iterable[str] = (),
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        synthesis_mode: str = "auto",
        candidate_verifier: Optional[Callable[[str], bool]] = None,
        public_spec: Optional[Tuple[str, str]] = None,
        enable_skeleton_decomposition: bool = False,
        allow_external_open_world: bool = False,
        allowed_effect_rows: Optional[Iterable[str]] = None,
        program_override: Optional[ProgramTerm] = None,
    ) -> PipelineRunResult:
        if self.language_spec is None:
            res = self._execute_run(
                prompt,
                execute=execute,
                top_k=top_k,
                initial_env=initial_env,
                function_name=function_name,
                function_params=function_params,
                function_defaults=function_defaults,
                target_var=target_var,
                return_vars=return_vars,
                expected_return_arity=expected_return_arity,
                expected_return_carriers=expected_return_carriers,
                is_function_body=is_function_body,
                synthesis_mode=synthesis_mode,
                candidate_verifier=candidate_verifier,
                public_spec=public_spec,
                enable_skeleton_decomposition=enable_skeleton_decomposition,
                allow_external_open_world=allow_external_open_world,
                allowed_effect_rows=allowed_effect_rows,
                program_override=program_override,
            )
        else:
            with active_language_context(self.language_spec):
                res = self._execute_run(
                    prompt,
                    execute=execute,
                    top_k=top_k,
                    initial_env=initial_env,
                    function_name=function_name,
                    function_params=function_params,
                    function_defaults=function_defaults,
                    target_var=target_var,
                    return_vars=return_vars,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    is_function_body=is_function_body,
                    synthesis_mode=synthesis_mode,
                    candidate_verifier=candidate_verifier,
                    public_spec=public_spec,
                    enable_skeleton_decomposition=enable_skeleton_decomposition,
                    allow_external_open_world=allow_external_open_world,
                    allowed_effect_rows=allowed_effect_rows,
                    program_override=program_override,
                )
        if res.assurance_vector is None:
            eff_axes = (
                self.lattice.active_axis_names()
                if self.lattice is not None and hasattr(self.lattice, "active_axis_names")
                else ()
            )
            eff_order = int(getattr(res.derivation, "max_order", 0) or 0) if res.derivation is not None else 0
            eff_sb = bool(res.sandbox_result is not None)
            if not res.ok or res.certificate_tier == "REFUSED":
                av_obj = AssuranceLattice.bottom()
            elif res.certificate_tier == "CERTIFIED_SMC":
                av_obj = AssuranceLattice.for_smc_derivation(
                    active_axes=eff_axes,
                    max_order=eff_order,
                    sandbox_executed=eff_sb,
                )
            elif res.certificate_tier == "COMPILER_VERIFIED":
                av_obj = AssuranceLattice.for_compiler_verified(
                    active_axes=eff_axes,
                    max_order=eff_order,
                    sandbox_executed=eff_sb,
                )
            elif res.certificate_tier == "BOUNDARY_VERIFIED":
                av_obj = AssuranceLattice.for_boundary_verified(
                    active_axes=eff_axes,
                    max_order=eff_order,
                    sandbox_executed=eff_sb,
                )
            else:
                av_obj = AssuranceLattice.from_tier(
                    res.certificate_tier,
                    active_axes=eff_axes,
                    max_order=eff_order,
                    sandbox_executed=eff_sb,
                )
            res = replace(res, assurance_vector=av_obj.to_dict())
        if res.certificate is None:
            res = replace(
                res,
                certificate=self.build_certificate(res, prompt=prompt, initial_env=initial_env),
            )
        return res

    def _format_compact_catalog_signatures(self, max_ops: int) -> List[str]:
        """Return compact untruncated headers `- op(params)` when non-core universe size <= max_ops."""
        if max_ops <= 0:
            return []
        non_core = [
            m
            for m in self.morphisms
            if str(get_attr(m, "module_name", None) or "").strip().lower() not in self.core_modules
        ]
        if not non_core or len(non_core) > max_ops:
            return []
        headers: List[str] = []
        for m in non_core:
            mid = str(get_attr(m, "morphism_id", None) or "").strip()
            if not mid:
                continue
            raw_dom = get_attr(m, "domain", {}) or {}
            pnames: List[str] = []
            if isinstance(raw_dom, dict):
                for sk, sv in raw_dom.items():
                    if derive_value_class(sv) != "data":
                        pnames.append(str(sk))
            headers.append(f"- {mid}({', '.join(pnames)})")
        return headers

    def _execute_run(
        self,
        prompt: str,
        *,
        execute: bool = False,
        top_k: Optional[int] = None,
        initial_env: Optional[Dict[str, Union[ObjectSignature, str]]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        return_vars: Iterable[str] = (),
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        synthesis_mode: str = "auto",
        candidate_verifier: Optional[Callable[[str], bool]] = None,
        public_spec: Optional[Tuple[str, str]] = None,
        enable_skeleton_decomposition: bool = False,
        allow_external_open_world: bool = False,
        allowed_effect_rows: Optional[Iterable[str]] = None,
        program_override: Optional[ProgramTerm] = None,
    ) -> PipelineRunResult:
        t_run_start = time.perf_counter()
        layer_ms: Dict[str, float] = {}
        dyn_budget_holder: Dict[str, Any] = {}
        res = self._execute_run_core(
            prompt,
            execute=execute,
            top_k=top_k,
            initial_env=initial_env,
            function_name=function_name,
            function_params=function_params,
            function_defaults=function_defaults,
            target_var=target_var,
            return_vars=return_vars,
            expected_return_arity=expected_return_arity,
            expected_return_carriers=expected_return_carriers,
            is_function_body=is_function_body,
            synthesis_mode=synthesis_mode,
            candidate_verifier=candidate_verifier,
            public_spec=public_spec,
            enable_skeleton_decomposition=enable_skeleton_decomposition,
            allow_external_open_world=allow_external_open_world,
            allowed_effect_rows=allowed_effect_rows,
            program_override=program_override,
            layer_ms=layer_ms,
            dyn_budget_holder=dyn_budget_holder,
        )
        merged_timings = dict(layer_ms)
        merged_timings["total_pipeline_ms"] = round((time.perf_counter() - t_run_start) * 1000.0, 2)
        eff_budget = res.dynamic_budget if res.dynamic_budget is not None else (dyn_budget_holder or None)
        return replace(res, layer_timings_ms=merged_timings, dynamic_budget=eff_budget)

    def _execute_run_core(
        self,
        prompt: str,
        *,
        execute: bool = False,
        top_k: Optional[int] = None,
        initial_env: Optional[Dict[str, Union[ObjectSignature, str]]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        return_vars: Iterable[str] = (),
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        synthesis_mode: str = "auto",
        candidate_verifier: Optional[Callable[[str], bool]] = None,
        public_spec: Optional[Tuple[str, str]] = None,
        enable_skeleton_decomposition: bool = False,
        allow_external_open_world: bool = False,
        allowed_effect_rows: Optional[Iterable[str]] = None,
        program_override: Optional[ProgramTerm] = None,
        layer_ms: Optional[Dict[str, float]] = None,
        dyn_budget_holder: Optional[Dict[str, Any]] = None,
    ) -> PipelineRunResult:
        timings = layer_ms if layer_ms is not None else {}

        def _add_ms(key: str, t0: float) -> float:
            dt = (time.perf_counter() - t0) * 1000.0
            timings[key] = round(timings.get(key, 0.0) + dt, 2)
            return dt

        def _merge_elab_timings(elab_res: PipelineRunResult, t0: float) -> PipelineRunResult:
            total_dt = (time.perf_counter() - t0) * 1000.0
            elab_lt = getattr(elab_res, "layer_timings_ms", None) or {}
            sb_sub = float(elab_lt.get("layer5_sandbox_ms", 0.0) or 0.0)
            if "layer5_sandbox_ms" in elab_lt:
                timings["layer5_sandbox_ms"] = round(timings.get("layer5_sandbox_ms", 0.0) + sb_sub, 2)
            elab_only = max(0.0, total_dt - sb_sub)
            timings["layer4_elaborate_ms"] = round(timings.get("layer4_elaborate_ms", 0.0) + elab_only, 2)
            return elab_res

        active_backend = self.language_backend

        normalized_env: Dict[str, ObjectSignature] = {}
        init_ctx: Dict[str, str] = {}
        for k, val in (initial_env or {}).items():
            k_s = str(k).strip()
            if not k_s:
                continue
            if isinstance(val, ObjectSignature):
                normalized_env[k_s] = val
                init_ctx[k_s] = val.carrier
            else:
                c_s = str(val or "any").strip() or "any"
                c_head = parse_carrier(c_s).head
                proto = self._carrier_prototypes.get(c_head)
                if proto is not None:
                    normalized_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        typestate=proto.typestate,
                        module=proto.module,
                        properties=proto.properties,
                        property_polymorphic=proto.property_polymorphic,
                    )
                else:
                    normalized_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        property_polymorphic=(c_s.lower() == "any"),
                        is_type_var=False,
                    )
                init_ctx[k_s] = c_s

        fn_defs_map = dict(function_defaults or {})
        eff_b_fn = active_backend or get_active_language_backend()
        for raw_fp in (function_params or ()):
            fp_s = str(raw_fp or "").strip()
            if not fp_s or fp_s in normalized_env:
                continue
            if fp_s in fn_defs_map and fn_defs_map[fp_s] is not None:
                dv = fn_defs_map[fp_s]
                def_c = eff_b_fn.infer_value_carrier(dv) or "any"
                normalized_env[fp_s] = ObjectSignature(
                    carrier=def_c,
                    property_polymorphic=(def_c == "any"),
                    is_type_var=False,
                )
                init_ctx[fp_s] = def_c
            else:
                normalized_env[fp_s] = ObjectSignature(carrier="any", property_polymorphic=True, is_type_var=True)
                init_ctx[fp_s] = "any"

        non_core_count = sum(
            1
            for m in self.morphisms
            if str(get_attr(m, "module_name", None) or "").strip().lower() not in self.core_modules
        )
        warnings_acc: List[str] = list(self.import_warnings)
        raw_mode = str(synthesis_mode or "auto").strip().lower()
        mode_aliases = {
            "judgment1_only": "closed_verified",
            "elaboration": "open_assisted",
        }
        s_mode_l = mode_aliases.get(raw_mode, raw_mode)
        if s_mode_l not in ("auto", "closed_verified", "open_assisted"):
            s_mode_l = "auto"

        if (
            s_mode_l == "auto"
            and not function_name
            and not return_vars
            and not parse_formal_term(prompt).ok
        ):
            det_sig = self.language_driver.detect_requested_function_signature(prompt)
            if det_sig is not None:
                function_name = det_sig[0]
                if not list(function_params or ()):
                    function_params = det_sig[1]
                    for fp_d in function_params:
                        fp_s = str(fp_d).strip()
                        if fp_s and fp_s not in normalized_env:
                            normalized_env[fp_s] = ObjectSignature(
                                carrier="any",
                                property_polymorphic=True,
                                is_type_var=True,
                            )
                            init_ctx[fp_s] = "any"

        has_explicit_open_ctx = (
            not return_vars
            and (bool(normalized_env) or bool(function_name) or bool(target_var) or public_spec is not None)
            and not parse_formal_term(prompt).ok
        )
        is_open_context_task = has_explicit_open_ctx or s_mode_l == "open_assisted"
        eligible_elaboration_fallback = (
            (s_mode_l == "open_assisted")
            or (s_mode_l == "auto" and has_explicit_open_ctx)
        ) and self.enable_bidirectional_elaboration
        prefer_j1 = bool(getattr(settings, "prefer_judgment1_over_elaboration", True))
        want_direct_elaboration = (s_mode_l == "open_assisted") or (
            eligible_elaboration_fallback
            and (not prefer_j1 or bool(function_name) or is_function_body or public_spec is not None)
        )
        if want_direct_elaboration and self.has_llm and self.generate_fn is not None:
            if s_mode_l == "open_assisted" and enable_skeleton_decomposition:
                t_el0 = time.perf_counter()
                skel_res = self._run_skeleton_decomposition_elaboration(
                    prompt,
                    execute=execute,
                    normalized_env=normalized_env,
                    init_ctx=init_ctx,
                    function_name=function_name,
                    function_params=function_params,
                    function_defaults=function_defaults,
                    target_var=target_var,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    is_function_body=is_function_body,
                    warnings_acc=warnings_acc,
                    candidate_verifier=candidate_verifier,
                    public_spec=public_spec,
                    allow_external_open_world=allow_external_open_world,
                )
                if skel_res is not None:
                    return _merge_elab_timings(skel_res, t_el0)
            t_el0 = time.perf_counter()
            elab_res = self._run_bidirectional_elaboration(
                prompt,
                execute=execute,
                normalized_env=normalized_env,
                init_ctx=init_ctx,
                function_name=function_name,
                function_params=function_params,
                function_defaults=function_defaults,
                target_var=target_var,
                expected_return_arity=expected_return_arity,
                expected_return_carriers=expected_return_carriers,
                is_function_body=is_function_body,
                warnings_acc=warnings_acc,
                allow_program_term_passthrough=False,
                candidate_verifier=candidate_verifier,
                public_spec=public_spec,
                allow_external_open_world=allow_external_open_world,
            )
            if elab_res is not None:
                return _merge_elab_timings(elab_res, t_el0)

        env_carriers_for_ret = tuple(
            sig.carrier for sig in normalized_env.values() if getattr(sig, "carrier", None)
        )
        if is_open_context_task:
            active_retriever, active_planner, schemes_active = self._get_scheme_augmented_engines(env_carriers_for_ret)
        else:
            active_retriever, active_planner, schemes_active = self.retriever, self.planner, False

        use_preretrieval = self.enable_stage1_preretrieval or is_open_context_task
        pre_sigs: List[str] = []
        compact_max_ops = int(getattr(settings, "stage1_complete_catalog_max_ops", 16) or 0)
        if self.has_llm and non_core_count > 0:
            t_pre0 = time.perf_counter()
            if not is_open_context_task and 0 < non_core_count <= compact_max_ops:
                pre_sigs = self._format_compact_catalog_signatures(compact_max_ops)
            elif use_preretrieval and active_retriever.embed_fn is not None:
                top_m_pre = min(12 if schemes_active else 10, max(4, non_core_count))
                pre_sigs = active_retriever.pre_retrieve_context(prompt, top_m=top_m_pre)
            _add_ms("layer0_preretrieval_ms", t_pre0)

        budget_mode = str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower()
        prompt_clause_cnt = _count_structural_clauses(prompt)
        dyn_budget = compute_dynamic_budget(
            coercion_graph=self.coercion_graph,
            prerequisite_graph=self.prerequisite_graph,
            universe_size=len(self.morphisms),
            prompt_clause_count=prompt_clause_cnt,
            prompt_char_count=len(str(prompt or "").strip()),
            mode=budget_mode,
            explicit_coercion_hops=self._max_coercion_hops,
            explicit_prerequisite_hops=self._max_prerequisite_hops,
            base_coercion_hops=int(getattr(settings, "max_coercion_hops", 4)),
            base_prerequisite_hops=int(getattr(settings, "max_prerequisite_hops", 3)),
            base_repair_turns=int(self.max_repair_turns),
            min_chars=int(getattr(settings, "hierarchical_stage1_min_chars", 420)),
            min_clauses=int(getattr(settings, "hierarchical_stage1_min_clauses", 7)),
            leaf_clause_budget=int(getattr(settings, "hierarchical_stage1_leaf_clauses", 4)),
            has_verifier=(candidate_verifier is not None or public_spec is not None),
        )
        if not self.has_llm:
            eff_max_repair = 0
        elif self._explicit_max_repair_turns or budget_mode == "fixed":
            eff_max_repair = int(self.max_repair_turns)
        else:
            eff_max_repair = compute_cegis_ceiling(
                prompt_clause_cnt,
                base_repairs=int(self.max_repair_turns),
                hard_cap=5,
            )
        dyn_budget.cegis_repair_ceiling = eff_max_repair
        j1_progress_guard = MonotoneProgressGuard(
            max_repairs=eff_max_repair,
            allow_non_strict_same_tier=0,
        )

        def _sync_budget() -> None:
            if dyn_budget_holder is not None:
                dyn_budget_holder.clear()
                dyn_budget_holder.update(dyn_budget.to_dict())

        _sync_budget()
        repair_feedback: Optional[str] = None
        under_spec_repairs = 0

        unit_carriers_for_ret = (
            self.prerequisite_graph.unit_carrier_heads
            if self.prerequisite_graph is not None
            else ()
        )
        if candidate_verifier is not None:
            j1_witness_spec: Optional[Tuple[str, str]] = None
        elif public_spec is not None:
            j1_witness_spec = public_spec
        elif is_open_context_task and bool(getattr(settings, "enable_witness_cegis", True)):
            j1_witness_spec = self.language_driver.extract_public_smoke_witness(
                prompt,
                function_name,
                function_params=list(function_params or ()),
                target_var=target_var,
                function_defaults=fn_defs_map,
                is_function_body=is_function_body,
            )
        else:
            j1_witness_spec = None

        program = None
        deriv_res = None
        chosen = None
        lower_res = None
        coercion_count = 0
        j1_failure: Optional[PipelineRunResult] = None
        j1_entailment_incomplete = False
        j1_planner_capacity_exhausted = False
        j1_dropped_grounded_assets = False
        last_ret_allowed_modules: Optional[Set[str]] = None
        last_grounded_paths: List[str] = []

        dyn_few_shot: Optional[List[Dict[str, str]]] = None
        if (
            self.has_llm
            and bool(getattr(settings, "enable_dynamic_few_shot", True))
            and int(getattr(settings, "dynamic_few_shot_k", 2) or 0) > 0
            and not is_open_context_task
        ):
            bank = getattr(self, "_exemplar_bank", None)
            if bank is None:
                try:
                    bank = UniverseExemplarBank.from_universe(
                        self.morphisms,
                        self.lattice,
                        embed_fn=getattr(self.retriever, "embed_fn", None),
                        core_modules=self.core_modules,
                    )
                    self._exemplar_bank = bank
                except Exception:
                    bank = None
            if bank is not None:
                try:
                    dyn_few_shot = bank.retrieve_few_shot(
                        prompt,
                        k=int(getattr(settings, "dynamic_few_shot_k", 2) or 2),
                    )
                except Exception:
                    dyn_few_shot = None

        for attempt in range(eff_max_repair + 1):
            t_dec0 = time.perf_counter()
            fe_res: Optional[Any] = None
            if program_override is not None and attempt == 0:
                dag_errs_ov = program_override.validate_dag()
                if dag_errs_ov:
                    return PipelineRunResult(
                        ok=False,
                        stage_failed="frontend",
                        refusal_kind="INVALID_IR",
                        error="; ".join(dag_errs_ov),
                        warnings=tuple(warnings_acc),
                        program=program_override,
                    )
                fe_res = SimpleNamespace(ok=True, term=program_override, warnings=(), error=None, error_code=None)
            elif (
                attempt == 0
                and repair_feedback is None
                and self.has_llm
                and self.generate_fn is not None
                and bool(getattr(settings, "enable_hierarchical_stage1", True))
                and not function_name
                and not target_var
                and not return_vars
            ):
                fe_res = compile_hierarchical_program_term(
                    prompt,
                    self.generate_fn,
                    loaded_modules=self.loaded_modules,
                    candidate_signatures=pre_sigs,
                    initial_context=init_ctx,
                    function_name=function_name,
                    function_params=function_params,
                    target_var=target_var,
                    repair_feedback=repair_feedback,
                    dynamic_few_shot=dyn_few_shot,
                )
            if fe_res is None:
                fe_res = compile_prompt_to_term(
                    prompt,
                    has_llm=self.has_llm,
                    generate_fn=self.generate_fn,
                    loaded_modules=self.loaded_modules,
                    candidate_signatures=pre_sigs,
                    initial_context=init_ctx,
                    function_name=function_name,
                    function_params=function_params,
                    function_defaults=function_defaults,
                    target_var=target_var,
                    return_vars=return_vars,
                    repair_feedback=repair_feedback,
                    dynamic_few_shot=dyn_few_shot,
                )
            _add_ms("layer0_decompose_ms", t_dec0)
            if fe_res is not None:
                fe_depth = int(getattr(fe_res, "decomposition_depth", 0) or 0)
                if fe_depth > dyn_budget.decomposition_depth_used:
                    dyn_budget.decomposition_depth_used = fe_depth
                    _sync_budget()
            warnings_acc.extend(fe_res.warnings)
            warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if not fe_res.ok or fe_res.term is None:
                fe_err = str(fe_res.error or "")
                if (
                    self.has_llm
                    and attempt < eff_max_repair
                    and fe_res.error_code == "STRUCTURAL_DAG_INVALID"
                ):
                    go_dag, stop_dag = j1_progress_guard.should_continue(
                        refusal_kind="STRUCTURAL_DAG_INVALID",
                        error_count=1,
                        diagnostics=[fe_err],
                    )
                    if go_dag:
                        repair_feedback = (
                            f"Structural DAG validation failed: {fe_err}. "
                            "If using kind='loop' or kind='branch', populate non-empty 'condition' and 'body' child terms; "
                            "otherwise decompose using kind='call' steps."
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_dag
                    _sync_budget()
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="frontend",
                    refusal_kind="SLM_COMPILE_ERROR" if self.has_llm else "FORMAL_SYNTAX_ERROR",
                    error=fe_res.error,
                    warnings=warnings_tup,
                )
                break

            program = fe_res.term
            if bool(getattr(settings, "enable_local_schema_provider", True)):
                probed_schemas = probe_program_asset_schemas(program, lattice=self.lattice)
                if probed_schemas:
                    for a_key, a_props in probed_schemas.items():
                        cur_sig_a = normalized_env.get(a_key)
                        if cur_sig_a is not None:
                            merged_p = dict(cur_sig_a.props_dict())
                            for pk_a, pv_a in a_props.items():
                                if pk_a not in merged_p:
                                    merged_p[pk_a] = pv_a
                            normalized_env[a_key] = replace(
                                cur_sig_a,
                                properties=tuple(sorted(merged_p.items())),
                            )
                        else:
                            normalized_env[a_key] = ObjectSignature(
                                carrier="any",
                                properties=tuple(sorted(a_props.items())),
                                property_polymorphic=True,
                            )
            is_slm_mode = self.has_llm and program.source_mode == "slm_compiled"
            can_retry = is_slm_mode and attempt < eff_max_repair

            # Layer 0.5: Explicit Module Specification Constraints (never retry unavailable domain)
            unavail_err, allowed_modules, strict_modules_by_term, mod_warnings = self._resolve_module_constraints(program)
            if mod_warnings:
                warnings_acc.extend(mod_warnings)
                warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if unavail_err:
                return PipelineRunResult(
                    ok=False,
                    stage_failed="domain_constraint",
                    refusal_kind="UNAVAILABLE_DOMAIN",
                    error=unavail_err,
                    warnings=warnings_tup,
                    program=program,
                )

            if not _program_has_grounded_computation(program, set(normalized_env.keys())):
                if can_retry:
                    go_cg, stop_cg = j1_progress_guard.should_continue(
                        refusal_kind="OUT_OF_UNIVERSE",
                        error_count=1,
                        diagnostics=["constant-only expression rejected"],
                    )
                    if go_cg:
                        repair_feedback = (
                            "Constant-only expression rejected under closed-world semantics: "
                            "no loaded universe operation was invoked and no pre-bound context variable was referenced. "
                            "Decompose the request into kind='call' step(s) for the requested operation(s) instead of "
                            "answering directly with bare kind='expr' constants or None."
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_cg
                    _sync_budget()
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="retrieval",
                    refusal_kind="OUT_OF_UNIVERSE",
                    error=(
                        "Program invokes no loaded universe operation and references no pre-bound context variable "
                        "(ungrounded constant-only expression rejected under closed-world semantics)."
                    ),
                    warnings=warnings_tup,
                    program=program,
                )
                break

            ret_allowed_modules = (
                (set(allowed_modules) | {SCHEME_MODULE_NAME})
                if (allowed_modules is not None and schemes_active)
                else allowed_modules
            )

            # Layer 1: Calibrated Hybrid Per-Subgoal Morphism Retrieval with H_0 OOD Gate
            j1_entailment_incomplete = False
            j1_planner_capacity_exhausted = False
            j1_dropped_grounded_assets = False
            last_ret_allowed_modules = ret_allowed_modules
            last_grounded_paths = sorted({
                str(v).strip()
                for v in program.grounded_assets().values()
                if v is not None and str(v).strip()
            })
            t_ret0 = time.perf_counter()
            if active_retriever is not None:
                active_retriever._entailment_adjudicator_available = bool(
                    ((self.has_llm and self.generate_fn is not None) or self.entailment_verify_fn is not None)
                    and bool(getattr(settings, "enable_semantic_entailment_gate", True))
                )
            ret_res = active_retriever.retrieve_program_with_diagnostics(
                program,
                top_k=top_k,
                allowed_modules=ret_allowed_modules,
                strict_modules_by_term=strict_modules_by_term,
                initial_env_carriers=env_carriers_for_ret,
                unit_prereq_carriers=unit_carriers_for_ret,
            )
            if (
                ret_allowed_modules is not None
                and program.source_mode == "slm_compiled"
            ):
                explicit_hint_terms: Dict[str, str] = {}
                for t_obj in program.flatten_terms():
                    if t_obj.kind != "call" or not t_obj.module_hint:
                        continue
                    hint_l = str(t_obj.module_hint).strip().lower()
                    h_mod = self._alias_to_module.get(hint_l, hint_l)
                    if h_mod and h_mod in self.loaded_modules and h_mod not in ret_allowed_modules:
                        explicit_hint_terms[t_obj.id] = h_mod
                if explicit_hint_terms:
                    failed_tids = set(ret_res.ood_terms.keys()) | set(ret_res.missing_terms)
                    scoped_strict = dict(strict_modules_by_term)
                    allowed_non_core = set(ret_allowed_modules) - set(self.core_modules)
                    for m_tid, cs in ret_res.candidates_by_term.items():
                        if m_tid in explicit_hint_terms or m_tid in scoped_strict or not cs or m_tid in failed_tids:
                            continue
                        top_m = cs[0]
                        top_mod = str(get_attr(top_m, "module_name", None) or "").strip().lower()
                        if top_mod and top_mod in allowed_non_core:
                            scoped_strict[m_tid] = top_mod
                    for h_tid, h_mod in explicit_hint_terms.items():
                        scoped_strict[h_tid] = h_mod
                    expanded_allowed = set(ret_allowed_modules) | set(explicit_hint_terms.values())
                    ret_res = active_retriever.retrieve_program_with_diagnostics(
                        program,
                        top_k=top_k,
                        allowed_modules=expanded_allowed,
                        strict_modules_by_term=scoped_strict,
                        initial_env_carriers=env_carriers_for_ret,
                        unit_prereq_carriers=unit_carriers_for_ret,
                    )
                    ret_allowed_modules = expanded_allowed
                    warnings_acc.append(
                        f"Scoped mixed-domain required_modules solely for explicit term module_hint(s): {', '.join(sorted(set(explicit_hint_terms.values())))}."
                    )
                    warnings_tup = tuple(dict.fromkeys(warnings_acc))
            _add_ms("layer1_retrieve_ms", t_ret0)
            if ret_res.ood_terms:
                program, ret_res, sink_warns = _eta_contract_unentailed_terminal_sinks(program, ret_res)
                if sink_warns:
                    warnings_acc.extend(sink_warns)
                    warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if ret_res.ood_terms:
                partial_match = any(bool(cs) for cs in ret_res.candidates_by_term.values())
                if can_retry and partial_match:
                    go_ood, stop_ood = j1_progress_guard.should_continue(
                        refusal_kind="OUT_OF_UNIVERSE",
                        error_count=len(ret_res.ood_terms),
                        diagnostics=list(ret_res.ood_terms.values()),
                    )
                    if go_ood:
                        matched_hint = _format_repair_candidate_hints(ret_res.candidates_by_term, pre_sigs)
                        repair_feedback = (
                            "Out-of-universe filler/unmatched step(s) rejected by H_0 gate: "
                            + ", ".join(ret_res.ood_terms.values())
                            + "\nDrop non-operation meta/output steps or re-phrase to loaded operations:\n"
                            + matched_hint
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_ood
                    _sync_budget()
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="retrieval",
                    refusal_kind="OUT_OF_UNIVERSE",
                    error=f"Out-of-universe operation(s) rejected under H_0 calibration: {', '.join(ret_res.ood_terms.values())}",
                    warnings=warnings_tup,
                    program=program,
                )
                break
            if ret_res.missing_terms:
                if can_retry:
                    go_miss, stop_miss = j1_progress_guard.should_continue(
                        refusal_kind="NO_MATCHING_OPERATION",
                        error_count=len(ret_res.missing_terms),
                        diagnostics=list(ret_res.missing_terms),
                    )
                    if go_miss:
                        repair_feedback = (
                            "No loaded operation matched term(s): "
                            + ", ".join(ret_res.missing_terms)
                            + ("\nAvailable operations:\n" + "\n".join(pre_sigs[:10]) if pre_sigs else "")
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_miss
                    _sync_budget()
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="retrieval",
                    refusal_kind="NO_MATCHING_OPERATION",
                    error=f"No matching morphisms retrieved for term(s): {', '.join(ret_res.missing_terms)}",
                    warnings=warnings_tup,
                    program=program,
                )
                break
            cands_by_term = dict(ret_res.candidates_by_term)
            h0_thresholds_map = dict(ret_res.h0_thresholds)

            program, cands_by_term, h0_thresholds_map, eta_warns = _eta_contract_phantom_asset_loaders(
                program,
                cands_by_term,
                h0_thresholds_map,
                normalized_env,
                active_planner.lattice,
            )
            if eta_warns:
                warnings_acc.extend(eta_warns)
                warnings_tup = tuple(dict.fromkeys(warnings_acc))

            program, cands_by_term, h0_thresholds_map, prune_warns = _prune_unentailed_disconnected_terms(
                program,
                cands_by_term,
                h0_thresholds_map,
                active_retriever,
            )
            if prune_warns:
                warnings_acc.extend(prune_warns)
                warnings_tup = tuple(dict.fromkeys(warnings_acc))

            # Layer 1.5: Stage 2 Closed-Loop Schema-Grounded GBNF Binding
            if program.source_mode == "slm_compiled" and self.schema_bind_fn is not None:
                t_bind0 = time.perf_counter()
                bind_kwargs = self._build_stage2_bind_kwargs(active_planner)
                bind_res = self.schema_bind_fn(
                    program,
                    cands_by_term,
                    **bind_kwargs,
                )
                _add_ms("layer1_5_bind_ms", t_bind0)
                if bind_res is not None:
                    if getattr(bind_res, "program", None) is not None:
                        program = bind_res.program
                    b_warns = list(getattr(bind_res, "warnings", ()) or ())
                    if b_warns:
                        warnings_acc.extend(b_warns)
                        warnings_tup = tuple(dict.fromkeys(warnings_acc))

            # Layer 2: Categorical Derivation Planning with Coherent Coercions & Control Flow
            t_plan0 = time.perf_counter()
            has_verif = j1_witness_spec is not None or candidate_verifier is not None
            if budget_mode == "auto":
                deriv_max, exp_max = compute_beam_budget(
                    cands_by_term,
                    universe_size=len(self.morphisms),
                    has_verifier=has_verif,
                )
            else:
                deriv_max = 12 if has_verif else 8
                exp_max = 400
            dyn_budget.beam_width = deriv_max
            dyn_budget.max_expansions = exp_max
            dyn_budget.retrieval_top_k_by_term = {tid: len(cs) for tid, cs in cands_by_term.items()}
            _sync_budget()
            deriv_res = active_planner.derive(
                program,
                cands_by_term,
                max_derivations=deriv_max,
                max_expansions=exp_max,
                allowed_modules=ret_allowed_modules,
                h0_thresholds=h0_thresholds_map,
                initial_env=normalized_env or None,
                allowed_effect_rows=allowed_effect_rows,
            )
            if not deriv_res.ok and getattr(deriv_res, "protocol_bridge_gaps", ()):
                ppc_outcome = self._attempt_ceg_ppc(
                    program=program,
                    cands_by_term=cands_by_term,
                    h0_thresholds_map=h0_thresholds_map,
                    deriv_res=deriv_res,
                    active_planner=active_planner,
                    deriv_max=deriv_max,
                    ret_allowed_modules=ret_allowed_modules,
                    normalized_env=normalized_env,
                )
                if ppc_outcome is not None:
                    program, cands_by_term, h0_thresholds_map, deriv_res, ppc_warns = ppc_outcome
                    if ppc_warns:
                        warnings_acc.extend(ppc_warns)
                        warnings_tup = tuple(dict.fromkeys(warnings_acc))
            _add_ms("layer2_plan_ms", t_plan0)

            def _passes_candidate_checks(code_s: str) -> Tuple[bool, str]:
                if eligible_elaboration_fallback and function_name:
                    rc_err = self.language_driver.check_return_contract(
                        code_s,
                        function_name=function_name,
                        expected_return_arity=expected_return_arity,
                        expected_return_carriers=expected_return_carriers,
                    )
                    if rc_err is not None:
                        return False, rc_err
                if candidate_verifier is not None:
                    try:
                        if not bool(candidate_verifier(code_s)):
                            return False, "Candidate verifier rejected code."
                    except Exception as cv_e:
                        return False, f"Candidate verifier error: {cv_e}"
                if j1_witness_spec is not None:
                    return self._run_public_witness(code_s, j1_witness_spec)
                return True, ""

            def _try_cegis_candidates(skip_deriv: Any = None) -> Optional[Tuple[Any, Any]]:
                if (candidate_verifier is None and j1_witness_spec is None) or not deriv_res.candidates:
                    return None
                for cand_d in list(deriv_res.candidates)[:12]:
                    if skip_deriv is not None and cand_d is skip_deriv:
                        continue
                    l_res = lower_and_emit(
                        cand_d,
                        program,
                        language_backend=active_backend,
                        unit_algebra=self.unit_algebra,
                        lattice=getattr(active_planner, "lattice", self.lattice),
                        allow_model_estimated_scalars=self.allow_model_estimated_scalars,
                    )
                    if l_res.ok and _passes_candidate_checks(l_res.code)[0]:
                        return cand_d, l_res
                return None

            chosen = deriv_res.chosen_derivation
            lower_res = None
            if (candidate_verifier is not None or j1_witness_spec is not None) and (
                deriv_res.refusal_kind == "AMBIGUITY" or not deriv_res.ok
            ):
                cegis_hit = _try_cegis_candidates()
                if cegis_hit is not None:
                    chosen, lower_res = cegis_hit

            if lower_res is None and (not deriv_res.ok or chosen is None):
                rkind = deriv_res.refusal_kind
                if (
                    rkind == "UNDER_SPECIFIED"
                    and program.source_mode == "slm_compiled"
                    and active_retriever is not None
                ):
                    seen_top_mids: Set[str] = set()
                    top_morphs: List[Any] = []
                    top_steps_pre: List[DerivationStep] = []
                    pre_term_map: Dict[str, IntentTerm] = {}
                    for ft in program.flatten_terms():
                        if ft.kind != "call":
                            continue
                        pre_term_map[ft.id] = ft
                        fcands = cands_by_term.get(ft.id) or []
                        if not fcands:
                            continue
                        top_c = fcands[0]
                        top_mid = str(getattr(top_c, "morphism_id", None) or "")
                        top_m = getattr(top_c, "morphism", None)
                        if top_m is not None and top_mid not in seen_top_mids:
                            seen_top_mids.add(top_mid)
                            top_morphs.append(top_m)
                            top_steps_pre.append(
                                DerivationStep(
                                    intent_term_id=ft.id,
                                    morphism=top_m,
                                    morphism_id=top_mid,
                                    is_coercion=False,
                                    is_prerequisite=False,
                                    domain_wiring={},
                                    output_var="",
                                    codomain_sig=ObjectSignature(carrier="any"),
                                    step_cost=0.0,
                                )
                            )
                    has_rr_pre = (
                        getattr(active_retriever, "rerank_entailment_fn", None) is not None
                        or getattr(active_retriever, "rerank_fn", None) is not None
                        or getattr(active_retriever, "rerank_batch_fn", None) is not None
                    )
                    max_rr_pre: Optional[float] = None
                    _eff_alpha_pre = float(getattr(settings, "conformal_alpha", 0.05))
                    if hasattr(active_retriever, "effective_rerank_threshold"):
                        tau_pre = float(active_retriever.effective_rerank_threshold())
                    elif getattr(active_retriever, "_conformal_threshold", None) is not None:
                        tau_pre = float(getattr(active_retriever, "_conformal_threshold"))
                    else:
                        tau_pre = float(getattr(active_retriever, "ood_rerank_threshold", 0.5))
                    if hasattr(active_retriever, "effective_entailment_upper_threshold"):
                        tau_ent_upper_pre = float(active_retriever.effective_entailment_upper_threshold())
                    elif getattr(active_retriever, "_conformal_median", None) is not None:
                        tau_ent_upper_pre = float(getattr(active_retriever, "_conformal_median"))
                    else:
                        tau_ent_upper_pre = round(analytical_conformal_band(tau_pre, _eff_alpha_pre).tau_upper, 4)
                    if top_morphs and has_rr_pre:
                        ent_docs_pre = [build_morphism_document(m) for m in top_morphs]
                        _ent_fn_pre = (
                            getattr(active_retriever, "_run_reranker_entailment", None)
                            or active_retriever._run_reranker_single
                        )
                        prompt_rr_pre = _ent_fn_pre(prompt, ent_docs_pre)
                        if prompt_rr_pre:
                            max_rr_pre = max(float(v) for v in prompt_rr_pre)
                            if max_rr_pre < tau_pre:
                                rkind = "OUT_OF_UNIVERSE"
                                j1_failure = PipelineRunResult(
                                    ok=False,
                                    stage_failed="retrieval",
                                    refusal_kind="OUT_OF_UNIVERSE",
                                    error=(
                                        f"OUT_OF_UNIVERSE: max prompt entailment {max_rr_pre:.3f} < calibrated H_0 "
                                        f"threshold {tau_pre:.2f} (takes precedence over slot-level UNDER_SPECIFIED: "
                                        f"{deriv_res.reason})"
                                    ),
                                    warnings=warnings_tup,
                                    program=program,
                                    derivation_candidates=deriv_res.candidates,
                                )
                                break
                    if (
                        rkind == "UNDER_SPECIFIED"
                        and top_steps_pre
                        and ((self.has_llm and self.generate_fn is not None) or self.entailment_verify_fn is not None)
                        and bool(getattr(settings, "enable_semantic_entailment_gate", True))
                        and (max_rr_pre is None or max_rr_pre < tau_ent_upper_pre)
                    ):
                        ent_ok_pre, ent_reason_pre = self._verify_semantic_entailment(
                            prompt,
                            top_steps_pre,
                            term_by_id=pre_term_map,
                            operation_only=True,
                        )
                        if not ent_ok_pre:
                            rkind = "OUT_OF_UNIVERSE"
                            j1_failure = PipelineRunResult(
                                ok=False,
                                stage_failed="entailment",
                                refusal_kind="OUT_OF_UNIVERSE",
                                error=(
                                    f"OUT_OF_UNIVERSE: operation not entailed by request ({ent_reason_pre}) "
                                    f"(takes precedence over slot-level UNDER_SPECIFIED: {deriv_res.reason})"
                                ),
                                warnings=warnings_tup,
                                program=program,
                                derivation_candidates=deriv_res.candidates,
                            )
                            break
                should_retry_plan = False
                if can_retry:
                    if rkind in ("UNCOMPOSABLE_TYPES", "FORMAT_MISMATCH", "UNBOUND_PORT"):
                        should_retry_plan = True
                    elif (
                        rkind == "UNDER_SPECIFIED"
                        and under_spec_repairs < 1
                        and _should_repair_under_specified(
                            deriv_res.reason,
                            cands_by_term,
                            prompt,
                            effective_allow_estimated_scalars(self.allow_model_estimated_scalars),
                            lattice=getattr(active_planner, "lattice", self.lattice),
                        )
                    ):
                        under_spec_repairs += 1
                        should_retry_plan = True
                if should_retry_plan:
                    go_pl, stop_pl = j1_progress_guard.should_continue(
                        refusal_kind=rkind,
                        error_count=1,
                        diagnostics=[str(deriv_res.reason or "")],
                    )
                    if go_pl:
                        sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                        extra_rule = (
                            " If a parameter requires arithmetic from prompt numbers, compute it via kind='expr'."
                            if rkind == "UNDER_SPECIFIED"
                            else " Ensure term input/output types and dataflow wiring match the candidate signatures."
                        )
                        repair_feedback = (
                            f"Static planner failed with {rkind}: {deriv_res.reason}.{extra_rule}\n"
                            f"Candidate signatures:\n{sig_hints}"
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_pl
                    _sync_budget()
                call_terms_here = [t for t in program.flatten_terms() if t.kind == "call"]
                if (
                    deriv_res.refusal_kind == "UNCOMPOSABLE_TYPES"
                    and len(call_terms_here) >= 3
                    and not ret_res.ood_terms
                    and not ret_res.missing_terms
                ):
                    j1_planner_capacity_exhausted = True
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="planning",
                    refusal_kind=deriv_res.refusal_kind,
                    error=deriv_res.reason,
                    warnings=warnings_tup,
                    program=program,
                    derivation_candidates=deriv_res.candidates,
                )
                break

            assert chosen is not None
            if lower_res is None:
                chosen, program, coal_warns = _coalesce_redundant_pure_calls(
                    chosen,
                    program,
                    getattr(active_planner, "lattice", self.lattice),
                )
                if coal_warns:
                    warnings_acc.extend(coal_warns)
                    warnings_tup = tuple(dict.fromkeys(warnings_acc))
            coercion_count = _count_coercions(chosen.steps)

            # Layer 3: Algebraic Derivation Lowering & LanguageBackend Emission
            t_low0 = time.perf_counter()
            witness_fail_msg = ""
            if lower_res is None:
                chosen_pb, pb_warns = self._ground_prerequisite_step_params(
                    chosen,
                    program,
                    active_planner,
                )
                if chosen_pb is not chosen:
                    cand_lower = lower_and_emit(
                        chosen_pb,
                        program,
                        language_backend=active_backend,
                        unit_algebra=self.unit_algebra,
                        lattice=getattr(active_planner, "lattice", self.lattice),
                        allow_model_estimated_scalars=self.allow_model_estimated_scalars,
                    )
                    if cand_lower.ok:
                        chosen = chosen_pb
                        lower_res = cand_lower
                        if pb_warns:
                            warnings_acc.extend(pb_warns)
                            warnings_tup = tuple(dict.fromkeys(warnings_acc))
                if lower_res is None:
                    lower_res = lower_and_emit(
                        chosen,
                        program,
                        language_backend=active_backend,
                        unit_algebra=self.unit_algebra,
                        lattice=getattr(active_planner, "lattice", self.lattice),
                        allow_model_estimated_scalars=self.allow_model_estimated_scalars,
                    )
                need_ret_chk = (
                    eligible_elaboration_fallback
                    and bool(function_name)
                    and (expected_return_arity is not None or bool(expected_return_carriers))
                )
                if lower_res.ok and (candidate_verifier is not None or j1_witness_spec is not None or need_ret_chk):
                    ok_chk, msg_chk = _passes_candidate_checks(lower_res.code)
                    if not ok_chk:
                        witness_fail_msg = msg_chk
                        cegis_hit = _try_cegis_candidates(skip_deriv=chosen)
                        if cegis_hit is not None:
                            chosen, lower_res = cegis_hit
                            coercion_count = _count_coercions(chosen.steps)
                            witness_fail_msg = ""
            _add_ms("layer3_lower_ms", t_low0)
            if not lower_res.ok:
                if can_retry and lower_res.refusal_kind not in ("MISSING_EXTERNAL_ASSET", "UNDER_SPECIFIED"):
                    go_lw, stop_lw = j1_progress_guard.should_continue(
                        refusal_kind=lower_res.refusal_kind,
                        error_count=1,
                        diagnostics=[str(lower_res.error or "")],
                    )
                    if go_lw:
                        sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                        repair_feedback = (
                            f"Derivation lowering failed with {lower_res.refusal_kind}: {lower_res.error}\n"
                            f"Candidate signatures:\n{sig_hints}"
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_lw
                    _sync_budget()
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="binding",
                    refusal_kind=lower_res.refusal_kind,
                    error=lower_res.error,
                    warnings=warnings_tup,
                    program=program,
                    derivation=chosen,
                    derivation_candidates=deriv_res.candidates,
                    coercion_count=coercion_count,
                )
                break

            # C3: Prompt-Asset Conservation Gate — never certify CERTIFIED_SMC if a grounded asset was dropped
            if program.source_mode == "slm_compiled" and last_grounded_paths:
                def _find_dropped_assets(lr: Any) -> List[str]:
                    consumed_p = {str(p).strip() for p in (lr.input_assets or ())} | {
                        str(p).strip() for p in (lr.egress_paths or ())
                    }
                    code_txt = str(lr.code or "")
                    return [p for p in last_grounded_paths if p not in consumed_p and p not in code_txt]

                dropped_assets = _find_dropped_assets(lower_res)
                if dropped_assets and deriv_res.candidates:
                    for cand_d in list(deriv_res.candidates)[:12]:
                        if cand_d is chosen:
                            continue
                        alt_lr = lower_and_emit(
                            cand_d,
                            program,
                            language_backend=active_backend,
                            unit_algebra=self.unit_algebra,
                            lattice=getattr(active_planner, "lattice", self.lattice),
                            allow_model_estimated_scalars=self.allow_model_estimated_scalars,
                        )
                        if alt_lr.ok and not _find_dropped_assets(alt_lr) and _passes_candidate_checks(alt_lr.code)[0]:
                            chosen = cand_d
                            lower_res = alt_lr
                            coercion_count = _count_coercions(chosen.steps)
                            dropped_assets = []
                            break
                if dropped_assets:
                    if can_retry:
                        go_ast, stop_ast = j1_progress_guard.should_continue(
                            refusal_kind="MISSING_EXTERNAL_ASSET",
                            error_count=len(dropped_assets),
                            diagnostics=dropped_assets,
                        )
                        if go_ast:
                            sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                            repair_feedback = (
                                f"Prompt-grounded external asset(s) {dropped_assets} were never read or written by any "
                                f"operation. Emit an explicit file/asset I/O step consuming {dropped_assets} with a "
                                f"matching loaded operation.\nCandidate signatures:\n{sig_hints}"
                            )
                            continue
                        dyn_budget.cegis_stop_reason = stop_ast
                        _sync_budget()
                    if not ret_res.ood_terms:
                        j1_dropped_grounded_assets = True
                    j1_failure = PipelineRunResult(
                        ok=False,
                        stage_failed="lowering",
                        refusal_kind="MISSING_EXTERNAL_ASSET",
                        error=f"Prompt-grounded external asset(s) dropped from derivation: {', '.join(dropped_assets)}",
                        warnings=warnings_tup,
                        program=program,
                        derivation=chosen,
                        derivation_candidates=deriv_res.candidates,
                        coercion_count=coercion_count,
                    )
                    break

            if witness_fail_msg:
                if can_retry:
                    go_wf, stop_wf = j1_progress_guard.should_continue(
                        refusal_kind="WITNESS_FAILED",
                        error_count=1,
                        diagnostics=[witness_fail_msg],
                    )
                    if go_wf:
                        sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                        repair_feedback = (
                            f"Public smoke witness failed on generated derivation: {witness_fail_msg}\n"
                            f"Use pre-bound context variables directly and align operation choice with:\n{sig_hints}"
                        )
                        continue
                    dyn_budget.cegis_stop_reason = stop_wf
                    _sync_budget()
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="witness",
                    refusal_kind="WITNESS_FAILED",
                    error=f"Public witness check failed: {witness_fail_msg}",
                    warnings=warnings_tup,
                    program=program,
                    derivation=chosen,
                    derivation_candidates=deriv_res.candidates,
                    coercion_count=coercion_count,
                )
                break

            if (
                program.source_mode == "slm_compiled"
                and ((self.has_llm and self.generate_fn is not None) or self.entailment_verify_fn is not None)
                and bool(getattr(settings, "enable_semantic_entailment_gate", True))
            ):
                t_ent0 = time.perf_counter()
                leaf_steps_all = list(_iter_leaf_steps(chosen.steps))
                non_coercions_raw = [
                    st
                    for st in leaf_steps_all
                    if not st.is_coercion and not st.is_prerequisite
                ]
                seen_ent_mids: Set[str] = set()
                non_coercions: List[DerivationStep] = []
                for st_e in non_coercions_raw:
                    if st_e.morphism_id and st_e.morphism_id not in seen_ent_mids:
                        seen_ent_mids.add(st_e.morphism_id)
                        non_coercions.append(st_e)
                seen_full_ent_mids: Set[str] = set()
                entailment_steps: List[DerivationStep] = []
                for st_all in leaf_steps_all:
                    if st_all.morphism_id and st_all.morphism_id not in seen_full_ent_mids:
                        seen_full_ent_mids.add(st_all.morphism_id)
                        entailment_steps.append(st_all)
                if non_coercions:
                    step_scores = [
                        float(cm.score)
                        for st in non_coercions
                        for cm in (cands_by_term.get(st.intent_term_id) or ())
                        if cm.morphism_id == st.morphism_id
                    ]
                    min_step_sc = min(step_scores) if step_scores else 0.0
                    ent_has_rr = active_retriever is not None and (
                        getattr(active_retriever, "rerank_entailment_fn", None) is not None
                        or getattr(active_retriever, "rerank_fn", None) is not None
                        or getattr(active_retriever, "rerank_batch_fn", None) is not None
                    )
                    prompt_rr: Optional[List[float]] = None
                    if ent_has_rr:
                        ent_docs = [
                            build_morphism_document(st.morphism)
                            for st in non_coercions
                            if st.morphism is not None
                        ]
                        if ent_docs:
                            _ent_fn = getattr(active_retriever, "_run_reranker_entailment", None) or active_retriever._run_reranker_single
                            raw_rr = _ent_fn(prompt, ent_docs)
                            if raw_rr is not None and len(raw_rr) == len(ent_docs):
                                prompt_rr = [float(v) for v in raw_rr]
                    ent_term_map = {t.id: t for t in program.flatten_terms()}
                    _eff_alpha_ent = float(getattr(settings, "conformal_alpha", 0.05))
                    if hasattr(active_retriever, "effective_entailment_upper_threshold"):
                        tau_ent_upper = float(active_retriever.effective_entailment_upper_threshold())
                    else:
                        ent_upper = getattr(active_retriever, "_conformal_median", None)
                        if ent_upper is not None:
                            tau_ent_upper = float(ent_upper)
                        else:
                            _tau_base = float(
                                getattr(active_retriever, "effective_rerank_threshold", lambda: getattr(active_retriever, "ood_rerank_threshold", 0.5))()
                            )
                            tau_ent_upper = round(analytical_conformal_band(_tau_base, _eff_alpha_ent).tau_upper, 4)
                    if prompt_rr is not None:
                        if eligible_elaboration_fallback:
                            min_step_sc = min(min_step_sc, min(prompt_rr))
                        elif len(non_coercions) == 1:
                            if hasattr(active_retriever, "effective_rerank_threshold"):
                                tau_ent = float(active_retriever.effective_rerank_threshold())
                            else:
                                tau_ent_c = getattr(active_retriever, "_conformal_threshold", None)
                                tau_ent = float(
                                    tau_ent_c if tau_ent_c is not None else getattr(active_retriever, "ood_rerank_threshold", 0.5)
                                )
                            if hasattr(active_retriever, "effective_rerank_low_threshold"):
                                tau_low = float(active_retriever.effective_rerank_low_threshold())
                            else:
                                tau_low = round(analytical_conformal_band(tau_ent, _eff_alpha_ent).tau_low, 4)
                            max_prompt_rr = max(prompt_rr)
                            if max_prompt_rr < tau_low:
                                _add_ms("layer3_5_entailment_ms", t_ent0)
                                j1_failure = PipelineRunResult(
                                    ok=False,
                                    stage_failed="entailment",
                                    refusal_kind="OUT_OF_UNIVERSE",
                                    error=(
                                        f"Single operation '{non_coercions[0].morphism_id}' is not entailed by the request "
                                        f"(prompt entailment {max_prompt_rr:.3f} < conformal lower floor {tau_low:.2f})."
                                    ),
                                    warnings=warnings_tup,
                                    program=program,
                                    derivation=chosen,
                                    derivation_candidates=deriv_res.candidates,
                                    coercion_count=coercion_count,
                                )
                                break
                            if max_prompt_rr < tau_ent_upper:
                                min_step_sc = min(min_step_sc, max_prompt_rr)
                    if min_step_sc < tau_ent_upper:
                        ent_ok, ent_reason = self._verify_semantic_entailment(
                            prompt,
                            entailment_steps or non_coercions,
                            term_by_id=ent_term_map,
                        )
                        if not ent_ok:
                            if can_retry:
                                go_ent, stop_ent = j1_progress_guard.should_continue(
                                    refusal_kind="ENTAILMENT_MISMATCH",
                                    error_count=1,
                                    diagnostics=[str(ent_reason)],
                                )
                                if go_ent:
                                    matched_hint = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                                    repair_feedback = (
                                        "Semantic entailment verification rejected the incomplete or mismatched pipeline: "
                                        + str(ent_reason)
                                        + "\nDecompose EVERY explicitly requested action clause into its own kind='call' "
                                        "step using loaded operations (do not drop trailing/middle clauses, and do not "
                                        "invent operations absent from the universe)."
                                        + ("\nAvailable operations:\n" + matched_hint if matched_hint else "")
                                    )
                                    _add_ms("layer3_5_entailment_ms", t_ent0)
                                    continue
                                dyn_budget.cegis_stop_reason = stop_ent
                                _sync_budget()
                            _add_ms("layer3_5_entailment_ms", t_ent0)
                            is_multistep_in_universe = (
                                len(non_coercions) >= 2
                                and not ret_res.ood_terms
                                and not ret_res.missing_terms
                            )
                            if is_multistep_in_universe:
                                j1_entailment_incomplete = True
                            j1_failure = PipelineRunResult(
                                ok=False,
                                stage_failed="entailment",
                                refusal_kind="ENTAILMENT_MISMATCH" if (eligible_elaboration_fallback or is_multistep_in_universe) else "OUT_OF_UNIVERSE",
                                error=f"Operation failed semantic entailment verification: {ent_reason}",
                                warnings=warnings_tup,
                                program=program,
                                derivation=chosen,
                                derivation_candidates=deriv_res.candidates,
                                coercion_count=coercion_count,
                            )
                            break
                _add_ms("layer3_5_entailment_ms", t_ent0)

            break

        if j1_failure is not None:
            preservable_j1_refusals = {
                "UNAVAILABLE_DOMAIN",
                "MISSING_EXTERNAL_ASSET",
                "FORMAT_MISMATCH",
                "REFINEMENT_VIOLATION",
                "UNIT_MISMATCH",
                "UNCLOSED_RESOURCE",
                "UNBALANCED_LOOP_RESOURCES",
                "UNBALANCED_BRANCH_RESOURCES",
                "UNCLOSED_LAMBDA_RESOURCE",
                "LINEAR_CLOSURE_CAPTURE_VIOLATION",
                "EFFECT_ROW_VIOLATION",
            }
            can_escalate_closed_j2 = (
                not eligible_elaboration_fallback
                and self.enable_bidirectional_elaboration
                and self.has_llm
                and self.generate_fn is not None
                and (j1_entailment_incomplete or j1_planner_capacity_exhausted or j1_dropped_grounded_assets)
                and (
                    j1_failure.refusal_kind not in preservable_j1_refusals
                    or (j1_dropped_grounded_assets and j1_failure.refusal_kind == "MISSING_EXTERNAL_ASSET")
                )
            )
            if (
                eligible_elaboration_fallback
                and self.has_llm
                and self.generate_fn is not None
                and j1_failure.refusal_kind not in preservable_j1_refusals
            ):
                warnings_acc.append(
                    "Judgment 1 exhausted; invoking Judgment 2 bidirectional elaboration as final-resort fallback."
                )
                t_el0 = time.perf_counter()
                elab_fb = self._run_bidirectional_elaboration(
                    prompt,
                    execute=execute,
                    normalized_env=normalized_env,
                    init_ctx=init_ctx,
                    function_name=function_name,
                    function_params=function_params,
                    function_defaults=function_defaults,
                    target_var=target_var,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    is_function_body=is_function_body,
                    warnings_acc=warnings_acc,
                    allow_program_term_passthrough=True,
                    candidate_verifier=candidate_verifier,
                    public_spec=public_spec,
                    allow_external_open_world=allow_external_open_world,
                )
                if elab_fb is not None:
                    return _merge_elab_timings(elab_fb, t_el0)
            elif can_escalate_closed_j2:
                esc_reason = (
                    "entailment_incomplete"
                    if j1_entailment_incomplete
                    else ("planner_capacity_exhausted" if j1_planner_capacity_exhausted else "dropped_grounded_assets")
                )
                warnings_acc.append(
                    f"Monotonic escalation: Judgment 1 ({esc_reason}) -> closed-universe Judgment 2 (BOUNDARY_VERIFIED)."
                )
                t_el0 = time.perf_counter()
                elab_fb = self._run_bidirectional_elaboration(
                    prompt,
                    execute=execute,
                    normalized_env=normalized_env,
                    init_ctx=init_ctx,
                    function_name=function_name,
                    function_params=function_params,
                    function_defaults=function_defaults,
                    target_var=target_var,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    is_function_body=is_function_body,
                    warnings_acc=warnings_acc,
                    allow_program_term_passthrough=False,
                    candidate_verifier=candidate_verifier,
                    public_spec=public_spec,
                    allow_external_open_world=False,
                    allowed_modules_override=last_ret_allowed_modules,
                    input_assets=last_grounded_paths,
                    egress_paths=last_grounded_paths,
                    require_grounded_assets=last_grounded_paths,
                )
                if elab_fb is not None and elab_fb.ok:
                    return _merge_elab_timings(elab_fb, t_el0)
            return j1_failure

        # Layer 4/5: Declarative Runtime Setups, Explicit Input Assets & Optional Execution
        all_deriv_steps = list(_iter_all_steps(chosen.steps))
        has_universe_morphism = any(s.morphism is not None for s in all_deriv_steps)
        refs_initial_env = bool(normalized_env) and any(
            v in normalized_env
            for s in all_deriv_steps
            for v in (s.domain_wiring or {}).values()
        )
        if not has_universe_morphism and not refs_initial_env:
            return PipelineRunResult(
                ok=False,
                stage_failed="planner",
                refusal_kind="OUT_OF_UNIVERSE",
                error=(
                    "Derivation contains no certified universe morphism and references no pre-bound context variable "
                    "(ungrounded constant-only plan cannot be certified as CERTIFIED_SMC)."
                ),
                warnings=warnings_tup,
                program=program,
                derivation=chosen,
            )

        used_mods: List[str] = []
        used_setups: List[Dict[str, Any]] = []
        leaf_steps = list(_iter_leaf_steps(chosen.steps))
        for step in leaf_steps:
            s_mod = str(get_attr(step.morphism, "module_name", None) or "").strip().lower()
            if s_mod and s_mod not in used_mods and s_mod in self.module_runtime_setups:
                used_mods.append(s_mod)
                used_setups.append(self.module_runtime_setups[s_mod])

        input_assets = list(lower_res.input_assets)
        egress_paths = list(lower_res.egress_paths)
        if not input_assets and not egress_paths:
            input_assets = [
                str(val) for val in program.grounded_assets().values() if val is not None and str(val).strip()
            ]
        sb_res: Optional[Dict[str, Any]] = None
        if execute and self.sandbox_exec_fn is not None:
            t_sb0 = time.perf_counter()
            sb_res = self.sandbox_exec_fn(
                lower_res.code,
                runtime_setups=list(used_setups),
                input_assets=input_assets,
                egress_paths=egress_paths,
            )
            _add_ms("layer5_sandbox_ms", t_sb0)
            if not isinstance(sb_res, dict) or not sb_res.get("success", False):
                err_msg = (
                    str(sb_res.get("error") or sb_res.get("stderr") or "Sandbox execution failed")
                    if isinstance(sb_res, dict)
                    else "Sandbox execution returned invalid payload"
                )
                return PipelineRunResult(
                    ok=False,
                    stage_failed="sandbox",
                    refusal_kind="SANDBOX_ERROR",
                    error=err_msg,
                    warnings=warnings_tup,
                    program=program,
                    derivation=chosen,
                    derivation_candidates=deriv_res.candidates,
                    lowered_steps=lower_res.steps,
                    code=lower_res.code,
                    coercion_count=coercion_count,
                    runtime_setups=tuple(used_setups),
                    sandbox_result=sb_res if isinstance(sb_res, dict) else None,
                )

            if program.deliverable:
                sb_scope = sb_res.get("results") or {}
                planned_vars = {s.output_var for s in leaf_steps if s.output_var}
                if program.deliverable in planned_vars and program.deliverable in sb_scope and sb_scope[program.deliverable] is None:
                    return PipelineRunResult(
                        ok=False,
                        stage_failed="sandbox",
                        refusal_kind="DELIVERABLE_NONE",
                        error=f"Deliverable '{program.deliverable}' evaluated to None in sandbox execution.",
                        warnings=warnings_tup,
                        program=program,
                        derivation=chosen,
                        derivation_candidates=deriv_res.candidates,
                        lowered_steps=lower_res.steps,
                        code=lower_res.code,
                        coercion_count=coercion_count,
                        runtime_setups=tuple(used_setups),
                        sandbox_result=sb_res,
                    )

        return PipelineRunResult(
            ok=True,
            certificate_tier="CERTIFIED_SMC",
            warnings=warnings_tup,
            program=program,
            derivation=chosen,
            derivation_candidates=deriv_res.candidates,
            lowered_steps=lower_res.steps,
            code=lower_res.code,
            coercion_count=coercion_count,
            runtime_setups=tuple(used_setups),
            sandbox_result=sb_res,
        )


__all__ = ["PipelineRunResult", "StrataPipeline"]
