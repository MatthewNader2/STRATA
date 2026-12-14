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
from dataclasses import dataclass
import ast
import importlib
import inspect
import json
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from .bidirectional_elaborator import (
        BidirectionalElaborationResult,
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from .categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
    from .coercion_graph import (
        CarrierLattice,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        build_carrier_entry_prototypes,
    )
    from .config import settings
    from .derivation_lowerer import LoweredStep, lower_and_emit
    from .frontends import compile_prompt_to_term, parse_formal_term
    from .gevr_sandbox import GEVRSandbox
    from .intent_ir import IntentTerm, ProgramTerm
    from .language_backend import (
        get_active_language_backend,
        get_active_language_spec,
        get_language_backend,
        set_active_language_spec,
    )
    from .morphism_retriever import CandidateMatch, MorphismRetriever, build_morphism_document
    from .scheme_db import (
        SCHEME_MODULE_NAME,
        CompiledSchemeUniverse,
        ensure_schemes_compiled,
        load_compiled_schemes,
    )
    from .schema import (
        CORE_STDLIB_MODULES,
        TOP_CARRIERS,
        ModuleManifest,
        derive_value_class,
        get_attr,
        normalize_typestate,
    )
    from .type_system import UnitAlgebra, parse_carrier
    from .utils import extract_json_object
except (ImportError, ValueError):
    from bidirectional_elaborator import (
        BidirectionalElaborationResult,
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
    from coercion_graph import (
        CarrierLattice,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        build_carrier_entry_prototypes,
    )
    from config import settings
    from derivation_lowerer import LoweredStep, lower_and_emit
    from frontends import compile_prompt_to_term, parse_formal_term
    from gevr_sandbox import GEVRSandbox
    from intent_ir import IntentTerm, ProgramTerm
    from language_backend import (
        get_active_language_backend,
        get_active_language_spec,
        get_language_backend,
        set_active_language_spec,
    )
    from morphism_retriever import CandidateMatch, MorphismRetriever, build_morphism_document
    from scheme_db import (
        SCHEME_MODULE_NAME,
        CompiledSchemeUniverse,
        ensure_schemes_compiled,
        load_compiled_schemes,
    )
    from schema import (
        CORE_STDLIB_MODULES,
        TOP_CARRIERS,
        ModuleManifest,
        derive_value_class,
        get_attr,
        normalize_typestate,
    )
    from type_system import UnitAlgebra, parse_carrier
    from utils import extract_json_object


@dataclass(frozen=True)
class PipelineRunResult:
    ok: bool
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


def _extract_dep_roots_plain(deps: Iterable[Any]) -> Set[str]:
    """Extract lowercased top-level module roots from dependency import specs."""
    roots: Set[str] = set()
    for raw_dep in deps or ():
        s = str(raw_dep or "").strip()
        if not s:
            continue
        parts = s.split()
        if parts[0] == "from" and len(parts) >= 2:
            mod_root = parts[1].split(".", 1)[0].strip().lower()
            if mod_root:
                roots.add(mod_root)
        elif parts[0] == "import":
            rest = s[len("import"):].strip()
            for item in rest.split(","):
                tok = item.strip().split()[0] if item.strip() else ""
                mod_root = tok.split(".", 1)[0].strip().lower()
                if mod_root:
                    roots.add(mod_root)
        else:
            mod_root = parts[0].split(".", 1)[0].strip().lower()
            if mod_root:
                roots.add(mod_root)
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
) -> bool:
    """Permit one repair turn on UNDER_SPECIFIED only when missing slot is computable or estimation is enabled."""
    if allow_estimated:
        return True
    if _count_prompt_numeric_tokens(prompt) < 2:
        return False
    msg = str(reason or "")
    numeric_carriers = {"int", "integer", "float", "number", "scalar"}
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
                        if car in numeric_carriers:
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

def _split_alnum_words(text: str, *, preserve_case: bool = False) -> List[str]:
    words: List[str] = []
    cur: List[str] = []
    src = str(text or "") if preserve_case else str(text or "").lower()
    for ch in src:
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                words.append("".join(cur))
                cur.clear()
    if cur:
        words.append("".join(cur))
    return words


def _proper_noun_lowercase_tokens(text: str) -> Set[str]:
    """Identify tokens that appear exclusively title/upper-cased mid-sentence (never lowercase)."""
    src = str(text or "")
    mid_upper: Set[str] = set()
    lower_seen: Set[str] = set()
    i = 0
    n = len(src)
    at_sentence_start = True
    while i < n:
        ch = src[i]
        if ch.isalnum():
            start = i
            while i < n and src[i].isalnum():
                i += 1
            tok = src[start:i]
            tok_l = tok.lower()
            if tok[0].islower():
                lower_seen.add(tok_l)
            elif tok[0].isupper() and not at_sentence_start:
                mid_upper.add(tok_l)
            at_sentence_start = False
        else:
            if ch in ".!?\n":
                at_sentence_start = True
            elif not ch.isspace():
                at_sentence_start = False
            i += 1
    return mid_upper - lower_seen


def _find_minimal_pair_modifier_contrasts(
    prompt: str,
    non_coercion_steps: Sequence[DerivationStep],
    *,
    term_by_id: Optional[Dict[str, IntentTerm]] = None,
) -> List[Tuple[str, str]]:
    """
    Identify domain-neutral minimal-pair modifier contrasts `(prompt_phrase, morph_phrase)`
    sharing the same head word `h` (e.g. `external rate` vs `internal rate`) when modifiers
    are distinct and mutually absent across prompt and morphism tokens.
    """
    p_toks = _split_alnum_words(prompt)
    p_set = set(p_toks)
    proper_nouns = _proper_noun_lowercase_tokens(prompt)
    p_bigrams: Dict[str, Set[str]] = {}
    for i in range(len(p_toks) - 1):
        w, h = p_toks[i], p_toks[i + 1]
        if (
            len(w) >= 4
            and len(h) >= 4
            and not any(ch.isdigit() for ch in w)
            and w not in proper_nouns
            and h not in proper_nouns
        ):
            p_bigrams.setdefault(h, set()).add(w)
    if not p_bigrams:
        return []

    contrasts: List[Tuple[str, str]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for st in non_coercion_steps:
        morph = st.morphism
        if morph is None:
            continue
        doc = str(get_attr(morph, "docstring", None) or "")
        m_toks = _split_alnum_words(f"{st.morphism_id} {doc}")
        m_set = set(m_toks)
        raw_dom = get_attr(morph, "domain", {}) or {}
        if isinstance(raw_dom, dict):
            extra_parts: List[str] = []
            for sk, sv in raw_dom.items():
                extra_parts.append(str(sk))
                s_desc = str(get_attr(sv, "description", None) or "")
                if s_desc:
                    extra_parts.append(s_desc)
                for ev in (get_attr(sv, "enum_values", None) or ()):
                    extra_parts.append(str(ev))
            m_set.update(_split_alnum_words(" ".join(extra_parts)))
        if st.prereq_params:
            m_set.update(_split_alnum_words(" ".join(f"{k} {v}" for k, v in st.prereq_params.items())))
        if term_by_id is not None and st.intent_term_id:
            t_obj = term_by_id.get(st.intent_term_id)
            if t_obj is not None and t_obj.params:
                m_set.update(
                    _split_alnum_words(
                        " ".join(f"{pk} {getattr(pv, 'value', pv)}" for pk, pv in t_obj.params.items())
                    )
                )
        for i in range(len(m_toks) - 1):
            wm, h = m_toks[i], m_toks[i + 1]
            if len(wm) < 4 or h not in p_bigrams:
                continue
            for wq in sorted(p_bigrams[h]):
                if wq == wm:
                    continue
                if wq[:4] == wm[:4] or wq.startswith(wm) or wm.startswith(wq):
                    continue
                if wq in m_set or wm in p_set:
                    continue
                pair = (f"{wq} {h}", f"{wm} {h}")
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    contrasts.append(pair)
    return contrasts


def _extract_public_smoke_witness(
    prompt: str,
    function_name: Optional[str],
    function_params: Sequence[str],
    target_var: Optional[str],
    *,
    function_defaults: Optional[Dict[str, Any]] = None,
    is_function_body: bool = False,
) -> Optional[Tuple[str, str]]:
    """
    Extract formal `(setup_prefix, witness_assertions)` exclusively from explicit
    doctest blocks (`>>> call(...)`) or 0-arg callable contracts when `function_name`
    is provided. Never scrapes prose descriptions or guesses unstated postconditions.
    """
    del target_var, is_function_body
    fn = str(function_name or "").strip()
    if not fn or not fn.isidentifier():
        return None
    fn_defs = dict(function_defaults or {})
    lines = str(prompt or "").splitlines()
    assertions: List[str] = [f"assert callable({fn})"]
    found_doctest = False
    for idx, ln in enumerate(lines[:-1]):
        s = ln.strip()
        if not s.startswith(">>> "):
            continue
        expr_s = s[4:].strip()
        if not expr_s or fn not in expr_s:
            continue
        try:
            expr_tree = ast.parse(expr_s, mode="eval")
        except SyntaxError:
            continue
        unsafe_expr = False
        for nd in ast.walk(expr_tree):
            if isinstance(nd, ast.Attribute) and str(nd.attr or "").startswith("__"):
                unsafe_expr = True
                break
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in {
                "open",
                "eval",
                "exec",
                "__import__",
                "compile",
            }:
                unsafe_expr = True
                break
        if unsafe_expr:
            continue
        nxt = lines[idx + 1].strip()
        if not nxt or nxt.startswith((">>>", "...", "Traceback")) or "..." in nxt:
            continue
        try:
            exp_val = ast.literal_eval(nxt)
        except Exception:
            continue
        if isinstance(exp_val, (int, float, bool, str, tuple, list, dict, type(None))):
            assertions.append(
                f"_w_out = ({expr_s})\nassert _w_out == {exp_val!r}, f'Witness mismatch: {{_w_out!r}}'"
            )
            found_doctest = True
            break
    if not found_doctest and function_params and len(fn_defs) == len(list(function_params)):
        assertions.append(f"_w_ret = {fn}()\nassert _w_ret is not None, 'Function returned None'")
    return "", "\n".join(assertions)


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

    if getattr(retriever, "rerank_fn", None) is None and getattr(retriever, "rerank_batch_fn", None) is None:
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
    raw_scores = retriever._run_reranker_single(program.raw_prompt, docs)
    if raw_scores is None or len(raw_scores) != len(scored_terms):
        return program, cands_by_term, h0_thresholds, warns

    tau_conf = getattr(retriever, "_conformal_threshold", None)
    tau_h0 = float(tau_conf if tau_conf is not None else getattr(retriever, "ood_rerank_threshold", 0.55))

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
            refs.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(t.condition)))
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

    def _content_stems(text: str) -> Set[str]:
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or ""))
        out: Set[str] = set()
        for tok in re.findall(r"[A-Za-z0-9]+", spaced.lower()):
            for suf in ("ing", "ed", "es", "s"):
                if tok.endswith(suf) and len(tok) - len(suf) >= 4:
                    tok = tok[: -len(suf)]
                    break
            if len(tok) >= 4:
                out.add(tok)
        return out

    prompt_stems = _content_stems(program.raw_prompt)

    pruned_ids: Set[str] = set()
    pruned_outputs: Set[str] = set()
    for idx, t in enumerate(program.terms):
        if t.id not in score_by_id:
            continue
        sc = score_by_id[t.id]
        if sc >= tau_h0 or sc > (max_score - 0.15):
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
        if _content_stems(t.intent) & prompt_stems:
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
        choice_scorer_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        choice_scorer_weight: Optional[float] = None,
        path_completer_fn: Optional[Callable[[str, str, str], List[str]]] = None,
        schema_bind_fn: Optional[Callable[..., Any]] = None,
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        module_runtime_setups: Optional[Dict[str, Dict[str, Any]]] = None,
        module_imports: Optional[Dict[str, List[str]]] = None,
        module_aliases: Optional[Dict[str, List[str]]] = None,
        core_modules: Optional[Iterable[str]] = None,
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
        self.max_repair_turns = max(
            0,
            int(settings.max_repair_turns if max_repair_turns is None else max_repair_turns),
        )
        self.enable_bidirectional_elaboration = (
            bool(settings.enable_bidirectional_elaboration)
            if enable_bidirectional_elaboration is None
            else bool(enable_bidirectional_elaboration)
        )
        self.max_elaboration_repairs = max(
            0,
            int(settings.max_elaboration_repairs if max_elaboration_repairs is None else max_elaboration_repairs),
        )
        self.allow_model_estimated_scalars = allow_model_estimated_scalars
        self._universe_sig_index: Optional[UniverseSignatureIndex] = None
        self._elaborator: Optional[BidirectionalElaborator] = None
        self.generate_fn = generate_fn
        self.schema_bind_fn = schema_bind_fn
        self.sandbox_exec_fn = sandbox_exec_fn
        self._witness_sandbox: Optional[GEVRSandbox] = None
        self.language_spec = language_spec
        self.language_backend = get_language_backend(language_spec) if language_spec is not None else None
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
            precomputed_bm25=precomputed_bm25,
            module_hint_bonus=settings.retrieval_module_hint_bonus,
            lattice=lattice,
        )
        self.planner = CategoricalPlanner(
            self.coercion_graph,
            lattice,
            choice_scorer_fn=choice_scorer_fn,
            choice_scorer_weight=choice_scorer_weight,
            path_completer_fn=path_completer_fn,
            max_coercion_hops=max_coercion_hops,
            prerequisite_graph=self.prerequisite_graph,
            enable_prerequisite_planning=enable_prerequisite_planning,
            max_prerequisite_hops=max_prerequisite_hops,
            unit_algebra=self.unit_algebra,
            allow_model_estimated_scalars=allow_model_estimated_scalars,
            carrier_prototypes=self._carrier_prototypes,
            morphisms=self.morphisms,
            hole_generate_fn=generate_fn,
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
            for raw_dep in (get_attr(m, "dependencies", ()) or ()):
                ds = str(raw_dep or "").strip()
                if not ds:
                    continue
                parts = ds.split()
                if parts[0] == "from" and len(parts) >= 2 and "." in parts[1]:
                    segs = [s.strip().lower() for s in parts[1].split(".") if s.strip()]
                    if len(segs) >= 2 and segs[0] in mod_refs and segs[1].isidentifier():
                        sub_to_mods.setdefault(segs[1], set()).add(mod)
                elif parts[0] == "import":
                    rest = ds[len("import") :].strip()
                    for item in rest.split(","):
                        seg_parts = item.strip().split()
                        if seg_parts and "." in seg_parts[0]:
                            segs = [s.strip().lower() for s in seg_parts[0].split(".") if s.strip()]
                            if len(segs) >= 2 and segs[0] in mod_refs and segs[1].isidentifier():
                                sub_to_mods.setdefault(segs[1], set()).add(mod)
                        if " as " in item.lower():
                            as_name = item.lower().split(" as ", 1)[-1].strip().split()[0]
                            if as_name.isidentifier():
                                mod_refs.add(as_name)
                elif " as " in ds.lower():
                    as_name = ds.lower().split(" as ", 1)[-1].strip().split()[0]
                    if as_name.isidentifier():
                        mod_refs.add(as_name)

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
            for root in _extract_dep_roots_plain(deps):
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
        for mod_name in ("src.gnn.strata_adapter", "gnn.strata_adapter"):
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

        aug_planner = CategoricalPlanner(
            aug_coercion_graph,
            aug_lattice,
            choice_scorer_fn=self._choice_scorer_fn,
            choice_scorer_weight=self._choice_scorer_weight,
            path_completer_fn=self._path_completer_fn,
            max_coercion_hops=self._max_coercion_hops,
            prerequisite_graph=self.prerequisite_graph,
            enable_prerequisite_planning=self._enable_prerequisite_planning,
            max_prerequisite_hops=self._max_prerequisite_hops,
            unit_algebra=self.unit_algebra,
            allow_model_estimated_scalars=self.allow_model_estimated_scalars,
            carrier_prototypes=self._carrier_prototypes,
            morphisms=aug_morphs,
            hole_generate_fn=self.generate_fn,
        )
        self._scheme_view_cache[cache_key] = (aug_retriever, aug_planner)
        while len(self._scheme_view_cache) > 32:
            self._scheme_view_cache.popitem(last=False)
        return aug_retriever, aug_planner, True

    def _run_public_witness(
        self,
        candidate_code: str,
        witness_spec: Tuple[str, str],
    ) -> Tuple[bool, str]:
        """Execute a public witness strictly through `sandbox_exec_fn` or `GEVRSandbox`."""
        setup_prefix, witness_assertions = witness_spec
        parts = [p for p in (setup_prefix, candidate_code, witness_assertions) if p and p.strip()]
        full_src = "\n\n".join(parts) + "\n"
        exec_fn = self.sandbox_exec_fn
        if exec_fn is None:
            if self._witness_sandbox is None:
                self._witness_sandbox = GEVRSandbox(default_timeout=4.0)
            exec_fn = self._witness_sandbox.execute
        try:
            if exec_fn is self.sandbox_exec_fn:
                w_res = exec_fn(
                    full_src,
                    runtime_setups=[],
                    input_assets=[],
                    egress_paths=[],
                )
            else:
                w_res = exec_fn(
                    full_src,
                    timeout=4.0,
                    input_assets=[],
                    egress_paths=[],
                )
        except Exception as exc:
            return False, f"Public witness execution raised error: {exc}"
        if isinstance(w_res, dict) and w_res.get("success", False):
            return True, ""
        err_m = (
            str(w_res.get("error") or w_res.get("stderr") or "Public witness execution failed")
            if isinstance(w_res, dict)
            else "Public witness execution returned invalid payload"
        )
        return False, err_m[:320]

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
        lang_spec: Any = kwargs.pop("language_spec", None)
        core_lang_spec: Any = None
        fallback_lang_spec: Any = None

        def _add_type_parent(child: str, parent: str, mod_l: str) -> None:
            child_l = str(child or "").strip().lower()
            parent_l = str(parent or "").strip().lower()
            if not child_l or not parent_l:
                return
            type_parents.setdefault(child_l, set()).add(parent_l)
            if "::" not in child_l and mod_l:
                type_parents.setdefault(f"{mod_l}::{child_l}", set()).add(parent_l)

        for raw_mod in modules:
            manifest = raw_mod if isinstance(raw_mod, ModuleManifest) else ModuleManifest(**raw_mod)
            mod = str(manifest.module or "").strip().lower()
            if mod:
                imports_map[mod] = [str(i).strip().lower() for i in (manifest.imports or ()) if str(i).strip()]
                aliases_map[mod] = [str(a).strip().lower() for a in (manifest.aliases or ()) if str(a).strip()]
                if manifest.is_core:
                    core_set.add(mod)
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
                            and kind_raw not in (
                                "", "any", "object", "top", "bottom", "void",
                                "composite", "primitive", "value", "generic",
                                "meta", "handle", "visual", "modality",
                            )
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
        )
        if kwargs.get("choice_scorer_fn") is None:
            auto_scorer = cls._maybe_build_default_choice_scorer(
                morphisms=all_morphisms,
                lattice=lattice,
                existing_scorer=None,
            )
            if auto_scorer is not None:
                kwargs["choice_scorer_fn"] = auto_scorer
                kwargs.setdefault("choice_scorer_weight", float(getattr(settings, "gnn_scorer_weight", 0.35)))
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
        )
        if kwargs.get("choice_scorer_fn") is None:
            auto_scorer = cls._maybe_build_default_choice_scorer(
                compiled=compiled,
                existing_scorer=None,
            )
            if auto_scorer is not None:
                kwargs["choice_scorer_fn"] = auto_scorer
                kwargs.setdefault("choice_scorer_weight", float(getattr(settings, "gnn_scorer_weight", 0.35)))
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

    def _ensure_elaborator(self) -> BidirectionalElaborator:
        if self._universe_sig_index is None:
            core_stdlib = (
                self.language_backend.core_stdlib_modules()
                if self.language_backend is not None and self.language_backend.core_stdlib_modules()
                else None
            )
            self._universe_sig_index = UniverseSignatureIndex.build(
                self.morphisms,
                self.loaded_modules,
                module_aliases=self._declared_module_aliases,
                carrier_prototypes=self._carrier_prototypes,
                core_stdlib_modules=core_stdlib,
            )
        if self._elaborator is None:
            self._elaborator = BidirectionalElaborator(
                self._universe_sig_index,
                self.coercion_graph,
                self.lattice,
                unit_algebra=self.unit_algebra,
                retriever=self.retriever,
                hole_solver_fn=self._solve_typed_hole,
            )
        return self._elaborator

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
                cands_by_term["h1"] = [
                    CandidateMatch(
                        morphism=m,
                        morphism_id=str(get_attr(m, "morphism_id", None) or ""),
                        module=str(get_attr(m, "module_name", None) or ""),
                        score=max(0.50, 0.90 - 0.03 * i),
                        dense_score=max(0.50, 0.90 - 0.03 * i),
                        bm25_score=max(0.10, 1.0 - 0.05 * i),
                        match_mode="bm25",
                        rerank_score=max(0.50, 0.90 - 0.03 * i),
                    )
                    for i, m in enumerate(sugg)
                ]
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
        modifier_contrasts: Sequence[Tuple[str, str]] = (),
        term_by_id: Optional[Dict[str, IntentTerm]] = None,
    ) -> Tuple[bool, str]:
        """Binary GBNF entailment check catching antonym or scope mismatches on borderline derivations."""
        if not self.has_llm or self.generate_fn is None or not non_coercion_steps:
            return True, ""
        op_lines: List[str] = []
        for st in list(non_coercion_steps)[:4]:
            morph = st.morphism
            doc = " ".join(str(get_attr(morph, "docstring", None) or "").split())[:160]
            raw_dom = get_attr(morph, "domain", {}) or {}
            bound_parts: List[str] = []
            t_obj = term_by_id.get(st.intent_term_id) if (term_by_id is not None and st.intent_term_id) else None
            t_pmap = dict(t_obj.params) if (t_obj is not None and t_obj.params) else {}
            if isinstance(raw_dom, dict):
                for sk in list(raw_dom.keys())[:6]:
                    sk_s = str(sk)
                    if sk_s in t_pmap and getattr(t_pmap[sk_s], "value", None) is not None:
                        bound_parts.append(f"{sk_s}={getattr(t_pmap[sk_s], 'value', None)!r}")
                    elif sk_s in st.prereq_params and st.prereq_params[sk_s] is not None:
                        bound_parts.append(f"{sk_s}={st.prereq_params[sk_s]!r}")
                    else:
                        bound_parts.append(sk_s)
            op_lines.append(f"- {st.morphism_id}({', '.join(bound_parts)}): {doc}")
        contrast_block = ""
        if modifier_contrasts:
            c_lines = [
                f"- User specifies '{p_phr}' while candidate specifies '{m_phr}'."
                for p_phr, m_phr in list(modifier_contrasts)[:3]
            ]
            contrast_block = (
                "\nCRITICAL CONTRAST CHECK:\n"
                + "\n".join(c_lines)
                + "\nA more specific filter/modifier passed as a bound parameter satisfies a general operation "
                "(do NOT reject merely because a specific value like a year or subtype fills a generic slot like 'given season' or 'type'). "
                "Set entailed=false ONLY if these represent incompatible or opposite actions/quantities.\n"
            )
        user_msg = (
            f"User request: {prompt.strip()}\n\n"
            f"Candidate operation(s):\n" + "\n".join(op_lines) + "\n"
            + contrast_block
            + "\nDoes this operation match the EXACT requested quantity, direction/polarity, and deliverable "
            "(not an opposite/related term or different kind of output)? Return {\"entailed\": true/false, \"mismatch_reason\": \"...\"}."
        )
        sys_msg = (
            "You verify strict semantic entailment between a user request and candidate API operations. "
            "Respond ONLY with JSON matching the schema."
        )
        try:
            raw_out = self.generate_fn(user_msg, _ENTAILMENT_JSON_SCHEMA, sys_msg)
        except Exception:
            return True, ""
        parsed = extract_json_object(str(raw_out or ""))
        if isinstance(parsed, dict) and parsed.get("entailed") is False:
            reason = str(parsed.get("mismatch_reason") or "").strip()
            if reason:
                return False, reason
        return True, ""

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
    ) -> Optional[PipelineRunResult]:
        """
        Execute Judgment 2 (`lambda_STRATA` bidirectional typed elaboration):
        present retrieved Universe API Card -> SLM candidate -> AST verification, coercion
        elaboration, typed hole splicing, and counterexample-guided repair loop.
        """
        assert self.generate_fn is not None
        elaborator = self._ensure_elaborator()
        assert self._universe_sig_index is not None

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
        scoped_modules: Optional[Set[str]] = (
            (non_core_inferred | set(self.core_modules)) if non_core_inferred else None
        )

        card_morphs = self.retriever.pre_retrieve_morphisms(
            prompt, top_m=12, allowed_modules=scoped_modules
        )
        extra_morphs: List[Any] = []
        fn_params_list = [str(p).strip() for p in function_params if str(p).strip()]
        fn_defs_map = dict(function_defaults or {})
        ctx_items = [f"{k}: {v}" for k, v in sorted(init_ctx.items())]

        goal_lines: List[str] = []
        if function_name:
            sig_parts: List[str] = []
            for fp in fn_params_list:
                if fp in fn_defs_map:
                    sig_parts.append(f"{fp}={fn_defs_map[fp]!r}")
                else:
                    sig_parts.append(fp)
            goal_lines.append(f"Goal function signature: def {function_name}({', '.join(sig_parts)}):")
            if expected_return_carriers:
                ret_desc = (
                    f"tuple of ({', '.join(expected_return_carriers)})"
                    if len(expected_return_carriers) >= 2
                    else str(expected_return_carriers[0])
                )
                goal_lines.append(
                    f"Expected return contract: {ret_desc} (do NOT add unimported carrier names as inline annotations on the def header)."
                )
            elif expected_return_arity and expected_return_arity <= -2:
                goal_lines.append(
                    f"Expected return contract: tuple of >= {abs(expected_return_arity)} items (do NOT add unimported type annotations to the def header)."
                )
            elif expected_return_arity and expected_return_arity >= 2:
                goal_lines.append(
                    f"Expected return contract: {expected_return_arity}-tuple (do NOT add unimported type annotations to the def header)."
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
        max_attempts = max(1, self.max_elaboration_repairs + 1)
        best_of_k = max(1, int(getattr(settings, "elaboration_best_of_k", 1) or 1))
        if candidate_verifier is not None:
            witness_spec: Optional[Tuple[str, str]] = None
        elif public_spec is not None:
            witness_spec = public_spec
        elif bool(getattr(settings, "enable_witness_cegis", True)):
            witness_spec = _extract_public_smoke_witness(
                prompt,
                function_name,
                fn_params_list,
                target_var,
                function_defaults=fn_defs_map,
                is_function_body=is_function_body,
            )
        else:
            witness_spec = None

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
            api_card = self._universe_sig_index.format_api_card(merged_card_morphs[:14])
            sys_prompt = (
                "You synthesize verified executable code inside STRATA's closed module universe.\n"
                f"Loaded modules: {loaded_str}\n"
                + ("\n".join(goal_lines) + "\n" if goal_lines else "")
                + (f"\nUniverse API Specification Card (prefer these exact verified signatures):\n{api_card}\n" if api_card else "")
                + "\nRules:\n"
                + "1. Emit ONLY a single ```python ... ``` code block containing valid, complete executable Python.\n"
                + "2. Import ONLY loaded modules or core language utilities; NEVER invent non-existent APIs.\n"
                + "3. Operate directly on every pre-bound variable and function parameter without overwriting them with example values; avoid chaining void/None commands into value arguments.\n"
                + "4. Never import a synthetic `strata_hole` module; if an operation cannot be expressed via loaded APIs, leave a typed placeholder call `var = strata_hole(intent_description, input_var)` with a concise real description.\n"
                + "5. Never call `locals()`, `globals()`, `eval()`, or `exec()`, and keep all `import` statements at top level outside functions."
            )
            user_msg = str(prompt or "").strip()
            if repair_feedback:
                user_msg = (
                    f"{user_msg}\n\n"
                    f"[Formal Bidirectional Verification Diagnostic — fix ALL reported issues]\n"
                    f"{repair_feedback}"
                )

            sample_budget = best_of_k if (attempt_idx == 0 and best_of_k > 1) else 1
            elab = None
            witness_err: Optional[str] = None
            for _sample_idx in range(sample_budget):
                try:
                    raw_out = self.generate_fn(user_msg, None, sys_prompt)
                except Exception as gen_exc:
                    if elab is not None or last_valid_elab is not None:
                        break
                    return PipelineRunResult(
                        ok=False,
                        stage_failed="elaboration",
                        refusal_kind="SLM_COMPILE_ERROR",
                        error=f"SLM generation failed: {gen_exc}",
                        warnings=tuple(dict.fromkeys(warnings_acc)),
                    )

                if allow_program_term_passthrough and attempt_idx == 0 and _sample_idx == 0:
                    stripped_out = extract_python_code_block(raw_out).strip()
                    if stripped_out.startswith("{"):
                        try:
                            parsed_pt = json.loads(stripped_out)
                            if isinstance(parsed_pt, dict) and isinstance(parsed_pt.get("terms"), list):
                                return None
                        except Exception:
                            pass

                cand_elab = elaborator.elaborate_and_verify(
                    raw_out,
                    initial_env=normalized_env,
                    function_name=function_name,
                    function_params=fn_params_list,
                    function_defaults=fn_defs_map,
                    target_var=target_var,
                    expected_return_arity=expected_return_arity,
                    expected_return_carriers=expected_return_carriers,
                    is_function_body=is_function_body,
                )
                has_clobber_diag = cand_elab.refusal_kind == "INPUT_VAR_CLOBBERED" or any(
                    "Overwrites pre-bound input variable" in d for d in cand_elab.diagnostics
                )
                if not cand_elab.ok and has_clobber_diag:
                    stripped_elab = elaborator.elaborate_and_verify(
                        raw_out,
                        initial_env=normalized_env,
                        function_name=function_name,
                        function_params=fn_params_list,
                        function_defaults=fn_defs_map,
                        target_var=target_var,
                        expected_return_arity=expected_return_arity,
                        expected_return_carriers=expected_return_carriers,
                        is_function_body=is_function_body,
                        strip_pure_fixture_clobbers=True,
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
                    try:
                        compile(cand_elab.code, "<strata_elaborated>", "exec")
                    except SyntaxError as c_se:
                        compile_err = f"Compiled code syntax error at line {c_se.lineno}: {c_se.msg}"
                    if compile_err is None and candidate_verifier is not None:
                        try:
                            if not bool(candidate_verifier(cand_elab.code)):
                                compile_err = "Candidate failed verifier check."
                        except Exception as cv_exc:
                            compile_err = f"Candidate verifier raised error: {cv_exc}"
                    if compile_err is not None:
                        cand_elab = BidirectionalElaborationResult(
                            ok=False,
                            code="",
                            refusal_kind="SYNTAX_ERROR" if "syntax error" in compile_err.lower() else "VERIFIER_FAILED",
                            diagnostics=[compile_err],
                            holes_filled=cand_elab.holes_filled,
                            coercions_inserted=cand_elab.coercions_inserted,
                            imports_elaborated=cand_elab.imports_elaborated,
                        )

                elab = cand_elab
                if cand_elab.ok:
                    if witness_spec is not None:
                        w_ok, w_err_msg = self._run_public_witness(cand_elab.code, witness_spec)
                        if not w_ok:
                            witness_err = w_err_msg
                            continue
                    last_valid_elab = cand_elab
                    witness_err = None
                    break

            assert elab is not None
            last_elab = elab
            if elab.ok and witness_err is None:
                last_code = elab.code
                break
            if elab.ok and witness_err is not None:
                repair_feedback = f"- Dependent witness runtime check failed: {witness_err[:320]}"
                if attempt_idx == max_attempts - 1:
                    last_elab = BidirectionalElaborationResult(
                        ok=False,
                        code="",
                        refusal_kind="WITNESS_FAILED",
                        diagnostics=[f"Dependent witness runtime check failed: {witness_err[:320]}"],
                        holes_filled=elab.holes_filled,
                        coercions_inserted=elab.coercions_inserted,
                        imports_elaborated=elab.imports_elaborated,
                    )
                continue

            for sm in elab.suggested_morphisms:
                if sm not in extra_morphs:
                    extra_morphs.append(sm)
            sugg_block = self._universe_sig_index.format_api_card(elab.suggested_morphisms[:6])
            repair_feedback = "\n".join(f"- {d}" for d in elab.diagnostics[:6])
            if sugg_block:
                repair_feedback += f"\nValid universe alternatives:\n{sugg_block}"
            if elab.refusal_kind == "SECURITY_VIOLATION":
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
        if execute and self.sandbox_exec_fn is not None:
            sb_res = self.sandbox_exec_fn(last_code, runtime_setups=[], input_assets=[], egress_paths=[])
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
                )

        return PipelineRunResult(
            ok=True,
            warnings=warnings_tup,
            code=last_code,
            coercion_count=last_elab.coercions_inserted,
            sandbox_result=sb_res,
        )

    def run(
        self,
        prompt: str,
        *,
        execute: bool = False,
        top_k: int = 8,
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
    ) -> PipelineRunResult:
        if self.language_spec is None:
            return self._execute_run(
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
            )
        prev_spec = get_active_language_spec()
        set_active_language_spec(self.language_spec)
        try:
            return self._execute_run(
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
            )
        finally:
            set_active_language_spec(prev_spec)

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
        top_k: int = 8,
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
    ) -> PipelineRunResult:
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
                        rank=proto.rank,
                        dtype=proto.dtype,
                        rank_polymorphic=proto.rank_polymorphic,
                    )
                else:
                    eff_b = active_backend or get_active_language_backend()
                    scalar_rank = (
                        0
                        if (
                            self.lattice is not None
                            and getattr(self.lattice, "type_parents", None)
                            and c_head.lower() not in TOP_CARRIERS
                            and self.lattice.is_subtype(eff_b.canonical_type_head(c_head, self.lattice), "scalar")
                        )
                        else None
                    )
                    normalized_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        rank=scalar_rank,
                        rank_polymorphic=(c_s.lower() == "any"),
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
                    rank_polymorphic=(def_c == "any"),
                    is_type_var=False,
                )
                init_ctx[fp_s] = def_c
            else:
                normalized_env[fp_s] = ObjectSignature(carrier="any", rank_polymorphic=True, is_type_var=True)
                init_ctx[fp_s] = "any"

        # Layer 0: Unified Judgment-1-Primary Dispatch over universe + Algebraic Schemes DB,
        # demoting Judgment 2 (`_run_bidirectional_elaboration`) strictly to final-resort fallback
        # (preserving direct entry when `synthesis_mode="elaboration"` or `prefer_judgment1_over_elaboration=False`).
        non_core_count = sum(
            1
            for m in self.morphisms
            if str(get_attr(m, "module_name", None) or "").strip().lower() not in self.core_modules
        )
        warnings_acc: List[str] = list(self.import_warnings)
        s_mode_l = str(synthesis_mode or "auto").strip().lower()
        is_open_context_task = (
            s_mode_l in ("auto", "judgment1_only")
            and not return_vars
            and (bool(normalized_env) or bool(function_name) or bool(target_var))
            and not parse_formal_term(prompt).ok
        )
        eligible_elaboration_fallback = (
            s_mode_l == "auto"
            and is_open_context_task
            and self.enable_bidirectional_elaboration
        )
        prefer_j1 = bool(getattr(settings, "prefer_judgment1_over_elaboration", True))
        want_direct_elaboration = (s_mode_l == "elaboration") or (eligible_elaboration_fallback and not prefer_j1)
        if want_direct_elaboration and self.has_llm and self.generate_fn is not None:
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
            )
            if elab_res is not None:
                return elab_res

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
            if not is_open_context_task and 0 < non_core_count <= compact_max_ops:
                pre_sigs = self._format_compact_catalog_signatures(compact_max_ops)
            elif use_preretrieval and active_retriever.embed_fn is not None:
                top_m_pre = min(12 if schemes_active else 10, max(4, non_core_count))
                pre_sigs = active_retriever.pre_retrieve_context(prompt, top_m=top_m_pre)

        eff_max_repair = self.max_repair_turns if self.has_llm else 0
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
            j1_witness_spec = _extract_public_smoke_witness(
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

        for attempt in range(eff_max_repair + 1):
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
            )
            warnings_acc.extend(fe_res.warnings)
            warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if not fe_res.ok or fe_res.term is None:
                fe_err = str(fe_res.error or "")
                if (
                    self.has_llm
                    and attempt < eff_max_repair
                    and ("requires non-empty" in fe_err or "empty intent" in fe_err)
                ):
                    repair_feedback = (
                        f"Structural DAG validation failed: {fe_err}. "
                        "If using kind='loop' or kind='branch', populate non-empty 'condition' and 'body' child terms; "
                        "otherwise decompose using kind='call' steps."
                    )
                    continue
                j1_failure = PipelineRunResult(
                    ok=False,
                    stage_failed="frontend",
                    refusal_kind="SLM_COMPILE_ERROR" if self.has_llm else "FORMAL_SYNTAX_ERROR",
                    error=fe_res.error,
                    warnings=warnings_tup,
                )
                break

            program = fe_res.term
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

            ret_allowed_modules = (
                (set(allowed_modules) | {SCHEME_MODULE_NAME})
                if (allowed_modules is not None and schemes_active)
                else allowed_modules
            )

            # Layer 1: Calibrated Hybrid Per-Subgoal Morphism Retrieval with H_0 OOD Gate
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
                and (ret_res.ood_terms or ret_res.missing_terms)
            ):
                failed_tids = set(ret_res.ood_terms.keys()) | set(ret_res.missing_terms)
                matched_tids = {
                    tid
                    for tid, cs in ret_res.candidates_by_term.items()
                    if cs and tid not in failed_tids
                }
                if matched_tids and failed_tids:
                    scoped_strict = dict(strict_modules_by_term)
                    allowed_non_core = set(ret_allowed_modules) - set(self.core_modules)
                    for m_tid in matched_tids:
                        if m_tid in scoped_strict:
                            continue
                        top_m = ret_res.candidates_by_term[m_tid][0]
                        top_mod = str(get_attr(top_m, "module_name", None) or "").strip().lower()
                        if top_mod and top_mod in allowed_non_core:
                            scoped_strict[m_tid] = top_mod
                    ret_res = active_retriever.retrieve_program_with_diagnostics(
                        program,
                        top_k=top_k,
                        allowed_modules=None,
                        strict_modules_by_term=scoped_strict,
                        initial_env_carriers=env_carriers_for_ret,
                        unit_prereq_carriers=unit_carriers_for_ret,
                    )
                    ret_allowed_modules = None
                    warnings_acc.append(
                        "Scoped required_modules constraint per-term for mixed-domain pipeline steps."
                    )
                    warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if ret_res.ood_terms:
                partial_match = any(bool(cs) for cs in ret_res.candidates_by_term.values())
                if can_retry and partial_match:
                    matched_hint = _format_repair_candidate_hints(ret_res.candidates_by_term, pre_sigs)
                    repair_feedback = (
                        "Out-of-universe filler/unmatched step(s) rejected by H_0 gate: "
                        + ", ".join(ret_res.ood_terms.values())
                        + "\nDrop non-operation meta/output steps or re-phrase to loaded operations:\n"
                        + matched_hint
                    )
                    continue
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
                    repair_feedback = (
                        "No loaded operation matched term(s): "
                        + ", ".join(ret_res.missing_terms)
                        + ("\nAvailable operations:\n" + "\n".join(pre_sigs[:10]) if pre_sigs else "")
                    )
                    continue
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
                bind_kwargs: Dict[str, Any] = {"unit_algebra": self.unit_algebra}
                try:
                    sig_params = inspect.signature(self.schema_bind_fn).parameters
                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                    if "allow_estimated_scalars" in sig_params or has_var_kw:
                        bind_kwargs["allow_estimated_scalars"] = self.allow_model_estimated_scalars
                    if "lattice" in sig_params or has_var_kw:
                        bind_kwargs["lattice"] = getattr(active_planner, "lattice", self.lattice)
                except (TypeError, ValueError):
                    pass
                bind_res = self.schema_bind_fn(
                    program,
                    cands_by_term,
                    **bind_kwargs,
                )
                if bind_res is not None:
                    if getattr(bind_res, "program", None) is not None:
                        program = bind_res.program
                    b_warns = list(getattr(bind_res, "warnings", ()) or ())
                    if b_warns:
                        warnings_acc.extend(b_warns)
                        warnings_tup = tuple(dict.fromkeys(warnings_acc))

            # Layer 2: Categorical Derivation Planning with Coherent Coercions & Control Flow
            deriv_max = 12 if (j1_witness_spec is not None or candidate_verifier is not None) else 8
            deriv_res = active_planner.derive(
                program,
                cands_by_term,
                max_derivations=deriv_max,
                allowed_modules=ret_allowed_modules,
                h0_thresholds=h0_thresholds_map,
                initial_env=normalized_env or None,
            )

            def _check_return_contract(code_s: str) -> Optional[str]:
                if not eligible_elaboration_fallback or not function_name:
                    return None
                if expected_return_arity is None and not expected_return_carriers:
                    return None
                try:
                    tree = ast.parse(code_s)
                except SyntaxError:
                    return None
                fn_node = next(
                    (
                        nd
                        for nd in tree.body
                        if isinstance(nd, ast.FunctionDef) and nd.name == function_name
                    ),
                    None,
                )
                if fn_node is None:
                    return None
                returns: List[ast.Return] = []
                stack_n: List[ast.AST] = list(fn_node.body)
                while stack_n:
                    cur_n = stack_n.pop(0)
                    if isinstance(cur_n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(cur_n, ast.Return):
                        returns.append(cur_n)
                    else:
                        stack_n[0:0] = list(ast.iter_child_nodes(cur_n))
                if not returns:
                    return f"Function '{function_name}' has no return statement."
                ret_arities: List[int] = []
                for rn in returns:
                    if rn.value is None:
                        ret_arities.append(0)
                    elif isinstance(rn.value, ast.Tuple):
                        ret_arities.append(len(rn.value.elts))
                    else:
                        ret_arities.append(1)
                exp_n = expected_return_arity
                if expected_return_carriers and exp_n is None:
                    exp_n = len(expected_return_carriers)
                if exp_n is not None:
                    if exp_n >= 2 and not any(a == exp_n for a in ret_arities):
                        return f"Function '{function_name}' must return a {exp_n}-tuple, got arity {ret_arities}."
                    if exp_n <= -2 and not any(a >= abs(exp_n) for a in ret_arities):
                        return f"Function '{function_name}' must return a tuple of >= {abs(exp_n)} items, got arity {ret_arities}."
                return None

            def _passes_candidate_checks(code_s: str) -> Tuple[bool, str]:
                rc_err = _check_return_contract(code_s)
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
                            self.allow_model_estimated_scalars,
                        )
                    ):
                        under_spec_repairs += 1
                        should_retry_plan = True
                if should_retry_plan:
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
            coercion_count = _count_coercions(chosen.steps)

            # Layer 3: Algebraic Derivation Lowering & LanguageBackend Emission
            witness_fail_msg = ""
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
            if not lower_res.ok:
                if can_retry and lower_res.refusal_kind not in ("MISSING_EXTERNAL_ASSET", "UNDER_SPECIFIED"):
                    sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                    repair_feedback = (
                        f"Derivation lowering failed with {lower_res.refusal_kind}: {lower_res.error}\n"
                        f"Candidate signatures:\n{sig_hints}"
                    )
                    continue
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

            if witness_fail_msg:
                if can_retry:
                    sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                    repair_feedback = (
                        f"Public smoke witness failed on generated derivation: {witness_fail_msg}\n"
                        f"Use pre-bound context variables directly and align operation choice with:\n{sig_hints}"
                    )
                    continue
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
                and self.has_llm
                and self.generate_fn is not None
                and bool(getattr(settings, "enable_semantic_entailment_gate", True))
            ):
                non_coercions_raw = [
                    st
                    for st in _iter_leaf_steps(chosen.steps)
                    if not st.is_coercion and not st.is_prerequisite
                ]
                seen_ent_mids: Set[str] = set()
                non_coercions: List[DerivationStep] = []
                for st_e in non_coercions_raw:
                    if st_e.morphism_id and st_e.morphism_id not in seen_ent_mids:
                        seen_ent_mids.add(st_e.morphism_id)
                        non_coercions.append(st_e)
                if 1 <= len(non_coercions) <= 4:
                    step_scores = [
                        float(cm.score)
                        for st in non_coercions
                        for cm in (cands_by_term.get(st.intent_term_id) or ())
                        if cm.morphism_id == st.morphism_id
                    ]
                    min_step_sc = min(step_scores) if step_scores else 0.0
                    ent_has_rr = active_retriever is not None and (
                        getattr(active_retriever, "rerank_fn", None) is not None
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
                            raw_rr = active_retriever._run_reranker_single(prompt, ent_docs)
                            if raw_rr is not None and len(raw_rr) == len(ent_docs):
                                prompt_rr = [float(v) for v in raw_rr]
                    if prompt_rr is not None:
                        if eligible_elaboration_fallback:
                            min_step_sc = min(min_step_sc, min(prompt_rr))
                        elif len(non_coercions) == 1:
                            tau_ent_c = getattr(active_retriever, "_conformal_threshold", None)
                            tau_ent = float(
                                tau_ent_c if tau_ent_c is not None else getattr(active_retriever, "ood_rerank_threshold", 0.55)
                            )
                            if max(prompt_rr) < tau_ent:
                                j1_failure = PipelineRunResult(
                                    ok=False,
                                    stage_failed="entailment",
                                    refusal_kind="OUT_OF_UNIVERSE",
                                    error=(
                                        f"Single operation '{non_coercions[0].morphism_id}' is not entailed by the request "
                                        f"(prompt entailment {max(prompt_rr):.3f} < H_0 threshold {tau_ent:.2f})."
                                    ),
                                    warnings=warnings_tup,
                                    program=program,
                                    derivation=chosen,
                                    derivation_candidates=deriv_res.candidates,
                                    coercion_count=coercion_count,
                                )
                                break
                    ent_term_map = {t.id: t for t in program.flatten_terms()}
                    contrasts = _find_minimal_pair_modifier_contrasts(
                        prompt,
                        non_coercions,
                        term_by_id=ent_term_map,
                    )
                    if min_step_sc < 0.82 or bool(contrasts):
                        ent_ok, ent_reason = self._verify_semantic_entailment(
                            prompt,
                            non_coercions,
                            modifier_contrasts=contrasts,
                            term_by_id=ent_term_map,
                        )
                        if not ent_ok:
                            j1_failure = PipelineRunResult(
                                ok=False,
                                stage_failed="entailment",
                                refusal_kind="ENTAILMENT_MISMATCH" if eligible_elaboration_fallback else "OUT_OF_UNIVERSE",
                                error=f"Operation failed semantic entailment verification: {ent_reason}",
                                warnings=warnings_tup,
                                program=program,
                                derivation=chosen,
                                derivation_candidates=deriv_res.candidates,
                                coercion_count=coercion_count,
                            )
                            break

            break

        if j1_failure is not None:
            preservable_j1_refusals = {
                "UNAVAILABLE_MODULE",
                "MISSING_EXTERNAL_ASSET",
                "FORMAT_MISMATCH",
            }
            if (
                eligible_elaboration_fallback
                and self.has_llm
                and self.generate_fn is not None
                and j1_failure.refusal_kind not in preservable_j1_refusals
            ):
                warnings_acc.append(
                    "Judgment 1 exhausted; invoking Judgment 2 bidirectional elaboration as final-resort fallback."
                )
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
                )
                if elab_fb is not None:
                    return elab_fb
            return j1_failure

        # Layer 4/5: Declarative Runtime Setups, Explicit Input Assets & Optional Execution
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
            sb_res = self.sandbox_exec_fn(
                lower_res.code,
                runtime_setups=list(used_setups),
                input_assets=input_assets,
                egress_paths=egress_paths,
            )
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
