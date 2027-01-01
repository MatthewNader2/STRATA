"""
src/micro_universe.py — Live Contract-Probed Micro-Universe Injection (Layer U).

Introspects unseen target-language callables/helpers via the active `LanguageDriver`,
optionally elicits semantic annotations under a strict JSON schema, verifies claims
via bounded live contract probing in confined execution (rejecting lying purity or
return-carrier specs), and emits an immutable session-scoped overlay universe tagged
`provenance="session_contract_probed"` without ever mutating `universe.db`.
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from .telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.micro_universe")

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .drivers.base import strip_reasoning_spans
    from .schema import MorphismSpec, SlotSpec, get_attr
except (ImportError, ValueError):
    from drivers.base import strip_reasoning_spans
    from schema import MorphismSpec, SlotSpec, get_attr

SESSION_PROVENANCE_TAG = "session_contract_probed"
PROBE_MARKER = "STRATA_PROBE_JSON:"

_VALID_MUTATION_TYPES: Tuple[str, ...] = ("pure", "alloc", "mutating", "external_io")


@dataclass(frozen=True)
class IntrospectedSymbol:
    """Language-agnostic descriptor extracted from a live callable or source snippet."""

    symbol_name: str
    module_name: str
    qualified_name: str
    params: Tuple[Tuple[str, bool, Any, Optional[str]], ...] = ()
    return_carrier_hint: Optional[str] = None
    docstring: str = ""
    code_template: str = ""
    is_method: bool = False
    owner_carrier: Optional[str] = None


@dataclass(frozen=True)
class ProposedSymbolSemantics:
    """Proposed semantic axes for an introspected symbol (reflection or SLM)."""

    return_carrier: str = "any"
    mutation_type: str = "pure"
    effect_rows: Tuple[str, ...] = ()
    docstring: str = ""
    source: str = "reflection"


@dataclass(frozen=True)
class ContractProbeResult:
    """Outcome of live bounded contract probing inside confined execution."""

    verified: bool
    observed_return_carrier: Optional[str] = None
    mutated_inputs: Tuple[str, ...] = ()
    raised_error: Optional[str] = None
    probe_samples: int = 0


@dataclass(frozen=True)
class SessionOverlayUniverse:
    """Immutable session-scoped overlay morphisms verified by live probing."""

    morphisms: Tuple[Any, ...] = ()
    rejected_symbols: Tuple[Tuple[str, str], ...] = ()
    provenance: str = SESSION_PROVENANCE_TAG

    def is_empty(self) -> bool:
        return not self.morphisms

    def morphism_ids(self) -> Tuple[str, ...]:
        return tuple(
            str(get_attr(m, "morphism_id", "") or "")
            for m in self.morphisms
            if str(get_attr(m, "morphism_id", "") or "")
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provenance": self.provenance,
            "morphism_ids": list(self.morphism_ids()),
            "rejected_symbols": [[k, v] for k, v in self.rejected_symbols],
        }


MICRO_UNIVERSE_SEMANTIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "return_carrier": {"type": "string"},
        "mutation_type": {
            "type": "string",
            "enum": list(_VALID_MUTATION_TYPES),
        },
        "effect_rows": {
            "type": "array",
            "items": {"type": "string"},
        },
        "docstring": {"type": "string"},
    },
    "required": ["return_carrier", "mutation_type", "effect_rows", "docstring"],
}


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = strip_reasoning_spans(str(raw_text or "").strip())
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        nl = cleaned.find("\n")
        body = cleaned[nl + 1 :] if nl != -1 else cleaned[3:]
        end = body.rfind("```")
        cleaned = (body[:end] if end != -1 else body).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _invoke_semantic_generator(
    generate_fn: Callable[..., str],
    user_msg: str,
    schema: Dict[str, Any],
    sys_prompt: str,
    *,
    max_tokens: int,
) -> str:
    try:
        sig = inspect.signature(generate_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        extra: Dict[str, Any] = {}
        if "disable_thinking" in sig.parameters or has_varkw:
            extra["disable_thinking"] = True
        if "max_tokens" in sig.parameters or has_varkw:
            extra["max_tokens"] = int(max_tokens)
        if "temperature" in sig.parameters or has_varkw:
            extra["temperature"] = 0.0
        if extra:
            return generate_fn(user_msg, schema, sys_prompt, **extra)
    except (TypeError, ValueError):
        pass
    return generate_fn(user_msg, schema, sys_prompt)


def propose_symbol_semantics(
    symbol: IntrospectedSymbol,
    *,
    generate_fn: Optional[Callable[..., str]] = None,
    max_tokens: int = 192,
) -> ProposedSymbolSemantics:
    """Elicit semantic axes for `symbol`; falls back safely to reflection defaults."""
    base_ret = str(symbol.return_carrier_hint or "any").strip() or "any"
    base_doc = str(symbol.docstring or f"Invoke {symbol.qualified_name}.").strip()
    fallback = ProposedSymbolSemantics(
        return_carrier=base_ret,
        mutation_type="pure",
        effect_rows=(),
        docstring=base_doc,
        source="reflection",
    )
    if generate_fn is None:
        return fallback

    sys_prompt = (
        "Annotate the callable signature with minimal, accurate semantic metadata as JSON.\n"
        f"Allowed mutation_type values: {', '.join(_VALID_MUTATION_TYPES)}.\n"
        "Set mutation_type='mutating' if any argument or receiver may be modified in place."
    )
    p_desc = ", ".join(
        f"{nm}: {hint or 'any'}" + (f" = {dv!r}" if not req else "")
        for nm, req, dv, hint in symbol.params
    )
    user_msg = (
        f"Symbol: {symbol.qualified_name}({p_desc}) -> {base_ret}\n"
        f"Docstring: {base_doc}"
    )
    try:
        raw_out = _invoke_semantic_generator(
            generate_fn,
            user_msg,
            MICRO_UNIVERSE_SEMANTIC_SCHEMA,
            sys_prompt,
            max_tokens=max_tokens,
        )
    except Exception:
        return fallback

    parsed = _extract_json_object(raw_out)
    if parsed is None or not any(k in parsed for k in ("return_carrier", "mutation_type", "effect_rows")):
        return fallback

    ret_c = str(parsed.get("return_carrier") or base_ret).strip() or base_ret
    mut = str(parsed.get("mutation_type") or "pure").strip().lower()
    if mut not in _VALID_MUTATION_TYPES:
        mut = "pure"
    eff_rows = tuple(
        str(e).strip()
        for e in (parsed.get("effect_rows") or ())
        if isinstance(e, str) and str(e).strip()
    )
    doc = str(parsed.get("docstring") or base_doc).strip() or base_doc
    return ProposedSymbolSemantics(
        return_carrier=ret_c,
        mutation_type=mut,
        effect_rows=eff_rows,
        docstring=doc,
        source="slm_proposed",
    )


def _carrier_compatible(observed: str, proposed: str, lattice: Any) -> bool:
    obs_l = str(observed or "").strip().lower()
    prop_l = str(proposed or "").strip().lower()
    if not prop_l or prop_l in ("any", "object", "*"):
        return True
    if not obs_l:
        return True
    if obs_l == prop_l:
        return True
    if lattice is not None and hasattr(lattice, "is_subtype"):
        try:
            if bool(lattice.is_subtype(obs_l, prop_l)):
                return True
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "micro_universe:L236", _sw_exc)
    return False


def _build_morphism_id(symbol: IntrospectedSymbol, existing_ids: Set[str]) -> str:
    raw = f"SESSION_{symbol.module_name}_{symbol.symbol_name}".upper()
    clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw).strip("_")
    cand = clean or "SESSION_SYMBOL"
    idx = 2
    while cand in existing_ids:
        cand = f"{clean}_{idx}"
        idx += 1
    existing_ids.add(cand)
    return cand


def parse_probe_marker_text(text: str) -> Optional[ContractProbeResult]:
    """Parse `STRATA_PROBE_JSON:{...}` emitted by a confined symbol contract probe."""
    raw = str(text or "")
    idx = raw.rfind(PROBE_MARKER)
    if idx == -1:
        return None
    tail = raw[idx + len(PROBE_MARKER) :].strip().splitlines()[0].strip()
    try:
        data = json.loads(tail)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    muts = tuple(str(x) for x in (data.get("mutated_inputs") or ()))
    err = data.get("raised_error")
    obs = data.get("observed_return_carrier")
    return ContractProbeResult(
        verified=bool(data.get("verified", False)),
        observed_return_carrier=str(obs).strip().lower() if obs else None,
        mutated_inputs=muts,
        raised_error=str(err) if err else None,
        probe_samples=int(data.get("probe_samples", 0) or 0),
    )


def probe_and_synthesize_micro_universe(
    *,
    driver: Any,
    lattice: Any,
    targets: Sequence[Any] = (),
    context_code: str = "",
    generate_fn: Optional[Callable[..., str]] = None,
    sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    existing_morphism_ids: Optional[Set[str]] = None,
    morphisms: Sequence[Any] = (),
) -> SessionOverlayUniverse:
    """
    Introspect symbols, propose semantics, execute live confined contract probes,
    and return a verified `SessionOverlayUniverse` (rejecting lying specs).
    """
    if driver is None:
        return SessionOverlayUniverse()
    symbols = list(driver.introspect_symbols(targets, context_code=context_code) or ())
    if not symbols:
        return SessionOverlayUniverse()

    used_ids: Set[str] = set(existing_morphism_ids or ())
    admitted: List[Any] = []
    rejected: List[Tuple[str, str]] = []

    for sym in symbols:
        proposed = propose_symbol_semantics(sym, generate_fn=generate_fn)
        probe = driver.run_contract_probe(
            sym,
            proposed,
            lattice=lattice,
            context_code=context_code,
            sandbox_exec_fn=sandbox_exec_fn,
            morphisms=morphisms,
        )
        if not isinstance(probe, ContractProbeResult) or not probe.verified:
            err_tag = getattr(probe, "raised_error", None) or "unverified"
            rejected.append((sym.qualified_name, f"probe_failed:{err_tag}"))
            continue
        if proposed.mutation_type == "pure" and probe.mutated_inputs:
            rejected.append(
                (
                    sym.qualified_name,
                    f"lying_purity_claim:mutated_{','.join(probe.mutated_inputs)}",
                )
            )
            continue
        if probe.observed_return_carrier and not _carrier_compatible(
            probe.observed_return_carrier, proposed.return_carrier, lattice
        ):
            rejected.append(
                (
                    sym.qualified_name,
                    f"lying_return_carrier:proposed={proposed.return_carrier},observed={probe.observed_return_carrier}",
                )
            )
            continue

        eff_ret = (
            proposed.return_carrier
            if proposed.return_carrier and proposed.return_carrier.lower() not in ("any", "object", "*")
            else (probe.observed_return_carrier or "any")
        )
        eff_mut = "mutating" if probe.mutated_inputs else proposed.mutation_type
        eff_rows = list(proposed.effect_rows)
        for mv in probe.mutated_inputs:
            tok = f"Write({mv})"
            if tok not in eff_rows:
                eff_rows.append(tok)

        dom_slots: Dict[str, SlotSpec] = {}
        for pname, is_req, def_val, car_hint in sym.params:
            rmode = "borrow_mut" if pname in probe.mutated_inputs else "value"
            dom_slots[pname] = SlotSpec(
                carrier=str(car_hint or "any"),
                required=bool(is_req),
                default_value=def_val if not is_req else None,
                resource_mode=rmode,
            )
        cod_slots = {"result": SlotSpec(carrier=str(eff_ret or "any"))}
        mid = _build_morphism_id(sym, used_ids)
        deps = [sym.module_name] if sym.module_name and sym.module_name != "__local__" else []
        tmpl = sym.code_template or f"{{output_var}} = {sym.qualified_name}()"

        morph = MorphismSpec(
            morphism_id=mid,
            module_name=sym.module_name or "__local__",
            docstring=proposed.docstring or sym.docstring or f"Session-probed {sym.qualified_name}",
            code_template=tmpl,
            dependencies=deps,
            domain=dom_slots,
            codomain=cod_slots,
            primary_codomain_slot="result",
            mutation_type=eff_mut,
            effect_rows=eff_rows,
            provenance=SESSION_PROVENANCE_TAG,
        )
        admitted.append(morph)

    return SessionOverlayUniverse(
        morphisms=tuple(admitted),
        rejected_symbols=tuple(rejected),
        provenance=SESSION_PROVENANCE_TAG,
    )


def merge_session_overlay(
    base_morphisms: Sequence[Any],
    overlay: Optional[SessionOverlayUniverse],
) -> List[Any]:
    """Return a fresh morphism list merging `base_morphisms` with `overlay` (no mutation)."""
    merged = list(base_morphisms or ())
    if overlay is None or overlay.is_empty():
        return merged
    seen_ids: Set[str] = {
        str(get_attr(m, "morphism_id", "") or "")
        for m in merged
        if str(get_attr(m, "morphism_id", "") or "")
    }
    for m in overlay.morphisms:
        mid = str(get_attr(m, "morphism_id", "") or "")
        if mid and mid in seen_ids:
            continue
        if mid:
            seen_ids.add(mid)
        merged.append(m)
    return merged


__all__ = [
    "ContractProbeResult",
    "IntrospectedSymbol",
    "MICRO_UNIVERSE_SEMANTIC_SCHEMA",
    "PROBE_MARKER",
    "ProposedSymbolSemantics",
    "SESSION_PROVENANCE_TAG",
    "SessionOverlayUniverse",
    "merge_session_overlay",
    "parse_probe_marker_text",
    "probe_and_synthesize_micro_universe",
    "propose_symbol_semantics",
]
