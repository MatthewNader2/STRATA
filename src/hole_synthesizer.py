"""
src/hole_synthesizer.py — Type-Directed Typed Hole Synthesizer (? : tau under Gamma).

Synthesizes pure inline expressions over strictly scoped live environment variables Gamma
plus local binder variables (`bound_vars`) using:
  1. Deterministic type-directed enumerative search (depth 0/1) verified via `validate_core_expr`.
  2. Scoped single-expression SLM query under JSON schema when enumeration is ambiguous/insufficient.
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from .telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.hole_synthesizer")

import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .config import settings
    from .core_calculus import CoreExprResult, _resolve_driver, validate_core_expr
    from .language_backend import get_active_language_backend
    from .schema import TOP_CARRIERS
    from .utils import extract_json_object
except (ImportError, ValueError):
    from config import settings
    from core_calculus import CoreExprResult, _resolve_driver, validate_core_expr
    from language_backend import get_active_language_backend
    from schema import TOP_CARRIERS
    from utils import extract_json_object


_HOLE_EXPR_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["expr"],
    "additionalProperties": False,
    "properties": {
        "expr": {"type": "string"},
    },
}


def _carrier_compatible(
    inferred_carrier: str,
    expected_carrier: str,
    lattice: Any = None,
    backend: Any = None,
) -> bool:
    exp_s = str(expected_carrier or "any").strip()
    b = backend or get_active_language_backend()
    exp_canon = b.canonical_type_head(exp_s.split("[", 1)[0].strip(), lattice)
    if exp_canon in TOP_CARRIERS:
        return True
    inf_s = str(inferred_carrier or "any").strip()
    inf_canon = b.canonical_type_head(inf_s.split("[", 1)[0].strip(), lattice)
    if inf_canon in TOP_CARRIERS:
        # Unresolved generic AST expressions remain admissible unless logical/boolean is strictly required
        return not b._is_bool_carrier(exp_s, lattice)
    if lattice is not None and hasattr(lattice, "is_subtype"):
        if lattice.is_subtype(inf_s, exp_s):
            return True
    return inf_canon == exp_canon


def _extract_prompt_small_ints(prompt: str) -> List[int]:
    vals: List[int] = []
    seen: Set[int] = set()
    buf: List[str] = []
    text = str(prompt or "")
    for idx, ch in enumerate(text):
        if ch.isdigit() or (ch == "-" and not buf and idx + 1 < len(text) and text[idx + 1].isdigit()):
            buf.append(ch)
        else:
            if buf:
                tok = "".join(buf)
                buf.clear()
                try:
                    v = int(tok)
                    if v not in seen:
                        seen.add(v)
                        vals.append(v)
                except ValueError:
                    pass
    if buf:
        tok = "".join(buf)
        try:
            v = int(tok)
            if v not in seen:
                seen.add(v)
                vals.append(v)
        except ValueError:
            pass
    return vals


def _enumerative_hole_candidates(
    *,
    bound_vars: Sequence[str],
    env_carriers: Dict[str, str],
    expected_carrier: str,
    prompt: str,
    live_vars: Set[str],
    lattice: Any,
    backend: Any,
) -> List[CoreExprResult]:
    """Generate deterministic depth-0 and depth-1 type-valid pure expressions over `live_vars`."""
    exp_low = str(expected_carrier or "any").strip().lower()
    b_vars = [str(v).strip() for v in bound_vars if str(v).strip() and str(v).strip().isidentifier()]
    env_keys = sorted(k for k in env_carriers if str(k).strip().isidentifier())
    primary_vars = b_vars + [k for k in env_keys if k not in b_vars]

    int_vars = [
        k for k, c in env_carriers.items()
        if (backend or get_active_language_backend())._is_numeric_carrier(
            str(c or "").split("[", 1)[0].strip(), lattice
        )
    ]
    small_ints = _extract_prompt_small_ints(prompt)
    scalar_terms: List[str] = list(dict.fromkeys(int_vars + [str(n) for n in small_ints] + ["0", "1"]))
    eff_backend = backend or get_active_language_backend()
    drv = _resolve_driver(eff_backend)
    raw_cands = drv.enumerate_hole_candidates(
        primary_vars=primary_vars,
        env_keys=env_keys,
        int_vars=int_vars,
        scalar_terms=scalar_terms,
        is_bool=eff_backend._is_bool_carrier(exp_low, lattice),
    )

    dedup: List[str] = []
    seen_s: Set[str] = set()
    for c in raw_cands:
        cs = c.strip()
        if cs and cs not in seen_s:
            seen_s.add(cs)
            dedup.append(cs)

    valid: List[CoreExprResult] = []
    for cand in dedup:
        cres = validate_core_expr(cand, live_vars, backend=backend)
        if not cres.ok:
            continue
        if not _carrier_compatible(cres.inferred_carrier, expected_carrier, lattice):
            continue
        valid.append(cres)
    return valid


def _score_hole_candidate(
    cres: CoreExprResult,
    bound_vars: Sequence[str],
    env_carriers: Dict[str, str],
    expected_carrier: str,
) -> Tuple[int, int, int, int, int]:
    """Lexicographic type-fit, scope coverage, and AST/textual brevity preference."""
    exp_low = str(expected_carrier or "any").strip().lower()
    inf_low = str(cres.inferred_carrier or "any").strip().lower()
    exact_fit = 1 if (exp_low not in TOP_CARRIERS and inf_low == exp_low) else 0
    non_top_fit = 1 if (exp_low not in TOP_CARRIERS and inf_low not in TOP_CARRIERS) else 0
    used_bound = sum(1 for bv in bound_vars if bv in cres.free_vars or bv == cres.expr.strip())
    used_env = sum(1 for ev in env_carriers if ev in cres.free_vars)
    return (exact_fit, non_top_fit, used_bound, used_env, -len(cres.expr))


def synthesize_typed_hole(
    hole_spec: Dict[str, Any],
    env_carriers: Dict[str, str],
    prompt: str,
    *,
    lattice: Any = None,
    generate_fn: Optional[Callable[..., str]] = None,
    witness_fn: Optional[Callable[[str], bool]] = None,
    choice_scorer_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    enable_weighted_search: Optional[bool] = None,
    backend: Any = None,
) -> Optional[CoreExprResult]:
    """
    Synthesize a pure, type- and scope-checked core expression for typed hole `? : tau`.
    1. Runs deterministic enumerative synthesis ranked by type-fit/brevity, optionally
       re-weighted via neural `choice_scorer_fn` priors + Shannon-MDL energy (Li et al., CAV 2024).
    2. Tests top candidates against `witness_fn` when available.
    3. Falls back to a single scoped SLM expression query checked by `validate_core_expr`.
    """
    eff_backend = backend or get_active_language_backend()
    bound_vars = [str(v).strip() for v in (hole_spec.get("bound_vars") or ()) if str(v).strip()]
    expected_carrier = str(hole_spec.get("expected_carrier") or "any").strip() or "any"
    desc = str(hole_spec.get("description") or "").strip()
    live_vars: Set[str] = {str(k).strip() for k in env_carriers if str(k).strip()} | set(bound_vars)

    cands = _enumerative_hole_candidates(
        bound_vars=bound_vars,
        env_carriers=env_carriers,
        expected_carrier=expected_carrier,
        prompt=prompt,
        live_vars=live_vars,
        lattice=lattice,
        backend=eff_backend,
    )
    scored: List[Tuple[Tuple[int, int, int, int, int], CoreExprResult]] = [
        (_score_hole_candidate(cr, bound_vars, env_carriers, expected_carrier), cr)
        for cr in cands
    ]
    scored.sort(key=lambda item: (tuple(-x for x in item[0]), item[1].expr))

    use_weighted = (
        bool(getattr(settings, "enable_weighted_hole_search", True))
        if enable_weighted_search is None
        else bool(enable_weighted_search)
    )
    if (
        use_weighted
        and choice_scorer_fn is not None
        and not bool(getattr(choice_scorer_fn, "_is_morphism_choice_scorer", False))
        and len(scored) >= 2
    ):
        top_slice = scored[:16]
        cand_exprs = [cr.expr for _sc, cr in top_slice]
        hole_query = f"{str(prompt or '').strip()} | hole ({desc or 'pure expression'}) : {expected_carrier}".strip()
        try:
            raw_probs = list(choice_scorer_fn(hole_query, cand_exprs) or ())
        except Exception:
            raw_probs = []
        if len(raw_probs) == len(top_slice):
            weighted: List[Tuple[float, str, Tuple[int, int, int, int, int], CoreExprResult]] = []
            for (sc_tup, cr), p_raw in zip(top_slice, raw_probs):
                p = max(1e-6, min(1.0, float(p_raw)))
                exact_fit, _non_top, used_bound, used_env, neg_len = sc_tup
                scope_cov = max(0, used_bound + used_env)
                mdl_energy = (
                    -math.log(p)
                    + math.log(max(2, -neg_len))
                    - math.log(1.0 + max(0, exact_fit))
                    - math.log(1.0 + scope_cov)
                )
                weighted.append((mdl_energy, cr.expr, sc_tup, cr))
            weighted.sort(key=lambda item: (item[0], item[1]))
            scored = [(sc_tup, cr) for _e, _ex, sc_tup, cr in weighted] + scored[16:]

    if witness_fn is not None:
        for _sc, cr in scored[:24]:
            try:
                if witness_fn(cr.expr):
                    return cr
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "hole_synthesizer:L240", _sw_exc)
                continue

    # If generate_fn is unavailable and no witness is required, use top enumerative candidate
    if generate_fn is None and witness_fn is None and scored:
        return scored[0][1]

    if generate_fn is not None:
        lang_label = str(getattr(eff_backend, "name", "") or "target language").strip() or "target language"
        scope_lines = [f"- {k}: {v or 'any'}" for k, v in sorted(env_carriers.items())]
        if bound_vars:
            scope_lines.append(f"- local comprehension variables: {', '.join(bound_vars)}")
        user_msg = (
            f"Task description: {str(prompt or '').strip()}\n\n"
            f"Fill typed expression hole ({desc or 'pure expression'}) with expected type `{expected_carrier}`.\n"
            "Allowed variables in scope (Gamma):\n"
            + ("\n".join(scope_lines) if scope_lines else "- (none)")
            + f'\n\nReturn JSON {{"expr": "<single pure {lang_label} expression using ONLY variables above>"}}.'
        )
        sys_msg = (
            f"Synthesize ONLY a single valid pure {lang_label} expression matching the typed hole. "
            "Respond strictly with JSON matching the schema."
        )
        try:
            raw_out = generate_fn(user_msg, _HOLE_EXPR_JSON_SCHEMA, sys_msg)
            parsed = extract_json_object(str(raw_out or ""))
            if not isinstance(parsed, dict):
                try:
                    parsed = json.loads(str(raw_out or ""))
                except Exception:
                    parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("expr"), str):
                slm_expr = parsed["expr"].strip()
                cres = validate_core_expr(slm_expr, live_vars, backend=eff_backend)
                if cres.ok and _carrier_compatible(cres.inferred_carrier, expected_carrier, lattice):
                    if witness_fn is None:
                        return cres
                    try:
                        if witness_fn(cres.expr):
                            return cres
                    except (ValueError, TypeError, ArithmeticError, LookupError, RuntimeError):
                        pass
        except (ValueError, TypeError, RuntimeError, TimeoutError):
            pass

    if witness_fn is None and scored:
        return scored[0][1]
    return None


__all__ = [
    "synthesize_typed_hole",
]
