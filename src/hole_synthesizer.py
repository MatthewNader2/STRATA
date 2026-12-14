"""
src/hole_synthesizer.py — Type-Directed Typed Hole Synthesizer (? : tau under Gamma).

Synthesizes pure inline expressions over strictly scoped live environment variables Gamma
plus local binder variables (`bound_vars`) using:
  1. Deterministic type-directed enumerative search (depth 0/1) verified via `validate_core_expr`.
  2. Scoped single-expression SLM query under JSON schema when enumeration is ambiguous/insufficient.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .core_calculus import CoreExprResult, validate_core_expr
    from .language_backend import get_active_language_backend
    from .schema import TOP_CARRIERS
    from .utils import extract_json_object
except (ImportError, ValueError):
    from core_calculus import CoreExprResult, validate_core_expr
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
                    if -16 <= v <= 16 and v not in seen:
                        seen.add(v)
                        vals.append(v)
                except ValueError:
                    pass
    if buf:
        tok = "".join(buf)
        try:
            v = int(tok)
            if -16 <= v <= 16 and v not in seen:
                seen.add(v)
                vals.append(v)
        except ValueError:
            pass
    return vals[:4]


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
    scalar_terms: List[str] = list(dict.fromkeys(int_vars + [str(n) for n in small_ints] + ["0", "1", "2"]))
    backend_name = str(getattr(backend, "name", "") or "").strip().lower()
    is_python = backend_name in ("", "python")

    raw_cands: List[str] = []
    if (backend or get_active_language_backend())._is_bool_carrier(exp_low, lattice):
        for v in primary_vars:
            if is_python:
                raw_cands.append(f"bool({v})")
            for st in scalar_terms[:4]:
                if st == v:
                    continue
                raw_cands.extend((f"{v} > {st}", f"{v} >= {st}", f"{v} < {st}", f"{v} == {st}", f"{v} != {st}"))
            for rhs in env_keys:
                if rhs != v:
                    raw_cands.append(f"{v} == {rhs}")
                    if is_python:
                        raw_cands.append(f"{v} in {rhs}")
    else:
        for v in primary_vars:
            raw_cands.append(v)
        for v in primary_vars[:4]:
            raw_cands.append(f"-{v}")
            if is_python:
                raw_cands.extend((f"len({v})", f"{v}[::-1]"))
                for k_ref in int_vars[:2]:
                    if k_ref != v:
                        raw_cands.extend((f"{v}[:{k_ref}]", f"{v}[{k_ref}:]", f"{v}[{k_ref}]"))
                for st in scalar_terms[:3]:
                    if st != v and not st.startswith("-"):
                        raw_cands.extend((f"{v}[{st}]", f"{v}[:{st}]", f"{v} ** {st}", f"{v} + {st}", f"{v} - {st}", f"{v} * {st}"))
            else:
                for st in scalar_terms[:3]:
                    if st != v and not st.startswith("-"):
                        raw_cands.extend((f"{v} + {st}", f"{v} - {st}", f"{v} * {st}"))
        for i_idx, v1 in enumerate(primary_vars[:3]):
            for v2 in primary_vars[i_idx + 1 : 4]:
                raw_cands.extend((f"{v1} + {v2}", f"{v1} - {v2}", f"{v1} * {v2}"))
                if is_python:
                    raw_cands.append(f"({v1}, {v2})")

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
) -> float:
    """Type-theoretic fit + scope coverage + brevity score (higher is better)."""
    exp_low = str(expected_carrier or "any").strip().lower()
    inf_low = str(cres.inferred_carrier or "any").strip().lower()
    exact_fit = 3.0 if (exp_low not in TOP_CARRIERS and inf_low == exp_low) else (
        1.5 if (exp_low not in TOP_CARRIERS and inf_low not in TOP_CARRIERS) else 0.0
    )
    used_bound = sum(1 for bv in bound_vars if bv in cres.free_vars or bv == cres.expr.strip())
    used_env = sum(1 for ev in env_carriers if ev in cres.free_vars)
    return exact_fit + 1.0 * used_bound + 0.5 * used_env - 0.03 * len(cres.expr)


def synthesize_typed_hole(
    hole_spec: Dict[str, Any],
    env_carriers: Dict[str, str],
    prompt: str,
    *,
    lattice: Any = None,
    generate_fn: Optional[Callable[..., str]] = None,
    witness_fn: Optional[Callable[[str], bool]] = None,
    backend: Any = None,
) -> Optional[CoreExprResult]:
    """
    Synthesize a pure, type- and scope-checked core expression for typed hole `? : tau`.
    1. Tries deterministic enumerative synthesis ranked by witness check / prompt relevance.
    2. Falls back to a single scoped SLM expression query checked by `validate_core_expr`.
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
    scored: List[Tuple[float, CoreExprResult]] = [
        (_score_hole_candidate(cr, bound_vars, env_carriers, expected_carrier), cr)
        for cr in cands
    ]
    scored.sort(key=lambda item: (-item[0], len(item[1].expr), item[1].expr))

    if witness_fn is not None:
        for _sc, cr in scored[:24]:
            try:
                if witness_fn(cr.expr):
                    return cr
            except Exception:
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
                    except Exception:
                        pass
        except Exception:
            pass

    if witness_fn is None and scored:
        return scored[0][1]
    return None


__all__ = [
    "synthesize_typed_hole",
]
