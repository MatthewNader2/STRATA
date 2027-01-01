"""
src/frontends/grounding_canon.py — Evidence-backed schema canonicalization helpers.

Enables small language models in `schema_aware` mode to justify semantic
canonicalizations (e.g. mapping a prompt span to a schema enum value, boolean flag,
or documented option string) strictly through a verbatim prompt evidence span —
with zero ungrounded fabrication and zero English keyword lists.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


EVIDENCE_MAP_FIELD = "_evidence"
DERIVATION_MAP_FIELD = "_derivation"


def build_sibling_evidence_schema(slot_names: Any) -> Dict[str, Any]:
    """
    Build an optional sibling JSON Schema object `{slot_name: string | null}` allowing
    the model to cite verbatim prompt spans without polluting each slot's own schema
    (preserving compact scalar GBNF types for required booleans and enums).
    """
    props: Dict[str, Dict[str, Any]] = {}
    for sk in slot_names:
        name = str(sk or "").strip()
        if name and name not in (EVIDENCE_MAP_FIELD, DERIVATION_MAP_FIELD):
            props[name] = {"type": ["string", "null"]}
    return {
        "type": ["object", "null"],
        "additionalProperties": False,
        "properties": props,
    }


def build_sibling_derivation_schema(slot_names: Any) -> Dict[str, Any]:
    """
    Build an optional sibling JSON Schema object `{slot_name: string | null}` allowing
    the model to supply a pure arithmetic derivation expression over numbers literally
    present in the prompt (e.g. `"20 * 12 - 15"`).
    """
    props: Dict[str, Dict[str, Any]] = {}
    for sk in slot_names:
        name = str(sk or "").strip()
        if name and name not in (EVIDENCE_MAP_FIELD, DERIVATION_MAP_FIELD):
            props[name] = {"type": ["string", "null"]}
    return {
        "type": ["object", "null"],
        "additionalProperties": False,
        "properties": props,
    }


def verify_arithmetic_derivation(
    expr_str: str,
    bound_value: Any,
    prompt_nums: Sequence[float],
    *,
    tol: float = 1e-5,
) -> Tuple[bool, Optional[str]]:
    """
    Verify a pure arithmetic derivation expression using a minimal recursive-descent parser
    (zero `eval`, zero `ast` import, language-agnostic).

    Accepts ONLY:
      - Numeric literals (int/float, optional decimal/scientific notation)
      - Binary `+`, `-`, `*`, `/`, `//`, unary `+`/`-`, and parentheses `(...)`
    Enforces:
      - Every numeric literal operand appears in `prompt_nums` (within `1e-9`)
      - Safe evaluation with division-by-zero and overflow guards
      - `abs(evaluated - float(bound_value)) <= tol`
    """
    import math

    if not isinstance(expr_str, str) or isinstance(bound_value, bool):
        return False, None
    if not isinstance(bound_value, (int, float)):
        return False, None
    target = float(bound_value)
    if not math.isfinite(target):
        return False, None

    text = expr_str.strip()
    if not text or len(text) > 128:
        return False, None

    # Tokenize strictly numbers, operators, and parentheses
    tokens: List[Tuple[str, Any]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-*()":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == "/":
            if i + 1 < n and text[i + 1] == "/":
                tokens.append(("//", "//"))
                i += 2
            else:
                tokens.append(("/", "/"))
                i += 1
            continue
        if ch.isdigit() or ch == ".":
            start = i
            seen_dot = False
            while i < n and (text[i].isdigit() or (text[i] == "." and not seen_dot)):
                if text[i] == ".":
                    seen_dot = True
                i += 1
            if i < n and text[i] in ("e", "E"):
                i += 1
                if i < n and text[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and text[i].isdigit():
                    i += 1
                if i == exp_start:
                    return False, None
            raw_num = text[start:i]
            try:
                num_val = float(raw_num)
            except ValueError:
                return False, None
            if not math.isfinite(num_val):
                return False, None
            tokens.append(("NUM", num_val))
            continue
        return False, None

    if not tokens:
        return False, None

    # Verify every numeric literal operand is grounded in prompt_nums
    pnums = [float(x) for x in prompt_nums if isinstance(x, (int, float)) and math.isfinite(float(x))]
    num_tokens = [val for kind, val in tokens if kind == "NUM"]
    if not num_tokens:
        return False, None
    for nv in num_tokens:
        if not any(abs(nv - pn) <= 1e-9 for pn in pnums):
            return False, None

    pos = [0]

    def _peek() -> Optional[Tuple[str, Any]]:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def _consume() -> Tuple[str, Any]:
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def _parse_expr(depth: int = 0) -> float:
        if depth > 24:
            raise ValueError("nesting too deep")
        val = _parse_term(depth + 1)
        while True:
            tk = _peek()
            if tk is not None and tk[0] in ("+", "-"):
                op = _consume()[0]
                rhs = _parse_term(depth + 1)
                val = val + rhs if op == "+" else val - rhs
                if not math.isfinite(val):
                    raise ValueError("overflow")
            else:
                break
        return val

    def _parse_term(depth: int = 0) -> float:
        if depth > 24:
            raise ValueError("nesting too deep")
        val = _parse_factor(depth + 1)
        while True:
            tk = _peek()
            if tk is not None and tk[0] in ("*", "/", "//"):
                op = _consume()[0]
                rhs = _parse_factor(depth + 1)
                if op == "*":
                    val = val * rhs
                else:
                    if abs(rhs) <= 1e-12:
                        raise ValueError("division by zero")
                    val = (val // rhs) if op == "//" else (val / rhs)
                if not math.isfinite(val):
                    raise ValueError("overflow")
            else:
                break
        return val

    def _parse_factor(depth: int = 0) -> float:
        if depth > 24:
            raise ValueError("nesting too deep")
        tk = _peek()
        if tk is None:
            raise ValueError("unexpected end")
        if tk[0] in ("+", "-"):
            op = _consume()[0]
            inner = _parse_factor(depth + 1)
            return -inner if op == "-" else inner
        if tk[0] == "(":
            _consume()
            inner = _parse_expr(depth + 1)
            close = _peek()
            if close is None or close[0] != ")":
                raise ValueError("unclosed paren")
            _consume()
            return inner
        if tk[0] == "NUM":
            return float(_consume()[1])
        raise ValueError("unexpected token")

    try:
        result = _parse_expr(0)
    except (ValueError, ZeroDivisionError, OverflowError):
        return False, None

    if pos[0] != len(tokens) or not math.isfinite(result):
        return False, None
    if abs(result - target) > tol:
        return False, None
    return True, " ".join(text.split())


def extract_canonical_span_binding(
    raw_entry: Any,
    sibling_evidence: Optional[Dict[str, Any]],
    slot_name: str,
    raw_prompt: str,
    *,
    span_in_prompt_fn: Callable[[str, str], bool],
    normalize_span_fn: Callable[[str], str],
    require_min_len: int = 2,
) -> Tuple[Any, Optional[str], bool]:
    """
    Extract `(value, evidence_span, span_verified)` from either:
      1. Inline `{value, span}` object, or
      2. Bare scalar/value accompanied by a sibling `_evidence[slot_name]` span string.

    Returns `(raw_val, None, False)` when no evidence span was provided.
    Returns `(raw_val, span, True)` only when `span` is a non-trivial verbatim substring
    of `raw_prompt` (`len(normalized_span) >= require_min_len` for ASCII alpha spans).
    """
    raw_val = raw_entry
    evidence_span: Optional[str] = None
    if isinstance(raw_entry, dict) and "value" in raw_entry and "span" in raw_entry:
        raw_val = raw_entry.get("value")
        rs = raw_entry.get("span")
        evidence_span = str(rs).strip() if isinstance(rs, str) else ""
    elif isinstance(sibling_evidence, dict):
        sib = sibling_evidence.get(slot_name)
        if isinstance(sib, str) and sib.strip():
            evidence_span = sib.strip()

    if evidence_span is None:
        return raw_val, None, False

    if not evidence_span:
        return raw_val, "", False

    span_ok = bool(span_in_prompt_fn(evidence_span, raw_prompt))
    if span_ok and require_min_len > 0:
        norm_ev = normalize_span_fn(evidence_span)
        if not norm_ev or (len(norm_ev) < require_min_len and norm_ev.isalpha() and norm_ev.isascii()):
            span_ok = False
    return raw_val, evidence_span, span_ok


def wrap_optional_evidence_schema(slot_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Delegate to `schema_binder_utils.wrap_optional_evidence_span_schema`."""
    try:
        from .schema_binder_utils import wrap_optional_evidence_span_schema
    except (ImportError, ValueError):
        from frontends.schema_binder_utils import wrap_optional_evidence_span_schema
    return wrap_optional_evidence_span_schema(slot_schema)


__all__ = [
    "DERIVATION_MAP_FIELD",
    "EVIDENCE_MAP_FIELD",
    "build_sibling_derivation_schema",
    "build_sibling_evidence_schema",
    "extract_canonical_span_binding",
    "verify_arithmetic_derivation",
    "wrap_optional_evidence_schema",
]
