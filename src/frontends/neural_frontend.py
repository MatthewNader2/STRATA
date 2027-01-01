"""
src/frontends/neural_frontend.py — Closed-Loop Two-Stage GBNF Neural ProgramTerm Frontend.

Stage 1 (`IntentDecomposer`): Converts natural-language user specifications into a structural
`ProgramTerm` DAG under GBNF JSON Schema constraints, preserving unit-bearing quantities and
enforcing prompt grounding on external assets and literals without heuristic post-processors.

Stage 2 (`SchemaGroundedBinder`): After per-subgoal morphism retrieval, grounds missing or
differently named configuration slots against top candidate morphism domain schemas in one
batched GBNF call with explicit `null` abstention and strict prompt-grounding verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import inspect
import json
import math
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from ..config import settings
    from ..core_calculus import validate_core_expr
    from ..dynamic_budget import compute_decomposition_depth
    from ..intent_ir import PROMPT_PROVENANCES, IntentTerm, ProgramTerm, TermArg, infer_loop_var
    from ..language_backend import get_active_language_backend
    from ..schema import (
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
        validate_enum_slot_value,
    )
    from ..token_budget import allocate_context_budget, fit_text_to_token_budget, resolve_context_window
    from ..type_system import REFINEMENT_SAT, RefinementAlgebra, TemporalAlgebra, UnitAlgebra, format_carrier, parse_carrier
    from ..utils import extract_json_object
except (ImportError, ValueError):
    from config import settings
    from core_calculus import validate_core_expr
    from dynamic_budget import compute_decomposition_depth
    from intent_ir import PROMPT_PROVENANCES, IntentTerm, ProgramTerm, TermArg, infer_loop_var
    from language_backend import get_active_language_backend
    from schema import (
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
        validate_enum_slot_value,
    )
    from token_budget import allocate_context_budget, fit_text_to_token_budget, resolve_context_window
    from type_system import REFINEMENT_SAT, RefinementAlgebra, TemporalAlgebra, UnitAlgebra, format_carrier, parse_carrier
    from utils import extract_json_object


_SCALAR_OR_LIST_SCHEMA: Dict[str, Any] = {
    "anyOf": [
        {"type": "string"},
        {"type": "number"},
        {"type": "integer"},
        {"type": "boolean"},
        {"type": "null"},
        {
            "type": "array",
            "maxItems": 16,
            "items": {"type": ["string", "number", "integer", "boolean", "null", "array"]},
        },
        {"type": "object", "maxProperties": 8},
    ]
}

_CALL_EXPR_BIND_TERM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["id", "intent"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string"},
        "kind": {"type": "string", "enum": ["call", "expr", "bind"], "default": "call"},
        "intent": {"type": "string"},
        "module_hint": {"type": ["string", "null"]},
        "inputs": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "outputs": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "params": {"type": "object", "maxProperties": 12, "additionalProperties": _SCALAR_OR_LIST_SCHEMA},
        "expr": {"type": ["string", "null"]},
    },
}

_CONTROL_TERM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["id", "kind", "intent", "condition", "body"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string"},
        "kind": {"type": "string", "enum": ["loop", "branch"]},
        "intent": {"type": "string"},
        "module_hint": {"type": ["string", "null"]},
        "inputs": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "outputs": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "params": {"type": "object", "maxProperties": 12, "additionalProperties": _SCALAR_OR_LIST_SCHEMA},
        "condition": {"type": "string", "minLength": 1},
        "body": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "object"}},
        "else_body": {"type": "array", "maxItems": 8, "items": {"type": "object"}},
    },
}

_TERM_JSON_SCHEMA: Dict[str, Any] = {
    "anyOf": [_CALL_EXPR_BIND_TERM_SCHEMA, _CONTROL_TERM_SCHEMA]
}

SLM_PROGRAM_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["terms"],
    "additionalProperties": False,
    "properties": {
        "assets": {
            "type": "object",
            "maxProperties": 16,
            "additionalProperties": {"type": ["string", "number", "integer", "boolean", "null", "object"]},
        },
        "required_modules": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "terms": {"type": "array", "minItems": 1, "maxItems": 24, "items": _TERM_JSON_SCHEMA},
        "deliverable": {"type": ["string", "null"]},
        "ambiguities": {"type": ["array", "null"], "maxItems": 8, "items": {"type": "string"}},
    },
}

SLM_PROGRAM_TUPLE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["terms"],
    "additionalProperties": False,
    "properties": {
        **SLM_PROGRAM_JSON_SCHEMA["properties"],
        "return_vars": {"type": ["array", "null"], "maxItems": 4, "items": {"type": "string"}},
    },
}

SLM_SYSTEM_PROMPT_TEMPLATE = """\
Convert the user request into a minimal JSON ProgramTerm of 1 or more atomic steps (use 1 step when a single operation satisfies the request).
Loaded modules: {loaded_modules}{available_ops_block}

Output ONLY one valid JSON object with:
- "assets": object mapping short key to every concrete input or output file path or URI verbatim from the user text (ONLY paths with file extensions or / : separators; NEVER put plain IDs, tags, or generic nouns in assets; use {{}} if none).
- "required_modules": list of library/package names ONLY when the user explicitly writes "using X" or "in library X" (verbatim, even if NOT in Loaded modules); otherwise [].
- "terms": list with ONE term per action clause in the user text in order (keep each action together with all its quoted tags and parameters in ONE term rather than splitting an action and its parameter into two terms; if candidate operations are listed above, decompose directly at their operation granularity; emit ONLY steps explicitly requested by the user — ignore unrelated operations in Loaded modules and never add extra calls for unrequested tools; if the user request asks for a single operation or calculation, output ONLY 1 term; when the user asks for the same operation across multiple items or combinations, emit one term per combination; order lifecycle steps chronologically: initialize/open before use, and release/finalize resources only at the end; when using kind="loop" or kind="branch", provide both a non-empty "condition" and a non-empty "body" list of child terms; NEVER invent extra summary/output/return/teardown steps not stated by the user, NEVER merge two separate action verbs into one term, NEVER duplicate the same operation twice, and NEVER omit any final output, export, cleanup, or teardown step stated by the user). Each term has:
  - "id": "n1", "n2", ...
  - "kind": "call" (default for any API/library/action step); use "expr" ONLY for inline expressions (arithmetic, indexing, comparison, len, lambda) over pre-bound context variables or earlier step outputs with "expr": "<expression>" (NEVER answer a standalone request with a constant, trivia value, or None — use "kind": "call" for any requested operation), "bind" for aliasing a pre-bound variable without emitting a runtime call, or "loop"/"branch" with nested "body"/"else_body" for explicit iteration/conditionals
  - "intent": short neutral description of that single operation
  - "module_hint": matching name from Loaded modules (or explicitly requested library name if not loaded, or null if uncertain)
  - "inputs": list of ONLY earlier term "outputs" names or "assets" keys used by this step (every "assets" key MUST be referenced in "inputs")
  - "outputs": list of 1 short output variable name produced by this step (fresh name distinct from inputs)
  - "params": object containing EVERY explicitly stated number, quantity with physical measurement unit verbatim when stated (e.g. "2.5 kg", "40 cm"), quoted tag/string, or tuple from that clause; preserve numbers verbatim when unitless; NEVER invent unstated parameters
- "deliverable": graph sink annotation naming the existing step output variable to return (or null); NEVER create an extra leaf step solely to return, print, or output an earlier step's result
- "ambiguities": list of ambiguity reasons (or [])"""

def _build_minimal_schema_exemplars() -> List[Dict[str, str]]:
    """Minimal neutral schema-format fallback exemplars when no live universe bank is supplied."""
    return [
        {
            "role": "user",
            "content": 'mod_a: op_1("asset_in", k1="A1", dims=(4, 8)) -> op_2(k2=2.0) -> op_3("asset_out")',
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "assets": {"src": "asset_in", "dst": "asset_out"},
                    "required_modules": ["mod_a"],
                    "terms": [
                        {
                            "id": "n1",
                            "intent": "op_1",
                            "module_hint": "mod_a",
                            "inputs": ["src"],
                            "outputs": ["v1"],
                            "params": {"k1": "A1", "dims": [4, 8]},
                        },
                        {
                            "id": "n2",
                            "intent": "op_2",
                            "module_hint": "mod_a",
                            "inputs": ["v1"],
                            "outputs": ["v2"],
                            "params": {"k2": 2.0},
                        },
                        {
                            "id": "n3",
                            "intent": "op_3",
                            "module_hint": "mod_a",
                            "inputs": ["v2", "dst"],
                            "outputs": ["v3"],
                            "params": {},
                        },
                    ],
                    "deliverable": "v3",
                    "ambiguities": [],
                }
            ),
        },
        {
            "role": "user",
            "content": 'op_k(k1="t1", k2=3.5)',
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "assets": {},
                    "required_modules": [],
                    "terms": [
                        {
                            "id": "n1",
                            "intent": "op_k",
                            "module_hint": None,
                            "inputs": [],
                            "outputs": ["r1"],
                            "params": {"k1": "t1", "k2": 3.5},
                        }
                    ],
                    "deliverable": "r1",
                    "ambiguities": [],
                }
            ),
        },
    ]


SLM_FEW_SHOT_MESSAGES: List[Dict[str, str]] = _build_minimal_schema_exemplars()

_SCHEMA_BINDER_SYSTEM_PROMPT = """\
You extract concrete parameter values from the user request into typed operation slots.
Rules:
1. Return ONLY a valid JSON object mapping each step id to an object of slot bindings.
2. Output null for ANY slot whose value is NOT explicitly stated in the user request — NEVER guess, invent, or fill defaults yourself.
3. For boolean slots whose value is stated in the request, output {"value": true|false, "span": "<exact verbatim substring>"}; for all other stated slots, output the typed value directly.
4. If a slot shows a unit (e.g. unit="kg") and the user request states a quantity with a unit (e.g. "2500 g"), copy that quantity string verbatim (e.g. "2500 g").
5. For fixed-arity N-tuple slots marked isotropic when a single scalar value v is stated, broadcast it as [v, ..., v] of length N.
6. Only bind a parameter to Step nK if the user explicitly specified that value for Step nK itself; NEVER copy parameters from another step or onto teardown steps (output null).
7. For identifier slots, ONLY bind names explicitly named as identifiers or quoted in the user request (otherwise output null)."""

_SCHEMA_BINDER_ESTIMATE_SYSTEM_PROMPT = """\
You extract concrete parameter values from the user request into typed operation slots.
Rules:
1. Return ONLY a valid JSON object mapping each step id to an object of slot bindings.
2. For boolean slots whose value is stated in the request, output {"value": true|false, "span": "<exact verbatim substring>"}; for all other stated slots, output the typed value directly.
3. ONLY for slots marked `required` (no default value) omitted from the user request, propose a carrier- and constraint-valid value (for boolean slots, set "span" to the closest relevant phrase). NEVER invent filenames, URLs, or asset paths (output null if omitted).
4. For optional slots with defaults, output null unless explicitly stated in the user request.
5. For fixed-arity N-tuple slots marked isotropic when a single scalar value v is stated, broadcast it as [v, ..., v] of length N.
6. Only bind a parameter to Step nK if relevant to Step nK itself; NEVER copy unrelated parameters onto teardown steps."""

_SCHEMA_BINDER_SCHEMA_AWARE_SYSTEM_PROMPT = """\
You extract concrete parameter values from the user request into typed operation slots.
Rules:
1. Return ONLY a valid JSON object mapping each step id to an object of slot bindings.
2. Output null for ANY slot whose value is NOT explicitly stated in the user request — NEVER guess, invent, or fill defaults yourself.
3. Output the typed value directly for every stated slot (including true or false directly for boolean slots — do NOT wrap booleans in objects).
4. If a slot shows a unit (e.g. unit="kg") and the user request states a quantity with a unit (e.g. "2500 g"), copy that quantity string verbatim (e.g. "2500 g").
5. For fixed-arity N-tuple slots marked isotropic when a single scalar value v is stated, broadcast it as [v, ..., v] of length N.
6. Only bind a parameter to Step nK if the user explicitly specified that value for Step nK itself; NEVER copy parameters from another step or onto teardown steps (output null).
7. For identifier slots, ONLY bind names explicitly named as identifiers or quoted in the user request (otherwise output null).
8. When a slot description specifies canonical option labels, codes, or formatting examples (e.g. short option names, ISO codes, or clean entity names without leading prepositions), normalize the user's stated value to that canonical form while remaining faithful to the user request.
9. Directly derived values implied by explicit wording in the user request (e.g. worded numbers like "two" -> 2, relative counts/dates like "next month" -> 1, or canonicalized forms of a stated phrase per Rule 8) are grounded prompt-derived values — return {"value": <typed_value>, "span": "<exact verbatim substring from prompt>"} (or put the exact verbatim substring in optional "_evidence") rather than outputting null.
10. Whenever a numeric slot value must be computed by arithmetic strictly from numbers explicitly stated in the prompt (e.g. area = width * height - exclusion), put the computed number in the slot AND record the pure arithmetic expression using ONLY numbers from the prompt in optional "_derivation": {"<slot>": "<expr>"}."""

_SCHEMA_BINDER_SCHEMA_AWARE_ESTIMATE_SYSTEM_PROMPT = """\
You extract concrete parameter values from the user request into typed operation slots.
Rules:
1. Return ONLY a valid JSON object mapping each step id to an object of slot bindings.
2. Output the typed value directly for every stated slot (including true or false directly for boolean slots — do NOT wrap booleans in objects).
3. ONLY for slots marked `required` (no default value) omitted from the user request, propose a carrier- and constraint-valid value. NEVER invent filenames, URLs, or asset paths (output null if omitted).
4. For optional slots with defaults, output null unless explicitly stated in the user request.
5. For fixed-arity N-tuple slots marked isotropic when a single scalar value v is stated, broadcast it as [v, ..., v] of length N.
6. Only bind a parameter to Step nK if relevant to Step nK itself; NEVER copy unrelated parameters onto teardown steps.
7. When a slot description specifies canonical option labels, codes, or formatting examples (e.g. short option names, ISO codes, or clean entity names without leading prepositions), normalize the user's stated value to that canonical form while remaining faithful to the user request.
8. Bind optional boolean slots to true or false whenever the prompt contains explicit affirmative or negative wording for that option, rather than leaving them null or inverting polarity.
9. Directly derived values implied by explicit wording in the user request (e.g. worded numbers like "two" -> 2, relative counts/dates like "next month" -> 1, or canonicalized forms of a stated phrase per Rule 7) are grounded prompt-derived values — return {"value": <typed_value>, "span": "<exact verbatim substring from prompt>"} (or put the exact verbatim substring in optional "_evidence") rather than estimating from scratch.
10. Whenever a numeric slot value must be computed by arithmetic strictly from numbers explicitly stated in the prompt (e.g. area = width * height - exclusion), put the computed number in the slot AND record the pure arithmetic expression using ONLY numbers from the prompt in optional "_derivation": {"<slot>": "<expr>"}."""


@dataclass
class FrontendCompileResult:
    ok: bool
    term: Optional[ProgramTerm]
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    error_code: Optional[str] = None
    decomposition_depth: int = 0


@dataclass
class SchemaBindResult:
    program: ProgramTerm
    warnings: List[str] = field(default_factory=list)
    invoked: bool = False


def _is_currency_char(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch) == "Sc"


def _extract_prompt_numbers(raw_prompt: str) -> List[float]:
    """Scan numeric literals (including thousands commas, currency, %, and scientific notation)."""
    s = str(raw_prompt or "")
    n = len(s)
    nums: List[float] = []
    i = 0
    while i < n:
        ch = s[i]
        is_unary_sign = (
            ch in ("+", "-")
            and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_"))
            and (
                (i + 1 < n and (s[i + 1].isdigit() or (s[i + 1] == "." and i + 2 < n and s[i + 2].isdigit())))
                or (
                    i + 2 < n
                    and _is_currency_char(s[i + 1])
                    and (s[i + 2].isdigit() or (s[i + 2] == "." and i + 3 < n and s[i + 3].isdigit()))
                )
            )
        )
        is_start_digit = ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit())
        if is_start_digit and i > 0 and (s[i - 1].isalpha() or s[i - 1] == "_"):
            if not (s[i - 1] in ("x", "X") and i >= 2 and s[i - 2].isdigit()):
                while i < n and (s[i].isalnum() or s[i] == "_"):
                    i += 1
                continue
        if not (is_unary_sign or is_start_digit):
            i += 1
            continue

        start = i
        if is_unary_sign:
            i += 1
            if i < n and _is_currency_char(s[i]):
                i += 1
        while i < n and s[i].isdigit():
            i += 1
            # Consume grouped ",ddd" thousands separators cleanly without merging comma lists like "1, 2"
            while (
                i + 3 < n
                and s[i] == ","
                and s[i + 1 : i + 4].isdigit()
                and (i + 4 == n or not s[i + 4].isdigit())
            ):
                i += 4
        if i < n and s[i] == "." and i + 1 < n and s[i + 1].isdigit():
            i += 1
            while i < n and s[i].isdigit():
                i += 1
        if i < n and s[i] in ("e", "E"):
            exp_i = i + 1
            if exp_i < n and s[exp_i] in ("+", "-"):
                exp_i += 1
            if exp_i < n and s[exp_i].isdigit():
                i = exp_i
                while i < n and s[i].isdigit():
                    i += 1

        tok = "".join(c for c in s[start:i] if not _is_currency_char(c) and c != ",")
        try:
            fval = float(tok)
            if math.isfinite(fval):
                nums.append(fval)
                if i < n and s[i] == "%":
                    nums.append(fval / 100.0)
        except ValueError:
            pass

    return nums


def _contains_bounded_token(haystack_low: str, needle_low: str) -> bool:
    """Return True iff `needle_low` occurs in `haystack_low` with non-alnum/underscore boundaries."""
    if not needle_low or not haystack_low:
        return False
    start = 0
    n_len = len(needle_low)
    h_len = len(haystack_low)
    while True:
        idx = haystack_low.find(needle_low, start)
        if idx == -1:
            return False
        left_ok = idx == 0 or not (haystack_low[idx - 1].isalnum() or haystack_low[idx - 1] == "_")
        end = idx + n_len
        right_ok = end == h_len or not (haystack_low[end].isalnum() or haystack_low[end] == "_")
        if left_ok and right_ok:
            return True
        start = idx + 1


def _unit_token_in_prompt(prompt_low: str, ut_l: str) -> bool:
    """Return True iff unit token `ut_l` appears bounded or immediately attached after a digit in `prompt_low`."""
    if not ut_l or not prompt_low:
        return False
    if len(ut_l) > 2:
        return ut_l in prompt_low
    if _contains_bounded_token(prompt_low, ut_l):
        return True
    start = 0
    u_len = len(ut_l)
    h_len = len(prompt_low)
    while True:
        idx = prompt_low.find(ut_l, start)
        if idx == -1:
            return False
        end = idx + u_len
        if idx > 0 and prompt_low[idx - 1].isdigit() and (
            end == h_len or not (prompt_low[end].isalnum() or prompt_low[end] == "_")
        ):
            return True
        start = idx + 1


def _is_syntactically_grounded_identifier(
    v_str: str,
    raw_prompt: str,
    *,
    known_identifiers: Optional[Iterable[str]] = None,
) -> bool:
    """
    Verify via syntactic cues or known schema identifiers that `v_str` is an explicitly
    grounded identifier in `raw_prompt`.
    """
    clean = v_str.strip()
    if not clean or not raw_prompt:
        return False
    prompt_low = raw_prompt.lower()
    v_low = clean.lower()
    if known_identifiers:
        known_low = {str(k).strip().lower() for k in known_identifiers if str(k).strip()}
        if v_low in known_low and _contains_bounded_token(prompt_low, v_low):
            return True
    if f'"{v_low}"' in prompt_low or f"'{v_low}'" in prompt_low or f"`{v_low}`" in prompt_low:
        return True
    if "_" in clean or any(ch.isdigit() for ch in clean):
        return _contains_bounded_token(prompt_low, v_low)
    if any(ch.isupper() for ch in clean):
        return _contains_bounded_token(raw_prompt, clean)
    return False


def _canonicalize_enum_value(val: Any, enum_values: Iterable[Any]) -> Any:
    """
    Delegate enum canonicalization (scalar or sequence of enums) to single-source `schema.validate_enum_slot_value`.
    """
    eval_list = [ev for ev in (enum_values or ()) if ev is not None]
    if not eval_list:
        return val
    if isinstance(val, (list, tuple)):
        return type(val)(_canonicalize_enum_value(item, eval_list) for item in val)
    ok, canon = validate_enum_slot_value(val, eval_list)
    return canon if ok else val


def _enum_variants_for_grounding(v_str: str, enum_values: Iterable[Any]) -> Set[str]:
    """Collect schema-driven lowercase variants for matching an enum literal in prompt text."""
    v_low = v_str.strip().lower()
    variants: Set[str] = {v_low}
    v_norm = " ".join(v_low.replace("_", " ").replace("-", " ").split())
    if v_norm:
        variants.add(v_norm)
    canonical = _canonicalize_enum_value(v_str, enum_values)
    c_low = str(canonical).strip().lower()
    c_norm = " ".join(c_low.replace("_", " ").replace("-", " ").split())
    for base in (v_low, v_norm, c_low, c_norm):
        if not base:
            continue
        variants.add(base)
        variants.add(base.replace(" ", "_"))
        variants.add(base.replace(" ", "-"))
    return {x for x in variants if x}


def _slot_bool_grounded_in_prompt(value: bool, slot_name: str, prompt_low: str) -> bool:
    """Symmetrically check whether a boolean slot is grounded by 'true'/'false', slot name, or shared root prefix."""
    if _contains_bounded_token(prompt_low, "true" if value else "false"):
        return True
    if slot_name:
        if _slot_name_in_prompt(slot_name, prompt_low):
            return True
        slot_segs = [s for s in _identifier_segments(slot_name, min_len=5) if s.isalpha()]
        if slot_segs:
            prompt_words: List[str] = []
            cur_w: List[str] = []
            for ch in prompt_low:
                if ch.isalpha():
                    cur_w.append(ch)
                elif cur_w:
                    if len(cur_w) >= 5:
                        prompt_words.append("".join(cur_w))
                    cur_w.clear()
            if len(cur_w) >= 5:
                prompt_words.append("".join(cur_w))
            for seg in slot_segs:
                for pw in prompt_words:
                    min_len = min(len(seg), len(pw))
                    need = max(5, int(0.75 * min_len))
                    lcp = 0
                    while lcp < min_len and seg[lcp] == pw[lcp]:
                        lcp += 1
                    if lcp >= need:
                        return True
    return False


def _normalize_span_text(text: str) -> str:
    """Normalize punctuation and whitespace while preserving non-ASCII symbols for grounded span matching."""
    chars: List[str] = []
    for ch in str(text or "").lower():
        if ch.isalnum() or (ord(ch) > 127 and not ch.isspace()):
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def _is_span_in_prompt(span: Any, raw_prompt: str) -> bool:
    """Verify language-agnostically that `span` appears verbatim (case/punctuation-normalized) in `raw_prompt`."""
    if not isinstance(span, str) or not raw_prompt:
        return False
    s_raw = span.strip()
    if not s_raw:
        return False
    if s_raw.lower() in raw_prompt.lower():
        if len(s_raw) <= 2 and s_raw.isalnum() and s_raw.isascii():
            return _contains_bounded_token(raw_prompt.lower(), s_raw.lower())
        return True
    norm_s = _normalize_span_text(s_raw)
    norm_p = _normalize_span_text(raw_prompt)
    if not norm_s or not norm_p:
        return False
    if len(norm_s) <= 2 and norm_s.isalnum() and norm_s.isascii():
        return _contains_bounded_token(norm_p, norm_s)
    if norm_s.isascii():
        return f" {norm_s} " in f" {norm_p} "
    return norm_s in norm_p


def _is_grounded_in_prompt(
    value: Any,
    raw_prompt: str,
    *,
    unit_algebra: Any = None,
    slot_unit: Optional[str] = None,
    require_syntactic_identifier: bool = False,
    allow_normalized_span: bool = False,
    slot_name: Optional[str] = None,
    enum_values: Optional[Iterable[Any]] = None,
    known_identifiers: Optional[Iterable[str]] = None,
    _prompt_nums: Optional[List[float]] = None,
) -> bool:
    """Verify that `value` is grounded in `raw_prompt` (exact numeric or unit-quantity match)."""
    if value is None or not raw_prompt:
        return False
    prompt_low = raw_prompt.lower()
    if isinstance(value, bool):
        return _slot_bool_grounded_in_prompt(value, str(slot_name or ""), prompt_low)

    prompt_nums = _prompt_nums if _prompt_nums is not None else _extract_prompt_numbers(raw_prompt)
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return False
        return any(abs(fval - pn) <= 1e-9 for pn in prompt_nums)

    if isinstance(value, str):
        v_str = value.strip()
        if not v_str:
            return False
        if slot_unit and unit_algebra is not None:
            parsed_q = unit_algebra.parse_quantity(v_str)
            if parsed_q is not None:
                q_num, q_unit = parsed_q
                if any(abs(q_num - pn) <= 1e-9 for pn in prompt_nums):
                    if q_unit is None:
                        return True
                    u_spec = unit_algebra.resolve_unit(q_unit)
                    unit_tokens = [q_unit]
                    if u_spec is not None:
                        sym = str(get_attr(u_spec, "symbol", "") or "").strip()
                        if sym:
                            unit_tokens.append(sym)
                        for al in (get_attr(u_spec, "aliases", None) or ()):
                            al_s = str(al or "").strip()
                            if al_s:
                                unit_tokens.append(al_s)
                    for utok in unit_tokens:
                        if _unit_token_in_prompt(prompt_low, utok.lower()):
                            return True
                    return False
        if require_syntactic_identifier:
            return _is_syntactically_grounded_identifier(
                v_str, raw_prompt, known_identifiers=known_identifiers
            )
        if v_str.replace(",", "").replace("-", "").replace(".", "").isdigit():
            try:
                f_str = float(v_str.replace(",", ""))
                if math.isfinite(f_str) and any(abs(f_str - pn) <= 1e-9 for pn in prompt_nums):
                    return True
            except ValueError:
                pass
        v_low = v_str.lower()
        if len(v_low) <= 4 and v_low.isalnum() and v_low.isascii():
            if _contains_bounded_token(prompt_low, v_low):
                return True
        elif v_low in prompt_low:
            return True
        if TemporalAlgebra.is_date_grounded_in_prompt(v_str, raw_prompt):
            return True
        norm_sep_v = _normalize_span_text(v_str)
        if norm_sep_v and len(norm_sep_v) > 2 and any(ch in v_str for ch in "_-"):
            if f" {norm_sep_v} " in f" {_normalize_span_text(raw_prompt)} ":
                return True
        if allow_normalized_span:
            norm_v = _normalize_span_text(v_str)
            norm_p = _normalize_span_text(raw_prompt)
            if norm_v and norm_p:
                if (len(norm_v) > 2 or not norm_v.isalnum()) and norm_v in norm_p:
                    return True
                v_toks = norm_v.split()
                if len(v_toks) >= 2 and all(
                    (len(t) >= 2 or any(ord(c) > 127 or c.isdigit() for c in t)) for t in v_toks
                ):
                    if all(
                        (_contains_bounded_token(norm_p, t) if t.isascii() else (t in norm_p))
                        for t in v_toks
                    ):
                        return True
        if enum_values:
            for evar in _enum_variants_for_grounding(v_str, enum_values):
                if len(evar) <= 2 and evar.isalnum():
                    if _contains_bounded_token(prompt_low, evar):
                        return True
                elif evar in prompt_low:
                    return True
        return False

    if isinstance(value, (list, tuple)):
        return bool(value) and all(
            _is_grounded_in_prompt(
                item,
                raw_prompt,
                unit_algebra=unit_algebra,
                slot_unit=slot_unit,
                require_syntactic_identifier=require_syntactic_identifier,
                allow_normalized_span=allow_normalized_span,
                slot_name=slot_name,
                enum_values=enum_values,
                known_identifiers=known_identifiers,
                _prompt_nums=prompt_nums,
            )
            for item in value
        )
    if isinstance(value, dict):
        non_null_items = [(k, v) for k, v in value.items() if v is not None]
        return bool(non_null_items) and all(
            _is_grounded_in_prompt(
                v_item,
                raw_prompt,
                unit_algebra=unit_algebra,
                slot_unit=slot_unit,
                require_syntactic_identifier=require_syntactic_identifier,
                allow_normalized_span=allow_normalized_span,
                slot_name=str(k_item),
                enum_values=None,
                known_identifiers=known_identifiers,
                _prompt_nums=prompt_nums,
            )
            for k_item, v_item in non_null_items
        )
    return False


def _is_schema_documented_grounded(
    value: Any,
    raw_prompt: str,
    slot_desc: str,
    *,
    unit_algebra: Any = None,
    slot_unit: Optional[str] = None,
    slot_name: Optional[str] = None,
    enum_values: Optional[Iterable[Any]] = None,
    known_identifiers: Optional[Iterable[str]] = None,
    prompt_nums: Optional[List[float]] = None,
) -> bool:
    """Accept required option strings documented in `slot_desc` when prompt tokens corroborate them."""
    if not raw_prompt or not slot_desc:
        return False
    items = list(value) if isinstance(value, (list, tuple)) else ([value] if isinstance(value, str) else [])
    if not items or not all(isinstance(x, str) and x.strip() for x in items):
        return False
    desc_low = str(slot_desc).lower()
    desc_norm = _normalize_span_text(desc_low)
    norm_p = _normalize_span_text(raw_prompt)
    if not norm_p:
        return False
    p_tokens = set(norm_p.split())
    for item in items:
        if _is_grounded_in_prompt(
            item,
            raw_prompt,
            unit_algebra=unit_algebra,
            slot_unit=slot_unit,
            allow_normalized_span=True,
            slot_name=slot_name,
            enum_values=enum_values,
            known_identifiers=known_identifiers,
            _prompt_nums=prompt_nums,
        ):
            continue
        item_low = item.strip().lower()
        item_norm = _normalize_span_text(item_low)
        in_desc = (item_low in desc_low) or (bool(item_norm) and len(item_norm) >= 3 and item_norm in desc_norm)
        if not in_desc:
            return False
        item_toks = [
            tok for tok in item_norm.split()
            if len(tok) >= 3 or any(ord(c) > 127 for c in tok)
        ]
        if not item_toks:
            return False
        matched_prompt = any(
            (
                (tok in p_tokens)
                or (
                    len(tok) >= 4
                    and any(len(pt) >= 4 and (pt.startswith(tok) or tok.startswith(pt)) for pt in p_tokens)
                )
            )
            if tok.isascii()
            else (tok in norm_p)
            for tok in item_toks
        )
        if not matched_prompt:
            return False
    return True


def _has_valid_file_extension(seg: str) -> bool:
    """Return True iff `seg` ends with a valid non-numeric file extension (`stem.ext`)."""
    if "." not in seg or ":" in seg:
        return False
    stem, ext = seg.rsplit(".", 1)
    if not stem or stem.replace(".", "").isdigit():
        return False
    return 1 <= len(ext) <= 6 and ext[0].isascii() and ext[0].isalpha() and ext.isalnum()


def _is_path_or_uri_shape(s: str) -> bool:
    """Return True only if `s` has concrete URI, directory-path, or filename.ext shape (excluding IDs like 2022/AL2562 and bare punctuation)."""
    if not s or any(ch.isspace() for ch in s):
        return False
    if not any(ch.isalnum() for ch in s):
        return False
    if s.replace(".", "", 1).replace("-", "", 1).isdigit():
        return False
    if "://" in s:
        scheme = s.split("://", 1)[0]
        return bool(scheme) and scheme[0].isascii() and scheme[0].isalpha() and all(
            ch.isalnum() or ch in "+-." for ch in scheme
        )
    if (
        len(s) >= 3
        and s.startswith(":")
        and s.endswith(":")
        and s[1:-1].replace("_", "").replace("-", "").isalnum()
    ):
        return True
    if ":" in s and not (len(s) >= 2 and s[1] == ":"):
        scheme, rest = s.split(":", 1)
        if (
            len(scheme) >= 2
            and scheme[0].isascii()
            and scheme[0].isalpha()
            and all(ch.isalnum() or ch in "+-." for ch in scheme)
            and any(mark in rest for mark in ("/", "\\", ".", "?", "="))
        ):
            return True
    if len(s) >= 3 and s[0].isascii() and s[0].isalpha() and s[1] == ":" and s[2] in ("/", "\\"):
        return any(ch.isalnum() for ch in s[3:])
    if "/" in s or "\\" in s:
        if s.startswith(("/", "./", "../", "~/", "\\")):
            rest = s
            while rest.startswith(("./", "../", "~/")):
                if rest.startswith("./"):
                    rest = rest[2:]
                elif rest.startswith("../"):
                    rest = rest[3:]
                elif rest.startswith("~/"):
                    rest = rest[2:]
            rest = rest.lstrip("/\\")
            return bool(rest) and any(ch.isalnum() for ch in rest)
        if s.count("/") + s.count("\\") >= 2:
            return True
        last_seg = s.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        return _has_valid_file_extension(last_seg)
    return _has_valid_file_extension(s)


def _is_concrete_external_asset(value: Any, raw_prompt: str) -> bool:
    """Return True iff `value` is a concrete file path/URI with separator/extension grounded in `raw_prompt`."""
    if not isinstance(value, str):
        return False
    v_str = value.strip()
    return bool(v_str) and (v_str.lower() in raw_prompt.lower()) and _is_path_or_uri_shape(v_str)


def _looks_like_untagged_path_param(val: Any, raw_prompt: str) -> bool:
    """Return True iff flat string `val` in node params is an unquoted/path-shaped external asset in `raw_prompt`."""
    return _is_concrete_external_asset(val, raw_prompt)


def _extract_prompt_assets(raw_prompt: str) -> List[str]:
    """Deterministically extract quoted or path-separated external asset strings grounded in `raw_prompt`."""
    text = str(raw_prompt or "")
    if not text:
        return []
    candidates: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ('"', "'", "`"):
            end = text.find(ch, i + 1)
            if end != -1 and end - i - 1 <= 160:
                span = text[i + 1 : end].strip()
                if span and _is_concrete_external_asset(span, text):
                    candidates.append(span)
                i = end + 1
                continue
        i += 1
    for raw_tok in text.split():
        tok = raw_tok.strip(".,;:!?)\"'`[](){}")
        if not tok:
            continue
        if ("/" in tok or "\\" in tok or "://" in tok) and _is_concrete_external_asset(tok, text):
            candidates.append(tok)
    dedup: List[str] = []
    seen_l: Set[str] = set()
    for c in candidates:
        cl = c.lower()
        if cl not in seen_l:
            seen_l.add(cl)
            dedup.append(c)
    return dedup


def _ssa_rename_terms(
    terms: List[IntentTerm],
    initial_defined: Set[str],
    deliverable: Optional[str],
) -> Tuple[List[IntentTerm], Optional[str]]:
    """Alpha-rename shadowed sequential output variables so each term symbol is strictly SSA-unique."""

    def _rename_block(
        term_list: List[IntentTerm],
        block_defined: Set[str],
        block_remap: Dict[str, str],
    ) -> Tuple[List[IntentTerm], Set[str], Dict[str, str]]:
        cur_defined = set(block_defined)
        cur_remap = dict(block_remap)
        out_terms: List[IntentTerm] = []

        for term in term_list:
            new_inputs = [cur_remap.get(inp, inp) for inp in term.inputs]
            mapped_in_set = set(new_inputs)
            pre_defined = set(cur_defined)
            else_remap = dict(cur_remap)

            if term.kind in ("loop", "branch"):
                block_scope_def = pre_defined | {term.id}
                new_body = term.body
                if term.body:
                    body_def = set(block_scope_def)
                    if term.kind == "loop":
                        cond = str(term.condition or "").strip()
                        for sep in (" in ", " of "):
                            if sep in cond:
                                lhs = cond.split(sep, 1)[0].strip()
                                if lhs.startswith("for "):
                                    lhs = lhs[4:].strip()
                                if lhs.isidentifier():
                                    body_def.add(lhs)
                                break
                    new_body, _, _ = _rename_block(term.body, body_def, cur_remap)

                new_else = term.else_body
                if term.else_body:
                    new_else, _, _ = _rename_block(term.else_body, block_scope_def, else_remap)

                for out_sym in term.outputs:
                    cur_defined.add(out_sym)
                    cur_remap.setdefault(out_sym, out_sym)
                cur_defined.add(term.id)
                out_terms.append(
                    term.model_copy(
                        update={
                            "inputs": new_inputs,
                            "body": new_body,
                            "else_body": new_else,
                        }
                    )
                )
                continue

            new_outputs: List[str] = []
            pending_remaps: Dict[str, str] = {}
            for out_sym in term.outputs:
                if out_sym in cur_defined or out_sym in mapped_in_set or out_sym == term.id:
                    cand = f"{out_sym}_{term.id}"
                    suffix = 2
                    while cand in cur_defined or cand in mapped_in_set or cand == term.id:
                        cand = f"{out_sym}_{term.id}_{suffix}"
                        suffix += 1
                    fresh = cand
                else:
                    fresh = out_sym
                new_outputs.append(fresh)
                cur_defined.add(fresh)
                pending_remaps[out_sym] = fresh

            cur_defined.add(term.id)
            cur_remap.update(pending_remaps)
            out_terms.append(
                term.model_copy(
                    update={
                        "inputs": new_inputs,
                        "outputs": new_outputs,
                    }
                )
            )

        return out_terms, cur_defined, cur_remap

    renamed_terms, _, top_remap = _rename_block(terms, set(initial_defined), {})
    new_deliv = top_remap.get(deliverable, deliverable) if deliverable is not None else None
    return renamed_terms, new_deliv


def _normalize_param(
    raw_val: Any,
    raw_prompt: str,
    param_key: str,
    warnings: List[str],
    force_class: Optional[str] = None,
) -> TermArg:
    """Normalize raw JSON param/asset while strictly checking prompt grounding (without stripping unit suffixes)."""
    valid_classes = ("literal", "external_asset", "identifier", "enum", "expr")
    valid_provs = ("prompt", "prompt_derived", "schema_closed", "estimated", "default", "missing")

    if isinstance(raw_val, dict) and any(k in raw_val for k in ("value", "provenance", "value_class")):
        raw_cls = str(raw_val.get("value_class") or force_class or "literal").strip().lower()
        v_cls = raw_cls if raw_cls in valid_classes else "literal"
        if force_class in valid_classes:
            v_cls = force_class
        raw_prov = str(raw_val.get("provenance") or "").strip().lower()
        val = raw_val.get("value")
    else:
        v_cls = force_class if (force_class in valid_classes) else "literal"
        raw_prov = ""
        val = raw_val

    if v_cls == "external_asset":
        if raw_prov == "missing" or val is None or (isinstance(val, str) and not val.strip()):
            return TermArg(value=None, provenance="missing", value_class="external_asset")
        if not _is_concrete_external_asset(val, raw_prompt):
            warnings.append(f"Downgraded ungrounded external_asset '{param_key}'={val!r} to missing")
            return TermArg(value=None, provenance="missing", value_class="external_asset")
        return TermArg(value=str(val).strip(), provenance="prompt", value_class="external_asset")

    if raw_prov == "missing" or val is None:
        return TermArg(value=None, provenance="missing", value_class=v_cls)

    grounded = _is_grounded_in_prompt(val, raw_prompt, slot_name=param_key)
    if raw_prov == "prompt" and not grounded:
        warnings.append(f"Downgraded ungrounded parameter '{param_key}'={val!r} from prompt to estimated.")
        prov = "estimated"
    elif raw_prov in valid_provs:
        prov = raw_prov
    else:
        prov = "prompt" if grounded else "estimated"

    return TermArg(value=val, provenance=prov, value_class=v_cls)


def _sanitize_output_ident(raw_out: str, fallback: str) -> str:
    """Coerce an arbitrary string into a valid non-empty identifier."""
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(raw_out or "")).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    backend = get_active_language_backend()
    reserved = set(backend.reserved_keywords) | set(backend.bool_literals) | {backend.null_literal}
    if cleaned in reserved:
        return fallback
    return cleaned if cleaned.isidentifier() else fallback


def _build_intent_term(
    raw_term: Dict[str, Any],
    idx_hint: str,
    raw_prompt: str,
    assets_out: Dict[str, TermArg],
    warnings: List[str],
    grounded_val_to_key: Optional[Dict[str, str]] = None,
    output_remap: Optional[Dict[str, str]] = None,
) -> IntentTerm:
    val_to_key = grounded_val_to_key if grounded_val_to_key is not None else {}
    term_id_raw = str(raw_term.get("id") or f"n{idx_hint}").strip() or f"n{idx_hint}"
    if term_id_raw.isdigit():
        term_id = f"n{idx_hint}"
    elif not term_id_raw.isidentifier():
        term_id = _sanitize_output_ident(term_id_raw, f"n{idx_hint}")
    else:
        term_id = term_id_raw
    raw_kind = str(raw_term.get("kind") or "call").strip().lower()
    kind = raw_kind if raw_kind in ("call", "loop", "branch", "expr", "bind") else "call"
    expr_raw = raw_term.get("expr")
    expr_str = str(expr_raw).strip() if isinstance(expr_raw, str) and expr_raw.strip() else None
    if kind == "expr" and not expr_str:
        kind = "call"
    elif kind != "expr":
        expr_str = None
    intent = str(raw_term.get("intent") or raw_term.get("op") or (expr_str if kind == "expr" else "") or "").strip()

    module_hint_raw = raw_term.get("module_hint") or raw_term.get("domain_hint")
    module_hint = str(module_hint_raw).strip() if isinstance(module_hint_raw, str) and module_hint_raw.strip() else None

    raw_inputs = raw_term.get("inputs") or []
    inputs: List[str] = []
    if isinstance(raw_inputs, list):
        for x in raw_inputs:
            if not isinstance(x, str):
                continue
            xs = x.strip()
            if not xs:
                continue
            if output_remap and xs in output_remap:
                xs = output_remap[xs]
            elif xs not in assets_out and xs in val_to_key:
                xs = val_to_key[xs]
            elif xs not in assets_out and _is_concrete_external_asset(xs, raw_prompt):
                a_key = f"{term_id}.in_asset"
                idx_a = 2
                while a_key in assets_out:
                    a_key = f"{term_id}.in_asset_{idx_a}"
                    idx_a += 1
                assets_out[a_key] = TermArg(value=xs, provenance="prompt", value_class="external_asset")
                val_to_key[xs] = a_key
                warnings.append(f"Registered inline asset input {xs!r} on term '{term_id}' as asset '{a_key}'.")
                xs = a_key
            inputs.append(xs)

    raw_outputs = raw_term.get("outputs") or []
    outputs: List[str] = []
    if isinstance(raw_outputs, list):
        for out_i, raw_out in enumerate(raw_outputs, start=1):
            if not isinstance(raw_out, str):
                continue
            o = raw_out.strip()
            if not o:
                continue
            fallback_sym = f"{term_id}_out" if out_i == 1 and f"{term_id}_out" not in outputs else f"{term_id}_out_{out_i}"
            if o in val_to_key:
                a_key = val_to_key[o]
                if a_key not in inputs:
                    inputs.append(a_key)
                safe_out = fallback_sym
                if output_remap is not None:
                    output_remap[o] = safe_out
                warnings.append(f"Replaced asset output name {o!r} on term '{term_id}' with '{safe_out}'.")
                outputs.append(safe_out)
            elif _is_concrete_external_asset(o, raw_prompt):
                a_key = f"{term_id}.out_path"
                idx_a = 2
                while a_key in assets_out:
                    a_key = f"{term_id}.out_path_{idx_a}"
                    idx_a += 1
                assets_out[a_key] = TermArg(value=o, provenance="prompt", value_class="external_asset")
                val_to_key[o] = a_key
                if a_key not in inputs:
                    inputs.append(a_key)
                safe_out = fallback_sym
                if output_remap is not None:
                    output_remap[o] = safe_out
                warnings.append(f"Registered inline asset output {o!r} on term '{term_id}' as input asset '{a_key}'.")
                outputs.append(safe_out)
            elif not o.isidentifier():
                safe_out = _sanitize_output_ident(o, fallback_sym)
                if output_remap is not None:
                    output_remap[o] = safe_out
                warnings.append(f"Sanitized invalid output identifier {o!r} on term '{term_id}' to '{safe_out}'.")
                outputs.append(safe_out)
            else:
                outputs.append(o)

    params: Dict[str, TermArg] = {}
    raw_params = raw_term.get("params") or {}
    if isinstance(raw_params, dict):
        if (
            ("provenance" in raw_params or "value_class" in raw_params)
            and set(raw_params.keys()) <= {"value", "provenance", "value_class"}
        ):
            warnings.append(f"Ignored unkeyed parameter envelope in term '{term_id}'.")
            raw_params = {}
        for pk, pv in raw_params.items():
            pk_str = str(pk).strip()
            if not pk_str:
                continue
            if isinstance(pv, str):
                pv_s = pv.strip()
                if pv_s in assets_out:
                    p_norm = assets_out[pv_s]
                elif pv_s in val_to_key or _looks_like_untagged_path_param(pv_s, raw_prompt):
                    p_norm = _normalize_param(pv_s, raw_prompt, pk_str, warnings, force_class="external_asset")
                else:
                    p_norm = _normalize_param(pv, raw_prompt, pk_str, warnings)
            else:
                p_norm = _normalize_param(pv, raw_prompt, pk_str, warnings)
            params[pk_str] = p_norm
            if p_norm.value_class == "external_asset":
                asset_key = f"{term_id}.{pk_str}"
                if p_norm.provenance in PROMPT_PROVENANCES and p_norm.value is not None:
                    v_clean = str(p_norm.value).strip()
                    if v_clean not in val_to_key and asset_key not in assets_out:
                        assets_out[asset_key] = p_norm
                        val_to_key[v_clean] = asset_key
                elif asset_key not in assets_out:
                    assets_out[asset_key] = p_norm

    cond_raw = raw_term.get("condition")
    condition = str(cond_raw).strip() if isinstance(cond_raw, str) and cond_raw.strip() else None

    body_terms: List[IntentTerm] = []
    for bi, b_raw in enumerate(raw_term.get("body") or (), start=1):
        if isinstance(b_raw, dict):
            body_terms.append(_build_intent_term(b_raw, f"{idx_hint}_b{bi}", raw_prompt, assets_out, warnings, val_to_key, output_remap))

    else_terms: List[IntentTerm] = []
    for ei, e_raw in enumerate(raw_term.get("else_body") or (), start=1):
        if isinstance(e_raw, dict):
            else_terms.append(_build_intent_term(e_raw, f"{idx_hint}_e{ei}", raw_prompt, assets_out, warnings, val_to_key, output_remap))

    return IntentTerm(
        id=term_id,
        kind=kind,
        intent=intent,
        module_hint=module_hint,
        inputs=inputs,
        outputs=outputs,
        params=params,
        condition=condition,
        expr=expr_str,
        body=body_terms,
        else_body=else_terms,
    )


def _prune_undefined_inputs(
    terms: List[IntentTerm],
    initial_defined: Set[str],
    warnings: List[str],
) -> List[IntentTerm]:
    """Causal sequential scope projection: drop undefined/forward-cyclic input refs, auto-wire expr/cond free vars."""
    cur_defined = set(initial_defined)
    out: List[IntentTerm] = []
    for term in terms:
        new_inputs = [inp for inp in term.inputs if inp in cur_defined]
        if len(new_inputs) != len(term.inputs):
            dropped = [inp for inp in term.inputs if inp not in cur_defined]
            warnings.append(f"Dropped undefined SLM input reference(s) {dropped} on term '{term.id}'.")
        if term.kind == "expr" and term.expr:
            eres = validate_core_expr(term.expr, cur_defined)
            for fv in eres.free_vars:
                if fv in cur_defined and fv not in new_inputs:
                    new_inputs.append(fv)
        elif term.kind in ("loop", "branch") and term.condition:
            eres_c = validate_core_expr(term.condition, cur_defined)
            for fv in eres_c.free_vars:
                if fv in cur_defined and fv not in new_inputs:
                    new_inputs.append(fv)
        own_syms: Set[str] = ({term.id} if term.id else set()) | {o for o in term.outputs if o}
        body_scope = cur_defined | own_syms
        if term.kind == "loop":
            lv = infer_loop_var(term)
            if lv:
                body_scope = body_scope | {lv}
        new_body = _prune_undefined_inputs(term.body, body_scope, warnings) if term.body else []
        else_scope = cur_defined | ({term.id} if term.id else set())
        new_else = _prune_undefined_inputs(term.else_body, else_scope, warnings) if term.else_body else []
        new_cond = None if (term.kind in ("call", "expr") and term.condition is not None) else term.condition
        if (
            new_inputs != term.inputs
            or new_cond != term.condition
            or term.body
            or term.else_body
        ):
            out.append(
                term.model_copy(
                    update={
                        "inputs": new_inputs,
                        "condition": new_cond,
                        "body": new_body,
                        "else_body": new_else,
                    }
                )
            )
        else:
            out.append(term)
        cur_defined.update(own_syms)
    return out


def _normalize_open_context_scaffolding(
    terms: List[IntentTerm],
    init_ctx: Dict[str, str],
    deliverable: Optional[str],
    target_var: Optional[str],
    warnings: List[str],
    *,
    raw_prompt: str = "",
) -> Tuple[List[IntentTerm], Optional[str]]:
    """
    Sound SSA graph normalization over `IntentTerm` sequences:
    1. Eliminate explicit `kind="bind"` (and zero-input exact symbol alias) terms
       when the referenced symbol is already bound in `init_ctx`.
    2. Common Subexpression Elimination (CSE) over pure calls with identical
       `(intent, canonical_inputs, sorted_prompt_literals)`. Never contracts `f(f(x))`.
    """
    del target_var, raw_prompt
    if len(terms) < 2 and not any(t.kind == "bind" for t in terms):
        return terms, deliverable

    init_syms_l = {str(k).strip().lower(): str(k).strip() for k in (init_ctx or {}) if str(k).strip()}
    pruned: List[IntentTerm] = []
    alias_map: Dict[str, str] = {}
    defined_syms: Set[str] = set(init_syms_l.keys())
    sym_case_map: Dict[str, str] = dict(init_syms_l)

    def _rewrite_inputs(inps: Sequence[str]) -> List[str]:
        if not alias_map or not inps:
            return list(inps)
        out_inps: List[str] = []
        for inp in inps:
            mapped = alias_map.get(inp, inp)
            if mapped not in out_inps:
                out_inps.append(mapped)
        return out_inps

    def _has_ext_asset(t_obj: IntentTerm) -> bool:
        return any(
            pv is not None and str(pv.value_class or "").strip().lower() == "external_asset"
            for pv in (t_obj.params or {}).values()
        )

    def _prompt_nonvar_lits(t_obj: IntentTerm) -> Tuple[Tuple[str, str], ...]:
        inps_l = {str(x).strip().lower() for x in (t_obj.inputs or ())}
        items: List[Tuple[str, str]] = []
        for pk, pv in (t_obj.params or {}).items():
            if (
                pv is None
                or pv.value is None
                or str(pv.provenance or "").strip().lower() not in PROMPT_PROVENANCES
                or str(pv.value_class or "").strip().lower() == "external_asset"
            ):
                continue
            pkl = str(pk).strip().lower()
            if pkl in inps_l:
                continue
            if isinstance(pv.value, str) and pv.value.strip().lower() in init_syms_l:
                continue
            items.append((pkl, repr(pv.value)))
        items.sort()
        return tuple(items)

    def _resolve_bind_target(t_obj: IntentTerm) -> Optional[str]:
        for cand_s in list(t_obj.inputs or ()) + list(t_obj.outputs or ()) + list((t_obj.params or {}).keys()):
            cl = str(cand_s or "").strip().lower()
            if cl in defined_syms:
                return sym_case_map.get(cl, str(cand_s).strip())
        for pv in (t_obj.params or {}).values():
            if pv is not None and isinstance(pv.value, str):
                vl = pv.value.strip().lower()
                if vl in defined_syms:
                    return sym_case_map.get(vl, pv.value.strip())
        return None

    cse_table: Dict[Tuple[str, Tuple[str, ...], Tuple[Tuple[str, str], ...]], str] = {}
    remaining_after_bind = len(terms)
    for t in terms:
        cur_t = t.model_copy(update={"inputs": _rewrite_inputs(t.inputs)}) if t.inputs else t

        if cur_t.kind == "bind" and remaining_after_bind >= 2:
            ref_sym = _resolve_bind_target(cur_t)
            if ref_sym is not None:
                alias_map[cur_t.id] = ref_sym
                for outp in (cur_t.outputs or ()):
                    os_s = str(outp).strip()
                    if os_s:
                        alias_map[os_s] = ref_sym
                remaining_after_bind -= 1
                warnings.append(f"Normalized bind term '{cur_t.id}' to existing symbol '{ref_sym}'.")
                continue

        if (
            cur_t.kind == "call"
            and remaining_after_bind >= 2
            and not cur_t.inputs
            and not _has_ext_asset(cur_t)
            and not _prompt_nonvar_lits(cur_t)
        ):
            exact_init_match: Optional[str] = None
            for sym_cand in list(cur_t.outputs or ()) + [cur_t.id]:
                sl = str(sym_cand or "").strip().lower()
                if sl in init_syms_l:
                    exact_init_match = init_syms_l[sl]
                    break
            if exact_init_match is not None:
                alias_map[cur_t.id] = exact_init_match
                for outp in (cur_t.outputs or ()):
                    os_s = str(outp).strip()
                    if os_s:
                        alias_map[os_s] = exact_init_match
                remaining_after_bind -= 1
                warnings.append(
                    f"Pruned zero-input alias call '{cur_t.id}' for pre-bound '{exact_init_match}'."
                )
                continue

        if cur_t.kind == "call" and not _has_ext_asset(cur_t):
            cse_key = (
                cur_t.intent.strip().lower(),
                tuple(str(x).strip() for x in (cur_t.inputs or ())),
                _prompt_nonvar_lits(cur_t),
            )
            prior_sym = cse_table.get(cse_key)
            if prior_sym is not None:
                alias_map[cur_t.id] = prior_sym
                for outp in (cur_t.outputs or ()):
                    os_s = str(outp).strip()
                    if os_s:
                        alias_map[os_s] = prior_sym
                remaining_after_bind -= 1
                warnings.append(
                    f"Eliminated duplicate SSA expression '{cur_t.id}' via CSE into '{prior_sym}'."
                )
                continue
            primary_out = next((str(o).strip() for o in (cur_t.outputs or ()) if str(o).strip()), cur_t.id)
            cse_table[cse_key] = primary_out

        pruned.append(cur_t)
        for outp in list(cur_t.outputs or ()) + [cur_t.id]:
            os_s = str(outp or "").strip()
            if os_s:
                defined_syms.add(os_s.lower())
                sym_case_map.setdefault(os_s.lower(), os_s)

    if deliverable and deliverable in alias_map:
        deliverable = alias_map[deliverable]
    return pruned, deliverable


def parse_slm_json_to_program_term(
    raw_text: str,
    raw_prompt: str,
    *,
    initial_context: Optional[Dict[str, str]] = None,
    function_name: Optional[str] = None,
    function_params: Iterable[str] = (),
    function_defaults: Optional[Dict[str, Any]] = None,
    target_var: Optional[str] = None,
    return_vars: Iterable[str] = (),
) -> FrontendCompileResult:
    """Parse Stage-1 JSON output into a validated ProgramTerm without heuristic text recovery."""
    warnings: List[str] = []
    data = extract_json_object(str(raw_text or ""))
    if not isinstance(data, dict):
        return FrontendCompileResult(ok=False, term=None, error="SLM output did not contain a valid JSON object.")

    raw_terms = data.get("terms") if "terms" in data else data.get("nodes")
    if not isinstance(raw_terms, list):
        return FrontendCompileResult(ok=False, term=None, error="SLM JSON output missing required 'terms' list.")

    assets_out: Dict[str, TermArg] = {}
    raw_assets = data.get("assets") or {}
    if isinstance(raw_assets, dict):
        for ak, av in raw_assets.items():
            ak_str = str(ak).strip()
            if not ak_str:
                continue
            raw_val = av.get("value") if isinstance(av, dict) else av
            if isinstance(raw_val, str) and not _is_concrete_external_asset(raw_val, raw_prompt):
                if not _is_path_or_uri_shape(raw_val.strip()):
                    warnings.append(f"Dropped non-path asset entry '{ak_str}'={raw_val!r}.")
                    continue
            assets_out[ak_str] = _normalize_param(
                av, raw_prompt, ak_str, warnings, force_class="external_asset"
            )

    grounded_val_to_key: Dict[str, str] = {}
    for ak, av in assets_out.items():
        if av.provenance == "prompt" and av.value is not None:
            grounded_val_to_key.setdefault(str(av.value).strip(), ak)

    known_asset_vals_l = {
        str(av.value).strip().lower()
        for av in assets_out.values()
        if av.provenance == "prompt" and av.value is not None
    }
    ext_idx = 1
    for det_asset in _extract_prompt_assets(raw_prompt):
        if det_asset.lower() in known_asset_vals_l:
            continue
        fresh_key = f"asset_{ext_idx}"
        while fresh_key in assets_out:
            ext_idx += 1
            fresh_key = f"asset_{ext_idx}"
        assets_out[fresh_key] = TermArg(value=det_asset, provenance="prompt", value_class="external_asset")
        grounded_val_to_key.setdefault(det_asset, fresh_key)
        known_asset_vals_l.add(det_asset.lower())
        ext_idx += 1

    output_remap: Dict[str, str] = {}
    terms: List[IntentTerm] = []
    seen_term_ids: Set[str] = set()
    for idx, rt in enumerate(raw_terms, start=1):
        if not isinstance(rt, dict):
            return FrontendCompileResult(ok=False, term=None, error=f"Term entry at index {idx - 1} is not a JSON object.")
        term_obj = _build_intent_term(rt, str(idx), raw_prompt, assets_out, warnings, grounded_val_to_key, output_remap)
        if not term_obj.intent:
            return FrontendCompileResult(
                ok=False,
                term=None,
                error=f"IntentTerm '{term_obj.id}' has empty intent.",
                error_code="STRUCTURAL_DAG_INVALID",
            )
        if term_obj.id in seen_term_ids:
            fresh_tid = f"n{idx}"
            suf = 2
            while fresh_tid in seen_term_ids:
                fresh_tid = f"n{idx}_{suf}"
                suf += 1
            term_obj = term_obj.model_copy(update={"id": fresh_tid})
        seen_term_ids.add(term_obj.id)
        terms.append(term_obj)

    _, _ex_placeholders = _extract_few_shot_exemplar_signatures()
    if len(terms) >= 2 and _ex_placeholders:
        raw_p_low_init = raw_prompt.lower()
        filtered = [
            t
            for t in terms
            if not any(
                "_" in ph and ph in t.intent.strip().lower() and ph not in raw_p_low_init
                for ph in _ex_placeholders
            )
        ]
        if filtered:
            terms = filtered

    raw_deliv = data.get("deliverable")
    deliverable = str(raw_deliv).strip() if isinstance(raw_deliv, str) and raw_deliv.strip() else None
    if deliverable is not None:
        deliverable = output_remap.get(deliverable, deliverable)

    init_ctx = {str(k).strip(): str(v).strip() for k, v in (initial_context or {}).items() if str(k).strip()}
    fn_params = [str(p).strip() for p in (function_params or ()) if str(p).strip()]
    fn_defs = dict(function_defaults or {})
    tgt_var = str(target_var).strip() if isinstance(target_var, str) and target_var.strip() else None
    caller_ret_vars = [str(r).strip() for r in (return_vars or ()) if str(r).strip()]
    if caller_ret_vars:
        ret_vars = caller_ret_vars
    else:
        raw_rv = data.get("return_vars") or []
        ret_vars = (
            [output_remap.get(str(r).strip(), str(r).strip()) for r in raw_rv if isinstance(r, str) and str(r).strip()]
            if isinstance(raw_rv, list)
            else []
        )
    pre_bound_syms = set(assets_out.keys()) | set(init_ctx.keys()) | set(fn_params)

    terms, deliverable = _ssa_rename_terms(terms, pre_bound_syms, deliverable)
    terms = _prune_undefined_inputs(terms, pre_bound_syms, warnings)
    terms, deliverable = _normalize_open_context_scaffolding(
        terms, init_ctx, deliverable, tgt_var, warnings, raw_prompt=raw_prompt
    )

    raw_amb = data.get("ambiguities") or []
    ambiguities = [str(a).strip() for a in raw_amb if isinstance(a, str) and str(a).strip()] if isinstance(raw_amb, list) else []

    raw_req = data.get("required_modules") if "required_modules" in data else (data.get("required_domains") or [])
    req_mods = (
        list(
            dict.fromkeys(
                str(r).strip().lower()
                for r in raw_req
                if isinstance(r, str)
                and str(r).strip()
                and not (
                    str(r).strip().lower() in _ex_placeholders
                    and str(r).strip().lower() not in raw_prompt.lower()
                )
            )
        )
        if isinstance(raw_req, list)
        else []
    )
    if _ex_placeholders:
        cleaned_terms: List[IntentTerm] = []
        raw_p_low = raw_prompt.lower()
        for tm in terms:
            mh = str(tm.module_hint or "").strip().lower()
            if mh and mh in _ex_placeholders and mh not in raw_p_low:
                tm = tm.model_copy(update={"module_hint": None})
            cleaned_terms.append(tm)
        terms = cleaned_terms

    try:
        prog = ProgramTerm(
            source_mode="slm_compiled",
            raw_prompt=raw_prompt,
            terms=terms,
            assets=assets_out,
            required_modules=req_mods,
            deliverable=deliverable,
            ambiguities=ambiguities,
            initial_context=init_ctx,
            function_name=function_name,
            function_params=fn_params,
            function_defaults=fn_defs,
            target_var=tgt_var,
            return_vars=ret_vars,
        )
    except Exception as exc:
        return FrontendCompileResult(ok=False, term=None, error=f"ProgramTerm schema validation failed: {exc}", warnings=warnings)

    dag_errs = prog.validate_dag()
    if dag_errs:
        return FrontendCompileResult(
            ok=False,
            term=None,
            error="; ".join(dag_errs),
            warnings=warnings,
            error_code="STRUCTURAL_DAG_INVALID",
        )

    for ft in prog.flatten_terms():
        if ft.kind in ("loop", "branch"):
            if not str(ft.condition or "").strip() or not ft.body:
                return FrontendCompileResult(
                    ok=False,
                    term=None,
                    error=(
                        f"Control term '{ft.id}' (kind='{ft.kind}') requires both a non-empty "
                        "'condition' and a non-empty 'body' list of child terms."
                    ),
                    warnings=warnings,
                    error_code="STRUCTURAL_DAG_INVALID",
                )

    return FrontendCompileResult(ok=True, term=prog, error=None, warnings=warnings)


@lru_cache(maxsize=1)
def _extract_few_shot_exemplar_signatures_cached() -> Tuple[Tuple[Tuple[str, Tuple[str, ...]], ...], Tuple[str, ...]]:
    intent_map: Dict[str, Tuple[str, ...]] = {}
    placeholders: Set[str] = set()
    for msg in SLM_FEW_SHOT_MESSAGES:
        if msg.get("role") != "assistant":
            continue
        try:
            payload = json.loads(str(msg.get("content") or ""))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        for rm in (payload.get("required_modules") or ()):
            rm_s = str(rm or "").strip().lower()
            if rm_s:
                placeholders.add(rm_s)
        for tm in (payload.get("terms") or ()):
            if not isinstance(tm, dict):
                continue
            mh = str(tm.get("module_hint") or "").strip().lower()
            if mh:
                placeholders.add(mh)
            raw_int = str(tm.get("intent") or "").strip().lower()
            if not raw_int:
                continue
            cleaned = "".join(ch if (ch.isalnum() or ch == "_") else " " for ch in raw_int)
            distinctive = tuple(sorted({tok for tok in cleaned.split() if "_" in tok}))
            placeholders.update(distinctive)
            intent_map[raw_int] = distinctive
    return tuple(intent_map.items()), tuple(sorted(placeholders))


def _extract_few_shot_exemplar_signatures() -> Tuple[Dict[str, Set[str]], Set[str]]:
    """
    Dynamically extract structural exemplar placeholders (module names, module hints,
    and snake_case identifier tokens) from `SLM_FEW_SHOT_MESSAGES` assistant turns.
    """
    items_tup, placeholders = _extract_few_shot_exemplar_signatures_cached()
    return {k: set(v) for k, v in items_tup}, set(placeholders)


def _has_few_shot_contamination(program: Optional[ProgramTerm], raw_prompt: str) -> bool:
    """Return True if Stage-1 output copied synthetic exemplar intents/placeholders into >=50% of call terms."""
    if program is None:
        return False
    prompt_low = str(raw_prompt or "").lower()
    exemplar_intents, placeholders = _extract_few_shot_exemplar_signatures()
    call_terms = [tm for tm in program.flatten_terms() if tm.kind == "call"]
    if not call_terms:
        return False
    contam_count = 0
    for tm in call_terms:
        t_int = str(tm.intent or "").strip().lower()
        hit = False
        for ph in placeholders:
            if "_" in ph and ph in t_int and ph not in prompt_low:
                hit = True
                break
        if not hit and t_int in exemplar_intents and t_int not in prompt_low:
            dist = exemplar_intents[t_int]
            if dist and all(tok not in prompt_low for tok in dist):
                hit = True
        if hit:
            contam_count += 1
    return (contam_count * 2) >= len(call_terms)


def compile_neural_program_term(
    prompt: str,
    generate_fn: Callable[..., str],
    loaded_modules: Iterable[str] = (),
    candidate_signatures: Iterable[str] = (),
    *,
    initial_context: Optional[Dict[str, str]] = None,
    function_name: Optional[str] = None,
    function_params: Iterable[str] = (),
    function_defaults: Optional[Dict[str, Any]] = None,
    target_var: Optional[str] = None,
    return_vars: Iterable[str] = (),
    repair_feedback: Optional[str] = None,
    dynamic_few_shot: Optional[List[Dict[str, str]]] = None,
) -> FrontendCompileResult:
    """Invoke `generate_fn(prompt, schema, system_prompt)` and compile the response into ProgramTerm."""
    text = str(prompt or "").strip()
    if not text:
        return FrontendCompileResult(ok=False, term=None, error="Empty prompt.")
    mods = sorted({str(m).strip() for m in loaded_modules if str(m).strip()})
    mod_str = ", ".join(mods) if mods else "(infer purely from neutral API operations)"
    sigs = [str(s).strip() for s in candidate_signatures if str(s).strip()]
    if sigs:
        avail_block = (
            "\nRelevant available operations (reference only; do NOT invent steps not requested by the user):\n"
            + "\n".join(sigs)
            + "\n"
        )
    else:
        avail_block = ""
    init_ctx = {str(k).strip(): str(v).strip() for k, v in (initial_context or {}).items() if str(k).strip()}
    fn_params = [str(p).strip() for p in (function_params or ()) if str(p).strip()]
    ctx_items = [f"{k}: {v}" for k, v in sorted(init_ctx.items())]
    for fp in fn_params:
        if fp not in init_ctx:
            ctx_items.append(f"{fp}: any")
    if ctx_items:
        avail_block += (
            "\nPre-bound context variables ALREADY IN SCOPE (reference directly in inputs/expr; "
            "do NOT recreate, mock, or overwrite them with example data, and do NOT put them in assets): "
            + ", ".join(ctx_items)
            + "\n"
        )
    if function_name and str(function_name).strip():
        avail_block += f"\nTarget function signature: {str(function_name).strip()}({', '.join(fn_params)})\n"
    if target_var and str(target_var).strip():
        avail_block += f"\nTarget output variable: {str(target_var).strip()}\n"
    if ctx_items or (target_var and str(target_var).strip()):
        avail_block += (
            'For inline arithmetic/indexing/slicing over context variables use kind="expr" with "expr"; '
            'for tuple returns set "return_vars": ["v1", "v2"].\n'
        )
    sys_prompt = SLM_SYSTEM_PROMPT_TEMPLATE.format(loaded_modules=mod_str, available_ops_block=avail_block)
    user_input = text
    if repair_feedback and str(repair_feedback).strip():
        user_input = (
            f"{text}\n\n"
            "[Static Verification Diagnostic from previous attempt — fix the decomposition using ONLY loaded operations and user-stated parameters]\n"
            f"{str(repair_feedback).strip()}"
        )
    accepts_few_shot = False
    accepts_hint_flag = False
    try:
        sig = inspect.signature(generate_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        accepts_few_shot = "few_shot" in sig.parameters or has_varkw
        accepts_hint_flag = "attach_schema_hint" in sig.parameters or has_varkw
    except (TypeError, ValueError):
        accepts_few_shot = False
        accepts_hint_flag = False
    active_schema = SLM_PROGRAM_TUPLE_JSON_SCHEMA if (function_name or return_vars) else SLM_PROGRAM_JSON_SCHEMA
    active_few_shot: List[Dict[str, str]] = []
    call_kw: Dict[str, Any] = {}
    if accepts_hint_flag:
        call_kw["attach_schema_hint"] = False
    try:
        if accepts_few_shot:
            if dynamic_few_shot:
                active_few_shot = list(dynamic_few_shot)
            else:
                active_few_shot = list(SLM_FEW_SHOT_MESSAGES[-2:]) if sigs else list(SLM_FEW_SHOT_MESSAGES)
            raw_resp = generate_fn(user_input, active_schema, sys_prompt, few_shot=active_few_shot, **call_kw)
        else:
            raw_resp = generate_fn(user_input, active_schema, sys_prompt, **call_kw)
    except Exception as exc:
        return FrontendCompileResult(ok=False, term=None, error=f"SLM generation failed: {exc}")
    first_res = parse_slm_json_to_program_term(
        raw_resp,
        text,
        initial_context=init_ctx,
        function_name=function_name,
        function_params=fn_params,
        function_defaults=function_defaults,
        target_var=target_var,
        return_vars=return_vars,
    )
    if (
        accepts_few_shot
        and active_few_shot
        and first_res.ok
        and _has_few_shot_contamination(first_res.term, text)
    ):
        try:
            raw_retry = generate_fn(user_input, active_schema, sys_prompt, few_shot=[], **call_kw)
            retry_res = parse_slm_json_to_program_term(
                raw_retry,
                text,
                initial_context=init_ctx,
                function_name=function_name,
                function_params=fn_params,
                function_defaults=function_defaults,
                target_var=target_var,
                return_vars=return_vars,
            )
            if retry_res.ok and retry_res.term is not None:
                merged_warn = list(retry_res.warnings) + [
                    "Detected synthetic few-shot exemplar leakage in Stage-1 decomposition; re-compiled zero-shot under GBNF."
                ]
                return FrontendCompileResult(ok=True, term=retry_res.term, warnings=merged_warn)
        except (ValueError, TypeError, RuntimeError):
            pass
    return first_res


SLM_MACRO_PARTITION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["segments", "required_modules"],
    "properties": {
        "required_modules": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 8,
        },
        "segments": {
            "type": "array",
            "minItems": 2,
            "maxItems": 4,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["stage_id", "span", "is_loop_block"],
                "properties": {
                    "stage_id": {"type": "string"},
                    "span": {"type": "string"},
                    "is_loop_block": {"type": "boolean"},
                },
            },
        },
    },
}


def _count_structural_clauses(prompt: str) -> int:
    """Count non-trivial clauses delimited by structural punctuation outside quotes/parens."""
    text = str(prompt or "").strip()
    if not text:
        return 0
    clauses: List[str] = []
    cur: List[str] = []
    paren_depth = 0
    in_quote: Optional[str] = None
    n = len(text)
    for i, ch in enumerate(text):
        if in_quote is not None:
            cur.append(ch)
            if ch == in_quote and (i == 0 or text[i - 1] != "\\"):
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
            cur.append(ch)
            continue
        if ch in ("(", "[", "{"):
            paren_depth += 1
            cur.append(ch)
            continue
        if ch in (")", "]", "}"):
            paren_depth = max(0, paren_depth - 1)
            cur.append(ch)
            continue
        is_delim = False
        if paren_depth == 0:
            if ch in (";", "\n", ","):
                is_delim = True
            elif ch == "." and (i + 1 >= n or text[i + 1].isspace()):
                is_delim = True
        if is_delim:
            seg = "".join(cur).strip()
            if len(seg) >= 4:
                clauses.append(seg)
            cur.clear()
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if len(tail) >= 4:
        clauses.append(tail)
    return len(clauses)


def _unicode_content_tokens(text: str) -> Set[str]:
    """Unicode-aware content token set (casefolded alphanumeric runs len >= 2) for coverage checks."""
    import unicodedata

    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    toks: Set[str] = set()
    buf: List[str] = []
    for ch in norm:
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            t = "".join(buf)
            if len(t) >= 2:
                toks.add(t)
            buf.clear()
    if buf:
        t = "".join(buf)
        if len(t) >= 2:
            toks.add(t)
    return toks


def _namespace_segment_terms(
    terms: Sequence[IntentTerm],
    prefix: str,
    local_remap: Dict[str, str],
) -> List[IntentTerm]:
    """Recursively namespace term IDs within a macro-segment and rewrite intra-segment references."""
    out: List[IntentTerm] = []
    for t in terms:
        old_id = t.id
        new_id = f"{prefix}_{old_id}"
        local_remap[old_id] = new_id
        new_inputs = [local_remap.get(str(inp), str(inp)) for inp in (t.inputs or ())]
        new_body = _namespace_segment_terms(t.body, prefix, local_remap) if t.body else []
        new_else = _namespace_segment_terms(t.else_body, prefix, local_remap) if t.else_body else []
        try:
            from ..drivers import get_language_driver as _get_drv
        except (ImportError, ValueError):
            from drivers import get_language_driver as _get_drv
        _drv = _get_drv(None)
        new_cond = _drv.rename_identifiers(t.condition, local_remap) if (t.condition and local_remap) else t.condition
        new_expr = _drv.rename_identifiers(t.expr, local_remap) if (t.expr and local_remap) else t.expr
        out.append(
            t.model_copy(
                update={
                    "id": new_id,
                    "inputs": new_inputs,
                    "body": new_body,
                    "else_body": new_else,
                    "condition": new_cond,
                    "expr": new_expr,
                }
            )
        )
    return out


def compile_hierarchical_program_term(
    prompt: str,
    generate_fn: Callable[..., str],
    loaded_modules: Iterable[str] = (),
    candidate_signatures: Iterable[str] = (),
    *,
    initial_context: Optional[Dict[str, str]] = None,
    function_name: Optional[str] = None,
    function_params: Iterable[str] = (),
    target_var: Optional[str] = None,
    repair_feedback: Optional[str] = None,
    dynamic_few_shot: Optional[List[Dict[str, str]]] = None,
    min_chars: Optional[int] = None,
    min_clauses: Optional[int] = None,
    leaf_clause_budget: Optional[int] = None,
    max_depth: Optional[int] = None,
) -> Optional[FrontendCompileResult]:
    """
    Recursive D*-depth hierarchical Stage-1 decomposition for long-horizon prompts:
      1. Compute dynamic depth budget D* = ceil(log_2(clauses / leaf_clause_budget)).
      2. Recursively partition spans verbatim into 2..4 contiguous chronological sub-stages
         under `SLM_MACRO_PARTITION_JSON_SCHEMA`, verifying strict length shrinkage and
         >= 75% Unicode token coverage.
      3. Compile each leaf sequentially, threading produced variables into `running_ctx`.
      4. Assemble and validate the unified `ProgramTerm` DAG.
    Returns `None` on skipped triggers or top-level validation failure so the caller falls
    back monotonically to single-pass Stage-1 decomposition.
    """
    text = str(prompt or "").strip()
    if not text or repair_feedback is not None or function_name or target_var:
        return None
    eff_min_chars = int(
        getattr(settings, "hierarchical_stage1_min_chars", 420) if min_chars is None else min_chars
    )
    eff_min_clauses = int(
        getattr(settings, "hierarchical_stage1_min_clauses", 7) if min_clauses is None else min_clauses
    )
    eff_leaf = int(
        getattr(settings, "hierarchical_stage1_leaf_clauses", 4)
        if leaf_clause_budget is None
        else leaf_clause_budget
    )
    clause_cnt = _count_structural_clauses(text)
    if max_depth is None:
        if str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower() == "auto":
            depth_budget = compute_decomposition_depth(
                clause_cnt,
                char_count=len(text),
                min_chars=eff_min_chars,
                min_clauses=eff_min_clauses,
                leaf_clause_budget=eff_leaf,
            )
        else:
            depth_budget = 1 if (len(text) >= eff_min_chars or clause_cnt >= eff_min_clauses) else 0
    else:
        depth_budget = max(0, int(max_depth))
    if depth_budget <= 0:
        return None

    mods = sorted({str(m).strip() for m in loaded_modules if str(m).strip()})
    mod_str = ", ".join(mods) if mods else "(infer purely from neutral API operations)"
    part_sys = (
        "Partition the user request verbatim into 2 to 4 chronological, contiguous, non-overlapping "
        "macro-stages covering EVERY clause of the request. Keep any loop body together in a single "
        "segment with is_loop_block=true. Loaded modules: "
        f"{mod_str}. Output ONLY valid JSON matching the schema."
    )

    running_ctx: Dict[str, str] = {
        str(k).strip(): str(v).strip()
        for k, v in (initial_context or {}).items()
        if str(k).strip()
    }
    fn_params_list = [str(p).strip() for p in function_params if str(p).strip()]
    leaf_counter = [0]
    segment_count = [0]

    def _compile_leaf(
        span_txt: str,
        *,
        depth: int,
        prefix: str,
    ) -> Optional[Tuple[List[IntentTerm], Dict[str, Any], List[str], Optional[str], int]]:
        is_first = leaf_counter[0] == 0
        leaf_counter[0] += 1
        segment_count[0] += 1
        seg_res = compile_neural_program_term(
            span_txt,
            generate_fn,
            loaded_modules=mods,
            candidate_signatures=candidate_signatures,
            initial_context=running_ctx,
            function_params=fn_params_list if is_first else (),
            dynamic_few_shot=dynamic_few_shot,
        )
        if not seg_res.ok or seg_res.term is None or not seg_res.term.terms:
            return None
        seg_prog = seg_res.term
        local_remap: Dict[str, str] = {}
        ns_terms = _namespace_segment_terms(seg_prog.terms, prefix, local_remap)
        seg_assets = dict(seg_prog.assets or {})
        seg_req_mods = [
            str(rm or "").strip() for rm in (seg_prog.required_modules or ()) if str(rm or "").strip()
        ]
        seg_last_out: Optional[str] = None
        for nt in ns_terms:
            if nt.id:
                running_ctx.setdefault(nt.id, "any")
            for ov in (nt.outputs or ()):
                ov_s = str(ov or "").strip()
                if ov_s:
                    running_ctx.setdefault(ov_s, "any")
                    seg_last_out = ov_s
            for sub in list(nt.body or ()) + list(nt.else_body or ()):
                if sub.id:
                    running_ctx.setdefault(sub.id, "any")
                for ov in (sub.outputs or ()):
                    ov_s = str(ov or "").strip()
                    if ov_s:
                        running_ctx.setdefault(ov_s, "any")
        return ns_terms, seg_assets, seg_req_mods, seg_last_out, depth

    def _decompose_recursive(
        span_txt: str,
        *,
        depth: int,
        prefix: str,
        is_loop_block: bool,
    ) -> Optional[Tuple[List[IntentTerm], Dict[str, Any], List[str], Optional[str], int]]:
        is_leaf = (
            depth >= depth_budget
            or is_loop_block
            or (
                depth > 0
                and _count_structural_clauses(span_txt) <= eff_leaf
                and len(span_txt) < eff_min_chars
            )
        )
        if is_leaf:
            return _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")

        try:
            raw_part = generate_fn(span_txt, SLM_MACRO_PARTITION_JSON_SCHEMA, part_sys)
        except Exception:
            return None if depth == 0 else _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")
        part_obj = extract_json_object(str(raw_part or ""))
        if not isinstance(part_obj, dict):
            return None if depth == 0 else _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")
        raw_segments = part_obj.get("segments")
        if not isinstance(raw_segments, list) or not (2 <= len(raw_segments) <= 4):
            return None if depth == 0 else _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")

        parsed_segs: List[Tuple[str, bool]] = []
        for seg in raw_segments:
            if not isinstance(seg, dict):
                return None if depth == 0 else _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")
            sp = str(seg.get("span") or "").strip()
            if not sp or len(sp) >= len(span_txt):
                return None if depth == 0 else _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")
            parsed_segs.append((sp, bool(seg.get("is_loop_block", False))))

        span_toks = _unicode_content_tokens(span_txt)
        if span_toks:
            covered_toks: Set[str] = set()
            for sp, _ in parsed_segs:
                covered_toks.update(_unicode_content_tokens(sp))
            if (len(span_toks & covered_toks) / float(len(span_toks))) < 0.75:
                return None if depth == 0 else _compile_leaf(span_txt, depth=depth, prefix=prefix or "s1")

        accum_terms: List[IntentTerm] = []
        accum_assets: Dict[str, Any] = {}
        accum_req_mods: List[str] = []
        for m_raw in (part_obj.get("required_modules") or ()):
            ms = str(m_raw or "").strip()
            if ms and ms not in accum_req_mods:
                accum_req_mods.append(ms)
        last_output: Optional[str] = None
        max_reached = depth + 1

        for seg_idx, (sp, seg_is_loop) in enumerate(parsed_segs):
            child_prefix = f"s{seg_idx + 1}" if not prefix else f"{prefix}_{seg_idx + 1}"
            child_res = _decompose_recursive(
                sp,
                depth=depth + 1,
                prefix=child_prefix,
                is_loop_block=seg_is_loop,
            )
            if child_res is None:
                return None
            c_terms, c_assets, c_req_mods, c_last_out, c_depth = child_res
            accum_terms.extend(c_terms)
            for ak, av in c_assets.items():
                if ak not in accum_assets:
                    accum_assets[ak] = av
            for rm in c_req_mods:
                if rm and rm not in accum_req_mods:
                    accum_req_mods.append(rm)
            if c_last_out is not None:
                last_output = c_last_out
            if c_depth > max_reached:
                max_reached = c_depth

        return accum_terms, accum_assets, accum_req_mods, last_output, max_reached

    root_res = _decompose_recursive(text, depth=0, prefix="", is_loop_block=False)
    if root_res is None:
        return None
    accum_terms, accum_assets, accum_req_mods, last_output, reached_depth = root_res
    if not accum_terms:
        return None
    assembled = ProgramTerm(
        raw_prompt=text,
        terms=accum_terms,
        assets=accum_assets,
        required_modules=accum_req_mods,
        initial_context={
            str(k).strip(): str(v).strip()
            for k, v in (initial_context or {}).items()
            if str(k).strip()
        },
        function_params=list(function_params or ()),
        deliverable=last_output,
        source_mode="slm_compiled",
    )
    if assembled.validate_dag():
        return None
    # Cross-phase prompt-literal conservation check: ensure quoted string literals & numeric
    # tokens from the macro prompt were not silently dropped across sequential leaf splits.
    dropped_lits: List[str] = []
    hier_vals_blob = " ".join(
        [
            str(av.value)
            for av in accum_assets.values()
            if getattr(av, "value", None) is not None
        ]
        + [
            str(pv.value)
            for t in assembled.flatten_terms()
            for pv in (t.params or {}).values()
            if getattr(pv, "value", None) is not None
        ]
        + [str(t.expr or "") for t in assembled.flatten_terms()]
        + [str(t.condition or "") for t in assembled.flatten_terms()]
        + [str(t.intent or "") for t in assembled.flatten_terms()]
    ).lower()
    def _scan_quoted_literals(src: str) -> List[str]:
        found: List[str] = []
        n = len(src)
        idx = 0
        while idx < n:
            ch = src[idx]
            if ch in ('"', "'"):
                # Ignore intra-word apostrophes (e.g., don't, user's)
                if ch == "'" and idx > 0 and idx + 1 < n and src[idx - 1].isalnum() and src[idx + 1].isalnum():
                    idx += 1
                    continue
                end = idx + 1
                while end < n:
                    if src[end] == ch:
                        if ch == "'" and end + 1 < n and src[end - 1].isalnum() and src[end + 1].isalnum():
                            end += 1
                            continue
                        break
                    end += 1
                if end < n:
                    seg = src[idx + 1 : end]
                    if 2 <= len(seg) <= 64:
                        found.append(seg)
                    idx = end + 1
                    continue
            idx += 1
        return found

    for q_raw in _scan_quoted_literals(text):
        q_lit = q_raw.strip()
        if q_lit and q_lit.lower() not in hier_vals_blob and q_lit not in dropped_lits:
            dropped_lits.append(q_lit)
    if dropped_lits:
        # Active cross-phase literal conservation: fall back cleanly to single-pass Stage-1
        # when leaf partitioning drops any explicitly quoted prompt literal.
        return None
    hier_warnings = [
        f"Hierarchical Stage-1 compiled {segment_count[0]} leaf segment(s) at depth {reached_depth} ({len(accum_terms)} top-level terms)."
    ]
    return FrontendCompileResult(
        ok=True,
        term=assembled,
        warnings=hier_warnings,
        decomposition_depth=reached_depth,
    )


class IntentDecomposer:
    """Stage 1 neural intent-term decomposer producing a typed-input structural ProgramTerm DAG."""

    def __init__(self, generate_fn: Callable[..., str]) -> None:
        self.generate_fn = generate_fn

    def compile(
        self,
        prompt: str,
        loaded_modules: Iterable[str] = (),
        candidate_signatures: Iterable[str] = (),
        *,
        initial_context: Optional[Dict[str, str]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        return_vars: Iterable[str] = (),
        repair_feedback: Optional[str] = None,
        dynamic_few_shot: Optional[List[Dict[str, str]]] = None,
    ) -> FrontendCompileResult:
        return compile_neural_program_term(
            prompt,
            self.generate_fn,
            loaded_modules=loaded_modules,
            candidate_signatures=candidate_signatures,
            initial_context=initial_context,
            function_name=function_name,
            function_params=function_params,
            function_defaults=function_defaults,
            target_var=target_var,
            return_vars=return_vars,
            repair_feedback=repair_feedback,
            dynamic_few_shot=dynamic_few_shot,
        )

    def compile_hierarchical(
        self,
        prompt: str,
        loaded_modules: Iterable[str] = (),
        candidate_signatures: Iterable[str] = (),
        *,
        initial_context: Optional[Dict[str, str]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        target_var: Optional[str] = None,
        repair_feedback: Optional[str] = None,
        dynamic_few_shot: Optional[List[Dict[str, str]]] = None,
        min_chars: Optional[int] = None,
        min_clauses: Optional[int] = None,
    ) -> Optional[FrontendCompileResult]:
        return compile_hierarchical_program_term(
            prompt,
            self.generate_fn,
            loaded_modules=loaded_modules,
            candidate_signatures=candidate_signatures,
            initial_context=initial_context,
            function_name=function_name,
            function_params=function_params,
            target_var=target_var,
            repair_feedback=repair_feedback,
            dynamic_few_shot=dynamic_few_shot,
            min_chars=min_chars,
            min_clauses=min_clauses,
        )


def _slot_elem_json_type(elem_carrier: str, *, lattice: Any = None, backend: Any = None) -> Optional[str]:
    """Map an atomic carrier or JSON Schema primitive name to a JSON Schema type."""
    head = parse_carrier(elem_carrier).head
    head_l = str(head or "").strip().lower()
    json_prim_map = {
        "boolean": "boolean",
        "integer": "integer",
        "number": "number",
        "string": "string",
    }
    if head_l in json_prim_map:
        return json_prim_map[head_l]
    b = backend or get_active_language_backend()
    canon = b.canonical_type_head(head, lattice)
    if b._is_bool_carrier(canon, lattice):
        return "boolean"
    if b._is_numeric_carrier(canon, lattice):
        if b._is_sub_head(canon, "int", lattice) and not b._is_sub_head("float", canon, lattice):
            return "integer"
        return "number"
    if b._is_sub_head("str", canon, lattice):
        return "string"
    return None


def _slot_to_nullable_json_schema(
    slot_obj: Any,
    *,
    lattice: Any = None,
    backend: Any = None,
) -> Dict[str, Any]:
    """Type-to-GBNF Functor: derive a GBNF-compatible nullable JSON Schema from a 5-axis SlotSpec."""
    b = backend or get_active_language_backend()
    car = str(get_attr(slot_obj, "carrier", None) or get_attr(slot_obj, "type_name", "") or "any").strip()
    ct = parse_carrier(car)
    canon = b.canonical_type_head(ct.head, lattice)
    invs = get_attr(slot_obj, "invariants", None) or ()
    ref = RefinementAlgebra.from_invariants(invs) if invs else None

    enum_vals = get_attr(slot_obj, "enum_values", None)
    if enum_vals:
        if b._is_sequence_carrier(canon, lattice):
            arr_schema: Dict[str, Any] = {
                "type": ["array", "null"],
                "maxItems": 16,
                "items": {"enum": list(enum_vals)},
            }
            if ref is not None and not ref.unsatisfiable:
                if ref.len_min is not None and ref.len_min >= 0:
                    arr_schema["minItems"] = int(ref.len_min)
                if ref.len_max is not None and ref.len_max >= 1:
                    arr_schema["maxItems"] = int(min(16, ref.len_max))
            return arr_schema
        opts = []
        for ev in enum_vals:
            ok_c, coerced_ev = b.coerce_value_to_carrier(ev, car, lattice, allow_literal_parse=True)
            cand_ev = coerced_ev if ok_c else ev
            if cand_ev not in opts:
                opts.append(cand_ev)
        if None not in opts:
            opts.append(None)
        return {"enum": opts}
    if ct.head == "union" and ct.args:
        arm_schemas = [
            _slot_to_nullable_json_schema({"carrier": format_carrier(arg)}, lattice=lattice, backend=b)
            for arg in ct.args
        ]
        folded = arm_schemas[0]
        for nxt_arm in arm_schemas[1:]:
            folded = _merge_nullable_schemas(folded, nxt_arm)
        return folded
    if get_attr(slot_obj, "unit", None) and b._is_numeric_carrier(canon, lattice):
        return {"type": ["number", "string", "null"]}
    if b._is_bool_carrier(canon, lattice):
        return {"type": ["boolean", "null"]}
    if b._is_numeric_carrier(canon, lattice):
        is_int_only = b._is_sub_head(canon, "int", lattice) and not b._is_sub_head("float", canon, lattice)
        if is_int_only:
            num_schema: Dict[str, Any] = {"type": ["integer", "null"]}
            if ref is not None and not ref.unsatisfiable:
                if ref.lo is not None and math.isfinite(float(ref.lo)):
                    num_schema["minimum"] = int(math.ceil(ref.lo + (1e-9 if ref.lo_strict else 0.0)))
                if ref.hi is not None and math.isfinite(float(ref.hi)):
                    num_schema["maximum"] = int(math.floor(ref.hi - (1e-9 if ref.hi_strict else 0.0)))
            return num_schema
        flt_schema: Dict[str, Any] = {"type": ["number", "null"]}
        if ref is not None and not ref.unsatisfiable:
            if ref.lo is not None and math.isfinite(float(ref.lo)):
                flt_schema["minimum"] = float(ref.lo)
            if ref.hi is not None and math.isfinite(float(ref.hi)):
                flt_schema["maximum"] = float(ref.hi)
        return flt_schema
    if b._is_sub_head("str", canon, lattice) and canon not in ("any", "object"):
        return {"type": ["string", "null"]}
    if b._is_sequence_carrier(canon, lattice):
        raw_props = get_attr(slot_obj, "properties", None)
        layout_len = raw_props.get("length") if isinstance(raw_props, dict) else None
        elem_json_t: Optional[str] = None
        exact_len: Optional[int] = None
        non_ellip = [a for a in ct.args if not a.is_ellipsis]
        if non_ellip:
            mapped_elems = [_slot_elem_json_type(format_carrier(a), lattice=lattice, backend=b) for a in non_ellip]
            non_none = [m for m in mapped_elems if m is not None]
            if len(non_none) == len(mapped_elems) and len(set(non_none)) == 1:
                elem_json_t = non_none[0]
            if canon == "tuple" and len(non_ellip) == len(ct.args) and 1 <= len(non_ellip) <= 16:
                exact_len = len(non_ellip)
        if exact_len is None and isinstance(layout_len, int) and not isinstance(layout_len, bool) and 1 <= layout_len <= 16:
            exact_len = int(layout_len)

        items_schema: Dict[str, Any] = (
            {"type": elem_json_t}
            if elem_json_t is not None
            else {"type": ["string", "number", "integer", "boolean"]}
        )
        seq_schema: Dict[str, Any] = {
            "type": ["array", "null"],
            "maxItems": 16,
            "items": items_schema,
        }
        if exact_len is not None:
            seq_schema["minItems"] = exact_len
            seq_schema["maxItems"] = exact_len
        elif ref is not None and not ref.unsatisfiable:
            if ref.len_min is not None and ref.len_min >= 0:
                seq_schema["minItems"] = int(ref.len_min)
            if ref.len_max is not None and ref.len_max >= 1:
                seq_schema["maxItems"] = int(min(16, ref.len_max))
        return seq_schema
    is_mapping = (
        lattice.is_subtype(canon, "mapping")
        if (lattice is not None and getattr(lattice, "type_parents", None))
        else canon in ("dict", "mapping")
    )
    if is_mapping and canon not in ("any", "object"):
        sub_props = get_attr(slot_obj, "record_fields", None)
        if not isinstance(sub_props, dict):
            raw_props = get_attr(slot_obj, "properties", None)
            sub_props = raw_props.get("record_fields") if isinstance(raw_props, dict) else None
        if isinstance(sub_props, dict) and 1 <= len(sub_props) <= 6:
            prop_schemas = {
                str(pk): {"type": [_slot_elem_json_type(str(pt), lattice=lattice, backend=b) or "string", "null"]}
                for pk, pt in sub_props.items()
            }
            return {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": prop_schemas,
                        "required": list(prop_schemas.keys()),
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ]
            }
        return {"type": ["object", "null"]}
    return {"type": ["string", "number", "integer", "boolean", "null"]}


try:
    from .schema_binder_utils import (
        is_boolean_slot_schema as _is_boolean_slot_schema,
        merge_nullable_schemas as _merge_nullable_schemas,
        wrap_evidence_span_schema as _wrap_evidence_span_schema,
    )
except (ImportError, ValueError):
    from frontends.schema_binder_utils import (
        is_boolean_slot_schema as _is_boolean_slot_schema,
        merge_nullable_schemas as _merge_nullable_schemas,
        wrap_evidence_span_schema as _wrap_evidence_span_schema,
    )


def _update_terms_params(
    terms: List[IntentTerm],
    updates_by_term: Dict[str, Dict[str, TermArg]],
    drops_by_term: Optional[Dict[str, Set[str]]] = None,
    inputs_adds_by_term: Optional[Dict[str, List[str]]] = None,
) -> List[IntentTerm]:
    drops_map = drops_by_term or {}
    inps_map = inputs_adds_by_term or {}
    out: List[IntentTerm] = []
    for term in terms:
        upd_body = _update_terms_params(term.body, updates_by_term, drops_map, inps_map) if term.body else []
        upd_else = _update_terms_params(term.else_body, updates_by_term, drops_map, inps_map) if term.else_body else []
        t_drops = drops_map.get(term.id) or set()
        t_inps = inps_map.get(term.id) or []
        if term.id in updates_by_term or t_drops or t_inps:
            merged_params = {pk: pv for pk, pv in term.params.items() if pk not in t_drops}
            if term.id in updates_by_term:
                merged_params.update(updates_by_term[term.id])
            merged_inputs = list(term.inputs)
            for sym in t_inps:
                if sym not in merged_inputs:
                    merged_inputs.append(sym)
            out.append(
                term.model_copy(
                    update={"params": merged_params, "inputs": merged_inputs, "body": upd_body, "else_body": upd_else}
                )
            )
        elif term.body or term.else_body:
            out.append(term.model_copy(update={"body": upd_body, "else_body": upd_else}))
        else:
            out.append(term)
    return out


def _contains_grounded_asset_value(val: Any, grounded_asset_vals: Set[str]) -> bool:
    """Return True if a Stage-2 candidate parameter value leaks a grounded Channel-1 external asset."""
    if val is None or not grounded_asset_vals:
        return False
    if isinstance(val, str):
        return val.strip().lower() in grounded_asset_vals
    if isinstance(val, (list, tuple, set)):
        return any(_contains_grounded_asset_value(item, grounded_asset_vals) for item in val)
    if isinstance(val, dict):
        return any(_contains_grounded_asset_value(v, grounded_asset_vals) for v in val.values())
    return False


def _numeric_scalar_value(val: Any) -> Optional[float]:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, str):
        s = val.strip().replace(",", "")
        if not s:
            return None
        try:
            fval = float(s)
            return fval if math.isfinite(fval) else None
        except ValueError:
            return None
    return None


def _count_num_in_multiset(val_f: float, nums: Sequence[float]) -> int:
    """Count occurrences of `val_f` (within numeric tolerance) inside a numeric multiset."""
    return sum(1 for x in nums if abs(x - val_f) <= 1e-9)


def _identifier_segments(text: str, *, min_len: int = 2) -> Set[str]:
    """Extract lowercase alphanumeric identifier segments cleanly without language-specific stemming."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in str(text or "").lower())
    return {tok for tok in cleaned.split() if len(tok) >= min_len}


def _slot_name_in_prompt(slot_name: str, prompt_low: str) -> bool:
    if _contains_bounded_token(prompt_low, slot_name.lower()):
        return True
    for part in slot_name.lower().split("_"):
        if len(part) >= 3 and _contains_bounded_token(prompt_low, part):
            return True
    s_segs = _identifier_segments(slot_name, min_len=3)
    p_segs = _identifier_segments(prompt_low, min_len=3)
    return bool(s_segs and (s_segs & p_segs))


class SchemaGroundedBinder:
    """
    Stage 2 closed-loop GBNF parameter binder.

    After retrieval surfaces top-M candidate morphisms per subgoal, extracts unbound
    configuration parameters from the original user prompt against exact candidate
    domain schemas in a single batched GBNF-constrained LLM call with explicit `null` abstention.
    """

    def __init__(
        self,
        generate_fn: Callable[..., str],
        *,
        top_m: int = 3,
        max_slots_per_term: int = 12,
        max_batch_leaves: int = 24,
        allow_estimated_scalars: Optional[bool] = None,
        grounding_mode: Optional[str] = None,
        decision_slot_fn: Optional[Callable[[str, Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]] = None,
    ) -> None:
        self.generate_fn = generate_fn
        self.top_m = max(1, int(top_m))
        self.max_slots_per_term = max(1, int(max_slots_per_term))
        self.max_batch_leaves = max(1, int(max_batch_leaves))
        self.allow_estimated_scalars = allow_estimated_scalars
        self.grounding_mode = grounding_mode
        self.decision_slot_fn = decision_slot_fn

    @staticmethod
    def _prompt_arg_compatible_with_slot(
        arg: Optional[TermArg],
        slot_obj: Any,
        unit_algebra: Any,
        *,
        raw_prompt: str = "",
        prompt_nums: Optional[List[float]] = None,
        slot_name: str = "",
        known_identifiers: Optional[Iterable[str]] = None,
        lattice: Any = None,
        backend: Any = None,
    ) -> bool:
        if arg is None or arg.provenance not in PROMPT_PROVENANCES or arg.value is None:
            return False
        vc = derive_value_class(slot_obj)
        is_req_no_def = bool(get_attr(slot_obj, "required", True)) and get_attr(slot_obj, "default_value", None) is None
        if vc == "identifier" and raw_prompt:
            if not _is_grounded_in_prompt(
                arg.value,
                raw_prompt,
                require_syntactic_identifier=True,
                known_identifiers=known_identifiers,
            ):
                return False
        elif raw_prompt:
            if not _is_grounded_in_prompt(
                arg.value,
                raw_prompt,
                unit_algebra=unit_algebra,
                slot_unit=get_attr(slot_obj, "unit", None),
                allow_normalized_span=(is_req_no_def and vc != "identifier"),
                slot_name=slot_name,
                enum_values=list(get_attr(slot_obj, "enum_values", None) or ()),
                known_identifiers=known_identifiers,
                _prompt_nums=prompt_nums,
            ):
                return False
        try:
            coerced = coerce_literal_for_slot(
                arg.value, slot_obj, unit_algebra=unit_algebra, lattice=lattice, backend=backend
            )
        except ValueError:
            return False
        if not is_value_compatible_with_primitive_carrier(
            coerced, slot_obj, lattice=lattice, backend=backend
        ):
            return False
        if vc == "enum":
            enum_vals = get_attr(slot_obj, "enum_values", None) or ()
            if enum_vals:
                ok_e, _ = validate_enum_slot_value(coerced, slot_obj, lattice=lattice, backend=backend)
                if not ok_e:
                    return False
        return True

    @classmethod
    def _already_prompt_bound_compatible(
        cls,
        term: IntentTerm,
        slot_name: str,
        slot_obj: Any,
        unit_algebra: Any,
        *,
        raw_prompt: str = "",
        prompt_nums: Optional[List[float]] = None,
        known_identifiers: Optional[Iterable[str]] = None,
        lattice: Any = None,
        backend: Any = None,
    ) -> bool:
        return cls._prompt_arg_compatible_with_slot(
            term.params.get(slot_name),
            slot_obj,
            unit_algebra,
            raw_prompt=raw_prompt,
            prompt_nums=prompt_nums,
            slot_name=slot_name,
            known_identifiers=known_identifiers,
            lattice=lattice,
            backend=backend,
        )

    def bind(
        self,
        program: ProgramTerm,
        candidates_by_term: Dict[str, List[Any]],
        *,
        unit_algebra: Any = None,
        allow_estimated_scalars: Optional[bool] = None,
        lattice: Any = None,
        prior_used_strings: Optional[Dict[str, int]] = None,
        prior_used_numbers: Optional[Sequence[float]] = None,
    ) -> SchemaBindResult:
        if program.source_mode != "slm_compiled" or not program.raw_prompt:
            return SchemaBindResult(program=program, invoked=False)

        eff_gmode = str(
            self.grounding_mode
            if self.grounding_mode is not None
            else (getattr(settings, "binder_grounding_mode", "schema_aware") or "schema_aware")
        ).strip().lower()
        if allow_estimated_scalars is not None:
            eff_est = bool(allow_estimated_scalars)
        elif self.allow_estimated_scalars is not None:
            eff_est = bool(self.allow_estimated_scalars)
        else:
            eff_est = bool(settings.allow_model_estimated_scalars) or (eff_gmode == "schema_aware_estimated")
        eff_ua = unit_algebra if unit_algebra is not None else UnitAlgebra()
        eff_backend = get_active_language_backend()
        raw_prompt = program.raw_prompt
        _bind_n_ctx = resolve_context_window(self.generate_fn)
        _bind_budget = allocate_context_budget(
            raw_prompt,
            n_ctx=_bind_n_ctx,
            n_items=max(1, sum(1 for t in program.flatten_terms() if t.kind == "call")),
        )
        prompt_nums = _extract_prompt_numbers(raw_prompt)
        all_flat_terms = program.flatten_terms()
        grounded_asset_vals = {
            str(v).strip().lower()
            for v in program.grounded_assets().values()
            if v is not None and str(v).strip()
        }
        for _ft in all_flat_terms:
            for _pv in (_ft.params or {}).values():
                if (
                    _pv is not None
                    and _pv.value is not None
                    and str(_pv.provenance or "").strip().lower() == "prompt"
                    and str(_pv.value_class or "").strip().lower() == "external_asset"
                ):
                    _av = str(_pv.value).strip().lower()
                    if _av:
                        grounded_asset_vals.add(_av)
        for _pa in _extract_prompt_assets(raw_prompt):
            _pal = _pa.strip().lower()
            if _pal:
                grounded_asset_vals.add(_pal)
        warnings: List[str] = []
        pre_aligned_updates: Dict[str, Dict[str, TermArg]] = {}
        drops_by_term: Dict[str, Set[str]] = {}
        inputs_adds_by_term: Dict[str, List[str]] = {}
        non_data_slots_by_term: Dict[str, Set[str]] = {}
        term_has_ext_asset: Dict[str, bool] = {}
        known_data_symbols: Set[str] = {
            str(k).strip().lstrip("$")
            for k in (getattr(program, "initial_context", None) or {}).keys()
            if str(k).strip()
        }

        track_cross_term_budget = (prior_used_strings is not None) or (prior_used_numbers is not None)
        prior_nums_acc: List[float] = [float(x) for x in (prior_used_numbers or ())]
        prior_strs_acc: Dict[str, int] = {}
        for pk_s, cnt_s in (prior_used_strings or {}).items():
            if not cnt_s or int(cnt_s) <= 0:
                continue
            k_raw = str(pk_s or "").strip().lower()
            if not k_raw:
                continue
            prior_strs_acc[k_raw] = max(prior_strs_acc.get(k_raw, 0), int(cnt_s))
            k_norm = _normalize_span_text(k_raw)
            if k_norm:
                prior_strs_acc[k_norm] = max(prior_strs_acc.get(k_norm, 0), int(cnt_s))

        # Build per-term ordered candidate slot specifications
        term_specs: List[Tuple[IntentTerm, Dict[str, Dict[str, Any]]]] = []
        cand_op_summaries: Dict[str, List[str]] = {}
        for term in all_flat_terms:
            if term.kind != "call":
                for out_name in (term.outputs or ()):
                    if str(out_name).strip():
                        known_data_symbols.add(str(out_name).strip())
                continue
            cands = (candidates_by_term.get(term.id) or ())[: self.top_m]
            if not cands:
                for out_name in (term.outputs or ()):
                    if str(out_name).strip():
                        known_data_symbols.add(str(out_name).strip())
                continue

            op_sums: List[str] = []
            seen_op_ids: Set[str] = set()
            slot_records: Dict[str, Dict[str, Any]] = {}
            data_slot_candidates: Set[str] = set()
            non_data_slot_candidates: Set[str] = set()
            slot_objs_all: Dict[str, List[Any]] = {}
            for cand in cands:
                morph = get_attr(cand, "morphism", cand)
                mid_s = str(get_attr(morph, "morphism_id", None) or get_attr(cand, "morphism_id", None) or "").strip()
                if mid_s and mid_s not in seen_op_ids:
                    seen_op_ids.add(mid_s)
                    raw_doc_s = " ".join(str(get_attr(morph, "docstring", None) or "").split())
                    doc_s = fit_text_to_token_budget(raw_doc_s, _bind_budget.per_item_tokens)
                    op_sums.append(f"{mid_s}: {doc_s}" if doc_s else mid_s)
                raw_dom = get_attr(morph, "domain", {}) or {}
                if not isinstance(raw_dom, dict):
                    continue
                for sname, s_obj in raw_dom.items():
                    s_key = str(sname)
                    vc = derive_value_class(s_obj)
                    if vc == "external_asset":
                        term_has_ext_asset[term.id] = True
                    if vc == "data":
                        data_slot_candidates.add(s_key)
                        continue
                    non_data_slot_candidates.add(s_key)
                    if vc not in ("literal", "enum", "identifier"):
                        continue
                    slot_objs_all.setdefault(s_key, []).append(s_obj)
                    existing = term.params.get(s_key)
                    if (
                        existing is not None
                        and existing.provenance in PROMPT_PROVENANCES
                        and existing.value is not None
                        and not get_attr(s_obj, "unit", None)
                        and eff_backend._is_numeric_carrier(
                            str(get_attr(s_obj, "carrier", None) or "any"), lattice
                        )
                    ):
                        desc_cur = str(get_attr(s_obj, "description", "") or "").strip()
                        stripped_ex = eff_ua.coerce_contextual_quantity(existing.value, s_key, desc_cur)
                        if stripped_ex != existing.value:
                            norm_ex_arg = TermArg(
                                value=stripped_ex,
                                provenance="prompt",
                                value_class=existing.value_class,
                            )
                            if self._prompt_arg_compatible_with_slot(
                                norm_ex_arg,
                                s_obj,
                                eff_ua,
                                raw_prompt=raw_prompt,
                                prompt_nums=prompt_nums,
                                slot_name=s_key,
                                known_identifiers=known_data_symbols,
                                lattice=lattice,
                                backend=eff_backend,
                            ):
                                pre_aligned_updates.setdefault(term.id, {})[s_key] = norm_ex_arg
                                slot_records.pop(s_key, None)
                                continue
                    if (
                        vc == "identifier"
                        and existing is not None
                        and existing.provenance in PROMPT_PROVENANCES
                        and existing.value is not None
                        and not _is_grounded_in_prompt(
                            existing.value,
                            raw_prompt,
                            require_syntactic_identifier=True,
                            known_identifiers=known_data_symbols,
                        )
                    ):
                        t_drops = drops_by_term.setdefault(term.id, set())
                        if s_key not in t_drops:
                            t_drops.add(s_key)
                            warnings.append(
                                f"Stripped ungrounded Stage-1 prose identifier '{term.id}.{s_key}'={existing.value!r}."
                            )
                    carrier = str(get_attr(s_obj, "carrier", None) or "any").strip()
                    desc = str(get_attr(s_obj, "description", "") or "").strip()
                    enum_vals = list(get_attr(s_obj, "enum_values", None) or ())
                    needs_schema_canon = False
                    if (
                        eff_gmode != "legacy_strict"
                        and vc in ("literal", "enum")
                        and existing is not None
                        and isinstance(existing.value, str)
                        and existing.value.strip()
                        and s_key not in pre_aligned_updates.get(term.id, {})
                    ):
                        ex_s = existing.value.strip()
                        if enum_vals and ex_s.lower() not in {str(e).strip().lower() for e in enum_vals}:
                            needs_schema_canon = True
                        elif (
                            desc
                            and eff_backend._is_sub_head("str", carrier, lattice)
                            and f"'{ex_s}'" not in raw_prompt
                            and f'"{ex_s}"' not in raw_prompt
                        ):
                            needs_schema_canon = True
                    if (
                        s_key not in (drops_by_term.get(term.id) or set())
                        and not needs_schema_canon
                        and (
                            s_key in pre_aligned_updates.get(term.id, {})
                            or self._already_prompt_bound_compatible(
                                term,
                                s_key,
                                s_obj,
                                eff_ua,
                                raw_prompt=raw_prompt,
                                prompt_nums=prompt_nums,
                                known_identifiers=known_data_symbols,
                                lattice=lattice,
                                backend=eff_backend,
                            )
                        )
                    ):
                        continue

                    sch = _slot_to_nullable_json_schema(s_obj, lattice=lattice, backend=eff_backend)
                    is_req = bool(get_attr(s_obj, "required", True))
                    def_val = get_attr(s_obj, "default_value", None)
                    slot_unit = get_attr(s_obj, "unit", None)
                    invs = list(get_attr(s_obj, "invariants", None) or ())

                    rec = slot_records.get(s_key)
                    if rec is None:
                        slot_records[s_key] = {
                            "schema": sch,
                            "required": is_req,
                            "default_value": def_val,
                            "unit": slot_unit,
                            "carrier": carrier,
                            "description": desc,
                            "enum_values": enum_vals,
                            "invariants": invs,
                            "value_class": vc,
                            "slot_objs": [s_obj],
                        }
                    else:
                        rec["schema"] = _merge_nullable_schemas(rec["schema"], sch)
                        rec["required"] = rec["required"] or is_req
                        if vc == "identifier":
                            rec["value_class"] = "identifier"
                        if rec["default_value"] is None and def_val is not None:
                            rec["default_value"] = def_val
                        if not rec["unit"] and slot_unit:
                            rec["unit"] = slot_unit
                        if not rec["description"] and desc:
                            rec["description"] = desc
                        for ev in enum_vals:
                            if ev not in rec["enum_values"]:
                                rec["enum_values"].append(ev)
                        rec["slot_objs"].append(s_obj)

            # Drop Stage-1 params incompatible with all candidate schemas for their slot and
            # enforce Stage-1 multiset conservation across optional duplicate slots.
            s1_req_keys: List[str] = []
            s1_opt_keys: List[str] = []
            for sk_s1, sobj_list in slot_objs_all.items():
                if sk_s1 in data_slot_candidates or sk_s1 in (drops_by_term.get(term.id) or set()):
                    continue
                if sk_s1 in pre_aligned_updates.get(term.id, {}):
                    ex_s1 = pre_aligned_updates[term.id][sk_s1]
                else:
                    ex_s1 = term.params.get(sk_s1)
                if (
                    ex_s1 is None
                    or ex_s1.provenance not in PROMPT_PROVENANCES
                    or ex_s1.value is None
                    or ex_s1.value_class == "external_asset"
                ):
                    continue
                if not any(
                    self._prompt_arg_compatible_with_slot(
                        ex_s1,
                        so_c,
                        eff_ua,
                        raw_prompt=raw_prompt,
                        prompt_nums=prompt_nums,
                        slot_name=sk_s1,
                        known_identifiers=known_data_symbols,
                        lattice=lattice,
                        backend=eff_backend,
                    )
                    for so_c in sobj_list
                ):
                    drops_by_term.setdefault(term.id, set()).add(sk_s1)
                    warnings.append(
                        f"Dropped carrier-incompatible Stage-1 parameter '{term.id}.{sk_s1}'={ex_s1.value!r} for Stage-2 rebinding."
                    )
                    continue
                all_req_no_def = all(
                    bool(get_attr(so_c, "required", True)) and get_attr(so_c, "default_value", None) is None
                    for so_c in sobj_list
                )
                if all_req_no_def:
                    s1_req_keys.append(sk_s1)
                else:
                    s1_opt_keys.append(sk_s1)

            s1_used_nums: List[float] = []
            s1_used_strs: Dict[str, int] = {}
            prompt_low_s1 = raw_prompt.lower()
            for sk_ord in s1_req_keys + s1_opt_keys:
                arg_s1 = pre_aligned_updates.get(term.id, {}).get(sk_ord) or term.params.get(sk_ord)
                if arg_s1 is None or arg_s1.value is None or isinstance(arg_s1.value, bool):
                    continue
                f_s1 = _numeric_scalar_value(arg_s1.value)
                v_s1 = str(arg_s1.value).strip().lower()
                is_opt_s1 = sk_ord in s1_opt_keys
                if is_opt_s1 and f_s1 is not None:
                    avail_s1_n = _count_num_in_multiset(f_s1, prompt_nums)
                    used_s1_n = _count_num_in_multiset(f_s1, s1_used_nums)
                    if used_s1_n >= avail_s1_n:
                        drops_by_term.setdefault(term.id, set()).add(sk_ord)
                        warnings.append(
                            f"Dropped duplicate optional Stage-1 numeric binding '{term.id}.{sk_ord}'={arg_s1.value!r}."
                        )
                        continue
                elif is_opt_s1 and v_s1:
                    avail_s1_s = max(1, prompt_low_s1.count(v_s1))
                    used_s1_s = s1_used_strs.get(v_s1, 0)
                    if used_s1_s > 0 and used_s1_s >= avail_s1_s:
                        drops_by_term.setdefault(term.id, set()).add(sk_ord)
                        warnings.append(
                            f"Dropped duplicate optional Stage-1 string binding '{term.id}.{sk_ord}'={arg_s1.value!r}."
                        )
                        continue
                if f_s1 is not None:
                    s1_used_nums.append(f_s1)
                elif v_s1:
                    s1_used_strs[v_s1] = s1_used_strs.get(v_s1, 0) + 1

            data_only_slots = data_slot_candidates - non_data_slot_candidates
            for pk, pv in list(term.params.items()):
                if pk in data_only_slots and isinstance(pv.value, str):
                    sym_cand = pv.value.strip().lstrip("$")
                    if sym_cand in known_data_symbols:
                        drops_by_term.setdefault(term.id, set()).add(pk)
                        inps_list = inputs_adds_by_term.setdefault(term.id, [])
                        if sym_cand not in inps_list:
                            inps_list.append(sym_cand)
                        warnings.append(
                            f"Promoted data symbol '{term.id}.{pk}'={pv.value!r} from params to inputs."
                        )
            for out_name in (term.outputs or ()):
                if str(out_name).strip():
                    known_data_symbols.add(str(out_name).strip())

            # Deterministic stem-aligned conservation for Stage-1 alias params (e.g. lanes -> lane_count)
            all_cand_slot_keys = data_slot_candidates | non_data_slot_candidates
            if slot_records and term.params:
                used_alias_slots: Set[str] = set()
                for pk, pv in list(term.params.items()):
                    if pk in drops_by_term.get(term.id, set()):
                        continue
                    if pk in all_cand_slot_keys or pk in known_data_symbols:
                        continue
                    if pv is None or pv.provenance not in PROMPT_PROVENANCES or pv.value is None or pv.value_class == "external_asset":
                        continue
                    pk_segs = _identifier_segments(pk, min_len=2)
                    if not pk_segs:
                        continue
                    cand_slot_scores: List[Tuple[Tuple[int, int], str, Any]] = []
                    for s_key, srec in slot_records.items():
                        if s_key in used_alias_slots:
                            continue
                        ov_name = len(pk_segs & _identifier_segments(s_key, min_len=2))
                        ov_desc = len(pk_segs & _identifier_segments(f"{s_key} {srec['description']}", min_len=2))
                        if ov_name == 0 and ov_desc == 0:
                            continue
                        norm_alias_val = (
                            eff_ua.coerce_contextual_quantity(pv.value, s_key, srec["description"])
                            if (
                                not srec["unit"]
                                and eff_backend._is_numeric_carrier(srec["carrier"], lattice)
                            )
                            else pv.value
                        )
                        cand_pv = (
                            TermArg(value=norm_alias_val, provenance="prompt", value_class=pv.value_class)
                            if norm_alias_val != pv.value
                            else pv
                        )
                        compat_ok = any(
                            self._prompt_arg_compatible_with_slot(
                                cand_pv,
                                s_obj,
                                eff_ua,
                                raw_prompt=raw_prompt,
                                prompt_nums=prompt_nums,
                                slot_name=s_key,
                                known_identifiers=known_data_symbols,
                                lattice=lattice,
                                backend=eff_backend,
                            )
                            for s_obj in srec["slot_objs"]
                        )
                        if compat_ok:
                            cand_slot_scores.append(((ov_name, ov_desc), s_key, cand_pv.value))
                    if not cand_slot_scores:
                        continue
                    cand_slot_scores.sort(key=lambda it: (-it[0][0], -it[0][1], it[1]))
                    best_ov, best_sk, best_val = cand_slot_scores[0]
                    is_unique_best = (
                        len(cand_slot_scores) == 1
                        or best_ov > cand_slot_scores[1][0]
                    )
                    if is_unique_best and (best_ov[0] > 0 or best_ov[1] > 0):
                        aligned_vc = slot_records[best_sk]["value_class"]
                        aligned_val = best_val
                        if slot_records[best_sk]["enum_values"]:
                            aligned_val = _canonicalize_enum_value(aligned_val, slot_records[best_sk]["enum_values"])
                        pre_aligned_updates.setdefault(term.id, {})[best_sk] = TermArg(
                            value=aligned_val,
                            provenance="prompt",
                            value_class=aligned_vc,
                        )
                        drops_by_term.setdefault(term.id, set()).add(pk)
                        used_alias_slots.add(best_sk)
                        slot_records.pop(best_sk, None)
                        warnings.append(
                            f"Aligned Stage-1 prompt parameter '{term.id}.{pk}'={pv.value!r} to schema slot '{best_sk}'."
                        )

            if not slot_records:
                continue

            ordered_names = sorted(
                slot_records.keys(),
                key=lambda k: (
                    0 if (slot_records[k]["required"] and slot_records[k]["default_value"] is None) else (1 if slot_records[k]["required"] else 2),
                ),
            )[: self.max_slots_per_term]
            term_slots = {k: slot_records[k] for k in ordered_names}
            non_data_slots_by_term[term.id] = set(non_data_slot_candidates)
            if op_sums:
                cand_op_summaries[term.id] = op_sums
            term_specs.append((term, term_slots))

        # Optional single-pass System-One shared_state resolution for bool & single-value closed-enum slots
        dec_invoked = False
        if self.decision_slot_fn is not None and term_specs:
            slot_questions: Dict[str, Dict[str, Any]] = {}
            q_meta: Dict[str, Tuple[IntentTerm, Dict[str, Dict[str, Any]], str, bool]] = {}
            for term, term_slots in term_specs:
                for sk, srec in term_slots.items():
                    desc_txt = str(srec.get("description") or "").strip()
                    is_bool = _is_boolean_slot_schema(srec["schema"]) and srec["value_class"] == "literal"
                    enum_vals = srec.get("enum_values") or []
                    car_l = str(srec.get("carrier") or "").strip().lower()
                    is_single_enum = (
                        bool(enum_vals)
                        and srec["value_class"] in ("enum", "literal")
                        and not eff_backend._is_sequence_carrier(car_l, lattice)
                    )
                    if is_bool:
                        qkey = f"{term.id}::{sk}"
                        slot_questions[qkey] = {
                            "type": "choice",
                            "instructions": f"Determine the value of boolean option '{sk}' from the user request.",
                            "criteria": {
                                "true": f"The user request explicitly asks to enable or set '{sk}' to true. {desc_txt}".strip(),
                                "false": f"The user request explicitly asks to disable or set '{sk}' to false. {desc_txt}".strip(),
                                "__unspecified__": "The user request does not specify this boolean option.",
                            },
                        }
                        q_meta[qkey] = (term, term_slots, sk, True)
                    elif is_single_enum:
                        criteria: Dict[str, str] = {}
                        for ev in enum_vals:
                            ek = str(ev)
                            if ek and ek != "__unspecified__":
                                criteria[ek] = f"Select '{ek}' for '{sk}'. {desc_txt}".strip()
                        criteria["__unspecified__"] = "The user request does not specify a value for this option."
                        if 2 <= len(criteria) <= 255:
                            qkey = f"{term.id}::{sk}"
                            slot_questions[qkey] = {
                                "type": "choice",
                                "instructions": f"Select the value of option '{sk}' stated in the user request.",
                                "criteria": criteria,
                            }
                            q_meta[qkey] = (term, term_slots, sk, False)
            if slot_questions:
                dec_invoked = True
                try:
                    answers = self.decision_slot_fn(raw_prompt, slot_questions) or {}
                except Exception as dec_exc:
                    warnings.append(f"Decision-model slot pass skipped: {dec_exc}")
                    answers = {}
                conf_thr = float(getattr(settings, "decision_slot_confidence", 0.75))
                for qkey, (term, term_slots, sk, is_bool_q) in q_meta.items():
                    ans = answers.get(qkey)
                    if not isinstance(ans, dict):
                        continue
                    probs_map = ans.get("probabilities")
                    if not isinstance(probs_map, dict) or not probs_map:
                        continue
                    best_k, best_p = max(probs_map.items(), key=lambda kv: float(kv[1]))
                    if float(best_p) < conf_thr:
                        continue
                    srec = term_slots.get(sk)
                    if srec is None:
                        continue
                    if best_k == "__unspecified__":
                        if not (srec["required"] and srec["default_value"] is None):
                            term_slots.pop(sk, None)
                        continue
                    if is_bool_q:
                        dec_val: Any = (best_k == "true")
                    else:
                        dec_val = _canonicalize_enum_value(best_k, srec["enum_values"])
                    compat_ok = False
                    for s_obj_d in srec["slot_objs"]:
                        try:
                            coerced_d = coerce_literal_for_slot(
                                dec_val, s_obj_d, unit_algebra=eff_ua, lattice=lattice, backend=eff_backend
                            )
                        except ValueError:
                            continue
                        if is_value_compatible_with_primitive_carrier(
                            coerced_d, s_obj_d, lattice=lattice, backend=eff_backend
                        ):
                            compat_ok = True
                            break
                    if compat_ok:
                        pre_aligned_updates.setdefault(term.id, {})[sk] = TermArg(
                            value=dec_val,
                            provenance="prompt",
                            value_class=srec["value_class"],
                        )
                        term_slots.pop(sk, None)
                        warnings.append(
                            f"Decision-model bound '{term.id}.{sk}'={dec_val!r} (p={float(best_p):.3f})."
                        )
                term_specs = [(t, ts) for t, ts in term_specs if ts]

        if not term_specs:
            if pre_aligned_updates or drops_by_term or inputs_adds_by_term:
                updated_terms = _update_terms_params(
                    program.terms, pre_aligned_updates, drops_by_term, inputs_adds_by_term
                )
                updated_prog = program.model_copy(update={"terms": updated_terms})
                return SchemaBindResult(program=updated_prog, warnings=warnings, invoked=dec_invoked)
            return SchemaBindResult(program=program, warnings=[], invoked=dec_invoked)

        # Partition terms into batched GBNF calls bounded by max_batch_leaves
        batches: List[List[Tuple[IntentTerm, Dict[str, Dict[str, Any]]]]] = []
        cur_batch: List[Tuple[IntentTerm, Dict[str, Dict[str, Any]]]] = []
        cur_leaves = 0
        for item in term_specs:
            item_leaves = len(item[1])
            if cur_batch and cur_leaves + item_leaves > self.max_batch_leaves:
                batches.append(cur_batch)
                cur_batch = []
                cur_leaves = 0
            cur_batch.append(item)
            cur_leaves += item_leaves
        if cur_batch:
            batches.append(cur_batch)

        updates_by_term: Dict[str, Dict[str, TermArg]] = {
            tid: dict(pmap) for tid, pmap in pre_aligned_updates.items()
        }
        for batch in batches:
            batch_props: Dict[str, Dict[str, Any]] = {}
            prompt_sections: List[str] = [f"User request: {raw_prompt}", "", "Target operation steps and slots:"]

            for term, term_slots in batch:
                t_drops = drops_by_term.get(term.id) or set()
                use_bool_span_wrap = eff_gmode == "legacy_strict"
                def _slot_binding_schema(srec_i: Dict[str, Any]) -> Dict[str, Any]:
                    sch_i = srec_i["schema"]
                    if use_bool_span_wrap and _is_boolean_slot_schema(sch_i):
                        return _wrap_evidence_span_schema(sch_i)
                    if (
                        not use_bool_span_wrap
                        and bool(srec_i.get("required"))
                        and srec_i.get("default_value") is None
                        and srec_i.get("value_class") in ("literal", "enum")
                        and not _is_boolean_slot_schema(sch_i)
                    ):
                        try:
                            from .schema_binder_utils import wrap_optional_evidence_span_schema
                        except (ImportError, ValueError):
                            from frontends.schema_binder_utils import wrap_optional_evidence_span_schema
                        return wrap_optional_evidence_span_schema(sch_i)
                    return sch_i

                slot_props = {
                    sk: _slot_binding_schema(srec)
                    for sk, srec in term_slots.items()
                }
                ev_map_field: Optional[str] = None
                if eff_gmode != "legacy_strict" and term_slots:
                    try:
                        from .grounding_canon import (
                            DERIVATION_MAP_FIELD,
                            EVIDENCE_MAP_FIELD,
                            build_sibling_derivation_schema,
                            build_sibling_evidence_schema,
                        )
                    except (ImportError, ValueError):
                        from frontends.grounding_canon import (
                            DERIVATION_MAP_FIELD,
                            EVIDENCE_MAP_FIELD,
                            build_sibling_derivation_schema,
                            build_sibling_evidence_schema,
                        )
                    if EVIDENCE_MAP_FIELD not in slot_props:
                        ev_map_field = EVIDENCE_MAP_FIELD
                        slot_props[ev_map_field] = build_sibling_evidence_schema(term_slots.keys())
                    num_slot_names = [
                        sk_d
                        for sk_d, srec_d in term_slots.items()
                        if eff_backend._is_numeric_carrier(srec_d["carrier"], lattice)
                    ]
                    if num_slot_names and DERIVATION_MAP_FIELD not in slot_props:
                        slot_props[DERIVATION_MAP_FIELD] = build_sibling_derivation_schema(num_slot_names)
                batch_props[term.id] = {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": slot_props,
                    "required": [k for k in term_slots.keys()],
                }

                merged_hints = {
                    pk: pv
                    for pk, pv in term.params.items()
                    if pk not in t_drops
                    and pv.provenance in PROMPT_PROVENANCES
                    and pv.value is not None
                    and pv.value_class != "external_asset"
                }
                for ak, av in pre_aligned_updates.get(term.id, {}).items():
                    if ak not in merged_hints:
                        merged_hints[ak] = av
                hint_pairs = [
                    f"{pk}={pv.value!r}"
                    for pk, pv in merged_hints.items()
                ]
                hint_str = f" (extracted hints: {', '.join(hint_pairs)})" if hint_pairs else ""
                prompt_sections.append(f"Step {term.id} ({term.intent}){hint_str}:")
                op_sum_list = cand_op_summaries.get(term.id) or []
                if op_sum_list:
                    prompt_sections.append(f"  Candidate operation(s): {' | '.join(op_sum_list)}")
                for sk, srec in term_slots.items():
                    req_tag = "required" if (srec["required"] and srec["default_value"] is None) else f"optional, default={srec['default_value']!r}"
                    unit_tag = f", unit={srec['unit']}" if srec["unit"] else ""
                    enum_tag = f", allowed={srec['enum_values']}" if srec["enum_values"] else ""
                    inv_tag = f", constraints={srec['invariants']}" if srec["invariants"] else ""
                    raw_desc_txt = " ".join(str(srec["description"] or "").split())
                    desc_txt = fit_text_to_token_budget(raw_desc_txt, _bind_budget.per_item_tokens)
                    desc_tag = f": {desc_txt}" if desc_txt else ""
                    prompt_sections.append(
                        f"  - {sk} ({srec['carrier']}, {req_tag}{unit_tag}{enum_tag}{inv_tag}){desc_tag}"
                    )

            batch_schema: Dict[str, Any] = {
                "type": "object",
                "additionalProperties": False,
                "properties": batch_props,
                "required": [term.id for term, _ in batch],
            }
            user_msg = "\n".join(prompt_sections)
            if eff_gmode == "legacy_strict":
                sys_prompt_stage2 = (
                    _SCHEMA_BINDER_ESTIMATE_SYSTEM_PROMPT if eff_est else _SCHEMA_BINDER_SYSTEM_PROMPT
                )
            else:
                sys_prompt_stage2 = (
                    _SCHEMA_BINDER_SCHEMA_AWARE_ESTIMATE_SYSTEM_PROMPT
                    if eff_est
                    else _SCHEMA_BINDER_SCHEMA_AWARE_SYSTEM_PROMPT
                )
            try:
                stage2_kw: Dict[str, Any] = {}
                try:
                    s2_sig = inspect.signature(self.generate_fn)
                    if "attach_schema_hint" in s2_sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in s2_sig.parameters.values()
                    ):
                        stage2_kw["attach_schema_hint"] = True
                except (TypeError, ValueError):
                    pass
                raw_out = self.generate_fn(user_msg, batch_schema, sys_prompt_stage2, **stage2_kw)
            except Exception as exc:
                warnings.append(f"Stage-2 schema binding failed: {exc}")
                continue

            parsed = extract_json_object(str(raw_out or ""))
            if not isinstance(parsed, dict):
                warnings.append("Stage-2 schema binding did not return a JSON object.")
                continue

            for term, term_slots in batch:
                t_raw = parsed.get(term.id)
                if not isinstance(t_raw, dict):
                    continue
                t_updates: Dict[str, TermArg] = {}
                used_num_counts: List[float] = list(prior_nums_acc)
                used_str_counts: Dict[str, int] = dict(prior_strs_acc)
                prompt_low = raw_prompt.lower()
                valid_schema_slots = non_data_slots_by_term.get(term.id, set())
                prior_term_params: Dict[str, TermArg] = {}
                for sk_prev, prev_arg in (term.params or {}).items():
                    if sk_prev in (drops_by_term.get(term.id) or set()) or sk_prev not in valid_schema_slots or sk_prev in term_slots:
                        continue
                    if prev_arg is not None and prev_arg.provenance in PROMPT_PROVENANCES and prev_arg.value_class != "external_asset":
                        prior_term_params[sk_prev] = prev_arg
                for sk_pa, pa_arg in pre_aligned_updates.get(term.id, {}).items():
                    if pa_arg is not None and pa_arg.provenance in PROMPT_PROVENANCES and pa_arg.value_class != "external_asset":
                        prior_term_params[sk_pa] = pa_arg
                for prev_arg in prior_term_params.values():
                    f_prev = _numeric_scalar_value(prev_arg.value)
                    if f_prev is not None:
                        used_num_counts.append(f_prev)
                    elif prev_arg.value is not None and not isinstance(prev_arg.value, bool):
                        v_p = str(prev_arg.value).strip().lower()
                        if v_p:
                            used_str_counts[v_p] = used_str_counts.get(v_p, 0) + 1
                            v_p_norm = _normalize_span_text(v_p)
                            if v_p_norm and v_p_norm != v_p:
                                used_str_counts[v_p_norm] = used_str_counts.get(v_p_norm, 0) + 1
                remaining_numeric_claims: Dict[str, float] = {}
                for sk_n, srec_n in term_slots.items():
                    if not eff_backend._is_numeric_carrier(srec_n["carrier"], lattice):
                        continue
                    raw_n = t_raw.get(sk_n)
                    if isinstance(raw_n, dict) and "value" in raw_n:
                        raw_n = raw_n.get("value")
                    f_n = _numeric_scalar_value(raw_n)
                    if f_n is not None:
                        remaining_numeric_claims[sk_n] = f_n
                try:
                    from .grounding_canon import (
                        DERIVATION_MAP_FIELD,
                        EVIDENCE_MAP_FIELD,
                        extract_canonical_span_binding,
                        verify_arithmetic_derivation,
                    )
                except (ImportError, ValueError):
                    from frontends.grounding_canon import (
                        DERIVATION_MAP_FIELD,
                        EVIDENCE_MAP_FIELD,
                        extract_canonical_span_binding,
                        verify_arithmetic_derivation,
                    )
                sibling_ev = t_raw.get(EVIDENCE_MAP_FIELD)
                if not isinstance(sibling_ev, dict):
                    sibling_ev = None
                sibling_deriv = t_raw.get(DERIVATION_MAP_FIELD)
                if not isinstance(sibling_deriv, dict):
                    sibling_deriv = None
                for sk, srec in term_slots.items():
                    remaining_numeric_claims.pop(sk, None)
                    raw_entry = t_raw.get(sk)
                    if raw_entry is None:
                        continue
                    is_req_no_def_pre = bool(srec["required"]) and srec["default_value"] is None
                    raw_val, evidence_span, pre_span_ok = extract_canonical_span_binding(
                        raw_entry,
                        sibling_ev,
                        sk,
                        raw_prompt,
                        span_in_prompt_fn=_is_span_in_prompt,
                        normalize_span_fn=_normalize_span_text,
                        require_min_len=0 if is_req_no_def_pre else 2,
                    )
                    if isinstance(raw_entry, dict) and "value" in raw_entry and "span" in raw_entry and raw_val is None:
                        continue
                    if isinstance(raw_val, dict):
                        val = {dk: dv for dk, dv in raw_val.items() if dv is not None}
                        if not val:
                            continue
                    else:
                        val = raw_val
                    if (
                        isinstance(val, str)
                        and not srec["unit"]
                        and eff_backend._is_numeric_carrier(srec["carrier"], lattice)
                    ):
                        for s_obj_u in srec["slot_objs"]:
                            desc_u = str(get_attr(s_obj_u, "description", "") or "").strip()
                            stripped_u = eff_ua.coerce_contextual_quantity(val, sk, desc_u)
                            if stripped_u != val:
                                val = stripped_u
                                break
                    if srec["enum_values"]:
                        val = _canonicalize_enum_value(val, srec["enum_values"])
                    is_req_no_def = bool(srec["required"]) and srec["default_value"] is None
                    term_owned_asset_vals: Set[str] = set()
                    if grounded_asset_vals and (program.assets or {}):
                        t_inps = set(term.inputs or ())
                        t_pvals = {
                            str(pv.value).strip()
                            for pv in (term.params or {}).values()
                            if pv is not None and pv.value is not None
                        }
                        t_pkeys = {pv.lstrip("$") for pv in t_pvals if pv.startswith("$")}
                        t_plows = {pv.lower() for pv in t_pvals}
                        for ak, av in (program.assets or {}).items():
                            if av is None or av.value is None:
                                continue
                            av_low = str(av.value).strip().lower()
                            if not av_low:
                                continue
                            if ak in t_inps or ak in t_pkeys or av_low in t_plows:
                                term_owned_asset_vals.add(av_low)
                    if (
                        srec["value_class"] != "external_asset"
                        and grounded_asset_vals
                        and _contains_grounded_asset_value(val, grounded_asset_vals)
                        and not (
                            not term_has_ext_asset.get(term.id, False)
                            and is_req_no_def
                            and eff_backend._is_sub_head("str", srec["carrier"], lattice)
                            and _contains_grounded_asset_value(val, term_owned_asset_vals)
                        )
                    ):
                        warnings.append(
                            f"Rejected Stage-2 asset-channel leakage '{term.id}.{sk}'={val!r} already bound as external asset."
                        )
                        continue
                    slot_unit = srec["unit"]
                    is_ident_slot = srec["value_class"] == "identifier"
                    is_schema_closed = False
                    verified_arith_expr: Optional[str] = None
                    if (
                        sibling_deriv is not None
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                    ):
                        raw_d_expr = sibling_deriv.get(sk)
                        if isinstance(raw_d_expr, str) and raw_d_expr.strip():
                            ok_ar, norm_ar = verify_arithmetic_derivation(raw_d_expr, val, prompt_nums)
                            if ok_ar and norm_ar:
                                verified_arith_expr = norm_ar
                    is_grounded = False
                    span_ok = False
                    if verified_arith_expr is not None:
                        is_grounded = True
                    elif evidence_span is not None:
                        span_ok = pre_span_ok
                        if is_ident_slot:
                            is_grounded = span_ok and _is_syntactically_grounded_identifier(
                                str(val), raw_prompt, known_identifiers=known_data_symbols
                            )
                        elif srec["value_class"] == "external_asset":
                            is_grounded = _is_concrete_external_asset(val, raw_prompt)
                        else:
                            is_grounded = span_ok
                    if not is_grounded:
                        direct_ok = _is_grounded_in_prompt(
                            val,
                            raw_prompt,
                            unit_algebra=eff_ua,
                            slot_unit=slot_unit,
                            require_syntactic_identifier=is_ident_slot,
                            allow_normalized_span=(is_req_no_def and not is_ident_slot),
                            slot_name=sk,
                            enum_values=srec["enum_values"],
                            known_identifiers=known_data_symbols,
                            _prompt_nums=prompt_nums,
                        )
                        if not direct_ok and eff_gmode != "legacy_strict":
                            if (
                                is_req_no_def
                                and not is_ident_slot
                                and srec["value_class"] != "external_asset"
                            ):
                                direct_ok = _is_schema_documented_grounded(
                                    val,
                                    raw_prompt,
                                    srec["description"],
                                    unit_algebra=eff_ua,
                                    slot_unit=slot_unit,
                                    slot_name=sk,
                                    enum_values=srec["enum_values"],
                                    known_identifiers=known_data_symbols,
                                    prompt_nums=prompt_nums,
                                )
                        if direct_ok:
                            is_grounded = True
                            if evidence_span is not None and not span_ok:
                                evidence_span = None
                    if is_grounded and not isinstance(val, bool) and verified_arith_expr is None:
                        f_cur = _numeric_scalar_value(val)
                        v_cur_s = str(val).strip().lower()
                        is_num_slot = eff_backend._is_numeric_carrier(srec["carrier"], lattice)
                        if (
                            isinstance(val, str)
                            and not is_num_slot
                            and not slot_unit
                            and f_cur is not None
                        ):
                            avail_n = _count_num_in_multiset(f_cur, prompt_nums)
                            claimed_n = _count_num_in_multiset(f_cur, used_num_counts) + _count_num_in_multiset(
                                f_cur, list(remaining_numeric_claims.values())
                            )
                            val_tok = val.strip()
                            explicitly_quoted = (f"'{val_tok}'" in raw_prompt) or (f'"{val_tok}"' in raw_prompt)
                            if avail_n > 0 and claimed_n >= avail_n and not explicitly_quoted:
                                warnings.append(
                                    f"Rejected numeric-to-string double-spend '{term.id}.{sk}'={val!r} already claimed by numeric slot."
                                )
                                continue
                        if f_cur is not None and (not is_req_no_def or _count_num_in_multiset(f_cur, prior_nums_acc) > 0):
                            avail_n = _count_num_in_multiset(f_cur, prompt_nums)
                            used_n = _count_num_in_multiset(f_cur, used_num_counts)
                            if avail_n > 0 and used_n >= avail_n:
                                warnings.append(
                                    f"Skipped duplicate Stage-2 numeric binding '{term.id}.{sk}'={val!r} (prompt multiset capacity {used_n}/{avail_n} exhausted)."
                                )
                                continue
                            if avail_n == 0 and evidence_span:
                                ev_norm = _normalize_span_text(evidence_span)
                                avail_ev = max(1, _normalize_span_text(raw_prompt).count(ev_norm)) if ev_norm else 1
                                if ev_norm and used_str_counts.get(ev_norm, 0) >= avail_ev:
                                    warnings.append(
                                        f"Skipped duplicate Stage-2 evidence span '{term.id}.{sk}'={evidence_span!r}."
                                    )
                                    continue
                        elif f_cur is None and v_cur_s:
                            v_norm_s = _normalize_span_text(v_cur_s)
                            span_check_s = _normalize_span_text(evidence_span) if evidence_span else (v_norm_s or v_cur_s)
                            avail_s = (
                                max(1, _normalize_span_text(raw_prompt).count(span_check_s))
                                if (evidence_span or v_norm_s)
                                else max(1, prompt_low.count(v_cur_s))
                            )
                            used_s = max(
                                used_str_counts.get(span_check_s, 0),
                                used_str_counts.get(v_cur_s, 0),
                                used_str_counts.get(v_norm_s, 0) if v_norm_s else 0,
                            )
                            if used_s > 0 and used_s >= avail_s:
                                warnings.append(
                                    f"Skipped duplicate Stage-2 string binding '{term.id}.{sk}'={val!r} (prompt span capacity {used_s}/{avail_s} exhausted)."
                                )
                                continue
                    can_estimate = (
                        not is_grounded
                        and eff_est
                        and srec["value_class"] != "external_asset"
                        and is_req_no_def
                    )
                    if not is_grounded and not can_estimate:
                        warnings.append(
                            f"Rejected ungrounded Stage-2 binding '{term.id}.{sk}'={val!r} absent from user prompt."
                        )
                        continue
                    compatible_any = False
                    has_unit_quantity = bool(
                        slot_unit
                        and isinstance(val, str)
                        and unit_algebra is not None
                        and unit_algebra.parse_quantity(val) is not None
                    )
                    for s_obj in srec["slot_objs"]:
                        try:
                            coerced = coerce_literal_for_slot(
                                val, s_obj, unit_algebra=eff_ua, lattice=lattice, backend=eff_backend
                            )
                        except ValueError:
                            if has_unit_quantity and get_attr(s_obj, "unit", None):
                                compatible_any = True
                                break
                            continue
                        if not is_value_compatible_with_primitive_carrier(
                            coerced, s_obj, lattice=lattice, backend=eff_backend
                        ):
                            continue
                        evals = get_attr(s_obj, "enum_values", None) or ()
                        if srec["value_class"] == "enum" and evals:
                            ok_e, _ = validate_enum_slot_value(
                                coerced, s_obj, lattice=lattice, backend=eff_backend
                            )
                            if not ok_e:
                                continue
                        if not is_grounded:
                            invs = get_attr(s_obj, "invariants", ()) or ()
                            if invs:
                                st, _ = RefinementAlgebra.from_invariants(invs).evaluate_literal(
                                    coerced,
                                    enum_values=evals or None,
                                )
                                if st != REFINEMENT_SAT:
                                    continue
                        compatible_any = True
                        break
                    if not compatible_any:
                        warnings.append(
                            f"Rejected carrier-incompatible Stage-2 binding '{term.id}.{sk}'={val!r}."
                        )
                        continue
                    deriv_ev: Optional[str] = None
                    if verified_arith_expr is not None:
                        prov_str = "prompt_derived"
                        deriv_ev = verified_arith_expr
                    elif is_schema_closed:
                        prov_str = "schema_closed"
                    elif is_grounded and evidence_span is not None and span_ok:
                        val_l = str(val).strip().lower() if val is not None else ""
                        ev_l = str(evidence_span).strip().lower()
                        if val_l and val_l not in ev_l:
                            prov_str = "prompt_derived"
                            deriv_ev = str(evidence_span).strip()
                        else:
                            prov_str = "prompt"
                            deriv_ev = str(evidence_span).strip()
                    elif is_grounded:
                        val_l_g = str(val).strip().lower() if val is not None else ""
                        if (
                            srec["value_class"] != "external_asset"
                            and val_l_g
                            and val_l_g not in prompt_low
                        ):
                            prov_str = "prompt_derived"
                        else:
                            prov_str = "prompt"
                    else:
                        prov_str = "estimated"
                    if not is_grounded:
                        warnings.append(
                            f"Accepted model-estimated scalar '{term.id}.{sk}'={val!r} (allow_model_estimated_scalars=True)."
                        )
                    if is_grounded and not is_schema_closed and not isinstance(val, bool) and verified_arith_expr is None:
                        f_bound = _numeric_scalar_value(val)
                        if f_bound is not None:
                            used_num_counts.append(f_bound)
                            if track_cross_term_budget:
                                prior_nums_acc.append(f_bound)
                        elif val is not None:
                            v_b_raw = str(val).strip().lower()
                            v_b_norm = _normalize_span_text(evidence_span) if evidence_span else _normalize_span_text(v_b_raw)
                            for k_b in {k for k in (v_b_raw, v_b_norm) if k}:
                                used_str_counts[k_b] = used_str_counts.get(k_b, 0) + 1
                                if track_cross_term_budget:
                                    prior_strs_acc[k_b] = prior_strs_acc.get(k_b, 0) + 1
                    t_updates[sk] = TermArg(
                        value=val,
                        provenance=prov_str,
                        value_class=srec["value_class"],
                        derivation_evidence=deriv_ev,
                    )
                if t_updates:
                    updates_by_term.setdefault(term.id, {}).update(t_updates)

        if not updates_by_term and not drops_by_term and not inputs_adds_by_term:
            return SchemaBindResult(program=program, warnings=warnings, invoked=True)

        updated_terms = _update_terms_params(
            program.terms, updates_by_term, drops_by_term, inputs_adds_by_term
        )
        updated_prog = program.model_copy(update={"terms": updated_terms})
        return SchemaBindResult(program=updated_prog, warnings=warnings, invoked=True)


def bind_program_to_schemas(
    program: ProgramTerm,
    candidates_by_term: Dict[str, List[Any]],
    generate_fn: Callable[..., str],
    *,
    unit_algebra: Any = None,
    allow_estimated_scalars: Optional[bool] = None,
    lattice: Any = None,
    prior_used_strings: Optional[Dict[str, int]] = None,
    prior_used_numbers: Optional[Sequence[float]] = None,
) -> SchemaBindResult:
    """Functional helper executing Stage 2 closed-loop schema-grounded binding."""
    return SchemaGroundedBinder(generate_fn, allow_estimated_scalars=allow_estimated_scalars).bind(
        program,
        candidates_by_term,
        unit_algebra=unit_algebra,
        allow_estimated_scalars=allow_estimated_scalars,
        lattice=lattice,
        prior_used_strings=prior_used_strings,
        prior_used_numbers=prior_used_numbers,
    )


__all__ = [
    "SLM_PROGRAM_JSON_SCHEMA",
    "SLM_MACRO_PARTITION_JSON_SCHEMA",
    "SLM_SYSTEM_PROMPT_TEMPLATE",
    "SLM_FEW_SHOT_MESSAGES",
    "FrontendCompileResult",
    "SchemaBindResult",
    "IntentDecomposer",
    "SchemaGroundedBinder",
    "bind_program_to_schemas",
    "parse_slm_json_to_program_term",
    "compile_neural_program_term",
    "compile_hierarchical_program_term",
]
