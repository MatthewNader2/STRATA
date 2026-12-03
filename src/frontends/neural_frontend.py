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
import inspect
import json
import keyword
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

try:
    from ..config import settings
    from ..core_calculus import validate_core_expr
    from ..intent_ir import IntentTerm, ProgramTerm, TermArg, infer_loop_var
    from ..schema import (
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
        validate_enum_slot_value,
    )
    from ..type_system import REFINEMENT_SAT, RefinementAlgebra
    from ..utils import extract_json_object
except (ImportError, ValueError):
    from config import settings
    from core_calculus import validate_core_expr
    from intent_ir import IntentTerm, ProgramTerm, TermArg, infer_loop_var
    from schema import (
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
        validate_enum_slot_value,
    )
    from type_system import REFINEMENT_SAT, RefinementAlgebra
    from utils import extract_json_object


_SCALAR_OR_LIST_SCHEMA: Dict[str, Any] = {
    "anyOf": [
        {"type": "string"},
        {"type": "number"},
        {"type": "integer"},
        {"type": "boolean"},
        {"type": "null"},
        {"type": "array", "maxItems": 8, "items": {"type": ["string", "number", "integer", "boolean"]}},
        {
            "type": "object",
            "properties": {
                "value": {},
                "provenance": {"type": "string", "enum": ["prompt", "estimated", "default", "missing"]},
                "value_class": {"type": "string", "enum": ["literal", "external_asset", "identifier", "enum"]},
            },
        },
    ]
}

_TERM_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["id", "intent"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string"},
        "kind": {"type": "string", "enum": ["call", "loop", "branch", "expr"]},
        "intent": {"type": "string"},
        "module_hint": {"type": ["string", "null"]},
        "inputs": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "outputs": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "params": {"type": "object", "maxProperties": 12, "additionalProperties": _SCALAR_OR_LIST_SCHEMA},
        "condition": {"type": ["string", "null"]},
        "expr": {"type": ["string", "null"]},
        "body": {"type": "array", "maxItems": 8, "items": {"type": "object"}},
        "else_body": {"type": "array", "maxItems": 8, "items": {"type": "object"}},
    },
}

SLM_PROGRAM_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["terms"],
    "additionalProperties": False,
    "properties": {
        "assets": {
            "type": "object",
            "maxProperties": 8,
            "additionalProperties": {"type": ["string", "null", "object"]},
        },
        "required_modules": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "terms": {"type": "array", "minItems": 1, "maxItems": 16, "items": _TERM_JSON_SCHEMA},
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
- "terms": list with ONE term per action clause in the user text in order (keep each action together with all its quoted tags and parameters in ONE term rather than splitting an action and its parameter into two terms; if candidate operations are listed above, decompose directly at their operation granularity; if the user request asks for a single operation or calculation, output ONLY 1 term; when the user asks for the same operation across multiple items or combinations, emit one term per combination; order lifecycle steps chronologically: initialize/open before use, and release/finalize resources only at the end; when using kind="loop" or kind="branch", provide both a non-empty "condition" and a non-empty "body" list of child terms; NEVER invent extra summary/output/return/teardown steps not stated by the user, NEVER merge two separate action verbs into one term, NEVER duplicate the same operation twice, and NEVER omit any final output, export, cleanup, or teardown step stated by the user). Each term has:
  - "id": "n1", "n2", ...
  - "kind": "call" (default for any API/library/action step); ONLY use "expr" for pure inline expressions (arithmetic, indexing, comparison, len, lambda) with "expr": "<expression>", or "loop"/"branch" with nested "body"/"else_body" for explicit iteration/conditionals
  - "intent": short neutral description of that single operation
  - "module_hint": matching name from Loaded modules (or explicitly requested library name if not loaded, or null if uncertain)
  - "inputs": list of ONLY earlier term "outputs" names or "assets" keys used by this step (every "assets" key MUST be referenced in "inputs")
  - "outputs": list of 1 short output variable name produced by this step (fresh name distinct from inputs)
  - "params": object containing EVERY explicitly stated number, quantity with physical measurement unit verbatim when stated (e.g. "2.5 kg", "40 cm"), quoted tag/string, or tuple from that clause; preserve numbers verbatim when unitless; NEVER invent unstated parameters
- "deliverable": final output variable name (or null)
- "ambiguities": list of ambiguity reasons (or [])"""

SLM_FEW_SHOT_MESSAGES: List[Dict[str, str]] = [
    {
        "role": "user",
        "content": 'using acme_io, read "in.bin" with tag "A1" and dims (4, 8), scale values with factor 2.0, and save to "out.bin"',
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "assets": {"src": "in.bin", "dst": "out.bin"},
                "required_modules": ["acme_io"],
                "terms": [
                    {
                        "id": "n1",
                        "intent": "load archive",
                        "module_hint": "acme_io",
                        "inputs": ["src"],
                        "outputs": ["v1"],
                        "params": {"tag": "A1", "dims": [4, 8]},
                    },
                    {
                        "id": "n2",
                        "intent": "scale values",
                        "module_hint": "acme_io",
                        "inputs": ["v1"],
                        "outputs": ["v2"],
                        "params": {"factor": 2.0},
                    },
                    {
                        "id": "n3",
                        "intent": "save output",
                        "module_hint": "acme_io",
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
        "content": 'compute score for series "alpha" with weight 3.5',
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
                        "intent": "compute score",
                        "module_hint": None,
                        "inputs": [],
                        "outputs": ["r1"],
                        "params": {"series": "alpha", "weight": 3.5},
                    }
                ],
                "deliverable": "r1",
                "ambiguities": [],
            }
        ),
    },
]

_SCHEMA_BINDER_SYSTEM_PROMPT = """\
You extract concrete parameter values from the user request into typed operation slots.
Rules:
1. Return ONLY a valid JSON object mapping each step id to an object of slot bindings.
2. Output null for ANY slot whose value is NOT explicitly stated in the user request — NEVER guess, invent, or fill defaults yourself.
3. If a slot shows a unit (e.g. unit="kg") and the user request states a quantity with a unit (e.g. "2500 g" or "2.5 kilograms"), copy that quantity string verbatim without manual unit conversion.
4. For pair/tuple slots when the user gives a single square/isotropic integer N (e.g. size 5 for (width, height)), return [N, N].
5. Only bind a parameter to Step nK if the user explicitly specified that value for Step nK itself; NEVER copy parameters from another step's clause onto an unrelated or teardown step (output null instead).
6. For identifier/column/key slots, ONLY bind names explicitly named as identifiers or quoted in the user request — NEVER bind ordinary prose adjectives or nouns (output null instead)."""

_SCHEMA_BINDER_ESTIMATE_SYSTEM_PROMPT = """\
You extract concrete parameter values from the user request into typed operation slots.
Rules:
1. Return ONLY a valid JSON object mapping each step id to an object of slot bindings.
2. Copy EVERY explicitly stated value or unit quantity from the user request verbatim.
3. ONLY for slots marked `required` (no default value) whose value is omitted in the user request, propose a sensible carrier- and constraint-valid value. NEVER invent filenames, URLs, or asset paths (output null if omitted).
4. For optional slots with defaults, output null unless explicitly stated in the user request.
5. For pair/tuple slots when the user gives a single square/isotropic integer N (e.g. size 5 for (width, height)), return [N, N].
6. Only bind a parameter to Step nK if relevant to Step nK itself; NEVER copy unrelated parameters onto teardown steps."""


@dataclass
class FrontendCompileResult:
    ok: bool
    term: Optional[ProgramTerm]
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class SchemaBindResult:
    program: ProgramTerm
    warnings: List[str] = field(default_factory=list)
    invoked: bool = False


_NUM_WORD_ONES: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_NUM_WORD_TENS: Dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_NUM_WORD_SCALES: Dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1000000,
}
_CURRENCY_CHARS = "$€£¥"


def _extract_prompt_numbers(raw_prompt: str) -> List[float]:
    """Scan numeric literals (including thousands commas, currency, %, and base-10 numeral words) without regex."""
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
                    and s[i + 1] in _CURRENCY_CHARS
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
            if i < n and s[i] in _CURRENCY_CHARS:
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

        tok = "".join(c for c in s[start:i] if c not in _CURRENCY_CHARS and c != ",")
        try:
            fval = float(tok)
            if math.isfinite(fval):
                nums.append(fval)
                if i < n and s[i] == "%":
                    nums.append(fval / 100.0)
        except ValueError:
            pass

    # Standard base-10 mathematical numeral words (e.g. "two", "twenty-five", "two hundred")
    raw_words: List[str] = []
    for chunk in s.lower().split():
        for part in chunk.split("-"):
            cleaned = part.strip(".,;:!?()'\"[]{}$€£¥%")
            if cleaned:
                raw_words.append(cleaned)
    active = False
    total_acc = 0
    cur_acc = 0
    for w in raw_words:
        if w in _NUM_WORD_ONES:
            cur_acc += _NUM_WORD_ONES[w]
            active = True
        elif w in _NUM_WORD_TENS:
            cur_acc += _NUM_WORD_TENS[w]
            active = True
        elif w in _NUM_WORD_SCALES:
            scale = _NUM_WORD_SCALES[w]
            if scale >= 1000:
                total_acc += (cur_acc or 1) * scale
                cur_acc = 0
            else:
                cur_acc = (cur_acc or 1) * scale
            active = True
        elif w == "and" and active:
            continue
        else:
            if active:
                nums.append(float(total_acc + cur_acc))
                active = False
                total_acc = 0
                cur_acc = 0
    if active:
        nums.append(float(total_acc + cur_acc))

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


def _is_syntactically_grounded_identifier(v_str: str, raw_prompt: str) -> bool:
    """
    Verify strictly via syntactic cues (zero English word lists) that `v_str` is an explicitly
    named identifier in `raw_prompt`: quoted/backticked string, `_`/digit-bearing identifier,
    or exact-case uppercase/camel identifier — rejecting unquoted all-lowercase prose words.
    """
    clean = v_str.strip()
    if not clean or not raw_prompt:
        return False
    prompt_low = raw_prompt.lower()
    v_low = clean.lower()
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
        if base.endswith("s") and len(base) > 3:
            variants.add(base[:-1])
        elif len(base) >= 3:
            variants.add(base + "s")
    return {x for x in variants if x}


def _slot_bool_grounded_in_prompt(value: bool, slot_name: str, prompt_low: str) -> bool:
    """Check whether a boolean slot is grounded by 'true'/'false' or its slot name token in prompt."""
    if _contains_bounded_token(prompt_low, "true" if value else "false"):
        return True
    if not slot_name or not value:
        return False
    prompt_words = [
        "".join(ch for ch in tok if ch.isalnum())
        for tok in prompt_low.split()
    ]
    prompt_words = [w for w in prompt_words if len(w) >= 3]
    for raw_part in slot_name.lower().split("_"):
        part = raw_part.strip()
        if len(part) < 4:
            continue
        stems = {part}
        for suf in ("ed", "es", "d", "s"):
            if part.endswith(suf) and len(part) - len(suf) >= 4:
                stems.add(part[: -len(suf)])
        for pw in prompt_words:
            if any(pw.startswith(st) or st.startswith(pw) and len(pw) >= 4 for st in stems):
                return True
    return False


def _is_grounded_in_prompt(
    value: Any,
    raw_prompt: str,
    *,
    unit_algebra: Any = None,
    slot_unit: Optional[str] = None,
    require_syntactic_identifier: bool = False,
    slot_name: Optional[str] = None,
    enum_values: Optional[Iterable[Any]] = None,
    _prompt_nums: Optional[List[float]] = None,
) -> bool:
    """Verify strictly without regex that `value` is grounded in `raw_prompt` (exact numeric or unit-quantity match)."""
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
            return _is_syntactically_grounded_identifier(v_str, raw_prompt)
        v_low = v_str.lower()
        if len(v_low) <= 2 and v_low.isalnum():
            return _contains_bounded_token(prompt_low, v_low)
        if v_low in prompt_low:
            return True
        if enum_values:
            for evar in _enum_variants_for_grounding(v_str, enum_values):
                if len(evar) <= 2 and evar.isalnum():
                    if _contains_bounded_token(prompt_low, evar):
                        return True
                elif evar in prompt_low:
                    return True
        if v_str.replace(",", "").replace("-", "").replace(".", "").isdigit():
            try:
                f_str = float(v_str)
                if math.isfinite(f_str) and any(abs(f_str - pn) <= 1e-9 for pn in prompt_nums):
                    return True
            except ValueError:
                pass
        return False

    if isinstance(value, (list, tuple)):
        return bool(value) and all(
            _is_grounded_in_prompt(
                item,
                raw_prompt,
                unit_algebra=unit_algebra,
                slot_unit=slot_unit,
                require_syntactic_identifier=require_syntactic_identifier,
                slot_name=slot_name,
                enum_values=enum_values,
                _prompt_nums=prompt_nums,
            )
            for item in value
        )
    return False


def _has_valid_file_extension(seg: str) -> bool:
    """Return True iff `seg` ends with a valid non-numeric file extension (`stem.ext`)."""
    if "." not in seg or ":" in seg:
        return False
    stem, ext = seg.rsplit(".", 1)
    if not stem or stem.replace(".", "").isdigit():
        return False
    return 1 <= len(ext) <= 6 and ext[0].isascii() and ext[0].isalpha() and ext.isalnum()


def _is_path_or_uri_shape(s: str) -> bool:
    """Return True only if `s` has concrete URI, directory-path, or filename.ext shape (excluding IDs like 2022/AL2562)."""
    if not s or any(ch.isspace() for ch in s):
        return False
    if s.replace(".", "", 1).replace("-", "", 1).isdigit():
        return False
    if "://" in s:
        scheme = s.split("://", 1)[0]
        return bool(scheme) and scheme[0].isascii() and scheme[0].isalpha() and all(
            ch.isalnum() or ch in "+-." for ch in scheme
        )
    if len(s) >= 3 and s[0].isascii() and s[0].isalpha() and s[1] == ":" and s[2] in ("/", "\\"):
        return True
    if "/" in s or "\\" in s:
        if s.startswith(("/", "./", "../", "~/", "\\")):
            return True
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
    valid_provs = ("prompt", "estimated", "default", "missing")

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
    if keyword.iskeyword(cleaned) or cleaned in ("True", "False", "None"):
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
    term_id = str(raw_term.get("id") or f"n{idx_hint}").strip() or f"n{idx_hint}"
    raw_kind = str(raw_term.get("kind") or "call").strip().lower()
    kind = raw_kind if raw_kind in ("call", "loop", "branch", "expr") else "call"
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
                if p_norm.provenance == "prompt" and p_norm.value is not None:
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

    output_remap: Dict[str, str] = {}
    terms: List[IntentTerm] = []
    seen_term_ids: Set[str] = set()
    for idx, rt in enumerate(raw_terms, start=1):
        if not isinstance(rt, dict):
            return FrontendCompileResult(ok=False, term=None, error=f"Term entry at index {idx - 1} is not a JSON object.")
        term_obj = _build_intent_term(rt, str(idx), raw_prompt, assets_out, warnings, grounded_val_to_key, output_remap)
        if not term_obj.intent:
            return FrontendCompileResult(ok=False, term=None, error=f"IntentTerm '{term_obj.id}' has empty intent.")
        if term_obj.id in seen_term_ids:
            fresh_tid = f"n{idx}"
            suf = 2
            while fresh_tid in seen_term_ids:
                fresh_tid = f"n{idx}_{suf}"
                suf += 1
            term_obj = term_obj.model_copy(update={"id": fresh_tid})
        seen_term_ids.add(term_obj.id)
        terms.append(term_obj)

    raw_deliv = data.get("deliverable")
    deliverable = str(raw_deliv).strip() if isinstance(raw_deliv, str) and raw_deliv.strip() else None
    if deliverable is not None:
        deliverable = output_remap.get(deliverable, deliverable)

    init_ctx = {str(k).strip(): str(v).strip() for k, v in (initial_context or {}).items() if str(k).strip()}
    fn_params = [str(p).strip() for p in function_params if str(p).strip()]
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

    raw_amb = data.get("ambiguities") or []
    ambiguities = [str(a).strip() for a in raw_amb if isinstance(a, str) and str(a).strip()] if isinstance(raw_amb, list) else []

    raw_req = data.get("required_modules") if "required_modules" in data else (data.get("required_domains") or [])
    req_mods = (
        list(
            dict.fromkeys(
                str(r).strip().lower()
                for r in raw_req
                if isinstance(r, str) and str(r).strip()
            )
        )
        if isinstance(raw_req, list)
        else []
    )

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
        return FrontendCompileResult(ok=False, term=None, error="; ".join(dag_errs), warnings=warnings)

    return FrontendCompileResult(ok=True, term=prog, error=None, warnings=warnings)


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
    fn_params = [str(p).strip() for p in function_params if str(p).strip()]
    ctx_items = [f"{k}: {v}" for k, v in sorted(init_ctx.items())]
    for fp in fn_params:
        if fp not in init_ctx:
            ctx_items.append(f"{fp}: any")
    if ctx_items:
        avail_block += (
            "\nPre-bound context variables (available directly in term inputs; do NOT re-bind as file assets): "
            + ", ".join(ctx_items)
            + "\n"
        )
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
    try:
        sig = inspect.signature(generate_fn)
        accepts_few_shot = "few_shot" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_few_shot = False
    active_schema = SLM_PROGRAM_TUPLE_JSON_SCHEMA if (function_name or return_vars) else SLM_PROGRAM_JSON_SCHEMA
    try:
        if accepts_few_shot:
            active_few_shot = list(SLM_FEW_SHOT_MESSAGES[-2:]) if sigs else list(SLM_FEW_SHOT_MESSAGES)
            raw_resp = generate_fn(user_input, active_schema, sys_prompt, few_shot=active_few_shot)
        else:
            raw_resp = generate_fn(user_input, active_schema, sys_prompt)
    except Exception as exc:
        return FrontendCompileResult(ok=False, term=None, error=f"SLM generation failed: {exc}")
    return parse_slm_json_to_program_term(
        raw_resp,
        text,
        initial_context=init_ctx,
        function_name=function_name,
        function_params=fn_params,
        function_defaults=function_defaults,
        target_var=target_var,
        return_vars=return_vars,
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
        )


def _slot_to_nullable_json_schema(slot_obj: Any) -> Dict[str, Any]:
    """Convert a domain SlotSpec into a GBNF-compatible nullable JSON Schema allowing explicit null abstention."""
    car = str(get_attr(slot_obj, "carrier", None) or get_attr(slot_obj, "type_name", "") or "any").strip()
    base = car.split("[", 1)[0].strip().lower()
    enum_vals = get_attr(slot_obj, "enum_values", None)
    if enum_vals:
        if base in ("list", "tuple", "sequence", "array"):
            return {
                "type": ["array", "null"],
                "maxItems": 8,
                "items": {"enum": list(enum_vals)},
            }
        opts = list(enum_vals)
        if None not in opts:
            opts.append(None)
        return {"enum": opts}
    if get_attr(slot_obj, "unit", None) and base in ("int", "integer", "float", "number", "scalar"):
        return {"type": ["number", "string", "null"]}
    if base in ("int", "integer"):
        return {"type": ["integer", "null"]}
    if base in ("float", "number", "scalar"):
        return {"type": ["number", "null"]}
    if base in ("bool", "boolean"):
        return {"type": ["boolean", "null"]}
    if base in ("str", "string"):
        return {"type": ["string", "null"]}
    if base in ("list", "tuple", "sequence", "array"):
        return {
            "type": ["array", "null"],
            "maxItems": 8,
            "items": {"type": ["string", "number", "integer", "boolean"]},
        }
    if base in ("dict", "mapping"):
        s_meta = get_attr(slot_obj, "schema_meta", None)
        sub_props = s_meta.get("properties") if isinstance(s_meta, dict) else None
        if isinstance(sub_props, dict) and 1 <= len(sub_props) <= 6:
            json_type_map = {
                "int": "integer",
                "integer": "integer",
                "float": "number",
                "number": "number",
                "bool": "boolean",
                "boolean": "boolean",
                "str": "string",
                "string": "string",
            }
            prop_schemas = {
                str(pk): {"type": [json_type_map.get(str(pt).strip().lower(), "string"), "null"]}
                for pk, pt in sub_props.items()
            }
            return {
                "anyOf": [
                    {"type": "object", "properties": prop_schemas, "additionalProperties": True},
                    {"type": "null"},
                ]
            }
        return {"type": ["object", "null"]}
    if base == "axis":
        return {"type": ["integer", "string", "null"]}
    return {"type": ["string", "number", "integer", "boolean", "null"]}


def _merge_nullable_schemas(s1: Dict[str, Any], s2: Dict[str, Any]) -> Dict[str, Any]:
    if s1 == s2:
        return s1
    if "enum" in s1 and "enum" in s2:
        merged_enum = list(s1["enum"])
        for x in s2["enum"]:
            if x not in merged_enum:
                merged_enum.append(x)
        return {"enum": merged_enum}
    if "items" in s1 and "items" in s2 and isinstance(s1["items"], dict) and isinstance(s2["items"], dict):
        if "enum" in s1["items"] and "enum" in s2["items"]:
            merged_items_enum = list(s1["items"]["enum"])
            for x in s2["items"]["enum"]:
                if x not in merged_items_enum:
                    merged_items_enum.append(x)
            return {"type": ["array", "null"], "maxItems": 8, "items": {"enum": merged_items_enum}}
    t1 = s1.get("type")
    t2 = s2.get("type")
    if t1 and t2 and "items" not in s1 and "items" not in s2:
        types1 = [t1] if isinstance(t1, str) else list(t1)
        types2 = [t2] if isinstance(t2, str) else list(t2)
        union_t = list(dict.fromkeys(types1 + types2))
        if "null" not in union_t:
            union_t.append("null")
        return {"type": union_t}
    return s1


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


def _slot_name_in_prompt(slot_name: str, prompt_low: str) -> bool:
    if _contains_bounded_token(prompt_low, slot_name.lower()):
        return True
    for part in slot_name.lower().split("_"):
        if len(part) >= 3 and _contains_bounded_token(prompt_low, part):
            return True
    return False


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
        max_batch_leaves: int = 36,
        allow_estimated_scalars: Optional[bool] = None,
    ) -> None:
        self.generate_fn = generate_fn
        self.top_m = max(1, int(top_m))
        self.max_slots_per_term = max(1, int(max_slots_per_term))
        self.max_batch_leaves = max(1, int(max_batch_leaves))
        self.allow_estimated_scalars = allow_estimated_scalars

    @staticmethod
    def _already_prompt_bound_compatible(
        term: IntentTerm,
        slot_name: str,
        slot_obj: Any,
        unit_algebra: Any,
        *,
        raw_prompt: str = "",
    ) -> bool:
        existing = term.params.get(slot_name)
        if existing is None or existing.provenance != "prompt" or existing.value is None:
            return False
        if derive_value_class(slot_obj) == "identifier" and raw_prompt:
            if not _is_grounded_in_prompt(existing.value, raw_prompt, require_syntactic_identifier=True):
                return False
        try:
            coerced = coerce_literal_for_slot(existing.value, slot_obj, unit_algebra=unit_algebra)
        except ValueError:
            return False
        if not is_value_compatible_with_primitive_carrier(coerced, slot_obj):
            return False
        if derive_value_class(slot_obj) == "enum":
            enum_vals = get_attr(slot_obj, "enum_values", None) or ()
            if enum_vals:
                ok_e, _ = validate_enum_slot_value(coerced, slot_obj)
                if not ok_e:
                    return False
        return True

    def bind(
        self,
        program: ProgramTerm,
        candidates_by_term: Dict[str, List[Any]],
        *,
        unit_algebra: Any = None,
        allow_estimated_scalars: Optional[bool] = None,
    ) -> SchemaBindResult:
        if program.source_mode != "slm_compiled" or not program.raw_prompt:
            return SchemaBindResult(program=program, invoked=False)

        if allow_estimated_scalars is not None:
            eff_est = bool(allow_estimated_scalars)
        elif self.allow_estimated_scalars is not None:
            eff_est = bool(self.allow_estimated_scalars)
        else:
            eff_est = bool(settings.allow_model_estimated_scalars)
        raw_prompt = program.raw_prompt
        prompt_nums = _extract_prompt_numbers(raw_prompt)
        grounded_asset_vals = {
            str(v).strip().lower()
            for v in program.grounded_assets().values()
            if v is not None and str(v).strip()
        }
        warnings: List[str] = []
        drops_by_term: Dict[str, Set[str]] = {}
        inputs_adds_by_term: Dict[str, List[str]] = {}
        known_data_symbols: Set[str] = {
            str(k).strip().lstrip("$")
            for k in (getattr(program, "initial_context", None) or {}).keys()
            if str(k).strip()
        }

        # Build per-term ordered candidate slot specifications
        term_specs: List[Tuple[IntentTerm, Dict[str, Dict[str, Any]]]] = []
        for term in program.flatten_terms():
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

            slot_records: Dict[str, Dict[str, Any]] = {}
            data_slot_candidates: Set[str] = set()
            non_data_slot_candidates: Set[str] = set()
            for cand in cands:
                morph = get_attr(cand, "morphism", cand)
                raw_dom = get_attr(morph, "domain", {}) or {}
                if not isinstance(raw_dom, dict):
                    continue
                for sname, s_obj in raw_dom.items():
                    s_key = str(sname)
                    vc = derive_value_class(s_obj)
                    if vc == "data":
                        data_slot_candidates.add(s_key)
                        continue
                    non_data_slot_candidates.add(s_key)
                    if vc not in ("literal", "enum", "identifier"):
                        continue
                    existing = term.params.get(s_key)
                    if (
                        vc == "identifier"
                        and existing is not None
                        and existing.provenance == "prompt"
                        and existing.value is not None
                        and not _is_grounded_in_prompt(
                            existing.value, raw_prompt, require_syntactic_identifier=True
                        )
                    ):
                        t_drops = drops_by_term.setdefault(term.id, set())
                        if s_key not in t_drops:
                            t_drops.add(s_key)
                            warnings.append(
                                f"Stripped ungrounded Stage-1 prose identifier '{term.id}.{s_key}'={existing.value!r}."
                            )
                    if self._already_prompt_bound_compatible(
                        term, s_key, s_obj, unit_algebra, raw_prompt=raw_prompt
                    ):
                        continue

                    sch = _slot_to_nullable_json_schema(s_obj)
                    is_req = bool(get_attr(s_obj, "required", True))
                    def_val = get_attr(s_obj, "default_value", None)
                    slot_unit = get_attr(s_obj, "unit", None)
                    carrier = str(get_attr(s_obj, "carrier", None) or "any").strip()
                    desc = str(get_attr(s_obj, "description", "") or "").strip()
                    enum_vals = list(get_attr(s_obj, "enum_values", None) or ())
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

            if not slot_records:
                continue

            ordered_names = sorted(
                slot_records.keys(),
                key=lambda k: (
                    0 if (slot_records[k]["required"] and slot_records[k]["default_value"] is None) else (1 if slot_records[k]["required"] else 2),
                ),
            )[: self.max_slots_per_term]
            term_slots = {k: slot_records[k] for k in ordered_names}
            term_specs.append((term, term_slots))

        if not term_specs:
            if drops_by_term or inputs_adds_by_term:
                updated_terms = _update_terms_params(
                    program.terms, {}, drops_by_term, inputs_adds_by_term
                )
                updated_prog = program.model_copy(update={"terms": updated_terms})
                return SchemaBindResult(program=updated_prog, warnings=warnings, invoked=False)
            return SchemaBindResult(program=program, warnings=[], invoked=False)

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

        updates_by_term: Dict[str, Dict[str, TermArg]] = {}
        for batch in batches:
            batch_props: Dict[str, Dict[str, Any]] = {}
            prompt_sections: List[str] = [f"User request: {raw_prompt}", "", "Target operation steps and slots:"]

            for term, term_slots in batch:
                t_drops = drops_by_term.get(term.id) or set()
                slot_props = {sk: srec["schema"] for sk, srec in term_slots.items()}
                batch_props[term.id] = {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": slot_props,
                    "required": list(term_slots.keys()),
                }

                hint_pairs = [
                    f"{pk}={pv.value!r}"
                    for pk, pv in term.params.items()
                    if pk not in t_drops
                    and pv.provenance == "prompt"
                    and pv.value is not None
                    and pv.value_class != "external_asset"
                ]
                hint_str = f" (extracted hints: {', '.join(hint_pairs)})" if hint_pairs else ""
                prompt_sections.append(f"Step {term.id} ({term.intent}){hint_str}:")
                for sk, srec in term_slots.items():
                    req_tag = "required" if (srec["required"] and srec["default_value"] is None) else f"optional, default={srec['default_value']!r}"
                    unit_tag = f", unit={srec['unit']}" if srec["unit"] else ""
                    enum_tag = f", allowed={srec['enum_values']}" if srec["enum_values"] else ""
                    inv_tag = f", constraints={srec['invariants']}" if srec["invariants"] else ""
                    desc_tag = f": {srec['description']}" if srec["description"] else ""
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
            sys_prompt_stage2 = (
                _SCHEMA_BINDER_ESTIMATE_SYSTEM_PROMPT if eff_est else _SCHEMA_BINDER_SYSTEM_PROMPT
            )
            try:
                raw_out = self.generate_fn(user_msg, batch_schema, sys_prompt_stage2)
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
                required_bound_nums: List[float] = []
                required_bound_strs: Set[str] = set()
                prompt_low = raw_prompt.lower()
                for sk_prev, prev_arg in (term.params or {}).items():
                    if prev_arg is not None and prev_arg.provenance == "prompt" and prev_arg.value_class != "external_asset":
                        f_prev = _numeric_scalar_value(prev_arg.value)
                        if f_prev is not None:
                            required_bound_nums.append(f_prev)
                        if prev_arg.value is not None and str(prev_arg.value).strip():
                            required_bound_strs.add(str(prev_arg.value).strip().lower())
                for sk, srec in term_slots.items():
                    if sk not in t_raw or t_raw[sk] is None:
                        continue
                    val = t_raw[sk]
                    if srec["enum_values"]:
                        val = _canonicalize_enum_value(val, srec["enum_values"])
                    if grounded_asset_vals and _contains_grounded_asset_value(val, grounded_asset_vals):
                        warnings.append(
                            f"Rejected Stage-2 asset-channel leakage '{term.id}.{sk}'={val!r} already bound as external asset."
                        )
                        continue
                    is_req_no_def = bool(srec["required"]) and srec["default_value"] is None
                    slot_unit = srec["unit"]
                    is_ident_slot = srec["value_class"] == "identifier"
                    is_grounded = _is_grounded_in_prompt(
                        val,
                        raw_prompt,
                        unit_algebra=unit_algebra,
                        slot_unit=slot_unit,
                        require_syntactic_identifier=is_ident_slot,
                        slot_name=sk,
                        enum_values=srec["enum_values"],
                        _prompt_nums=prompt_nums,
                    )
                    if is_grounded and not is_req_no_def:
                        f_cur = _numeric_scalar_value(val)
                        v_cur_s = str(val).strip().lower()
                        is_dup_num = f_cur is not None and any(abs(f_cur - rf) <= 1e-9 for rf in required_bound_nums)
                        is_dup_str = bool(v_cur_s) and srec["default_value"] is not None and v_cur_s in required_bound_strs
                        if (is_dup_num or is_dup_str) and not _slot_name_in_prompt(sk, prompt_low):
                            warnings.append(
                                f"Skipped duplicate optional Stage-2 binding '{term.id}.{sk}'={val!r}."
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
                            coerced = coerce_literal_for_slot(val, s_obj, unit_algebra=unit_algebra)
                        except ValueError:
                            if has_unit_quantity and get_attr(s_obj, "unit", None):
                                compatible_any = True
                                break
                            continue
                        if not is_value_compatible_with_primitive_carrier(coerced, s_obj):
                            continue
                        evals = get_attr(s_obj, "enum_values", None) or ()
                        if srec["value_class"] == "enum" and evals:
                            ok_e, _ = validate_enum_slot_value(coerced, s_obj)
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
                    prov_str = "prompt" if is_grounded else "estimated"
                    if not is_grounded:
                        warnings.append(
                            f"Accepted model-estimated scalar '{term.id}.{sk}'={val!r} (allow_model_estimated_scalars=True)."
                        )
                    if is_grounded and is_req_no_def:
                        f_bound = _numeric_scalar_value(val)
                        if f_bound is not None:
                            required_bound_nums.append(f_bound)
                        if val is not None and str(val).strip():
                            required_bound_strs.add(str(val).strip().lower())
                    t_updates[sk] = TermArg(
                        value=val,
                        provenance=prov_str,
                        value_class=srec["value_class"],
                    )
                if t_updates:
                    updates_by_term[term.id] = t_updates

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
) -> SchemaBindResult:
    """Functional helper executing Stage 2 closed-loop schema-grounded binding."""
    return SchemaGroundedBinder(generate_fn, allow_estimated_scalars=allow_estimated_scalars).bind(
        program,
        candidates_by_term,
        unit_algebra=unit_algebra,
        allow_estimated_scalars=allow_estimated_scalars,
    )


__all__ = [
    "SLM_PROGRAM_JSON_SCHEMA",
    "SLM_SYSTEM_PROMPT_TEMPLATE",
    "SLM_FEW_SHOT_MESSAGES",
    "FrontendCompileResult",
    "SchemaBindResult",
    "IntentDecomposer",
    "SchemaGroundedBinder",
    "bind_program_to_schemas",
    "parse_slm_json_to_program_term",
    "compile_neural_program_term",
]
