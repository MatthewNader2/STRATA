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
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

try:
    from ..intent_ir import IntentTerm, ProgramTerm, TermArg, infer_loop_var
    from ..schema import (
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
    )
    from ..utils import extract_json_object
except (ImportError, ValueError):
    from intent_ir import IntentTerm, ProgramTerm, TermArg, infer_loop_var
    from schema import (
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_value_compatible_with_primitive_carrier,
    )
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
        "kind": {"type": "string", "enum": ["call", "loop", "branch"]},
        "intent": {"type": "string"},
        "module_hint": {"type": ["string", "null"]},
        "inputs": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "outputs": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "params": {"type": "object", "maxProperties": 12, "additionalProperties": _SCALAR_OR_LIST_SCHEMA},
        "condition": {"type": ["string", "null"]},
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

SLM_SYSTEM_PROMPT_TEMPLATE = """\
Convert every action in the user request into an ordered JSON pipeline of atomic steps.
Loaded modules: {loaded_modules}

Output ONLY one valid JSON object with:
- "assets": object mapping short key to every concrete input or output file path or URI verbatim from the user text (ONLY paths with file extensions or / : separators; NEVER put plain IDs, tags, or generic nouns in assets; use {{}} if none).
- "required_modules": list of library/package names ONLY when the user explicitly writes "using X" or "in library X" (verbatim, even if NOT in Loaded modules); otherwise [].
- "terms": list with ONE term per comma-separated action clause in the user text in order (keep each action together with all its quoted tags and "at"/"with"/"on"/"for"/"over"/"into" parameters in ONE term rather than splitting an action and its parameter into two terms; NEVER merge two separate action verbs into one term and NEVER omit any final output, export, cleanup, or teardown step stated by the user). Each term has:
  - "id": "n1", "n2", ...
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
        "content": 'load "raw.dat", transform with factor 2.5 and offset 1, and compute metric',
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "assets": {"src": "raw.dat"},
                "required_modules": [],
                "terms": [
                    {"id": "n1", "intent": "load data from file", "module_hint": None, "inputs": ["src"], "outputs": ["d1"], "params": {}},
                    {"id": "n2", "intent": "transform values", "module_hint": None, "inputs": ["d1"], "outputs": ["d2"], "params": {"factor": 2.5, "offset": 1}},
                    {"id": "n3", "intent": "compute metric", "module_hint": None, "inputs": ["d2"], "outputs": ["m1"], "params": {}},
                ],
                "deliverable": "m1",
                "ambiguities": [],
            }
        ),
    },
    {
        "role": "user",
        "content": 'using demo_pkg, read "input.bin" tag "K7" at 4.2, transform format, and save to "result.bin"',
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "assets": {"src": "input.bin", "dst": "result.bin"},
                "required_modules": ["demo_pkg"],
                "terms": [
                    {"id": "n1", "intent": "read data from file", "module_hint": "demo_pkg", "inputs": ["src"], "outputs": ["r1"], "params": {"tag": "K7", "level": 4.2}},
                    {"id": "n2", "intent": "transform format", "module_hint": "demo_pkg", "inputs": ["r1"], "outputs": ["r2"], "params": {}},
                    {"id": "n3", "intent": "save data to file", "module_hint": "demo_pkg", "inputs": ["r2", "dst"], "outputs": ["saved1"], "params": {}},
                ],
                "deliverable": "saved1",
                "ambiguities": [],
            }
        ),
    },
    {
        "role": "user",
        "content": "initialize engine, create canvas of size (320, 240), update canvas, and shut down engine",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [
                    {"id": "n1", "intent": "initialize engine", "module_hint": None, "inputs": [], "outputs": ["eng1"], "params": {}},
                    {"id": "n2", "intent": "create canvas", "module_hint": None, "inputs": ["eng1"], "outputs": ["c1"], "params": {"size": [320, 240]}},
                    {"id": "n3", "intent": "update canvas", "module_hint": None, "inputs": ["c1"], "outputs": ["u1"], "params": {}},
                    {"id": "n4", "intent": "shut down engine", "module_hint": None, "inputs": [], "outputs": ["done1"], "params": {}},
                ],
                "deliverable": "done1",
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
5. Only bind a parameter to Step nK if the user explicitly specified that value for Step nK itself; NEVER copy parameters from another step's clause onto an unrelated or teardown step (output null instead)."""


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


def _extract_prompt_numbers(raw_prompt: str) -> List[float]:
    """Scan numeric literals in `raw_prompt` without regex, ignoring identifier digits like 'X2'."""
    s = str(raw_prompt or "")
    n = len(s)
    nums: List[float] = []
    i = 0
    while i < n:
        ch = s[i]
        is_unary_sign = (
            ch in ("+", "-")
            and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_"))
            and i + 1 < n
            and (s[i + 1].isdigit() or (s[i + 1] == "." and i + 2 < n and s[i + 2].isdigit()))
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
        while i < n and s[i].isdigit():
            i += 1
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

        tok = s[start:i]
        try:
            fval = float(tok)
            if math.isfinite(fval):
                nums.append(fval)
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


def _is_grounded_in_prompt(
    value: Any,
    raw_prompt: str,
    *,
    unit_algebra: Any = None,
    slot_unit: Optional[str] = None,
    _prompt_nums: Optional[List[float]] = None,
) -> bool:
    """Verify strictly without regex that `value` is grounded in `raw_prompt` (exact numeric or unit-quantity match)."""
    if value is None or not raw_prompt:
        return False
    prompt_low = raw_prompt.lower()
    if isinstance(value, bool):
        return _contains_bounded_token(prompt_low, "true" if value else "false")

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
        v_low = v_str.lower()
        if len(v_low) <= 2 and v_low.isalnum():
            return _contains_bounded_token(prompt_low, v_low)
        return v_low in prompt_low

    if isinstance(value, (list, tuple)):
        return bool(value) and all(
            _is_grounded_in_prompt(
                item,
                raw_prompt,
                unit_algebra=unit_algebra,
                slot_unit=slot_unit,
                _prompt_nums=prompt_nums,
            )
            for item in value
        )
    return False


def _is_path_or_uri_shape(s: str) -> bool:
    """Return True only if `s` has concrete URI, directory-path, or filename.ext shape."""
    if not s or any(ch.isspace() for ch in s):
        return False
    if s.replace(".", "", 1).replace("-", "", 1).isdigit():
        return False
    if "://" in s:
        scheme = s.split("://", 1)[0]
        return bool(scheme) and scheme[0].isascii() and scheme[0].isalpha() and all(
            ch.isalnum() or ch in "+-." for ch in scheme
        )
    if "/" in s or "\\" in s:
        return True
    if len(s) >= 3 and s[0].isascii() and s[0].isalpha() and s[1] == ":" and s[2] in ("/", "\\"):
        return True
    if "." in s and ":" not in s:
        stem, ext = s.rsplit(".", 1)
        if not stem or stem.replace(".", "").isdigit():
            return False
        if 1 <= len(ext) <= 6 and ext[0].isascii() and ext[0].isalpha() and ext.isalnum():
            return True
    return False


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
    valid_classes = ("literal", "external_asset", "identifier", "enum")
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

    grounded = _is_grounded_in_prompt(val, raw_prompt)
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
    kind = raw_kind if raw_kind in ("call", "loop", "branch") else "call"
    intent = str(raw_term.get("intent") or raw_term.get("op") or "").strip()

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
        body=body_terms,
        else_body=else_terms,
    )


def _collect_defined_symbols(terms: List[IntentTerm], seed_syms: Set[str]) -> Set[str]:
    syms = set(seed_syms)
    for term in terms:
        if term.id:
            syms.add(term.id)
        for o in term.outputs:
            if o:
                syms.add(o)
        if term.kind == "loop":
            lv = infer_loop_var(term)
            if lv:
                syms.add(lv)
        if term.body:
            syms.update(_collect_defined_symbols(term.body, set()))
        if term.else_body:
            syms.update(_collect_defined_symbols(term.else_body, set()))
    return syms


def _prune_undefined_inputs(
    terms: List[IntentTerm],
    defined_syms: Set[str],
    warnings: List[str],
) -> List[IntentTerm]:
    """Pure scope projection: drop undefined symbolic input references and non-block call conditions."""
    out: List[IntentTerm] = []
    for term in terms:
        new_body = _prune_undefined_inputs(term.body, defined_syms, warnings) if term.body else []
        new_else = _prune_undefined_inputs(term.else_body, defined_syms, warnings) if term.else_body else []
        new_inputs = [inp for inp in term.inputs if inp in defined_syms]
        if len(new_inputs) != len(term.inputs):
            dropped = [inp for inp in term.inputs if inp not in defined_syms]
            warnings.append(f"Dropped undefined SLM input reference(s) {dropped} on term '{term.id}'.")
        new_cond = None if (term.kind == "call" and term.condition is not None) else term.condition
        if len(new_inputs) != len(term.inputs) or new_cond != term.condition or term.body or term.else_body:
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
    return out


def parse_slm_json_to_program_term(raw_text: str, raw_prompt: str) -> FrontendCompileResult:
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
    for idx, rt in enumerate(raw_terms, start=1):
        if not isinstance(rt, dict):
            return FrontendCompileResult(ok=False, term=None, error=f"Term entry at index {idx - 1} is not a JSON object.")
        term_obj = _build_intent_term(rt, str(idx), raw_prompt, assets_out, warnings, grounded_val_to_key, output_remap)
        if not term_obj.intent:
            return FrontendCompileResult(ok=False, term=None, error=f"IntentTerm '{term_obj.id}' has empty intent.")
        terms.append(term_obj)

    raw_deliv = data.get("deliverable")
    deliverable = str(raw_deliv).strip() if isinstance(raw_deliv, str) and raw_deliv.strip() else None
    if deliverable is not None:
        deliverable = output_remap.get(deliverable, deliverable)

    terms, deliverable = _ssa_rename_terms(terms, set(assets_out.keys()), deliverable)
    all_defined_syms = _collect_defined_symbols(terms, set(assets_out.keys()))
    terms = _prune_undefined_inputs(terms, all_defined_syms, warnings)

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
) -> FrontendCompileResult:
    """Invoke `generate_fn(prompt, schema, system_prompt)` and compile the response into ProgramTerm."""
    text = str(prompt or "").strip()
    if not text:
        return FrontendCompileResult(ok=False, term=None, error="Empty prompt.")
    mods = sorted({str(m).strip() for m in loaded_modules if str(m).strip()})
    mod_str = ", ".join(mods) if mods else "(infer purely from neutral API operations)"
    sys_prompt = SLM_SYSTEM_PROMPT_TEMPLATE.format(loaded_modules=mod_str)
    accepts_few_shot = False
    try:
        sig = inspect.signature(generate_fn)
        accepts_few_shot = "few_shot" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_few_shot = False
    try:
        if accepts_few_shot:
            raw_resp = generate_fn(text, SLM_PROGRAM_JSON_SCHEMA, sys_prompt, few_shot=list(SLM_FEW_SHOT_MESSAGES))
        else:
            raw_resp = generate_fn(text, SLM_PROGRAM_JSON_SCHEMA, sys_prompt)
    except Exception as exc:
        return FrontendCompileResult(ok=False, term=None, error=f"SLM generation failed: {exc}")
    return parse_slm_json_to_program_term(raw_resp, text)


class IntentDecomposer:
    """Stage 1 neural intent-term decomposer producing a typed-input structural ProgramTerm DAG."""

    def __init__(self, generate_fn: Callable[..., str]) -> None:
        self.generate_fn = generate_fn

    def compile(self, prompt: str, loaded_modules: Iterable[str] = ()) -> FrontendCompileResult:
        return compile_neural_program_term(prompt, self.generate_fn, loaded_modules=loaded_modules)


def _slot_to_nullable_json_schema(slot_obj: Any) -> Dict[str, Any]:
    """Convert a domain SlotSpec into a GBNF-compatible nullable JSON Schema allowing explicit null abstention."""
    enum_vals = get_attr(slot_obj, "enum_values", None)
    if enum_vals:
        opts = list(enum_vals)
        if None not in opts:
            opts.append(None)
        return {"enum": opts}
    car = str(get_attr(slot_obj, "carrier", None) or get_attr(slot_obj, "type_name", "") or "any").strip()
    base = car.split("[", 1)[0].strip().lower()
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
        return {"type": ["object", "null"]}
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


def _update_terms_params(terms: List[IntentTerm], updates_by_term: Dict[str, Dict[str, TermArg]]) -> List[IntentTerm]:
    out: List[IntentTerm] = []
    for term in terms:
        upd_body = _update_terms_params(term.body, updates_by_term) if term.body else []
        upd_else = _update_terms_params(term.else_body, updates_by_term) if term.else_body else []
        if term.id in updates_by_term:
            merged_params = dict(term.params)
            merged_params.update(updates_by_term[term.id])
            out.append(term.model_copy(update={"params": merged_params, "body": upd_body, "else_body": upd_else}))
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
    ) -> None:
        self.generate_fn = generate_fn
        self.top_m = max(1, int(top_m))
        self.max_slots_per_term = max(1, int(max_slots_per_term))
        self.max_batch_leaves = max(1, int(max_batch_leaves))

    @staticmethod
    def _already_prompt_bound_compatible(
        term: IntentTerm,
        slot_name: str,
        slot_obj: Any,
        unit_algebra: Any,
    ) -> bool:
        existing = term.params.get(slot_name)
        if existing is None or existing.provenance != "prompt" or existing.value is None:
            return False
        try:
            coerced = coerce_literal_for_slot(existing.value, slot_obj, unit_algebra=unit_algebra)
        except ValueError:
            return False
        if not is_value_compatible_with_primitive_carrier(coerced, slot_obj):
            return False
        if derive_value_class(slot_obj) == "enum":
            enum_vals = get_attr(slot_obj, "enum_values", None) or ()
            if enum_vals and coerced not in enum_vals and str(coerced) not in {str(ev) for ev in enum_vals}:
                return False
        return True

    def bind(
        self,
        program: ProgramTerm,
        candidates_by_term: Dict[str, List[Any]],
        *,
        unit_algebra: Any = None,
    ) -> SchemaBindResult:
        if program.source_mode != "slm_compiled" or not program.raw_prompt:
            return SchemaBindResult(program=program, invoked=False)

        raw_prompt = program.raw_prompt
        prompt_nums = _extract_prompt_numbers(raw_prompt)
        grounded_asset_vals = {
            str(v).strip().lower()
            for v in program.grounded_assets().values()
            if v is not None and str(v).strip()
        }
        warnings: List[str] = []

        # Build per-term ordered candidate slot specifications
        term_specs: List[Tuple[IntentTerm, Dict[str, Dict[str, Any]]]] = []
        for term in program.flatten_terms():
            if term.kind != "call":
                continue
            cands = (candidates_by_term.get(term.id) or ())[: self.top_m]
            if not cands:
                continue

            slot_records: Dict[str, Dict[str, Any]] = {}
            for cand in cands:
                morph = get_attr(cand, "morphism", cand)
                raw_dom = get_attr(morph, "domain", {}) or {}
                if not isinstance(raw_dom, dict):
                    continue
                for sname, s_obj in raw_dom.items():
                    s_key = str(sname)
                    vc = derive_value_class(s_obj)
                    if vc not in ("literal", "enum", "identifier"):
                        continue
                    if self._already_prompt_bound_compatible(term, s_key, s_obj, unit_algebra):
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
                    if pv.provenance == "prompt" and pv.value is not None and pv.value_class != "external_asset"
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
            try:
                raw_out = self.generate_fn(user_msg, batch_schema, _SCHEMA_BINDER_SYSTEM_PROMPT)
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
                for sk, srec in term_slots.items():
                    if sk not in t_raw or t_raw[sk] is None:
                        continue
                    val = t_raw[sk]
                    if grounded_asset_vals and _contains_grounded_asset_value(val, grounded_asset_vals):
                        warnings.append(
                            f"Rejected Stage-2 asset-channel leakage '{term.id}.{sk}'={val!r} already bound as external asset."
                        )
                        continue
                    slot_unit = srec["unit"]
                    if not _is_grounded_in_prompt(
                        val,
                        raw_prompt,
                        unit_algebra=unit_algebra,
                        slot_unit=slot_unit,
                        _prompt_nums=prompt_nums,
                    ):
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
                        if srec["value_class"] == "enum":
                            evals = get_attr(s_obj, "enum_values", None) or ()
                            if evals and coerced not in evals and str(coerced) not in {str(ev) for ev in evals}:
                                continue
                        compatible_any = True
                        break
                    if not compatible_any:
                        warnings.append(
                            f"Rejected carrier-incompatible Stage-2 binding '{term.id}.{sk}'={val!r}."
                        )
                        continue
                    t_updates[sk] = TermArg(
                        value=val,
                        provenance="prompt",
                        value_class=srec["value_class"],
                    )
                if t_updates:
                    updates_by_term[term.id] = t_updates

        if not updates_by_term:
            return SchemaBindResult(program=program, warnings=warnings, invoked=True)

        updated_terms = _update_terms_params(program.terms, updates_by_term)
        updated_prog = program.model_copy(update={"terms": updated_terms})
        return SchemaBindResult(program=updated_prog, warnings=warnings, invoked=True)


def bind_program_to_schemas(
    program: ProgramTerm,
    candidates_by_term: Dict[str, List[Any]],
    generate_fn: Callable[..., str],
    *,
    unit_algebra: Any = None,
) -> SchemaBindResult:
    """Functional helper executing Stage 2 closed-loop schema-grounded binding."""
    return SchemaGroundedBinder(generate_fn).bind(program, candidates_by_term, unit_algebra=unit_algebra)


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
