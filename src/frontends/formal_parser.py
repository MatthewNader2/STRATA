"""
src/frontends/formal_parser.py — Strict formal-syntax parser frontend for model-free profiles.

Quarantined as the ONLY module under src/ allowed to use `re`. Accepts deterministic
formal pipeline or assignment-DAG syntax and cleanly rejects free-form natural language.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    from ..intent_ir import IntentTerm, ProgramTerm, TermArg
except (ImportError, ValueError):
    from intent_ir import IntentTerm, ProgramTerm, TermArg


_ASSIGN_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*=\s*(?P<call>.+?)\s*$",
    re.DOTALL,
)
_RETURN_RE = re.compile(r"^\s*return\s+\$(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*$", re.IGNORECASE)
_CALL_RE = re.compile(
    r"^\s*(?:(?P<module>[A-Za-z_][A-Za-z0-9_]*)::)?(?:(?P<quote>[\"'])(?P<quoted_op>.+?)(?P=quote)|(?P<op>[A-Za-z_][A-Za-z0-9_.]*))\s*\((?P<args>.*)\)\s*$",
    re.DOTALL,
)
_KV_RE = re.compile(r"^\s*(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<val>.+?)\s*$", re.DOTALL)
_VAR_REF_RE = re.compile(r"^\$(?P<name>[A-Za-z_][A-Za-z0-9_]*)$")
_VAR_REF_ANY_RE = re.compile(r"\$(?P<name>[A-Za-z_][A-Za-z0-9_]*)")
_FOR_HEADER_RE = re.compile(r"^\s*\$?(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s+in\s+(?P<iter>.+?)\s*$", re.DOTALL)
_LHS_ASSIGN_PREFIX_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*=\s*(?P<rest>.+)$",
    re.DOTALL,
)
_CTRL_HEAD_RE = re.compile(r"^(?P<kw>if|for|while)(?=\s|\()", re.IGNORECASE)
_ASSET_QUOTED_RE = re.compile(r"^@([\"'])(?P<body>.*)\1$", re.DOTALL)
_QUOTED_STR_RE = re.compile(r"^([\"'])(?P<body>.*)\1$", re.DOTALL)
_BOOL_RE = re.compile(r"^(?:true|false)$", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class FormalParseResult:
    ok: bool
    term: Optional[ProgramTerm]
    error: Optional[str] = None


def _split_top_level(text: str, sep: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth_paren = 0
    depth_brack = 0
    depth_brace = 0
    quote: Optional[str] = None
    escaped = False
    i = 0
    n = len(text)
    sep_len = len(sep)

    while i < n:
        ch = text[i]
        if quote is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "(":
            depth_paren += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")":
            depth_paren -= 1
            if depth_paren < 0:
                raise ValueError("Unbalanced closing parenthesis ')'.")
            buf.append(ch)
            i += 1
            continue
        if ch == "[":
            depth_brack += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "]":
            depth_brack -= 1
            if depth_brack < 0:
                raise ValueError("Unbalanced closing bracket ']'.")
            buf.append(ch)
            i += 1
            continue
        if ch == "{":
            depth_brace += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "}":
            depth_brace -= 1
            if depth_brace < 0:
                raise ValueError("Unbalanced closing brace '}'.")
            buf.append(ch)
            i += 1
            continue

        if depth_paren == 0 and depth_brack == 0 and depth_brace == 0 and text.startswith(sep, i):
            parts.append("".join(buf))
            buf = []
            i += sep_len
            continue

        buf.append(ch)
        i += 1

    if quote is not None:
        raise ValueError("Unterminated string literal.")
    if depth_paren != 0 or depth_brack != 0 or depth_brace != 0:
        raise ValueError("Unbalanced delimiter in formal expression.")
    parts.append("".join(buf))
    return parts


def _split_statements(prompt: str) -> List[str]:
    raw_lines: List[str] = []
    for semi_part in _split_top_level(prompt, ";"):
        for line_part in _split_top_level(semi_part, "\n"):
            stripped = line_part.strip()
            if not stripped:
                continue
            if (
                raw_lines
                and len(stripped) >= 4
                and stripped[:4].lower() == "else"
                and (len(stripped) == 4 or stripped[4].isspace() or stripped[4] == "{")
            ):
                raw_lines[-1] = f"{raw_lines[-1]} {stripped}"
            else:
                raw_lines.append(stripped)
    return raw_lines


def _parse_scalar_literal(raw_val: str):
    v = raw_val.strip()
    m_q = _QUOTED_STR_RE.match(v)
    if m_q:
        return m_q.group("body"), "literal"
    if _BOOL_RE.match(v):
        return v.lower() == "true", "literal"
    if _INT_RE.match(v):
        return int(v), "literal"
    if _FLOAT_RE.match(v):
        return float(v), "literal"
    if v.startswith("(") and v.endswith(")"):
        inner = v[1:-1].strip()
        if not inner:
            return (), "literal"
        items = [_parse_scalar_literal(item)[0] for item in _split_top_level(inner, ",") if item.strip()]
        return tuple(items), "literal"
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return [], "literal"
        items = [_parse_scalar_literal(item)[0] for item in _split_top_level(inner, ",") if item.strip()]
        return list(items), "literal"
    if _IDENT_RE.match(v):
        return v, "identifier"
    raise ValueError(f"Unsupported formal argument value: {v!r}")


def _parse_call_args(
    args_str: str,
    term_id: str,
    assets: Dict[str, TermArg],
) -> Tuple[List[str], Dict[str, TermArg]]:
    inputs: List[str] = []
    params: Dict[str, TermArg] = {}
    if not args_str.strip():
        return inputs, params

    for item in _split_top_level(args_str, ","):
        item_s = item.strip()
        if not item_s:
            raise ValueError(f"Empty argument slot in term '{term_id}'.")
        m_kv = _KV_RE.match(item_s)
        if not m_kv:
            raise ValueError(f"Expected 'key=value' argument in term '{term_id}', got {item_s!r}.")
        key = m_kv.group("key")
        val = m_kv.group("val").strip()
        if key in params:
            raise ValueError(f"Duplicate argument '{key}' in term '{term_id}'.")

        m_var = _VAR_REF_RE.match(val)
        if m_var:
            vref = m_var.group("name")
            if vref not in inputs:
                inputs.append(vref)
            continue

        m_asset = _ASSET_QUOTED_RE.match(val)
        if m_asset:
            param_val = TermArg(
                value=m_asset.group("body"),
                provenance="prompt",
                value_class="external_asset",
            )
            params[key] = param_val
            assets[f"{term_id}.{key}"] = param_val
            continue

        lit_val, v_cls = _parse_scalar_literal(val)
        params[key] = TermArg(
            value=lit_val,
            provenance="prompt",
            value_class=v_cls,
        )

    return inputs, params


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Find matching `close_ch` for `open_ch` at `open_idx`, respecting quotes and escapes."""
    depth = 0
    quote: Optional[str] = None
    escaped = False
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _extract_var_refs(expr: str) -> List[str]:
    """Extract ordered unique `$ident` references outside string literals."""
    s = str(expr or "")
    out: List[str] = []
    seen: Set[str] = set()
    stripped_buf: List[str] = []
    quote: Optional[str] = None
    escaped = False
    for ch in s:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            stripped_buf.append(" ")
            continue
        if ch in ("'", '"'):
            quote = ch
            stripped_buf.append(" ")
            continue
        stripped_buf.append(ch)
    for m in _VAR_REF_ANY_RE.finditer("".join(stripped_buf)):
        vname = m.group("name")
        if vname not in seen:
            seen.add(vname)
            out.append(vname)
    return out


def _try_split_control_stmt(
    stmt: str,
) -> Optional[Tuple[Optional[List[str]], str, str, str, Optional[str]]]:
    """
    Parse optional `lhs = ` followed by structured `if (cond) { body } [else { else_body }]`
    or `for|while (cond) { body }`. Returns `(lhs_vars_or_None, kw, cond, body_src, else_src)`.
    Raises ValueError on malformed control syntax; returns None if not a control header.
    """
    s = stmt.strip()
    lhs_vars: Optional[List[str]] = None
    body_text = s

    if not _CTRL_HEAD_RE.match(s):
        m_lhs = _LHS_ASSIGN_PREFIX_RE.match(s)
        if not m_lhs:
            return None
        rest = m_lhs.group("rest").strip()
        if not _CTRL_HEAD_RE.match(rest):
            return None
        lhs_vars = [v.strip() for v in m_lhs.group("lhs").split(",") if v.strip()]
        body_text = rest

    m_kw = _CTRL_HEAD_RE.match(body_text)
    if not m_kw:
        return None
    kw = m_kw.group("kw").lower()
    pos = m_kw.end()
    n = len(body_text)
    while pos < n and body_text[pos].isspace():
        pos += 1
    if pos >= n or body_text[pos] != "(":
        raise ValueError(f"Expected '(' after control keyword '{kw}' in: {stmt!r}")
    close_p = _find_matching_delim(body_text, pos, "(", ")")
    if close_p == -1:
        raise ValueError(f"Unbalanced '(' in control header: {stmt!r}")
    cond_raw = body_text[pos + 1 : close_p].strip()
    if not cond_raw:
        raise ValueError(f"Empty condition in '{kw}' control block: {stmt!r}")

    pos = close_p + 1
    while pos < n and body_text[pos].isspace():
        pos += 1
    if pos >= n or body_text[pos] != "{":
        raise ValueError(f"Expected '{{' opening block after '{kw} ({cond_raw})'")
    close_b = _find_matching_delim(body_text, pos, "{", "}")
    if close_b == -1:
        raise ValueError(f"Unbalanced '{{' in '{kw}' block body: {stmt!r}")
    body_src = body_text[pos + 1 : close_b].strip()
    if not body_src:
        raise ValueError(f"Empty body in '{kw}' block: {stmt!r}")

    pos = close_b + 1
    tail = body_text[pos:].strip()
    else_src: Optional[str] = None
    if tail:
        if kw != "if":
            raise ValueError(f"Unexpected trailing tokens after '{kw}' block: {tail!r}")
        if not (len(tail) >= 4 and tail[:4].lower() == "else" and (len(tail) == 4 or tail[4].isspace() or tail[4] == "{")):
            raise ValueError(f"Expected 'else' after 'if' block, got: {tail!r}")
        after_else = tail[4:].strip()
        if not after_else:
            raise ValueError("Empty 'else' clause without block.")
        if _CTRL_HEAD_RE.match(after_else) and after_else[:2].lower() == "if":
            else_src = after_else
        elif after_else.startswith("{"):
            close_eb = _find_matching_delim(after_else, 0, "{", "}")
            if close_eb == -1 or after_else[close_eb + 1 :].strip():
                raise ValueError(f"Malformed 'else' block in: {stmt!r}")
            else_src = after_else[1:close_eb].strip()
            if not else_src:
                raise ValueError("Empty 'else' block.")
        else:
            raise ValueError(f"Expected '{{' or 'if' after 'else', got: {after_else!r}")

    return lhs_vars, kw, cond_raw, body_src, else_src


def _parse_statement_block(
    stmts: List[str],
    assets: Dict[str, TermArg],
    used_ids: Set[str],
    seq_state: List[int],
    outer_seen: Set[str],
) -> List[IntentTerm]:
    """Recursively parse structured control-flow blocks and assignment-DAG calls into `IntentTerm`s."""
    terms: List[IntentTerm] = []
    block_seen: Set[str] = set()

    def _alloc_id(hint: str) -> str:
        if hint not in used_ids:
            used_ids.add(hint)
            return hint
        seq_state[0] += 1
        cand = f"{hint}__s{seq_state[0]}"
        while cand in used_ids:
            seq_state[0] += 1
            cand = f"{hint}__s{seq_state[0]}"
        used_ids.add(cand)
        return cand

    for stmt in stmts:
        ctrl = _try_split_control_stmt(stmt)
        if ctrl is not None:
            lhs_vars, kw, cond_raw, body_src, else_src = ctrl
            seq_state[0] += 1
            blk_idx = seq_state[0]
            if lhs_vars:
                lhs_seen: Set[str] = set()
                for sym in lhs_vars:
                    if sym in lhs_seen or sym in block_seen:
                        raise ValueError(f"Duplicate variable assignment '{sym}'.")
                    lhs_seen.add(sym)
                block_seen.update(lhs_vars)
                term_id = _alloc_id(lhs_vars[0])
            else:
                term_id = _alloc_id(f"ctrl_{kw}_{blk_idx}")

            if kw == "for":
                m_for = _FOR_HEADER_RE.match(cond_raw)
                if not m_for:
                    raise ValueError(f"Expected 'for (<var> in <iterable>)', got: 'for ({cond_raw})'")
                loop_var = m_for.group("var").strip()
                iter_expr = m_for.group("iter").strip()
                inputs = _extract_var_refs(iter_expr)
                cond_ir = f"{loop_var} in {iter_expr}"
                t_kind = "loop"
                intent_label = f"loop:{cond_ir}"
            elif kw == "while":
                inputs = _extract_var_refs(cond_raw)
                cond_ir = cond_raw if cond_raw.lower().startswith("while ") else f"while {cond_raw}"
                t_kind = "loop"
                intent_label = f"loop:{cond_ir}"
            else:
                inputs = _extract_var_refs(cond_raw)
                cond_ir = cond_raw
                t_kind = "branch"
                intent_label = f"branch:{cond_ir}"

            child_outer_seen = outer_seen | block_seen
            body_stmts = _split_statements(body_src)
            if not body_stmts:
                raise ValueError(f"Empty body in '{kw}' block.")
            body_terms = _parse_statement_block(body_stmts, assets, used_ids, seq_state, child_outer_seen)
            else_terms: List[IntentTerm] = []
            if else_src is not None:
                else_stmts = _split_statements(else_src)
                if not else_stmts:
                    raise ValueError("Empty else block.")
                else_terms = _parse_statement_block(else_stmts, assets, used_ids, seq_state, child_outer_seen)

            if lhs_vars:
                out_syms = lhs_vars
            else:
                body_outs = {ov for t in body_terms for ov in t.outputs if ov}
                if else_terms:
                    else_outs = {ov for t in else_terms for ov in t.outputs if ov}
                    common = sorted(body_outs & else_outs)
                    out_syms = common if common else [f"v_blk_{blk_idx}"]
                else:
                    out_syms = [f"v_blk_{blk_idx}"]
                block_seen.update(out_syms)

            terms.append(
                IntentTerm(
                    id=term_id,
                    kind=t_kind,
                    intent=intent_label,
                    inputs=inputs,
                    outputs=out_syms,
                    condition=cond_ir,
                    body=body_terms,
                    else_body=else_terms,
                )
            )
            continue

        seq_state[0] += 1
        idx = seq_state[0]
        m_assign = _ASSIGN_RE.match(stmt)
        if m_assign:
            lhs_vars = [s.strip() for s in m_assign.group("lhs").split(",") if s.strip()]
            if not lhs_vars:
                raise ValueError(f"Empty LHS assignment in {stmt!r}.")
            lhs_seen = set()
            for sym in lhs_vars:
                if sym in lhs_seen or sym in block_seen or sym in outer_seen:
                    # Allow sibling arms (already copied at fork) and intentional LHS target matching outer branch lhs
                    if sym in lhs_seen or sym in block_seen:
                        raise ValueError(f"Duplicate variable assignment '{sym}'.")
                lhs_seen.add(sym)
            block_seen.update(lhs_vars)
            call_text = m_assign.group("call")
            term_id = _alloc_id(lhs_vars[0])
        else:
            lhs_vars = [f"v{idx}"]
            call_text = stmt
            term_id = _alloc_id(f"n{idx}")

        m_call = _CALL_RE.match(call_text)
        op_name = ((m_call.group("quoted_op") or m_call.group("op") or "").strip()) if m_call else ""
        if not m_call or not op_name:
            raise ValueError(f"Invalid formal statement syntax: {stmt!r}.")
        inputs, params = _parse_call_args(m_call.group("args"), term_id, assets)
        terms.append(
            IntentTerm(
                id=term_id,
                kind="call",
                intent=op_name,
                module_hint=m_call.group("module"),
                inputs=inputs,
                outputs=lhs_vars,
                params=params,
            )
        )

    return terms


def parse_formal_term(
    prompt: str,
    *,
    initial_context: Optional[Dict[str, str]] = None,
    function_name: Optional[str] = None,
    function_params: Iterable[str] = (),
    function_defaults: Optional[Dict[str, Any]] = None,
) -> FormalParseResult:
    """
    Parse structured pipe (`A(...) |> B(...)`), assignment-DAG (`x = A(...); y = B(in=$x)`),
    and brace-delimited `if`/`else`/`for`/`while` control flow into `ProgramTerm`.
    Rejects unconstrained natural-language prose.
    """
    text = str(prompt or "").strip()
    if not text:
        return FormalParseResult(ok=False, term=None, error="Empty formal specification.")

    try:
        pipe_segments = [s.strip() for s in _split_top_level(text, "|>")]
        terms: List[IntentTerm] = []
        assets: Dict[str, TermArg] = {}
        deliverable_override: Optional[str] = None

        if len(pipe_segments) > 1:
            if any(not seg for seg in pipe_segments):
                return FormalParseResult(ok=False, term=None, error="Empty stage around '|>' pipe operator.")
            prev_out: Optional[str] = None
            for idx, seg in enumerate(pipe_segments, start=1):
                if _ASSIGN_RE.match(seg):
                    return FormalParseResult(
                        ok=False,
                        term=None,
                        error="Mixed assignment '=' and pipe '|>' syntax is not supported.",
                    )
                m_call = _CALL_RE.match(seg)
                op_name = ((m_call.group("quoted_op") or m_call.group("op") or "").strip()) if m_call else ""
                if not m_call or not op_name:
                    return FormalParseResult(
                        ok=False,
                        term=None,
                        error=f"Invalid formal call syntax at pipe stage {idx}: {seg!r}.",
                    )
                term_id = f"n{idx}"
                out_sym = f"v{idx}"
                inputs, params = _parse_call_args(m_call.group("args"), term_id, assets)
                if prev_out is not None and prev_out not in inputs:
                    inputs.insert(0, prev_out)
                terms.append(
                    IntentTerm(
                        id=term_id,
                        kind="call",
                        intent=op_name,
                        module_hint=m_call.group("module"),
                        inputs=inputs,
                        outputs=[out_sym],
                        params=params,
                    )
                )
                prev_out = out_sym
        else:
            stmts = _split_statements(text)
            if not stmts:
                return FormalParseResult(ok=False, term=None, error="No valid formal statements found.")
            if len(stmts) >= 2:
                m_ret = _RETURN_RE.match(stmts[-1])
                if m_ret:
                    deliverable_override = m_ret.group("var").strip()
                    stmts = stmts[:-1]
            terms = _parse_statement_block(stmts, assets, set(), [0], set())

        init_ctx = {str(k).strip(): str(v).strip() for k, v in (initial_context or {}).items() if str(k).strip()}
        fn_params = [str(p).strip() for p in function_params if str(p).strip()]
        fn_defs = dict(function_defaults or {})
        if deliverable_override is not None:
            defined_vars = {
                str(ov).strip()
                for t in terms
                for ov in (t.outputs or ())
                if str(ov).strip()
            } | set(init_ctx.keys()) | set(fn_params)
            if deliverable_override not in defined_vars:
                return FormalParseResult(
                    ok=False,
                    term=None,
                    error=f"Return target '${deliverable_override}' is not defined in formal program.",
                )
            deliverable = deliverable_override
        else:
            deliverable = terms[-1].outputs[0] if (terms and terms[-1].outputs) else None
        prog = ProgramTerm(
            source_mode="formal_syntax",
            raw_prompt=prompt,
            terms=terms,
            assets=assets,
            deliverable=deliverable,
            initial_context=init_ctx,
            function_name=function_name,
            function_params=fn_params,
            function_defaults=fn_defs,
        )
        dag_errs = prog.validate_dag()
        if dag_errs:
            return FormalParseResult(ok=False, term=None, error="; ".join(dag_errs))
        return FormalParseResult(ok=True, term=prog, error=None)
    except Exception as exc:
        return FormalParseResult(ok=False, term=None, error=str(exc))


__all__ = ["FormalParseResult", "parse_formal_term"]
