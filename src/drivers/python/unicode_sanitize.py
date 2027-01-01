"""
src/elaborator/unicode_sanitize.py — Reasoning-tag stripping, typographic punctuation
sanitization, and fenced Python code extraction.
"""
from __future__ import annotations

import ast
import io
import tokenize
from typing import List


def strip_reasoning_blocks(text: str) -> str:
    """Strip `<think>...</think>` reasoning spans cleanly."""
    cur = text
    while True:
        low = cur.lower()
        t_start = low.find("<think>")
        if t_start == -1:
            break
        t_end = low.find("</think>", t_start + 7)
        if t_end != -1:
            cur = (cur[:t_start] + "\n" + cur[t_end + 8 :]).strip()
        else:
            fence_pos = low.find("```", t_start + 7)
            code_pos = low.find("<code>", t_start + 7)
            cut = min([p for p in (fence_pos, code_pos) if p != -1], default=-1)
            cur = cur[cut:].strip() if cut != -1 else cur[:t_start].strip()
            break
    low2 = cur.lower()
    if "</think>" in low2 and "<think>" not in low2:
        cur = cur[low2.rfind("</think>") + 8 :].strip()
    return cur


def has_real_ast_stmt(cand: str) -> bool:
    """Return True iff `cand` parses as Python with at least one non-docstring statement."""
    try:
        t = ast.parse(cand)
    except SyntaxError:
        return False
    if not t.body:
        return False
    return any(
        not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
        for n in t.body
    )


def sanitize_python_unicode_punctuation(code: str) -> str:
    """Replace non-ASCII typographic punctuation outside string literals when syntax fails."""
    if not code or code.isascii():
        return code
    try:
        ast.parse(code)
        return code
    except SyntaxError:
        pass

    repl_map = str.maketrans({
        "\u2014": "-",  # em dash
        "\u2013": "-",  # en dash
        "\u2212": "-",  # minus sign
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",  # nbsp
    })
    out_chars: List[str] = list(code)
    line_starts = [0]
    for idx_c, ch in enumerate(code):
        if ch == "\n":
            line_starts.append(idx_c + 1)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.STRING:
                continue
            sr, sc = tok.start
            er, ec = tok.end
            if sr == er and sr - 1 < len(line_starts):
                s_pos = line_starts[sr - 1] + sc
                e_pos = line_starts[er - 1] + ec
                seg = code[s_pos:e_pos]
                if not seg.isascii():
                    out_chars[s_pos:e_pos] = list(seg.translate(repl_map))
        cand = "".join(out_chars)
    except (tokenize.TokenError, IndentationError, ValueError):
        cand = code.translate(repl_map)
    if cand == code:
        cand_fb = code.translate(repl_map)
        try:
            ast.parse(cand_fb)
            return cand_fb
        except SyntaxError:
            return code
    try:
        ast.parse(cand)
        return cand
    except SyntaxError:
        # Preserve non-string typographic punctuation sanitization so the real
        # secondary SyntaxError is reported instead of e.g. U+2014 em-dash.
        return cand


def extract_python_code_block(raw_text: str) -> str:
    """Extract Python code cleanly from markdown fences, `<code>` tags, or prose-wrapped SLM outputs."""
    text = strip_reasoning_blocks(str(raw_text or "").strip())
    if not text:
        return ""
    low = text.lower()
    for fence in ("```python", "```py", "```"):
        start = low.find(fence)
        if start != -1:
            after = text[start + len(fence) :]
            nl = after.find("\n")
            body_start = after[nl + 1 :] if nl != -1 else after
            end = body_start.find("```")
            cand = body_start[:end] if end != -1 else body_start
            cleaned = cand.strip("\r\n")
            if end == -1 and cleaned.strip() and not has_real_ast_stmt(cleaned):
                cand_lines = cleaned.splitlines()
                for k in range(len(cand_lines) - 1, 0, -1):
                    prefix = "\n".join(cand_lines[:k]).strip("\r\n")
                    if prefix.strip() and has_real_ast_stmt(prefix):
                        return sanitize_python_unicode_punctuation(prefix)
            if cleaned.strip():
                return sanitize_python_unicode_punctuation(cleaned)
    if "<code>" in low:
        best_code = ""
        pos = 0
        while True:
            s_i = low.find("<code>", pos)
            if s_i == -1:
                break
            e_i = low.find("</code>", s_i + 6)
            chunk = text[s_i + 6 : e_i] if e_i != -1 else text[s_i + 6 :]
            chunk = chunk.strip("\r\n")
            if chunk.strip():
                best_code = chunk
            if e_i == -1:
                break
            pos = e_i + 7
        if best_code:
            return sanitize_python_unicode_punctuation(best_code)

    text_san = sanitize_python_unicode_punctuation(text)
    if has_real_ast_stmt(text_san):
        return text_san

    lines = text.splitlines()
    n_lines = len(lines)
    if 1 <= n_lines <= 80:
        best_span = ""
        best_len = 0
        i = 0
        while i < n_lines:
            if not lines[i].strip():
                i += 1
                continue
            j = n_lines
            found_valid_j = False
            while j > i and (j - i) > best_len:
                cand = "\n".join(lines[i:j]).strip("\r\n")
                try:
                    t = ast.parse(cand)
                except SyntaxError:
                    j -= 1
                    continue
                if t.body and any(
                    not (
                        isinstance(n, ast.Expr)
                        and isinstance(n.value, ast.Constant)
                        and isinstance(n.value.value, str)
                    )
                    for n in t.body
                ):
                    if any(
                        isinstance(
                            n,
                            (
                                ast.Import,
                                ast.ImportFrom,
                                ast.FunctionDef,
                                ast.AsyncFunctionDef,
                                ast.ClassDef,
                                ast.Assign,
                                ast.AnnAssign,
                                ast.AugAssign,
                                ast.For,
                                ast.While,
                                ast.If,
                                ast.With,
                                ast.Try,
                                ast.Return,
                            ),
                        )
                        for n in t.body
                    ):
                        best_span = cand
                        best_len = j - i
                        found_valid_j = True
                        break
                j -= 1
            if found_valid_j:
                i = j
            else:
                i += 1
        if best_span:
            return sanitize_python_unicode_punctuation(best_span)

    return text_san


__all__ = [
    "extract_python_code_block",
    "has_real_ast_stmt",
    "sanitize_python_unicode_punctuation",
    "strip_reasoning_blocks",
]
