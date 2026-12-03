"""
src/language_backend.py
Target-language abstraction for STRATA.

Routes template selection, LHS placeholder detection, literal parsing/formatting,
dependency formatting, control-flow block formatting, and syntax validation through
the active LanguageBackend configured by the loaded core module's `LanguageSpec`.
Zero regular expressions. Zero domain/module assumptions.
"""
from __future__ import annotations

import ast
import json
import keyword
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .schema import TOP_STATES, UNIVERSAL_BOTTOM_SYMBOLS
except (ImportError, ValueError):
    from schema import TOP_STATES, UNIVERSAL_BOTTOM_SYMBOLS


def _mask_placeholders(template: str) -> Tuple[str, Dict[str, str]]:
    """Replace `{ident}` placeholders with valid `_ph_<i>` identifiers without regex."""
    seen: Dict[str, str] = {}
    res: List[str] = []
    i = 0
    n = len(template)
    while i < n:
        if template[i] == "{" and i + 1 < n:
            end = template.find("}", i + 1)
            if end != -1:
                inner = template[i + 1 : end]
                if inner.isidentifier():
                    key = f"{{{inner}}}"
                    if key not in seen:
                        seen[key] = f"_ph_{len(seen)}"
                    res.append(seen[key])
                    i = end + 1
                    continue
        res.append(template[i])
        i += 1
    return "".join(res), seen


def validate_placeholder_braces(template: str) -> bool:
    """Structurally verify balanced identifier placeholders without language assumptions."""
    if not template:
        return True
    i = 0
    n = len(template)
    while i < n:
        ch = template[i]
        if ch == "{":
            if i + 1 < n and template[i + 1] == "{":
                i += 2
                continue
            end = template.find("}", i + 1)
            if end == -1:
                return False
            i = end + 1
            continue
        i += 1
    return True


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split `text` by `sep` at bracket depth 0 outside quotes."""
    parts: List[str] = []
    cur: List[str] = []
    depth_p = 0
    depth_b = 0
    depth_c = 0
    in_quote: Optional[str] = None
    escaped = False
    i = 0
    n = len(text)
    sep_len = len(sep)
    while i < n:
        ch = text[i]
        if in_quote is not None:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            cur.append(ch)
            i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")" and depth_p > 0:
            depth_p -= 1
        elif ch == "[":
            depth_b += 1
        elif ch == "]" and depth_b > 0:
            depth_b -= 1
        elif ch == "{":
            depth_c += 1
        elif ch == "}" and depth_c > 0:
            depth_c -= 1
        elif depth_p == 0 and depth_b == 0 and depth_c == 0 and text.startswith(sep, i):
            parts.append("".join(cur).strip())
            cur = []
            i += sep_len
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail or parts:
        parts.append(tail)
    return parts


class LexicalLanguageBackend:
    """
    Target-language-agnostic lexical backend driven solely by `LanguageSpec`.
    Supports arbitrary compiled or interpreted target languages without assuming Python AST.
    """

    def __init__(self, spec: Optional[Any] = None) -> None:
        if isinstance(spec, dict):
            from types import SimpleNamespace
            spec = SimpleNamespace(**spec)
        self.spec = spec

    @property
    def is_python_ast(self) -> bool:
        return False

    @property
    def name(self) -> str:
        if self.spec is not None and getattr(self.spec, "name", None):
            return str(self.spec.name).strip().lower()
        return ""

    @property
    def runtime(self) -> Optional[str]:
        return getattr(self.spec, "runtime", None) if self.spec is not None else None

    @property
    def line_comment(self) -> str:
        if self.spec is not None and getattr(self.spec, "line_comment", None):
            return str(self.spec.line_comment)
        return "#"

    @property
    def assignment_operator(self) -> str:
        if self.spec is not None and getattr(self.spec, "assignment_operator", None):
            return str(self.spec.assignment_operator)
        return "="

    @property
    def statement_terminator(self) -> str:
        if self.spec is not None and getattr(self.spec, "statement_terminator", None) is not None:
            return str(self.spec.statement_terminator)
        return ""

    @property
    def dependency_prefixes(self) -> Tuple[str, ...]:
        if self.spec is not None and getattr(self.spec, "dependency_prefixes", None):
            return tuple(str(x) for x in self.spec.dependency_prefixes if x)
        return ()

    @property
    def declaration_prefixes(self) -> Tuple[str, ...]:
        if self.spec is not None and getattr(self.spec, "declaration_prefixes", None):
            return tuple(str(x) for x in self.spec.declaration_prefixes if x)
        return ()

    @property
    def null_literal(self) -> str:
        if self.spec is not None and getattr(self.spec, "null_literal", None):
            return str(self.spec.null_literal)
        return "None"

    @property
    def bool_literals(self) -> Tuple[str, str]:
        if self.spec is not None and getattr(self.spec, "bool_literals", None):
            vals = [str(x) for x in self.spec.bool_literals if x]
            if len(vals) >= 2:
                return (vals[0], vals[1])
        return ("True", "False")

    @property
    def loop_keyword(self) -> str:
        if self.spec is not None and getattr(self.spec, "loop_keyword", None):
            return str(self.spec.loop_keyword).strip()
        return "for"

    @property
    def loop_in_keyword(self) -> str:
        if self.spec is not None and getattr(self.spec, "loop_in_keyword", None):
            return str(self.spec.loop_in_keyword).strip()
        return "in"

    @property
    def block_suffix(self) -> str:
        if self.spec is not None and getattr(self.spec, "block_suffix", None) is not None:
            return str(self.spec.block_suffix)
        return ":"

    @property
    def noop_statement(self) -> str:
        if self.spec is not None and getattr(self.spec, "noop_statement", None):
            return str(self.spec.noop_statement)
        return "pass"

    @property
    def function_keyword(self) -> str:
        if self.spec is not None and getattr(self.spec, "function_keyword", None):
            return str(self.spec.function_keyword).strip()
        return ""

    @property
    def return_keyword(self) -> str:
        if self.spec is not None and getattr(self.spec, "return_keyword", None):
            return str(self.spec.return_keyword).strip()
        return "return"

    @property
    def reserved_keywords(self) -> Set[str]:
        if self.spec is not None and getattr(self.spec, "reserved_keywords", None):
            return {str(k).strip() for k in self.spec.reserved_keywords if str(k or "").strip()}
        return set()

    @property
    def import_keywords(self) -> Tuple[str, ...]:
        if self.spec is not None and getattr(self.spec, "import_keywords", None):
            return tuple(str(k).strip() for k in self.spec.import_keywords if str(k or "").strip())
        return ("import",)

    @property
    def from_import_keywords(self) -> Tuple[str, ...]:
        if self.spec is not None and getattr(self.spec, "from_import_keywords", None):
            return tuple(str(k).strip() for k in self.spec.from_import_keywords if str(k or "").strip())
        return ("from",)

    @property
    def alias_keyword(self) -> str:
        if self.spec is not None and getattr(self.spec, "alias_keyword", None):
            return str(self.spec.alias_keyword).strip()
        return "as"

    @property
    def attr_separator(self) -> str:
        if self.spec is not None and getattr(self.spec, "attr_separator", None):
            return str(self.spec.attr_separator).strip()
        return "."

    @property
    def literal_formatters(self) -> Dict[str, str]:
        if self.spec is not None and isinstance(getattr(self.spec, "literal_formatters", None), dict):
            return {str(k): str(v) for k, v in self.spec.literal_formatters.items()}
        return {}

    @property
    def functor_map_templates(self) -> Dict[str, str]:
        if self.spec is not None and isinstance(getattr(self.spec, "functor_map_templates", None), dict):
            return {
                str(k).strip().lower(): str(v)
                for k, v in self.spec.functor_map_templates.items()
                if str(k).strip() and str(v).strip()
            }
        return {}

    def functor_map_template(self, container_head: str) -> Optional[str]:
        """Return declared container endofunctor `fmap` lowering template for `container_head`, or None."""
        head_l = str(container_head or "").strip().lower()
        return self.functor_map_templates.get(head_l)

    def render_fmap_assignment(
        self,
        container_head: str,
        out_var: str,
        src_var: str,
        elem_var: str,
        inner_rhs: str,
    ) -> Optional[str]:
        """Render a lifted `fmap(g)(src)` assignment using declarative `LanguageSpec.functor_map_templates`."""
        tpl = self.functor_map_template(container_head)
        if not tpl:
            return None
        mapped_expr = tpl.format(expr=inner_rhs, var=elem_var, src=src_var)
        term = self.statement_terminator
        if out_var:
            return f"{out_var} {self.assignment_operator} {mapped_expr}{term}"
        return f"{mapped_expr}{term}"

    def extract_imported_bindings(self, dep_stmt: str) -> Set[str]:
        """Extract locally bound identifier names from dependency statements via `LanguageSpec`."""
        bindings: Set[str] = set()
        s = str(dep_stmt or "").strip()
        term = self.statement_terminator
        if term and s.endswith(term):
            s = s[: -len(term)].strip()
        if not s:
            return bindings
        parts = s.split()
        if not parts:
            return bindings
        first_l = parts[0].lower()
        imp_kws = [k.lower() for k in self.import_keywords]
        from_kws = [k.lower() for k in self.from_import_keywords]
        alias_kw = self.alias_keyword.lower()
        attr_sep = self.attr_separator or "."

        def _extract_target(tok: str) -> str:
            if attr_sep == "::" and "::" in tok:
                return tok.rsplit("::", 1)[-1].strip()
            if attr_sep in tok:
                return tok.split(attr_sep, 1)[0].strip()
            if "." in tok:
                return tok.split(".", 1)[0].strip()
            return tok.strip()

        if first_l in imp_kws:
            rest = s[len(parts[0]) :].strip()
            for item in rest.split(","):
                toks = item.strip().split()
                if not toks:
                    continue
                if alias_kw and len(toks) >= 3 and toks[1].lower() == alias_kw:
                    bindings.add(toks[2].strip())
                else:
                    bindings.add(_extract_target(toks[0]))
        elif first_l in from_kws:
            s_low = s.lower()
            rhs = ""
            for ikw in self.import_keywords:
                marker = f" {ikw.lower()} "
                pos = s_low.find(marker)
                if pos != -1:
                    rhs = s[pos + len(marker) :].strip()
                    break
            for item in rhs.split(","):
                toks = item.strip().split()
                if not toks:
                    continue
                if alias_kw and len(toks) >= 3 and toks[1].lower() == alias_kw:
                    bindings.add(toks[2].strip())
                elif toks[0] != "*":
                    bindings.add(toks[0].strip())
        return {b for b in bindings if b}

    def is_dependency_statement(self, line: str) -> bool:
        s = line.lstrip()
        if not s or not self.dependency_prefixes:
            return False
        return any(s.startswith(p) for p in self.dependency_prefixes)

    def format_dependency_statement(self, dep_s: str) -> str:
        s = str(dep_s or "").strip()
        if not s:
            return ""
        term = self.statement_terminator
        if not self.is_dependency_statement(s) and self.dependency_prefixes:
            s = f"{self.dependency_prefixes[0]}{s}"
        if term and not s.endswith(term):
            s = f"{s}{term}"
        return s

    def select_morphism_template(self, morphism: Any) -> str:
        templates = getattr(morphism, "code_templates", None) or {}
        if isinstance(templates, dict) and self.name and templates.get(self.name):
            return str(templates[self.name])
        ct = getattr(morphism, "code_template", None)
        if ct:
            return str(ct)
        if isinstance(templates, dict) and templates:
            return str(next(iter(templates.values()), ""))
        return ""

    def parse_literal(self, expr: str) -> Tuple[bool, Any]:
        s = str(expr or "").strip()
        if not s:
            return False, None
        t_lit, f_lit = self.bool_literals
        if s == t_lit or s.lower() == "true":
            return True, True
        if s == f_lit or s.lower() == "false":
            return True, False
        if s == self.null_literal or s.lower() in ("none", "null") or s.lower() in UNIVERSAL_BOTTOM_SYMBOLS:
            return True, None
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            try:
                if s[0] == '"':
                    return True, json.loads(s)
            except Exception:
                pass
            return True, s[1:-1]
        if (s.startswith("(") and s.endswith(")")) or (s.startswith("[") and s.endswith("]")):
            is_tup = s.startswith("(")
            inner = s[1:-1].strip()
            if not inner:
                return True, () if is_tup else []
            items: List[Any] = []
            for seg in _split_top_level(inner, ","):
                if not seg:
                    continue
                ok, item_val = self.parse_literal(seg)
                if not ok:
                    return False, None
                items.append(item_val)
            return True, tuple(items) if is_tup else items
        if s.startswith("{") and s.endswith("}"):
            try:
                return True, json.loads(s)
            except Exception:
                return False, None
        try:
            if s.lstrip("+-").isdigit():
                return True, int(s)
            return True, float(s)
        except ValueError:
            return False, None

    def parse_schema_default(self, raw_val: Any) -> Any:
        if not isinstance(raw_val, str):
            return raw_val
        s = raw_val.strip()
        if not s:
            return raw_val
        ok, parsed = self.parse_literal(s)
        return parsed if ok else raw_val

    def format_literal(self, val: Any) -> str:
        fmts = self.literal_formatters
        if val is None:
            return fmts.get("null", self.null_literal)
        if isinstance(val, bool):
            t_lit = fmts.get("bool_true", self.bool_literals[0])
            f_lit = fmts.get("bool_false", self.bool_literals[1])
            return t_lit if val else f_lit
        if isinstance(val, (int, float)):
            return str(val)
        if isinstance(val, str):
            return json.dumps(val, ensure_ascii=False)
        if isinstance(val, list):
            l_open = fmts.get("list_open", "[")
            l_close = fmts.get("list_close", "]")
            return f"{l_open}{', '.join(self.format_literal(v) for v in val)}{l_close}"
        if isinstance(val, tuple):
            t_open = fmts.get("tuple_open", "(")
            t_close = fmts.get("tuple_close", ")")
            items = ", ".join(self.format_literal(v) for v in val)
            if len(val) == 1 and t_open == "(" and t_close == ")":
                items += ","
            return f"{t_open}{items}{t_close}"
        if isinstance(val, dict):
            d_open = fmts.get("dict_open", "{")
            d_close = fmts.get("dict_close", "}")
            pairs = ", ".join(f"{self.format_literal(k)}: {self.format_literal(v)}" for k, v in val.items())
            return f"{d_open}{pairs}{d_close}"
        return str(val)

    def format_loop_header(self, condition: str) -> str:
        cond = str(condition or "").strip()
        kw = self.loop_keyword or "for"
        sfx = self.block_suffix
        sfx_s = sfx.strip()
        cond_l = cond.lower()
        if cond_l.startswith("while "):
            base = cond
        elif cond_l.startswith(f"{kw.lower()} "):
            base = cond
        else:
            base = f"{kw} {cond}"
        return f"{base} {sfx_s}" if sfx_s == "{" else f"{base}{sfx}"

    def format_branch_header(self, condition: str) -> str:
        cond = str(condition or "").strip() or self.bool_literals[0]
        sfx = self.block_suffix
        sfx_s = sfx.strip()
        base = cond if cond.lower().startswith("if ") else f"if {cond}"
        return f"{base} {sfx_s}" if sfx_s == "{" else f"{base}{sfx}"

    def format_else_header(self) -> str:
        sfx = self.block_suffix
        sfx_s = sfx.strip()
        return "} else {" if sfx_s == "{" else f"else{sfx}"

    def format_block_end(self) -> str:
        return "}" if self.block_suffix.strip() == "{" else ""

    def format_function_header(
        self,
        name: str,
        params: Sequence[str] = (),
        defaults: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Format a Closed-Monoidal `LambdaTerm` function header using `LanguageSpec` constructs."""
        kw = self.function_keyword
        defs = defaults or {}
        rendered_params: List[str] = []
        for p in params:
            p_str = str(p).strip()
            if not p_str:
                continue
            if p_str in defs:
                rendered_params.append(f"{p_str}={self.format_literal(defs[p_str])}")
            else:
                rendered_params.append(p_str)
        sig = f"{str(name).strip()}({', '.join(rendered_params)})"
        head = f"{kw} {sig}".strip() if kw else sig
        sfx = self.block_suffix
        sfx_s = sfx.strip()
        return f"{head} {sfx_s}" if sfx_s == "{" else f"{head}{sfx}"

    def format_return_statement(self, expr: str) -> str:
        """Format a function return statement using `LanguageSpec.return_keyword`."""
        rk = self.return_keyword
        st = self.statement_terminator
        body = f"{rk} {str(expr).strip()}".strip() if rk else str(expr).strip()
        return f"{body}{st}" if st else body

    def format_product_return(self, exprs: Sequence[str]) -> str:
        """Format a tuple/product return statement using `LanguageSpec` constructs."""
        items = [str(e).strip() for e in exprs if str(e).strip()]
        if not items:
            return ""
        if len(items) == 1:
            return self.format_return_statement(items[0])
        joined = ", ".join(items)
        if self.block_suffix.strip() == "{":
            joined = f"({joined})"
        return self.format_return_statement(joined)

    def extract_lhs_placeholders(self, tmpl: str, placeholders: List[str]) -> List[str]:
        if not tmpl or not placeholders:
            return []
        op = self.assignment_operator or "="
        comment = self.line_comment
        ph_set = set(placeholders)
        lhs_phs: List[str] = []
        for raw_line in tmpl.splitlines():
            for stmt in _split_top_level(raw_line, ";"):
                pos = -1
                depth_p = 0
                depth_b = 0
                depth_c = 0
                in_quote: Optional[str] = None
                escaped = False
                i = 0
                n = len(stmt)
                while i < n:
                    ch = stmt[i]
                    if in_quote is not None:
                        if escaped:
                            escaped = False
                        elif ch == "\\":
                            escaped = True
                        elif ch == in_quote:
                            in_quote = None
                        i += 1
                        continue
                    if comment and stmt.startswith(comment, i):
                        break
                    if ch in ('"', "'"):
                        in_quote = ch
                        i += 1
                        continue
                    if ch == "(":
                        depth_p += 1
                    elif ch == ")" and depth_p > 0:
                        depth_p -= 1
                    elif ch == "[":
                        depth_b += 1
                    elif ch == "]" and depth_b > 0:
                        depth_b -= 1
                    elif ch == "{":
                        depth_c += 1
                    elif ch == "}" and depth_c > 0:
                        depth_c -= 1
                    elif (
                        depth_p == 0
                        and depth_b == 0
                        and depth_c == 0
                        and stmt.startswith(op, i)
                    ):
                        if op == "=" and (
                            (i > 0 and stmt[i - 1] in ("=", "!", "<", ">"))
                            or (i + 1 < n and stmt[i + 1] in ("=", ">"))
                        ):
                            i += 1
                            continue
                        pos = i
                        break
                    i += 1
                if pos <= 0:
                    continue
                lhs_part = stmt[:pos]
                for ph in placeholders:
                    if ph in ph_set and f"{{{ph}}}" in lhs_part and ph not in lhs_phs:
                        lhs_phs.append(ph)
        if not lhs_phs and "output_var" in ph_set:
            return ["output_var"]
        return lhs_phs

    def validate_syntax(self, code: str, allow_placeholders: bool = True) -> Tuple[bool, Optional[str]]:
        """Check balanced delimiters and string quotes across arbitrary target languages."""
        if not code or not code.strip():
            return False, "empty code"
        text = _mask_placeholders(code)[0] if allow_placeholders else code
        pairs = {"(": ")", "[": "]", "{": "}"}
        closers = {")": "(", "]": "[", "}": "{"}
        stack: List[str] = []
        in_quote: Optional[str] = None
        escaped = False
        comment = self.line_comment
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if in_quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == in_quote:
                    in_quote = None
                i += 1
                continue
            if comment and text.startswith(comment, i):
                nl = text.find("\n", i)
                i = n if nl == -1 else nl + 1
                continue
            if ch in ('"', "'"):
                in_quote = ch
                i += 1
                continue
            if ch in pairs:
                stack.append(ch)
            elif ch in closers:
                if not stack or stack[-1] != closers[ch]:
                    return False, f"unmatched closing '{ch}'"
                stack.pop()
            i += 1
        if in_quote is not None:
            return False, "unterminated string literal"
        if stack:
            return False, f"unclosed '{stack[-1]}'"
        return True, None


class PythonASTBackend(LexicalLanguageBackend):
    """Exact AST backend when `language_spec.ast_backend == "python_ast"`."""

    @property
    def is_python_ast(self) -> bool:
        return True

    @property
    def function_keyword(self) -> str:
        declared = super().function_keyword
        return declared if declared else "def"

    @property
    def reserved_keywords(self) -> Set[str]:
        declared = super().reserved_keywords
        return declared if declared else set(keyword.kwlist)

    @property
    def functor_map_templates(self) -> Dict[str, str]:
        declared = super().functor_map_templates
        if declared:
            return declared
        return {
            "list": "[{expr} for {var} in {src}]",
            "sequence": "[{expr} for {var} in {src}]",
            "tuple": "tuple({expr} for {var} in {src})",
            "optional": "((lambda {var}: {expr})({src}) if {src} is not None else None)",
        }

    def validate_syntax(self, code: str, allow_placeholders: bool = True) -> Tuple[bool, Optional[str]]:
        if not code or not code.strip():
            return False, "empty code"
        text = _mask_placeholders(code)[0] if allow_placeholders else code
        try:
            ast.parse(text)
            return True, None
        except SyntaxError as exc:
            return False, str(exc)

    def parse_literal(self, expr: str) -> Tuple[bool, Any]:
        s = (expr or "").strip()
        if not s:
            return False, None
        try:
            return True, ast.literal_eval(s)
        except Exception:
            return False, None

    def format_literal(self, val: Any) -> str:
        return repr(val)

    def extract_lhs_placeholders(self, tmpl: str, placeholders: List[str]) -> List[str]:
        if not tmpl or not placeholders:
            return []
        lhs_phs: List[str] = []
        try:
            dummy = {ph: f"__STRATA_PH_{idx}__" for idx, ph in enumerate(placeholders)}
            inv = {v: k for k, v in dummy.items()}
            parsed = ast.parse(tmpl.format(**dummy))
            seen_lhs = set()
            for node in ast.walk(parsed):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in inv:
                    orig_ph = inv[node.id]
                    if orig_ph not in seen_lhs:
                        seen_lhs.add(orig_ph)
                        lhs_phs.append(orig_ph)
            return lhs_phs
        except Exception:
            return super().extract_lhs_placeholders(tmpl, placeholders)


_ACTIVE_LANGUAGE_SPEC: Optional[Any] = None
_ACTIVE_BACKEND: LexicalLanguageBackend = LexicalLanguageBackend(None)


def get_language_backend(spec: Optional[Any] = None) -> LexicalLanguageBackend:
    """Instantiate the appropriate LanguageBackend from a LanguageSpec."""
    if spec is None:
        return LexicalLanguageBackend(None)
    raw_kind = spec.get("ast_backend", "lexical") if isinstance(spec, dict) else getattr(spec, "ast_backend", "lexical")
    ast_kind = str(raw_kind or "lexical").strip().lower()
    if ast_kind == "python_ast":
        return PythonASTBackend(spec)
    return LexicalLanguageBackend(spec)


def set_active_language_spec(spec: Optional[Any]) -> LexicalLanguageBackend:
    """Set the active LanguageSpec registered by the loaded core module."""
    global _ACTIVE_LANGUAGE_SPEC, _ACTIVE_BACKEND
    _ACTIVE_LANGUAGE_SPEC = spec
    _ACTIVE_BACKEND = get_language_backend(spec)
    return _ACTIVE_BACKEND


def get_active_language_spec() -> Optional[Any]:
    """Return the currently active LanguageSpec registered by the loaded core module."""
    return _ACTIVE_LANGUAGE_SPEC


def get_active_language_backend() -> LexicalLanguageBackend:
    """Return the active LanguageBackend."""
    return _ACTIVE_BACKEND


__all__ = [
    "TOP_STATES",
    "LexicalLanguageBackend",
    "PythonASTBackend",
    "get_language_backend",
    "set_active_language_spec",
    "get_active_language_spec",
    "get_active_language_backend",
    "validate_placeholder_braces",
]
