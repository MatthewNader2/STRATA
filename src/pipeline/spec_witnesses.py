"""
src/pipeline/spec_witnesses.py — Language-agnostic deterministic specification-anchor extractor.

Extracts verifiable formal anchors stated verbatim in a prompt/docstring (quoted schema/column
lists, quoted titles/labels, declared exception types, and return-type/arity cues) so the active
`LanguageDriver` can compile deterministic, uncorrelated contract checks that break
generator-tester correlation bias inside verification-guided search & consensus ranking.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class SpecAnchors:
    """Language-agnostic verifiable anchors extracted verbatim from a specification."""

    quoted_columns: Tuple[str, ...] = ()
    quoted_titles: Tuple[str, ...] = ()
    quoted_xlabels: Tuple[str, ...] = ()
    quoted_ylabels: Tuple[str, ...] = ()
    expected_exceptions: Tuple[str, ...] = ()
    return_tuple_arity: Optional[int] = None
    expects_dataframe: bool = False
    expects_axes: bool = False
    expects_figure: bool = False

    def is_empty(self) -> bool:
        return not (
            self.quoted_columns
            or self.quoted_titles
            or self.quoted_xlabels
            or self.quoted_ylabels
            or self.expected_exceptions
        )


_KNOWN_EXCEPTIONS: Tuple[str, ...] = (
    "ValueError",
    "TypeError",
    "FileNotFoundError",
    "KeyError",
    "IndexError",
    "ZeroDivisionError",
)


def extract_specification_anchors(prompt: str) -> SpecAnchors:
    """Deterministically extract verbatim verifiable specification anchors from `prompt`."""
    text = str(prompt or "")
    if not text.strip():
        return SpecAnchors()

    # 1. Quoted column lists like ['Product', 'Quantity', 'Price']
    cols: List[str] = []
    for m in re.finditer(r"columns?\s*(?:are|of|:|named)?\s*(\[[^\]]{3,240}\])", text, flags=re.IGNORECASE):
        raw_list = m.group(1)
        try:
            parsed = ast.literal_eval(raw_list)
        except Exception:
            continue
        if isinstance(parsed, list) and parsed and all(isinstance(x, str) and x.strip() for x in parsed):
            for col in parsed:
                c_s = col.strip()
                if c_s and c_s not in cols:
                    cols.append(c_s)

    # 1b. Starter-code constant lists like `COLUMNS = ['col1', 'col2', 'col3']` inside fenced blocks
    _pos_blk = 0
    while True:
        _fi = text.find("```", _pos_blk)
        if _fi == -1:
            break
        _nl = text.find("\n", _fi + 3)
        if _nl == -1:
            break
        _fj = text.find("```", _nl + 1)
        if _fj == -1:
            break
        _blk = text[_nl + 1 : _fj]
        _pos_blk = _fj + 3
        for m_c in re.finditer(r"^\s*([A-Z0-9_]*COL[A-Z0-9_]*)\s*=\s*(\[[^\]]{3,240}\])", _blk, flags=re.MULTILINE):
            try:
                parsed_c = ast.literal_eval(m_c.group(2))
            except Exception:
                continue
            if isinstance(parsed_c, list) and parsed_c and all(isinstance(x, str) and x.strip() for x in parsed_c):
                for col in parsed_c:
                    c_s = col.strip()
                    if c_s and c_s not in cols:
                        cols.append(c_s)

    # 1c. Singular & paired quoted column references (e.g. `column "col3"`, `lacks 'Date' or 'Sales' columns`)
    _q_col = r"(?:'([^'\n]{1,40})'|\"([^\"\n]{1,40})\"|`([^`\n]{1,40})`)"
    for m_sc in re.finditer(rf"\bcolumns?\s+{_q_col}", text, flags=re.IGNORECASE):
        val_c = next((g for g in m_sc.groups() if g is not None), "").strip()
        if val_c and val_c not in cols:
            cols.append(val_c)
    for m_pc in re.finditer(
        r"\b(?:lacks?|missing|has|with|contain\w*)\s+((?:['\"`][^'\"`\n]{1,40}['\"`](?:\s+(?:and|or|,)\s+|\s*,\s*)?)+)\s+columns?\b",
        text,
        flags=re.IGNORECASE,
    ):
        span_txt = m_pc.group(1)
        for m_q in re.finditer(_q_col, span_txt):
            val_c = next((g for g in m_q.groups() if g is not None), "").strip()
            if val_c and val_c not in cols:
                cols.append(val_c)

    # 2. Quoted title / xlabel / ylabel strings (supports single, double, and backtick quotes)
    def _extract_quoted_after(pattern: str) -> Tuple[str, ...]:
        found: List[str] = []
        for mm in re.finditer(pattern, text, flags=re.IGNORECASE):
            val = next((g for g in mm.groups() if g is not None), "").strip()
            if val and len(val) <= 80 and val not in found:
                found.append(val)
        return tuple(found)

    _q_val = r"(?:'([^'\n]{1,80})'|\"([^\"\n]{1,80})\"|`([^`\n]{1,80})`)"
    xlabels = _extract_quoted_after(
        rf"\bx[-_\s]?axis\s+(?:labeled|labelled|as|is|label|to|of)\s+(?:as\s+|to\s+)?{_q_val}"
    )
    if not xlabels:
        xlabels = _extract_quoted_after(
            rf"\bxlabel\s+(?:as\s+|is\s+|to\s+|of\s+)?{_q_val}"
        )
    ylabels = _extract_quoted_after(
        rf"\by[-_\s]?axis\s+(?:labeled|labelled|as|is|label|to|of)\s+(?:as\s+|to\s+)?{_q_val}"
    )
    if not ylabels:
        ylabels = _extract_quoted_after(
            rf"\bylabel\s+(?:as\s+|is\s+|to\s+|of\s+)?{_q_val}"
        )
    _axis_vals = set(xlabels) | set(ylabels)
    titles = tuple(
        t for t in _extract_quoted_after(
            rf"\b(?:title|titled|(?<!axis\s)(?<!axis\t)labeled|(?<!axis\s)(?<!axis\t)labelled)\s+(?:of\s+|as\s+|is\s+|to\s+)?(?:the\s+)?{_q_val}"
        )
        if t not in _axis_vals
    )

    # 3. Declared exceptions (`raise ...: ValueError:` or `for: ValueError:`)
    excs: List[str] = []
    for exc_name in _KNOWN_EXCEPTIONS:
        if re.search(rf"\brais\w*\b[^\n]{{0,60}}\b{exc_name}\b", text, flags=re.IGNORECASE):
            excs.append(exc_name)

    # 4. Return-type cues inside output section
    out_sec = text
    m_out = re.search(r"should\s+output\s+with\s*:(.*?)(?:you\s+should\s+write|```|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if m_out:
        out_sec = m_out.group(1)
    expects_df = bool(re.search(r"\bDataFrame\b", out_sec))
    expects_ax = bool(re.search(r"\bAxes\b", out_sec))
    expects_fig = bool(re.search(r"\bFigure\b", out_sec))
    ret_arity: Optional[int] = None
    if re.search(r"\btuple\b", out_sec, flags=re.IGNORECASE):
        hits = sum([expects_df, expects_ax, expects_fig])
        if hits >= 2:
            ret_arity = hits

    return SpecAnchors(
        quoted_columns=tuple(cols),
        quoted_titles=titles,
        quoted_xlabels=xlabels,
        quoted_ylabels=ylabels,
        expected_exceptions=tuple(excs),
        return_tuple_arity=ret_arity,
        expects_dataframe=expects_df,
        expects_axes=expects_ax,
        expects_figure=expects_fig,
    )


def _normalize_spec_type_token(raw_type: str) -> str:
    """Normalize a docstring type expression to a canonical STRATA carrier name."""
    t = str(raw_type or "").strip().strip("`'\"").rstrip(".,;:")
    if not t:
        return ""
    tl = t.lower()
    # Strip leading optional/default qualifiers
    tl = re.sub(r"^optional\s*[\[\(]?\s*", "", tl)
    tl = re.sub(r"\s*[\]\)]?\s*,\s*optional.*$", "", tl)
    tl = re.sub(r"\s*,\s*default.*$", "", tl)
    tl = re.sub(r"\s*or\s+none\s*$", "", tl)
    tl = tl.strip().rstrip("])")
    # Nested container phrasing like "list of list", "list of int", "list[float]"
    m_of = re.match(r"^list\s+of\s+([a-z0-9_\[\]\.\s]+)$", tl)
    if m_of:
        inner = m_of.group(1).strip().split()[0].rstrip("s")
        inner_norm = _normalize_spec_type_token(inner)
        if inner_norm:
            return f"list[{inner_norm}]"
        return "list"
    if tl.startswith("list[") or tl.startswith("sequence["):
        return tl
    # Strip module prefix (e.g. pandas.DataFrame -> DataFrame, np.ndarray -> ndarray)
    base = t.split(",")[-1].strip() if "," in t and "optional" not in t.lower() else t
    base = re.sub(r"\boptional\b", "", base, flags=re.IGNORECASE).strip(" ,[]()`'\"")
    leaf = base.split(".")[-1].strip()
    leaf_l = leaf.lower()
    canonical = {
        "int": "int",
        "integer": "int",
        "float": "float",
        "number": "float",
        "str": "str",
        "string": "str",
        "bool": "bool",
        "boolean": "bool",
        "list": "list",
        "lists": "list",
        "dict": "dict",
        "dictionary": "dict",
        "tuple": "tuple",
        "set": "set",
        "dataframe": "DataFrame",
        "series": "Series",
        "ndarray": "ndarray",
        "array": "ndarray",
        "bytes": "bytes",
    }
    return canonical.get(leaf_l, leaf if leaf.isidentifier() else "")


def extract_param_carriers_from_spec(
    prompt: str,
    function_params: tuple | list,
) -> dict:
    """
    Purely syntactic docstring parameter-type extractor for untyped function signatures.
    Recognizes standard formal styles:
      - Google:  `param_name (type_expr): ...`
      - Bullet:  `- param_name (type_expr): ...`
      - Sphinx:  `:param type_expr param_name:` or `:type param_name: type_expr`
      - Typed:   `param_name: type_expr`
    Zero domain/benchmark hardcodes.
    """
    text = str(prompt or "")
    params = [str(p).strip() for p in (function_params or ()) if str(p).strip()]
    if not text.strip() or not params:
        return {}
    param_set = set(params)
    out: dict = {}

    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        # 1. Google / Bullet: `[-] name (type_expr):`
        m_g = re.match(r"^(?:[-*]\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]{1,64})\)\s*:", ln)
        if m_g and m_g.group(1) in param_set and m_g.group(1) not in out:
            norm = _normalize_spec_type_token(m_g.group(2))
            if norm:
                out[m_g.group(1)] = norm
                continue
        # 2. Sphinx `:type name: type_expr`
        m_st = re.match(r"^:type\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^\n]{1,64})$", ln)
        if m_st and m_st.group(1) in param_set and m_st.group(1) not in out:
            norm = _normalize_spec_type_token(m_st.group(2))
            if norm:
                out[m_st.group(1)] = norm
                continue
        # 3. Sphinx `:param type_expr name:`
        m_sp = re.match(r"^:param\s+([A-Za-z_][A-Za-z0-9_\.\[\]]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", ln)
        if m_sp and m_sp.group(2) in param_set and m_sp.group(2) not in out:
            norm = _normalize_spec_type_token(m_sp.group(1))
            if norm:
                out[m_sp.group(2)] = norm
                continue
        # 4. Inline signature / typed docstring: `name: type_expr` (only when type token is short)
        m_t = re.match(r"^(?:[-*]\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_\.\[\]]{1,40})(?:\s|$|\.)", ln)
        if m_t and m_t.group(1) in param_set and m_t.group(1) not in out:
            norm = _normalize_spec_type_token(m_t.group(2))
            if norm and norm.lower() in (
                "int", "float", "str", "bool", "list", "dict", "tuple", "set",
                "dataframe", "series", "ndarray", "bytes",
            ) or norm.lower().startswith("list["):
                out[m_t.group(1)] = norm
    # 5. Inline prose parenthetical: `param_name (type_expr)` when token resolves to a canonical carrier
    if len(out) < len(param_set):
        canon_inline = (
            "int", "float", "str", "bool", "list", "dict", "tuple", "set",
            "dataframe", "series", "ndarray", "bytes",
        )
        for m_in in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]{1,64})\)", text):
            nm = m_in.group(1)
            if nm in param_set and nm not in out:
                norm = _normalize_spec_type_token(m_in.group(2))
                if norm and (norm.lower() in canon_inline or norm.lower().startswith("list[")):
                    out[nm] = norm

    # 6. Quoted/backticked parameter type predicate: `'df' is not a DataFrame`
    if len(out) < len(param_set):
        canon_pred = (
            "int", "float", "str", "bool", "list", "dict", "tuple", "set",
            "dataframe", "series", "ndarray", "bytes",
        )
        for m_pr in re.finditer(
            r"['\"`]?([A-Za-z_][A-Za-z0-9_]*)['\"`]?\s+is\s+(?:not\s+)?(?:a|an)\s+(?:[A-Za-z_]+\s+)?([A-Za-z_][A-Za-z0-9_\.\[\]]{1,40})",
            text,
            flags=re.IGNORECASE,
        ):
            nm = m_pr.group(1)
            if nm in param_set and nm not in out:
                norm = _normalize_spec_type_token(m_pr.group(2))
                if norm and (norm.lower() in canon_pred or norm.lower().startswith("list[")):
                    out[nm] = norm

    # 7. Opening-sentence prose fallback when exactly 1 parameter remains unresolved
    unresolved = [p for p in params if p not in out]
    if len(unresolved) == 1:
        p_only = unresolved[0]
        p_only_l = p_only.lower()
        head_txt = " ".join(text.splitlines()[:4])
        if re.search(r"\blist\s+of\s+elements\b[^\n]{0,80}\beach\s+element\s+is\s+a\s+list\b|\blist\s+of\s+lists\b", head_txt, flags=re.IGNORECASE):
            out[p_only] = "list[list]"
        elif re.search(r"\bfrom\s+a\s+(?:[A-Za-z_]+\s+)?DataFrame\b", head_txt, flags=re.IGNORECASE):
            out[p_only] = "DataFrame"
        elif re.search(r"\b(?:given|input|a)\s+list\b", head_txt, flags=re.IGNORECASE) or "list" in p_only_l:
            out[p_only] = "list"
        elif re.search(r"\b(?:number\s+of\s+steps|positive\s+integer)\b", text, flags=re.IGNORECASE) and (
            re.search(rf"['\"`]{re.escape(p_only)}['\"`]\s+number\s+of", head_txt, flags=re.IGNORECASE)
            or re.search(rf"['\"`]?{re.escape(p_only)}['\"`]?\s+must\s+be\s+a\s+positive\s+integer", text, flags=re.IGNORECASE)
        ):
            out[p_only] = "int"
    return out


__all__ = ["SpecAnchors", "extract_param_carriers_from_spec", "extract_specification_anchors"]
