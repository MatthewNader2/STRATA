"""
src/bidirectional_elaborator.py — Bidirectional AST Elaborator over Compiled Universe Signatures.

Implements Judgment 2 fallback: checks Python AST imports against loaded modules, tracks
receiver carriers/typestates and literal enum/unit/refinement constraints against universe
signatures, elaborates Tier-1 coercions and typed holes, and validates return arity/carriers.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field, replace
import importlib
import inspect
import textwrap
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from ...coercion_graph import ObjectSignature, join_object_signatures
    from ...language_backend import PythonASTBackend, get_active_language_backend
    from ...schema import (
        CORE_STDLIB_MODULES,
        TOP_CARRIERS,
        TOP_STATES,
        VOID_CARRIERS,
        derive_value_class,
        get_attr,
        validate_enum_slot_value,
    )
    from .security_policy import SecurityPolicy, SecurityViolationError
    from ...type_system import REFINEMENT_SAT, RefinementAlgebra, format_carrier, parse_carrier
except (ImportError, ValueError):
    from coercion_graph import ObjectSignature, join_object_signatures
    from language_backend import PythonASTBackend, get_active_language_backend
    from schema import (
        CORE_STDLIB_MODULES,
        TOP_CARRIERS,
        TOP_STATES,
        VOID_CARRIERS,
        derive_value_class,
        get_attr,
        validate_enum_slot_value,
    )
    from security_policy import SecurityPolicy, SecurityViolationError
    from type_system import REFINEMENT_SAT, RefinementAlgebra, format_carrier, parse_carrier


def _mask_template_placeholders(tmpl: str) -> str:
    """Replace `{placeholder}` spans cleanly with valid AST identifiers."""
    out: List[str] = []
    i = 0
    n = len(tmpl)
    idx = 0
    while i < n:
        ch = tmpl[i]
        if ch == "{":
            if i + 1 < n and tmpl[i + 1] == "{":
                out.append("{")
                i += 2
                continue
            j = tmpl.find("}", i + 1)
            if j != -1:
                out.append(f"_ph_{idx}")
                idx += 1
                i = j + 1
                continue
        elif ch == "}" and i + 1 < n and tmpl[i + 1] == "}":
            out.append("}")
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _normalize_carrier_token(raw: Any) -> str:
    t = str(raw or "").strip()
    if "." in t and "[" not in t:
        t = t.rsplit(".", 1)[-1].strip()
    return t or "any"


def _split_union_carriers(spec: str) -> List[str]:
    """Split `A | B`, `Union[A, B]`, or `Optional[A]` at top-level brackets into branch carrier strings."""
    s = str(spec or "").strip()
    if not s:
        return []
    for prefix in ("typing.Optional[", "Optional["):
        if s.startswith(prefix) and s.endswith("]"):
            inner = s[len(prefix) : -1].strip()
            return _split_union_carriers(inner) + ["None"]
    for prefix in ("typing.Union[", "Union["):
        if s.startswith(prefix) and s.endswith("]"):
            inner = s[len(prefix) : -1].strip()
            parts: List[str] = []
            depth = 0
            buf: List[str] = []
            for ch in inner:
                if ch in "[(":
                    depth += 1
                elif ch in "])":
                    depth = max(0, depth - 1)
                if ch == "," and depth == 0:
                    seg = "".join(buf).strip()
                    if seg:
                        parts.extend(_split_union_carriers(seg))
                    buf = []
                else:
                    buf.append(ch)
            tail = "".join(buf).strip()
            if tail:
                parts.extend(_split_union_carriers(tail))
            return parts
    if "|" in s:
        parts_pipe: List[str] = []
        depth = 0
        buf = []
        for ch in s:
            if ch in "[(":
                depth += 1
            elif ch in "])":
                depth = max(0, depth - 1)
            if ch == "|" and depth == 0:
                seg = "".join(buf).strip()
                if seg:
                    parts_pipe.append(seg)
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            parts_pipe.append(tail)
        if len(parts_pipe) >= 2:
            return parts_pipe
    return [s]


def _dotted_name(node: ast.AST) -> List[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        if base:
            return base + [node.attr]
        return [node.attr]
    return []


def _format_morphism_brief(morph: Any) -> str:
    mod = str(get_attr(morph, "module_name", None) or "").strip()
    tmpl = " ".join(str(get_attr(morph, "code_template", None) or "").split())
    if tmpl and "=" in tmpl and "\n" not in tmpl:
        call_view = tmpl.split("=", 1)[1].strip()
    else:
        call_view = tmpl or str(get_attr(morph, "morphism_id", None) or "")
    raw_dom = get_attr(morph, "domain", {}) or {}
    dom_bits: List[str] = []
    if isinstance(raw_dom, dict):
        for sk, sv in list(raw_dom.items())[:5]:
            car = str(get_attr(sv, "carrier", None) or "any").strip()
            req = bool(get_attr(sv, "required", True))
            def_v = get_attr(sv, "default_value", None)
            if not req or def_v is not None:
                dom_bits.append(f"{sk}: {car}={def_v!r}")
            else:
                dom_bits.append(f"{sk}: {car}")
        if len(raw_dom) > 5:
            dom_bits.append("...")
    raw_cod = get_attr(morph, "codomain", {}) or {}
    cod_bits: List[str] = []
    if isinstance(raw_cod, dict):
        for sv in raw_cod.values():
            cod_bits.append(str(get_attr(sv, "carrier", None) or "any").strip())
    cod_str = ", ".join(cod_bits) if cod_bits else "Unit"
    mut = str(get_attr(morph, "mutation_type", "pure") or "pure").strip().lower()
    mut_tag = f" [{mut}]" if mut != "pure" and not cod_bits else ""
    doc = " ".join(str(get_attr(morph, "docstring", None) or "").split())[:72]
    head = f"[{mod}] {call_view}" if mod else call_view
    sig = f"({', '.join(dom_bits)}) -> {cod_str}{mut_tag}"
    return f"- {head} | {sig}" + (f" :: {doc}" if doc else "")


@dataclass
class UniverseSignatureIndex:
    """Compiled structural symbol & dependency index built strictly from loaded manifests."""

    loaded_modules: Set[str]
    allowed_import_roots: Set[str]
    core_stdlib_modules: Set[str]
    import_root_to_modules: Dict[str, Set[str]]
    alias_to_module: Dict[str, str]
    alias_to_import_stmt: Dict[str, str]
    symbol_to_import_stmt: Dict[str, str]
    symbol_to_morphisms: Dict[str, List[Any]]
    void_only_symbols: Set[str]
    dynamic_carrier_signatures: Dict[str, ObjectSignature]
    pre_transition_states: Set[str] = field(default_factory=set)

    @classmethod
    def build(
        cls,
        morphisms: Sequence[Any],
        loaded_modules: Iterable[str],
        module_aliases: Optional[Dict[str, Iterable[str]]] = None,
        carrier_prototypes: Optional[Dict[str, ObjectSignature]] = None,
        core_stdlib_modules: Optional[Iterable[str]] = None,
    ) -> "UniverseSignatureIndex":
        loaded_set = {str(m).strip().lower() for m in loaded_modules if str(m).strip()}
        if core_stdlib_modules is not None:
            stdlib_set = {str(m).strip().lower() for m in core_stdlib_modules if str(m).strip()}
        else:
            stdlib_set = {m.lower() for m in get_active_language_backend().core_stdlib_modules()} or set(CORE_STDLIB_MODULES)
        allowed_roots: Set[str] = set(loaded_set) | set(stdlib_set)
        root_to_mods: Dict[str, Set[str]] = {m: {m} for m in loaded_set}
        alias_to_mod: Dict[str, str] = {m: m for m in loaded_set}
        if module_aliases:
            for mod, als in module_aliases.items():
                mod_l = str(mod).strip().lower()
                if mod_l not in loaded_set:
                    continue
                for al in als:
                    al_s = str(al).strip().lower()
                    if al_s:
                        allowed_roots.add(al_s)
                        root_to_mods.setdefault(al_s, set()).add(mod_l)
                        alias_to_mod.setdefault(al_s, mod_l)

        alias_to_stmt: Dict[str, str] = {}
        symbol_to_stmt: Dict[str, str] = {}
        symbol_to_morphs: Dict[str, List[Any]] = {}
        symbol_seen_ids: Dict[str, Set[str]] = {}
        all_void_flags: Dict[str, List[bool]] = {}

        for morph in morphisms:
            mod = str(get_attr(morph, "module_name", None) or "").strip().lower()
            mid = str(get_attr(morph, "morphism_id", None) or "").strip()
            raw_deps = list(get_attr(morph, "dependencies", ()) or ())
            for raw_d in raw_deps:
                ds = str(raw_d or "").strip()
                if not ds:
                    continue
                stmt_cand = ds if (ds.startswith("import ") or ds.startswith("from ")) else f"import {ds}"
                try:
                    d_tree = ast.parse(stmt_cand)
                except SyntaxError:
                    continue
                for node in d_tree.body:
                    if isinstance(node, ast.Import):
                        for al in node.names:
                            root = al.name.split(".", 1)[0].strip().lower()
                            if root:
                                allowed_roots.add(root)
                                if mod:
                                    root_to_mods.setdefault(root, set()).add(mod)
                            bind = (al.asname or al.name.split(".", 1)[0]).strip()
                            if bind:
                                alias_to_stmt.setdefault(bind, stmt_cand)
                                if mod:
                                    alias_to_mod.setdefault(bind.lower(), mod)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        root = node.module.split(".", 1)[0].strip().lower()
                        if root:
                            allowed_roots.add(root)
                            if mod:
                                root_to_mods.setdefault(root, set()).add(mod)
                        for al in node.names:
                            if al.name == "*":
                                continue
                            bind = (al.asname or al.name).strip()
                            if bind:
                                single_stmt = f"from {node.module} import {al.name}" + (
                                    f" as {al.asname}" if al.asname else ""
                                )
                                symbol_to_stmt.setdefault(bind, single_stmt)
                                if mod:
                                    alias_to_mod.setdefault(bind.lower(), mod)

            raw_cod = get_attr(morph, "codomain", {}) or {}
            is_void_morph = not bool(raw_cod)
            if not is_void_morph and isinstance(raw_cod, dict):
                prim_c = get_attr(morph, "primary_codomain_slot", None)
                c_slot = raw_cod.get(prim_c) if (prim_c and prim_c in raw_cod) else next(iter(raw_cod.values()), None)
                if c_slot is not None:
                    c_car_l = str(get_attr(c_slot, "carrier", None) or "").strip().lower()
                    if c_car_l in VOID_CARRIERS:
                        is_void_morph = True

            tmpls: List[str] = []
            main_t = str(get_attr(morph, "code_template", None) or "").strip()
            if main_t:
                tmpls.append(main_t)
            for alt_t in (get_attr(morph, "code_templates", None) or {}).values():
                alt_s = str(alt_t or "").strip()
                if alt_s and alt_s not in tmpls:
                    tmpls.append(alt_s)

            for tmpl in tmpls:
                masked = _mask_template_placeholders(tmpl)
                try:
                    t_ast = ast.parse(masked)
                except SyntaxError:
                    continue
                for node in ast.walk(t_ast):
                    sym_name: Optional[str] = None
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Attribute):
                            sym_name = node.func.attr
                        elif isinstance(node.func, ast.Name) and not node.func.id.startswith("_ph_"):
                            sym_name = node.func.id
                    if sym_name:
                        seen = symbol_seen_ids.setdefault(sym_name, set())
                        if mid not in seen:
                            seen.add(mid)
                            symbol_to_morphs.setdefault(sym_name, []).append(morph)
                            all_void_flags.setdefault(sym_name, []).append(is_void_morph)

        void_only: Set[str] = {
            sym for sym, flags in all_void_flags.items()
            if flags and all(flags)
        }
        # Graph-derive pre-transition typestates purely from state-transitioning morphisms
        # (source states of in_place / stateful_allocation morphisms that are never produced as post-states).
        src_states: Set[str] = set()
        prod_states: Set[str] = set()
        for morph in morphisms:
            mut_t = str(get_attr(morph, "mutation_type", None) or "").strip().lower()
            if mut_t not in ("in_place", "stateful_allocation"):
                continue
            mod_m = str(get_attr(morph, "module_name", None) or "").strip().lower()
            raw_dom = get_attr(morph, "domain", {}) or {}
            raw_cod = get_attr(morph, "codomain", {}) or {}
            if not isinstance(raw_dom, dict) or not isinstance(raw_cod, dict):
                continue
            cod_ts_set: Set[str] = set()
            for cv in raw_cod.values():
                cts = str(get_attr(cv, "typestate", None) or "").strip().lower()
                if cts and cts not in TOP_STATES:
                    full_c = cts if ("::" in cts or not mod_m) else f"{mod_m}::{cts}"
                    cod_ts_set.add(full_c)
                    cod_ts_set.add(cts.split("::", 1)[-1])
            if not cod_ts_set:
                continue
            dom_ts_set: Set[str] = set()
            for dv in raw_dom.values():
                if derive_value_class(dv) != "data":
                    continue
                dts = str(get_attr(dv, "typestate", None) or "").strip().lower()
                if dts and dts not in TOP_STATES:
                    full_d = dts if ("::" in dts or not mod_m) else f"{mod_m}::{dts}"
                    dom_ts_set.add(full_d)
                    dom_ts_set.add(dts.split("::", 1)[-1])
            if dom_ts_set - cod_ts_set:
                src_states.update(dom_ts_set)
                prod_states.update(cod_ts_set)
        pre_ts_set: Set[str] = (src_states - prod_states) | {"uninitialized"}

        return cls(
            loaded_modules=loaded_set,
            allowed_import_roots=allowed_roots,
            core_stdlib_modules=stdlib_set,
            import_root_to_modules=root_to_mods,
            alias_to_module=alias_to_mod,
            alias_to_import_stmt=alias_to_stmt,
            symbol_to_import_stmt=symbol_to_stmt,
            symbol_to_morphisms=symbol_to_morphs,
            void_only_symbols=void_only,
            dynamic_carrier_signatures=dict(carrier_prototypes or {}),
            pre_transition_states=pre_ts_set,
        )

    def format_api_card(self, morphisms_subset: Sequence[Any]) -> str:
        lines: List[str] = []
        seen: Set[str] = set()
        for morph in morphisms_subset:
            mid = str(get_attr(morph, "morphism_id", None) or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            lines.append(_format_morphism_brief(morph))
        return "\n".join(lines)

    def suggest_for_carrier(
        self,
        carrier: str,
        *,
        lattice: Any = None,
        allowed_modules: Optional[Set[str]] = None,
        top_k: int = 4,
    ) -> List[Any]:
        """Return candidate morphisms accepting or producing `carrier` for CEGIS repair."""
        c_norm = _normalize_carrier_token(carrier).lower()
        if not c_norm or c_norm in TOP_CARRIERS:
            return []
        matches: List[Any] = []
        seen_ids: Set[str] = set()
        allowed_l = {str(m).strip().lower() for m in allowed_modules} if allowed_modules is not None else None
        for morph_list in self.symbol_to_morphisms.values():
            for morph in morph_list:
                mid = str(get_attr(morph, "morphism_id", None) or "").strip()
                if not mid or mid in seen_ids:
                    continue
                mod_m = str(get_attr(morph, "module_name", None) or "").strip().lower()
                if allowed_l is not None and mod_m and mod_m not in allowed_l:
                    continue
                matched = False
                for slot in list((get_attr(morph, "domain", {}) or {}).values()) + list(
                    (get_attr(morph, "codomain", {}) or {}).values()
                ):
                    s_car = _normalize_carrier_token(get_attr(slot, "carrier", None) or "").lower()
                    if not s_car or s_car in TOP_CARRIERS:
                        continue
                    if s_car == c_norm or (
                        lattice is not None and (lattice.is_subtype(c_norm, s_car) or lattice.is_subtype(s_car, c_norm))
                    ):
                        matched = True
                        break
                if matched:
                    seen_ids.add(mid)
                    matches.append(morph)
                    if len(matches) >= top_k:
                        return matches
        return matches


def _is_pure_fixture_rhs(node: ast.expr, protected_inputs: Set[str]) -> bool:
    """Return True iff `node` is a side-effect-free literal/fixture initializer with zero reads of `protected_inputs`."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in protected_inputs:
            return False
    allowed_nodes = (
        ast.Constant,
        ast.List,
        ast.Tuple,
        ast.Set,
        ast.Dict,
        ast.UnaryOp,
        ast.BinOp,
        ast.BoolOp,
        ast.Compare,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.comprehension,
        ast.Name,
        ast.Attribute,
        ast.Subscript,
        ast.Slice,
        ast.Call,
        ast.keyword,
        ast.expr_context,
        ast.operator,
        ast.unaryop,
        ast.boolop,
        ast.cmpop,
    )
    return all(isinstance(sub, allowed_nodes) for sub in ast.walk(node))


def _strip_pre_read_fixture_clobbers(
    stmts: List[ast.stmt],
    protected_inputs: Set[str],
) -> Tuple[List[ast.stmt], List[str]]:
    """
    Open-context Gamma_0 hygiene: eliminate pre-read pure fixture re-assignments to read-only
    pre-bound variables while preserving genuine read-then-update mutations.
    """
    if not protected_inputs or not stmts:
        return stmts, []

    def _tgt_names(tgt: ast.AST) -> Optional[List[str]]:
        if isinstance(tgt, ast.Name):
            return [tgt.id]
        if isinstance(tgt, (ast.Tuple, ast.List)):
            out_n: List[str] = []
            for el in tgt.elts:
                sub = _tgt_names(el)
                if sub is None:
                    return None
                out_n.extend(sub)
            return out_n
        return None

    kept: List[ast.stmt] = []
    stripped_vars: List[str] = []
    seen_reads: Set[str] = set()
    for st in stmts:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            kept.append(st)
            continue
        is_pure_clobber = False
        clob_names: List[str] = []
        if isinstance(st, ast.Assign):
            all_tgts: List[str] = []
            valid_tgt = True
            for tgt in st.targets:
                nms = _tgt_names(tgt)
                if not nms:
                    valid_tgt = False
                    break
                all_tgts.extend(nms)
            if (
                valid_tgt
                and all_tgts
                and all(nm in protected_inputs and nm not in seen_reads for nm in all_tgts)
                and _is_pure_fixture_rhs(st.value, (protected_inputs - set(stripped_vars)) | set(all_tgts))
            ):
                is_pure_clobber = True
                clob_names = all_tgts
        elif isinstance(st, ast.AnnAssign) and st.value is not None:
            nms = _tgt_names(st.target)
            if (
                nms
                and all(nm in protected_inputs and nm not in seen_reads for nm in nms)
                and _is_pure_fixture_rhs(st.value, (protected_inputs - set(stripped_vars)) | set(nms))
            ):
                is_pure_clobber = True
                clob_names = nms

        if is_pure_clobber:
            stripped_vars.extend(clob_names)
            continue
        kept.append(st)
        for nd in ast.walk(st):
            if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load):
                seen_reads.add(nd.id)

    has_body_stmt = any(not isinstance(s, (ast.Import, ast.ImportFrom)) for s in kept)
    if not stripped_vars or not has_body_stmt:
        return stmts, []
    return kept, list(dict.fromkeys(stripped_vars))


def _partition_module_headers(tree: ast.Module) -> None:
    """Partition module body canonically: [docstring] < [__future__ imports] < [imports] < [body]."""
    if not tree.body:
        return
    docs: List[ast.stmt] = []
    futures: List[ast.stmt] = []
    imports: List[ast.stmt] = []
    rest: List[ast.stmt] = []
    start_idx = 0
    if (
        isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        docs.append(tree.body[0])
        start_idx = 1
    for st in tree.body[start_idx:]:
        if isinstance(st, ast.ImportFrom) and st.module == "__future__":
            futures.append(st)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            imports.append(st)
        else:
            rest.append(st)
    tree.body = docs + futures + imports + rest


@dataclass
class BidirectionalElaborationResult:
    ok: bool
    code: str = ""
    refusal_kind: Optional[str] = None
    diagnostics: List[str] = field(default_factory=list)
    holes_filled: int = 0
    coercions_inserted: int = 0
    imports_elaborated: List[str] = field(default_factory=list)
    suggested_morphisms: List[Any] = field(default_factory=list)
    stripped_fixture_vars: List[str] = field(default_factory=list)
    certificate_tier: str = "BOUNDARY_VERIFIED"
    used_open_world_external: bool = False


def _strip_reasoning_blocks(text: str) -> str:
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
            # Unclosed <think>: check if fenced code appears inside it; keep text before <think> or after first fence
            fence_pos = low.find("```", t_start + 7)
            code_pos = low.find("<code>", t_start + 7)
            cut = min([p for p in (fence_pos, code_pos) if p != -1], default=-1)
            cur = cur[cut:].strip() if cut != -1 else cur[:t_start].strip()
            break
    low2 = cur.lower()
    if "</think>" in low2 and "<think>" not in low2:
        cur = cur[low2.rfind("</think>") + 8 :].strip()
    return cur


def _has_real_ast_stmt(cand: str) -> bool:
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


def extract_python_code_block(raw_text: str) -> str:
    """Extract Python code cleanly from markdown fences, `<code>` tags, or prose-wrapped SLM outputs."""
    text = _strip_reasoning_blocks(str(raw_text or "").strip())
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
            if end == -1 and cleaned.strip() and not _has_real_ast_stmt(cleaned):
                cand_lines = cleaned.splitlines()
                for k in range(len(cand_lines) - 1, 0, -1):
                    prefix = "\n".join(cand_lines[:k]).strip("\r\n")
                    if prefix.strip() and _has_real_ast_stmt(prefix):
                        return prefix
            if cleaned.strip():
                return cleaned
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
            return best_code

    if _has_real_ast_stmt(text):
        return text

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
                except SyntaxError as se:
                    err_ln = int(se.lineno or 0)
                    # Error on line 1 means lines[i] itself is non-Python prose; skip past i
                    if err_ln <= 1:
                        break
                    # Otherwise error starts inside trailing prose at (i + err_ln - 1)
                    nxt_j = i + err_ln - 1
                    j = nxt_j if nxt_j < j else j - 1
                    continue
                if t.body and any(
                    not (isinstance(nd, ast.Expr) and isinstance(nd.value, ast.Constant) and isinstance(nd.value.value, str))
                    for nd in t.body
                ):
                    best_span = cand
                    best_len = j - i
                    found_valid_j = True
                break
            if found_valid_j:
                # Longer spans cannot start inside lines[i:j] because extending i only shortens span unless spanning past j
                i += 1
            else:
                i += 1
        if best_span:
            return best_span
    return text


def _build_def_header(
    function_name: str,
    function_params: Sequence[str],
    function_defaults: Optional[Dict[str, Any]],
) -> str:
    defs = function_defaults or {}
    parts: List[str] = []
    for p in function_params:
        p_s = str(p).strip()
        if not p_s:
            continue
        if p_s in defs:
            parts.append(f"{p_s}={defs[p_s]!r}")
        else:
            parts.append(p_s)
    return f"def {function_name}({', '.join(parts)}):"


class BidirectionalElaborator:
    """
    Bidirectional Five-Axis AST Typechecker, Coercion Elaborator, & Typed-Hole Splicer
    over STRATA's compiled universe signature and coercion subcategory.
    """

    def __init__(
        self,
        universe_index: UniverseSignatureIndex,
        coercion_graph: Any,
        lattice: Any,
        unit_algebra: Any = None,
        retriever: Any = None,
        hole_solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        security_policy: Optional[SecurityPolicy] = None,
    ) -> None:
        self.index = universe_index
        self.coercion_graph = coercion_graph
        self.lattice = lattice
        self.unit_algebra = unit_algebra
        self.retriever = retriever
        self.hole_solver_fn = hole_solver_fn
        self.security_policy = security_policy or SecurityPolicy()
        active_b = get_active_language_backend()
        self.backend = active_b if active_b.safe_builtins else PythonASTBackend(None)
        self._runtime_mod_cache: Dict[str, Any] = {}
        self._runtime_sig_cache: Dict[Tuple[str, str, str], Optional[Tuple[bool, Set[str]]]] = {}
        self._runtime_cls_cache: Dict[Tuple[str, str], Any] = {}

    def _load_runtime_module(self, mod_name: str, dotted_prefix: Sequence[str] = ()) -> Any:
        mod_key = str(mod_name or "").strip().lower()
        if not mod_key or mod_key in ("__external__",):
            return None
        if mod_key not in self._runtime_mod_cache:
            candidates: List[str] = [str(mod_name).strip()]
            ir_map = getattr(self.index, "import_root_to_modules", None) or {}
            for ir_root, mods_set in ir_map.items():
                if mod_key in mods_set and ir_root not in candidates:
                    candidates.append(str(ir_root))
            loaded_obj: Any = None
            for cand in candidates:
                if not cand:
                    continue
                try:
                    loaded_obj = importlib.import_module(cand)
                    break
                except Exception:
                    continue
            self._runtime_mod_cache[mod_key] = loaded_obj
        cur = self._runtime_mod_cache.get(mod_key)
        if cur is None:
            return None
        for part in dotted_prefix:
            if not part or not hasattr(cur, part):
                return None
            cur = getattr(cur, part, None)
            if cur is None:
                return None
        return cur

    def _resolve_runtime_class(self, mod_name: str, class_name: str) -> Any:
        key = (str(mod_name or "").strip().lower(), str(class_name or "").strip())
        if not key[0] or not key[1]:
            return None
        if key in self._runtime_cls_cache:
            return self._runtime_cls_cache[key]
        found: Any = None
        mod_obj = self._load_runtime_module(mod_name)
        if mod_obj is not None:
            cand = getattr(mod_obj, key[1], None)
            if isinstance(cand, type):
                found = cand
            else:
                for sub_name in dir(mod_obj):
                    if sub_name.startswith("_"):
                        continue
                    try:
                        sub_obj = getattr(mod_obj, sub_name, None)
                    except Exception:
                        continue
                    if isinstance(sub_obj, type(mod_obj)) and hasattr(sub_obj, key[1]):
                        sub_cand = getattr(sub_obj, key[1], None)
                        if isinstance(sub_cand, type):
                            found = sub_cand
                            break
        if found is None:
            # Check submodule paths referenced by morphism templates (e.g. `from a.b import Cls`)
            for m in self.index.symbol_to_morphisms.get(key[1], ()):
                m_mod = str(get_attr(m, "module_name", None) or "").strip().lower()
                if m_mod != key[0]:
                    continue
                for dep in (get_attr(m, "dependencies", None) or ()):
                    dep_s = str(dep or "").strip()
                    if dep_s.startswith("from ") and " import " in dep_s:
                        sub_mod_path = dep_s[5:].split(" import ", 1)[0].strip()
                        try:
                            sub_mod_obj = importlib.import_module(sub_mod_path)
                            cand = getattr(sub_mod_obj, key[1], None)
                            if isinstance(cand, type):
                                found = cand
                                break
                        except Exception:
                            continue
                if found is not None:
                    break
        self._runtime_cls_cache[key] = found
        return found

    def _resolve_runtime_callable_params(
        self,
        mod_name: str,
        carrier_name: str,
        sym_name: str,
    ) -> Optional[Tuple[bool, Set[str]]]:
        key = (
            str(mod_name or "").strip().lower(),
            str(carrier_name or "").strip(),
            str(sym_name or "").strip(),
        )
        if not key[2]:
            return None
        if key in self._runtime_sig_cache:
            return self._runtime_sig_cache[key]
        target_fn: Any = None
        from_class_attr = False
        raw_attr: Any = None
        if key[1] and key[1].lower() not in TOP_CARRIERS:
            cls_obj = self._resolve_runtime_class(mod_name, key[1])
            if cls_obj is not None and hasattr(cls_obj, key[2]):
                raw_attr = inspect.getattr_static(cls_obj, key[2], None)
                target_fn = getattr(cls_obj, key[2], None)
                from_class_attr = True
        if target_fn is None and key[0]:
            mod_obj = self._load_runtime_module(mod_name)
            if mod_obj is not None and hasattr(mod_obj, key[2]):
                raw_attr = inspect.getattr_static(mod_obj, key[2], None)
                target_fn = getattr(mod_obj, key[2], None)
        if target_fn is None:
            self._runtime_sig_cache[key] = None
            return None
        # Unwrap non-function descriptors / callable accessor classes accessed on a class
        # (e.g., cached accessor descriptors exposing an accessor class whose __call__ accepts **kwargs).
        if from_class_attr and raw_attr is not None:
            is_std_callable_desc = (
                inspect.isfunction(raw_attr)
                or inspect.isbuiltin(raw_attr)
                or isinstance(raw_attr, (staticmethod, classmethod))
            )
            if not is_std_callable_desc and hasattr(raw_attr, "__get__"):
                acc_cls = getattr(raw_attr, "_accessor", None)
                if acc_cls is not None and callable(getattr(acc_cls, "__call__", None)):
                    acc_call = getattr(acc_cls, "__call__", None)
                    if acc_call not in (type.__call__, object.__call__):
                        target_fn = acc_call
                    else:
                        self._runtime_sig_cache[key] = None
                        return None
                elif inspect.isclass(target_fn):
                    cls_call = getattr(target_fn, "__call__", None)
                    if callable(cls_call) and cls_call not in (type.__call__, object.__call__):
                        target_fn = cls_call
                    else:
                        self._runtime_sig_cache[key] = None
                        return None
                elif not inspect.ismethoddescriptor(raw_attr):
                    self._runtime_sig_cache[key] = None
                    return None
        elif from_class_attr and inspect.isclass(target_fn):
            cls_call = getattr(target_fn, "__call__", None)
            if callable(cls_call) and cls_call not in (type.__call__, object.__call__):
                target_fn = cls_call
            else:
                self._runtime_sig_cache[key] = None
                return None
        if not callable(target_fn):
            self._runtime_sig_cache[key] = None
            return None
        try:
            sig = inspect.signature(target_fn)
        except (ValueError, TypeError):
            self._runtime_sig_cache[key] = None
            return None
        has_varkw = False
        valid_kws: Set[str] = set()
        for p_name, p_obj in sig.parameters.items():
            if p_obj.kind == inspect.Parameter.VAR_KEYWORD:
                has_varkw = True
                break
            if p_obj.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                if p_name not in ("self", "cls"):
                    valid_kws.add(p_name)
        res_pair = (has_varkw, valid_kws)
        self._runtime_sig_cache[key] = res_pair
        return res_pair

    def _sig_for_carrier(self, carrier: str, *, is_dynamic: bool = False) -> ObjectSignature:
        c_norm = _normalize_carrier_token(carrier)
        c_head = parse_carrier(c_norm).head
        if c_head.lower() in TOP_CARRIERS:
            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=is_dynamic)
        proto = self.index.dynamic_carrier_signatures.get(c_head)
        if proto is not None:
            return ObjectSignature(
                carrier=c_norm,
                typestate=proto.typestate,
                module=proto.module,
                properties=proto.properties,
                property_polymorphic=proto.property_polymorphic,
                is_dynamic=False,
            )
        return ObjectSignature(carrier=c_norm, property_polymorphic=True, is_dynamic=False)

    def _carriers_compatible(self, actual_sig: ObjectSignature, expected_car: str) -> bool:
        exp_norm = _normalize_carrier_token(expected_car)
        if exp_norm.lower() in TOP_CARRIERS:
            return True
        if parse_carrier(exp_norm).is_var:
            return True
        if actual_sig.is_dynamic or actual_sig.carrier.lower() in TOP_CARRIERS:
            return True
        if actual_sig.carrier.lower() in VOID_CARRIERS:
            return exp_norm.lower() in VOID_CARRIERS
        act_head = parse_carrier(actual_sig.carrier).head.lower()
        exp_head = parse_carrier(exp_norm).head.lower()
        if act_head == exp_head:
            return True
        exp_sig = self._sig_for_carrier(exp_norm)
        if self.lattice is not None:
            return bool(self.lattice.is_subtype(actual_sig.carrier, exp_sig.carrier))
        return actual_sig.carrier.lower() == exp_sig.carrier.lower()

    @staticmethod
    def _method_receiver_slot_for_symbol(morph: Any, sym_name: str) -> Any:
        """
        Return the `SlotSpec` whose placeholder directly serves as receiver (`{slot}.{sym_name}(`)
        in `morph.code_template`, or None when `morph` is not a direct method invocation on a slot.
        """
        tmpl = str(get_attr(morph, "code_template", None) or "").strip()
        raw_dom = get_attr(morph, "domain", {}) or {}
        if not tmpl or not isinstance(raw_dom, dict) or not sym_name:
            return None
        needle = f"}}.{sym_name}("
        pos = tmpl.find(needle)
        if pos == -1:
            return None
        lbrace = tmpl.rfind("{", 0, pos)
        if lbrace == -1:
            return None
        slot_name = tmpl[lbrace + 1 : pos].strip()
        if slot_name in raw_dom:
            return raw_dom[slot_name]
        return None

    def _find_tier1_coercion_ast(
        self,
        src_sig: ObjectSignature,
        dst_slot: Any,
        morph_mod: str,
    ) -> Optional[ast.expr]:
        if self.coercion_graph is None or src_sig.is_dynamic:
            return None
        dst_sig = ObjectSignature.from_slot(dst_slot, morph_mod)
        try:
            paths = self.coercion_graph.find_coercions(
                src_sig, dst_sig, max_hops=1, max_results=1, allow_lossy=False
            )
        except Exception:
            return None
        if not paths or not paths[0].edges or len(paths[0].edges) != 1:
            return None
        edge = paths[0].edges[0]
        tmpl = str(get_attr(edge.morphism, "code_template", None) or "").strip()
        if "=" not in tmpl or "\n" in tmpl:
            return None
        rhs = tmpl.split("=", 1)[1].strip()
        dom_ph = f"{{{edge.domain_slot}}}"
        if dom_ph not in rhs:
            return None
        return None if rhs.count("{") > 1 else ast.parse(rhs.replace(dom_ph, "__COERCE_ARG__"), mode="eval").body

    @staticmethod
    def _substitute_expr_placeholder(template_expr: ast.expr, arg_node: ast.expr) -> ast.expr:
        cloned = copy.deepcopy(template_expr)

        class _Subst(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id == "__COERCE_ARG__":
                    return copy.deepcopy(arg_node)
                return node

        res = _Subst().visit(cloned)
        ast.fix_missing_locations(res)
        return res  # type: ignore[return-value]

    def elaborate_and_verify(
        self,
        raw_code: str,
        *,
        initial_env: Optional[Dict[str, Any]] = None,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        allowed_modules: Optional[Set[str]] = None,
        is_function_body: bool = False,
        strip_pure_fixture_clobbers: bool = False,
        allow_external_open_world: bool = False,
    ) -> BidirectionalElaborationResult:
        code_src = extract_python_code_block(raw_code)
        if not code_src:
            return BidirectionalElaborationResult(
                ok=False,
                refusal_kind="SYNTAX_ERROR",
                diagnostics=["Empty candidate code output."],
            )

        # Wrap bare function body if prompt specified `function_name` and model omitted the def header
        if function_name and f"def {function_name}" not in code_src:
            header = _build_def_header(function_name, function_params, function_defaults)
            dedented = textwrap.dedent(code_src)
            body_lines = ["    " + ln if ln.strip() else "" for ln in dedented.splitlines()]
            wrapped_cand = f"{header}\n" + "\n".join(body_lines)
            try:
                ast.parse(wrapped_cand)
                code_src = wrapped_cand
            except SyntaxError:
                pass

        try:
            tree = ast.parse(code_src)
        except SyntaxError as exc:
            return BidirectionalElaborationResult(
                ok=False,
                refusal_kind="SYNTAX_ERROR",
                diagnostics=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            )

        allowed_l = {str(m).strip().lower() for m in allowed_modules} if allowed_modules is not None else None
        diagnostics: List[str] = []
        refusal_kinds: List[str] = []
        suggested: List[Any] = []
        imports_elaborated: List[str] = []
        holes_filled = 0
        coercions_inserted = 0

        def _add_diag(rkind: str, msg: str) -> None:
            refusal_kinds.append(rkind)
            diagnostics.append(msg)

        # Step 1: Security policy gate + Closed-universe import gate
        try:
            self.security_policy.validate_ast(tree)
        except SecurityViolationError as sec_exc:
            return BidirectionalElaborationResult(
                ok=False,
                refusal_kind="SECURITY_VIOLATION",
                diagnostics=[f"Security violation: {sec_exc}"],
            )

        alias_to_mod: Dict[str, str] = {}
        imported_binds: Set[str] = set()
        existing_imports_text: Set[str] = set()
        top_level_nodes: Set[ast.AST] = set(tree.body)
        used_open_world = False
        chained_call_nodes: Set[int] = {
            id(nd.value)
            for nd in ast.walk(tree)
            if isinstance(nd, ast.Attribute) and isinstance(nd.value, ast.Call)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    root = al.name.split(".", 1)[0].strip().lower()
                    if root not in self.index.allowed_import_roots:
                        if allow_external_open_world and allowed_l is None:
                            used_open_world = True
                            bind = (al.asname or root).strip()
                            imported_binds.add(bind)
                            alias_to_mod[bind] = "__external__"
                            if node in top_level_nodes:
                                existing_imports_text.add(ast.unparse(node).strip())
                            continue
                        _add_diag(
                            "UNAVAILABLE_DOMAIN",
                            f"Import '{al.name}' belongs to unloaded/unavailable module '{root}' (loaded: {sorted(self.index.loaded_modules)}).",
                        )
                        continue
                    if allowed_l is not None and root not in self.index.core_stdlib_modules:
                        mapped_mods = self.index.import_root_to_modules.get(root, set())
                        if mapped_mods and not (mapped_mods & allowed_l):
                            _add_diag(
                                "UNAVAILABLE_DOMAIN",
                                f"Import '{al.name}' violates module restriction (allowed: {sorted(allowed_l)}).",
                            )
                            continue
                    bind = (al.asname or root).strip()
                    imported_binds.add(bind)
                    mapped = self.index.alias_to_module.get(bind.lower()) or self.index.alias_to_module.get(root)
                    if mapped:
                        alias_to_mod[bind] = mapped
                    elif root in self.index.core_stdlib_modules:
                        alias_to_mod[bind] = ""
                    if node in top_level_nodes:
                        existing_imports_text.add(ast.unparse(node).strip())
            elif isinstance(node, ast.ImportFrom):
                mod_root = (node.module or "").split(".", 1)[0].strip().lower()
                if mod_root and mod_root not in self.index.allowed_import_roots:
                    if allow_external_open_world and allowed_l is None:
                        used_open_world = True
                        for al in node.names:
                            bind = (al.asname or al.name).strip()
                            imported_binds.add(bind)
                            alias_to_mod[bind] = "__external__"
                        if node in top_level_nodes:
                            existing_imports_text.add(ast.unparse(node).strip())
                        continue
                    _add_diag(
                        "UNAVAILABLE_DOMAIN",
                        f"From-import module '{node.module}' belongs to unloaded/unavailable module '{mod_root}'.",
                    )
                    continue
                if allowed_l is not None and mod_root and mod_root not in self.index.core_stdlib_modules:
                    mapped_mods = self.index.import_root_to_modules.get(mod_root, set())
                    if mapped_mods and not (mapped_mods & allowed_l):
                        _add_diag(
                            "UNAVAILABLE_DOMAIN",
                            f"From-import '{node.module}' violates module restriction (allowed: {sorted(allowed_l)}).",
                        )
                        continue
                for al in node.names:
                    bind = (al.asname or al.name).strip()
                    imported_binds.add(bind)
                    mapped = self.index.alias_to_module.get(mod_root)
                    if mapped:
                        alias_to_mod[bind] = mapped
                    elif mod_root in self.index.core_stdlib_modules:
                        alias_to_mod[bind] = ""
                if node in top_level_nodes:
                    existing_imports_text.add(ast.unparse(node).strip())

        if refusal_kinds and refusal_kinds[0] == "UNAVAILABLE_DOMAIN":
            return BidirectionalElaborationResult(
                ok=False,
                refusal_kind="UNAVAILABLE_DOMAIN",
                diagnostics=diagnostics,
            )

        # Build initial scope Gamma_0
        top_defs: Set[str] = set(imported_binds)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                top_defs.add(node.name)

        base_env: Dict[str, ObjectSignature] = {}
        for k, v in (initial_env or {}).items():
            k_s = str(k).strip()
            if not k_s:
                continue
            if isinstance(v, ObjectSignature):
                if v.carrier.lower() in TOP_CARRIERS or v.is_type_var:
                    base_env[k_s] = ObjectSignature(carrier="any", property_polymorphic=True, is_type_var=False, is_dynamic=True)
                else:
                    base_env[k_s] = v
            else:
                v_s = str(v or "any").strip()
                base_env[k_s] = self._sig_for_carrier(v_s, is_dynamic=(v_s.lower() == "any"))
        for fp in function_params:
            fp_s = str(fp).strip()
            if not fp_s or fp_s in base_env:
                continue
            if function_defaults and fp_s in function_defaults and function_defaults[fp_s] is not None:
                dv = function_defaults[fp_s]
                dc = type(dv).__name__
                base_env[fp_s] = self._sig_for_carrier(dc, is_dynamic=False)
            else:
                base_env[fp_s] = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)

        # Step 2: Typed Hole Splicing `strata_hole("intent", *args)` -> Judgment 1
        extra_hole_imports: List[str] = []
        if self.hole_solver_fn is not None:
            def _splice_holes_in_stmts(stmts: List[ast.stmt], cur_env: Dict[str, ObjectSignature]) -> List[ast.stmt]:
                nonlocal holes_filled
                out_stmts: List[ast.stmt] = []
                for st in stmts:
                    hole_call: Optional[ast.Call] = None
                    hole_out_var: Optional[str] = None
                    if (
                        isinstance(st, ast.Assign)
                        and len(st.targets) == 1
                        and isinstance(st.targets[0], ast.Name)
                        and isinstance(st.value, ast.Call)
                        and isinstance(st.value.func, ast.Name)
                        and st.value.func.id == "strata_hole"
                    ):
                        hole_call = st.value
                        hole_out_var = st.targets[0].id
                    elif (
                        isinstance(st, ast.Expr)
                        and isinstance(st.value, ast.Call)
                        and isinstance(st.value.func, ast.Name)
                        and st.value.func.id == "strata_hole"
                    ):
                        hole_call = st.value
                        hole_out_var = None

                    if hole_call is not None:
                        if not hole_call.args or not (
                            isinstance(hole_call.args[0], ast.Constant)
                            and isinstance(hole_call.args[0].value, str)
                        ):
                            _add_diag("TYPED_HOLE_ERROR", "strata_hole(...) first argument must be a string intent.")
                            out_stmts.append(st)
                            continue
                        intent_s = hole_call.args[0].value
                        arg_names = [
                            a.id for a in hole_call.args[1:] if isinstance(a, ast.Name)
                        ]
                        hole_res = self.hole_solver_fn(
                            intent=intent_s,
                            inputs=arg_names,
                            output_var=hole_out_var,
                            initial_env=dict(cur_env),
                            allowed_modules=allowed_l,
                        )
                        if not hole_res or not hole_res.get("ok"):
                            err_r = (hole_res or {}).get("error") or f"Failed solving typed hole {intent_s!r}"
                            rk_h = (hole_res or {}).get("refusal_kind") or "OUT_OF_UNIVERSE"
                            _add_diag(rk_h, f"Typed hole {intent_s!r} failed: {err_r}")
                            out_stmts.append(st)
                            continue
                        spliced_code = str(hole_res.get("code") or "").strip()
                        try:
                            h_tree = ast.parse(spliced_code)
                        except SyntaxError as h_se:
                            _add_diag("TYPED_HOLE_ERROR", f"Hole lowered invalid Python: {h_se}")
                            out_stmts.append(st)
                            continue
                        for hn in h_tree.body:
                            if isinstance(hn, (ast.Import, ast.ImportFrom)):
                                imp_s = ast.unparse(hn).strip()
                                if imp_s not in existing_imports_text and imp_s not in extra_hole_imports:
                                    extra_hole_imports.append(imp_s)
                            else:
                                out_stmts.append(hn)
                        out_sig_h = hole_res.get("codomain_sig")
                        if hole_out_var and isinstance(out_sig_h, ObjectSignature):
                            cur_env[hole_out_var] = out_sig_h
                        elif hole_out_var:
                            cur_env[hole_out_var] = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                        holes_filled += 1
                        continue

                    if isinstance(st, ast.FunctionDef):
                        fn_env = dict(cur_env)
                        for arg in list(st.args.posonlyargs) + list(st.args.args) + list(st.args.kwonlyargs):
                            if arg.arg not in fn_env:
                                fn_env[arg.arg] = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                        st.body = _splice_holes_in_stmts(st.body, fn_env)
                    elif isinstance(st, ast.If):
                        st.body = _splice_holes_in_stmts(st.body, dict(cur_env))
                        if st.orelse:
                            st.orelse = _splice_holes_in_stmts(st.orelse, dict(cur_env))
                    elif isinstance(st, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                        st.body = _splice_holes_in_stmts(st.body, dict(cur_env))
                        if getattr(st, "orelse", None):
                            st.orelse = _splice_holes_in_stmts(st.orelse, dict(cur_env))
                    elif isinstance(st, ast.Try):
                        st.body = _splice_holes_in_stmts(st.body, dict(cur_env))
                        for h in st.handlers:
                            h.body = _splice_holes_in_stmts(h.body, dict(cur_env))
                        if st.orelse:
                            st.orelse = _splice_holes_in_stmts(st.orelse, dict(cur_env))
                        if st.finalbody:
                            st.finalbody = _splice_holes_in_stmts(st.finalbody, dict(cur_env))
                    out_stmts.append(st)
                return out_stmts

            tree.body = _splice_holes_in_stmts(tree.body, dict(base_env))

        # Step 3: Elaborate missing canonical imports for free loaded-universe aliases/symbols
        needed_imports: List[str] = list(extra_hole_imports)
        defined_before_scan: Set[str] = set(base_env.keys()) | top_defs | self.backend.safe_builtins
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load):
                nm = nd.id
                if nm in defined_before_scan or nm in imported_binds:
                    continue
                if nm in self.index.alias_to_import_stmt:
                    mod_of = self.index.alias_to_module.get(nm.lower())
                    if allowed_l is not None and mod_of and mod_of not in allowed_l:
                        continue
                    imp_st = self.index.alias_to_import_stmt[nm]
                    if imp_st not in existing_imports_text and imp_st not in needed_imports:
                        needed_imports.append(imp_st)
                        imported_binds.add(nm)
                        if mod_of:
                            alias_to_mod[nm] = mod_of
                elif nm in self.index.symbol_to_import_stmt:
                    mod_of = self.index.alias_to_module.get(nm.lower())
                    if allowed_l is not None and mod_of and mod_of not in allowed_l:
                        continue
                    imp_st = self.index.symbol_to_import_stmt[nm]
                    if imp_st not in existing_imports_text and imp_st not in needed_imports:
                        needed_imports.append(imp_st)
                        imported_binds.add(nm)
                        if mod_of:
                            alias_to_mod[nm] = mod_of

        if needed_imports:
            parsed_imps: List[ast.stmt] = []
            for imp_line in needed_imports:
                try:
                    imp_nodes = ast.parse(imp_line).body
                    for imp_nd in imp_nodes:
                        if isinstance(imp_nd, ast.Import):
                            for al in imp_nd.names:
                                root = al.name.split(".", 1)[0].strip().lower()
                                bind = (al.asname or root).strip()
                                imported_binds.add(bind)
                                mapped = self.index.alias_to_module.get(bind.lower()) or self.index.alias_to_module.get(root)
                                if mapped:
                                    alias_to_mod[bind] = mapped
                        elif isinstance(imp_nd, ast.ImportFrom) and imp_nd.module:
                            mod_root = imp_nd.module.split(".", 1)[0].strip().lower()
                            for al in imp_nd.names:
                                bind = (al.asname or al.name).strip()
                                imported_binds.add(bind)
                                mapped = self.index.alias_to_module.get(mod_root)
                                if mapped:
                                    alias_to_mod[bind] = mapped
                    parsed_imps.extend(imp_nodes)
                    imports_elaborated.append(imp_line)
                except SyntaxError:
                    pass
            if parsed_imps:
                tree.body = parsed_imps + tree.body

        # Step 4: Bidirectional Five-Axis AST Typechecking & Tier-1 Coercion Elaboration
        void_vars: Set[str] = set()
        local_funcs: Set[str] = {nd.name for nd in tree.body if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))}
        env_top: Dict[str, ObjectSignature] = dict(base_env)
        var_origin_callee: Dict[str, str] = {}

        def _bind_target_names(target: ast.AST, rhs_sig: ObjectSignature, cur_env: Dict[str, ObjectSignature], rhs_multi: Sequence[ObjectSignature] = ()) -> None:
            if isinstance(target, ast.Name):
                cur_env[target.id] = rhs_sig
                if rhs_sig.carrier.lower() in VOID_CARRIERS:
                    void_vars.add(target.id)
                else:
                    void_vars.discard(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for idx, el in enumerate(target.elts):
                    el_sig = rhs_multi[idx] if idx < len(rhs_multi) else ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                    _bind_target_names(el, el_sig, cur_env)
            elif isinstance(target, ast.Subscript):
                # In-place item mutation such as df['col'] = vals keeps base variable type intact
                _check_expr(target.value, cur_env)
                _check_expr(target.slice, cur_env)
            elif isinstance(target, ast.Attribute):
                _check_expr(target.value, cur_env)

        def _extract_const_val(node: ast.AST) -> Tuple[bool, Any]:
            try:
                return True, ast.literal_eval(node)
            except Exception:
                return False, None

        def _check_call(call_node: ast.Call, cur_env: Dict[str, ObjectSignature]) -> Tuple[ObjectSignature, List[ObjectSignature]]:
            nonlocal used_open_world
            arg_sigs: List[ObjectSignature] = []
            for idx, arg in enumerate(call_node.args):
                if isinstance(arg, ast.Starred):
                    _check_expr(arg.value, cur_env)
                    arg_sigs.append(ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True))
                else:
                    a_sig = _check_expr(arg, cur_env)
                    if isinstance(arg, ast.Name) and arg.id in void_vars:
                        _add_diag("VOID_VALUE_USE", f"Line {call_node.lineno}: Variable '{arg.id}' holds Unit/None from a void command and cannot be passed as data.")
                    arg_sigs.append(a_sig)
            kw_sigs: Dict[str, ObjectSignature] = {}
            for kw in call_node.keywords:
                ksig = _check_expr(kw.value, cur_env)
                if isinstance(kw.value, ast.Name) and kw.value.id in void_vars:
                    _add_diag("VOID_VALUE_USE", f"Line {call_node.lineno}: Variable '{kw.value.id}' holds Unit/None from a void command and cannot be passed as keyword argument '{kw.arg}'.")
                if kw.arg:
                    kw_sigs[kw.arg] = ksig

            fn_node = call_node.func
            if isinstance(fn_node, ast.Name):
                callee = fn_node.id
                if callee in self.backend.forbidden_builtins:
                    _add_diag("SECURITY_VIOLATION", f"Line {call_node.lineno}: Forbidden built-in '{callee}' is not permitted.")
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                if callee == "strata_hole":
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                if callee in self.backend.safe_builtins or callee in local_funcs:
                    ret_car = self.backend.builtin_return_carriers.get(callee)
                    if ret_car == "void":
                        return ObjectSignature(carrier="void", property_polymorphic=True), []
                    if ret_car:
                        return self._sig_for_carrier(ret_car), []
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

                if callee not in self.index.symbol_to_morphisms and callee not in imported_binds:
                    if allow_external_open_world and allowed_l is None:
                        used_open_world = True
                        return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    if self.retriever is not None:
                        suggested.extend(self.retriever.suggest_for_symbol(callee, top_k=3, allowed_modules=allowed_l))
                    _add_diag("OUT_OF_UNIVERSE_SYMBOL", f"Line {call_node.lineno}: Unknown or out-of-universe callable '{callee}'.")
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                cands = self.index.symbol_to_morphisms.get(callee, [])
                return _check_call_against_morphisms(call_node, callee, None, cands, arg_sigs, kw_sigs, cur_env)

            if isinstance(fn_node, ast.Attribute):
                recv_node = fn_node.value
                method_name = fn_node.attr
                dotted = _dotted_name(recv_node)
                root_alias = dotted[0] if dotted else None

                # Chained subscript/slice/call receivers or variables
                recv_sig: Optional[ObjectSignature] = None
                is_module_root = bool(root_alias and root_alias in alias_to_mod)
                if not is_module_root:
                    recv_sig = _check_expr(recv_node, cur_env)
                    if isinstance(recv_node, ast.Name) and recv_node.id in void_vars:
                        _add_diag("VOID_VALUE_USE", f"Line {call_node.lineno}: Cannot invoke '.{method_name}()' on void/None variable '{recv_node.id}'.")

                if is_module_root and alias_to_mod.get(root_alias or "") in ("", "__external__"):
                    # Core stdlib or allowed open-world external module method
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                if is_module_root and (root_alias or "").lower() in self.index.core_stdlib_modules:
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

                if (
                    method_name in self.backend.core_value_methods
                    and not is_module_root
                    and recv_sig is not None
                    and (
                        recv_sig.is_dynamic
                        or recv_sig.carrier.lower()
                        in (
                            "list",
                            "dict",
                            "str",
                            "set",
                            "tuple",
                            "int",
                            "float",
                            "bool",
                            "complex",
                            "bytes",
                            "any",
                            "object",
                        )
                    )
                ):
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

                cands = self.index.symbol_to_morphisms.get(method_name, [])
                if is_module_root and root_alias in alias_to_mod:
                    mod_target = alias_to_mod[root_alias]
                    mod_cands = [m for m in cands if str(get_attr(m, "module_name", None) or "").strip().lower() == mod_target]
                    cands = mod_cands

                if not cands:
                    if (
                        allow_external_open_world
                        and allowed_l is None
                        and not is_module_root
                        and recv_sig is not None
                        and recv_sig.is_dynamic
                    ):
                        used_open_world = True
                        return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    q_label = ".".join(dotted + [method_name]) if dotted else f".{method_name}"
                    if self.retriever is not None:
                        suggested.extend(self.retriever.suggest_for_symbol(q_label, top_k=3, allowed_modules=allowed_l))
                    _add_diag("OUT_OF_UNIVERSE_SYMBOL", f"Line {call_node.lineno}: Unknown or out-of-universe API call '{q_label}'.")
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

                return _check_call_against_morphisms(call_node, method_name, recv_sig, cands, arg_sigs, kw_sigs, cur_env)

            _check_expr(fn_node, cur_env)
            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

        def _check_call_against_morphisms(
            call_node: ast.Call,
            sym_name: str,
            recv_sig: Optional[ObjectSignature],
            cands: List[Any],
            arg_sigs: List[ObjectSignature],
            kw_sigs: Dict[str, ObjectSignature],
            cur_env: Dict[str, ObjectSignature],
        ) -> Tuple[ObjectSignature, List[ObjectSignature]]:
            nonlocal coercions_inserted
            if not cands:
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

            # Filter candidates by allowed_modules if restricted
            if allowed_l is not None:
                cands_f = [
                    m for m in cands
                    if str(get_attr(m, "module_name", None) or "").strip().lower() in allowed_l
                ]
                if cands_f:
                    cands = cands_f

            # Filter candidates matching receiver invocation shape:
            # When called as `{obj}.{sym_name}(...)` (non-module receiver), prefer morphisms that actually
            # bind `{slot}.{sym_name}(` rather than unrelated `mod.{sym_name}(...)` functions.
            if recv_sig is not None:
                inst_cands = [m for m in cands if self._method_receiver_slot_for_symbol(m, sym_name) is not None]
                if inst_cands:
                    cands = inst_cands
                else:
                    # Constructor-chained method calls on an existing receiver variable (e.g. model.fit(...))
                    if (
                        isinstance(call_node.func, ast.Attribute)
                        and isinstance(call_node.func.value, ast.Name)
                        and call_node.func.value.id in cur_env
                    ):
                        recv_var = call_node.func.value.id
                        orig_callee = var_origin_callee.get(recv_var, "")
                        orig_cands: List[Any] = []
                        if orig_callee:
                            orig_ids = {id(m) for m in self.index.symbol_to_morphisms.get(orig_callee, ())}
                            orig_cands = [m for m in cands if id(m) in orig_ids]
                        elif not recv_sig.is_dynamic and recv_sig.carrier.lower() not in TOP_CARRIERS:
                            ctor_needle = f"{recv_sig.carrier}("
                            orig_cands = [
                                m for m in cands
                                if ctor_needle in str(get_attr(m, "code_template", None) or "")
                            ]
                        search_cands = (
                            orig_cands
                            if orig_cands
                            else (
                                cands
                                if (not recv_sig.is_dynamic and recv_sig.carrier.lower() not in TOP_CARRIERS)
                                else []
                            )
                        )
                        cand_sigs_fit: List[ObjectSignature] = []
                        for cm_ch in search_cands:
                            mod_ch = str(get_attr(cm_ch, "module_name", None) or "").strip().lower()
                            raw_cod_ch = get_attr(cm_ch, "codomain", {}) or {}
                            if not isinstance(raw_cod_ch, dict):
                                continue
                            for cv_ch in raw_cod_ch.values():
                                c_car_ch = _normalize_carrier_token(get_attr(cv_ch, "carrier", None) or "")
                                c_ts_ch = str(get_attr(cv_ch, "typestate", None) or "any").strip()
                                if not c_car_ch or c_car_ch.lower() in TOP_CARRIERS or c_ts_ch.lower() in TOP_STATES:
                                    continue
                                c_sig_ch = self._sig_for_carrier(c_car_ch)
                                if orig_cands or self._carriers_compatible(recv_sig, c_car_ch) or self._carriers_compatible(c_sig_ch, recv_sig.carrier):
                                    full_ts_ch = c_ts_ch.lower() if ("::" in c_ts_ch or not mod_ch) else f"{mod_ch}::{c_ts_ch.lower()}"
                                    base_ch = recv_sig if (not recv_sig.is_dynamic and recv_sig.carrier.lower() not in TOP_CARRIERS) else c_sig_ch
                                    cand_sigs_fit.append(
                                        replace(base_ch, typestate=full_ts_ch, module=(mod_ch or recv_sig.module))
                                    )
                        if cand_sigs_fit:
                            joined_ch = cand_sigs_fit[0]
                            for extra_ch in cand_sigs_fit[1:]:
                                if self.lattice is not None:
                                    joined_ch = join_object_signatures(joined_ch, extra_ch, self.lattice)
                                elif joined_ch.typestate != extra_ch.typestate:
                                    joined_ch = recv_sig
                                    break
                            if joined_ch.typestate.lower() not in TOP_STATES and (
                                orig_cands or joined_ch.typestate != recv_sig.typestate
                            ):
                                cur_env[recv_var] = joined_ch
                                return joined_ch, []
                    # Invoked on a data object via overloaded method without explicit slot receiver template (e.g. df.plot())
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
            else:
                non_inst_cands = [m for m in cands if self._method_receiver_slot_for_symbol(m, sym_name) is None]
                if non_inst_cands:
                    cands = non_inst_cands

            # Check concrete receiver carrier compatibility only on morphisms invoking `{slot}.{sym_name}(`
            if recv_sig is not None and not recv_sig.is_dynamic and recv_sig.carrier.lower() not in TOP_CARRIERS:
                recv_slots_by_m = [(m, self._method_receiver_slot_for_symbol(m, sym_name)) for m in cands]
                if any(sl is not None for _, sl in recv_slots_by_m):
                    compat_cands: List[Any] = []
                    for m, r_slot in recv_slots_by_m:
                        if r_slot is None:
                            compat_cands.append(m)
                            continue
                        p_car = str(get_attr(r_slot, "carrier", None) or "any").strip()
                        if self._carriers_compatible(recv_sig, p_car):
                            compat_cands.append(m)
                    if not compat_cands:
                        el_done = False
                        if isinstance(call_node.func, ast.Attribute):
                            for m, r_slot in recv_slots_by_m:
                                if r_slot is None:
                                    continue
                                mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
                                c_ast = self._find_tier1_coercion_ast(recv_sig, r_slot, mod_m)
                                if c_ast is not None:
                                    call_node.func.value = self._substitute_expr_placeholder(c_ast, call_node.func.value)
                                    coercions_inserted += 1
                                    compat_cands = [m]
                                    el_done = True
                                    break
                        if not el_done:
                            exp_cars = sorted({
                                str(get_attr(r_slot, "carrier", None) or "any")
                                for _, r_slot in recv_slots_by_m if r_slot is not None
                            })
                            if exp_cars:
                                suggested.extend(
                                    self.index.suggest_for_carrier(
                                        recv_sig.carrier,
                                        lattice=self.lattice,
                                        allowed_modules=allowed_l,
                                        top_k=4,
                                    )
                                )
                                _add_diag(
                                    "TYPE_MISMATCH",
                                    f"Line {call_node.lineno}: Method '{sym_name}' expects receiver carrier {exp_cars}, got '{recv_sig.carrier}'.",
                                )
                    if compat_cands:
                        cands = compat_cands

            # Check concrete receiver typestate compatibility on surviving candidates
            if recv_sig is not None and not recv_sig.is_dynamic and hasattr(self.lattice, "is_state_compatible"):
                recv_ts = str(recv_sig.typestate or "any").strip().lower()
                if recv_ts and recv_ts != "any" and not recv_ts.endswith("::any"):
                    recv_slots_ts = [(m, self._method_receiver_slot_for_symbol(m, sym_name)) for m in cands]
                    ts_compat_cands: List[Any] = []
                    has_typed_ts_slot = False
                    for m, r_slot in recv_slots_ts:
                        if r_slot is None:
                            ts_compat_cands.append(m)
                            continue
                        mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
                        r_ts = str(get_attr(r_slot, "typestate", None) or "any").strip()
                        r_acc = get_attr(r_slot, "accepted_states", None) or ()
                        has_typed_ts_slot = True
                        if self.lattice.is_state_compatible(
                            recv_sig.typestate,
                            r_ts,
                            r_acc,
                            prod_module=recv_sig.module,
                            cons_module=mod_m,
                        ):
                            ts_compat_cands.append(m)
                    if has_typed_ts_slot and not ts_compat_cands:
                        el_ts_done = False
                        if isinstance(call_node.func, ast.Attribute):
                            for m, r_slot in recv_slots_ts:
                                if r_slot is None:
                                    continue
                                mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
                                c_ast = self._find_tier1_coercion_ast(recv_sig, r_slot, mod_m)
                                if c_ast is not None:
                                    call_node.func.value = self._substitute_expr_placeholder(c_ast, call_node.func.value)
                                    coercions_inserted += 1
                                    ts_compat_cands = [m]
                                    el_ts_done = True
                                    break
                        if not el_ts_done:
                            _add_diag(
                                "TYPESTATE_MISMATCH",
                                f"Line {call_node.lineno}: Method '{sym_name}' incompatible with receiver typestate '{recv_sig.typestate}'.",
                            )
                    if ts_compat_cands:
                        cands = ts_compat_cands

            # Narrow overloaded candidates using call-site keywords, positional arity, and carriers
            def _non_recv_dom_items(morph_obj: Any) -> List[Tuple[str, Any]]:
                m_dom = get_attr(morph_obj, "domain", {}) or {}
                if not isinstance(m_dom, dict):
                    return []
                prim_d = get_attr(morph_obj, "primary_domain_slot", None)
                has_rec_tmpl = recv_sig is not None and self._method_receiver_slot_for_symbol(morph_obj, sym_name) is not None
                return [
                    (str(sk), sv)
                    for sk, sv in m_dom.items()
                    if not (has_rec_tmpl and str(sk) == str(prim_d))
                ]

            if len(cands) > 1:
                all_kw_names = {kw.arg for kw in call_node.keywords if kw.arg}
                non_none_kw = {
                    k for k in all_kw_names
                    if k in kw_sigs and kw_sigs[k].carrier.lower() != "none"
                }
                explicit_none_kw = {
                    k for k in all_kw_names
                    if k in kw_sigs and kw_sigs[k].carrier.lower() == "none"
                }
                n_pos_args = len(call_node.args)
                narrowed = list(cands)
                if non_none_kw:
                    kw_sub = [
                        m for m in narrowed
                        if isinstance(get_attr(m, "domain", {}), dict)
                        and non_none_kw.issubset(set(get_attr(m, "domain", {}).keys()))
                    ]
                    if kw_sub:
                        narrowed = kw_sub
                if len(narrowed) > 1:
                    scored_cands: List[Tuple[Tuple[int, int, int, int, int], Any]] = []
                    for m in narrowed:
                        nd_items = _non_recv_dom_items(m)
                        nd_keys = {sk for sk, _ in nd_items}
                        pos_matched = {nd_items[i][0] for i in range(min(n_pos_args, len(nd_items)))}
                        req_keys = {
                            sk for sk, sv in nd_items
                            if bool(get_attr(sv, "required", True)) and get_attr(sv, "default_value", None) is None
                        }
                        unmatched_req = len(req_keys - pos_matched - non_none_kw)
                        arity_deficit = 1 if len(nd_items) < n_pos_args else 0
                        pos_mismatch_cnt = 0
                        for i_p in range(min(n_pos_args, len(nd_items))):
                            if i_p < len(arg_sigs):
                                a_s = arg_sigs[i_p]
                                sv_p = nd_items[i_p][1]
                                p_c = str(get_attr(sv_p, "carrier", None) or "any").strip()
                                if not a_s.is_dynamic and a_s.carrier.lower() not in TOP_CARRIERS:
                                    if not self._carriers_compatible(a_s, p_c):
                                        pos_mismatch_cnt += 1
                        explicit_none_ov = len(explicit_none_kw & nd_keys)
                        extra_unmatched = len(nd_keys - pos_matched - (non_none_kw & nd_keys))
                        scored_cands.append(
                            ((unmatched_req, arity_deficit, pos_mismatch_cnt, explicit_none_ov, extra_unmatched), m)
                        )
                    best_rank = min(sc for sc, _ in scored_cands)
                    narrowed = [m for sc, m in scored_cands if sc == best_rank]
                if narrowed:
                    cands = narrowed

            # Check positional data args compatibility + Tier-1 coercion + constant enums/refinements
            def _enum_matches(val: Any, enum_seq: Iterable[Any]) -> bool:
                ok_e, _ = validate_enum_slot_value(val, list(enum_seq or ()))
                return ok_e

            def _check_slot_unit(sv_obj: Any, val_obj: Any, slot_label: str) -> None:
                slot_unit = get_attr(sv_obj, "unit", None)
                if slot_unit and self.unit_algebra is not None and isinstance(val_obj, str):
                    ok_u, _conv, u_err = self.unit_algebra.coerce_value(val_obj, slot_unit)
                    if not ok_u:
                        _add_diag(
                            "UNIT_MISMATCH",
                            f"Line {call_node.lineno}: Unit mismatch for '{sym_name}.{slot_label}': {u_err}",
                        )

            def _cand_non_recv_slots(cm_obj: Any) -> List[Tuple[str, Any]]:
                cm_dom = get_attr(cm_obj, "domain", {}) or {}
                if not isinstance(cm_dom, dict):
                    return []
                cm_prim = get_attr(cm_obj, "primary_domain_slot", None)
                recv_slot_obj = (
                    self._method_receiver_slot_for_symbol(cm_obj, sym_name)
                    if recv_sig is not None
                    else None
                )
                return [
                    (str(sk_c), sv_c)
                    for sk_c, sv_c in cm_dom.items()
                    if not (
                        (recv_slot_obj is not None and sv_c is recv_slot_obj)
                        or (recv_sig is not None and cm_prim is not None and str(sk_c) == str(cm_prim))
                    )
                ]

            primary_mod_m = str(get_attr(cands[0], "module_name", None) or "").strip().lower()
            # 1. Positional argument checks across ALL candidate overloads
            for a_idx, a_node in enumerate(call_node.args):
                pos_entries: List[Tuple[Any, str, Any, str]] = []
                for cm in cands:
                    slots_c = _cand_non_recv_slots(cm)
                    if a_idx < len(slots_c):
                        sk_c, sv_c = slots_c[a_idx]
                        pos_entries.append((cm, sk_c, sv_c, str(get_attr(cm, "module_name", None) or "").strip().lower()))
                if not pos_entries:
                    break
                data_entries = [e for e in pos_entries if derive_value_class(e[2]) == "data"]
                if (
                    len(data_entries) == len(pos_entries)
                    and a_idx < len(arg_sigs)
                    and not arg_sigs[a_idx].is_dynamic
                    and arg_sigs[a_idx].carrier.lower() not in TOP_CARRIERS
                ):
                    a_sig = arg_sigs[a_idx]
                    if all(
                        not self._carriers_compatible(a_sig, str(get_attr(sv_e, "carrier", "any") or "any").strip())
                        for _cm_e, _sk_e, sv_e, _mm_e in data_entries
                    ):
                        coerced_ok = False
                        for _cm_e, _sk_e, sv_e, mm_e in data_entries:
                            c_ast = self._find_tier1_coercion_ast(a_sig, sv_e, mm_e)
                            if c_ast is not None:
                                call_node.args[a_idx] = self._substitute_expr_placeholder(c_ast, a_node)
                                coercions_inserted += 1
                                coerced_ok = True
                                break
                        if not coerced_ok:
                            exp_cars = sorted({
                                str(get_attr(sv_e, "carrier", "any") or "any").strip()
                                for _cm_e, _sk_e, sv_e, _mm_e in data_entries
                            })
                            _add_diag(
                                "TYPE_MISMATCH",
                                f"Line {call_node.lineno}: Positional argument {a_idx} to '{sym_name}' has incompatible carrier '{a_sig.carrier}', expected {exp_cars}.",
                            )
                ok_c, c_val = _extract_const_val(a_node)
                if ok_c and c_val is not None:
                    enum_entries = [
                        e for e in pos_entries
                        if derive_value_class(e[2]) == "enum" and bool(get_attr(e[2], "enum_values", None))
                    ]
                    if enum_entries and len(enum_entries) == len(pos_entries) and all(
                        not _enum_matches(c_val, get_attr(e[2], "enum_values", None) or ())
                        for e in enum_entries
                    ):
                        _add_diag("INVALID_ENUM_VALUE", f"Line {call_node.lineno}: Invalid enum value {c_val!r} for '{sym_name}.{pos_entries[0][1]}'.")
                    inv_entries = [e for e in pos_entries if bool(get_attr(e[2], "invariants", ()) or ())]
                    if inv_entries and len(inv_entries) == len(pos_entries):
                        inv_fails: List[Tuple[str, Optional[str]]] = []
                        for _cm_e, sk_e, sv_e, _mm_e in inv_entries:
                            invs_e = get_attr(sv_e, "invariants", ()) or ()
                            evals_e = get_attr(sv_e, "enum_values", None) or None
                            st_ref, msg_ref = RefinementAlgebra.from_invariants(invs_e).evaluate_literal(
                                c_val, enum_values=evals_e
                            )
                            if st_ref != REFINEMENT_SAT:
                                inv_fails.append((sk_e, msg_ref))
                        if len(inv_fails) == len(inv_entries):
                            _add_diag(
                                "REFINEMENT_VIOLATION",
                                f"Line {call_node.lineno}: Value {c_val!r} violates '{sym_name}.{inv_fails[0][0]}' invariant: {inv_fails[0][1]}",
                            )
                    if len(cands) == 1 and len(pos_entries) == 1:
                        _check_slot_unit(pos_entries[0][2], c_val, pos_entries[0][1])

            # 2. Keyword argument checks across ALL candidate overloads + live runtime kwarg validation
            for kw in call_node.keywords:
                if not kw.arg:
                    continue
                kw_entries: List[Tuple[Any, Any, str]] = []
                for cm in cands:
                    cm_dom = get_attr(cm, "domain", {}) or {}
                    if isinstance(cm_dom, dict) and kw.arg in cm_dom:
                        kw_entries.append((cm, cm_dom[kw.arg], str(get_attr(cm, "module_name", None) or "").strip().lower()))
                if not kw_entries:
                    cand_accepts_varkw = any(
                        bool(get_attr(cm, "accepts_kwargs", False))
                        or "**" in str(get_attr(cm, "code_template", None) or "")
                        for cm in cands
                    )
                    if cand_accepts_varkw:
                        continue
                    recv_car_kw = (
                        recv_sig.carrier
                        if (recv_sig is not None and not recv_sig.is_dynamic and recv_sig.carrier.lower() not in TOP_CARRIERS)
                        else ""
                    )
                    rt_params = self._resolve_runtime_callable_params(primary_mod_m, recv_car_kw, sym_name)
                    if rt_params is not None:
                        has_varkw, valid_kws = rt_params
                        if not has_varkw and kw.arg not in valid_kws:
                            owner_lbl = recv_car_kw or primary_mod_m
                            _add_diag(
                                "INVALID_KWARG",
                                f"Line {call_node.lineno}: Unexpected keyword argument '{kw.arg}' for '{sym_name}' on '{owner_lbl}'.",
                            )
                    continue
                data_kw_entries = [e for e in kw_entries if derive_value_class(e[1]) == "data"]
                if (
                    len(data_kw_entries) == len(kw_entries)
                    and kw.arg in kw_sigs
                    and not kw_sigs[kw.arg].is_dynamic
                    and kw_sigs[kw.arg].carrier.lower() not in TOP_CARRIERS
                ):
                    ks = kw_sigs[kw.arg]
                    if all(
                        not self._carriers_compatible(ks, str(get_attr(sv_e, "carrier", "any") or "any").strip())
                        for _cm_e, sv_e, _mm_e in data_kw_entries
                    ):
                        coerced_ok = False
                        for _cm_e, sv_e, mm_e in data_kw_entries:
                            c_ast = self._find_tier1_coercion_ast(ks, sv_e, mm_e)
                            if c_ast is not None:
                                kw.value = self._substitute_expr_placeholder(c_ast, kw.value)
                                coercions_inserted += 1
                                coerced_ok = True
                                break
                        if not coerced_ok:
                            exp_cars = sorted({
                                str(get_attr(sv_e, "carrier", "any") or "any").strip()
                                for _cm_e, sv_e, _mm_e in data_kw_entries
                            })
                            _add_diag(
                                "TYPE_MISMATCH",
                                f"Line {call_node.lineno}: Keyword argument '{kw.arg}' to '{sym_name}' has incompatible carrier '{ks.carrier}', expected {exp_cars}.",
                            )
                ok_c, c_val = _extract_const_val(kw.value)
                if ok_c and c_val is not None:
                    enum_kw_entries = [
                        e for e in kw_entries
                        if derive_value_class(e[1]) == "enum" and bool(get_attr(e[1], "enum_values", None))
                    ]
                    if enum_kw_entries and len(enum_kw_entries) == len(kw_entries) and all(
                        not _enum_matches(c_val, get_attr(e[1], "enum_values", None) or ())
                        for e in enum_kw_entries
                    ):
                        _add_diag("INVALID_ENUM_VALUE", f"Line {call_node.lineno}: Invalid enum value {c_val!r} for '{sym_name}.{kw.arg}'.")
                    inv_kw_entries = [e for e in kw_entries if bool(get_attr(e[1], "invariants", ()) or ())]
                    if inv_kw_entries and len(inv_kw_entries) == len(kw_entries):
                        kw_inv_fails: List[Optional[str]] = []
                        for _cm_e, sv_e, _mm_e in inv_kw_entries:
                            invs_e = get_attr(sv_e, "invariants", ()) or ()
                            evals_e = get_attr(sv_e, "enum_values", None) or None
                            st_ref, msg_ref = RefinementAlgebra.from_invariants(invs_e).evaluate_literal(
                                c_val, enum_values=evals_e
                            )
                            if st_ref != REFINEMENT_SAT:
                                kw_inv_fails.append(msg_ref)
                        if len(kw_inv_fails) == len(inv_kw_entries):
                            _add_diag(
                                "REFINEMENT_VIOLATION",
                                f"Line {call_node.lineno}: Keyword argument '{kw.arg}'={c_val!r} violates '{sym_name}.{kw.arg}' invariant: {kw_inv_fails[0]}",
                            )
                    if len(cands) == 1 and len(kw_entries) == 1:
                        _check_slot_unit(kw_entries[0][1], c_val, kw.arg)

            if any(
                str(get_attr(cm_ip, "mutation_type", "") or "").strip().lower() in ("in_place", "stateful_allocation")
                for cm_ip in cands
            ):
                in_place_vars: Set[str] = set()
                if isinstance(call_node.func, ast.Attribute) and isinstance(call_node.func.value, ast.Name):
                    if call_node.func.value.id in cur_env:
                        in_place_vars.add(call_node.func.value.id)
                for a_node in call_node.args:
                    if isinstance(a_node, ast.Name) and a_node.id in cur_env:
                        in_place_vars.add(a_node.id)
                for kw in call_node.keywords:
                    if kw.arg and isinstance(kw.value, ast.Name) and kw.value.id in cur_env:
                        in_place_vars.add(kw.value.id)
                recv_name_ip = (
                    call_node.func.value.id
                    if (isinstance(call_node.func, ast.Attribute) and isinstance(call_node.func.value, ast.Name))
                    else None
                )
                for ip_var in in_place_vars:
                    cur_v_sig = cur_env.get(ip_var)
                    if cur_v_sig is None or cur_v_sig.carrier.lower() in TOP_CARRIERS:
                        continue
                    cand_out_sigs: List[ObjectSignature] = []
                    for cm_ip in cands:
                        mut_ip = str(get_attr(cm_ip, "mutation_type", "") or "").strip().lower()
                        if mut_ip != "in_place":
                            if not (mut_ip == "stateful_allocation" and ip_var == recv_name_ip):
                                continue
                        mod_ip = str(get_attr(cm_ip, "module_name", None) or "").strip().lower()
                        raw_cod_ip = get_attr(cm_ip, "codomain", {}) or {}
                        if not isinstance(raw_cod_ip, dict):
                            continue
                        for cv_ip in raw_cod_ip.values():
                            c_car_ip = _normalize_carrier_token(get_attr(cv_ip, "carrier", None) or "")
                            c_ts_ip = str(get_attr(cv_ip, "typestate", None) or "any").strip()
                            if c_ts_ip.lower() in TOP_STATES or not c_car_ip:
                                continue
                            c_sig_ip = self._sig_for_carrier(c_car_ip)
                            tmpl_ip = str(get_attr(cm_ip, "code_template", None) or "")
                            ctor_cls_match = (
                                mut_ip == "stateful_allocation"
                                and bool(cur_v_sig.carrier)
                                and f"{cur_v_sig.carrier}(" in tmpl_ip
                            )
                            if (
                                c_car_ip.lower() == "self"
                                or self._carriers_compatible(cur_v_sig, c_car_ip)
                                or ctor_cls_match
                                or (mut_ip == "stateful_allocation" and self._carriers_compatible(c_sig_ip, cur_v_sig.carrier))
                            ):
                                full_ts = c_ts_ip.lower() if ("::" in c_ts_ip or not mod_ip) else f"{mod_ip}::{c_ts_ip.lower()}"
                                cand_out_sigs.append(
                                    replace(cur_v_sig, typestate=full_ts, module=(mod_ip or cur_v_sig.module))
                                )
                    if cand_out_sigs:
                        joined_sig = cand_out_sigs[0]
                        for extra_sig in cand_out_sigs[1:]:
                            if self.lattice is not None:
                                joined_sig = join_object_signatures(joined_sig, extra_sig, self.lattice)
                            elif joined_sig.typestate != extra_sig.typestate:
                                joined_sig = cur_v_sig
                                break
                        if joined_sig.typestate.lower() not in TOP_STATES:
                            cur_env[ip_var] = joined_sig

            # Synthesize codomain signature
            if sym_name in self.index.void_only_symbols:
                return ObjectSignature(carrier="void", property_polymorphic=True), []

            # Derive primary codomain and potential multi-output tuple carriers across candidates
            cod_cars: List[str] = []
            cod_sigs: List[ObjectSignature] = []
            multi_sigs: List[ObjectSignature] = []

            def _bind_type_vars_for_morphism(morph_obj: Any) -> Dict[str, str]:
                tv_map: Dict[str, str] = {}
                raw_d = get_attr(morph_obj, "domain", {}) or {}
                if not isinstance(raw_d, dict):
                    return tv_map
                prim_d = get_attr(morph_obj, "primary_domain_slot", None)
                recv_slot_m = self._method_receiver_slot_for_symbol(morph_obj, sym_name) if recv_sig is not None else None
                nd_items = _non_recv_dom_items(morph_obj)
                pos_by_key = {sk: idx_p for idx_p, (sk, _sv) in enumerate(nd_items)}
                for sk, sv in raw_d.items():
                    sk_s = str(sk)
                    bound_sig: Optional[ObjectSignature] = None
                    if recv_sig is not None and recv_slot_m is not None and sk_s == str(prim_d):
                        bound_sig = recv_sig
                    elif sk_s in kw_sigs:
                        bound_sig = kw_sigs[sk_s]
                    elif sk_s in pos_by_key and pos_by_key[sk_s] < len(arg_sigs):
                        bound_sig = arg_sigs[pos_by_key[sk_s]]
                    if bound_sig is None or bound_sig.is_dynamic or bound_sig.carrier.lower() in TOP_CARRIERS:
                        continue
                    dom_ct = parse_carrier(_normalize_carrier_token(get_attr(sv, "carrier", None) or "any"))
                    arg_ct = parse_carrier(bound_sig.carrier)
                    if dom_ct.is_var:
                        tv_map.setdefault(dom_ct.head, bound_sig.carrier)
                    elif dom_ct.args and arg_ct.args:
                        for d_sub, a_sub in zip(dom_ct.args, arg_ct.args):
                            if (
                                d_sub.is_var
                                and not d_sub.is_ellipsis
                                and not a_sub.is_ellipsis
                                and not a_sub.is_var
                                and a_sub.head.lower() not in TOP_CARRIERS
                            ):
                                tv_map.setdefault(d_sub.head, format_carrier(a_sub))
                return tv_map

            def _sig_for_cod_slot(slot_obj: Any, mod_str: str, morph_obj: Any = None) -> ObjectSignature:
                c_car = _normalize_carrier_token(get_attr(slot_obj, "carrier", None) or "any")
                if c_car.lower() == "self":
                    if recv_sig is not None and recv_sig.carrier.lower() not in TOP_CARRIERS:
                        return recv_sig
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                c_parsed = parse_carrier(c_car)
                if c_parsed.is_var:
                    tv_map = _bind_type_vars_for_morphism(morph_obj) if morph_obj is not None else {}
                    resolved = tv_map.get(c_parsed.head)
                    if not resolved:
                        return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                    c_car = _normalize_carrier_token(resolved)
                elif c_parsed.args and any(a.is_var for a in c_parsed.args):
                    tv_map = _bind_type_vars_for_morphism(morph_obj) if morph_obj is not None else {}
                    if tv_map:
                        new_args = [
                            parse_carrier(tv_map[a.head]) if (a.is_var and a.head in tv_map) else a
                            for a in c_parsed.args
                        ]
                        c_car = format_carrier(type(c_parsed)(head=c_parsed.head, args=tuple(new_args)))
                base_sig = self._sig_for_carrier(c_car, is_dynamic=(c_car.lower() == "any"))
                c_ts_raw = str(get_attr(slot_obj, "typestate", None) or "").strip()
                if c_ts_raw:
                    c_ts_low = c_ts_raw.lower()
                    if c_ts_low in TOP_STATES:
                        return replace(base_sig, typestate="any", module=(mod_str or base_sig.module))
                    full_ts = c_ts_low if ("::" in c_ts_low or not mod_str) else f"{mod_str}::{c_ts_low}"
                    return replace(base_sig, typestate=full_ts, module=(mod_str or base_sig.module))
                return base_sig

            is_bare_chained_ctor = False
            if recv_sig is None and id(call_node) not in chained_call_nodes and cands:
                def _tmpl_is_chained_ctor(cm_obj: Any) -> bool:
                    t_s = str(get_attr(cm_obj, "code_template", None) or "")
                    needle = f"{sym_name}("
                    pos = t_s.find(needle)
                    return pos >= 0 and ")." in t_s[pos + len(needle):]

                is_bare_chained_ctor = all(_tmpl_is_chained_ctor(cm) for cm in cands)

            for m in cands:
                raw_cod = get_attr(m, "codomain", {}) or {}
                if not isinstance(raw_cod, dict) or not raw_cod:
                    continue
                mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
                if len(raw_cod) >= 2 and not multi_sigs:
                    multi_sigs = [_sig_for_cod_slot(sv, mod_m, m) for sv in raw_cod.values()]
                prim_c = get_attr(m, "primary_codomain_slot", None)
                c_slot = raw_cod.get(prim_c) if (prim_c and prim_c in raw_cod) else next(iter(raw_cod.values()), None)
                if c_slot is not None:
                    c_sig = _sig_for_cod_slot(c_slot, mod_m, m)
                    if is_bare_chained_ctor:
                        uninit_ts = f"{mod_m}::uninitialized" if mod_m else "uninitialized"
                        c_sig = replace(c_sig, typestate=uninit_ts, module=(mod_m or c_sig.module))
                    c_car = c_sig.carrier
                    if c_car.lower() not in TOP_CARRIERS and c_car not in cod_cars:
                        cod_cars.append(c_car)
                        cod_sigs.append(c_sig)

            if is_bare_chained_ctor:
                uninit_ts = f"{primary_mod_m}::uninitialized" if primary_mod_m else "uninitialized"
                return (
                    ObjectSignature(
                        carrier=(cod_cars[0] if len(cod_cars) == 1 else "any"),
                        typestate=uninit_ts,
                        module=primary_mod_m,
                        is_dynamic=False,
                    ),
                    multi_sigs,
                )
            if len(cod_cars) == 1 and cod_sigs:
                return cod_sigs[0], multi_sigs
            if len(multi_sigs) >= 2:
                return ObjectSignature(carrier="tuple", property_polymorphic=True), multi_sigs
            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), multi_sigs

        def _check_expr(expr: ast.AST, cur_env: Dict[str, ObjectSignature]) -> ObjectSignature:
            if isinstance(expr, ast.Constant):
                v = expr.value
                if v is None:
                    return ObjectSignature(carrier="None", property_polymorphic=True)
                return self._sig_for_carrier(type(v).__name__)
            if isinstance(expr, ast.Name):
                nm = expr.id
                if nm in cur_env:
                    read_inputs.add(nm)
                    return cur_env[nm]
                if nm in imported_binds or nm in local_funcs or nm in self.backend.safe_builtins:
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                _add_diag("UNDEFINED_NAME", f"Line {getattr(expr, 'lineno', 0)}: Undefined identifier '{nm}'.")
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
            if isinstance(expr, ast.Call):
                prim_sig, _ = _check_call(expr, cur_env)
                return prim_sig
            if isinstance(expr, ast.Attribute):
                dotted = _dotted_name(expr)
                if dotted and dotted[0] in alias_to_mod:
                    mod_target = alias_to_mod[dotted[0]]
                    if (
                        mod_target
                        and mod_target != "__external__"
                        and mod_target not in self.index.core_stdlib_modules
                        and dotted[0].lower() not in self.index.core_stdlib_modules
                    ):
                        declared_in_mod = any(
                            str(get_attr(m_d, "module_name", None) or "").strip().lower() == mod_target
                            for m_d in self.index.symbol_to_morphisms.get(expr.attr, ())
                        )
                        if not declared_in_mod:
                            parent_obj = self._load_runtime_module(mod_target, dotted[1:-1])
                            if parent_obj is not None and not hasattr(parent_obj, expr.attr):
                                _add_diag(
                                    "OUT_OF_UNIVERSE_SYMBOL",
                                    f"Line {getattr(expr, 'lineno', 0)}: Unknown attribute '{'.'.join(dotted)}' on module '{mod_target}'.",
                                )
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                recv_attr_sig = _check_expr(expr.value, cur_env)
                if isinstance(expr.value, ast.Name) and not expr.attr.startswith("_"):
                    recv_ts_l = str(recv_attr_sig.typestate or "").strip().lower()
                    ts_bare = recv_ts_l.split("::", 1)[-1] if "::" in recv_ts_l else recv_ts_l
                    is_pre_ts = (
                        recv_ts_l == "uninitialized"
                        or recv_ts_l.endswith("::uninitialized")
                        or recv_ts_l in self.index.pre_transition_states
                        or ts_bare in self.index.pre_transition_states
                    )
                    if is_pre_ts:
                        orig_cls_name = var_origin_callee.get(expr.value.id, "") or (
                            recv_attr_sig.carrier
                            if (not recv_attr_sig.is_dynamic and recv_attr_sig.carrier.lower() not in TOP_CARRIERS)
                            else ""
                        )
                        cls_obj = None
                        if orig_cls_name:
                            if recv_attr_sig.module:
                                cls_obj = self._resolve_runtime_class(recv_attr_sig.module, orig_cls_name)
                            if cls_obj is None:
                                cand_mods = sorted(allowed_l) if allowed_l else sorted(self.index.loaded_modules)
                                for cm_name in cand_mods:
                                    cls_obj = self._resolve_runtime_class(cm_name, orig_cls_name)
                                    if cls_obj is not None:
                                        break
                        if isinstance(cls_obj, type):
                            valid_pre_attrs: Set[str] = set(dir(cls_obj))
                            try:
                                valid_pre_attrs.update(inspect.signature(cls_obj.__init__).parameters.keys())
                            except (ValueError, TypeError):
                                pass
                            if expr.attr not in valid_pre_attrs:
                                _add_diag(
                                    "TYPESTATE_MISMATCH",
                                    f"Line {getattr(expr, 'lineno', 0)}: Attribute '{expr.attr}' is unavailable on '{cls_obj.__name__}' variable '{expr.value.id}' in pre-transition typestate '{recv_attr_sig.typestate}'; invoke a state-transitioning method before accessing it.",
                                )
                # Check explicit non-call attribute-read morphisms declaring a required typestate
                if (
                    not recv_attr_sig.is_dynamic
                    and recv_attr_sig.typestate.lower() not in TOP_STATES
                    and hasattr(self.lattice, "is_state_compatible")
                ):
                    attr_morphs = self.index.symbol_to_morphisms.get(expr.attr, ())
                    if attr_morphs:
                        prop_reads = []
                        for am in attr_morphs:
                            t_am = str(get_attr(am, "code_template", None) or "")
                            if f".{expr.attr}" in t_am and f".{expr.attr}(" not in t_am:
                                prim_am = get_attr(am, "primary_domain_slot", None)
                                dom_am = get_attr(am, "domain", {}) or {}
                                if isinstance(dom_am, dict) and prim_am in dom_am:
                                    r_am = dom_am[prim_am]
                                    if self._carriers_compatible(recv_attr_sig, str(get_attr(r_am, "carrier", "any"))):
                                        prop_reads.append((am, r_am))
                        if prop_reads and all(
                            str(get_attr(r_am, "typestate", "any") or "any").strip().lower() not in TOP_STATES
                            and not self.lattice.is_state_compatible(
                                recv_attr_sig.typestate,
                                str(get_attr(r_am, "typestate", "any") or "any").strip(),
                                cons_accepted=(get_attr(r_am, "accepted_states", None) or ()),
                                prod_module=recv_attr_sig.module,
                                cons_module=str(get_attr(am, "module_name", None) or "").strip().lower(),
                            )
                            for am, r_am in prop_reads
                        ):
                            _add_diag(
                                "TYPESTATE_MISMATCH",
                                f"Line {getattr(expr, 'lineno', 0)}: Attribute '.{expr.attr}' requires a different typestate than '{recv_attr_sig.typestate}'.",
                            )
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
            if isinstance(expr, ast.Subscript):
                base_sig = _check_expr(expr.value, cur_env)
                _check_expr(expr.slice, cur_env)
                if isinstance(expr.slice, ast.Slice):
                    return base_sig
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
            if isinstance(expr, ast.Slice):
                if expr.lower is not None:
                    _check_expr(expr.lower, cur_env)
                if expr.upper is not None:
                    _check_expr(expr.upper, cur_env)
                if expr.step is not None:
                    _check_expr(expr.step, cur_env)
                return ObjectSignature(carrier="slice", property_polymorphic=True)
            if isinstance(expr, ast.List):
                el_sigs_l: List[ObjectSignature] = []
                has_star_l = False
                for el in expr.elts:
                    if isinstance(el, ast.Starred):
                        _check_expr(el.value, cur_env)
                        has_star_l = True
                    else:
                        el_sigs_l.append(_check_expr(el, cur_env))
                if el_sigs_l and not has_star_l and len(el_sigs_l) == len(expr.elts):
                    conc_l = {
                        s.carrier for s in el_sigs_l
                        if not s.is_dynamic and s.carrier.lower() not in TOP_CARRIERS
                    }
                    if len(conc_l) == 1:
                        return self._sig_for_carrier(f"list[{next(iter(conc_l))}]")
                return self._sig_for_carrier("list")
            if isinstance(expr, ast.Tuple):
                el_sigs_t: List[ObjectSignature] = []
                has_star_t = False
                for el in expr.elts:
                    if isinstance(el, ast.Starred):
                        _check_expr(el.value, cur_env)
                        has_star_t = True
                    else:
                        el_sigs_t.append(_check_expr(el, cur_env))
                if el_sigs_t and not has_star_t and len(el_sigs_t) == len(expr.elts):
                    conc_t = {
                        s.carrier for s in el_sigs_t
                        if not s.is_dynamic and s.carrier.lower() not in TOP_CARRIERS
                    }
                    if len(conc_t) == 1:
                        return self._sig_for_carrier(f"tuple[{next(iter(conc_t))}, ...]")
                return self._sig_for_carrier("tuple")
            if isinstance(expr, ast.Set):
                for el in expr.elts:
                    _check_expr(el, cur_env)
                return self._sig_for_carrier("set")
            if isinstance(expr, ast.Dict):
                for k_n in expr.keys:
                    if k_n is not None:
                        _check_expr(k_n, cur_env)
                for v_n in expr.values:
                    _check_expr(v_n, cur_env)
                return self._sig_for_carrier("dict")
            if isinstance(expr, ast.UnaryOp):
                o_sig = _check_expr(expr.operand, cur_env)
                if isinstance(expr.op, ast.Not):
                    return self._sig_for_carrier("bool")
                return o_sig
            if isinstance(expr, ast.BinOp):
                l_sig = _check_expr(expr.left, cur_env)
                r_sig = _check_expr(expr.right, cur_env)
                if l_sig.carrier.lower() not in TOP_CARRIERS and not l_sig.is_dynamic:
                    return l_sig
                return r_sig
            if isinstance(expr, (ast.BoolOp, ast.Compare)):
                if isinstance(expr, ast.BoolOp):
                    for v in expr.values:
                        _check_expr(v, cur_env)
                else:
                    _check_expr(expr.left, cur_env)
                    for cmp_n in expr.comparators:
                        _check_expr(cmp_n, cur_env)
                return self._sig_for_carrier("bool")
            if isinstance(expr, ast.IfExp):
                _check_expr(expr.test, cur_env)
                b_sig = _check_expr(expr.body, cur_env)
                e_sig = _check_expr(expr.orelse, cur_env)
                if b_sig == e_sig:
                    return b_sig
                if self.lattice is not None:
                    return join_object_signatures(b_sig, e_sig, self.lattice)
                return b_sig
            if isinstance(expr, ast.Lambda):
                lam_env = dict(cur_env)
                for arg in list(expr.args.posonlyargs) + list(expr.args.args) + list(expr.args.kwonlyargs):
                    lam_env[arg.arg] = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                _check_expr(expr.body, lam_env)
                return ObjectSignature(carrier="callable", property_polymorphic=True)
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_env = dict(cur_env)
                for gen in expr.generators:
                    _check_expr(gen.iter, comp_env)
                    _bind_target_names(gen.target, ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), comp_env)
                    for if_e in gen.ifs:
                        _check_expr(if_e, comp_env)
                if isinstance(expr, ast.DictComp):
                    _check_expr(expr.key, comp_env)
                    _check_expr(expr.value, comp_env)
                    return self._sig_for_carrier("dict")
                _check_expr(expr.elt, comp_env)
                if isinstance(expr, ast.ListComp):
                    return self._sig_for_carrier("list")
                if isinstance(expr, ast.SetComp):
                    return self._sig_for_carrier("set")
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
            if isinstance(expr, ast.JoinedStr):
                for val in expr.values:
                    _check_expr(val, cur_env)
                return self._sig_for_carrier("str")
            if isinstance(expr, ast.FormattedValue):
                _check_expr(expr.value, cur_env)
                return self._sig_for_carrier("str")
            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)

        return_observations: List[Tuple[int, Optional[ast.expr], Optional[ObjectSignature], List[Optional[ObjectSignature]], bool]] = []
        read_inputs: Set[str] = set()
        protected_inputs: Set[str] = {
            k for k in base_env.keys()
            if k != (target_var or "")
        }
        in_place_target: Optional[str] = (
            target_var if (target_var and target_var in base_env) else None
        )
        all_protected_for_clobber: Set[str] = set(protected_inputs) | (
            {in_place_target} if in_place_target else set()
        )

        def _collect_target_var_names(tgt: ast.AST) -> List[str]:
            if isinstance(tgt, ast.Name):
                return [tgt.id]
            if isinstance(tgt, (ast.Tuple, ast.List)):
                out_nms: List[str] = []
                for el in tgt.elts:
                    out_nms.extend(_collect_target_var_names(el))
                return out_nms
            return []

        def _collect_load_names(expr_node: ast.AST) -> Set[str]:
            return {
                nd.id
                for nd in ast.walk(expr_node)
                if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load)
            }

        def _block_always_exits(stmts: List[ast.stmt]) -> bool:
            for st_x in stmts:
                if isinstance(st_x, (ast.Return, ast.Raise)):
                    return True
                if isinstance(st_x, ast.If) and st_x.orelse:
                    if _block_always_exits(st_x.body) and _block_always_exits(st_x.orelse):
                        return True
            return False

        def _check_block(
            stmts: List[ast.stmt],
            cur_env: Dict[str, ObjectSignature],
            *,
            inside_target_fn: bool = False,
            shadowed_params: Optional[Set[str]] = None,
            in_guard_if: bool = False,
        ) -> None:
            shadowed_set = shadowed_params or set()
            for st in stmts:
                if isinstance(st, (ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(st, ast.Assign):
                    rhs_loads = _collect_load_names(st.value)
                    for tgt in st.targets:
                        for t_nm in _collect_target_var_names(tgt):
                            is_prot_clob = (
                                t_nm in protected_inputs
                                and t_nm not in shadowed_set
                                and t_nm not in read_inputs
                                and t_nm not in rhs_loads
                            )
                            is_inplace_clob = (
                                t_nm == in_place_target
                                and t_nm not in shadowed_set
                                and t_nm not in read_inputs
                                and not (rhs_loads & all_protected_for_clobber)
                                and _is_pure_fixture_rhs(st.value, all_protected_for_clobber)
                            )
                            if is_prot_clob or is_inplace_clob:
                                _add_diag(
                                    "INPUT_VAR_CLOBBERED",
                                    f"Line {st.lineno}: Overwrites pre-bound input variable '{t_nm}' before reading it. "
                                    f"Do not re-initialize '{t_nm}' with example data; use '{t_nm}' directly.",
                                )
                    if isinstance(st.value, ast.Call):
                        prim_sig, multi_sigs = _check_call(st.value, cur_env)
                    else:
                        prim_sig = _check_expr(st.value, cur_env)
                        multi_sigs = []
                    for tgt in st.targets:
                        _bind_target_names(tgt, prim_sig, cur_env, rhs_multi=multi_sigs)
                        if isinstance(tgt, ast.Name):
                            if isinstance(st.value, ast.Call):
                                f_n = st.value.func
                                c_nm = f_n.id if isinstance(f_n, ast.Name) else (f_n.attr if isinstance(f_n, ast.Attribute) else "")
                                if c_nm:
                                    var_origin_callee[tgt.id] = c_nm
                                else:
                                    var_origin_callee.pop(tgt.id, None)
                            else:
                                var_origin_callee.pop(tgt.id, None)
                elif isinstance(st, ast.AnnAssign):
                    ann_car = _normalize_carrier_token(ast.unparse(st.annotation))
                    if st.value is not None:
                        rhs_loads = _collect_load_names(st.value)
                        for t_nm in _collect_target_var_names(st.target):
                            is_prot_clob = (
                                t_nm in protected_inputs
                                and t_nm not in shadowed_set
                                and t_nm not in read_inputs
                                and t_nm not in rhs_loads
                            )
                            is_inplace_clob = (
                                t_nm == in_place_target
                                and t_nm not in shadowed_set
                                and t_nm not in read_inputs
                                and not (rhs_loads & all_protected_for_clobber)
                                and _is_pure_fixture_rhs(st.value, all_protected_for_clobber)
                            )
                            if is_prot_clob or is_inplace_clob:
                                _add_diag(
                                    "INPUT_VAR_CLOBBERED",
                                    f"Line {st.lineno}: Overwrites pre-bound input variable '{t_nm}' before reading it. "
                                    f"Do not re-initialize '{t_nm}' with example data; use '{t_nm}' directly.",
                                )
                        if isinstance(st.value, ast.Call):
                            prim_sig, multi_sigs = _check_call(st.value, cur_env)
                        else:
                            prim_sig = _check_expr(st.value, cur_env)
                            multi_sigs = []
                    else:
                        prim_sig = self._sig_for_carrier(ann_car)
                        multi_sigs = []
                    if ann_car.lower() not in TOP_CARRIERS and (prim_sig.is_dynamic or prim_sig.carrier.lower() in TOP_CARRIERS):
                        prim_sig = self._sig_for_carrier(ann_car)
                    _bind_target_names(st.target, prim_sig, cur_env, rhs_multi=multi_sigs)
                    if isinstance(st.target, ast.Name):
                        if st.value is not None and isinstance(st.value, ast.Call):
                            f_n = st.value.func
                            c_nm = f_n.id if isinstance(f_n, ast.Name) else (f_n.attr if isinstance(f_n, ast.Attribute) else "")
                            if c_nm:
                                var_origin_callee[st.target.id] = c_nm
                            else:
                                var_origin_callee.pop(st.target.id, None)
                        else:
                            var_origin_callee.pop(st.target.id, None)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name) and st.target.id in cur_env:
                        read_inputs.add(st.target.id)
                    _check_expr(st.value, cur_env)
                    if isinstance(st.target, ast.Name):
                        cur_env.setdefault(st.target.id, ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True))
                elif isinstance(st, ast.Expr):
                    _check_expr(st.value, cur_env)
                elif isinstance(st, ast.Return):
                    ret_sig: Optional[ObjectSignature] = None
                    elem_sigs: List[Optional[ObjectSignature]] = []
                    if st.value is not None:
                        if isinstance(st.value, ast.Tuple):
                            elem_sigs = [_check_expr(el, cur_env) for el in st.value.elts]
                            ret_sig = self._sig_for_carrier("tuple")
                        else:
                            ret_sig = _check_expr(st.value, cur_env)
                            elem_sigs = [ret_sig]
                    if inside_target_fn:
                        return_observations.append((st.lineno, st.value, ret_sig, elem_sigs, in_guard_if))
                elif isinstance(st, ast.Raise):
                    if st.exc is not None:
                        _check_expr(st.exc, cur_env)
                    if st.cause is not None:
                        _check_expr(st.cause, cur_env)
                elif isinstance(st, ast.Assert):
                    _check_expr(st.test, cur_env)
                    if st.msg is not None:
                        _check_expr(st.msg, cur_env)
                elif isinstance(st, ast.If):
                    _check_expr(st.test, cur_env)
                    body_env = dict(cur_env)
                    else_env = dict(cur_env)
                    guard_body = in_guard_if or (
                        _block_always_exits(st.body) and not st.orelse
                    )
                    _check_block(
                        st.body,
                        body_env,
                        inside_target_fn=inside_target_fn,
                        shadowed_params=shadowed_params,
                        in_guard_if=guard_body,
                    )
                    if st.orelse:
                        _check_block(
                            st.orelse,
                            else_env,
                            inside_target_fn=inside_target_fn,
                            shadowed_params=shadowed_params,
                            in_guard_if=in_guard_if,
                        )
                    body_exits = _block_always_exits(st.body)
                    else_exits = bool(st.orelse) and _block_always_exits(st.orelse)
                    if body_exits and not else_exits:
                        cur_env.clear()
                        cur_env.update(else_env)
                    elif else_exits and not body_exits:
                        cur_env.clear()
                        cur_env.update(body_env)
                    elif not (body_exits and else_exits):
                        shared_keys = set(body_env) & set(else_env)
                        merged_env: Dict[str, ObjectSignature] = {}
                        for vk in shared_keys:
                            s_b = body_env[vk]
                            s_e = else_env[vk]
                            if s_b == s_e:
                                merged_env[vk] = s_b
                            elif self.lattice is not None:
                                merged_env[vk] = join_object_signatures(s_b, s_e, self.lattice)
                            else:
                                merged_env[vk] = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                        cur_env.clear()
                        cur_env.update(merged_env)
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _check_expr(st.iter, cur_env)
                    _bind_target_names(st.target, ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), cur_env)
                    _check_block(st.body, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                    if st.orelse:
                        _check_block(st.orelse, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                elif isinstance(st, ast.While):
                    _check_expr(st.test, cur_env)
                    _check_block(st.body, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                    if st.orelse:
                        _check_block(st.orelse, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        ctx_sig = _check_expr(item.context_expr, cur_env)
                        if item.optional_vars is not None:
                            _bind_target_names(item.optional_vars, ctx_sig, cur_env)
                    _check_block(st.body, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                elif isinstance(st, ast.Try):
                    _check_block(st.body, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                    for h in st.handlers:
                        h_env = dict(cur_env)
                        if h.name:
                            h_env[h.name] = ObjectSignature(carrier="Exception", property_polymorphic=True)
                        _check_block(h.body, h_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                    if st.orelse:
                        _check_block(st.orelse, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                    if st.finalbody:
                        _check_block(st.finalbody, cur_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_param_names = {
                        arg.arg
                        for arg in list(st.args.posonlyargs) + list(st.args.args) + list(st.args.kwonlyargs)
                    }
                    is_tgt = bool(function_name and st.name == function_name)
                    if is_tgt and is_function_body and fn_param_names:
                        base_keys = {k for k in base_env if k not in fn_param_names}
                        fn_env = {k: v for k, v in cur_env.items() if k not in base_keys}
                    else:
                        fn_env = dict(cur_env)
                    for arg in list(st.args.posonlyargs) + list(st.args.args) + list(st.args.kwonlyargs):
                        if arg.arg not in fn_env:
                            if arg.annotation is not None:
                                a_c = _normalize_carrier_token(ast.unparse(arg.annotation))
                                fn_env[arg.arg] = self._sig_for_carrier(a_c)
                            else:
                                fn_env[arg.arg] = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
                    nxt_shadowed = set(shadowed_set) if is_tgt else (set(shadowed_set) | fn_param_names)
                    _check_block(st.body, fn_env, inside_target_fn=is_tgt, shadowed_params=nxt_shadowed)

        stripped_fixture_vars: List[str] = []
        if strip_pure_fixture_clobbers and all_protected_for_clobber:
            if not is_function_body:
                tree.body, stripped_fixture_vars = _strip_pre_read_fixture_clobbers(tree.body, all_protected_for_clobber)
            for nd in tree.body:
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not function_name or nd.name == function_name
                ):
                    fn_prot = set(all_protected_for_clobber) | {
                        a.arg
                        for a in list(nd.args.posonlyargs) + list(nd.args.args) + list(nd.args.kwonlyargs)
                    }
                    nd.body, fn_stripped = _strip_pre_read_fixture_clobbers(nd.body, fn_prot)
                    for sv in fn_stripped:
                        if sv not in stripped_fixture_vars:
                            stripped_fixture_vars.append(sv)

        _check_block(tree.body, env_top, inside_target_fn=False, shadowed_params=set())

        # Step 5: Goal-Type Verification (Leftarrow tau_spec)
        if function_name:
            target_fn_node: Optional[ast.FunctionDef] = next(
                (nd for nd in tree.body if isinstance(nd, ast.FunctionDef) and nd.name == function_name),
                None,
            )
            if target_fn_node is None:
                _add_diag("MISSING_FUNCTION_DEF", f"Expected top-level function definition 'def {function_name}(...)'.")
            else:
                non_none_exp = [
                    c for c in expected_return_carriers
                    if any(br.strip().lower() not in ("", "none", "nonetype") for br in _split_union_carriers(str(c)))
                ]
                requires_return = bool(non_none_exp) or (expected_return_arity is not None and (expected_return_arity >= 2 or expected_return_arity <= -2))
                if not return_observations:
                    has_raise = any(isinstance(nd, ast.Raise) for nd in ast.walk(target_fn_node))
                    if requires_return and not has_raise:
                        _add_diag("MISSING_RETURN", f"Function '{function_name}' has no return statement.")
                else:
                    def _carrier_matches_expected(act_s: ObjectSignature, exp_spec: str) -> bool:
                        branches = _split_union_carriers(str(exp_spec)) or [str(exp_spec)]
                        for br in branches:
                            br_clean = br.strip()
                            if not br_clean:
                                continue
                            if br_clean.lower() in ("none", "nonetype"):
                                if act_s.carrier.lower() in ("none", "nonetype"):
                                    return True
                                continue
                            if self._carriers_compatible(act_s, br_clean):
                                return True
                        return False

                    exp_arity = expected_return_arity or (len(expected_return_carriers) if len(expected_return_carriers) >= 2 else None)
                    has_non_guard_return = any(not is_g for *_r, is_g in return_observations)
                    for r_line, r_val_node, r_sig, r_elems, is_guard in return_observations:
                        is_literal_guard_ret = (
                            r_val_node is None
                            or (
                                isinstance(r_val_node, ast.Constant)
                                and isinstance(r_val_node.value, (str, bool, type(None)))
                            )
                        )
                        if is_guard and has_non_guard_return and is_literal_guard_ret:
                            continue
                        if exp_arity is not None:
                            if exp_arity <= -2:
                                min_n = abs(exp_arity)
                                if not isinstance(r_val_node, ast.Tuple) or len(r_val_node.elts) < min_n:
                                    got_n = len(r_val_node.elts) if isinstance(r_val_node, ast.Tuple) else (0 if r_val_node is None else 1)
                                    _add_diag(
                                        "RETURN_ARITY_MISMATCH",
                                        f"Line {r_line}: Function '{function_name}' must return a tuple of >= {min_n} items, got {got_n} value(s).",
                                    )
                                    continue
                            elif exp_arity >= 2:
                                if not isinstance(r_val_node, ast.Tuple) or len(r_val_node.elts) != exp_arity:
                                    got_n = len(r_val_node.elts) if isinstance(r_val_node, ast.Tuple) else (0 if r_val_node is None else 1)
                                    _add_diag(
                                        "RETURN_ARITY_MISMATCH",
                                        f"Line {r_line}: Function '{function_name}' must return a {exp_arity}-tuple, got {got_n} value(s).",
                                    )
                                    continue
                        if non_none_exp:
                            for idx_e, exp_c in enumerate(expected_return_carriers):
                                if not any(br.strip().lower() not in ("", "none", "nonetype") for br in _split_union_carriers(str(exp_c))):
                                    continue
                                if idx_e >= len(r_elems) or r_elems[idx_e] is None:
                                    continue
                                act_s = r_elems[idx_e]
                                assert act_s is not None
                                if not act_s.is_dynamic and act_s.carrier.lower() not in TOP_CARRIERS:
                                    if not _carrier_matches_expected(act_s, str(exp_c)):
                                        first_br = _split_union_carriers(str(exp_c))[0]
                                        suggested.extend(
                                            self.index.suggest_for_carrier(
                                                first_br,
                                                lattice=self.lattice,
                                                allowed_modules=allowed_l,
                                                top_k=4,
                                            )
                                        )
                                        _add_diag(
                                            "RETURN_TYPE_MISMATCH",
                                            f"Line {r_line}: Return element {idx_e} has incompatible carrier '{act_s.carrier}', expected '{exp_c}'.",
                                        )

        if target_var and not is_function_body and target_var not in env_top:
            _add_diag("MISSING_TARGET_VAR", f"Expected assignment to target output variable '{target_var}'.")

        if diagnostics:
            primary_kind = (
                "INPUT_VAR_CLOBBERED"
                if "INPUT_VAR_CLOBBERED" in refusal_kinds
                else (refusal_kinds[0] if refusal_kinds else "ELABORATION_ERROR")
            )
            return BidirectionalElaborationResult(
                ok=False,
                code="",
                refusal_kind=primary_kind,
                diagnostics=list(dict.fromkeys(diagnostics)),
                holes_filled=holes_filled,
                coercions_inserted=coercions_inserted,
                imports_elaborated=imports_elaborated,
                suggested_morphisms=suggested[:6],
                stripped_fixture_vars=stripped_fixture_vars,
            )

        if not is_function_body:
            has_fn_annot = any(
                isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (
                    nd.returns is not None
                    or any(
                        a.annotation is not None
                        for a in list(nd.args.posonlyargs) + list(nd.args.args) + list(nd.args.kwonlyargs)
                    )
                    or (nd.args.vararg is not None and nd.args.vararg.annotation is not None)
                    or (nd.args.kwarg is not None and nd.args.kwarg.annotation is not None)
                )
                for nd in ast.walk(tree)
            )
            has_future_ann = any(
                isinstance(st, ast.ImportFrom)
                and st.module == "__future__"
                and any(al.name == "annotations" for al in st.names)
                for st in tree.body
            )
            if has_fn_annot and not has_future_ann:
                fut_node = ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations", asname=None)],
                    level=0,
                )
                insert_idx = (
                    1
                    if (
                        tree.body
                        and isinstance(tree.body[0], ast.Expr)
                        and isinstance(tree.body[0].value, ast.Constant)
                        and isinstance(tree.body[0].value.value, str)
                    )
                    else 0
                )
                tree.body.insert(insert_idx, fut_node)

        if not is_function_body:
            _partition_module_headers(tree)

        try:
            ast.fix_missing_locations(tree)
            final_code = ast.unparse(tree)
        except Exception:
            final_code = code_src

        cert_tier = "OPEN_WORLD_UNVERIFIED" if used_open_world else "BOUNDARY_VERIFIED"
        return BidirectionalElaborationResult(
            ok=True,
            code=final_code,
            refusal_kind=None,
            diagnostics=[],
            holes_filled=holes_filled,
            coercions_inserted=coercions_inserted,
            imports_elaborated=imports_elaborated,
            suggested_morphisms=[],
            stripped_fixture_vars=stripped_fixture_vars,
            certificate_tier=cert_tier,
            used_open_world_external=used_open_world,
        )


__all__ = [
    "UniverseSignatureIndex",
    "BidirectionalElaborationResult",
    "BidirectionalElaborator",
    "extract_python_code_block",
]
