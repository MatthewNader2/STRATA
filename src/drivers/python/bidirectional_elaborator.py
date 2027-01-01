"""
src/bidirectional_elaborator.py — Bidirectional AST Elaborator over Compiled Universe Signatures.

Implements Judgment 2 fallback: checks Python AST imports against loaded modules, tracks
receiver carriers/typestates and literal enum/unit/refinement constraints against universe
signatures, elaborates Tier-1 coercions and typed holes, and validates return arity/carriers.
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from ...telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.elaborator")

import ast
import copy
from dataclasses import dataclass, field, replace
import importlib
import inspect
import re
import sys
import textwrap
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from ...coercion_graph import (
        ObjectSignature,
        coerce_object_signature,
        is_object_signature,
        join_object_signatures,
    )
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
    from .clobber_check import check_input_var_clobber
    from .security_policy import SecurityPolicy, SecurityViolationError
    from .unicode_sanitize import extract_python_code_block
    from ...token_budget import fit_text_to_token_budget
    from ...type_system import REFINEMENT_SAT, RefinementAlgebra, format_carrier, parse_carrier
except (ImportError, ValueError):
    from coercion_graph import (
        ObjectSignature,
        coerce_object_signature,
        is_object_signature,
        join_object_signatures,
    )
    from drivers.python.clobber_check import check_input_var_clobber
    from drivers.python.unicode_sanitize import extract_python_code_block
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
    from token_budget import fit_text_to_token_budget
    from type_system import REFINEMENT_SAT, RefinementAlgebra, format_carrier, parse_carrier


def _mask_template_placeholders(tmpl: str) -> str:
    """Replace `{identifier}` template placeholders with valid AST identifiers, preserving dict/set literals."""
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
                inner = tmpl[i + 1 : j].strip()
                if inner and inner.isidentifier():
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


def _levenshtein(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two short identifier strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _dotted_name(node: ast.AST) -> List[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        if base:
            return base + [node.attr]
        return [node.attr]
    return []


def _format_morphism_brief(morph: Any, *, max_doc_tokens: Optional[int] = None) -> str:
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
    raw_doc = " ".join(str(get_attr(morph, "docstring", None) or "").split())
    doc = fit_text_to_token_budget(raw_doc, max_doc_tokens) if (max_doc_tokens is not None and raw_doc) else raw_doc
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
    vectorized_broadcast_carriers: Set[str] = field(default_factory=set)

    @classmethod
    def build(
        cls,
        morphisms: Sequence[Any],
        loaded_modules: Iterable[str],
        module_aliases: Optional[Dict[str, Iterable[str]]] = None,
        carrier_prototypes: Optional[Dict[str, ObjectSignature]] = None,
        core_stdlib_modules: Optional[Iterable[str]] = None,
        trait_instances: Optional[Iterable[Any]] = None,
    ) -> "UniverseSignatureIndex":
        loaded_set = {str(m).strip().lower() for m in loaded_modules if str(m).strip()}
        if core_stdlib_modules is not None:
            stdlib_set = {str(m).strip().lower() for m in core_stdlib_modules if str(m).strip()}
        else:
            stdlib_set = {m.lower() for m in get_active_language_backend().core_stdlib_modules()} or set(CORE_STDLIB_MODULES)
        allowed_roots: Set[str] = set(loaded_set) | set(stdlib_set)
        root_to_mods: Dict[str, Set[str]] = {m: {m} for m in loaded_set}
        alias_to_mod: Dict[str, str] = {m: m for m in loaded_set}
        alias_priority: Dict[str, int] = {m: 0 for m in loaded_set}

        def _claim_alias(al_name: str, mod_name: str, prio: int) -> None:
            """Claim alias ownership by precedence: 0=exact module, 1=declared alias, 2=direct import, 3=dependency."""
            if not al_name or not mod_name:
                return
            cur_p = alias_priority.get(al_name, 99)
            if prio < cur_p:
                alias_to_mod[al_name] = mod_name
                alias_priority[al_name] = prio

        # Also infer natural short aliases from each module's own name/dependencies before cross-module claims.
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
                        _claim_alias(al_s, mod_l, 1)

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
                                    # Owning module imports itself (`root == mod`) take precedence over downstream consumers.
                                    _claim_alias(bind.lower(), mod, 2 if root == mod else 3)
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
                                    _claim_alias(bind.lower(), mod, 2 if root == mod else 3)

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

        vec_broadcast: Set[str] = set()
        for ti in (trait_instances or ()):
            tr_nm = str(get_attr(ti, "trait", None) or "").strip().lower()
            car_nm = str(get_attr(ti, "carrier", None) or "").strip().lower()
            if tr_nm == "vectorized_broadcast" and car_nm:
                vec_broadcast.add(parse_carrier(car_nm).head.lower())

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
            vectorized_broadcast_carriers=vec_broadcast,
        )

    def format_api_card(self, morphisms_subset: Sequence[Any], *, max_doc_tokens: Optional[int] = None) -> str:
        lines: List[str] = []
        seen: Set[str] = set()
        for morph in morphisms_subset:
            mid = str(get_attr(morph, "morphism_id", None) or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            lines.append(_format_morphism_brief(morph, max_doc_tokens=max_doc_tokens))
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


def _extract_static_str_keys(node: Optional[ast.AST]) -> Optional[Tuple[str, ...]]:
    """Extract a constant string key or tuple/list of constant string keys from an AST node."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,)
    if isinstance(node, (ast.List, ast.Tuple)):
        out_k: List[str] = []
        for el in node.elts:
            if not (isinstance(el, ast.Constant) and isinstance(el.value, str)):
                return None
            out_k.append(el.value)
        return tuple(out_k) if out_k else None
    return None


def _strip_redundant_absent_key_drops(
    stmts: List[ast.stmt],
    env_map: Dict[str, ObjectSignature],
) -> Tuple[List[ast.stmt], bool]:
    """
    Idempotent setup-echo hygiene: strip `.drop(...)` / `del var[key]` statements that target
    exclusively keys already proven absent in `initial_env` (before any non-drop reassignment).
    Genuine accesses (`var['k']`) and drops of non-absent keys are preserved untouched.
    """
    if not env_map or not stmts:
        return stmts, False

    absent_by_var: Dict[str, Set[str]] = {}
    for vk, vsig in env_map.items():
        pmap = dict(vsig.properties or ())
        raw_abs = pmap.get("absent_keys")
        if isinstance(raw_abs, (list, tuple)) and raw_abs:
            absent_by_var[vk] = {str(x) for x in raw_abs}
    if not absent_by_var:
        return stmts, False

    def _drop_call_keys(call: ast.Call, expected_var: str) -> Optional[Tuple[str, ...]]:
        if not (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "drop"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == expected_var
        ):
            return None
        kw_m = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        is_col = "columns" in kw_m or (
            isinstance(kw_m.get("axis"), ast.Constant)
            and (kw_m["axis"].value == 1 or str(kw_m["axis"].value).lower() == "columns")
        )
        if not is_col:
            return None
        return (
            _extract_static_str_keys(kw_m.get("columns"))
            or _extract_static_str_keys(kw_m.get("labels"))
            or (_extract_static_str_keys(call.args[0]) if call.args else None)
        )

    kept: List[ast.stmt] = []
    modified = False
    for st in stmts:
        strip_it = False
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.Call)
        ):
            vname = st.targets[0].id
            if vname in absent_by_var:
                dkeys = _drop_call_keys(st.value, vname)
                if dkeys and all(k in absent_by_var[vname] for k in dkeys):
                    strip_it = True
                else:
                    absent_by_var.pop(vname, None)
        elif (
            isinstance(st, ast.Expr)
            and isinstance(st.value, ast.Call)
            and isinstance(st.value.func, ast.Attribute)
            and st.value.func.attr == "drop"
            and isinstance(st.value.func.value, ast.Name)
        ):
            vname = st.value.func.value.id
            if vname in absent_by_var:
                kw_m = {kw.arg: kw.value for kw in st.value.keywords if kw.arg}
                is_ip = isinstance(kw_m.get("inplace"), ast.Constant) and bool(kw_m["inplace"].value)
                dkeys = _drop_call_keys(st.value, vname) if is_ip else None
                if dkeys and all(k in absent_by_var[vname] for k in dkeys):
                    strip_it = True
        elif isinstance(st, ast.Delete) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Subscript):
            sub_t = st.targets[0]
            if isinstance(sub_t.value, ast.Name) and sub_t.value.id in absent_by_var:
                dkeys = _extract_static_str_keys(sub_t.slice)
                if dkeys and all(k in absent_by_var[sub_t.value.id] for k in dkeys):
                    strip_it = True
        elif isinstance(st, ast.Assign):
            for tgt in st.targets:
                if isinstance(tgt, ast.Name):
                    absent_by_var.pop(tgt.id, None)
                elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in absent_by_var:
                    ak = _extract_static_str_keys(tgt.slice)
                    if ak:
                        absent_by_var[tgt.value.id] -= set(ak)
                        if not absent_by_var[tgt.value.id]:
                            absent_by_var.pop(tgt.value.id, None)
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
            absent_by_var.pop(st.target.id, None)

        if strip_it:
            modified = True
            continue
        kept.append(st)

    has_body_stmt = any(not isinstance(s, (ast.Import, ast.ImportFrom)) for s in kept)
    if not modified or not has_body_stmt:
        return stmts, False
    return kept, True


def _strip_trailing_function_demo_stmts(
    stmts: List[ast.stmt],
    function_name: str,
) -> Tuple[List[ast.stmt], bool]:
    """
    Strip stray module-level example/driver statements emitted after `def <function_name>(...)`
    in open-world function-synthesis tasks (e.g., `fig, axs = task_func(); plt.show()`).
    Preserves imports, class/function definitions, and module constants/helpers.
    """
    if not function_name or not stmts:
        return stmts, False
    fn_idx = next(
        (
            i
            for i, s in enumerate(stmts)
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == function_name
        ),
        -1,
    )
    if fn_idx < 0 or fn_idx == len(stmts) - 1:
        return stmts, False

    def _is_direct_target_call(node: Optional[ast.AST]) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == function_name
        )

    def _is_main_guard(st: ast.stmt) -> bool:
        if not isinstance(st, ast.If) or not isinstance(st.test, ast.Compare):
            return False
        if len(st.test.ops) != 1 or not isinstance(st.test.ops[0], ast.Eq) or len(st.test.comparators) != 1:
            return False
        lhs, rhs = st.test.left, st.test.comparators[0]
        return (
            (isinstance(lhs, ast.Name) and lhs.id == "__name__" and isinstance(rhs, ast.Constant) and rhs.value == "__main__")
            or (isinstance(rhs, ast.Name) and rhs.id == "__name__" and isinstance(lhs, ast.Constant) and lhs.value == "__main__")
        )

    def _target_var_names(tgt: ast.AST) -> List[str]:
        if isinstance(tgt, ast.Name):
            return [tgt.id]
        if isinstance(tgt, (ast.Tuple, ast.List)):
            out_n: List[str] = []
            for el in tgt.elts:
                out_n.extend(_target_var_names(el))
            return out_n
        return []

    kept: List[ast.stmt] = list(stmts[: fn_idx + 1])
    demo_vars: Set[str] = set()
    modified = False
    for st in stmts[fn_idx + 1 :]:
        if isinstance(st, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kept.append(st)
            continue
        if _is_main_guard(st):
            modified = True
            continue
        if isinstance(st, ast.Assign) and _is_direct_target_call(st.value):
            for tgt in st.targets:
                demo_vars.update(_target_var_names(tgt))
            modified = True
            continue
        if isinstance(st, ast.AnnAssign) and _is_direct_target_call(st.value):
            demo_vars.update(_target_var_names(st.target))
            modified = True
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
            call = st.value
            if _is_direct_target_call(call):
                modified = True
                continue
            if isinstance(call.func, ast.Attribute) and call.func.attr == "show":
                modified = True
                continue
            if isinstance(call.func, ast.Name) and call.func.id == "print":
                refs = {nd.id for nd in ast.walk(call) if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load)}
                if function_name in refs or (demo_vars & refs):
                    modified = True
                    continue
        kept.append(st)
    if not modified:
        return stmts, False
    return kept, True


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
    unknown_symbols: Tuple[str, ...] = ()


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
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "bidirectional_elaborator:L657", _sw_exc)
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
        target_low = key[1].lower()

        def _find_type_on_obj(obj: Any) -> Any:
            exact = getattr(obj, key[1], None)
            if isinstance(exact, type):
                return exact
            for attr_name in dir(obj):
                if attr_name.startswith("_") or attr_name.lower() != target_low:
                    continue
                try:
                    cand_val = getattr(obj, attr_name, None)
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "bidirectional_elaborator:L685", _sw_exc)
                    continue
                if isinstance(cand_val, type):
                    return cand_val
            return None

        mod_obj = self._load_runtime_module(mod_name)
        if mod_obj is not None:
            found = _find_type_on_obj(mod_obj)
            if found is None:
                for sub_name in dir(mod_obj):
                    if sub_name.startswith("_"):
                        continue
                    try:
                        sub_obj = getattr(mod_obj, sub_name, None)
                    except Exception as _sw_exc:
                        _log_swallowed(_strata_mod_logger, "bidirectional_elaborator:L689", _sw_exc)
                        continue
                    if isinstance(sub_obj, type(mod_obj)):
                        sub_cand = _find_type_on_obj(sub_obj)
                        if sub_cand is not None:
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
                            sub_cand = _find_type_on_obj(sub_mod_obj)
                            if sub_cand is not None:
                                found = sub_cand
                                break
                        except Exception as _sw_exc:
                            _log_swallowed(_strata_mod_logger, "bidirectional_elaborator:L712", _sw_exc)
                            continue
                if found is not None:
                    break
        if found is None:
            for sm_name, sm_obj in list(sys.modules.items()):
                if sm_obj is None:
                    continue
                if sm_name == key[0] or sm_name.startswith(f"{key[0]}."):
                    sub_cand = _find_type_on_obj(sm_obj)
                    if sub_cand is not None:
                        found = sub_cand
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
        if act_head in ("int", "bool") and exp_head == "float":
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
        *,
        max_hops: int = 2,
    ) -> Optional[ast.expr]:
        if self.coercion_graph is None or src_sig.is_dynamic:
            return None
        dst_sig = ObjectSignature.from_slot(dst_slot, morph_mod)
        try:
            paths = self.coercion_graph.find_coercions(
                src_sig, dst_sig, max_hops=max(1, int(max_hops)), max_results=1, allow_lossy=False
            )
        except Exception:
            return None
        if not paths or not paths[0].edges:
            return None
        composed_expr: Optional[ast.expr] = None
        for edge in paths[0].edges:
            tmpl = str(get_attr(edge.morphism, "code_template", None) or "").strip()
            if "=" not in tmpl or "\n" in tmpl:
                return None
            rhs = tmpl.split("=", 1)[1].strip()
            dom_ph = f"{{{edge.domain_slot}}}"
            if dom_ph not in rhs or rhs.count("{") > 1:
                return None
            try:
                step_ast = ast.parse(rhs.replace(dom_ph, "__COERCE_ARG__"), mode="eval").body
            except SyntaxError:
                return None
            if composed_expr is None:
                composed_expr = step_ast
            else:
                composed_expr = self._substitute_expr_placeholder(step_ast, composed_expr)
        return composed_expr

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
        preserve_raw_if_unmodified: bool = False,
        function_body_locals: Sequence[str] = (),
    ) -> BidirectionalElaborationResult:
        code_src = extract_python_code_block(raw_code)
        if not code_src:
            return BidirectionalElaborationResult(
                ok=False,
                refusal_kind="SYNTAX_ERROR",
                diagnostics=["Empty candidate code output."],
            )

        # Wrap bare function body if prompt specified `function_name` and model omitted the def header
        was_wrapped_fn = False
        if function_name:
            has_target_def = False
            try:
                _pre_tree = ast.parse(code_src)
                has_target_def = any(
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function_name
                    for n in _pre_tree.body
                )
            except SyntaxError:
                has_target_def = False
            if not has_target_def:
                header = _build_def_header(function_name, function_params, function_defaults)
                dedented = textwrap.dedent(code_src)
                body_lines = ["    " + ln if ln.strip() else "" for ln in dedented.splitlines()]
                wrapped_cand = f"{header}\n" + "\n".join(body_lines)
                try:
                    ast.parse(wrapped_cand)
                    code_src = wrapped_cand
                    was_wrapped_fn = True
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
        raw_alias_origins: Dict[str, str] = {}
        imported_binds: Set[str] = set()
        unknown_targets: List[str] = []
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
                            _imp_tok = f"import:{al.name}"
                            if _imp_tok not in unknown_targets:
                                unknown_targets.append(_imp_tok)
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
                    raw_alias_origins[bind] = str(al.name or root).strip()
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
                        _imp_tok = f"import:{node.module}"
                        if _imp_tok not in unknown_targets:
                            unknown_targets.append(_imp_tok)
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
                    if node.module and al.name != "*":
                        from_mod_name = str(node.module).strip()
                        from_root_mod = from_mod_name.split(".", 1)[0].lower()
                        if (
                            from_root_mod not in self.index.core_stdlib_modules
                            and from_mod_name != "__future__"
                        ):
                            declared_in_univ = any(
                                str(get_attr(m_d, "module_name", None) or "").strip().lower() == (self.index.alias_to_module.get(from_root_mod) or from_root_mod)
                                for m_d in self.index.symbol_to_morphisms.get(al.name, ())
                            )
                            if not declared_in_univ:
                                sub_parts = from_mod_name.split(".")[1:]
                                parent_obj = self._load_runtime_module(from_root_mod, sub_parts)
                                if parent_obj is not None and not hasattr(parent_obj, al.name):
                                    # Check if al.name is a submodule under parent_obj
                                    import importlib.util as _ilu
                                    has_submod = False
                                    try:
                                        has_submod = _ilu.find_spec(f"{from_mod_name}.{al.name}") is not None
                                    except (ImportError, ValueError, ModuleNotFoundError):
                                        has_submod = False
                                    if not has_submod:
                                        unknown_targets.append(f"{from_mod_name}.{al.name}")
                                        _add_diag(
                                            "OUT_OF_UNIVERSE_SYMBOL",
                                            f"Line {node.lineno}: Unknown symbol '{al.name}' imported from '{from_mod_name}'.",
                                        )
                                        continue
                    imported_binds.add(bind)
                    if node.module and al.name != "*":
                        raw_alias_origins[bind] = f"{node.module}.{al.name}"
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
            if is_object_signature(v):
                v_sig = coerce_object_signature(v)
                if v_sig is None or v_sig.carrier.lower() in TOP_CARRIERS or v_sig.is_type_var:
                    base_env[k_s] = ObjectSignature(carrier="any", property_polymorphic=True, is_type_var=False, is_dynamic=True)
                else:
                    base_env[k_s] = v_sig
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

        stripped_shadow_imports = False
        if is_function_body:
            _shadow_names = {str(x).strip() for x in (function_body_locals or ()) if str(x).strip()} | set(base_env.keys())
            if _shadow_names:
                _kept_body: List[ast.stmt] = []
                for _st_b in tree.body:
                    if isinstance(_st_b, (ast.Import, ast.ImportFrom)):
                        _kept_aliases: List[ast.alias] = []
                        for _al in _st_b.names:
                            _bind_nm = (_al.asname or _al.name.split(".", 1)[0]).strip()
                            if _bind_nm in _shadow_names:
                                imported_binds.add(_bind_nm)
                                stripped_shadow_imports = True
                            else:
                                _kept_aliases.append(_al)
                        if _kept_aliases:
                            _st_b.names = _kept_aliases
                            _kept_body.append(_st_b)
                        continue
                    _kept_body.append(_st_b)
                tree.body = _kept_body

        # Step 4: Bidirectional Five-Axis AST Typechecking & Tier-1 Coercion Elaboration
        void_vars: Set[str] = set()
        local_funcs: Set[str] = {nd.name for nd in tree.body if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))}
        env_top: Dict[str, ObjectSignature] = dict(base_env)
        var_origin_callee: Dict[str, str] = {}

        def _get_row_schema(sig: ObjectSignature) -> Tuple[Tuple[str, ...], bool, Tuple[str, ...]]:
            pmap = dict(sig.properties or ())
            raw_k = pmap.get("schema_keys")
            keys = tuple(str(x) for x in raw_k) if isinstance(raw_k, (list, tuple)) else ()
            exact = bool(pmap.get("schema_keys_exact", False))
            raw_abs = pmap.get("absent_keys")
            absent = tuple(str(x) for x in raw_abs) if isinstance(raw_abs, (list, tuple)) else ()
            return keys, exact, absent

        def _with_row_schema(
            sig: ObjectSignature,
            present: Tuple[str, ...],
            exact: bool,
            absent: Tuple[str, ...],
        ) -> ObjectSignature:
            pmap = dict(sig.properties or ())
            dedup_p = tuple(dict.fromkeys(str(x) for x in present))
            dedup_a = tuple(dict.fromkeys(str(x) for x in absent if str(x) not in dedup_p))
            pmap["schema_keys"] = dedup_p
            pmap["schema_keys_exact"] = bool(exact)
            pmap["absent_keys"] = dedup_a
            return replace(
                sig,
                properties=tuple(sorted(pmap.items(), key=lambda kv: str(kv[0]))),
                property_polymorphic=False if (exact or dedup_p or dedup_a) else sig.property_polymorphic,
            )

        def _extract_literal_str_keys(node: Optional[ast.AST]) -> Optional[Tuple[str, ...]]:
            if node is None:
                return None
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return (node.value,)
            if isinstance(node, (ast.List, ast.Tuple)):
                out_k: List[str] = []
                for el in node.elts:
                    if not (isinstance(el, ast.Constant) and isinstance(el.value, str)):
                        return None
                    out_k.append(el.value)
                return tuple(out_k)
            if isinstance(node, ast.Dict):
                if any(k is None for k in node.keys):
                    return None
                out_dk: List[str] = []
                for k in node.keys:
                    if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                        return None
                    out_dk.append(k.value)
                return tuple(out_dk)
            return None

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
                # In-place item mutation such as df['col'] = vals updates known schema keys
                _check_expr(target.value, cur_env)
                _check_expr(target.slice, cur_env)
                if isinstance(target.value, ast.Name) and target.value.id in cur_env:
                    ins_keys = _extract_literal_str_keys(target.slice)
                    if ins_keys:
                        base_s = cur_env[target.value.id]
                        pres_k, exact_k, abs_k = _get_row_schema(base_s)
                        if exact_k or pres_k or abs_k:
                            new_pres = tuple(dict.fromkeys(list(pres_k) + list(ins_keys)))
                            new_abs = tuple(k for k in abs_k if k not in ins_keys)
                            cur_env[target.value.id] = _with_row_schema(base_s, new_pres, exact_k, new_abs)
            elif isinstance(target, ast.Attribute):
                _check_expr(target.value, cur_env)

        def _extract_const_val(node: ast.AST) -> Tuple[bool, Any]:
            try:
                return True, ast.literal_eval(node)
            except Exception:
                return False, None

        def _check_call(call_node: ast.Call, cur_env: Dict[str, ObjectSignature]) -> Tuple[ObjectSignature, List[ObjectSignature]]:
            nonlocal used_open_world, coercions_inserted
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
                if callee == "open" and callee not in imported_binds:
                    return ObjectSignature(carrier="file_handle", property_polymorphic=True, is_dynamic=True), []

                if callee not in self.index.symbol_to_morphisms and callee not in imported_binds:
                    if allow_external_open_world and allowed_l is None:
                        used_open_world = True
                        if callee not in unknown_targets:
                            unknown_targets.append(callee)
                        return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    if self.retriever is not None:
                        suggested.extend(self.retriever.suggest_for_symbol(callee, top_k=3, allowed_modules=allowed_l))
                    resolved_callee = raw_alias_origins.get(callee, callee)
                    if resolved_callee not in unknown_targets:
                        unknown_targets.append(resolved_callee)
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
                        or recv_sig.carrier.lower() in self.backend.core_carrier_names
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
                        if str(recv_sig.carrier or "").strip().lower() == "file_handle":
                            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                        used_open_world = True
                        _dyn_tok = f"dynamic.{method_name}"
                        if _dyn_tok not in unknown_targets:
                            unknown_targets.append(_dyn_tok)
                        return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    if (
                        allow_external_open_world
                        and allowed_l is None
                        and not is_module_root
                        and recv_sig is not None
                        and not recv_sig.is_dynamic
                        and recv_sig.carrier.lower() not in TOP_CARRIERS
                        and recv_sig.module
                    ):
                        cls_obj = self._resolve_runtime_class(recv_sig.module, recv_sig.carrier)
                        if cls_obj is None:
                            mod_l = recv_sig.module.lower()
                            loaded_any = False
                            for orig_p in raw_alias_origins.values():
                                orig_s = str(orig_p or "").strip()
                                if orig_s and (orig_s.lower() == mod_l or orig_s.lower().startswith(f"{mod_l}.")):
                                    if self._load_runtime_module(orig_s) is not None:
                                        loaded_any = True
                            if loaded_any:
                                self._runtime_cls_cache.pop((mod_l, recv_sig.carrier), None)
                                cls_obj = self._resolve_runtime_class(recv_sig.module, recv_sig.carrier)
                        if cls_obj is not None and callable(getattr(cls_obj, method_name, None)):
                            rt_params = self._resolve_runtime_callable_params(
                                recv_sig.module, cls_obj.__name__, method_name
                            )
                            if rt_params is not None:
                                accepts_var_kw, valid_kw_names = rt_params
                                if not accepts_var_kw and valid_kw_names:
                                    for kw_name in kw_sigs:
                                        if kw_name and kw_name not in valid_kw_names:
                                            _add_diag(
                                                "UNKNOWN_KEYWORD_ARGUMENT",
                                                f"Line {call_node.lineno}: Unknown keyword argument '{kw_name}' for '{cls_obj.__name__}.{method_name}'.",
                                            )
                            used_open_world = True
                            _cls_tok = f"{recv_sig.module}.{cls_obj.__name__}.{method_name}"
                            if _cls_tok not in unknown_targets:
                                unknown_targets.append(_cls_tok)
                            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    if (
                        allow_external_open_world
                        and allowed_l is None
                        and is_module_root
                        and root_alias
                    ):
                        origin_mod = str(
                            raw_alias_origins.get(root_alias)
                            or alias_to_mod.get(root_alias)
                            or root_alias
                        ).strip()
                        sub_parts = tuple(dotted[1:]) if dotted and len(dotted) > 1 else ()
                        mod_obj = self._load_runtime_module(origin_mod, sub_parts)
                        if mod_obj is None and sub_parts:
                            try:
                                mod_obj = importlib.import_module(".".join([origin_mod] + list(sub_parts)))
                            except Exception as _sw_exc:
                                _log_swallowed(_strata_mod_logger, "bidirectional_elaborator:submod", _sw_exc)
                                mod_obj = None
                        target_fn = getattr(mod_obj, method_name, None) if mod_obj is not None else None
                        if target_fn is not None and callable(target_fn):
                            try:
                                sig_obj = inspect.signature(target_fn)
                                accepts_var_kw = any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD
                                    for p in sig_obj.parameters.values()
                                )
                                valid_kw_names = {
                                    p_name
                                    for p_name, p in sig_obj.parameters.items()
                                    if p.kind in (
                                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                        inspect.Parameter.KEYWORD_ONLY,
                                    )
                                }
                                if not accepts_var_kw and valid_kw_names:
                                    qual_lbl = ".".join([origin_mod] + list(sub_parts) + [method_name])
                                    for kw_name in kw_sigs:
                                        if kw_name and kw_name not in valid_kw_names:
                                            _add_diag(
                                                "UNKNOWN_KEYWORD_ARGUMENT",
                                                f"Line {call_node.lineno}: Unknown keyword argument '{kw_name}' for '{qual_lbl}'.",
                                            )
                            except (ValueError, TypeError):
                                pass
                            used_open_world = True
                            _mod_tok = ".".join([origin_mod] + list(sub_parts) + [method_name])
                            if _mod_tok not in unknown_targets:
                                unknown_targets.append(_mod_tok)
                            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    # J2-E1 deterministic local AST repair: unique normalized or ED==1 method on concrete typed receiver
                    if (
                        not is_module_root
                        and isinstance(call_node.func, ast.Attribute)
                        and recv_sig is not None
                        and not recv_sig.is_dynamic
                        and recv_sig.carrier.lower() not in TOP_CARRIERS
                        and self.index is not None
                    ):
                        compat_methods: Dict[str, List[Any]] = {}
                        for _sym_k, _ms_k in (self.index.symbol_to_morphisms or {}).items():
                            if "." in _sym_k or not _sym_k.isidentifier():
                                continue
                            _hits_k: List[Any] = []
                            for _m_k in _ms_k:
                                _mod_k = str(get_attr(_m_k, "module_name", None) or "").strip().lower()
                                if allowed_l is not None and _mod_k not in allowed_l:
                                    continue
                                _rs_k = self._method_receiver_slot_for_symbol(_m_k, _sym_k)
                                if _rs_k is None:
                                    continue
                                _rc_k = str(get_attr(_rs_k, "carrier", "any") or "any").strip()
                                if self._carriers_compatible(recv_sig, _rc_k):
                                    _hits_k.append(_m_k)
                            if _hits_k:
                                compat_methods[_sym_k] = _hits_k
                        _matched_m_name: Optional[str] = None
                        if compat_methods:
                            _m_norm = method_name.lower().replace("_", "")
                            _ci_hits = [s for s in compat_methods if s.lower().replace("_", "") == _m_norm]
                            if len(_ci_hits) == 1:
                                _matched_m_name = _ci_hits[0]
                            else:
                                _m_dists = sorted(
                                    (_levenshtein(method_name.lower(), s.lower()), s) for s in compat_methods
                                )
                                if _m_dists and _m_dists[0][0] == 1 and (
                                    len(_m_dists) == 1 or _m_dists[0][0] < _m_dists[1][0]
                                ):
                                    _matched_m_name = _m_dists[0][1]
                        if _matched_m_name is not None:
                            call_node.func.attr = _matched_m_name
                            coercions_inserted += 1
                            return _check_call_against_morphisms(
                                call_node,
                                _matched_m_name,
                                recv_sig,
                                compat_methods[_matched_m_name],
                                arg_sigs,
                                kw_sigs,
                                cur_env,
                            )
                    q_label = ".".join(dotted + [method_name]) if dotted else f".{method_name}"
                    if is_module_root and root_alias and root_alias in raw_alias_origins:
                        res_q = ".".join([raw_alias_origins[root_alias]] + list(dotted[1:]) + [method_name])
                    elif is_module_root and root_alias and alias_to_mod.get(root_alias) not in (None, "", "__external__"):
                        res_q = ".".join([alias_to_mod[root_alias]] + list(dotted[1:]) + [method_name])
                    elif (
                        not is_module_root
                        and recv_sig is not None
                        and not recv_sig.is_dynamic
                        and recv_sig.carrier.lower() not in TOP_CARRIERS
                        and recv_sig.module
                    ):
                        res_q = f"{recv_sig.module}.{recv_sig.carrier}.{method_name}"
                    else:
                        res_q = q_label
                    if res_q and res_q not in unknown_targets:
                        unknown_targets.append(res_q)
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
            nonlocal coercions_inserted, used_open_world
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
                elif (
                    isinstance(call_node.func, ast.Attribute)
                    and isinstance(call_node.func.value, ast.Name)
                    and call_node.func.value.id.lower() in self.index.alias_to_module
                ):
                    mod_alias_nm = call_node.func.value.id
                    if allow_external_open_world:
                        used_open_world = True
                        unknown_targets.append(f"{self.index.alias_to_module[mod_alias_nm.lower()]}.{sym_name}")
                        return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []
                    _add_diag(
                        "OUT_OF_UNIVERSE_SYMBOL",
                        f"Line {call_node.lineno}: Unknown module-level callable '{mod_alias_nm}.{sym_name}'.",
                    )
                    return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True), []

            # Check declarative deprecated/unsupported API replacement across all surviving candidates
            if cands:
                dep_reps = [
                    str(get_attr(m_dep, "deprecated_replacement", None) or "").strip()
                    for m_dep in cands
                ]
                if all(dep_reps):
                    _add_diag(
                        "DEPRECATED_API_USE",
                        f"Line {call_node.lineno}: '{sym_name}' is deprecated or unsupported by downstream APIs; use '{dep_reps[0]}' instead.",
                    )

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
                def _pos_mismatch_count(morph_obj: Any) -> int:
                    nd_items_p = _non_recv_dom_items(morph_obj)
                    mm = 0
                    for i_p in range(min(n_pos_args, len(nd_items_p))):
                        if i_p < len(arg_sigs):
                            a_s = arg_sigs[i_p]
                            sv_p = nd_items_p[i_p][1]
                            p_c = str(get_attr(sv_p, "carrier", None) or "any").strip()
                            if not a_s.is_dynamic and a_s.carrier.lower() not in TOP_CARRIERS:
                                if not self._carriers_compatible(a_s, p_c):
                                    mm += 1
                    return mm

                narrowed = list(cands)
                if non_none_kw:
                    kw_sub = [
                        m for m in narrowed
                        if isinstance(get_attr(m, "domain", {}), dict)
                        and non_none_kw.issubset(set(get_attr(m, "domain", {}).keys()))
                    ]
                    if kw_sub:
                        min_mm_all = min(_pos_mismatch_count(m) for m in narrowed)
                        min_mm_kw = min(_pos_mismatch_count(m) for m in kw_sub)
                        if min_mm_kw <= min_mm_all:
                            narrowed = kw_sub
                if len(narrowed) > 1:
                    scored_cands: List[Tuple[Tuple[int, int, int, int, int, int], Any]] = []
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
                        arity_miss = 1 if (unmatched_req > 0 or arity_deficit > 0) else 0
                        pos_mismatch_cnt = _pos_mismatch_count(m)
                        explicit_none_ov = len(explicit_none_kw & nd_keys)
                        extra_unmatched = len(nd_keys - pos_matched - (non_none_kw & nd_keys))
                        scored_cands.append(
                            ((arity_miss, pos_mismatch_cnt, arity_deficit, unmatched_req, explicit_none_ov, extra_unmatched), m)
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
                base_slots = [
                    (str(sk_c), sv_c)
                    for sk_c, sv_c in cm_dom.items()
                    if not (
                        (recv_slot_obj is not None and sv_c is recv_slot_obj)
                        or (recv_sig is not None and cm_prim is not None and str(sk_c) == str(cm_prim))
                    )
                ]
                # Align positional slot order with the actual call inside `code_template`
                # and widen wrapped sequence literals (e.g. `pd.concat([{df1}, {df2}])`).
                raw_tpl = str(get_attr(cm_obj, "code_template", None) or "").strip()
                if raw_tpl and sym_name and f"{sym_name}(" in raw_tpl:
                    try:
                        slot_names_in_dom = {sk_b for sk_b, _ in base_slots}
                        _sentinel_prefix = "__STRATA_SLOT__"
                        safe_tpl = re.sub(
                            r"\{([A-Za-z_][A-Za-z0-9_]*)\}",
                            lambda m_s: f"{_sentinel_prefix}{m_s.group(1)}",
                            raw_tpl,
                        )
                        tpl_tree = ast.parse(safe_tpl)
                        matched_call: Optional[ast.Call] = None
                        for nd_t in ast.walk(tpl_tree):
                            if isinstance(nd_t, ast.Call):
                                fn_t = nd_t.func
                                fn_name_t = (
                                    fn_t.id
                                    if isinstance(fn_t, ast.Name)
                                    else (fn_t.attr if isinstance(fn_t, ast.Attribute) else "")
                                )
                                if fn_name_t == sym_name:
                                    matched_call = nd_t
                                    break
                        if matched_call is not None and matched_call.args:
                            dom_map_b = dict(base_slots)
                            ordered_slots: List[Tuple[str, Any]] = []
                            used_keys: Set[str] = set()
                            for arg_t in matched_call.args:
                                if isinstance(arg_t, ast.Name) and arg_t.id.startswith(_sentinel_prefix):
                                    s_key = arg_t.id[len(_sentinel_prefix) :]
                                    if s_key in slot_names_in_dom and s_key not in used_keys:
                                        ordered_slots.append((s_key, dom_map_b[s_key]))
                                        used_keys.add(s_key)
                                elif isinstance(arg_t, (ast.List, ast.Tuple)) and arg_t.elts:
                                    el_keys = [
                                        el_t.id[len(_sentinel_prefix) :]
                                        for el_t in arg_t.elts
                                        if isinstance(el_t, ast.Name) and el_t.id.startswith(_sentinel_prefix)
                                    ]
                                    first_k = next((ek for ek in el_keys if ek in slot_names_in_dom), None)
                                    if first_k is not None:
                                        orig_sv = dom_map_b[first_k]
                                        seq_proxy = type(
                                            "_SeqWrappedSlot",
                                            (),
                                            {
                                                "carrier": "Union[list, tuple, sequence]",
                                                "value_class": get_attr(orig_sv, "value_class", "data"),
                                                "enum_values": None,
                                                "invariants": (),
                                                "unit": None,
                                                "required": get_attr(orig_sv, "required", True),
                                                "default_value": None,
                                            },
                                        )()
                                        ordered_slots.append((f"[{','.join(el_keys)}]", seq_proxy))
                                        used_keys.update(el_keys)
                            if ordered_slots:
                                for sk_b, sv_b in base_slots:
                                    if sk_b not in used_keys:
                                        ordered_slots.append((sk_b, sv_b))
                                return ordered_slots
                    except Exception:
                        pass
                return base_slots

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
                    def _tpl_accepts_varkw(cm_obj: Any) -> bool:
                        if bool(get_attr(cm_obj, "accepts_kwargs", False)):
                            return True
                        raw_tpl = str(get_attr(cm_obj, "code_template", None) or "")
                        if "**" not in raw_tpl:
                            return False
                        try:
                            masked_tpl = _mask_template_placeholders(raw_tpl)
                            t_ast = ast.parse(masked_tpl)
                            for nd_k in ast.walk(t_ast):
                                if isinstance(nd_k, ast.Call) and any(k.arg is None for k in nd_k.keywords):
                                    return True
                                if isinstance(nd_k, ast.arguments) and nd_k.kwarg is not None:
                                    return True
                        except SyntaxError:
                            return False
                        return False

                    cand_accepts_varkw = any(_tpl_accepts_varkw(cm) for cm in cands)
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
                            existing_kws = {k.arg for k in call_node.keywords if k.arg and k is not kw}
                            avail_kws = sorted(k for k in valid_kws if k not in existing_kws)
                            patched_kw: Optional[str] = None
                            if avail_kws:
                                ci_kw = [k for k in avail_kws if k.lower() == kw.arg.lower()]
                                if len(ci_kw) == 1:
                                    patched_kw = ci_kw[0]
                                else:
                                    kw_dists = sorted(
                                        (_levenshtein(kw.arg.lower(), k.lower()), k) for k in avail_kws
                                    )
                                    if kw_dists and kw_dists[0][0] <= 2 and (
                                        len(kw_dists) == 1 or kw_dists[0][0] < kw_dists[1][0]
                                    ):
                                        patched_kw = kw_dists[0][1]
                            if patched_kw is not None:
                                kw.arg = patched_kw
                                coercions_inserted += 1
                                continue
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
                elif (
                    isinstance(call_node.func, ast.Attribute)
                    and isinstance(call_node.func.value, ast.Subscript)
                    and isinstance(call_node.func.value.value, ast.Name)
                    and recv_sig is not None
                    and not recv_sig.is_dynamic
                    and recv_sig.carrier.lower() not in TOP_CARRIERS
                ):
                    try:
                        _sub_k_ip = f"__sub__:{ast.unparse(call_node.func.value)}"
                        if _sub_k_ip not in cur_env:
                            cur_env[_sub_k_ip] = recv_sig
                        in_place_vars.add(_sub_k_ip)
                    except Exception:
                        pass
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

            # Closed-universe linear resource acquire/release tracking
            if not allow_external_open_world and cands:
                nonlocal last_call_acquire_info
                if any(
                    isinstance(get_attr(cm_r, "domain", None), dict)
                    and any(
                        str(get_attr(sv_r, "resource_mode", "") or "").strip().lower() == "release"
                        for sv_r in (get_attr(cm_r, "domain", {}) or {}).values()
                    )
                    for cm_r in cands
                ):
                    if isinstance(call_node.func, ast.Attribute) and isinstance(call_node.func.value, ast.Name):
                        released_linear_vars.add(call_node.func.value.id)
                    for a_r in call_node.args:
                        if isinstance(a_r, ast.Name):
                            released_linear_vars.add(a_r.id)
                    for kw_r in call_node.keywords:
                        if isinstance(kw_r.value, ast.Name):
                            released_linear_vars.add(kw_r.value.id)
                acq_all = True
                acq_mod = ""
                acq_car = ""
                for cm_a in cands:
                    cod_a = get_attr(cm_a, "codomain", {}) or {}
                    prim_a = get_attr(cm_a, "primary_codomain_slot", None)
                    slot_a = cod_a.get(prim_a) if (isinstance(cod_a, dict) and prim_a in cod_a) else (
                        next(iter(cod_a.values()), None) if isinstance(cod_a, dict) and cod_a else None
                    )
                    if slot_a is None or str(get_attr(slot_a, "resource_mode", "") or "").strip().lower() != "acquire":
                        acq_all = False
                        break
                    if not acq_mod:
                        acq_mod = str(get_attr(cm_a, "module_name", None) or "").strip()
                        acq_car = str(get_attr(slot_a, "carrier", "resource") or "resource").strip()
                if acq_all and acq_car:
                    last_call_acquire_info = (call_node.lineno, acq_mod, acq_car)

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

            def _apply_row_effects(res_sig: ObjectSignature) -> ObjectSignature:
                row_cands = [m for m in cands if str(get_attr(m, "row_effect", None) or "").strip()]
                if not row_cands:
                    return res_sig
                kw_nodes: Dict[str, ast.AST] = {kw.arg: kw.value for kw in call_node.keywords if kw.arg}
                # Check explicit errors='ignore' kwarg
                errors_ignore = False
                if "errors" in kw_nodes:
                    ok_er, er_v = _extract_const_val(kw_nodes["errors"])
                    if ok_er and str(er_v).strip().lower() == "ignore":
                        errors_ignore = True
                inplace_flag = False
                if "inplace" in kw_nodes:
                    ok_ip, ip_v = _extract_const_val(kw_nodes["inplace"])
                    if ok_ip and bool(ip_v):
                        inplace_flag = True
                axis_is_col = False
                if "columns" in kw_nodes:
                    axis_is_col = True
                elif "axis" in kw_nodes:
                    ok_ax, ax_v = _extract_const_val(kw_nodes["axis"])
                    if ok_ax and (ax_v == 1 or str(ax_v).strip().lower() == "columns"):
                        axis_is_col = True

                m_re = row_cands[0]
                re_kind = str(get_attr(m_re, "row_effect", "") or "").strip().lower()
                re_slots = tuple(str(x) for x in (get_attr(m_re, "row_key_slots", ()) or ()))
                recv_name_r = (
                    call_node.func.value.id
                    if isinstance(call_node.func, ast.Attribute) and isinstance(call_node.func.value, ast.Name)
                    else None
                )
                recv_label = recv_name_r or sym_name

                if re_kind == "construct_from_keys":
                    found_keys: Optional[Tuple[str, ...]] = None
                    if "columns" in kw_nodes:
                        found_keys = _extract_literal_str_keys(kw_nodes["columns"])
                    if found_keys is None and "data" in kw_nodes:
                        found_keys = _extract_literal_str_keys(kw_nodes["data"])
                    if found_keys is None and call_node.args:
                        found_keys = _extract_literal_str_keys(call_node.args[0])
                    if found_keys is not None:
                        return _with_row_schema(res_sig, found_keys, True, ())
                    return res_sig

                if recv_sig is None:
                    return res_sig
                pres_k, exact_k, abs_k = _get_row_schema(recv_sig)
                if not exact_k and not pres_k and not abs_k:
                    return res_sig

                def _slot_key_nodes() -> List[ast.AST]:
                    out_n: List[ast.AST] = []
                    for rs in re_slots:
                        if rs in kw_nodes:
                            out_n.append(kw_nodes[rs])
                    if not out_n and call_node.args:
                        out_n.append(call_node.args[0])
                    return out_n

                if re_kind == "drop_keys":
                    if not axis_is_col:
                        return _with_row_schema(res_sig, pres_k, exact_k, abs_k)
                    dropped: List[str] = []
                    for kn in _slot_key_nodes():
                        ks = _extract_literal_str_keys(kn)
                        if ks:
                            dropped.extend(ks)
                    if not dropped:
                        return _with_row_schema(res_sig, pres_k, exact_k, abs_k)
                    if not errors_ignore:
                        for k in dropped:
                            if k in abs_k:
                                _add_diag(
                                    "SCHEMA_KEY_MISMATCH",
                                    f"Line {call_node.lineno}: Key {k!r} was previously removed and is provably absent from '{recv_label}'.",
                                )
                            elif exact_k and k not in pres_k:
                                _add_diag(
                                    "SCHEMA_KEY_MISMATCH",
                                    f"Line {call_node.lineno}: Key {k!r} is not present in exact schema keys {pres_k} of '{recv_label}'.",
                                )
                    new_pres = tuple(k for k in pres_k if k not in dropped)
                    new_abs = tuple(dict.fromkeys(list(abs_k) + dropped))
                    if inplace_flag and recv_name_r and recv_name_r in cur_env:
                        cur_env[recv_name_r] = _with_row_schema(cur_env[recv_name_r], new_pres, exact_k, new_abs)
                    return _with_row_schema(res_sig, new_pres, exact_k, new_abs)

                if re_kind == "require_keys":
                    for kn in _slot_key_nodes():
                        ks = _extract_literal_str_keys(kn)
                        if not ks:
                            continue
                        for k in ks:
                            if k in abs_k:
                                _add_diag(
                                    "SCHEMA_KEY_MISMATCH",
                                    f"Line {call_node.lineno}: Key {k!r} was previously removed and is provably absent from '{recv_label}'.",
                                )
                            elif exact_k and k not in pres_k:
                                _add_diag(
                                    "SCHEMA_KEY_MISMATCH",
                                    f"Line {call_node.lineno}: Key {k!r} is not present in exact schema keys {pres_k} of '{recv_label}'.",
                                )
                    return _with_row_schema(res_sig, pres_k, exact_k, abs_k)

                return res_sig

            if is_bare_chained_ctor:
                uninit_ts = f"{primary_mod_m}::uninitialized" if primary_mod_m else "uninitialized"
                return (
                    _apply_row_effects(
                        ObjectSignature(
                            carrier=(cod_cars[0] if len(cod_cars) == 1 else "any"),
                            typestate=uninit_ts,
                            module=primary_mod_m,
                            is_dynamic=False,
                        )
                    ),
                    multi_sigs,
                )
            if len(cod_cars) == 1 and cod_sigs:
                return _apply_row_effects(cod_sigs[0]), multi_sigs
            if len(multi_sigs) >= 2:
                return ObjectSignature(carrier="tuple", property_polymorphic=True), multi_sigs
            return _apply_row_effects(ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)), multi_sigs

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
                            orig_mod_target = raw_alias_origins.get(dotted[0], mod_target)
                            parent_obj = self._load_runtime_module(orig_mod_target, dotted[1:-1])
                            if parent_obj is None and orig_mod_target != mod_target:
                                parent_obj = self._load_runtime_module(mod_target, dotted[1:-1])
                            if parent_obj is not None and not hasattr(parent_obj, expr.attr):
                                res_attr = ".".join([raw_alias_origins.get(dotted[0], mod_target)] + list(dotted[1:]))
                                if res_attr and res_attr not in unknown_targets:
                                    unknown_targets.append(res_attr)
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
                if isinstance(expr.value, ast.Name):
                    try:
                        _sub_k_rd = f"__sub__:{ast.unparse(expr)}"
                        if _sub_k_rd in cur_env:
                            return cur_env[_sub_k_rd]
                    except Exception:
                        pass
                if isinstance(expr.slice, ast.Slice):
                    return base_sig
                if (
                    str(base_sig.typestate or "").lower().endswith("::grouped")
                    or parse_carrier(base_sig.carrier).head.lower().endswith("groupby")
                ):
                    return base_sig
                # Project domain element carrier when subscripting Union[Elem, ndarray/list/tuple/dict]
                _b_car_s = str(base_sig.carrier or "").strip()
                if _b_car_s.startswith("Union[") and _b_car_s.endswith("]"):
                    _u_inner = _b_car_s[6:-1]
                    _u_parts = [p.strip() for p in _u_inner.split(",") if p.strip()]
                    _container_heads = {"ndarray", "array-like", "list", "tuple", "sequence", "iterable", "any", "object"}
                    _elem_parts = [p for p in _u_parts if parse_carrier(p).head.lower() not in _container_heads]
                    if len(_elem_parts) == 1:
                        return self._sig_for_carrier(_elem_parts[0])
                # Preserve element carrier for generic parameterized containers (e.g. list[T], tuple[T, ...])
                _parsed_sub = parse_carrier(_b_car_s)
                if _parsed_sub.head.lower() in ("list", "tuple", "sequence", "dict", "mapping") and _parsed_sub.args:
                    _el_arg = _parsed_sub.args[-1] if _parsed_sub.head.lower() in ("dict", "mapping") else _parsed_sub.args[0]
                    _el_arg_s = str(getattr(_el_arg, "head", _el_arg) or "").strip()
                    if _el_arg_s and _el_arg_s.lower() not in ("...", "any", "object"):
                        return self._sig_for_carrier(str(_el_arg))
                pres_k, exact_k, abs_k = _get_row_schema(base_sig)
                if exact_k or pres_k or abs_k:
                    sub_keys = _extract_literal_str_keys(expr.slice)
                    if sub_keys:
                        base_label = expr.value.id if isinstance(expr.value, ast.Name) else base_sig.carrier
                        for k in sub_keys:
                            if k in abs_k:
                                _add_diag(
                                    "SCHEMA_KEY_MISMATCH",
                                    f"Line {getattr(expr, 'lineno', 0)}: Key {k!r} was previously removed and is provably absent from '{base_label}'.",
                                )
                            elif exact_k and k not in pres_k:
                                _add_diag(
                                    "SCHEMA_KEY_MISMATCH",
                                    f"Line {getattr(expr, 'lineno', 0)}: Key {k!r} is not present in exact schema keys {pres_k} of '{base_label}'.",
                                )
                        if isinstance(expr.slice, (ast.List, ast.Tuple)):
                            return _with_row_schema(base_sig, sub_keys, True, ())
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
                dict_keys = _extract_literal_str_keys(expr)
                if dict_keys is not None:
                    return _with_row_schema(self._sig_for_carrier("dict"), dict_keys, True, ())
                return self._sig_for_carrier("dict")
            if isinstance(expr, ast.UnaryOp):
                o_sig = _check_expr(expr.operand, cur_env)
                if isinstance(expr.op, ast.Not):
                    return self._sig_for_carrier("bool")
                return o_sig
            if isinstance(expr, ast.BinOp):
                l_sig = _check_expr(expr.left, cur_env)
                r_sig = _check_expr(expr.right, cur_env)
                if (
                    isinstance(expr.op, (ast.Add, ast.Sub, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow))
                    and not l_sig.is_dynamic
                    and not r_sig.is_dynamic
                ):
                    l_h = parse_carrier(l_sig.carrier).head.lower()
                    r_h = parse_carrier(r_sig.carrier).head.lower()
                    _scalar_num = {"int", "float", "bool", "complex"}
                    _non_vec_coll = {"list", "tuple", "dict", "set", "str"}
                    if (l_h in _scalar_num and r_h in _non_vec_coll) or (r_h in _scalar_num and l_h in _non_vec_coll):
                        _add_diag(
                            "TYPE_MISMATCH",
                            f"Line {getattr(expr, 'lineno', 0)}: Operator is unsupported between '{l_sig.carrier}' and '{r_sig.carrier}' (convert sequence to a numeric array first).",
                        )
                vec_heads_b = getattr(self.index, "vectorized_broadcast_carriers", None) or set()
                if vec_heads_b:
                    l_is_vec = not l_sig.is_dynamic and l_sig.carrier.lower() not in TOP_CARRIERS and parse_carrier(l_sig.carrier).head.lower() in vec_heads_b
                    r_is_vec = not r_sig.is_dynamic and r_sig.carrier.lower() not in TOP_CARRIERS and parse_carrier(r_sig.carrier).head.lower() in vec_heads_b
                    if r_is_vec and not l_is_vec:
                        return r_sig
                    if l_is_vec:
                        return l_sig
                if l_sig.carrier.lower() not in TOP_CARRIERS and not l_sig.is_dynamic:
                    return l_sig
                return r_sig
            if isinstance(expr, (ast.BoolOp, ast.Compare)):
                vec_heads = getattr(self.index, "vectorized_broadcast_carriers", None) or set()
                if isinstance(expr, ast.BoolOp):
                    op_sigs = [_check_expr(v, cur_env) for v in expr.values]
                else:
                    op_sigs = [_check_expr(expr.left, cur_env)]
                    for cmp_n in expr.comparators:
                        op_sigs.append(_check_expr(cmp_n, cur_env))
                if vec_heads:
                    for _osig in op_sigs:
                        if not _osig.is_dynamic and _osig.carrier.lower() not in TOP_CARRIERS:
                            _oh = parse_carrier(_osig.carrier).head.lower()
                            if _oh in vec_heads:
                                return ObjectSignature(
                                    carrier=_osig.carrier,
                                    properties=(("dtype", "bool"),),
                                    property_polymorphic=True,
                                    is_dynamic=False,
                                )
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
            if isinstance(expr, ast.NamedExpr):
                val_sig = _check_expr(expr.value, cur_env)
                if isinstance(expr.target, ast.Name):
                    cur_env[expr.target.id] = val_sig
                return val_sig
            if isinstance(expr, ast.Await):
                return _check_expr(expr.value, cur_env)
            if isinstance(expr, ast.Yield):
                if expr.value is not None:
                    _check_expr(expr.value, cur_env)
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
            if isinstance(expr, ast.YieldFrom):
                _check_expr(expr.value, cur_env)
                return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
            return ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)

        return_observations: List[Tuple[int, Optional[ast.expr], Optional[ObjectSignature], List[Optional[ObjectSignature]], bool]] = []
        acquired_linear_vars: Dict[str, Tuple[int, str, str]] = {}
        released_linear_vars: Set[str] = set()
        last_call_acquire_info: Optional[Tuple[int, str, str]] = None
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
                    for tgt in st.targets:
                        for t_nm in check_input_var_clobber(
                            _collect_target_var_names(tgt),
                            st.value,
                            protected_inputs=protected_inputs,
                            shadowed_set=shadowed_set,
                            read_inputs=read_inputs,
                            in_place_target=in_place_target,
                            all_protected_for_clobber=all_protected_for_clobber,
                            collect_load_names=_collect_load_names,
                            is_pure_fixture_rhs=_is_pure_fixture_rhs,
                        ):
                            _add_diag(
                                "INPUT_VAR_CLOBBERED",
                                f"Line {st.lineno}: Overwrites pre-bound input variable '{t_nm}' before reading it. "
                                f"Do not re-initialize '{t_nm}' with example data; use '{t_nm}' directly.",
                            )
                    if isinstance(st.value, ast.Call):
                        last_call_acquire_info = None
                        prim_sig, multi_sigs = _check_call(st.value, cur_env)
                        _acq_hit = last_call_acquire_info
                        last_call_acquire_info = None
                    else:
                        prim_sig = _check_expr(st.value, cur_env)
                        multi_sigs = []
                        _acq_hit = None
                    for tgt in st.targets:
                        _bind_target_names(tgt, prim_sig, cur_env, rhs_multi=multi_sigs)
                        if isinstance(tgt, ast.Name):
                            if not allow_external_open_world and _acq_hit is not None:
                                acquired_linear_vars[tgt.id] = _acq_hit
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
                        for t_nm in check_input_var_clobber(
                            _collect_target_var_names(st.target),
                            st.value,
                            protected_inputs=protected_inputs,
                            shadowed_set=shadowed_set,
                            read_inputs=read_inputs,
                            in_place_target=in_place_target,
                            all_protected_for_clobber=all_protected_for_clobber,
                            collect_load_names=_collect_load_names,
                            is_pure_fixture_rhs=_is_pure_fixture_rhs,
                        ):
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
                elif isinstance(st, ast.ClassDef):
                    for dec in st.decorator_list:
                        _check_expr(dec, cur_env)
                    for base_e in st.bases:
                        _check_expr(base_e, cur_env)
                    for kw_b in st.keywords:
                        _check_expr(kw_b.value, cur_env)
                    cls_env = dict(cur_env)
                    _check_block(st.body, cls_env, inside_target_fn=False, shadowed_params=shadowed_params)
                    cur_env[st.name] = ObjectSignature(carrier=st.name, property_polymorphic=True, is_dynamic=True)
                elif isinstance(st, ast.Delete):
                    for tgt_d in st.targets:
                        _check_expr(tgt_d, cur_env)
                        if isinstance(tgt_d, ast.Subscript) and isinstance(tgt_d.value, ast.Name) and tgt_d.value.id in cur_env:
                            del_ks = _extract_literal_str_keys(tgt_d.slice)
                            if del_ks:
                                b_s = cur_env[tgt_d.value.id]
                                p_k, e_k, a_k = _get_row_schema(b_s)
                                new_p = tuple(k for k in p_k if k not in del_ks)
                                new_a = tuple(dict.fromkeys(list(a_k) + list(del_ks)))
                                cur_env[tgt_d.value.id] = _with_row_schema(b_s, new_p, e_k, new_a)
                elif isinstance(st, ast.Match):
                    _check_expr(st.subject, cur_env)
                    for mc in st.cases:
                        case_env = dict(cur_env)
                        if mc.guard is not None:
                            _check_expr(mc.guard, case_env)
                        _check_block(mc.body, case_env, inside_target_fn=inside_target_fn, shadowed_params=shadowed_params)
                elif hasattr(ast, "TryStar") and isinstance(st, ast.TryStar):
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
                    fn_body_locals_set = {str(x).strip() for x in (function_body_locals or ()) if str(x).strip()}
                    if is_tgt and is_function_body and fn_param_names:
                        base_keys = {k for k in base_env if k not in fn_param_names and k not in fn_body_locals_set}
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
        stripped_redundant_drops = False
        stripped_demo_stmts = False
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
        if strip_pure_fixture_clobbers and env_top:
            tree.body, d_mod = _strip_redundant_absent_key_drops(tree.body, env_top)
            stripped_redundant_drops = stripped_redundant_drops or d_mod
            for nd in tree.body:
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not function_name or nd.name == function_name
                ):
                    nd.body, fn_d_mod = _strip_redundant_absent_key_drops(nd.body, env_top)
                    stripped_redundant_drops = stripped_redundant_drops or fn_d_mod
        if function_name and allow_external_open_world:
            tree.body, stripped_demo_stmts = _strip_trailing_function_demo_stmts(tree.body, function_name)

        _check_block(tree.body, env_top, inside_target_fn=False, shadowed_params=set())

        if not allow_external_open_world and acquired_linear_vars:
            returned_names: Set[str] = set()
            for _r_ln, _r_val, _r_s, _r_els, _r_g in return_observations:
                if _r_val is not None:
                    for _nd_ret in ast.walk(_r_val):
                        if isinstance(_nd_ret, ast.Name):
                            returned_names.add(_nd_ret.id)
            for _v_acq, (_ln_acq, _mod_acq, _car_acq) in acquired_linear_vars.items():
                if _v_acq not in released_linear_vars and _v_acq not in returned_names:
                    _add_diag(
                        "UNCLOSED_RESOURCE",
                        f"Line {_ln_acq}: Linear resource '{_v_acq}' ({_car_acq}) acquired from '{_mod_acq}' is never released/closed.",
                    )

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
                        exp_branches = [
                            b.strip()
                            for b in (_split_union_carriers(str(exp_spec)) or [str(exp_spec)])
                            if b.strip()
                        ]
                        act_branches = [
                            b.strip()
                            for b in (_split_union_carriers(str(act_s.carrier)) or [str(act_s.carrier)])
                            if b.strip()
                        ]
                        for br_clean in exp_branches:
                            if br_clean.lower() in ("none", "nonetype"):
                                if act_s.carrier.lower() in ("none", "nonetype"):
                                    return True
                                continue
                            if self._carriers_compatible(act_s, br_clean):
                                return True
                        if len(act_branches) >= 2:
                            for ab in act_branches:
                                if ab.lower() in ("none", "nonetype"):
                                    continue
                                act_branch_sig = replace(act_s, carrier=ab)
                                for br_clean in exp_branches:
                                    if br_clean.lower() in ("none", "nonetype"):
                                        continue
                                    if self._carriers_compatible(act_branch_sig, br_clean):
                                        return True
                        return False

                    exp_arity = expected_return_arity or (len(expected_return_carriers) if len(expected_return_carriers) >= 2 else None)
                    has_non_guard_return = any(not is_g for *_r, is_g in return_observations)
                    has_non_none_for_idx: Dict[int, bool] = {}
                    if non_none_exp:
                        for idx_e, exp_c in enumerate(expected_return_carriers):
                            for _rl, _rv, _rs, r_els, _ig in return_observations:
                                if idx_e < len(r_els) and r_els[idx_e] is not None:
                                    el_s = r_els[idx_e]
                                    if el_s.carrier.lower() not in ("none", "nonetype") and (
                                        el_s.is_dynamic
                                        or el_s.carrier.lower() in TOP_CARRIERS
                                        or _carrier_matches_expected(el_s, str(exp_c))
                                    ):
                                        has_non_none_for_idx[idx_e] = True
                                        break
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
                                exp_branches = [br.strip().lower() for br in _split_union_carriers(str(exp_c))]
                                if not any(br not in ("", "none", "nonetype") for br in exp_branches):
                                    continue
                                if idx_e >= len(r_elems) or r_elems[idx_e] is None:
                                    continue
                                act_s = r_elems[idx_e]
                                assert act_s is not None
                                exp_allows_none = any(br in ("none", "nonetype") for br in exp_branches)
                                if act_s.carrier.lower() in ("none", "nonetype") and (
                                    exp_allows_none
                                    or (is_guard and has_non_guard_return)
                                    or (len(return_observations) >= 2 and has_non_none_for_idx.get(idx_e, False))
                                ):
                                    continue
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
                unknown_symbols=tuple(dict.fromkeys(unknown_targets)),
            )

        added_future_annotations = False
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
                added_future_annotations = True

        if not is_function_body:
            _partition_module_headers(tree)

        if (
            preserve_raw_if_unmodified
            and not was_wrapped_fn
            and holes_filled == 0
            and coercions_inserted == 0
            and not imports_elaborated
            and not stripped_fixture_vars
            and not stripped_redundant_drops
            and not stripped_demo_stmts
            and not stripped_shadow_imports
            and not added_future_annotations
        ):
            final_code = code_src
        else:
            try:
                ast.fix_missing_locations(tree)
                final_code = ast.unparse(tree)
            except Exception as exc:
                return BidirectionalElaborationResult(
                    ok=False,
                    refusal_kind="ELABORATION_ERROR",
                    diagnostics=[f"Failed to unparse elaborated AST: {type(exc).__name__}: {exc}"],
                )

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
            unknown_symbols=tuple(dict.fromkeys(unknown_targets)),
        )


__all__ = [
    "UniverseSignatureIndex",
    "BidirectionalElaborationResult",
    "BidirectionalElaborator",
    "extract_python_code_block",
]
