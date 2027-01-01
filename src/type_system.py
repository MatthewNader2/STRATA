"""
src/type_system.py — Pure Algebraic Type, Property, Typestate, and Refinement System for STRATA.

Implements the formal graded slot type algebra T = <carrier, properties, (typestate, mode), refinement>:
  - `CarrierType` & `parse_carrier`: parametric type AST supporting variance on containers,
    tuples, Optionals, Unions, and contravariant/covariant Callables.
  - `CarrierLattice`: acyclic multi-parent DAG partial order over carriers and module-namespaced
    typestates with BFS subtyping, cycle validation, LUB (`join_*`), and GLB (`meet_*`).
  - `RefinementAlgebra`: decidable real-interval, divisibility/parity, property-equality,
    rational relational, and predicate refinement algebra with entailment and lattice join.
  - `PropertyAlgebra`: manifest-declared universal Axis-2 property unification over
    {discrete_eq, indexed_product, superset_of, poset_order}.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field, replace
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
import unicodedata

try:
    from .schema import (
        TOP_CARRIERS,
        UNIVERSAL_BOTTOM_SYMBOLS,
        VOID_CARRIERS,
        AxisAlgebraSpec,
        EffectGrade,
        PropertyLawSpec,
        get_attr,
        normalize_typestate,
        parse_effect_grade,
    )
except (ImportError, ValueError):
    from schema import (
        TOP_CARRIERS,
        UNIVERSAL_BOTTOM_SYMBOLS,
        VOID_CARRIERS,
        AxisAlgebraSpec,
        EffectGrade,
        PropertyLawSpec,
        get_attr,
        normalize_typestate,
        parse_effect_grade,
    )


_CANONICAL_DISPLAY_HEADS: Dict[str, str] = {
    "list": "List",
    "tuple": "Tuple",
    "dict": "Dict",
    "set": "Set",
    "optional": "Optional",
    "union": "Union",
    "callable": "Callable",
    "iterable": "Iterable",
    "iterator": "Iterator",
    "sequence": "Sequence",
    "file": "File",
    "contextmanager": "ContextManager",
    "type": "Type",
}


def normalize_variance_token(tok: Any) -> str:
    """Normalize declarative parameter variance token to '+', '-', or '=' (sound invariant default)."""
    t = str(tok or "").strip().lower()
    if t in ("+", "covariant", "co"):
        return "+"
    if t in ("-", "contravariant", "contra"):
        return "-"
    return "="


@dataclass
class UnificationEnv:
    """Single-environment substitution state shared across all domain slots of a morphism."""

    carrier_lo: Dict[str, "CarrierType"] = field(default_factory=dict)
    carrier_hi: Dict[str, "CarrierType"] = field(default_factory=dict)
    prop_vars: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def copy(self) -> "UnificationEnv":
        return UnificationEnv(
            carrier_lo=dict(self.carrier_lo),
            carrier_hi=dict(self.carrier_hi),
            prop_vars={k: dict(v) for k, v in self.prop_vars.items()},
        )

    def update_from(self, other: "UnificationEnv") -> None:
        self.carrier_lo.clear()
        self.carrier_lo.update(other.carrier_lo)
        self.carrier_hi.clear()
        self.carrier_hi.update(other.carrier_hi)
        self.prop_vars.clear()
        self.prop_vars.update({k: dict(v) for k, v in other.prop_vars.items()})

    def seed_trait_constraints(self, trait_constraints: Dict[str, str]) -> None:
        """Seed upper bounds in `carrier_hi` from scheme `trait_constraints`."""
        for var_name, trait_name in (trait_constraints or {}).items():
            vkey = str(var_name or "").strip().lower()
            t_clean = str(trait_name or "").strip().lower()
            if not vkey or not t_clean or t_clean == "any":
                continue
            if vkey not in self.carrier_hi:
                self.carrier_hi[vkey] = parse_carrier(f"trait::{t_clean}")

    def substitute_carrier(
        self,
        ct: "CarrierType",
        _visited: Optional[Set[str]] = None,
    ) -> Tuple["CarrierType", Set[str]]:
        seen = set(_visited or ())
        if ct.is_ellipsis:
            return ct, set()
        if ct.is_arg_list:
            sub_args: List[CarrierType] = []
            free: Set[str] = set()
            for a in ct.args:
                sa, af = self.substitute_carrier(a, seen)
                sub_args.append(sa)
                free.update(af)
            return CarrierType(head=ct.head, args=tuple(sub_args), is_arg_list=True), free
        if ct.is_var:
            vkey = ct.head.lower()
            vlabel = vkey.upper() if len(vkey) == 1 else vkey
            if vkey in seen:
                return ct, {vlabel}
            bound = self.carrier_lo.get(vkey)
            if bound is None:
                bound = self.carrier_hi.get(vkey)
            if bound is None:
                return ct, {vlabel}
            return self.substitute_carrier(bound, seen | {vkey})
        if ct.args:
            sub_args2: List[CarrierType] = []
            free2: Set[str] = set()
            for a in ct.args:
                sa, af = self.substitute_carrier(a, seen)
                sub_args2.append(sa)
                free2.update(af)
            return CarrierType(head=ct.head, args=tuple(sub_args2)), free2
        return ct, set()

    def free_carrier_vars(self, ct: "CarrierType") -> Set[str]:
        _, free = self.substitute_carrier(ct)
        return free


def _split_top_level_commas(text: str) -> List[str]:
    """Split `text` on commas at bracket depth 0."""
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in text:
        if ch in ("[", "("):
            depth += 1
        elif ch in ("]", ")") and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                parts.append(item)
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_matching_bracket(text: str, start_idx: int) -> int:
    depth = 0
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return idx
    return -1


@dataclass(frozen=True)
class CarrierType:
    """Structured parametric type expression AST."""

    head: str
    args: Tuple["CarrierType", ...] = ()
    is_var: bool = False
    is_ellipsis: bool = False
    is_arg_list: bool = False
    bound: Optional["CarrierType"] = None


def _find_top_level_bound_op(text: str) -> int:
    """Return index of first top-level `<:` operator at bracket depth 0, or -1."""
    depth = 0
    n = len(text)
    for i in range(n - 1):
        ch = text[i]
        if ch in ("[", "("):
            depth += 1
        elif ch in ("]", ")") and depth > 0:
            depth -= 1
        elif depth == 0 and ch == "<" and text[i + 1] == ":":
            return i
    return -1


@lru_cache(maxsize=4096)
def _parse_carrier_cached(s: str) -> CarrierType:
    if not s:
        return CarrierType(head="any")
    if s == "...":
        return CarrierType(head="...", is_ellipsis=True)

    bound_idx = _find_top_level_bound_op(s)
    if bound_idx > 0:
        lhs_str = s[:bound_idx].strip()
        rhs_str = s[bound_idx + 2 :].strip()
        lhs_ct = parse_carrier(lhs_str)
        if lhs_ct.is_var and rhs_str:
            return CarrierType(
                head=lhs_ct.head,
                is_var=True,
                bound=parse_carrier(rhs_str),
            )

    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return CarrierType(head="__arglist__", args=(), is_arg_list=True)
        items = _split_top_level_commas(inner)
        return CarrierType(
            head="__arglist__",
            args=tuple(parse_carrier(it) for it in items),
            is_arg_list=True,
        )

    br_idx = s.find("[")
    if br_idx != -1:
        close_idx = _find_matching_bracket(s, br_idx)
        if close_idx == len(s) - 1 and close_idx > br_idx:
            head_raw = s[:br_idx].strip()
            inner = s[br_idx + 1 : close_idx].strip()
            head_low = head_raw.lower() or "any"
            if not inner:
                return CarrierType(head=head_low)
            arg_strs = _split_top_level_commas(inner)
            return CarrierType(
                head=head_low,
                args=tuple(parse_carrier(a) for a in arg_strs),
            )

    # Parse arrow exponential types `A -> B` consistently with `Callable[[A], B]`
    if "->" in s and not s.startswith("["):
        _depth_ar = 0
        _arrow_pos = -1
        for _i_ar in range(len(s) - 1):
            _ch_ar = s[_i_ar]
            if _ch_ar in "([":
                _depth_ar += 1
            elif _ch_ar in ")]":
                _depth_ar = max(0, _depth_ar - 1)
            elif _depth_ar == 0 and s[_i_ar : _i_ar + 2] == "->":
                _arrow_pos = _i_ar
                break
        if _arrow_pos > 0:
            _lhs_ar = s[:_arrow_pos].strip()
            _rhs_ar = s[_arrow_pos + 2 :].strip()
            if _lhs_ar.startswith("(") and _lhs_ar.endswith(")"):
                _inner_ar = _lhs_ar[1:-1].strip()
                _p_strs = _split_top_level_commas(_inner_ar) if _inner_ar else []
            else:
                _p_strs = [_lhs_ar]
            if _p_strs == ["..."] or _p_strs == ["…"]:
                _arg_node = CarrierType(head="...")
            else:
                _arg_node = CarrierType(
                    head="__arglist__",
                    args=tuple(parse_carrier(p) for p in _p_strs),
                    is_arg_list=True,
                )
            return CarrierType(
                head="callable",
                args=(_arg_node, parse_carrier(_rhs_ar or "any")),
            )

    return _parse_non_bracket_carrier(s)


def _parse_non_bracket_carrier(s: str) -> CarrierType:
    low = s.lower()
    is_var = len(s) == 1 and s.isalpha() and s.isupper()
    return CarrierType(head=low, is_var=is_var)


def parse_carrier(raw: Optional[str]) -> CarrierType:
    """Parse a carrier type string into a normalized `CarrierType` AST."""
    return _parse_carrier_cached(str(raw or "").strip())


def format_carrier(ct: CarrierType) -> str:
    """Render a `CarrierType` AST back into canonical display notation."""
    if ct.is_ellipsis:
        return "..."
    if ct.is_arg_list:
        return "[" + ", ".join(format_carrier(a) for a in ct.args) + "]"
    head_str = _CANONICAL_DISPLAY_HEADS.get(ct.head, ct.head.upper() if ct.is_var and len(ct.head) == 1 else ct.head)
    if ct.is_var and ct.bound is not None:
        return f"{head_str}<:{format_carrier(ct.bound)}"
    if not ct.args:
        return head_str
    return f"{head_str}[{', '.join(format_carrier(a) for a in ct.args)}]"


def unwrap_unary_functor_carrier(carrier_str: Optional[str]) -> Optional[Tuple[str, str]]:
    """
    If `carrier_str` represents a unary parametric container constructor `F[A]`,
    return `(canonical_F, A)`; otherwise return None.
    """
    ct = parse_carrier(carrier_str)
    if ct.is_var or ct.is_ellipsis or ct.is_arg_list or len(ct.args) != 1 or ct.args[0].is_ellipsis:
        return None
    f_head = _CANONICAL_DISPLAY_HEADS.get(ct.head, ct.head)
    return f_head, format_carrier(ct.args[0])


def _normalize_parent_graph(raw: Optional[Dict[str, Any]]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for k, v in (raw or {}).items():
        k_l = str(k or "").strip().lower()
        if not k_l:
            continue
        parents: List[str]
        if isinstance(v, (list, tuple, set)):
            parents = [str(p).strip().lower() for p in v if str(p or "").strip()]
        else:
            p_s = str(v or "").strip().lower()
            parents = [p_s] if p_s else []
        for p_l in parents:
            if p_l and p_l != k_l:
                out.setdefault(k_l, set()).add(p_l)
    return out


def _detect_graph_cycles(graph: Dict[str, Set[str]], label: str) -> List[str]:
    """3-color DFS detecting any directed cycle in a hierarchy graph."""
    state: Dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done
    cycles: List[str] = []

    def _dfs(node: str) -> None:
        state[node] = 1
        for nxt in sorted(graph.get(node, ())):
            st = state.get(nxt, 0)
            if st == 1:
                cycles.append(f"Cycle in {label} hierarchy: '{node}' -> '{nxt}'")
            elif st == 0 and nxt in graph:
                _dfs(nxt)
        state[node] = 2

    for start in sorted(graph.keys()):
        if state.get(start, 0) == 0:
            _dfs(start)
    return cycles


class CarrierLattice:
    """
    Bounded Multi-Parent DAG Partial Order over parametric carriers and module typestates.

    Supports multiple inheritance, declarative constructor variance, Format Ontology edges,
    cycle validation, single-environment unification, and lattice join (LUB) / meet (GLB).
    """

    def __init__(
        self,
        type_parents: Optional[Dict[str, Union[str, Iterable[str]]]] = None,
        state_parents: Optional[Dict[str, Union[str, Iterable[str]]]] = None,
        top_types: Optional[Iterable[str]] = None,
        type_variances: Optional[Dict[str, Sequence[str]]] = None,
        variadic_variances: Optional[Dict[str, str]] = None,
        formats: Optional[Dict[str, Any]] = None,
        *,
        precomputed_type_ancestors: Optional[Dict[str, Dict[str, int]]] = None,
        precomputed_state_ancestors: Optional[Dict[str, Dict[str, int]]] = None,
        precomputed_type_lubs: Optional[Dict[Tuple[str, str], str]] = None,
        type_aliases: Optional[Dict[str, str]] = None,
        property_schema: Optional[Dict[str, Any]] = None,
        axis_schema: Optional[Dict[str, Any]] = None,
        effect_grades: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.property_schema: Dict[str, PropertyLawSpec] = {}
        for pk, pspec in (property_schema or {}).items():
            k_l = str(pk or "").strip().lower()
            if not k_l:
                continue
            if isinstance(pspec, PropertyLawSpec):
                self.property_schema[k_l] = pspec
            elif isinstance(pspec, dict):
                self.property_schema[k_l] = PropertyLawSpec(**pspec)
        self.axis_schema: Dict[str, AxisAlgebraSpec] = {}
        for ak, aspec in (axis_schema or {}).items():
            k_l = str(ak or "").strip().lower()
            if not k_l:
                continue
            if isinstance(aspec, AxisAlgebraSpec):
                self.axis_schema[k_l] = aspec
            elif isinstance(aspec, dict):
                self.axis_schema[k_l] = AxisAlgebraSpec(**aspec)
        self.effect_grades: Dict[str, EffectGrade] = {}
        for ek, ev in (effect_grades or {}).items():
            ek_l = str(ek or "").strip().lower()
            parsed_g = parse_effect_grade(ev)
            if ek_l and parsed_g is not None:
                self.effect_grades[ek_l] = parsed_g
        self.type_aliases: Dict[str, str] = {
            str(k or "").strip().lower(): str(v or "").strip().lower()
            for k, v in (type_aliases or {}).items()
            if str(k or "").strip() and str(v or "").strip()
        }
        self.type_parents: Dict[str, Set[str]] = _normalize_parent_graph(type_parents)
        self.state_parents: Dict[str, Set[str]] = {}
        for k, v in (state_parents or {}).items():
            k_n = normalize_typestate(str(k or ""))
            if k_n == "any":
                continue
            vals = v if isinstance(v, (list, tuple, set)) else (v,)
            for pv in vals:
                p_n = normalize_typestate(str(pv or ""))
                if p_n != "any" and p_n != k_n:
                    self.state_parents.setdefault(k_n, set()).add(p_n)

        self.top_types: Set[str] = set(TOP_CARRIERS)
        for tt in (top_types or ()):
            tl = str(tt or "").strip().lower()
            if tl:
                self.top_types.add(tl)

        self.type_variances: Dict[str, Tuple[str, ...]] = {}
        for head, v_seq in (type_variances or {}).items():
            h_l = str(head or "").strip().lower()
            if h_l and isinstance(v_seq, (list, tuple)):
                self.type_variances[h_l] = tuple(normalize_variance_token(tok) for tok in v_seq)

        self.variadic_variances: Dict[str, str] = {}
        for head, vv in (variadic_variances or {}).items():
            h_l = str(head or "").strip().lower()
            if h_l and vv is not None:
                self.variadic_variances[h_l] = normalize_variance_token(vv)

        self.formats: Dict[str, Any] = {}
        self._ext_to_formats: Dict[str, List[Any]] = {}
        self._format_type_to_modality: Dict[str, str] = {}
        for fk, fmt_obj in (formats or {}).items():
            fid = str(get_attr(fmt_obj, "format_id", None) or fk or "").strip().lower()
            if not fid:
                continue
            self.formats[fid] = fmt_obj
            pf = str(get_attr(fmt_obj, "parent_format", None) or "").strip().lower()
            mod = str(get_attr(fmt_obj, "modality", None) or "").strip().lower()
            if mod:
                self._format_type_to_modality.setdefault(fid, mod)
                if pf:
                    self._format_type_to_modality.setdefault(pf, mod)
            if pf and pf != fid:
                self.type_parents.setdefault(fid, set()).add(pf)
            elif mod and mod != fid:
                self.type_parents.setdefault(fid, set()).add(mod)
            for raw_ext in (get_attr(fmt_obj, "extensions", None) or ()):
                ext_l = str(raw_ext or "").strip().lower()
                if not ext_l:
                    continue
                if not ext_l.startswith("."):
                    ext_l = f".{ext_l}"
                self._ext_to_formats.setdefault(ext_l, []).append(fmt_obj)

        # Reverse type index and O(1) read-through caches seeded optionally from compiled DB
        self._type_children: Optional[Dict[str, Set[str]]] = None
        self._type_ancestors_cache: Dict[str, Dict[str, int]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (precomputed_type_ancestors or {}).items()
            if str(k).strip() and isinstance(v, dict)
        }
        self._state_ancestors_cache: Dict[str, Dict[str, int]] = {
            normalize_typestate(str(k or "")): dict(v)
            for k, v in (precomputed_state_ancestors or {}).items()
            if normalize_typestate(str(k or "")) != "any" and isinstance(v, dict)
        }
        self._head_subtype_cache: Dict[Tuple[str, str], bool] = {}
        self._is_subtype_cache: Dict[Tuple[str, str], bool] = {}
        self._lub_cache: Dict[Tuple[str, str], str] = {}
        for pair_key, lub_val in (precomputed_type_lubs or {}).items():
            if isinstance(pair_key, tuple) and len(pair_key) == 2 and lub_val:
                pa, pb = str(pair_key[0]), str(pair_key[1])
                self._lub_cache[(pa, pb)] = str(lub_val)
                self._lub_cache[(pb, pa)] = str(lub_val)

    def param_variance(self, head: str, idx: int) -> str:
        """Return declared parameter variance ('+', '-', '=') at `idx`, defaulting soundly to '='."""
        h_l = str(head or "").strip().lower()
        vars_tup = self.type_variances.get(h_l)
        if vars_tup and 0 <= idx < len(vars_tup):
            return vars_tup[idx]
        vv = self.variadic_variances.get(h_l)
        if vv:
            return vv
        return "="

    def active_axis_names(self, morphisms: Optional[Iterable[Any]] = None) -> Tuple[str, ...]:
        """Return sorted extra fibered axis names active in this lattice and optional morphisms."""
        return AxisAlgebra.active_axis_names(morphisms=morphisms, axis_schema=self.axis_schema)

    def active_axis_count(self, morphisms: Optional[Iterable[Any]] = None) -> int:
        """Return dynamic total axis dimensionality: 5 core axes + len(active extra axes)."""
        return 5 + len(self.active_axis_names(morphisms=morphisms))

    def resolve_path_formats(self, path_str: str) -> List[Any]:
        """Resolve matching Format Ontology entries from a file path or URI extension."""
        raw = str(path_str or "").strip().lower()
        if not raw:
            return []
        for sep in ("?", "#"):
            if sep in raw:
                raw = raw.split(sep, 1)[0]
        slash_idx = max(raw.rfind("/"), raw.rfind("\\"))
        leaf = raw[slash_idx + 1 :] if slash_idx >= 0 else raw
        dot_idx = leaf.rfind(".")
        if dot_idx <= 0 or dot_idx == len(leaf) - 1:
            return []
        ext = leaf[dot_idx:]
        return list(self._ext_to_formats.get(ext, ()))

    def path_satisfies_file_carrier(self, path_str: str, target_carrier: str) -> Optional[bool]:
        """Return True/False if `path_str` extension resolves in `formats` against `File[...]`, else None."""
        tgt_ct = parse_carrier(target_carrier)
        if tgt_ct.head != "file":
            return None
        matched_fmts = self.resolve_path_formats(path_str)
        if not matched_fmts:
            return None
        for fmt_obj in matched_fmts:
            fid = str(get_attr(fmt_obj, "format_id", "") or "").strip()
            mod = str(get_attr(fmt_obj, "modality", "") or "any").strip()
            cand_carrier = f"File[{mod}, {fid}]" if fid else f"File[{mod}, any]"
            if self.is_subtype(cand_carrier, target_carrier):
                return True
        return False

    def validate_acyclic(self) -> List[str]:
        """Verify both type and typestate hierarchies form valid DAGs without cycles."""
        return (
            _detect_graph_cycles(self.type_parents, "type")
            + _detect_graph_cycles(self.state_parents, "typestate")
        )

    def canonical_head(self, head_or_type: str) -> str:
        """Resolve declared language type aliases to their canonical lattice head."""
        h = str(head_or_type or "").strip().lower()
        seen: Set[str] = set()
        while h in self.type_aliases and h not in seen:
            if h in self.type_parents or any(h in pars for pars in self.type_parents.values()):
                break
            seen.add(h)
            h = self.type_aliases[h]
        return h

    def type_ancestors(self, head_or_type: str) -> Dict[str, int]:
        """Return `{ancestor_head: shortest_hop_distance}` via BFS over `type_parents`."""
        start = self.canonical_head(head_or_type)
        if not start:
            return {}
        cached = self._type_ancestors_cache.get(start)
        if cached is not None:
            return cached
        dists: Dict[str, int] = {start: 0}
        queue: List[Tuple[str, int]] = [(start, 0)]
        idx = 0
        while idx < len(queue):
            curr, d = queue[idx]
            idx += 1
            for par in self.type_parents.get(curr, ()):
                if par not in dists:
                    dists[par] = d + 1
                    queue.append((par, d + 1))
        self._type_ancestors_cache[start] = dists
        return dists

    def _type_descendants(self, head: str) -> Dict[str, int]:
        if self._type_children is None:
            children: Dict[str, Set[str]] = {}
            for child, pars in self.type_parents.items():
                for par in pars:
                    children.setdefault(par, set()).add(child)
            self._type_children = children
        start = str(head or "").strip().lower()
        dists: Dict[str, int] = {start: 0}
        queue: List[Tuple[str, int]] = [(start, 0)]
        idx = 0
        while idx < len(queue):
            curr, d = queue[idx]
            idx += 1
            for ch in self._type_children.get(curr, ()):
                if ch not in dists:
                    dists[ch] = d + 1
                    queue.append((ch, d + 1))
        return dists

    def _is_head_subtype(self, sub_head: str, sup_head: str) -> bool:
        s_l = self.canonical_head(sub_head)
        p_l = self.canonical_head(sup_head)
        cache_key = (s_l, p_l)
        cached = self._head_subtype_cache.get(cache_key)
        if cached is not None:
            return cached
        if p_l in self.top_types:
            res = True
        elif not s_l:
            res = False
        elif s_l in UNIVERSAL_BOTTOM_SYMBOLS or s_l == p_l:
            res = True
        elif s_l in VOID_CARRIERS and p_l in VOID_CARRIERS:
            res = True
        elif s_l in self.top_types:
            res = False
        else:
            ancs = self.type_ancestors(s_l)
            if p_l in ancs:
                res = True
            elif "::" not in p_l and "::" not in s_l:
                res = any("::" in anc and anc.split("::", 1)[1] == p_l for anc in ancs)
            else:
                res = False
        self._head_subtype_cache[cache_key] = res
        return res

    def _bind_var_lower(
        self,
        var_head: str,
        sub_ct: CarrierType,
        lo_bounds: Dict[str, CarrierType],
        hi_bounds: Dict[str, CarrierType],
        _visited: Optional[Set[Tuple[str, str]]] = None,
    ) -> bool:
        if sub_ct.head in UNIVERSAL_BOTTOM_SYMBOLS:
            return True
        # Occurs check: reject cyclic constraints `T <: F[T]`
        def _occurs(ct: CarrierType) -> bool:
            if ct.is_var and ct.head == var_head:
                return True
            return any(_occurs(a) for a in ct.args)
        if not sub_ct.is_var and _occurs(sub_ct):
            return False
        if sub_ct.is_var:
            if sub_ct.head == var_head:
                return True
            vis = _visited if _visited is not None else set()
            edge = ("lo", f"{var_head}:{sub_ct.head}")
            if edge in vis:
                return True
            vis.add(edge)
            # Propagate transitive var-to-var constraint: sub_ct <: var_head
            if sub_ct.head in lo_bounds:
                if not self._bind_var_lower(var_head, lo_bounds[sub_ct.head], lo_bounds, hi_bounds, vis):
                    return False
            elif sub_ct.bound is not None and var_head in hi_bounds:
                if not self._is_carrier_subtype(sub_ct.bound, hi_bounds[var_head]):
                    return False
            if var_head in hi_bounds:
                if not self._bind_var_upper(sub_ct.head, hi_bounds[var_head], lo_bounds, hi_bounds, vis):
                    return False
            return True
        if var_head in lo_bounds:
            prev = lo_bounds[var_head]
            if self._is_carrier_subtype(sub_ct, prev):
                pass
            elif self._is_carrier_subtype(prev, sub_ct):
                lo_bounds[var_head] = sub_ct
            else:
                lub_str = self.join_carriers(format_carrier(prev), format_carrier(sub_ct))
                lo_bounds[var_head] = parse_carrier(lub_str)
        else:
            lo_bounds[var_head] = sub_ct
        if var_head in hi_bounds:
            return self._is_carrier_subtype(lo_bounds[var_head], hi_bounds[var_head], lo_bounds, hi_bounds)
        return True

    def _bind_var_upper(
        self,
        var_head: str,
        sup_ct: CarrierType,
        lo_bounds: Dict[str, CarrierType],
        hi_bounds: Dict[str, CarrierType],
        _visited: Optional[Set[Tuple[str, str]]] = None,
    ) -> bool:
        if sup_ct.head in self.top_types:
            return True
        def _occurs_u(ct: CarrierType) -> bool:
            if ct.is_var and ct.head == var_head:
                return True
            return any(_occurs_u(a) for a in ct.args)
        if not sup_ct.is_var and _occurs_u(sup_ct):
            return False
        if sup_ct.is_var:
            if sup_ct.head == var_head:
                return True
            vis = _visited if _visited is not None else set()
            edge = ("hi", f"{var_head}:{sup_ct.head}")
            if edge in vis:
                return True
            vis.add(edge)
            # Propagate transitive var-to-var constraint: var_head <: sup_ct
            if sup_ct.head in hi_bounds:
                if not self._bind_var_upper(var_head, hi_bounds[sup_ct.head], lo_bounds, hi_bounds, vis):
                    return False
            elif sup_ct.bound is not None and var_head in lo_bounds:
                if not self._is_carrier_subtype(lo_bounds[var_head], sup_ct.bound):
                    return False
            if var_head in lo_bounds:
                if not self._bind_var_lower(sup_ct.head, lo_bounds[var_head], lo_bounds, hi_bounds, vis):
                    return False
            return True
        if var_head in hi_bounds:
            prev = hi_bounds[var_head]
            if self._is_carrier_subtype(prev, sup_ct):
                pass
            elif self._is_carrier_subtype(sup_ct, prev):
                hi_bounds[var_head] = sup_ct
            else:
                glb_str = self.meet_carriers(format_carrier(prev), format_carrier(sup_ct))
                glb_ct = parse_carrier(glb_str)
                if glb_ct.head in UNIVERSAL_BOTTOM_SYMBOLS:
                    return False
                hi_bounds[var_head] = glb_ct
        else:
            hi_bounds[var_head] = sup_ct
        if var_head in lo_bounds:
            return self._is_carrier_subtype(lo_bounds[var_head], hi_bounds[var_head], lo_bounds, hi_bounds)
        return True

    def _check_arg_with_variance(
        self,
        sa: CarrierType,
        pa: CarrierType,
        variance: str,
        lo_bounds: Optional[Dict[str, CarrierType]],
        hi_bounds: Optional[Dict[str, CarrierType]],
    ) -> bool:
        lo_c = dict(lo_bounds) if lo_bounds is not None else None
        hi_c = dict(hi_bounds) if hi_bounds is not None else None
        if variance == "+":
            ok = self._is_carrier_subtype(sa, pa, lo_c, hi_c)
        elif variance == "-":
            ok = self._is_carrier_subtype(pa, sa, lo_c, hi_c)
        else:
            ok = (
                self._is_carrier_subtype(sa, pa, lo_c, hi_c)
                and self._is_carrier_subtype(pa, sa, lo_c, hi_c)
            )
        if ok and lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
            lo_bounds.update(lo_c)
            hi_bounds.update(hi_c)
        return ok

    def _canonicalize_file_args(self, ct: CarrierType) -> Tuple[CarrierType, CarrierType]:
        """Canonicalize parameterized File carriers to `(modality, format_or_any)`."""
        if len(ct.args) >= 2:
            return ct.args[0], ct.args[1]
        if len(ct.args) == 1:
            arg = ct.args[0]
            if arg.is_var or arg.is_ellipsis:
                return arg, CarrierType(head="any")
            arg_l = arg.head.lower()
            if arg_l in self.formats:
                mod = str(get_attr(self.formats[arg_l], "modality", "any") or "any").strip()
                return parse_carrier(mod), arg
            if arg_l in self._format_type_to_modality:
                return parse_carrier(self._format_type_to_modality[arg_l]), arg
            # Walk explicit lattice ancestors declared in manifests without suffix heuristics
            ancs = self.type_ancestors(arg_l)
            best_mod: Optional[str] = None
            best_dist: int = 10**9
            for anc_h, dist in ancs.items():
                if anc_h in self._format_type_to_modality and dist < best_dist:
                    best_dist = dist
                    best_mod = self._format_type_to_modality[anc_h]
            if best_mod is not None:
                return parse_carrier(best_mod), arg
            return arg, CarrierType(head="any")
        return CarrierType(head="any"), CarrierType(head="any")

    def _is_carrier_subtype(
        self,
        s: CarrierType,
        p: CarrierType,
        lo_bounds: Optional[Dict[str, CarrierType]] = None,
        hi_bounds: Optional[Dict[str, CarrierType]] = None,
    ) -> bool:
        if p.head in self.top_types:
            return True
        if p.is_var:
            if lo_bounds is None or hi_bounds is None:
                return True if p.bound is None else self._is_carrier_subtype(s, p.bound)
            if p.bound is not None:
                if not self._bind_var_upper(p.head, p.bound, lo_bounds, hi_bounds):
                    return False
            return self._bind_var_lower(p.head, s, lo_bounds, hi_bounds)
        if s.head in UNIVERSAL_BOTTOM_SYMBOLS:
            return True
        if s.is_var:
            if lo_bounds is None or hi_bounds is None:
                return True if s.bound is None else self._is_carrier_subtype(s.bound, p)
            if s.bound is not None:
                if not self._bind_var_upper(s.head, s.bound, lo_bounds, hi_bounds):
                    return False
            return self._bind_var_upper(s.head, p, lo_bounds, hi_bounds)
        if s.head in self.top_types:
            return False

        # Source union decomposes first: (S1 | S2) <= T  iff  S1 <= T and S2 <= T.
        if s.head == "union" and s.args:
            lo_c = dict(lo_bounds) if lo_bounds is not None else None
            hi_c = dict(hi_bounds) if hi_bounds is not None else None
            if all(self._is_carrier_subtype(sa, p, lo_c, hi_c) for sa in s.args):
                if lo_bounds is not None and lo_c is not None:
                    lo_bounds.update(lo_c)
                if hi_bounds is not None and hi_c is not None:
                    hi_bounds.update(hi_c)
                return True
            return False
        if s.head == "optional" and len(s.args) == 1 and p.head == "union" and p.args:
            opt_as_union = CarrierType(head="union", args=(s.args[0], CarrierType(head="none")))
            return self._is_carrier_subtype(opt_as_union, p, lo_bounds, hi_bounds)
        if p.head == "union" and p.args:
            for pa in p.args:
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                if self._is_carrier_subtype(s, pa, lo_c, hi_c):
                    if lo_bounds is not None and lo_c is not None:
                        lo_bounds.update(lo_c)
                    if hi_bounds is not None and hi_c is not None:
                        hi_bounds.update(hi_c)
                    return True
            return False

        if p.head == "optional" and len(p.args) == 1:
            if s.head in VOID_CARRIERS or s.head in ("null", "nil"):
                return True
            if s.head == "optional" and len(s.args) == 1:
                return self._is_carrier_subtype(s.args[0], p.args[0], lo_bounds, hi_bounds)
            return self._is_carrier_subtype(s, p.args[0], lo_bounds, hi_bounds)
        if s.head == "optional" and len(s.args) == 1:
            return self._is_head_subtype("optional", p.head) and not p.args

        # Universal k-th order CCC exponential subtyping:
        # (A1..Am -> B) <: (A1'..Am' -> B') iff forall i, Ai' <: Ai and B <: B'.
        p_exp = parse_exponential_carrier(format_carrier(p))
        if p_exp is not None:
            s_exp = parse_exponential_carrier(format_carrier(s))
            if s_exp is None:
                if p_exp.is_variadic and p_exp.return_carrier.strip().lower() in self.top_types:
                    return self._is_head_subtype(s.head, "callable")
                return False
            lo_c = dict(lo_bounds) if lo_bounds is not None else None
            hi_c = dict(hi_bounds) if hi_bounds is not None else None
            if p_exp.is_variadic:
                pass
            elif s_exp.is_variadic:
                return False
            else:
                if len(s_exp.param_carriers) != len(p_exp.param_carriers):
                    return False
                for sa_raw, pa_raw in zip(s_exp.param_carriers, p_exp.param_carriers):
                    if not self._is_carrier_subtype(parse_carrier(pa_raw), parse_carrier(sa_raw), lo_c, hi_c):
                        return False
            if not self._is_carrier_subtype(
                parse_carrier(s_exp.return_carrier),
                parse_carrier(p_exp.return_carrier),
                lo_c,
                hi_c,
            ):
                return False
            if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                lo_bounds.update(lo_c)
                hi_bounds.update(hi_c)
            return True

        if p.head == "callable":
            if s.head != "callable":
                return self._is_head_subtype(s.head, "callable") if not p.args else False
            if not p.args:
                return True
            if not s.args:
                if not (
                    len(p.args) == 2
                    and p.args[0].is_ellipsis
                ):
                    return False
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                if not self._is_carrier_subtype(CarrierType(head="any"), p.args[1], lo_c, hi_c):
                    return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            if len(s.args) == 2 and len(p.args) == 2:
                s_params, s_ret = s.args
                p_params, p_ret = p.args
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                if p_params.is_ellipsis:
                    # Consumer accepts any parameter signature; check return covariance only.
                    pass
                elif s_params.is_ellipsis:
                    # Producer has unspecified parameters; cannot safely satisfy a concrete param contract.
                    return False
                else:
                    if not (s_params.is_arg_list and p_params.is_arg_list and len(s_params.args) == len(p_params.args)):
                        return False
                    # Contravariant on parameter types
                    for sa, pa in zip(s_params.args, p_params.args):
                        if not self._is_carrier_subtype(pa, sa, lo_c, hi_c):
                            return False
                # Covariant on return type
                if not self._is_carrier_subtype(s_ret, p_ret, lo_c, hi_c):
                    return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            return False

        if s.head == "callable" and p.head != "callable":
            return self._is_head_subtype("callable", p.head) and not p.args

        if p.head == "tuple":
            if not self._is_head_subtype(s.head, "tuple"):
                return False
            if not p.args:
                return True
            if not s.args:
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                for idx, a in enumerate(p.args):
                    if a.is_ellipsis:
                        continue
                    if not self._check_arg_with_variance(
                        CarrierType(head="any"),
                        a,
                        self.param_variance("tuple", idx),
                        lo_c,
                        hi_c,
                    ):
                        return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            if len(p.args) == 2 and p.args[1].is_ellipsis:
                elem_var = self.param_variance("tuple", 0)
                if len(s.args) == 2 and s.args[1].is_ellipsis:
                    return self._check_arg_with_variance(s.args[0], p.args[0], elem_var, lo_bounds, hi_bounds)
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                for sa in s.args:
                    if not self._check_arg_with_variance(sa, p.args[0], elem_var, lo_c, hi_c):
                        return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            if len(s.args) == len(p.args):
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                for idx, (sa, pa) in enumerate(zip(s.args, p.args)):
                    if not self._check_arg_with_variance(sa, pa, self.param_variance("tuple", idx), lo_c, hi_c):
                        return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            return False

        if s.head == "file" and p.head == "file" and (s.args or p.args):
            if not p.args:
                return True
            s_mod, s_fmt = self._canonicalize_file_args(s)
            p_mod, p_fmt = self._canonicalize_file_args(p)
            lo_c = dict(lo_bounds) if lo_bounds is not None else None
            hi_c = dict(hi_bounds) if hi_bounds is not None else None
            if not self._check_arg_with_variance(s_mod, p_mod, self.param_variance("file", 0), lo_c, hi_c):
                return False
            if not self._check_arg_with_variance(s_fmt, p_fmt, self.param_variance("file", 1), lo_c, hi_c):
                return False
            if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                lo_bounds.update(lo_c)
                hi_bounds.update(hi_c)
            return True

        if s.args or p.args:
            if not self._is_head_subtype(s.head, p.head):
                return False
            if not p.args:
                return True
            if not s.args:
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                for idx, a in enumerate(p.args):
                    if a.is_ellipsis:
                        continue
                    if not self._check_arg_with_variance(
                        CarrierType(head="any"),
                        a,
                        self.param_variance(p.head, idx),
                        lo_c,
                        hi_c,
                    ):
                        return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            if len(p.args) == 1 and self.param_variance(p.head, 0) == "+" and s.head == "tuple":
                elem_sup = p.args[0]
                elem_subs = [sa for sa in s.args if not sa.is_ellipsis]
                if not elem_subs:
                    return False
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                for sa in elem_subs:
                    if not self._is_carrier_subtype(sa, elem_sup, lo_c, hi_c):
                        return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            if len(s.args) == len(p.args):
                lo_c = dict(lo_bounds) if lo_bounds is not None else None
                hi_c = dict(hi_bounds) if hi_bounds is not None else None
                for idx, (sa, pa) in enumerate(zip(s.args, p.args)):
                    if sa.is_ellipsis and pa.is_ellipsis:
                        continue
                    if sa.is_ellipsis or pa.is_ellipsis:
                        return False
                    if not self._check_arg_with_variance(sa, pa, self.param_variance(p.head, idx), lo_c, hi_c):
                        return False
                if lo_bounds is not None and hi_bounds is not None and lo_c is not None and hi_c is not None:
                    lo_bounds.update(lo_c)
                    hi_bounds.update(hi_c)
                return True
            return False

        return self._is_head_subtype(s.head, p.head)

    def is_subtype(self, sub: str, sup: str) -> bool:
        """Decide `sub <= sup` over multi-parent carrier DAG, declarative variance, and variable bounds."""
        sub_s = str(sub or "").strip()
        sup_s = str(sup or "").strip()
        if sub_s == sup_s and sub_s:
            return True
        if not sup_s or sup_s.lower() in self.top_types or sup_s.lower() in TOP_CARRIERS:
            return True
        cache_key = (sub_s, sup_s)
        cached = self._is_subtype_cache.get(cache_key)
        if cached is not None:
            return cached
        res = self._is_carrier_subtype(parse_carrier(sub_s), parse_carrier(sup_s), {}, {})
        self._is_subtype_cache[cache_key] = res
        return res

    def is_subtype_with_env(self, sub: str, sup: str, uenv: UnificationEnv) -> bool:
        """Check `sub <= sup` against a shared UnificationEnv transactionally."""
        lo_c = dict(uenv.carrier_lo)
        hi_c = dict(uenv.carrier_hi)
        ok = self._is_carrier_subtype(parse_carrier(sub), parse_carrier(sup), lo_c, hi_c)
        if ok:
            uenv.carrier_lo = lo_c
            uenv.carrier_hi = hi_c
        return ok

    def _join_callable(self, ca: CarrierType, cb: CarrierType) -> Optional[str]:
        """Compute LUB of two `callable` types: contravariant in params, covariant in return."""
        if not (len(ca.args) == 2 and len(cb.args) == 2):
            return None
        pa, ra = ca.args
        pb, rb = cb.args
        if pa.is_ellipsis or pb.is_ellipsis:
            joined_params = CarrierType(head="...", is_ellipsis=True)
        else:
            if not (pa.is_arg_list and pb.is_arg_list and len(pa.args) == len(pb.args)):
                return None
            met_args: List[CarrierType] = []
            for xa, xb in zip(pa.args, pb.args):
                sa = format_carrier(xa)
                sb = format_carrier(xb)
                m = self.meet_carriers(sa, sb)
                if m.lower() in UNIVERSAL_BOTTOM_SYMBOLS:
                    return None
                met_args.append(parse_carrier(m))
            joined_params = CarrierType(head="()", args=tuple(met_args), is_arg_list=True)
        joined_ret = parse_carrier(self.join_carriers(format_carrier(ra), format_carrier(rb)))
        return format_carrier(CarrierType(head="callable", args=(joined_params, joined_ret)))

    def _join_same_head(self, ca: CarrierType, cb: CarrierType) -> Optional[str]:
        head = ca.head
        if head == "callable" and ca.args and cb.args:
            return self._join_callable(ca, cb)
        if not (ca.args and cb.args and head == cb.head and len(ca.args) == len(cb.args)):
            return None
        joined_args: List[CarrierType] = []
        for idx, (xa, xb) in enumerate(zip(ca.args, cb.args)):
            if xa.is_ellipsis and xb.is_ellipsis:
                joined_args.append(xa)
                continue
            if xa.is_ellipsis or xb.is_ellipsis:
                return None
            sa = format_carrier(xa)
            sb = format_carrier(xb)
            var = self.param_variance(head, idx)
            if var == "+":
                joined_args.append(parse_carrier(self.join_carriers(sa, sb)))
            elif var == "-":
                m = self.meet_carriers(sa, sb)
                if m.lower() in UNIVERSAL_BOTTOM_SYMBOLS:
                    return None
                joined_args.append(parse_carrier(m))
            else:
                if not (self.is_subtype(sa, sb) and self.is_subtype(sb, sa)):
                    return None
                joined_args.append(xa)
        return format_carrier(CarrierType(head=head, args=tuple(joined_args)))

    def join_carriers(self, a: str, b: str) -> str:
        """Compute least upper bound (LUB) `a \\sqcup b` respecting declarative variance."""
        a_s = str(a or "").strip() or "any"
        b_s = str(b or "").strip() or "any"
        cache_key = (a_s, b_s)
        cached = self._lub_cache.get(cache_key)
        if cached is not None:
            return cached
        res = self._compute_join_carriers(a_s, b_s)
        self._lub_cache[cache_key] = res
        return res

    def _compute_join_carriers(self, a_s: str, b_s: str) -> str:
        if self.is_subtype(a_s, b_s):
            return b_s
        if self.is_subtype(b_s, a_s):
            return a_s

        ca = parse_carrier(a_s)
        cb = parse_carrier(b_s)
        same_head_attempted = False
        if ca.args and cb.args and ca.head == cb.head and len(ca.args) == len(cb.args):
            same_head_attempted = True
            joined = self._join_same_head(ca, cb)
            if joined is not None:
                return joined

        ancs_a = self.type_ancestors(ca.head)
        ancs_b = self.type_ancestors(cb.head)
        common_non_top = [
            anc
            for anc in ancs_a
            if anc in ancs_b
            and anc not in self.top_types
            and not (same_head_attempted and anc == ca.head)
        ]
        bare_non_top = [c for c in common_non_top if "::" not in c]
        pool = bare_non_top if bare_non_top else common_non_top
        if not pool:
            return "any"

        minimal = [
            c
            for c in pool
            if not any(other != c and self._is_head_subtype(other, c) for other in pool)
        ]
        candidates = minimal if minimal else pool
        best = min(candidates, key=lambda c: (ancs_a[c] + ancs_b[c], c))

        if (
            ca.args
            and cb.args
            and len(self.type_variances.get(best, ())) == 1
            and self.param_variance(best, 0) == "+"
        ):
            a_elems = [x for x in ca.args if not x.is_ellipsis]
            b_elems = [x for x in cb.args if not x.is_ellipsis]
            if a_elems and b_elems and (len(a_elems) == 1 or ca.head == "tuple") and (len(b_elems) == 1 or cb.head == "tuple"):
                elem_lub = format_carrier(a_elems[0])
                for item in a_elems[1:] + b_elems:
                    elem_lub = self.join_carriers(elem_lub, format_carrier(item))
                return format_carrier(CarrierType(head=best, args=(parse_carrier(elem_lub),)))

        return best

    def meet_carriers(self, a: str, b: str) -> str:
        """Compute greatest lower bound (GLB) `a \\sqcap b`, falling back to `'void'`."""
        a_s = str(a or "").strip() or "any"
        b_s = str(b or "").strip() or "any"
        if self.is_subtype(a_s, b_s):
            return a_s
        if self.is_subtype(b_s, a_s):
            return b_s

        ca = parse_carrier(a_s)
        cb = parse_carrier(b_s)
        desc_a = self._type_descendants(ca.head)
        desc_b = self._type_descendants(cb.head)
        common = [d for d in desc_a if d in desc_b and d not in UNIVERSAL_BOTTOM_SYMBOLS]
        if not common:
            return "void"
        maximal = [
            c
            for c in common
            if not any(other != c and self._is_head_subtype(c, other) for other in common)
        ]
        candidates = maximal if maximal else common
        return min(candidates, key=lambda c: (desc_a[c] + desc_b[c], c))

    def state_ancestors(self, state: str) -> Dict[str, int]:
        """Return `{ancestor_state: shortest_hop_distance}` via BFS over `state_parents`."""
        start = normalize_typestate(state)
        if start == "any":
            return {"any": 0}
        cached = self._state_ancestors_cache.get(start)
        if cached is not None:
            return cached
        dists: Dict[str, int] = {start: 0}
        queue: List[Tuple[str, int]] = [(start, 0)]
        idx = 0
        while idx < len(queue):
            curr, d = queue[idx]
            idx += 1
            for par in self.state_parents.get(curr, ()):
                if par not in dists:
                    dists[par] = d + 1
                    queue.append((par, d + 1))
        self._state_ancestors_cache[start] = dists
        return dists

    @staticmethod
    def _split_ns(token: str) -> Tuple[str, str]:
        if "::" in token:
            d, n = token.split("::", 1)
            return d.strip().lower(), n.strip().lower()
        return "", token.strip().lower()

    def is_state_compatible(
        self,
        prod_state: Optional[str],
        cons_state: Optional[str],
        cons_accepted: Iterable[str] = (),
        prod_module: str = "",
        cons_module: str = "",
    ) -> bool:
        """Multi-parent typestate compatibility over DAG ancestors and disjunctive `accepted_states`."""
        p_st = normalize_typestate(prod_state, prod_module)
        c_st = normalize_typestate(cons_state, cons_module)

        targets: List[str] = []
        for s in (cons_accepted or ()):
            sn = normalize_typestate(s, cons_module)
            if sn != "any":
                targets.append(sn)
        if c_st != "any" and c_st not in targets:
            targets.append(c_st)

        if not targets:
            return True
        if p_st == "any":
            return False

        ancs = self.state_ancestors(p_st)
        for anc in ancs:
            anc_mod, anc_name = self._split_ns(anc)
            for tgt in targets:
                if anc == tgt:
                    return True
                tgt_mod, tgt_name = self._split_ns(tgt)
                if (anc_mod == tgt_mod or (not anc_mod and not tgt_mod)) and anc_name == tgt_name:
                    return True
        return False

    def join_states(self, a: Optional[str], b: Optional[str], mod_a: str = "", mod_b: str = "") -> str:
        """Compute LUB typestate `sa \\sqcup sb`, returning `'any'` when states are incomparable."""
        sa = normalize_typestate(a, mod_a)
        sb = normalize_typestate(b, mod_b)
        if sa == "any" or sb == "any":
            return "any"
        if self.is_state_compatible(sa, sb):
            return sb
        if self.is_state_compatible(sb, sa):
            return sa

        ancs_a = self.state_ancestors(sa)
        ancs_b = self.state_ancestors(sb)
        common = [s for s in ancs_a if s in ancs_b and s != "any"]
        if not common:
            return "any"
        minimal = [
            c
            for c in common
            if not any(other != c and self.is_state_compatible(other, c) for other in common)
        ]
        candidates = minimal if minimal else common
        return min(candidates, key=lambda c: (ancs_a[c] + ancs_b[c], c))


REFINEMENT_SAT = "SAT"
REFINEMENT_UNSAT = "UNSAT"
REFINEMENT_UNDECIDED = "UNDECIDED"


def _parse_float_token(raw: str) -> Optional[float]:
    try:
        val = float(str(raw).strip())
        if math.isnan(val):
            return None
        return val
    except (TypeError, ValueError):
        return None


def _parse_int_token(raw: str) -> Optional[int]:
    try:
        s = str(raw).strip()
        if not s:
            return None
        f = float(s)
        if not math.isfinite(f) or not f.is_integer():
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _split_kv(item: str) -> Optional[Tuple[str, str]]:
    for sep in ("=", ":"):
        if sep in item:
            k, v = item.split(sep, 1)
            return k.strip().lower(), v.strip()
    return None


def _parse_range_token(raw_v: str) -> Optional[Tuple[float, bool, float, bool]]:
    s = str(raw_v or "").strip()
    if not s:
        return None
    lo_strict = False
    hi_strict = False
    if s[0] in ("[", "("):
        lo_strict = s[0] == "("
        s = s[1:]
    if s and s[-1] in ("]", ")"):
        hi_strict = s[-1] == ")"
        s = s[:-1]
    if ".." in s:
        parts = s.split("..", 1)
    elif "," in s:
        parts = s.split(",", 1)
    else:
        return None
    if len(parts) != 2:
        return None
    lo = _parse_float_token(parts[0])
    hi = _parse_float_token(parts[1])
    if lo is None or hi is None:
        return None
    return lo, lo_strict, hi, hi_strict


def _parse_paren_int(low: str, prefix: str) -> Optional[int]:
    if not (low.startswith(prefix + "(") and low.endswith(")")):
        return None
    inner = low[len(prefix) + 1 : -1].strip()
    return _parse_int_token(inner)


_SHARED_SMT_ENGINE: Optional[Any] = None


def _get_shared_smt_engine() -> Any:
    global _SHARED_SMT_ENGINE
    if _SHARED_SMT_ENGINE is None:
        try:
            from .smt_refinement import SMTRefinementEngine
        except (ImportError, ValueError):
            from smt_refinement import SMTRefinementEngine
        _SHARED_SMT_ENGINE = SMTRefinementEngine()
    return _SHARED_SMT_ENGINE


@dataclass(frozen=True)
class RefinementAlgebra:
    """
    Tri-valued decidable interval, divisibility/parity, length, and predicate refinement algebra.

    Detects unsatisfiable bottom (SAT | UNSAT | UNDECIDED) so unknown predicates never silently
    pass as SAT, and supports exact entailment and lattice join.
    """

    lo: Optional[float] = None
    lo_strict: bool = False
    hi: Optional[float] = None
    hi_strict: bool = False
    ne_vals: Tuple[float, ...] = ()
    nonzero: bool = False
    finite: bool = False
    non_empty: bool = False
    len_min: Optional[int] = None
    len_max: Optional[int] = None
    parity: Optional[str] = None  # "odd" | "even"
    divisible_by: Tuple[int, ...] = ()
    prop_eq: Tuple[Tuple[str, str], ...] = ()
    relational_predicates: Tuple[str, ...] = ()
    unknown_predicates: Tuple[str, ...] = ()
    disjuncts: Tuple[Tuple["RefinementAlgebra", ...], ...] = ()
    unsatisfiable: bool = False
    unsat_reason: Optional[str] = None

    @property
    def predicates(self) -> Tuple[str, ...]:
        out: List[str] = []
        if self.parity:
            out.append(self.parity)
        for d in self.divisible_by:
            out.append(f"divisible_by({d})")
        for pk, pv in self.prop_eq:
            out.append(f"{pk}={pv}")
        out.extend(self.relational_predicates)
        out.extend(self.unknown_predicates)
        return tuple(out)

    @property
    def effective_nonzero(self) -> bool:
        if self.nonzero or 0.0 in self.ne_vals or self.parity == "odd":
            return True
        if self.lo is not None and (self.lo > 0.0 or (self.lo == 0.0 and self.lo_strict)):
            return True
        if self.hi is not None and (self.hi < 0.0 or (self.hi == 0.0 and self.hi_strict)):
            return True
        return False

    @property
    def effective_len_min(self) -> Optional[int]:
        if self.non_empty:
            return max(1, self.len_min) if self.len_min is not None else 1
        return self.len_min

    @property
    def effective_div_lcm(self) -> int:
        divs = list(self.divisible_by)
        if self.parity == "even":
            divs.append(2)
        if not divs:
            return 1
        acc = 1
        for d in divs:
            if d > 0:
                acc = math.lcm(acc, d)
        return acc

    def _has_numeric_constraint(self) -> bool:
        return bool(
            self.lo is not None
            or self.hi is not None
            or self.ne_vals
            or self.effective_nonzero
            or self.finite
            or self.parity is not None
            or self.divisible_by
            or any(br._has_numeric_constraint() for grp in self.disjuncts for br in grp)
        )

    @classmethod
    def from_invariants(cls, raw_invs: Optional[Iterable[str]]) -> "RefinementAlgebra":
        if not raw_invs:
            return cls._from_invariants_tuple(())
        inv_key = tuple(str(r or "").strip() for r in raw_invs if str(r or "").strip())
        return cls._from_invariants_tuple(inv_key)

    @staticmethod
    @lru_cache(maxsize=2048)
    def _from_invariants_tuple(raw_invs: Tuple[str, ...]) -> "RefinementAlgebra":
        lo: Optional[float] = None
        lo_strict = False
        hi: Optional[float] = None
        hi_strict = False
        ne_set: Set[float] = set()
        nonzero = False
        finite = False
        non_empty = False
        len_min: Optional[int] = None
        len_max: Optional[int] = None
        parity: Optional[str] = None
        div_set: Set[int] = set()
        prop_eq_map: Dict[str, str] = {}
        rel_preds: Set[str] = set()
        unknown_preds: Set[str] = set()
        disjunct_groups: List[Tuple["RefinementAlgebra", ...]] = []
        unsat_reasons: List[str] = []

        _CMP_SHORTHAND_RE = re.compile(r"^(>=|<=|==|!=|>|<)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$")

        def _split_disjunction(expr_s: str) -> List[str]:
            parts: List[str] = []
            buf: List[str] = []
            depth = 0
            quote: Optional[str] = None
            i = 0
            n_e = len(expr_s)
            while i < n_e:
                ch = expr_s[i]
                if quote is not None:
                    buf.append(ch)
                    if ch == quote and (i == 0 or expr_s[i - 1] != "\\"):
                        quote = None
                    i += 1
                    continue
                if ch in ("'", '"'):
                    quote = ch
                    buf.append(ch)
                    i += 1
                    continue
                if ch in "([{":
                    depth += 1
                    buf.append(ch)
                    i += 1
                    continue
                if ch in ")]}" and depth > 0:
                    depth -= 1
                    buf.append(ch)
                    i += 1
                    continue
                if depth == 0 and ch == "|":
                    parts.append("".join(buf).strip())
                    buf = []
                    i += 1
                    continue
                if depth == 0 and expr_s[i : i + 4].lower() == " or " and buf:
                    parts.append("".join(buf).strip())
                    buf = []
                    i += 4
                    continue
                buf.append(ch)
                i += 1
            parts.append("".join(buf).strip())
            return [p for p in parts if p]

        _NUMERIC_OR_BOOL_KV_KEYS: Set[str] = {
            "min", "gte", "ge", "gt", "max", "lte", "le", "lt", "eq", "ne", "neq",
            "range", "nonzero", "non_zero", "non_empty", "nonempty", "finite",
            "odd", "even", "divisible_by", "multiple_of",
            "len_min", "min_len", "min_length", "len_max", "max_len", "max_length", "len", "length",
        }

        _REL_BIN_RE = re.compile(r"^(lt|lte|le|gt|gte|ge|eq|ne|neq)\s*[:=]\s*@\s*([a-z_][a-z0-9_]*)$")
        _REL_ARITH_RE = re.compile(
            r"^(sum_lt|sum_lte|sum_le|sum_gt|sum_gte|sum_ge|sum_eq|prod_lt|prod_lte|prod_le|prod_gt|prod_gte|prod_ge|prod_eq)"
            r"\s*[:=]\s*@\s*([a-z_][a-z0-9_]*)\s*[:=]\s*([^\s]+)$"
        )

        def _tighten_lo(num: float, strict: bool) -> None:
            nonlocal lo, lo_strict
            if lo is None or num > lo or (num == lo and strict and not lo_strict):
                lo, lo_strict = num, strict

        def _tighten_hi(num: float, strict: bool) -> None:
            nonlocal hi, hi_strict
            if hi is None or num < hi or (num == hi and strict and not hi_strict):
                hi, hi_strict = num, strict

        for raw in raw_invs:
            s = str(raw or "").strip()
            if not s:
                continue
            disj_parts = _split_disjunction(s)
            if len(disj_parts) > 1:
                branches = tuple(RefinementAlgebra._from_invariants_tuple((dp,)) for dp in disj_parts)
                sat_branches = tuple(br for br in branches if not br.unsatisfiable)
                if not sat_branches:
                    unsat_reasons.append(f"unsatisfiable disjunction '{s}'")
                else:
                    disjunct_groups.append(sat_branches)
                continue
            low = s.lower()

            m_cmp = _CMP_SHORTHAND_RE.match(low)
            if m_cmp is not None:
                c_op, c_num_s = m_cmp.group(1), m_cmp.group(2)
                c_num = _parse_float_token(c_num_s)
                if c_num is not None:
                    if c_op == ">=":
                        _tighten_lo(c_num, False)
                    elif c_op == ">":
                        _tighten_lo(c_num, True)
                    elif c_op == "<=":
                        _tighten_hi(c_num, False)
                    elif c_op == "<":
                        _tighten_hi(c_num, True)
                    elif c_op == "==":
                        _tighten_lo(c_num, False)
                        _tighten_hi(c_num, False)
                    elif c_op == "!=":
                        ne_set.add(c_num)
                    continue

            if low in ("non_empty", "nonempty"):
                non_empty = True
                continue
            if low in ("nonzero", "non_zero"):
                nonzero = True
                continue
            if low == "positive":
                _tighten_lo(0.0, True)
                continue
            if low == "negative":
                _tighten_hi(0.0, True)
                continue
            if low in ("non_negative", "nonnegative"):
                _tighten_lo(0.0, False)
                continue
            if low in ("non_positive", "nonpositive"):
                _tighten_hi(0.0, False)
                continue
            if low == "finite":
                finite = True
                continue
            if low in ("odd", "even"):
                if parity is not None and parity != low:
                    unsat_reasons.append(f"contradictory parity '{parity}' and '{low}'")
                parity = low
                continue

            div_p = _parse_paren_int(low, "divisible_by") or _parse_paren_int(low, "multiple_of")
            if div_p is not None or (
                (low.startswith("divisible_by(") or low.startswith("multiple_of(")) and low.endswith(")")
            ):
                if div_p is None or div_p <= 0:
                    unsat_reasons.append(f"invalid divisor in '{s}'")
                else:
                    div_set.add(div_p)
                continue

            m_rbin = _REL_BIN_RE.match(low)
            if m_rbin is not None:
                r_op, r_other = m_rbin.group(1), m_rbin.group(2)
                canon_op = {"le": "lte", "ge": "gte", "ne": "neq"}.get(r_op, r_op)
                rel_preds.add(f"{canon_op}:@{r_other}")
                continue
            m_rarith = _REL_ARITH_RE.match(low)
            if m_rarith is not None:
                r_op, r_other, r_num_raw = m_rarith.group(1), m_rarith.group(2), m_rarith.group(3)
                try:
                    q_val = Fraction(r_num_raw)
                except Exception:
                    unsat_reasons.append(f"invalid rational constant in relational invariant '{s}'")
                else:
                    canon_op = r_op.replace("_le", "_lte").replace("_ge", "_gte")
                    rel_preds.add(f"{canon_op}:@{r_other}:{q_val.numerator}/{q_val.denominator}" if q_val.denominator != 1 else f"{canon_op}:@{r_other}:{q_val.numerator}")
                continue

            kv = _split_kv(low)
            if kv is not None:
                k, v = kv
                if k in ("min", "gte", "ge"):
                    num = _parse_float_token(v)
                    if num is not None:
                        _tighten_lo(num, False)
                        continue
                elif k == "gt":
                    num = _parse_float_token(v)
                    if num is not None:
                        _tighten_lo(num, True)
                        continue
                elif k in ("max", "lte", "le"):
                    num = _parse_float_token(v)
                    if num is not None:
                        _tighten_hi(num, False)
                        continue
                elif k == "lt":
                    num = _parse_float_token(v)
                    if num is not None:
                        _tighten_hi(num, True)
                        continue
                elif k == "eq":
                    num = _parse_float_token(v)
                    if num is not None:
                        _tighten_lo(num, False)
                        _tighten_hi(num, False)
                        continue
                elif k in ("ne", "neq"):
                    num = _parse_float_token(v)
                    if num is not None:
                        ne_set.add(num)
                        continue
                elif k == "range":
                    rng = _parse_range_token(v)
                    if rng is not None:
                        _tighten_lo(rng[0], rng[1])
                        _tighten_hi(rng[2], rng[3])
                        continue
                elif k in ("nonzero", "non_zero") and v in ("true", "1", "yes"):
                    nonzero = True
                    continue
                elif k in ("non_empty", "nonempty") and v in ("true", "1", "yes"):
                    non_empty = True
                    continue
                elif k == "finite" and v in ("true", "1", "yes"):
                    finite = True
                    continue
                elif k in ("odd", "even") and v in ("true", "1", "yes"):
                    if parity is not None and parity != k:
                        unsat_reasons.append(f"contradictory parity '{parity}' and '{k}'")
                    parity = k
                    continue
                elif k in ("divisible_by", "multiple_of"):
                    dv = _parse_int_token(v)
                    if dv is None or dv <= 0:
                        unsat_reasons.append(f"invalid divisor in '{s}'")
                    else:
                        div_set.add(dv)
                    continue
                elif k in ("len_min", "min_len", "min_length"):
                    lv = _parse_int_token(v)
                    if lv is not None:
                        len_min = max(len_min, lv) if len_min is not None else lv
                        continue
                elif k in ("len_max", "max_len", "max_length"):
                    lv = _parse_int_token(v)
                    if lv is not None:
                        len_max = min(len_max, lv) if len_max is not None else lv
                        continue
                elif k in ("len", "length"):
                    lv = _parse_int_token(v)
                    if lv is not None:
                        len_min = max(len_min, lv) if len_min is not None else lv
                        len_max = min(len_max, lv) if len_max is not None else lv
                        continue
                elif (
                    k not in _NUMERIC_OR_BOOL_KV_KEYS
                    and k.isidentifier()
                    and "=" in low
                    and v
                    and not any(ch.isspace() for ch in v)
                ):
                    if v not in ("any", "*"):
                        prev_pv = prop_eq_map.get(k)
                        if prev_pv is not None and prev_pv != v:
                            unsat_reasons.append(f"conflicting property '{k}' values '{prev_pv}' and '{v}'")
                        prop_eq_map[k] = v
                    continue

            unknown_preds.add(low)

        if lo is not None and hi is not None:
            if lo > hi or (lo == hi and (lo_strict or hi_strict)):
                op_l = ">" if lo_strict else ">="
                op_h = "<" if hi_strict else "<="
                unsat_reasons.append(f"empty interval ({op_l} {lo:g} and {op_h} {hi:g})")
            elif lo == hi and (lo in ne_set or (lo == 0.0 and nonzero)):
                unsat_reasons.append(f"singleton value {lo:g} excluded by disequality")

        eff_len_min = max(1, len_min) if (non_empty and len_min is not None) else (1 if non_empty else len_min)
        if len_max is not None and len_max < 0:
            unsat_reasons.append(f"negative len_max={len_max}")
        if eff_len_min is not None and len_max is not None and eff_len_min > len_max:
            unsat_reasons.append(f"empty length range (len_min={eff_len_min} > len_max={len_max})")

        div_lcm = 1
        for d in sorted(div_set):
            div_lcm = math.lcm(div_lcm, d)
        if parity == "odd" and div_lcm % 2 == 0:
            unsat_reasons.append(f"odd value cannot be divisible by {div_lcm}")

        if not unsat_reasons and (parity is not None or div_lcm > 1):
            all_excl = set(ne_set) | ({0.0} if nonzero else set())
            if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
                int_lo = math.floor(lo) + 1 if lo_strict else math.ceil(lo)
                int_hi = math.ceil(hi) - 1 if hi_strict else math.floor(hi)
                if int_lo > int_hi:
                    unsat_reasons.append(f"interval contains no integers for {parity or f'divisible_by({div_lcm})'}")
                else:
                    found_int = False
                    if parity == "odd":
                        rem = int_lo % div_lcm
                        cand = int_lo if rem == 0 else int_lo + (div_lcm - rem)
                        if cand % 2 == 0:
                            cand += div_lcm
                        step = 2 * div_lcm
                        checks = 0
                        while cand <= int_hi and checks <= len(all_excl) + 2:
                            if float(cand) not in all_excl:
                                found_int = True
                                break
                            cand += step
                            checks += 1
                    else:
                        step = math.lcm(div_lcm, 2 if parity == "even" else 1)
                        rem = int_lo % step
                        cand = int_lo if rem == 0 else int_lo + (step - rem)
                        checks = 0
                        while cand <= int_hi and checks <= len(all_excl) + 2:
                            if float(cand) not in all_excl:
                                found_int = True
                                break
                            cand += step
                            checks += 1
                    if not found_int:
                        unsat_reasons.append("bounded integer domain has no satisfying solution")

        return RefinementAlgebra(
            lo=lo,
            lo_strict=lo_strict,
            hi=hi,
            hi_strict=hi_strict,
            ne_vals=tuple(sorted(ne_set)),
            nonzero=nonzero,
            finite=finite,
            non_empty=non_empty,
            len_min=len_min,
            len_max=len_max,
            parity=parity,
            divisible_by=tuple(sorted(div_set)),
            prop_eq=tuple(sorted(prop_eq_map.items())),
            relational_predicates=tuple(sorted(rel_preds)),
            unknown_predicates=tuple(sorted(unknown_preds)),
            disjuncts=tuple(disjunct_groups),
            unsatisfiable=bool(unsat_reasons),
            unsat_reason="; ".join(unsat_reasons) if unsat_reasons else None,
        )

    def entails_status(self, other: "RefinementAlgebra", *, prod_props: Optional[Dict[str, Any]] = None) -> str:
        """Return tri-valued entailment status (SAT | UNSAT | UNDECIDED) for `self |= other`."""
        if self.unsatisfiable:
            return REFINEMENT_SAT
        if other.unsatisfiable:
            return REFINEMENT_UNSAT

        if self.disjuncts:
            # (A1 v A2) & rest |= other  iff  for every branch Ai, (Ai & rest) |= other.
            base_self = replace(self, disjuncts=())
            first_grp = self.disjuncts[0]
            rest_grps = self.disjuncts[1:]
            statuses: List[str] = []
            for br in first_grp:
                br_combined = (
                    RefinementAlgebra.from_invariants(br.to_invariants() + base_self.to_invariants())
                    if base_self.to_invariants()
                    else br
                )
                if rest_grps:
                    br_combined = replace(br_combined, disjuncts=rest_grps)
                statuses.append(br_combined.entails_status(other, prod_props=prod_props))
            if all(st == REFINEMENT_SAT for st in statuses):
                return REFINEMENT_SAT
            if any(st == REFINEMENT_UNSAT for st in statuses):
                return REFINEMENT_UNSAT
            return REFINEMENT_UNDECIDED

        if other.disjuncts:
            base_other = replace(other, disjuncts=())
            base_st = self.entails_status(base_other, prod_props=prod_props)
            if base_st != REFINEMENT_SAT:
                return base_st
            for grp in other.disjuncts:
                grp_sts = [self.entails_status(br, prod_props=prod_props) for br in grp]
                if any(st == REFINEMENT_SAT for st in grp_sts):
                    continue
                if any(st == REFINEMENT_UNDECIDED for st in grp_sts):
                    return REFINEMENT_UNDECIDED
                return REFINEMENT_UNSAT
            return REFINEMENT_SAT

        if other.lo is not None:
            if self.lo is None:
                return REFINEMENT_UNSAT
            if self.lo < other.lo:
                return REFINEMENT_UNSAT
            if self.lo == other.lo and other.lo_strict and not self.lo_strict:
                return REFINEMENT_UNSAT

        if other.hi is not None:
            if self.hi is None:
                return REFINEMENT_UNSAT
            if self.hi > other.hi:
                return REFINEMENT_UNSAT
            if self.hi == other.hi and other.hi_strict and not self.hi_strict:
                return REFINEMENT_UNSAT

        if other.effective_nonzero and not self.effective_nonzero:
            return REFINEMENT_UNSAT

        for req_ne in other.ne_vals:
            excluded = req_ne in self.ne_vals or (req_ne == 0.0 and self.effective_nonzero)
            if not excluded and self.lo is not None and (req_ne < self.lo or (req_ne == self.lo and self.lo_strict)):
                excluded = True
            if not excluded and self.hi is not None and (req_ne > self.hi or (req_ne == self.hi and self.hi_strict)):
                excluded = True
            if not excluded and self.parity == "odd" and req_ne.is_integer() and int(req_ne) % 2 == 0:
                excluded = True
            if not excluded and self.parity == "even" and (not req_ne.is_integer() or int(req_ne) % 2 != 0):
                excluded = True
            if not excluded and self.effective_div_lcm > 1 and (not req_ne.is_integer() or int(req_ne) % self.effective_div_lcm != 0):
                excluded = True
            if not excluded:
                return REFINEMENT_UNSAT

        if other.finite and not self.finite:
            has_finite_bounds = (
                self.lo is not None
                and self.hi is not None
                and math.isfinite(self.lo)
                and math.isfinite(self.hi)
            )
            if not has_finite_bounds:
                return REFINEMENT_UNSAT

        if other.non_empty:
            self_lmin = self.effective_len_min
            if not self.non_empty and (self_lmin is None or self_lmin < 1):
                return REFINEMENT_UNSAT

        if other.len_min is not None:
            self_lmin = self.effective_len_min
            if self_lmin is None or self_lmin < other.len_min:
                return REFINEMENT_UNSAT

        if other.len_max is not None:
            if self.len_max is None or self.len_max > other.len_max:
                return REFINEMENT_UNSAT

        is_exact_int_singleton = (
            self.lo is not None
            and self.hi is not None
            and not self.lo_strict
            and not self.hi_strict
            and self.lo == self.hi
            and math.isfinite(self.lo)
            and float(self.lo).is_integer()
        )
        exact_int_val = int(self.lo) if is_exact_int_singleton else None

        if other.parity == "odd":
            if self.parity != "odd" and not (exact_int_val is not None and exact_int_val % 2 != 0):
                return REFINEMENT_UNSAT
        if other.parity == "even":
            if (
                self.parity != "even"
                and self.effective_div_lcm % 2 != 0
                and not (exact_int_val is not None and exact_int_val % 2 == 0)
            ):
                return REFINEMENT_UNSAT

        if other.divisible_by:
            self_lcm = self.effective_div_lcm
            for req_d in other.divisible_by:
                if req_d <= 0:
                    return REFINEMENT_UNSAT
                if self_lcm % req_d != 0 and not (exact_int_val is not None and exact_int_val % req_d == 0):
                    return REFINEMENT_UNSAT

        if other.prop_eq:
            self_pmap = dict(self.prop_eq)
            ext_pmap = {str(k).strip().lower(): str(v).strip().lower() for k, v in (prod_props or {}).items() if v is not None}
            for pk, req_pv in other.prop_eq:
                eff_pv = self_pmap.get(pk) or ext_pmap.get(pk)
                if eff_pv != req_pv:
                    return REFINEMENT_UNSAT

        if other.relational_predicates:
            if not set(other.relational_predicates).issubset(set(self.relational_predicates)):
                rel_ok = self.entails_relational(other)
                if rel_ok is not True:
                    return REFINEMENT_UNSAT if rel_ok is False else REFINEMENT_UNDECIDED

        if other.unknown_predicates:
            u_set = set(self.unknown_predicates)
            if not set(other.unknown_predicates).issubset(u_set):
                return REFINEMENT_UNDECIDED

        return REFINEMENT_SAT

    def entails_relational(self, target: "RefinementAlgebra", *, var_name: str = "x") -> Optional[bool]:
        """Prove `self |= target.relational_predicates` using the SMT/LRA refinement engine."""
        if not target.relational_predicates:
            return True

        _rel_bin_re = re.compile(r"^(lt|lte|le|gt|gte|ge|eq|ne|neq)\s*[:=]\s*@\s*([a-z_][a-z0-9_]*)$")
        _rel_arith_re = re.compile(
            r"^(sum_lt|sum_lte|sum_le|sum_gt|sum_gte|sum_ge|sum_eq|prod_lt|prod_lte|prod_le|prod_gt|prod_gte|prod_ge|prod_eq)"
            r"\s*[:=]\s*@\s*([a-z_][a-z0-9_]*)\s*[:=]\s*([^\s]+)$"
        )

        def _translate_rel_pred(pred: str) -> str:
            p_s = str(pred or "").strip()
            _op_map = {
                "lt": "<", "lte": "<=", "le": "<=",
                "gt": ">", "gte": ">=", "ge": ">=",
                "eq": "==", "ne": "!=", "neq": "!=",
            }
            m_b = _rel_bin_re.match(p_s)
            if m_b:
                op_t = _op_map.get(m_b.group(1).lower())
                rhs_v = m_b.group(2)
                if op_t and rhs_v:
                    return f"{var_name} {op_t} {rhs_v}"
            m_a = _rel_arith_re.match(p_s)
            if m_a:
                head_a = m_a.group(1).lower()
                other_v = m_a.group(2)
                rhs_v = m_a.group(3)
                if "_" in head_a:
                    fn_a, op_k = head_a.split("_", 1)
                    op_t = _op_map.get(op_k)
                    if op_t:
                        arith_op = "+" if fn_a == "sum" else "*"
                        return f"{var_name} {arith_op} {other_v} {op_t} {rhs_v}"
            return p_s

        assumptions: List[str] = []
        if self.lo is not None and math.isfinite(self.lo):
            op = ">" if self.lo_strict else ">="
            assumptions.append(f"{var_name} {op} {self.lo!r}")
        if self.hi is not None and math.isfinite(self.hi):
            op = "<" if self.hi_strict else "<="
            assumptions.append(f"{var_name} {op} {self.hi!r}")
        if self.effective_nonzero:
            assumptions.append(f"{var_name} != 0")
        for nv in self.ne_vals:
            if math.isfinite(nv):
                assumptions.append(f"{var_name} != {nv!r}")
        assumptions.extend(_translate_rel_pred(p) for p in self.relational_predicates)
        try:
            engine = _get_shared_smt_engine()
            saw_unknown = False
            for pred in target.relational_predicates:
                verdict = engine.entails(assumptions, _translate_rel_pred(pred))
                if verdict.entailed is False:
                    return False
                if verdict.entailed is None:
                    saw_unknown = True
            return None if saw_unknown else True
        except Exception:
            return None

    def entails(self, other: "RefinementAlgebra", *, prod_props: Optional[Dict[str, Any]] = None) -> bool:
        """Return True iff `self |= other` evaluates strictly to REFINEMENT_SAT."""
        return self.entails_status(other, prod_props=prod_props) == REFINEMENT_SAT

    def evaluate_literal(self, val: Any, *, enum_values: Optional[Sequence[Any]] = None) -> Tuple[str, Optional[str]]:
        """Evaluate concrete literal against refinements, returning `(SAT | UNSAT | UNDECIDED, reason)`."""
        if self.unsatisfiable:
            return REFINEMENT_UNSAT, self.unsat_reason or "unsatisfiable refinement invariant"

        if enum_values:
            matched_enum = any(
                (type(val) is bool) == (type(ev) is bool) and val == ev
                for ev in enum_values
            )
            if not matched_enum:
                return REFINEMENT_UNSAT, f"value {val!r} not in allowed enum {list(enum_values)}"

        if self.disjuncts:
            base_self = replace(self, disjuncts=())
            base_st, base_err = base_self.evaluate_literal(val, enum_values=enum_values)
            if base_st != REFINEMENT_SAT:
                return base_st, base_err
            for grp in self.disjuncts:
                br_results = [br.evaluate_literal(val) for br in grp]
                if any(st == REFINEMENT_SAT for st, _ in br_results):
                    continue
                if any(st == REFINEMENT_UNDECIDED for st, _ in br_results):
                    und_msg = next((msg for st, msg in br_results if st == REFINEMENT_UNDECIDED and msg), "undecidable disjunction")
                    return REFINEMENT_UNDECIDED, und_msg
                branch_desc = " | ".join(" ".join(br.to_invariants()) or "pred" for br in grp)
                return REFINEMENT_UNSAT, f"value {val!r} violates ({branch_desc})"
            return REFINEMENT_SAT, None

        has_num = self._has_numeric_constraint()
        eff_lmin = self.effective_len_min

        if val is None:
            if has_num or eff_lmin is not None or self.len_max is not None:
                return REFINEMENT_UNSAT, "None violates active refinement constraint"
            if self.unknown_predicates:
                return REFINEMENT_UNDECIDED, f"Undecidable refinement predicate(s): {', '.join(self.unknown_predicates)}"
            return REFINEMENT_SAT, None

        if isinstance(val, (list, tuple)):
            n_items = len(val)
            if eff_lmin is not None and n_items < eff_lmin:
                return REFINEMENT_UNSAT, f"length {n_items} violates len_min={eff_lmin}"
            if self.len_max is not None and n_items > self.len_max:
                return REFINEMENT_UNSAT, f"length {n_items} violates len_max={self.len_max}"
            any_undecided: Optional[str] = None
            if has_num:
                if n_items == 0:
                    return REFINEMENT_UNSAT, f"empty {type(val).__name__} violates numeric refinement"
                elem_ref = replace(self, non_empty=False, len_min=None, len_max=None, unknown_predicates=())
                for elem in val:
                    st_e, err_e = elem_ref.evaluate_literal(elem)
                    if st_e == REFINEMENT_UNSAT:
                        return REFINEMENT_UNSAT, err_e
                    if st_e == REFINEMENT_UNDECIDED and any_undecided is None:
                        any_undecided = err_e
            if self.unknown_predicates:
                return REFINEMENT_UNDECIDED, f"Undecidable refinement predicate(s): {', '.join(self.unknown_predicates)}"
            if any_undecided is not None:
                return REFINEMENT_UNDECIDED, any_undecided
            return REFINEMENT_SAT, None

        if isinstance(val, (str, dict, set, bytes)):
            n_items = len(val)
            if eff_lmin is not None and n_items < eff_lmin:
                return REFINEMENT_UNSAT, f"length {n_items} violates len_min={eff_lmin}"
            if self.len_max is not None and n_items > self.len_max:
                return REFINEMENT_UNSAT, f"length {n_items} violates len_max={self.len_max}"
            if has_num:
                return REFINEMENT_UNSAT, f"non-numeric value {val!r} violates numeric refinement"
            if self.unknown_predicates:
                return REFINEMENT_UNDECIDED, f"Undecidable refinement predicate(s): {', '.join(self.unknown_predicates)}"
            return REFINEMENT_SAT, None

        if isinstance(val, bool):
            if has_num or eff_lmin is not None or self.len_max is not None:
                return REFINEMENT_UNSAT, f"boolean {val!r} violates numeric/length refinement"
            if self.unknown_predicates:
                return REFINEMENT_UNDECIDED, f"Undecidable refinement predicate(s): {', '.join(self.unknown_predicates)}"
            return REFINEMENT_SAT, None

        if isinstance(val, (int, float)):
            if eff_lmin is not None or self.len_max is not None:
                return REFINEMENT_UNSAT, f"scalar {val!r} violates length refinement"
            fval = float(val)
            if math.isnan(fval) or ((self.finite or self.lo is not None or self.hi is not None) and not math.isfinite(fval)):
                return REFINEMENT_UNSAT, f"non-finite value {val!r} violates finite/bounded invariant"
            if self.lo is not None:
                if fval < self.lo or (self.lo_strict and fval == self.lo):
                    op = ">" if self.lo_strict else ">="
                    return REFINEMENT_UNSAT, f"value {val} violates {op} {self.lo:g}"
            if self.hi is not None:
                if fval > self.hi or (self.hi_strict and fval == self.hi):
                    op = "<" if self.hi_strict else "<="
                    return REFINEMENT_UNSAT, f"value {val} violates {op} {self.hi:g}"
            if self.effective_nonzero and fval == 0.0:
                return REFINEMENT_UNSAT, f"value {val} violates nonzero invariant"
            for nv in self.ne_vals:
                if fval == nv:
                    return REFINEMENT_UNSAT, f"value {val} violates != {nv:g}"
            if self.parity == "odd" and not (fval.is_integer() and int(fval) % 2 != 0):
                return REFINEMENT_UNSAT, f"value {val} violates odd invariant"
            if self.parity == "even" and not (fval.is_integer() and int(fval) % 2 == 0):
                return REFINEMENT_UNSAT, f"value {val} violates even invariant"
            for d in self.divisible_by:
                if not (fval.is_integer() and int(fval) % d == 0):
                    return REFINEMENT_UNSAT, f"value {val} violates divisible_by({d})"
            if self.unknown_predicates:
                return REFINEMENT_UNDECIDED, f"Undecidable refinement predicate(s): {', '.join(self.unknown_predicates)}"
            return REFINEMENT_SAT, None

        if has_num or eff_lmin is not None or self.len_max is not None:
            return REFINEMENT_UNSAT, f"value {val!r} violates active refinement"
        if self.unknown_predicates:
            return REFINEMENT_UNDECIDED, f"Undecidable refinement predicate(s): {', '.join(self.unknown_predicates)}"
        return REFINEMENT_SAT, None

    def check_literal(self, val: Any, *, enum_values: Optional[Sequence[Any]] = None) -> Tuple[bool, Optional[str]]:
        """Validate a concrete literal value; returns True iff evaluation status is strictly SAT."""
        status, reason = self.evaluate_literal(val, enum_values=enum_values)
        return status == REFINEMENT_SAT, reason

    @staticmethod
    def evaluate_relational_invariants(
        slot_invariants: Dict[str, Sequence[str]],
        bound_values: Dict[str, Any],
    ) -> Tuple[str, Optional[str]]:
        """
        Evaluate exact rational relational/linear cross-slot constraints (`lt:@slot`,
        `sum_lte:@slot:1.0`, `prod_eq:@slot:12`, etc.) across concrete bound slot values.
        """
        def _to_frac(raw: Any) -> Optional[Fraction]:
            if raw is None or isinstance(raw, bool):
                return None
            if isinstance(raw, Fraction):
                return raw
            if isinstance(raw, int):
                return Fraction(raw)
            if isinstance(raw, float):
                if not math.isfinite(raw):
                    return None
                return Fraction(str(raw))
            if isinstance(raw, str):
                s = raw.strip()
                if not s:
                    return None
                try:
                    return Fraction(s)
                except Exception:
                    return None
            return None

        def _cmp(op: str, a: Fraction, b: Fraction) -> bool:
            if op == "lt":
                return a < b
            if op == "lte":
                return a <= b
            if op == "gt":
                return a > b
            if op == "gte":
                return a >= b
            if op == "eq":
                return a == b
            if op == "neq":
                return a != b
            return True

        norm_bounds = {str(k).strip().lower(): v for k, v in bound_values.items()}
        undecided_msg: Optional[str] = None
        for slot_k, invs in slot_invariants.items():
            if not invs:
                continue
            sk_l = str(slot_k).strip().lower()
            if sk_l not in norm_bounds:
                continue
            alg = RefinementAlgebra.from_invariants(invs)
            if not alg.relational_predicates:
                continue
            lhs = _to_frac(norm_bounds[sk_l])
            if lhs is None:
                if undecided_msg is None:
                    undecided_msg = (
                        f"slot '{slot_k}' value {norm_bounds[sk_l]!r} is non-numeric; "
                        f"cannot decide relational invariant(s)"
                    )
                continue
            for rel in alg.relational_predicates:
                parts = rel.split(":")
                if len(parts) < 2:
                    if undecided_msg is None:
                        undecided_msg = f"malformed relational invariant '{rel}' on slot '{slot_k}'"
                    continue
                op = parts[0]
                other_raw = parts[1].lstrip("@")
                other_k = other_raw.strip().lower()
                if other_k not in norm_bounds:
                    if undecided_msg is None:
                        undecided_msg = (
                            f"slot '{slot_k}' relational invariant '{rel}' undecided because "
                            f"'{other_raw}' is unbound"
                        )
                    continue
                rhs = _to_frac(norm_bounds[other_k])
                if rhs is None:
                    if undecided_msg is None:
                        undecided_msg = (
                            f"slot '{slot_k}' relational invariant '{rel}' undecided because "
                            f"'{other_raw}' ({norm_bounds[other_k]!r}) is non-numeric"
                        )
                    continue
                if "_" not in op:
                    if not _cmp(op, lhs, rhs):
                        return REFINEMENT_UNSAT, f"slot '{slot_k}' ({lhs}) violates relational invariant '{rel}' vs '{other_raw}' ({rhs})"
                elif len(parts) == 3:
                    comb_kind, cmp_op = op.split("_", 1)
                    try:
                        target_q = Fraction(parts[2])
                    except Exception:
                        if undecided_msg is None:
                            undecided_msg = f"malformed relational target in '{rel}' on slot '{slot_k}'"
                        continue
                    val_expr = (lhs + rhs) if comb_kind == "sum" else (lhs * rhs)
                    if not _cmp(cmp_op, val_expr, target_q):
                        return REFINEMENT_UNSAT, f"slots '{slot_k}' ({lhs}) & '{other_raw}' ({rhs}) violate '{rel}'"
                else:
                    if undecided_msg is None:
                        undecided_msg = f"malformed relational invariant '{rel}' on slot '{slot_k}'"
        if undecided_msg is not None:
            return REFINEMENT_UNDECIDED, undecided_msg
        return REFINEMENT_SAT, None

    def join(self, other: "RefinementAlgebra") -> "RefinementAlgebra":
        """Least upper bound: outer interval hull, bottom identity, GCD divisors, and common predicates."""
        if self.unsatisfiable:
            return other
        if other.unsatisfiable:
            return self

        if self.lo is not None and other.lo is not None:
            if self.lo < other.lo:
                j_lo, j_lo_strict = self.lo, self.lo_strict
            elif other.lo < self.lo:
                j_lo, j_lo_strict = other.lo, other.lo_strict
            else:
                j_lo, j_lo_strict = self.lo, (self.lo_strict and other.lo_strict)
        else:
            j_lo, j_lo_strict = None, False

        if self.hi is not None and other.hi is not None:
            if self.hi > other.hi:
                j_hi, j_hi_strict = self.hi, self.hi_strict
            elif other.hi > self.hi:
                j_hi, j_hi_strict = other.hi, other.hi_strict
            else:
                j_hi, j_hi_strict = self.hi, (self.hi_strict and other.hi_strict)
        else:
            j_hi, j_hi_strict = None, False

        j_nz = self.effective_nonzero and other.effective_nonzero
        j_ne = tuple(sorted(set(self.ne_vals) & set(other.ne_vals)))
        j_fin = self.finite and other.finite
        s_lmin = self.effective_len_min
        o_lmin = other.effective_len_min
        j_lmin = min(s_lmin, o_lmin) if (s_lmin is not None and o_lmin is not None) else None
        j_lmax = max(self.len_max, other.len_max) if (self.len_max is not None and other.len_max is not None) else None
        j_ne_flag = self.non_empty and other.non_empty
        j_par = self.parity if self.parity == other.parity else None
        j_gcd = math.gcd(self.effective_div_lcm, other.effective_div_lcm)
        j_divs = (j_gcd,) if j_gcd > 1 and j_par != "even" else ((j_gcd,) if j_gcd > 2 else ())
        other_pmap = dict(other.prop_eq)
        j_prop_eq = tuple((k, v) for k, v in self.prop_eq if other_pmap.get(k) == v)
        j_unk = tuple(sorted(set(self.unknown_predicates) & set(other.unknown_predicates)))
        j_disj: Tuple[Tuple["RefinementAlgebra", ...], ...] = ()
        if self.disjuncts and other.disjuncts:
            # Outer hull over matching disjunctive groups: preserve branches present on both sides.
            common_grps = tuple(g for g in self.disjuncts if g in other.disjuncts)
            j_disj = common_grps

        return RefinementAlgebra(
            lo=j_lo,
            lo_strict=j_lo_strict,
            hi=j_hi,
            hi_strict=j_hi_strict,
            ne_vals=j_ne,
            nonzero=j_nz,
            finite=j_fin,
            non_empty=j_ne_flag,
            len_min=j_lmin,
            len_max=j_lmax,
            parity=j_par,
            divisible_by=j_divs,
            prop_eq=j_prop_eq,
            relational_predicates=tuple(sorted(set(self.relational_predicates) & set(other.relational_predicates))),
            unknown_predicates=j_unk,
            disjuncts=j_disj,
        )

    def to_invariants(self) -> Tuple[str, ...]:
        items: List[str] = []
        if self.lo is not None:
            key = "gt" if self.lo_strict else "min"
            items.append(f"{key}={self.lo:g}")
        if self.hi is not None:
            key = "lt" if self.hi_strict else "max"
            items.append(f"{key}={self.hi:g}")
        for nv in self.ne_vals:
            items.append(f"ne={nv:g}")
        if self.nonzero:
            items.append("nonzero=true")
        if self.finite:
            items.append("finite")
        if self.non_empty:
            items.append("non_empty")
        if self.len_min is not None:
            items.append(f"len_min={self.len_min}")
        if self.len_max is not None:
            items.append(f"len_max={self.len_max}")
        if self.parity:
            items.append(self.parity)
        for d in self.divisible_by:
            items.append(f"divisible_by({d})")
        for pk, pv in self.prop_eq:
            items.append(f"{pk}={pv}")
        items.extend(self.relational_predicates)
        items.extend(self.unknown_predicates)
        for grp in self.disjuncts:
            items.append(" | ".join(",".join(br.to_invariants()) for br in grp))
        return tuple(items)


class UnitAlgebra:
    """Declarative dimensional and affine physical/domain unit conversion algebra."""

    def __init__(self, units: Optional[Dict[str, Any]] = None) -> None:
        self.units: Dict[str, Any] = {}
        self._exact_map: Dict[str, Any] = {}
        self._ci_map: Dict[str, Any] = {}
        ci_conflicts: Set[str] = set()

        for sym_k, spec in (units or {}).items():
            sym = str(get_attr(spec, "symbol", None) or sym_k or "").strip()
            if not sym:
                continue
            self.units[sym] = spec
            self._exact_map[sym] = spec
            sym_l = sym.lower()
            if sym_l in self._ci_map and self._ci_map[sym_l] is not spec:
                ci_conflicts.add(sym_l)
            else:
                self._ci_map[sym_l] = spec
            for raw_al in (get_attr(spec, "aliases", None) or ()):
                al = str(raw_al or "").strip()
                if not al:
                    continue
                self._exact_map.setdefault(al, spec)
                al_l = al.lower()
                if al_l not in self._ci_map:
                    self._ci_map[al_l] = spec
                elif self._ci_map[al_l] is not spec:
                    ci_conflicts.add(al_l)

        for amb in ci_conflicts:
            self._ci_map.pop(amb, None)

    def resolve_unit(self, token: str) -> Optional[Any]:
        t = str(token or "").strip()
        if not t:
            return None
        if t in self._exact_map:
            return self._exact_map[t]
        return self._ci_map.get(t.lower())

    @staticmethod
    def parse_quantity(raw: Any) -> Optional[Tuple[float, Optional[str]]]:
        """Parse int/float or `'15 mK'` string into `(numeric_value, unit_token_or_None)`."""
        if isinstance(raw, bool):
            return None
        if isinstance(raw, (int, float)):
            fv = float(raw)
            return (fv, None) if math.isfinite(fv) else None
        if not isinstance(raw, str):
            return None
        s = raw.strip()
        if not s:
            return None

        n = len(s)
        i = 0
        if s[i] in ("+", "-"):
            i += 1
        saw_digit = False
        while i < n and s[i].isdigit():
            saw_digit = True
            i += 1
        if i < n and s[i] == ".":
            i += 1
            while i < n and s[i].isdigit():
                saw_digit = True
                i += 1
        if not saw_digit:
            return None
        if i < n and s[i] in ("e", "E"):
            exp_idx = i + 1
            if exp_idx < n and s[exp_idx] in ("+", "-"):
                exp_idx += 1
            if exp_idx < n and s[exp_idx].isdigit():
                i = exp_idx
                while i < n and s[i].isdigit():
                    i += 1

        try:
            num = float(s[:i])
        except ValueError:
            return None
        if not math.isfinite(num):
            return None

        rest = s[i:].strip()
        if not rest:
            return num, None
        if any(ch.isspace() for ch in rest):
            return None
        return num, rest

    def convert(self, value: float, from_unit: str, to_unit: str) -> Tuple[bool, Optional[float], Optional[str]]:
        u_from = self.resolve_unit(from_unit)
        u_to = self.resolve_unit(to_unit)
        if u_from is None or u_to is None:
            return False, None, f"Unknown unit in conversion: {from_unit!r} -> {to_unit!r}"
        dim_from = str(get_attr(u_from, "dimension", "") or "").strip().lower()
        dim_to = str(get_attr(u_to, "dimension", "") or "").strip().lower()
        if dim_from != dim_to:
            return False, None, f"Incompatible unit dimensions: '{from_unit}' ({dim_from}) vs '{to_unit}' ({dim_to})"
        s_from = float(get_attr(u_from, "scale_to_base", 1.0))
        o_from = float(get_attr(u_from, "offset_to_base", 0.0))
        s_to = float(get_attr(u_to, "scale_to_base", 1.0))
        o_to = float(get_attr(u_to, "offset_to_base", 0.0))
        if s_to == 0.0:
            return False, None, f"Zero scale_to_base on target unit '{to_unit}'"
        base_val = float(value) * s_from + o_from
        out_val = (base_val - o_to) / s_to
        return True, out_val, None

    def coerce_value(self, raw: Any, target_unit: Optional[str]) -> Tuple[bool, Any, Optional[str]]:
        if not target_unit:
            return True, raw, None
        if isinstance(raw, (list, tuple)):
            converted: List[Any] = []
            for item in raw:
                ok_i, val_i, err_i = self.coerce_value(item, target_unit)
                if not ok_i:
                    return False, None, err_i
                converted.append(val_i)
            return True, (tuple(converted) if isinstance(raw, tuple) else converted), None

        parsed = self.parse_quantity(raw)
        if parsed is None:
            return False, None, f"Cannot parse quantity {raw!r} for unit '{target_unit}'"
        num, src_unit = parsed
        if src_unit is None:
            return True, raw, None
        return self.convert(num, src_unit, target_unit)

    def coerce_contextual_quantity(
        self,
        raw: Any,
        slot_name: str,
        slot_desc: str = "",
    ) -> Any:
        """
        Convert a quantity string (e.g. `'65.0 pm'`) to its numeric magnitude when its unit
        matches identifiers declared in `slot_name`/`slot_desc` or via `resolve_unit`.
        """
        if not isinstance(raw, str):
            return raw
        parsed = self.parse_quantity(raw)
        if parsed is None:
            return raw
        num, src_unit = parsed
        if not src_unit:
            return raw
        slot_toks: Set[str] = set()
        for piece in (slot_name, slot_desc):
            cleaned = "".join(ch if ch.isalnum() else " " for ch in str(piece or "").lower())
            for tok in cleaned.split():
                if tok:
                    slot_toks.add(tok)
        if not slot_toks:
            return raw
        unit_toks: Set[str] = {src_unit.strip().lower()}
        u_spec = self.resolve_unit(src_unit)
        if u_spec is not None:
            sym = str(get_attr(u_spec, "symbol", "") or "").strip().lower()
            if sym:
                unit_toks.add(sym)
            for al in (get_attr(u_spec, "aliases", None) or ()):
                al_l = str(al or "").strip().lower()
                if al_l:
                    unit_toks.add(al_l)
        if not (unit_toks & slot_toks):
            return raw
        return num


class TemporalAlgebra:
    """Domain-agnostic, locale-independent calendar date normalization and grounding verifier."""

    _UNICODE_SCRIPT_DATE_RE = re.compile(
        r"(\d{4})\s*([^\d\s:/.\-,]+)\s*(\d{1,2})\s*([^\d\s:/.\-,]+)\s*(\d{1,2})(?:\s*([^\d\s:/.\-,]+))?"
    )
    _ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[Zz]|[+-]\d{2}:?\d{2})?)?\b")
    _NUM_DATE_RE = re.compile(r"^(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})$")
    _ORDINAL_SYMBOLS: Set[str] = {"º", "ª"}
    _MONTH_TABLE_CACHE: Optional[Dict[str, int]] = None

    @staticmethod
    def _is_unicode_letter_sep(sep: Optional[str]) -> bool:
        if not sep:
            return True
        return all(unicodedata.category(ch).startswith("L") for ch in sep)

    @classmethod
    def _month_lookup(cls) -> Dict[str, int]:
        if cls._MONTH_TABLE_CACHE is not None:
            return cls._MONTH_TABLE_CACHE
        table: Dict[str, int] = {}
        try:
            with calendar.different_locale("C"):
                for idx in range(1, 13):
                    for raw_nm in (calendar.month_name[idx], calendar.month_abbr[idx]):
                        norm_nm = unicodedata.normalize("NFKC", str(raw_nm or "")).strip(".").casefold()
                        if norm_nm:
                            table[norm_nm] = idx
        except Exception:
            pass
        try:
            for idx in range(1, 13):
                for raw_nm in (calendar.month_name[idx], calendar.month_abbr[idx]):
                    norm_nm = unicodedata.normalize("NFKC", str(raw_nm or "")).strip(".").casefold()
                    if norm_nm:
                        table.setdefault(norm_nm, idx)
        except Exception:
            pass
        cls._MONTH_TABLE_CACHE = table
        return table

    @classmethod
    def _strip_unicode_edge_punct(cls, token: str) -> str:
        s = unicodedata.normalize("NFKC", str(token or ""))
        start = 0
        end = len(s)
        while start < end and unicodedata.category(s[start]).startswith(("P", "S")):
            start += 1
        while end > start and unicodedata.category(s[end - 1]).startswith(("P", "S")):
            if s[end - 1] in cls._ORDINAL_SYMBOLS:
                break
            end -= 1
        return s[start:end]

    @classmethod
    def _clean_ordinal_tokens(cls, text: str) -> str:
        """Locale-agnostic strip of Unicode punctuation and ordinal suffixes on day integers (1..31)."""
        norm = unicodedata.normalize("NFKC", str(text or ""))
        out: List[str] = []
        for raw_tok in norm.split():
            core = cls._strip_unicode_edge_punct(raw_tok)
            if not core:
                continue
            idx = 0
            while idx < len(core) and core[idx].isdigit():
                idx += 1
            suffix = core[idx:]
            if (
                1 <= idx <= 2
                and suffix
                and (
                    (suffix.isalpha() and 1 <= len(suffix) <= 2)
                    or all(ch in cls._ORDINAL_SYMBOLS for ch in suffix)
                )
            ):
                day_num = int(core[:idx])
                if 1 <= day_num <= 31:
                    out.append(core[:idx])
                    continue
            out.append(core)
        return " ".join(out)

    @classmethod
    def _safe_date_tuple(cls, year: int, month: int, day: int) -> Optional[Tuple[int, int, int]]:
        try:
            dt = datetime(int(year), int(month), int(day))
            return (dt.year, dt.month, dt.day)
        except ValueError:
            return None

    @classmethod
    def _lookup_month(cls, tok: str) -> Optional[int]:
        clean = cls._strip_unicode_edge_punct(tok).casefold()
        return cls._month_lookup().get(clean)

    @classmethod
    def parse_calendar_date(cls, text: str) -> Optional[Tuple[int, int, int]]:
        """Parse an isolated date or ISO-8601 timestamp into canonical `(year, month, day)` without locale dependency."""
        raw = unicodedata.normalize("NFKC", str(text or "").strip())
        if not raw or len(raw) > 48:
            return None

        # 1. Script-agnostic Unicode letter-separated calendar date (e.g. YYYY<L>MM<L>DD<L>)
        m_ud = cls._UNICODE_SCRIPT_DATE_RE.fullmatch(raw)
        if (
            m_ud is not None
            and cls._is_unicode_letter_sep(m_ud.group(2))
            and cls._is_unicode_letter_sep(m_ud.group(4))
            and cls._is_unicode_letter_sep(m_ud.group(6))
        ):
            parsed_ud = cls._safe_date_tuple(int(m_ud.group(1)), int(m_ud.group(3)), int(m_ud.group(5)))
            if parsed_ud is not None:
                return parsed_ud

        # 2. ISO-8601 full date or timestamp
        iso_cand = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
        if len(iso_cand) >= 10 and iso_cand[4] == "-" and iso_cand[7] == "-":
            try:
                dt = datetime.fromisoformat(iso_cand)
                return (dt.year, dt.month, dt.day)
            except ValueError:
                pass

        # 3. Numeric separator dates (YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD, DD.MM.YYYY, MM/DD/YYYY, DD/MM/YYYY, ...)
        s = cls._clean_ordinal_tokens(raw)
        if not s:
            return None
        m_num = cls._NUM_DATE_RE.fullmatch(s)
        if m_num is not None:
            a, sep, b, c = int(m_num.group(1)), m_num.group(2), int(m_num.group(3)), int(m_num.group(4))
            if len(m_num.group(1)) == 4:
                return cls._safe_date_tuple(a, b, c)
            if len(m_num.group(4)) == 4:
                # Dot separator defaults to DD.MM.YYYY; slash/dash tries MM/DD/YYYY then DD/MM/YYYY.
                order = ((c, b, a), (c, a, b)) if sep == "." else ((c, a, b), (c, b, a))
                for y_v, m_v, d_v in order:
                    parsed = cls._safe_date_tuple(y_v, m_v, d_v)
                    if parsed is not None:
                        return parsed
            return None

        # 4. Named-month dates using locale-independent month lookup table (no strptime %B/%b).
        parts = s.split()
        if len(parts) == 3:
            p0, p1, p2 = parts[0], parts[1], parts[2]
            m0 = cls._lookup_month(p0)
            m1 = cls._lookup_month(p1)
            # <Month> <D> <Y>
            if m0 is not None and p1.isdigit() and p2.isdigit() and len(p2) == 4:
                return cls._safe_date_tuple(int(p2), m0, int(p1))
            # <D> <Month> <Y>
            if p0.isdigit() and m1 is not None and p2.isdigit() and len(p2) == 4:
                return cls._safe_date_tuple(int(p2), m1, int(p0))
            # <Y> <Month> <D>
            if p0.isdigit() and len(p0) == 4 and m1 is not None and p2.isdigit():
                return cls._safe_date_tuple(int(p0), m1, int(p2))
        return None

    @classmethod
    def extract_prompt_dates(cls, prompt: str) -> Set[Tuple[int, int, int]]:
        """Extract all normalized `(year, month, day)` tuples appearing across token windows and ISO/CJK spans."""
        dates: Set[Tuple[int, int, int]] = set()
        raw = unicodedata.normalize("NFKC", str(prompt or ""))
        for m_iso in cls._ISO_TS_RE.finditer(raw):
            parsed = cls.parse_calendar_date(m_iso.group(0))
            if parsed is not None:
                dates.add(parsed)
        for m_ud in cls._UNICODE_SCRIPT_DATE_RE.finditer(raw):
            if (
                cls._is_unicode_letter_sep(m_ud.group(2))
                and cls._is_unicode_letter_sep(m_ud.group(4))
                and cls._is_unicode_letter_sep(m_ud.group(6))
            ):
                parsed = cls._safe_date_tuple(int(m_ud.group(1)), int(m_ud.group(3)), int(m_ud.group(5)))
                if parsed is not None:
                    dates.add(parsed)
        for tok in raw.split():
            core = cls._strip_unicode_edge_punct(tok)
            parsed = cls.parse_calendar_date(core)
            if parsed is not None:
                dates.add(parsed)
        words = cls._clean_ordinal_tokens(raw).split()
        for win in (2, 3, 4):
            for i in range(max(0, len(words) - win + 1)):
                cand = " ".join(words[i : i + win])
                parsed = cls.parse_calendar_date(cand)
                if parsed is not None:
                    dates.add(parsed)
        return dates

    @classmethod
    def is_date_grounded_in_prompt(cls, value: str, prompt: str) -> bool:
        """Return True iff `value` parses as a calendar date equivalent to one explicitly stated in `prompt`."""
        target = cls.parse_calendar_date(value)
        if target is None:
            return False
        return target in cls.extract_prompt_dates(prompt)


_PRODUCT_WILDCARDS: Tuple[str, ...] = ("", "*", "?", "any", "none", "_")


def _is_concrete_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_opaque_indexed_product(
    cons_seq: Sequence[Union[int, str, None]],
    prod_arity: Optional[Union[int, str]],
    shared_cons_bindings: Optional[Dict[str, Union[int, str]]],
) -> bool:
    """Permit missing producer tuple ONLY when arity matches and consumer entries are fresh distinct symbols/wildcards."""
    if not _is_concrete_int(prod_arity) or int(prod_arity) != len(cons_seq):
        return False
    seen_syms: Set[str] = set()
    new_bindings: Dict[str, Union[int, str]] = {}
    for c_dim in cons_seq:
        if _is_concrete_int(c_dim):
            return False
        if c_dim is None:
            continue
        sym = str(c_dim).strip()
        if sym.lower() in _PRODUCT_WILDCARDS:
            continue
        if sym in seen_syms:
            return False
        if shared_cons_bindings is not None and sym in shared_cons_bindings:
            return False
        seen_syms.add(sym)
        if shared_cons_bindings is not None:
            new_bindings[sym] = f"opaque_dim:{sym}"
    if shared_cons_bindings is not None:
        shared_cons_bindings.update(new_bindings)
    return True


def unify_indexed_product(
    prod_seq: Optional[Sequence[Union[int, str, None]]],
    cons_seq: Optional[Sequence[Union[int, str, None]]],
    *,
    prod_arity: Optional[Union[int, str]] = None,
    strict: bool = True,
    shared_cons_bindings: Optional[Dict[str, Union[int, str]]] = None,
) -> bool:
    """
    Unify variable-arity indexed product tuples across shared symbolic dimension variables.

    Under `strict=True`, absent producers (`prod_seq is None`) are rejected unless
    `prod_arity` matches `len(cons_seq)` and every consumer entry is a wildcard or
    fresh distinct unbound symbolic variable.
    """
    if cons_seq is None:
        return True

    if prod_seq is None:
        if not strict:
            return True
        return _validate_opaque_indexed_product(cons_seq, prod_arity, shared_cons_bindings)

    if len(prod_seq) != len(cons_seq):
        return False

    cons_bindings: Dict[str, Any] = dict(shared_cons_bindings or ())
    prod_bindings: Dict[str, Any] = {}
    opaque_idx = 0
    for p_dim, c_dim in zip(prod_seq, cons_seq):
        if c_dim is None:
            continue
        if p_dim is None:
            if not strict:
                continue
            if _is_concrete_int(c_dim):
                return False
            sym = str(c_dim).strip()
            if sym.lower() not in _PRODUCT_WILDCARDS:
                if sym in cons_bindings:
                    return False
                opaque_idx += 1
                cons_bindings[sym] = f"opaque_dim:{sym}:{opaque_idx}"
            continue
        if _is_concrete_int(p_dim) and _is_concrete_int(c_dim):
            if int(p_dim) != int(c_dim):
                return False
            continue
        if isinstance(c_dim, str):
            sym = c_dim.strip()
            if sym.lower() not in _PRODUCT_WILDCARDS:
                c_target: Optional[Union[int, str]] = None
                if _is_concrete_int(p_dim):
                    c_target = int(p_dim)
                elif isinstance(p_dim, str) and p_dim.strip().lower() not in _PRODUCT_WILDCARDS:
                    c_target = f"sym:{p_dim.strip()}"
                if c_target is not None:
                    if sym in cons_bindings and cons_bindings[sym] != c_target:
                        return False
                    cons_bindings[sym] = c_target
        if isinstance(p_dim, str):
            p_sym = p_dim.strip()
            if p_sym.lower() not in _PRODUCT_WILDCARDS:
                p_target: Optional[Union[int, str]] = None
                if _is_concrete_int(c_dim):
                    p_target = int(c_dim)
                elif isinstance(c_dim, str) and c_dim.strip().lower() not in _PRODUCT_WILDCARDS:
                    p_target = f"sym:{c_dim.strip()}"
                if p_target is not None:
                    if p_sym in prod_bindings and prod_bindings[p_sym] != p_target:
                        return False
                    prod_bindings[p_sym] = p_target

    if shared_cons_bindings is not None:
        shared_cons_bindings.update(cons_bindings)
    return True


def join_indexed_product(
    s1: Optional[Sequence[Union[int, str, None]]],
    s2: Optional[Sequence[Union[int, str, None]]],
) -> Optional[Tuple[Union[int, str, None], ...]]:
    """Compute pointwise hull of two indexed product tuples."""
    if s1 is None or s2 is None or len(s1) != len(s2):
        return None
    return tuple(d1 if d1 == d2 else None for d1, d2 in zip(s1, s2))


class PropertyAlgebra:
    """
    Universal Axis-2 Structural Property Product Algebra driven solely by manifest-declared
    `PropertyLawSpec` rules across 4 combinators:
      - `discrete_eq` (equality + single-uppercase-letter type-variable unification)
      - `indexed_product` (tuple unification + optional arity property)
      - `superset_of` (powerset containment prod >= cons)
      - `poset_order` (numeric order or manifest parent DAG reachability)
    """

    @staticmethod
    def _single_upper_var(val: Any) -> Optional[str]:
        if isinstance(val, str):
            s = val.strip()
            if len(s) == 1 and s.isalpha() and s.isupper():
                return s
        return None

    @staticmethod
    def is_symbolic_value(val: Any, wildcards: Sequence[str] = ("any", "*")) -> bool:
        if val is None:
            return True
        if isinstance(val, str):
            s = val.strip()
            if not s or s.lower() in {w.lower() for w in wildcards}:
                return True
            if len(s) == 1 and s.isalpha() and s.isupper():
                return True
        return False

    @staticmethod
    def default_law_for_value(val: Any) -> PropertyLawSpec:
        if isinstance(val, (list, tuple)):
            return PropertyLawSpec(law="indexed_product")
        return PropertyLawSpec(law="discrete_eq")

    @staticmethod
    def _resolve_law(key: str, cons_val: Any, property_schema: Optional[Dict[str, Any]]) -> PropertyLawSpec:
        if property_schema:
            spec = property_schema.get(key) or property_schema.get(key.lower())
            if isinstance(spec, PropertyLawSpec):
                return spec
            if isinstance(spec, dict):
                return PropertyLawSpec(**spec)
        return PropertyAlgebra.default_law_for_value(cons_val)

    @staticmethod
    def _norm_discrete(val: Any) -> Any:
        if isinstance(val, str):
            return val.strip().lower()
        return val

    @staticmethod
    def _poset_reachable(src: str, dst: str, parents: Dict[str, List[str]]) -> bool:
        s_l = src.strip().lower()
        d_l = dst.strip().lower()
        if s_l == d_l:
            return True
        norm_g = {
            str(k).strip().lower(): [str(p).strip().lower() for p in (ps or ())]
            for k, ps in parents.items()
        }
        seen: Set[str] = {s_l}
        q = [s_l]
        while q:
            cur = q.pop(0)
            for par in norm_g.get(cur, ()):
                if par == d_l:
                    return True
                if par not in seen:
                    seen.add(par)
                    q.append(par)
        return False

    @classmethod
    def unify_property(
        cls,
        key: str,
        prod_val: Any,
        cons_val: Any,
        law_spec: PropertyLawSpec,
        uenv: Optional[UnificationEnv],
        *,
        prod_props: Optional[Dict[str, Any]] = None,
        strict: bool = True,
    ) -> bool:
        law = law_spec.law
        wilds = tuple(law_spec.polymorphic_wildcards or ("any", "*"))
        eff_strict = strict if law_spec.strict_absent is None else bool(law_spec.strict_absent)

        if cons_val is None:
            return True

        if law == "shape":
            if prod_val is not None:
                sp = ShapeAlgebra.parse(prod_val)
                sc = ShapeAlgebra.parse(cons_val)
                if sp is not None and sc is not None:
                    vmap = uenv.prop_vars.setdefault(key, {}) if uenv is not None else None
                    init_env = (
                        {sym: int(val) for sym, val in vmap.items() if isinstance(val, int) and not isinstance(val, bool)}
                        if vmap is not None
                        else None
                    )
                    ok_sh, sh_subst = ShapeAlgebra.unify(sp, sc, env=init_env)
                    if not ok_sh:
                        return False
                    if vmap is not None and sh_subst:
                        for sym, b_int in sh_subst.items():
                            if sym in vmap and vmap[sym] != b_int:
                                return False
                            vmap[sym] = b_int
                    return True
            arity_key = (law_spec.arity_property or "").strip().lower()
            prod_arity = prod_props.get(arity_key) if (arity_key and prod_props) else None
            bindings = uenv.prop_vars.setdefault(key, {}) if uenv is not None else None
            return unify_indexed_product(
                prod_val if isinstance(prod_val, (list, tuple)) else None,
                cons_val if isinstance(cons_val, (list, tuple)) else None,
                prod_arity=prod_arity,
                strict=eff_strict,
                shared_cons_bindings=bindings,
            )

        if law == "indexed_product":
            if isinstance(prod_val, str) or isinstance(cons_val, str):
                sp = ShapeAlgebra.parse(prod_val)
                sc = ShapeAlgebra.parse(cons_val)
                if sp is not None and sc is not None:
                    ok_sh, _ = ShapeAlgebra.unify(sp, sc)
                    return ok_sh
            arity_key = (law_spec.arity_property or "").strip().lower()
            prod_arity = prod_props.get(arity_key) if (arity_key and prod_props) else None
            bindings = uenv.prop_vars.setdefault(key, {}) if uenv is not None else None
            return unify_indexed_product(
                prod_val if isinstance(prod_val, (list, tuple)) else None,
                cons_val if isinstance(cons_val, (list, tuple)) else None,
                prod_arity=prod_arity,
                strict=eff_strict,
                shared_cons_bindings=bindings,
            )

        if law == "superset_of":
            if isinstance(cons_val, (list, tuple, set)):
                req_items = {str(x) for x in cons_val}
            else:
                req_items = {str(cons_val)}
            if not req_items:
                return True
            if prod_val is None:
                return (not eff_strict) if law_spec.strict_absent is None else (not bool(law_spec.strict_absent))
            if isinstance(prod_val, (list, tuple, set)):
                avail_items = {str(x) for x in prod_val}
            else:
                avail_items = {str(prod_val)}
            return req_items.issubset(avail_items)

        if law == "poset_order":
            if cls.is_symbolic_value(cons_val, wilds):
                c_var = cls._single_upper_var(cons_val)
                if c_var is not None and not cls.is_symbolic_value(prod_val, wilds) and uenv is not None:
                    vmap = uenv.prop_vars.setdefault(key, {})
                    nv = cls._norm_discrete(prod_val)
                    if c_var in vmap and vmap[c_var] != nv:
                        return False
                    vmap[c_var] = nv
                elif prod_val is None and eff_strict and c_var is not None:
                    return False
                return True
            if cls.is_symbolic_value(prod_val, wilds):
                return not eff_strict
            if law_spec.parents:
                return cls._poset_reachable(str(prod_val), str(cons_val), law_spec.parents)
            if isinstance(prod_val, (int, float)) and not isinstance(prod_val, bool) and isinstance(cons_val, (int, float)) and not isinstance(cons_val, bool):
                if law_spec.order == "ge":
                    return prod_val >= cons_val
                if law_spec.order == "le":
                    return prod_val <= cons_val
            return cls._norm_discrete(prod_val) == cls._norm_discrete(cons_val)

        # Default: discrete_eq
        c_var = cls._single_upper_var(cons_val)
        if not cls.is_symbolic_value(cons_val, wilds):
            if cls.is_symbolic_value(prod_val, wilds):
                return not eff_strict
            return cls._norm_discrete(prod_val) == cls._norm_discrete(cons_val)
        if c_var is not None:
            if not cls.is_symbolic_value(prod_val, wilds):
                if uenv is not None:
                    vmap = uenv.prop_vars.setdefault(key, {})
                    nv = cls._norm_discrete(prod_val)
                    if c_var in vmap and vmap[c_var] != nv:
                        return False
                    vmap[c_var] = nv
            elif prod_val is None and eff_strict:
                return False
        return True

    @classmethod
    def unify_properties(
        cls,
        prod_props: Optional[Dict[str, Any]],
        cons_props: Optional[Dict[str, Any]],
        property_schema: Optional[Dict[str, Any]],
        uenv: Optional[UnificationEnv],
        *,
        cons_poly: bool = False,
        strict: bool = True,
    ) -> bool:
        if cons_poly or not cons_props:
            return True
        p_map = {str(k).strip().lower(): v for k, v in (prod_props or {}).items()}
        for raw_k, c_val in cons_props.items():
            k = str(raw_k).strip().lower()
            if c_val is None:
                continue
            p_val = p_map.get(k)
            law_spec = cls._resolve_law(k, c_val, property_schema)
            if not cls.unify_property(k, p_val, c_val, law_spec, uenv, prod_props=p_map, strict=strict):
                return False
        return True

    @classmethod
    def substitute_properties(
        cls,
        props: Dict[str, Any],
        property_schema: Optional[Dict[str, Any]],
        uenv: UnificationEnv,
    ) -> Dict[str, Any]:
        if not props or not uenv.prop_vars:
            return dict(props)
        out: Dict[str, Any] = {}
        for k, v in props.items():
            kl = str(k).strip().lower()
            bindings = uenv.prop_vars.get(kl)
            if not bindings:
                out[k] = v
                continue
            law_spec = cls._resolve_law(kl, v, property_schema)
            if law_spec.law == "indexed_product" and isinstance(v, (list, tuple)):
                seq_out: List[Any] = []
                for d in v:
                    if isinstance(d, str) and d.strip() in bindings:
                        bd = bindings[d.strip()]
                        if isinstance(bd, str) and bd.startswith("sym:"):
                            seq_out.append(bd[4:])
                        elif isinstance(bd, str) and bd.startswith("opaque_dim:"):
                            seq_out.append(d)
                        else:
                            seq_out.append(bd)
                    else:
                        seq_out.append(d)
                out[k] = tuple(seq_out)
            elif isinstance(v, str) and v.strip() in bindings:
                out[k] = bindings[v.strip()]
            else:
                out[k] = v
        return out

    @classmethod
    def join_properties(
        cls,
        props_a: Optional[Dict[str, Any]],
        props_b: Optional[Dict[str, Any]],
        property_schema: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not props_a or not props_b:
            return {}
        out: Dict[str, Any] = {}
        for k in sorted(set(props_a.keys()) & set(props_b.keys())):
            va, vb = props_a[k], props_b[k]
            if va is None or vb is None:
                continue
            law_spec = cls._resolve_law(k, va, property_schema)
            if law_spec.law == "indexed_product":
                if isinstance(va, (list, tuple)) and isinstance(vb, (list, tuple)):
                    joined = join_indexed_product(va, vb)
                    if joined is not None:
                        out[k] = joined
            elif law_spec.law == "superset_of":
                if isinstance(va, (list, tuple, set)) and isinstance(vb, (list, tuple, set)):
                    inter = tuple(sorted(set(str(x) for x in va) & set(str(x) for x in vb)))
                    if inter:
                        out[k] = inter
            elif law_spec.law == "poset_order":
                if law_spec.order == "ge" and isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    out[k] = min(va, vb)
                elif law_spec.order == "le" and isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    out[k] = max(va, vb)
                elif cls._norm_discrete(va) == cls._norm_discrete(vb):
                    out[k] = va
            else:
                if cls._norm_discrete(va) == cls._norm_discrete(vb):
                    out[k] = va
        return out

    @classmethod
    def element_properties(
        cls,
        props: Optional[Dict[str, Any]],
        property_schema: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compute element structural properties when destructuring one level of an indexed product."""
        if not props:
            return {}
        out = dict(props)
        dec_arity_keys: Set[str] = set()
        for k, v in list(out.items()):
            law_spec = cls._resolve_law(k, v, property_schema)
            if law_spec.law == "indexed_product":
                if isinstance(v, (list, tuple)) and len(v) > 1:
                    out[k] = tuple(v[1:])
                else:
                    out.pop(k, None)
                if law_spec.arity_property:
                    dec_arity_keys.add(law_spec.arity_property.strip().lower())
        for ak in dec_arity_keys:
            av = out.get(ak)
            if _is_concrete_int(av) and int(av) > 0:
                out[ak] = int(av) - 1
        return out

    @classmethod
    def propagate_shape_operation(
        cls,
        op_kind: str,
        shapes: Sequence[Any],
        *,
        axis: Optional[int] = None,
        env: Optional[Dict[str, int]] = None,
        sym_eq: Optional[Dict[str, str]] = None,
    ) -> Tuple[bool, Optional[str], Dict[str, int]]:
        """
        Dispatch declarative N-D shape algebra operations ('unify', 'broadcast',
        'contract', 'validate_axis') through ShapeAlgebra with shared symbolic env.
        """
        cur_env = dict(env or {})
        cur_eq = dict(sym_eq) if sym_eq is not None else {}
        op = str(op_kind or "").strip().lower()
        parsed: List[ShapeType] = []
        for raw_s in shapes:
            st = raw_s if isinstance(raw_s, ShapeType) else ShapeAlgebra.parse(raw_s)
            if st is None:
                return False, None, cur_env
            parsed.append(st)
        if op == "unify":
            if len(parsed) != 2:
                return False, None, cur_env
            ok, out_env = ShapeAlgebra.unify(parsed[0], parsed[1], env=cur_env, sym_eq=cur_eq)
            if sym_eq is not None:
                sym_eq.clear()
                sym_eq.update(cur_eq)
            return ok, (parsed[0].format() if ok else None), out_env
        if op == "broadcast":
            if len(parsed) != 2:
                return False, None, cur_env
            res, out_env = ShapeAlgebra.broadcast(parsed[0], parsed[1], env=cur_env, sym_eq=cur_eq)
            if sym_eq is not None:
                sym_eq.clear()
                sym_eq.update(cur_eq)
            return (res is not None), (res.format() if res is not None else None), out_env
        if op == "contract":
            if len(parsed) != 2:
                return False, None, cur_env
            res, out_env = ShapeAlgebra.contract(parsed[0], parsed[1], env=cur_env, sym_eq=cur_eq)
            if sym_eq is not None:
                sym_eq.clear()
                sym_eq.update(cur_eq)
            return (res is not None), (res.format() if res is not None else None), out_env
        if op == "validate_axis":
            if len(parsed) != 1 or axis is None:
                return False, None, cur_env
            ok = ShapeAlgebra.validate_axis(int(axis), parsed[0])
            return ok, (parsed[0].format() if ok else None), cur_env
        if op == "reduce":
            if len(parsed) != 1:
                return False, None, cur_env
            red_axes = (int(axis),) if axis is not None else None
            res = ShapeAlgebra.reduce(parsed[0], red_axes)
            return (res is not None), (res.format() if res is not None else None), cur_env
        if op == "permute":
            if len(parsed) != 1:
                return False, None, cur_env
            res = ShapeAlgebra.permute(parsed[0], None)
            return (res is not None), (res.format() if res is not None else None), cur_env
        return False, None, cur_env


@dataclass(frozen=True)
class ExponentialType:
    """Closed SMC exponential object (A_1, ..., A_k) => B."""
    param_carriers: Tuple[str, ...]
    return_carrier: str
    is_variadic: bool = False


def _strip_outer_parens(raw: str) -> str:
    s = str(raw or "").strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _find_first_top_level_arrow(s: str) -> int:
    depth = 0
    i = 0
    while i < len(s) - 1:
        ch = s[i]
        if ch == "-" and s[i + 1] == ">":
            if depth == 0:
                return i
            i += 2
            continue
        if ch in "([<":
            depth += 1
        elif ch in ")]>" and depth > 0:
            depth -= 1
        i += 1
    return -1


def parse_exponential_carrier(carrier: Any) -> Optional[ExponentialType]:
    """Parse first-class & k-th order function carriers (`Callable[[A], B]`, `Fn[A -> B]`, `A -> B -> C`)."""
    s = _strip_outer_parens(str(carrier or "").strip())
    if not s:
        return None
    s_low = s.lower()
    if s_low.startswith("callable[") and s.endswith("]"):
        inner = s[len("callable[") : -1].strip()
        if inner.startswith("["):
            depth = 0
            close_idx = -1
            for i, ch in enumerate(inner):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        close_idx = i
                        break
            if close_idx != -1:
                params_raw = inner[1:close_idx].strip()
                rest = inner[close_idx + 1 :].strip()
                if rest.startswith(","):
                    ret_raw = rest[1:].strip()
                    p_parts = tuple(p.strip() for p in _split_top_level_args(params_raw) if p.strip())
                    if ret_raw:
                        return ExponentialType(param_carriers=p_parts, return_carrier=ret_raw, is_variadic=False)
        elif inner.startswith("...,"):
            ret_raw = inner[len("...,") :].strip()
            if ret_raw:
                return ExponentialType(param_carriers=(), return_carrier=ret_raw, is_variadic=True)
    if (s_low.startswith("fn[") and s.endswith("]")) or (s_low.startswith("fn(") and s.endswith(")")):
        if s_low.startswith("fn["):
            inner = s[3:-1].strip()
            sep = _find_first_top_level_arrow(inner)
            if sep != -1:
                lhs = inner[:sep].strip()
                rhs = inner[sep + 2 :].strip()
                if lhs.startswith("(") and lhs.endswith(")") and _strip_outer_parens(lhs) != lhs:
                    p_parts = tuple(p.strip() for p in _split_top_level_args(lhs[1:-1]) if p.strip())
                else:
                    p_parts = tuple(p.strip() for p in _split_top_level_args(lhs) if p.strip())
                if rhs:
                    return ExponentialType(param_carriers=p_parts, return_carrier=rhs)
        else:
            sep = s.rfind(")->")
            if sep == -1:
                sep = s.rfind(") ->")
            if sep != -1:
                lhs = s[3:sep].strip()
                rhs = s[sep:].split("->", 1)[1].strip()
                p_parts = tuple(p.strip() for p in _split_top_level_args(lhs) if p.strip())
                if rhs:
                    return ExponentialType(param_carriers=p_parts, return_carrier=rhs)
    top_arrow = _find_first_top_level_arrow(s)
    if top_arrow != -1:
        lhs_s = s[:top_arrow].strip()
        rhs_s = s[top_arrow + 2 :].strip()
        if lhs_s.startswith("(") and lhs_s.endswith(")") and _strip_outer_parens(lhs_s) != lhs_s:
            p_parts = tuple(p.strip() for p in _split_top_level_args(lhs_s[1:-1]) if p.strip())
        else:
            p_parts = (lhs_s,) if lhs_s else ()
        if rhs_s and (not lhs_s or all(p for p in p_parts)):
            return ExponentialType(param_carriers=p_parts, return_carrier=rhs_s)
    return None


def format_exponential_carrier(exp: ExponentialType) -> str:
    """Format an `ExponentialType` canonically using right-associative arrow notation."""
    if exp.is_variadic:
        return f"Callable[..., {exp.return_carrier}]"
    if len(exp.param_carriers) == 1:
        p0 = str(exp.param_carriers[0]).strip()
        p_str = f"({p0})" if parse_exponential_carrier(p0) is not None else p0
        return f"{p_str} -> {exp.return_carrier}"
    return f"({', '.join(exp.param_carriers)}) -> {exp.return_carrier}"


def exponential_order(carrier: Any) -> int:
    """Compute functional order k of a carrier (0=first-order value, 1=A->B, 2=(A->B)->C, ...)."""
    exp = parse_exponential_carrier(carrier)
    if exp is None:
        return 0
    param_ord = max((exponential_order(p) for p in exp.param_carriers), default=0)
    ret_ord = exponential_order(exp.return_carrier)
    return max(param_ord + 1, ret_ord)


def exponential_nesting_depth(carrier: Any) -> int:
    """Compute maximum syntactic arrow nesting depth of a carrier."""
    exp = parse_exponential_carrier(carrier)
    if exp is None:
        return 0
    param_d = max((exponential_nesting_depth(p) for p in exp.param_carriers), default=0)
    return 1 + max(param_d, exponential_nesting_depth(exp.return_carrier))


def instantiate_exponential(exp: ExponentialType, subst: Dict[str, str]) -> ExponentialType:
    """Recursively substitute type variables across arbitrary k-th order ExponentialTypes & generics."""
    if not subst:
        return exp

    def _subst_one(car: str) -> str:
        c = str(car or "").strip()
        if c in subst:
            return subst[c]
        nested = parse_exponential_carrier(c)
        if nested is not None and not (c == format_exponential_carrier(exp)):
            return format_exponential_carrier(instantiate_exponential(nested, subst))
        for open_ch, close_ch in (("[", "]"), ("<", ">")):
            if open_ch in c and c.endswith(close_ch):
                idx = c.find(open_ch)
                head = c[:idx]
                inner = c[idx + 1 : -1]
                args = [_subst_one(a) for a in _split_top_level_args(inner)]
                return f"{head}{open_ch}{', '.join(args)}{close_ch}"
        return c

    return ExponentialType(
        param_carriers=tuple(_subst_one(p) for p in exp.param_carriers),
        return_carrier=_subst_one(exp.return_carrier),
        is_variadic=exp.is_variadic,
    )


def _split_top_level_args(raw: str) -> List[str]:
    out: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in str(raw or ""):
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                out.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


class FractionalPermissionTable:
    """
    Boyland fractional permissions (q in (0, 1]) over linear resource handles,
    extended with optional alias-group tracking and lexical region scoping:
    - acquire(v): perm[v] = 1
    - shared read borrow: splits q -> (q/2, q/2) allowing concurrent readers
    - exclusive mutable borrow / release: requires perm[v] == 1 and zero active
      shared borrows across the variable's alias group
    - lexical regions: enter_region / exit_region prevent unreleased linear handles
      from escaping their owning region.
    """

    def __init__(
        self,
        perms: Optional[Dict[str, Fraction]] = None,
        children: Optional[Dict[str, Tuple[str, Fraction]]] = None,
        *,
        aliases: Optional[Dict[str, str]] = None,
        region_stack: Optional[Tuple[str, ...]] = None,
        var_regions: Optional[Dict[str, str]] = None,
    ) -> None:
        self._perms: Dict[str, Fraction] = dict(perms or {})
        self._children: Dict[str, Tuple[str, Fraction]] = dict(children or {})
        self._aliases: Dict[str, str] = dict(aliases or {})
        self._region_stack: Tuple[str, ...] = tuple(region_stack or ())
        self._var_regions: Dict[str, str] = dict(var_regions or {})

    def copy(self) -> "FractionalPermissionTable":
        return FractionalPermissionTable(
            self._perms,
            self._children,
            aliases=self._aliases,
            region_stack=self._region_stack,
            var_regions=self._var_regions,
        )

    def alias_root(self, var: str) -> str:
        cur = var
        seen: Set[str] = set()
        while cur in self._aliases and cur not in seen:
            seen.add(cur)
            cur = self._aliases[cur]
        return cur

    def alias_members(self, var: str) -> Set[str]:
        root = self.alias_root(var)
        members: Set[str] = {root}
        for k in set(self._aliases.keys()) | set(self._perms.keys()):
            if self.alias_root(k) == root:
                members.add(k)
        return members

    def register_alias(self, alias_var: str, target_var: str) -> "FractionalPermissionTable":
        nxt = self.copy()
        root = nxt.alias_root(target_var)
        if alias_var != root:
            nxt._aliases[alias_var] = root
        return nxt

    def enter_region(self, region_id: str) -> "FractionalPermissionTable":
        nxt = self.copy()
        nxt._region_stack = nxt._region_stack + (str(region_id),)
        return nxt

    def exit_region(self, region_id: str) -> Tuple[Optional["FractionalPermissionTable"], Tuple[str, ...]]:
        """
        Pop lexical `region_id` and return `(next_table, escaping_unreleased_vars)`.
        Returns `(None, escaping_vars)` when unreleased linear handles would escape.
        """
        rid = str(region_id)
        if not self._region_stack or self._region_stack[-1] != rid:
            return None, (f"region_mismatch:{rid}",)
        escaping = tuple(
            sorted(
                v for v, r in self._var_regions.items()
                if r == rid and self._perms.get(v, Fraction(0, 1)) > 0
            )
        )
        if escaping:
            return None, escaping
        nxt = self.copy()
        nxt._region_stack = nxt._region_stack[:-1]
        for v in [k for k, r in nxt._var_regions.items() if r == rid]:
            nxt._var_regions.pop(v, None)
        return nxt, ()

    def permission_of(self, var: str) -> Fraction:
        return self._perms.get(var, Fraction(0, 1))

    def acquire(self, var: str, *, region_id: Optional[str] = None) -> "FractionalPermissionTable":
        nxt = self.copy()
        nxt._perms[var] = Fraction(1, 1)
        eff_r = str(region_id) if region_id is not None else (nxt._region_stack[-1] if nxt._region_stack else None)
        if eff_r is not None:
            nxt._var_regions[var] = eff_r
        return nxt

    def can_read_borrow(self, var: str) -> bool:
        return self.permission_of(var) > 0 or self.permission_of(self.alias_root(var)) > 0

    def can_mut_borrow(self, var: str) -> bool:
        root = self.alias_root(var)
        # Exclusive mutable borrow requires full permission on the root and no active shared aliases.
        if self.permission_of(var) != Fraction(1, 1) and self.permission_of(root) != Fraction(1, 1):
            return False
        for member in self.alias_members(var):
            if member != var and member != root and self.permission_of(member) > 0:
                return False
            if any(owner == member for owner, _share in self._children.values()):
                return False
        return self.permission_of(root) == Fraction(1, 1)

    def split_shared(self, owner: str, child: str) -> Optional["FractionalPermissionTable"]:
        q = self.permission_of(owner)
        if q <= 0:
            return None
        if child in self._children or self.permission_of(child) > 0:
            # Refuse silent overwrite that would leak owner's fraction
            return None
        half = q / 2
        nxt = self.copy()
        nxt._perms[owner] = q - half
        nxt._perms[child] = half
        nxt._children[child] = (owner, half)
        return nxt

    def join_shared(self, child: str) -> "FractionalPermissionTable":
        nxt = self.copy()
        entry = nxt._children.pop(child, None)
        if entry is None:
            return nxt
        owner, share = entry
        nxt._perms.pop(child, None)
        nxt._perms[owner] = nxt._perms.get(owner, Fraction(0, 1)) + share
        return nxt

    def can_release(self, var: str) -> bool:
        return self.permission_of(var) == Fraction(1, 1)

    def release(self, var: str) -> Optional["FractionalPermissionTable"]:
        if not self.can_release(var):
            return None
        nxt = self.copy()
        nxt._perms.pop(var, None)
        return nxt

    def to_tuple(self) -> Tuple[Tuple[str, int, int], ...]:
        return tuple(sorted((k, v.numerator, v.denominator) for k, v in self._perms.items()))


@dataclass(frozen=True)
class ShapeDim:
    """Single axis in a graded N-dimensional shape product."""
    value: Optional[int] = None
    symbol: Optional[str] = None
    is_dynamic: bool = False
    is_ellipsis: bool = False


@dataclass(frozen=True)
class ShapeType:
    """Graded N-dimensional shape product Shape[d_0, ..., d_{k-1}]."""
    dims: Tuple[ShapeDim, ...]

    @property
    def has_ellipsis(self) -> bool:
        return any(d.is_ellipsis for d in self.dims)

    @property
    def rank(self) -> Optional[int]:
        return None if self.has_ellipsis else len(self.dims)

    def format(self) -> str:
        parts: List[str] = []
        for d in self.dims:
            if d.is_ellipsis:
                parts.append("...")
            elif d.value is not None:
                parts.append(str(d.value))
            elif d.symbol is not None:
                parts.append(d.symbol)
            else:
                parts.append("?")
        return f"Shape[{', '.join(parts)}]"


class ShapeAlgebra:
    """Universal rank-polymorphic N-D shape unification, broadcasting, contraction, and axis validation."""

    @classmethod
    def _parse_dim(cls, raw: Any) -> Optional[ShapeDim]:
        if isinstance(raw, ShapeDim):
            return raw
        if isinstance(raw, bool):
            return None
        if isinstance(raw, int):
            return ShapeDim(value=raw) if raw >= 0 else ShapeDim(is_dynamic=True)
        s = str(raw or "").strip()
        if not s:
            return None
        s_low = s.lower()
        if s_low in ("...", "*"):
            return ShapeDim(is_ellipsis=True)
        if s_low in _PRODUCT_WILDCARDS or s_low in ("-1", "null"):
            return ShapeDim(is_dynamic=True)
        if s.isdigit():
            return ShapeDim(value=int(s))
        if s.isidentifier():
            return ShapeDim(symbol=s)
        return None

    @classmethod
    def parse(cls, raw: Any) -> Optional[ShapeType]:
        if isinstance(raw, ShapeType):
            return raw
        if isinstance(raw, (tuple, list)):
            dims: List[ShapeDim] = []
            for item in raw:
                d = cls._parse_dim(item)
                if d is None:
                    return None
                dims.append(d)
            return ShapeType(dims=tuple(dims)) if dims else None
        s = str(raw or "").strip()
        if not s:
            return None
        if s.startswith("Shape[") and s.endswith("]"):
            inner = s[len("Shape[") : -1].strip()
        elif (s.startswith("(") and s.endswith(")")) or (s.startswith("[") and s.endswith("]")):
            inner = s[1:-1].strip()
        elif "," in s:
            inner = s
        else:
            return None
        parts = _split_top_level_args(inner)
        if not parts:
            return None
        dims_s: List[ShapeDim] = []
        for p in parts:
            d = cls._parse_dim(p)
            if d is None:
                return None
            dims_s.append(d)
        return ShapeType(dims=tuple(dims_s))

    @classmethod
    def _find_root(cls, sym: str, sym_eq: Dict[str, str]) -> str:
        cur = sym
        while cur in sym_eq and sym_eq[cur] != cur:
            cur = sym_eq[cur]
        return cur

    @classmethod
    def _bind_sym_value(
        cls,
        sym: str,
        val: int,
        env: Dict[str, int],
        sym_eq: Dict[str, str],
    ) -> bool:
        root = cls._find_root(sym, sym_eq)
        members = {sym, root} | {k for k in list(sym_eq.keys()) if cls._find_root(k, sym_eq) == root}
        for m in members:
            if m in env and env[m] != val:
                return False
        for m in members:
            env[m] = val
        return True

    @classmethod
    def _unify_dim(
        cls,
        d1: ShapeDim,
        d2: ShapeDim,
        env: Dict[str, int],
        sym_eq: Optional[Dict[str, str]] = None,
    ) -> Tuple[bool, Optional[ShapeDim]]:
        eq_map = sym_eq if sym_eq is not None else {}
        if d1.is_dynamic or d2.is_dynamic:
            return True, (d2 if d1.is_dynamic else d1)
        if d1.value is not None and d2.value is not None:
            return (d1.value == d2.value), (d1 if d1.value == d2.value else None)
        if d1.symbol is not None and d2.value is not None:
            if not cls._bind_sym_value(d1.symbol, d2.value, env, eq_map):
                return False, None
            return True, d2
        if d2.symbol is not None and d1.value is not None:
            if not cls._bind_sym_value(d2.symbol, d1.value, env, eq_map):
                return False, None
            return True, d1
        if d1.symbol is not None and d2.symbol is not None:
            r1 = cls._find_root(d1.symbol, eq_map)
            r2 = cls._find_root(d2.symbol, eq_map)
            if r1 == r2:
                if r1 in env:
                    return True, ShapeDim(value=env[r1])
                return True, d1
            if r1 in env and r2 in env:
                if env[r1] != env[r2]:
                    return False, None
                canon = min(r1, r2)
                other = max(r1, r2)
                eq_map[other] = canon
                return True, ShapeDim(value=env[r1])
            if r1 in env:
                if not cls._bind_sym_value(r2, env[r1], env, eq_map):
                    return False, None
                eq_map[r2] = r1
                return True, ShapeDim(value=env[r1])
            if r2 in env:
                if not cls._bind_sym_value(r1, env[r2], env, eq_map):
                    return False, None
                eq_map[r1] = r2
                return True, ShapeDim(value=env[r2])
            canon = min(r1, r2)
            other = max(r1, r2)
            eq_map[other] = canon
            return True, ShapeDim(symbol=canon)
        return True, ShapeDim(is_dynamic=True)

    @classmethod
    def unify(
        cls,
        s1: ShapeType,
        s2: ShapeType,
        env: Optional[Dict[str, int]] = None,
        sym_eq: Optional[Dict[str, str]] = None,
    ) -> Tuple[bool, Dict[str, int]]:
        cur_env = dict(env or {})
        cur_eq = dict(sym_eq) if sym_eq is not None else {}
        if s1.has_ellipsis or s2.has_ellipsis:
            def _split_ellipsis(dims: Sequence[ShapeDim]) -> Tuple[List[ShapeDim], List[ShapeDim]]:
                for i_e, d_e in enumerate(dims):
                    if d_e.is_ellipsis:
                        return list(dims[:i_e]), [d for d in dims[i_e + 1 :] if not d.is_ellipsis]
                return list(dims), []

            p1, suf1 = _split_ellipsis(s1.dims)
            p2, suf2 = _split_ellipsis(s2.dims)
            if s1.has_ellipsis and s2.has_ellipsis:
                kp = min(len(p1), len(p2))
                for idx in range(kp):
                    ok_d, _ = cls._unify_dim(p1[idx], p2[idx], cur_env, cur_eq)
                    if not ok_d:
                        return False, cur_env
                ks = min(len(suf1), len(suf2))
                for idx in range(1, ks + 1):
                    ok_d, _ = cls._unify_dim(suf1[-idx], suf2[-idx], cur_env, cur_eq)
                    if not ok_d:
                        return False, cur_env
            else:
                e_pref, e_suf, concrete = (p1, suf1, list(s2.dims)) if s1.has_ellipsis else (p2, suf2, list(s1.dims))
                if len(concrete) < len(e_pref) + len(e_suf):
                    return False, cur_env
                for idx, ed in enumerate(e_pref):
                    ok_d, _ = cls._unify_dim(ed, concrete[idx], cur_env, cur_eq)
                    if not ok_d:
                        return False, cur_env
                for idx in range(1, len(e_suf) + 1):
                    ok_d, _ = cls._unify_dim(e_suf[-idx], concrete[-idx], cur_env, cur_eq)
                    if not ok_d:
                        return False, cur_env
            if sym_eq is not None:
                sym_eq.clear()
                sym_eq.update(cur_eq)
            return True, cur_env
        if len(s1.dims) != len(s2.dims):
            return False, cur_env
        for d1, d2 in zip(s1.dims, s2.dims):
            ok_d, _ = cls._unify_dim(d1, d2, cur_env, cur_eq)
            if not ok_d:
                return False, cur_env
        if sym_eq is not None:
            sym_eq.clear()
            sym_eq.update(cur_eq)
        return True, cur_env

    @classmethod
    def broadcast(
        cls,
        s1: ShapeType,
        s2: ShapeType,
        env: Optional[Dict[str, int]] = None,
        sym_eq: Optional[Dict[str, str]] = None,
    ) -> Tuple[Optional[ShapeType], Dict[str, int]]:
        cur_env = dict(env or {})
        cur_eq = dict(sym_eq) if sym_eq is not None else {}
        d1_list = [d for d in s1.dims if not d.is_ellipsis]
        d2_list = [d for d in s2.dims if not d.is_ellipsis]
        has_ell = s1.has_ellipsis or s2.has_ellipsis
        max_len = max(len(d1_list), len(d2_list))
        rev_out: List[ShapeDim] = []
        for idx in range(1, max_len + 1):
            a = d1_list[-idx] if idx <= len(d1_list) else None
            b = d2_list[-idx] if idx <= len(d2_list) else None
            if a is None and b is not None:
                rev_out.append(b)
            elif b is None and a is not None:
                rev_out.append(a)
            elif a is not None and b is not None:
                if a.value == 1:
                    rev_out.append(b)
                elif b.value == 1:
                    rev_out.append(a)
                else:
                    ok_d, merged = cls._unify_dim(a, b, cur_env, cur_eq)
                    if not ok_d or merged is None:
                        return None, cur_env
                    rev_out.append(merged)
        res_dims = list(reversed(rev_out))
        if has_ell:
            res_dims.insert(0, ShapeDim(is_ellipsis=True))
        if sym_eq is not None:
            sym_eq.clear()
            sym_eq.update(cur_eq)
        return ShapeType(dims=tuple(res_dims)), cur_env

    @classmethod
    def contract(
        cls,
        s1: ShapeType,
        s2: ShapeType,
        env: Optional[Dict[str, int]] = None,
        sym_eq: Optional[Dict[str, str]] = None,
    ) -> Tuple[Optional[ShapeType], Dict[str, int]]:
        """Check general N-D matrix/tensor contraction [..., M, K] x [..., K, N] -> [..., M, N]."""
        cur_env = dict(env or {})
        cur_eq = dict(sym_eq) if sym_eq is not None else {}
        d1 = [d for d in s1.dims if not d.is_ellipsis]
        d2 = [d for d in s2.dims if not d.is_ellipsis]
        if len(d1) < 2 or len(d2) < 2:
            return None, cur_env
        ok_k, _ = cls._unify_dim(d1[-1], d2[-2], cur_env, cur_eq)
        if not ok_k:
            return None, cur_env
        b_prefix: Tuple[ShapeDim, ...] = ()
        if len(d1) > 2 or len(d2) > 2:
            p1 = ShapeType(dims=tuple(([ShapeDim(is_ellipsis=True)] if s1.has_ellipsis else []) + d1[:-2]))
            p2 = ShapeType(dims=tuple(([ShapeDim(is_ellipsis=True)] if s2.has_ellipsis else []) + d2[:-2]))
            if p1.dims and p2.dims:
                bp, cur_env = cls.broadcast(p1, p2, cur_env, sym_eq=cur_eq)
                if bp is None:
                    return None, cur_env
                b_prefix = bp.dims
            else:
                b_prefix = p1.dims or p2.dims
        elif s1.has_ellipsis or s2.has_ellipsis:
            b_prefix = (ShapeDim(is_ellipsis=True),)
        if sym_eq is not None:
            sym_eq.clear()
            sym_eq.update(cur_eq)
        return ShapeType(dims=b_prefix + (d1[-2], d2[-1])), cur_env

    @classmethod
    def validate_axis(cls, axis: int, shape: ShapeType) -> bool:
        if shape.has_ellipsis:
            return True
        rank = len(shape.dims)
        return -rank <= int(axis) < rank

    @classmethod
    def reduce(
        cls,
        shape: ShapeType,
        axes: Optional[Sequence[int]] = None,
        *,
        keepdims: bool = False,
    ) -> Optional[ShapeType]:
        """Arbitrary N-D multi-axis reduction preserving batch ellipsis when present."""
        has_ell = shape.has_ellipsis
        dims = [d for d in shape.dims if not d.is_ellipsis]
        rank = len(dims)
        if axes is None:
            if keepdims:
                kept = tuple(ShapeDim(value=1) for _ in dims)
                return ShapeType(dims=((ShapeDim(is_ellipsis=True),) if has_ell else ()) + kept)
            return ShapeType(dims=(ShapeDim(is_ellipsis=True),) if has_ell else ())
        norm_axes: Set[int] = set()
        for raw_ax in axes:
            ax = int(raw_ax)
            if ax < 0:
                ax += rank
            if not (0 <= ax < rank) or ax in norm_axes:
                if has_ell and int(raw_ax) < 0:
                    continue
                return None
            norm_axes.add(ax)
        out_dims: List[ShapeDim] = []
        if has_ell:
            out_dims.append(ShapeDim(is_ellipsis=True))
        for idx, d in enumerate(dims):
            if idx in norm_axes:
                if keepdims:
                    out_dims.append(ShapeDim(value=1))
            else:
                out_dims.append(d)
        return ShapeType(dims=tuple(out_dims))

    @classmethod
    def permute(
        cls,
        shape: ShapeType,
        order: Optional[Sequence[int]] = None,
    ) -> Optional[ShapeType]:
        """Arbitrary N-D axis permutation (validating bijection over 0..rank-1)."""
        has_ell = shape.has_ellipsis
        dims = [d for d in shape.dims if not d.is_ellipsis]
        rank = len(dims)
        if order is None:
            out = list(reversed(dims))
            return ShapeType(dims=tuple(([ShapeDim(is_ellipsis=True)] if has_ell else []) + out))
        if len(order) != rank:
            return None
        norm_order: List[int] = []
        seen: Set[int] = set()
        for raw_ax in order:
            ax = int(raw_ax)
            if ax < 0:
                ax += rank
            if not (0 <= ax < rank) or ax in seen:
                return None
            seen.add(ax)
            norm_order.append(ax)
        out = [dims[i] for i in norm_order]
        return ShapeType(dims=tuple(([ShapeDim(is_ellipsis=True)] if has_ell else []) + out))

    @classmethod
    def einsum_contract(
        cls,
        subscripts: str,
        shapes: Sequence[ShapeType],
        env: Optional[Dict[str, int]] = None,
        sym_eq: Optional[Dict[str, str]] = None,
    ) -> Tuple[Optional[ShapeType], Dict[str, int]]:
        """General k-way Einstein index contraction over arbitrary N-D symbolic shapes."""
        cur_env = dict(env or {})
        cur_eq = dict(sym_eq) if sym_eq is not None else {}
        spec = str(subscripts or "").replace(" ", "")
        if "->" not in spec or not shapes:
            return None, cur_env
        lhs_raw, rhs_raw = spec.split("->", 1)
        lhs_parts = lhs_raw.split(",")
        if len(lhs_parts) != len(shapes):
            return None, cur_env

        def _parse_tokens(part: str) -> Tuple[bool, List[str]]:
            has_ell = "..." in part
            cleaned = part.replace("...", "")
            return has_ell, list(cleaned)

        label_dim: Dict[str, ShapeDim] = {}
        batch_shapes: List[ShapeType] = []
        any_ell = False
        for part, sh in zip(lhs_parts, shapes):
            p_ell, toks = _parse_tokens(part)
            non_ell_dims = [d for d in sh.dims if not d.is_ellipsis]
            if p_ell:
                any_ell = True
                if len(non_ell_dims) < len(toks):
                    if not sh.has_ellipsis:
                        return None, cur_env
                    batch_dims: List[ShapeDim] = []
                    idx_toks = toks[len(toks) - len(non_ell_dims) :]
                    idx_dims = non_ell_dims
                else:
                    split_at = len(non_ell_dims) - len(toks)
                    batch_dims = non_ell_dims[:split_at]
                    idx_toks = toks
                    idx_dims = non_ell_dims[split_at:]
                batch_shapes.append(
                    ShapeType(dims=tuple(([ShapeDim(is_ellipsis=True)] if sh.has_ellipsis else []) + batch_dims))
                )
            else:
                if len(non_ell_dims) != len(toks):
                    return None, cur_env
                idx_toks = toks
                idx_dims = non_ell_dims
            for lbl, d in zip(idx_toks, idx_dims):
                if lbl in label_dim:
                    ok_u, merged = cls._unify_dim(label_dim[lbl], d, cur_env, cur_eq)
                    if not ok_u or merged is None:
                        return None, cur_env
                    label_dim[lbl] = merged
                else:
                    label_dim[lbl] = d

        rhs_ell, rhs_toks = _parse_tokens(rhs_raw)
        out_prefix: Tuple[ShapeDim, ...] = ()
        if rhs_ell or (any_ell and not rhs_ell):
            if rhs_ell and batch_shapes:
                acc = batch_shapes[0]
                for bs in batch_shapes[1:]:
                    bp, cur_env = cls.broadcast(acc, bs, cur_env, sym_eq=cur_eq)
                    if bp is None:
                        return None, cur_env
                    acc = bp
                out_prefix = acc.dims
            elif rhs_ell:
                out_prefix = (ShapeDim(is_ellipsis=True),)

        out_dims: List[ShapeDim] = list(out_prefix)
        for lbl in rhs_toks:
            if lbl not in label_dim:
                return None, cur_env
            out_dims.append(label_dim[lbl])
        if sym_eq is not None:
            sym_eq.clear()
            sym_eq.update(cur_eq)
        return ShapeType(dims=tuple(out_dims)), cur_env


class EffectRowAlgebra:
    """Universal Plotkin-Pretnar style algebraic effect row semilattice."""

    @staticmethod
    def normalize(rows: Optional[Iterable[Any]]) -> Tuple[str, ...]:
        if rows is None:
            return ()
        if isinstance(rows, str):
            s = rows.strip().lower()
            return (s,) if s else ()
        return tuple(sorted({str(r).strip().lower() for r in rows if str(r or "").strip()}))

    @classmethod
    def compose(cls, *row_sets: Optional[Iterable[Any]]) -> Tuple[str, ...]:
        acc: Set[str] = set()
        for rs in row_sets:
            acc.update(cls.normalize(rs))
        return tuple(sorted(acc))

    @classmethod
    def handle(
        cls,
        body_rows: Optional[Iterable[Any]],
        handled_effects: Optional[Iterable[Any]],
        handler_effects: Optional[Iterable[Any]] = None,
    ) -> Tuple[str, ...]:
        """
        Plotkin-Pretnar algebraic effect handler discharge:
          handle(E_body, H_discharged, E_handler) = (E_body \\ H_discharged) U E_handler.
        """
        remaining = set(cls.normalize(body_rows)) - set(cls.normalize(handled_effects))
        remaining.update(cls.normalize(handler_effects))
        return tuple(sorted(remaining))

    @classmethod
    def compose_handlers(
        cls,
        body_rows: Optional[Iterable[Any]],
        handler_chain: Sequence[Tuple[Optional[Iterable[Any]], Optional[Iterable[Any]]]],
    ) -> Tuple[str, ...]:
        """Apply a sequence of `(handled_effects, handler_effects)` handlers inside-out."""
        cur = cls.normalize(body_rows)
        for handled_e, handler_e in handler_chain:
            cur = cls.handle(cur, handled_e, handler_e)
        return cur

    @classmethod
    def entails_allowed(
        cls,
        actual_rows: Optional[Iterable[Any]],
        allowed_rows: Optional[Iterable[Any]],
    ) -> bool:
        if allowed_rows is None:
            return True
        return set(cls.normalize(actual_rows)).issubset(set(cls.normalize(allowed_rows)))

    @staticmethod
    def from_legacy_grade(grade: Optional[EffectGrade]) -> Tuple[str, ...]:
        if grade is None or grade == EffectGrade.PURE:
            return ()
        if grade == EffectGrade.ALLOC:
            return ("alloc",)
        if grade == EffectGrade.MUTATING:
            return ("alloc", "mutating")
        return ("alloc", "mutating", "external_io")


class AxisAlgebra:
    """Universal N-axis fibered type algebra supporting 6 declarative laws."""

    @staticmethod
    def resolve_spec(axis_name: str, axis_schema: Optional[Dict[str, Any]]) -> AxisAlgebraSpec:
        if axis_schema:
            key = str(axis_name or "").strip().lower()
            raw = axis_schema.get(key) or axis_schema.get(axis_name)
            if isinstance(raw, AxisAlgebraSpec):
                return raw
            if isinstance(raw, dict):
                return AxisAlgebraSpec(**raw)
        return AxisAlgebraSpec()

    @staticmethod
    def _is_wildcard(val: Any, spec: AxisAlgebraSpec) -> bool:
        if val is None:
            return True
        if isinstance(val, str):
            vl = val.strip().lower()
            return vl == "" or vl in {str(w).strip().lower() for w in (spec.wildcards or ())}
        return False

    @staticmethod
    def _poset_ancestors(start: str, parents: Dict[str, List[str]], *, reverse: bool = False) -> Dict[str, int]:
        graph: Dict[str, Set[str]] = {}
        for child, ps in (parents or {}).items():
            c_l = str(child).strip().lower()
            for p in (ps or ()):
                p_l = str(p).strip().lower()
                if reverse:
                    graph.setdefault(p_l, set()).add(c_l)
                else:
                    graph.setdefault(c_l, set()).add(p_l)
        dist: Dict[str, int] = {start: 0}
        queue: List[str] = [start]
        while queue:
            cur = queue.pop(0)
            for nxt in graph.get(cur, ()):
                if nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    queue.append(nxt)
        return dist

    @classmethod
    def is_compatible(cls, prod_val: Any, cons_val: Any, spec: AxisAlgebraSpec) -> bool:
        if cls._is_wildcard(cons_val, spec):
            return True
        if prod_val is None:
            if spec.strict_absent or spec.law != "row_union":
                return False
            return EffectRowAlgebra.entails_allowed((), cons_val)
        if cls._is_wildcard(prod_val, spec):
            return False
        law = spec.law
        if law == "equality":
            if isinstance(prod_val, str) and isinstance(cons_val, str):
                return prod_val.strip().lower() == cons_val.strip().lower()
            return prod_val == cons_val
        if law == "poset":
            p_l = str(prod_val).strip().lower()
            c_l = str(cons_val).strip().lower()
            if p_l == c_l:
                return True
            ancs = cls._poset_ancestors(p_l, spec.parents, reverse=(spec.direction == "contravariant"))
            return c_l in ancs
        if law == "row_union":
            return EffectRowAlgebra.entails_allowed(prod_val, cons_val)
        if law == "row_subset":
            return set(EffectRowAlgebra.normalize(cons_val)).issubset(set(EffectRowAlgebra.normalize(prod_val)))
        if law in ("monoid_add", "monoid_max"):
            try:
                pv = float(prod_val)
                cv = float(cons_val)
            except (TypeError, ValueError):
                return False
            return (pv <= cv) if spec.order == "le" else (pv >= cv)
        return False

    @classmethod
    def unify_axes(
        cls,
        prod_axes: Optional[Dict[str, Any]],
        cons_axes: Optional[Dict[str, Any]],
        axis_schema: Optional[Dict[str, Any]] = None,
    ) -> bool:
        c_map = {str(k).strip().lower(): v for k, v in (cons_axes or {}).items()}
        if not c_map:
            return True
        p_map = {str(k).strip().lower(): v for k, v in (prod_axes or {}).items()}
        for axis_name, c_val in c_map.items():
            spec = cls.resolve_spec(axis_name, axis_schema)
            p_val = p_map.get(axis_name, spec.identity if spec.law == "row_union" else None)
            if not cls.is_compatible(p_val, c_val, spec):
                return False
        return True

    @classmethod
    def join_axes(
        cls,
        a_axes: Optional[Dict[str, Any]],
        b_axes: Optional[Dict[str, Any]],
        axis_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        a_map = {str(k).strip().lower(): v for k, v in (a_axes or {}).items()}
        b_map = {str(k).strip().lower(): v for k, v in (b_axes or {}).items()}
        out: Dict[str, Any] = {}
        for axis_name in sorted(set(a_map.keys()) | set(b_map.keys())):
            spec = cls.resolve_spec(axis_name, axis_schema)
            in_a = axis_name in a_map
            in_b = axis_name in b_map
            if in_a and not in_b:
                if spec.law == "row_union":
                    out[axis_name] = list(EffectRowAlgebra.normalize(a_map[axis_name]))
                continue
            if in_b and not in_a:
                if spec.law == "row_union":
                    out[axis_name] = list(EffectRowAlgebra.normalize(b_map[axis_name]))
                continue
            va, vb = a_map[axis_name], b_map[axis_name]
            if spec.law == "equality":
                if va == vb:
                    out[axis_name] = va
            elif spec.law == "poset":
                al, bl = str(va).strip().lower(), str(vb).strip().lower()
                if al == bl:
                    out[axis_name] = va
                else:
                    rev = spec.direction == "contravariant"
                    anc_a = cls._poset_ancestors(al, spec.parents, reverse=rev)
                    anc_b = cls._poset_ancestors(bl, spec.parents, reverse=rev)
                    common = set(anc_a.keys()) & set(anc_b.keys())
                    if common:
                        out[axis_name] = min(common, key=lambda n: (anc_a[n] + anc_b[n], n))
            elif spec.law == "row_union":
                out[axis_name] = list(EffectRowAlgebra.compose(va, vb))
            elif spec.law == "row_subset":
                out[axis_name] = sorted(set(EffectRowAlgebra.normalize(va)) & set(EffectRowAlgebra.normalize(vb)))
            elif spec.law in ("monoid_add", "monoid_max"):
                try:
                    fa, fb = float(va), float(vb)
                    out[axis_name] = max(fa, fb) if spec.order == "le" else min(fa, fb)
                except (TypeError, ValueError):
                    pass
        return out

    @classmethod
    def compose_axes(
        cls,
        first_axes: Optional[Dict[str, Any]],
        second_axes: Optional[Dict[str, Any]],
        axis_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        f_map = {str(k).strip().lower(): v for k, v in (first_axes or {}).items()}
        s_map = {str(k).strip().lower(): v for k, v in (second_axes or {}).items()}
        out: Dict[str, Any] = {}
        for axis_name in sorted(set(f_map.keys()) | set(s_map.keys())):
            spec = cls.resolve_spec(axis_name, axis_schema)
            vf, vs = f_map.get(axis_name), s_map.get(axis_name)
            if spec.law == "monoid_add":
                try:
                    out[axis_name] = float(vf or 0.0) + float(vs or 0.0)
                except (TypeError, ValueError):
                    pass
            elif spec.law == "monoid_max":
                try:
                    vals = [float(v) for v in (vf, vs) if v is not None]
                    if vals:
                        out[axis_name] = max(vals)
                except (TypeError, ValueError):
                    pass
            elif spec.law == "row_union":
                out[axis_name] = list(EffectRowAlgebra.compose(vf, vs))
            elif spec.law == "row_subset":
                if vf is not None and vs is not None:
                    out[axis_name] = sorted(set(EffectRowAlgebra.normalize(vf)) & set(EffectRowAlgebra.normalize(vs)))
                elif vf is not None:
                    out[axis_name] = list(EffectRowAlgebra.normalize(vf))
                elif vs is not None:
                    out[axis_name] = list(EffectRowAlgebra.normalize(vs))
            elif spec.law == "poset":
                joined = cls.join_axes({axis_name: vf} if vf is not None else {}, {axis_name: vs} if vs is not None else {}, axis_schema)
                if axis_name in joined:
                    out[axis_name] = joined[axis_name]
            elif vf == vs and vf is not None:
                out[axis_name] = vf
        return out

    @staticmethod
    def active_axis_names(
        morphisms: Optional[Iterable[Any]] = None,
        axis_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, ...]:
        names: Set[str] = {str(k).strip().lower() for k in (axis_schema or {}).keys() if str(k).strip()}
        for m in (morphisms or ()):
            for side in ("domain", "codomain"):
                slots = get_attr(m, side, None) or {}
                if isinstance(slots, dict):
                    for s in slots.values():
                        ax = get_attr(s, "axes", None)
                        if isinstance(ax, dict):
                            names.update(str(k).strip().lower() for k in ax.keys() if str(k).strip())
        return tuple(sorted(names))


def morphism_effect_row(morphism: Any, *, bound_regions: Optional[Dict[str, str]] = None) -> Any:
    """Project a morphism specification into a canonical row-polymorphic `EffectRow`."""
    try:
        from .effect_calculus import project_morphism_effect_row
    except (ImportError, ValueError):
        from effect_calculus import project_morphism_effect_row
    return project_morphism_effect_row(morphism, bound_regions=bound_regions)


__all__ = [
    "REFINEMENT_SAT",
    "REFINEMENT_UNSAT",
    "REFINEMENT_UNDECIDED",
    "normalize_variance_token",
    "CarrierType",
    "UnificationEnv",
    "parse_carrier",
    "format_carrier",
    "unwrap_unary_functor_carrier",
    "CarrierLattice",
    "RefinementAlgebra",
    "UnitAlgebra",
    "TemporalAlgebra",
    "PropertyAlgebra",
    "unify_indexed_product",
    "join_indexed_product",
    "ExponentialType",
    "parse_exponential_carrier",
    "format_exponential_carrier",
    "exponential_order",
    "exponential_nesting_depth",
    "instantiate_exponential",
    "FractionalPermissionTable",
    "ShapeDim",
    "ShapeType",
    "ShapeAlgebra",
    "EffectRowAlgebra",
    "AxisAlgebra",
    "morphism_effect_row",
]
