"""
src/scheme_db.py — Domain-neutral Parametric Algebraic Scheme & Trait DB compiler and loader.

Separates pure structural/algebraic computation (traits, indexing, slicing, tensor/relational
algebra, higher-order combinators) from concrete domain SDK manifests under `modules/`.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

try:
    from .schema import MorphismSpec, PolymorphicPropagationSchema, SlotSpec, derive_value_class
    from .type_system import TOP_CARRIERS, CarrierLattice, CarrierType, format_carrier, parse_carrier
except (ImportError, ValueError):
    from schema import MorphismSpec, PolymorphicPropagationSchema, SlotSpec, derive_value_class
    from type_system import TOP_CARRIERS, CarrierLattice, CarrierType, format_carrier, parse_carrier

SCHEME_SCHEMA_VERSION = "scheme_v1"
SCHEME_MODULE_NAME = "algebraic_schemes"


class TraitSpec(BaseModel):
    """Abstract algebraic capability trait node (type-class) with optional super-traits."""
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    super_traits: List[str] = Field(default_factory=list)


class TraitInstanceSpec(BaseModel):
    """Declarative binding asserting that a carrier satisfies an algebraic trait."""
    model_config = ConfigDict(extra="forbid")

    carrier: str
    trait: str
    module_hint: Optional[str] = None
    priority: int = 0


class HoleSpec(BaseModel):
    """Typed expression hole contract (? : expected_carrier under scope + bound_vars)."""
    model_config = ConfigDict(extra="forbid")

    slot_name: str
    bound_vars: List[str] = Field(default_factory=list)
    expected_carrier: str = "any"
    pure: bool = True
    description: str = ""


class SchemeRealizationSpec(BaseModel):
    """Concrete code realization of a parametric scheme for a trait + target language."""
    model_config = ConfigDict(extra="forbid")

    target_trait: str = "Any"
    language: str = "python"
    code_template: str
    dependencies: List[str] = Field(default_factory=list)
    required_modules: List[str] = Field(default_factory=list)
    priority: int = 0


class AlgebraicSchemeSpec(BaseModel):
    """Canonical parametric algebraic morphism scheme with trait constraints and holes."""
    model_config = ConfigDict(extra="forbid")

    scheme_id: str
    algebra_family: Literal[
        "ccc_combinator",
        "index_algebra",
        "relational_algebra",
        "tensor_algebra",
        "arithmetic_algebra",
    ]
    docstring: str
    type_params: List[str] = Field(default_factory=list)
    trait_constraints: Dict[str, str] = Field(default_factory=dict)
    domain: Dict[str, SlotSpec] = Field(default_factory=dict)
    codomain: Dict[str, SlotSpec] = Field(default_factory=dict)
    holes: Dict[str, HoleSpec] = Field(default_factory=dict)
    realizations: List[SchemeRealizationSpec] = Field(default_factory=list)
    mutation_type: str = "pure"
    polymorphic_propagation: Optional[PolymorphicPropagationSchema] = None

    @model_validator(mode="after")
    def _validate_holes_and_realizations(self) -> "AlgebraicSchemeSpec":
        for h_key in self.holes:
            if h_key not in self.domain:
                raise ValueError(f"Scheme '{self.scheme_id}' hole '{h_key}' not present in domain slots.")
        if not self.realizations:
            raise ValueError(f"Scheme '{self.scheme_id}' must declare at least one realization.")
        return self


class SchemeManifest(BaseModel):
    """JSON manifest schema for an algebraic scheme & trait package under `schemes/*.json`."""
    model_config = ConfigDict(extra="forbid")

    manifest_id: str
    version: str = "1.0.0"
    description: str = ""
    traits: Dict[str, TraitSpec] = Field(default_factory=dict)
    trait_instances: List[TraitInstanceSpec] = Field(default_factory=list)
    schemes: List[AlgebraicSchemeSpec] = Field(default_factory=list)


@dataclass
class CompiledSchemeUniverse:
    """In-memory snapshot of compiled algebraic traits, instances, and parametric schemes."""
    schema_version: str
    fingerprint: str
    traits: Dict[str, TraitSpec] = field(default_factory=dict)
    trait_instances: List[TraitInstanceSpec] = field(default_factory=list)
    schemes: List[AlgebraicSchemeSpec] = field(default_factory=list)
    _trait_ancestors_cache: Dict[str, Set[str]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def validate_trait_dag(self) -> List[str]:
        """Verify acyclicity of super_traits hierarchy."""
        state: Dict[str, int] = {}
        cycles: List[str] = []

        def _dfs(node: str, trail: List[str]) -> None:
            st = state.get(node, 0)
            if st == 2:
                return
            if st == 1:
                cycles.append("Cycle in trait hierarchy: " + " -> ".join(trail + [node]))
                return
            state[node] = 1
            spec = self.traits.get(node)
            if spec is not None:
                for sup in spec.super_traits:
                    _dfs(sup, trail + [node])
            state[node] = 2

        for t_name in sorted(self.traits.keys()):
            if state.get(t_name, 0) == 0:
                _dfs(t_name, [])
        return cycles

    def trait_ancestors(self, trait_name: str) -> Set[str]:
        """Return transitive closure of `trait_name` and all declared super_traits (lowered)."""
        t_clean = str(trait_name or "").strip().lower()
        if not t_clean:
            return set()
        cached = self._trait_ancestors_cache.get(t_clean)
        if cached is not None:
            return set(cached)
        seen: Set[str] = set()
        stack: List[str] = [t_clean]
        by_low: Dict[str, TraitSpec] = {k.strip().lower(): v for k, v in self.traits.items()}
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            spec = by_low.get(cur)
            if spec is not None:
                for sup in spec.super_traits:
                    sup_l = str(sup or "").strip().lower()
                    if sup_l and sup_l not in seen:
                        stack.append(sup_l)
        self._trait_ancestors_cache[t_clean] = seen
        return set(seen)

    def carrier_satisfies_trait(
        self,
        carrier: str,
        trait: str,
        lattice: Any = None,
        loaded_modules: Optional[Iterable[str]] = None,
    ) -> Optional[int]:
        """
        Return best matching instance priority if `carrier` satisfies `trait` under loaded modules,
        or None if unsatisfied.
        """
        t_low = str(trait or "").strip().lower()
        if not t_low or t_low == "any":
            return 0
        c_str = str(carrier or "").strip()
        if not c_str:
            return None
        c_head = parse_carrier(c_str).head.strip().lower()
        if c_head in TOP_CARRIERS:
            # Top/unconstrained carriers can match only generic traits without module locks or when queried
            return None
        mods_l = {str(m).strip().lower() for m in (loaded_modules or ()) if str(m).strip()}
        best_score: Optional[int] = None
        for inst in self.trait_instances:
            if inst.module_hint:
                mh = inst.module_hint.strip().lower()
                if mods_l and mh not in mods_l:
                    continue
            if t_low not in self.trait_ancestors(inst.trait):
                continue
            inst_car = inst.carrier.strip()
            inst_head = parse_carrier(inst_car).head.strip().lower()
            exact_head = (c_head == inst_head)
            sub_match = False
            if not exact_head and lattice is not None and hasattr(lattice, "is_subtype"):
                sub_match = bool(lattice.is_subtype(c_str, inst_car))
            if exact_head or sub_match:
                score = int(inst.priority) + (100 if exact_head else 0)
                if best_score is None or score > best_score:
                    best_score = score
        return best_score

    def augment_lattice(self, lattice: Any, loaded_modules: Iterable[str]) -> Any:
        """
        Build a derived CarrierLattice augmented with formal algebraic trait edges:
          - `trait::<t> <: object` and `trait::<t> <: trait::<sup>`
          - `<carrier> <: trait::<t>` for every loaded-module TraitInstanceSpec.
        """
        if lattice is None:
            return None
        mods_l = {str(m).strip().lower() for m in (loaded_modules or ()) if str(m).strip()}
        tp_copy: Dict[str, Set[str]] = {
            k: set(v) for k, v in (getattr(lattice, "type_parents", None) or {}).items()
        }
        for t_name, t_spec in self.traits.items():
            t_node = f"trait::{t_name.strip().lower()}"
            tp_copy.setdefault(t_node, set()).add("object")
            for sup in t_spec.super_traits:
                sup_s = str(sup or "").strip().lower()
                if sup_s:
                    tp_copy[t_node].add(f"trait::{sup_s}")
        for inst in self.trait_instances:
            mh = str(inst.module_hint or "").strip().lower()
            if mh and mods_l and mh not in mods_l:
                continue
            car_head = parse_carrier(inst.carrier).head.strip().lower()
            tr_l = str(inst.trait or "").strip().lower()
            if car_head and tr_l:
                tp_copy.setdefault(car_head, set()).add(f"trait::{tr_l}")

        pre_type_ancs: Optional[Dict[str, Dict[str, int]]] = None
        base_type_cache = getattr(lattice, "_type_ancestors_cache", None)
        base_tp = getattr(lattice, "type_parents", None) or {}
        if isinstance(base_type_cache, dict) and base_type_cache and len(base_type_cache) >= len(base_tp):
            obj_ancs = dict(lattice.type_ancestors("object"))
            if "object" not in obj_ancs:
                obj_ancs["object"] = 0
            traits_by_low: Dict[str, TraitSpec] = {k.strip().lower(): v for k, v in self.traits.items()}

            # Exact shortest-path ancestor map for each trait::<t> node (including super-traits and object)
            trait_node_ancs: Dict[str, Dict[str, int]] = {}
            all_t_names = set(traits_by_low.keys()) | {
                str(inst.trait or "").strip().lower()
                for inst in self.trait_instances
                if str(inst.trait or "").strip()
            }
            for t_low in all_t_names:
                t_node = f"trait::{t_low}"
                dists: Dict[str, int] = {t_node: 0}
                q: List[Tuple[str, int]] = [(t_low, 0)]
                while q:
                    cur_t, d = q.pop(0)
                    t_spec = traits_by_low.get(cur_t)
                    if t_spec is not None:
                        for oa, od in obj_ancs.items():
                            cand_d = d + 1 + od
                            if oa not in dists or cand_d < dists[oa]:
                                dists[oa] = cand_d
                        for sup in t_spec.super_traits:
                            sup_l = str(sup or "").strip().lower()
                            if sup_l:
                                s_node = f"trait::{sup_l}"
                                if s_node not in dists or d + 1 < dists[s_node]:
                                    dists[s_node] = d + 1
                                    q.append((sup_l, d + 1))
                                if sup_l not in dists or d + 1 < dists[sup_l]:
                                    dists[sup_l] = d + 1
                                    for oa, od in (base_type_cache.get(sup_l) or {}).items():
                                        cand_b = d + 1 + od
                                        if oa not in dists or cand_b < dists[oa]:
                                            dists[oa] = cand_b
                trait_node_ancs[t_node] = dists

            car_trait_edges: Dict[str, Set[str]] = {}
            for inst in self.trait_instances:
                mh = str(inst.module_hint or "").strip().lower()
                if mh and mods_l and mh not in mods_l:
                    continue
                car_head = parse_carrier(inst.carrier).head.strip().lower()
                tr_l = str(inst.trait or "").strip().lower()
                if car_head and tr_l:
                    car_trait_edges.setdefault(car_head, set()).add(f"trait::{tr_l}")

            pre_type_ancs = {k: dict(v) for k, v in base_type_cache.items()}
            for t_node, t_dists in trait_node_ancs.items():
                cur_td = pre_type_ancs.setdefault(t_node, {})
                for anc_k, d_k in t_dists.items():
                    if anc_k not in cur_td or d_k < cur_td[anc_k]:
                        cur_td[anc_k] = d_k
            for car_head in car_trait_edges:
                if car_head not in pre_type_ancs:
                    pre_type_ancs[car_head] = dict(lattice.type_ancestors(car_head))
            if car_trait_edges:
                edge_heads = set(car_trait_edges.keys())
                for node_ancs in pre_type_ancs.values():
                    hits = edge_heads & node_ancs.keys()
                    for ch_hit in hits:
                        d_to_ch = node_ancs[ch_hit]
                        for t_node in car_trait_edges[ch_hit]:
                            for anc_k, d_t in pre_type_ancs[t_node].items():
                                cand_d = d_to_ch + 1 + d_t
                                if anc_k not in node_ancs or cand_d < node_ancs[anc_k]:
                                    node_ancs[anc_k] = cand_d
                            bare_t = t_node.split("::", 1)[1] if "::" in t_node else ""
                            if bare_t:
                                if bare_t not in node_ancs or d_to_ch + 1 < node_ancs[bare_t]:
                                    node_ancs[bare_t] = d_to_ch + 1
                                for anc_k, d_b in (base_type_cache.get(bare_t) or {}).items():
                                    cand_bd = d_to_ch + 1 + d_b
                                    if anc_k not in node_ancs or cand_bd < node_ancs[anc_k]:
                                        node_ancs[anc_k] = cand_bd

        base_state_cache = getattr(lattice, "_state_ancestors_cache", None)
        pre_state_ancs = (
            {k: dict(v) for k, v in base_state_cache.items()}
            if isinstance(base_state_cache, dict) and base_state_cache
            else None
        )
        return CarrierLattice(
            type_parents=tp_copy,
            state_parents={k: set(v) for k, v in (getattr(lattice, "state_parents", None) or {}).items()},
            top_types=getattr(lattice, "top_types", ()) or (),
            type_variances=getattr(lattice, "type_variances", {}) or {},
            variadic_variances=getattr(lattice, "variadic_variances", {}) or {},
            formats=getattr(lattice, "formats", {}) or {},
            precomputed_type_ancestors=pre_type_ancs,
            precomputed_state_ancestors=pre_state_ancs,
            precomputed_type_lubs=None,
            property_schema=getattr(lattice, "property_schema", None),
            effect_grades=getattr(lattice, "effect_grades", None),
        )

    def with_trait_instances(
        self,
        extra_instances: Iterable[Union[TraitInstanceSpec, Dict[str, Any]]],
    ) -> "CompiledSchemeUniverse":
        """Return a derived CompiledSchemeUniverse merging manifest-declared trait instances."""
        merged: Dict[Tuple[str, str, str], TraitInstanceSpec] = {}
        for item in list(self.trait_instances) + list(extra_instances or ()):
            if isinstance(item, TraitInstanceSpec):
                spec = item
            elif isinstance(item, dict):
                car = str(item.get("carrier") or "").strip()
                tr = str(item.get("trait") or "").strip()
                if not car or not tr:
                    continue
                mh_raw = item.get("module_hint")
                mh = str(mh_raw).strip() if mh_raw else None
                spec = TraitInstanceSpec(
                    carrier=car,
                    trait=tr,
                    module_hint=mh,
                    priority=int(item.get("priority", 10)),
                )
            else:
                continue
            key = (
                spec.carrier.strip().lower(),
                spec.trait.strip().lower(),
                str(spec.module_hint or "").strip().lower(),
            )
            prev = merged.get(key)
            if prev is None or int(spec.priority) > int(prev.priority):
                merged[key] = spec
        return replace(self, trait_instances=list(merged.values()))

    def _bind_type_vars_in_carrier(
        self,
        carrier_str: str,
        type_params_set: Set[str],
        trait_constraints: Dict[str, str],
        real_trait: str,
        *,
        attach_bounds: bool,
    ) -> str:
        """Annotate polymorphic type variables `T` with `T<:trait::Bound` inside domain slots."""
        if not attach_bounds:
            return carrier_str
        rt_low = str(real_trait or "").strip().lower()
        rt_ancs = self.trait_ancestors(real_trait) if rt_low and rt_low != "any" else set()

        def _rewrite(ct: CarrierType) -> CarrierType:
            if ct.is_var:
                v_up = ct.head.upper()
                if v_up in type_params_set:
                    raw_tr = str(trait_constraints.get(v_up) or trait_constraints.get(ct.head) or "").strip()
                    eff_tr = raw_tr
                    if rt_low and rt_low != "any":
                        if not eff_tr or eff_tr.lower() in rt_ancs:
                            eff_tr = real_trait.strip()
                    if eff_tr and eff_tr.lower() != "any":
                        return CarrierType(
                            head=ct.head,
                            is_var=True,
                            bound=parse_carrier(f"trait::{eff_tr}"),
                        )
                return ct
            if ct.args:
                return CarrierType(
                    head=ct.head,
                    args=tuple(_rewrite(a) for a in ct.args),
                    is_arg_list=ct.is_arg_list,
                )
            return ct

        parsed = parse_carrier(carrier_str)
        rewritten = _rewrite(parsed)
        return carrier_str if rewritten == parsed else format_carrier(rewritten)

    def project_for_universe(
        self,
        loaded_modules: Iterable[str],
        lattice: Any = None,
        active_carriers: Optional[Iterable[str]] = None,
        language: str = "python",
    ) -> List[MorphismSpec]:
        """
        Materialize domain-neutral MorphismSpec projections from algebraic schemes whose required
        modules and trait constraints are active for the current universe / active carriers.
        """
        mods_l = {str(m).strip().lower() for m in loaded_modules if str(m).strip()}
        lang_l = str(language or "python").strip().lower()
        carrier_pool = [str(c).strip() for c in (active_carriers or ()) if str(c).strip()]

        projected: List[MorphismSpec] = []
        for scheme in self.schemes:
            eligible: List[Tuple[int, SchemeRealizationSpec]] = []
            for real in scheme.realizations:
                if str(real.language or "python").strip().lower() != lang_l:
                    continue
                req_mods = {str(m).strip().lower() for m in real.required_modules if str(m).strip()}
                if not req_mods.issubset(mods_l):
                    continue
                t_low = str(real.target_trait or "any").strip().lower()
                trait_bonus = 0
                if t_low and t_low != "any":
                    if carrier_pool:
                        best_c = None
                        for car in carrier_pool:
                            sc = self.carrier_satisfies_trait(car, real.target_trait, lattice, mods_l)
                            if sc is not None and (best_c is None or sc > best_c):
                                best_c = sc
                        if best_c is None:
                            if any(parse_carrier(c).head.lower() in TOP_CARRIERS for c in carrier_pool) and not req_mods:
                                trait_bonus = 0
                            else:
                                continue
                        else:
                            trait_bonus = best_c
                    else:
                        has_any_inst = any(
                            t_low in self.trait_ancestors(inst.trait)
                            and (not inst.module_hint or inst.module_hint.strip().lower() in mods_l)
                            for inst in self.trait_instances
                        )
                        if not has_any_inst:
                            continue
                eligible.append((int(real.priority) + trait_bonus, real))

            if not eligible:
                continue

            eligible.sort(key=lambda item: (-item[0], item[1].target_trait))
            seen_traits: Set[str] = set()
            chosen_reals: List[SchemeRealizationSpec] = []
            for _sc, real in eligible:
                tr_k = str(real.target_trait or "any").strip().lower()
                if tr_k in seen_traits:
                    continue
                seen_traits.add(tr_k)
                chosen_reals.append(real)

            tp_set = {str(tp or "").strip().upper() for tp in (scheme.type_params or ()) if str(tp or "").strip()}
            for idx, real in enumerate(chosen_reals):
                mid = (
                    scheme.scheme_id
                    if idx == 0
                    else f"{scheme.scheme_id}__{real.target_trait.strip().upper()}"
                )
                dom_copy: Dict[str, SlotSpec] = {}
                real_trait = str(real.target_trait or "any").strip()
                specialized_primary = False
                has_type_param_slot = False
                for s_name, s_spec in scheme.domain.items():
                    s_copy = s_spec.model_copy(deep=True)
                    orig_car = str(s_copy.carrier or "any").strip()
                    bound_car = self._bind_type_vars_in_carrier(
                        orig_car,
                        tp_set,
                        scheme.trait_constraints,
                        real_trait,
                        attach_bounds=True,
                    )
                    if bound_car != orig_car:
                        s_copy = s_copy.model_copy(update={"carrier": bound_car})
                        has_type_param_slot = True
                    elif parse_carrier(orig_car).is_var and orig_car.upper() in tp_set:
                        has_type_param_slot = True
                    elif (
                        not has_type_param_slot
                        and not specialized_primary
                        and real_trait.lower() != "any"
                        and derive_value_class(s_copy) == "data"
                        and orig_car.lower() in TOP_CARRIERS
                    ):
                        s_copy = s_copy.model_copy(update={"carrier": f"trait::{real_trait}"})
                        specialized_primary = True
                    hole_obj = scheme.holes.get(s_name)
                    if hole_obj is not None:
                        s_copy = s_copy.model_copy(update={"hole_spec": hole_obj.model_dump()})
                    dom_copy[s_name] = s_copy
                cod_copy: Dict[str, SlotSpec] = {
                    s_name: s_spec.model_copy(deep=True)
                    for s_name, s_spec in scheme.codomain.items()
                }
                projected.append(
                    MorphismSpec(
                        morphism_id=mid,
                        module_name=SCHEME_MODULE_NAME,
                        docstring=scheme.docstring,
                        code_template=real.code_template,
                        dependencies=list(real.dependencies),
                        domain=dom_copy,
                        codomain=cod_copy,
                        mutation_type=scheme.mutation_type,
                        polymorphic_propagation=(
                            scheme.polymorphic_propagation.model_copy(deep=True)
                            if scheme.polymorphic_propagation is not None
                            else None
                        ),
                    )
                )
        return projected


def _collect_scheme_json_files(schemes_dir: Path) -> List[Path]:
    if not schemes_dir.is_dir():
        return []
    return sorted(p for p in schemes_dir.glob("*.json") if p.is_file())


def compute_schemes_fingerprint(schemes_dir: Union[str, os.PathLike[str]]) -> str:
    """Compute SHA-256 fingerprint across all sorted JSON manifests in `schemes_dir`."""
    s_dir = Path(schemes_dir)
    h = hashlib.sha256()
    h.update(SCHEME_SCHEMA_VERSION.encode("utf-8"))
    for jpath in _collect_scheme_json_files(s_dir):
        h.update(jpath.name.encode("utf-8"))
        h.update(jpath.read_bytes())
    return h.hexdigest()


def load_scheme_manifests(schemes_dir: Union[str, os.PathLike[str]]) -> List[SchemeManifest]:
    """Load and strictly validate all `*.json` manifests in `schemes_dir`."""
    s_dir = Path(schemes_dir)
    manifests: List[SchemeManifest] = []
    for jpath in _collect_scheme_json_files(s_dir):
        raw = json.loads(jpath.read_text(encoding="utf-8"))
        manifests.append(SchemeManifest.model_validate(raw))
    return manifests


def compile_schemes_db(
    schemes_dir: Union[str, os.PathLike[str]] = "schemes",
    db_path: Union[str, os.PathLike[str]] = "schemes/schemes.db",
) -> CompiledSchemeUniverse:
    """Compile `schemes/*.json` manifests into normalized SQLite `scheme_v1` DB and validate DAGs."""
    s_dir = Path(schemes_dir)
    d_path = Path(db_path)
    manifests = load_scheme_manifests(s_dir)

    traits: Dict[str, TraitSpec] = {}
    trait_instances: List[TraitInstanceSpec] = []
    schemes: List[AlgebraicSchemeSpec] = []
    seen_scheme_ids: Set[str] = set()

    for mf in manifests:
        for t_key, t_spec in mf.traits.items():
            traits[t_spec.name or t_key] = t_spec
        trait_instances.extend(mf.trait_instances)
        for sch in mf.schemes:
            if sch.scheme_id in seen_scheme_ids:
                raise ValueError(f"Duplicate algebraic scheme_id '{sch.scheme_id}' in {mf.manifest_id}.")
            seen_scheme_ids.add(sch.scheme_id)
            schemes.append(sch)

    fp = compute_schemes_fingerprint(s_dir)
    compiled = CompiledSchemeUniverse(
        schema_version=SCHEME_SCHEMA_VERSION,
        fingerprint=fp,
        traits=traits,
        trait_instances=trait_instances,
        schemes=schemes,
    )
    cycles = compiled.validate_trait_dag()
    if cycles:
        raise ValueError("; ".join(cycles))

    d_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = d_path.with_name(f".{d_path.name}.tmp.{os.getpid()}")
    if tmp_path.exists():
        tmp_path.unlink()

    with contextlib.closing(sqlite3.connect(str(tmp_path))) as conn:
        conn.execute("CREATE TABLE scheme_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            "CREATE TABLE algebraic_traits ("
            "name TEXT PRIMARY KEY, description TEXT NOT NULL, super_traits_json TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE trait_instances ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, carrier TEXT NOT NULL, trait TEXT NOT NULL, "
            "module_hint TEXT, priority INTEGER NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE schemes ("
            "scheme_id TEXT PRIMARY KEY, algebra_family TEXT NOT NULL, docstring TEXT NOT NULL, "
            "type_params_json TEXT NOT NULL, trait_constraints_json TEXT NOT NULL, "
            "domain_json TEXT NOT NULL, codomain_json TEXT NOT NULL, mutation_type TEXT NOT NULL, "
            "polymorphic_propagation_json TEXT)"
        )
        conn.execute(
            "CREATE TABLE scheme_holes ("
            "scheme_id TEXT NOT NULL, slot_name TEXT NOT NULL, bound_vars_json TEXT NOT NULL, "
            "expected_carrier TEXT NOT NULL, pure INTEGER NOT NULL, description TEXT NOT NULL, "
            "PRIMARY KEY (scheme_id, slot_name))"
        )
        conn.execute(
            "CREATE TABLE scheme_realizations ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, scheme_id TEXT NOT NULL, target_trait TEXT NOT NULL, "
            "language TEXT NOT NULL, code_template TEXT NOT NULL, dependencies_json TEXT NOT NULL, "
            "required_modules_json TEXT NOT NULL, priority INTEGER NOT NULL)"
        )

        conn.executemany(
            "INSERT INTO scheme_meta (key, value) VALUES (?, ?)",
            [
                ("schema_version", SCHEME_SCHEMA_VERSION),
                ("fingerprint", fp),
                ("trait_count", str(len(traits))),
                ("instance_count", str(len(trait_instances))),
                ("scheme_count", str(len(schemes))),
            ],
        )
        for t_name, t_spec in sorted(traits.items()):
            conn.execute(
                "INSERT INTO algebraic_traits (name, description, super_traits_json) VALUES (?, ?, ?)",
                (t_name, t_spec.description, json.dumps(t_spec.super_traits)),
            )
        for inst in trait_instances:
            conn.execute(
                "INSERT INTO trait_instances (carrier, trait, module_hint, priority) VALUES (?, ?, ?, ?)",
                (inst.carrier, inst.trait, inst.module_hint, int(inst.priority)),
            )
        for sch in schemes:
            dom_dump = {k: v.model_dump() for k, v in sch.domain.items()}
            cod_dump = {k: v.model_dump() for k, v in sch.codomain.items()}
            pp_json = (
                json.dumps(sch.polymorphic_propagation.model_dump())
                if sch.polymorphic_propagation is not None
                else None
            )
            conn.execute(
                "INSERT INTO schemes ("
                "scheme_id, algebra_family, docstring, type_params_json, trait_constraints_json, "
                "domain_json, codomain_json, mutation_type, polymorphic_propagation_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sch.scheme_id,
                    sch.algebra_family,
                    sch.docstring,
                    json.dumps(sch.type_params),
                    json.dumps(sch.trait_constraints),
                    json.dumps(dom_dump),
                    json.dumps(cod_dump),
                    sch.mutation_type,
                    pp_json,
                ),
            )
            for s_name, h_spec in sch.holes.items():
                conn.execute(
                    "INSERT INTO scheme_holes (scheme_id, slot_name, bound_vars_json, expected_carrier, pure, description) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        sch.scheme_id,
                        s_name,
                        json.dumps(h_spec.bound_vars),
                        h_spec.expected_carrier,
                        1 if h_spec.pure else 0,
                        h_spec.description,
                    ),
                )
            for real in sch.realizations:
                conn.execute(
                    "INSERT INTO scheme_realizations ("
                    "scheme_id, target_trait, language, code_template, dependencies_json, required_modules_json, priority"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        sch.scheme_id,
                        real.target_trait,
                        real.language,
                        real.code_template,
                        json.dumps(real.dependencies),
                        json.dumps(real.required_modules),
                        int(real.priority),
                    ),
                )
        conn.commit()
    os.replace(tmp_path, d_path)
    return compiled


def load_compiled_schemes(db_path: Union[str, os.PathLike[str]]) -> CompiledSchemeUniverse:
    """Load CompiledSchemeUniverse from compiled SQLite DB (`scheme_v1`)."""
    d_path = Path(db_path)
    if (not d_path.exists() or d_path.stat().st_size == 0) and d_path.parent.is_dir():
        ensure_schemes_compiled(schemes_dir=d_path.parent, db_path=d_path)
    with contextlib.closing(sqlite3.connect(str(d_path))) as conn:
        meta = dict(conn.execute("SELECT key, value FROM scheme_meta").fetchall())
        ver = meta.get("schema_version", "")
        if ver != SCHEME_SCHEMA_VERSION:
            raise ValueError(f"Unsupported scheme DB schema_version={ver!r} (expected {SCHEME_SCHEMA_VERSION!r}).")

        traits: Dict[str, TraitSpec] = {}
        for name, desc, sup_j in conn.execute(
            "SELECT name, description, super_traits_json FROM algebraic_traits"
        ).fetchall():
            traits[name] = TraitSpec(
                name=name,
                description=desc,
                super_traits=json.loads(sup_j),
            )

        instances: List[TraitInstanceSpec] = []
        for car, tr, mh, prio in conn.execute(
            "SELECT carrier, trait, module_hint, priority FROM trait_instances ORDER BY id"
        ).fetchall():
            instances.append(
                TraitInstanceSpec(carrier=car, trait=tr, module_hint=mh, priority=int(prio))
            )

        holes_by_scheme: Dict[str, Dict[str, HoleSpec]] = {}
        for sid, sname, bv_j, exp_c, pure_i, desc in conn.execute(
            "SELECT scheme_id, slot_name, bound_vars_json, expected_carrier, pure, description FROM scheme_holes"
        ).fetchall():
            holes_by_scheme.setdefault(sid, {})[sname] = HoleSpec(
                slot_name=sname,
                bound_vars=json.loads(bv_j),
                expected_carrier=exp_c,
                pure=bool(pure_i),
                description=desc,
            )

        reals_by_scheme: Dict[str, List[SchemeRealizationSpec]] = {}
        for sid, tr, lang, tmpl, deps_j, req_j, prio in conn.execute(
            "SELECT scheme_id, target_trait, language, code_template, dependencies_json, required_modules_json, priority "
            "FROM scheme_realizations ORDER BY id"
        ).fetchall():
            reals_by_scheme.setdefault(sid, []).append(
                SchemeRealizationSpec(
                    target_trait=tr,
                    language=lang,
                    code_template=tmpl,
                    dependencies=json.loads(deps_j),
                    required_modules=json.loads(req_j),
                    priority=int(prio),
                )
            )

        schemes: List[AlgebraicSchemeSpec] = []
        for sid, fam, doc, tp_j, tc_j, dom_j, cod_j, mut, pp_j in conn.execute(
            "SELECT scheme_id, algebra_family, docstring, type_params_json, trait_constraints_json, "
            "domain_json, codomain_json, mutation_type, polymorphic_propagation_json FROM schemes ORDER BY rowid"
        ).fetchall():
            dom_raw = json.loads(dom_j)
            cod_raw = json.loads(cod_j)
            pp_obj = PolymorphicPropagationSchema.model_validate(json.loads(pp_j)) if pp_j else None
            schemes.append(
                AlgebraicSchemeSpec(
                    scheme_id=sid,
                    algebra_family=fam,
                    docstring=doc,
                    type_params=json.loads(tp_j),
                    trait_constraints=json.loads(tc_j),
                    domain={k: SlotSpec.model_validate(v) for k, v in dom_raw.items()},
                    codomain={k: SlotSpec.model_validate(v) for k, v in cod_raw.items()},
                    holes=holes_by_scheme.get(sid, {}),
                    realizations=reals_by_scheme.get(sid, []),
                    mutation_type=mut,
                    polymorphic_propagation=pp_obj,
                )
            )

        return CompiledSchemeUniverse(
            schema_version=ver,
            fingerprint=meta.get("fingerprint", ""),
            traits=traits,
            trait_instances=instances,
            schemes=schemes,
        )


def ensure_schemes_compiled(
    schemes_dir: Union[str, os.PathLike[str]] = "schemes",
    db_path: Union[str, os.PathLike[str]] = "schemes/schemes.db",
) -> Optional[Path]:
    """Compile `schemes_dir` into `db_path` only when missing, stale, or schema-mismatched."""
    s_dir = Path(schemes_dir)
    if not _collect_scheme_json_files(s_dir):
        return None
    d_path = Path(db_path)
    expected_fp = compute_schemes_fingerprint(s_dir)
    if d_path.is_file():
        try:
            with contextlib.closing(sqlite3.connect(str(d_path))) as conn:
                meta = dict(conn.execute("SELECT key, value FROM scheme_meta").fetchall())
                if (
                    meta.get("schema_version") == SCHEME_SCHEMA_VERSION
                    and meta.get("fingerprint") == expected_fp
                ):
                    return d_path
        except Exception:
            pass
    compile_schemes_db(s_dir, d_path)
    return d_path


def _discover_non_core_tokens_for_purity(modules_dir: Path) -> Tuple[Set[str], Set[str]]:
    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    domain_names: Set[str] = set()
    import_roots: Set[str] = set()
    if not modules_dir.is_dir():
        return domain_names, import_roots
    for mod_path in sorted(modules_dir.glob("*.json")):
        try:
            data = json.loads(mod_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if bool(data.get("is_core", False)):
            continue
        stem = mod_path.stem.strip().lower()
        mod_name = str(data.get("module") or "").strip().lower()
        for nm in (stem, mod_name):
            if nm and nm not in stdlib_names:
                domain_names.add(nm)
                import_roots.add(nm)
        for al in (data.get("aliases") or ()):
            al_s = str(al or "").strip().lower()
            if al_s and al_s not in stdlib_names:
                import_roots.add(al_s)
    return domain_names, import_roots


def validate_scheme_purity(
    schemes_dir: Union[str, os.PathLike[str]] = "schemes",
    modules_dir: Union[str, os.PathLike[str]] = "modules",
) -> List[str]:
    """
    Verify scheme manifests under `schemes_dir` remain purely core-language polymorphic:
      - No concrete `trait_instances` declarations (instances belong in modules/*.json).
      - No non-empty `required_modules` on realizations.
      - No non-core domain/library references in templates, dependencies, docstrings, or carriers.
    """
    s_dir = Path(schemes_dir)
    m_dir = Path(modules_dir)
    domain_names, import_roots = _discover_non_core_tokens_for_purity(m_dir)
    violations: List[str] = []

    for mf in load_scheme_manifests(s_dir):
        mid_mf = mf.manifest_id
        for inst in mf.trait_instances:
            violations.append(
                f"{mid_mf}: concrete trait_instance ({inst.carrier} -> {inst.trait}) must live in modules/*.json."
            )
        for sch in mf.schemes:
            sid = sch.scheme_id
            for tok in re.findall(r"[A-Za-z0-9_]+", (sch.docstring or "").lower()):
                if tok in domain_names:
                    violations.append(f"{mid_mf}/{sid}: docstring references non-core domain '{tok}'.")
            for s_map in (sch.domain, sch.codomain):
                for s_name, s_spec in s_map.items():
                    car_low = str(s_spec.carrier or "").strip().lower()
                    for tok in re.findall(r"[A-Za-z0-9_]+", car_low):
                        if tok in domain_names:
                            violations.append(f"{mid_mf}/{sid}.{s_name}: carrier references non-core domain '{tok}'.")
            for real in sch.realizations:
                if real.required_modules:
                    violations.append(
                        f"{mid_mf}/{sid}: realization declares non-core required_modules={real.required_modules}."
                    )
                for text_src in [real.code_template, *real.dependencies]:
                    for tok in re.findall(r"[A-Za-z0-9_]+", str(text_src or "").lower()):
                        if tok in import_roots:
                            violations.append(
                                f"{mid_mf}/{sid}: realization references non-core token '{tok}'."
                            )
    return violations


__all__ = [
    "SCHEME_SCHEMA_VERSION",
    "SCHEME_MODULE_NAME",
    "TraitSpec",
    "TraitInstanceSpec",
    "HoleSpec",
    "SchemeRealizationSpec",
    "AlgebraicSchemeSpec",
    "SchemeManifest",
    "CompiledSchemeUniverse",
    "compute_schemes_fingerprint",
    "load_scheme_manifests",
    "validate_scheme_purity",
    "compile_schemes_db",
    "load_compiled_schemes",
    "ensure_schemes_compiled",
]
