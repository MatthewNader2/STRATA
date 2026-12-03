"""
src/strata_pipeline.py — Unified, module-agnostic STRATA pipeline runner.

Connects:
  Layer 0: Unified ProgramTerm Frontend (formal syntax for model-free profiles; neural frontend otherwise)
  Layer 1: Neutral Per-Subgoal Morphism Retrieval (zero keyword-stuffing reliance)
  Layer 2: Categorical Derivation Planning with Coherent Cross-Module Coercions & Linear Resource Checks
  Layer 3: Pure Algebraic Derivation Lowering & LanguageBackend Code Emission
  Layer 4/5: Declarative Module Runtime Setups & Optional Sandboxed Execution
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from .bidirectional_elaborator import (
        BidirectionalElaborationResult,
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from .categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
    from .coercion_graph import (
        CarrierLattice,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        build_carrier_entry_prototypes,
    )
    from .config import settings
    from .derivation_lowerer import LoweredStep, lower_and_emit
    from .frontends import compile_prompt_to_term, parse_formal_term
    from .intent_ir import IntentTerm, ProgramTerm
    from .language_backend import get_active_language_spec, get_language_backend, set_active_language_spec
    from .morphism_retriever import CandidateMatch, MorphismRetriever
    from .schema import ModuleManifest, get_attr, normalize_typestate
    from .type_system import UnitAlgebra, parse_carrier
except (ImportError, ValueError):
    from bidirectional_elaborator import (
        BidirectionalElaborationResult,
        BidirectionalElaborator,
        UniverseSignatureIndex,
        extract_python_code_block,
    )
    from categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
    from coercion_graph import (
        CarrierLattice,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        build_carrier_entry_prototypes,
    )
    from config import settings
    from derivation_lowerer import LoweredStep, lower_and_emit
    from frontends import compile_prompt_to_term, parse_formal_term
    from intent_ir import IntentTerm, ProgramTerm
    from language_backend import get_active_language_spec, get_language_backend, set_active_language_spec
    from morphism_retriever import CandidateMatch, MorphismRetriever
    from schema import ModuleManifest, get_attr, normalize_typestate
    from type_system import UnitAlgebra, parse_carrier


@dataclass(frozen=True)
class PipelineRunResult:
    ok: bool
    stage_failed: Optional[str] = None
    refusal_kind: Optional[str] = None
    error: Optional[str] = None
    warnings: Tuple[str, ...] = ()
    program: Optional[ProgramTerm] = None
    derivation: Optional[CandidateDerivation] = None
    derivation_candidates: Tuple[CandidateDerivation, ...] = ()
    lowered_steps: Tuple[LoweredStep, ...] = ()
    code: str = ""
    coercion_count: int = 0
    runtime_setups: Tuple[Dict[str, Any], ...] = ()
    sandbox_result: Optional[Dict[str, Any]] = None


def _count_coercions(steps: Iterable[DerivationStep]) -> int:
    total = 0
    for step in steps:
        if step.is_coercion:
            total += 1
        if step.body_steps:
            total += _count_coercions(step.body_steps)
        if step.else_steps:
            total += _count_coercions(step.else_steps)
    return total


def _iter_leaf_steps(steps: Iterable[DerivationStep]) -> Iterable[DerivationStep]:
    for step in steps:
        if step.kind == "call":
            yield step
        if step.body_steps:
            yield from _iter_leaf_steps(step.body_steps)
        if step.else_steps:
            yield from _iter_leaf_steps(step.else_steps)


def _tokenize_prompt_words(text: str) -> Set[str]:
    """Tokenize text into lowercased identifier and alphanumeric word segments without regex."""
    low = str(text or "").lower()
    tokens: Set[str] = set()
    buf_ident: List[str] = []
    buf_alnum: List[str] = []
    for ch in low:
        if ch.isalnum() or ch in ("_", "-"):
            buf_ident.append(ch)
        else:
            if buf_ident:
                tokens.add("".join(buf_ident))
                buf_ident.clear()
        if ch.isalnum():
            buf_alnum.append(ch)
        else:
            if buf_alnum:
                tokens.add("".join(buf_alnum))
                buf_alnum.clear()
    if buf_ident:
        tokens.add("".join(buf_ident))
    if buf_alnum:
        tokens.add("".join(buf_alnum))
    return tokens


def _extract_dep_roots_plain(deps: Iterable[Any]) -> Set[str]:
    """Extract lowercased top-level module roots from dependency import specs without regex or ast."""
    roots: Set[str] = set()
    for raw_dep in deps or ():
        s = str(raw_dep or "").strip()
        if not s:
            continue
        parts = s.split()
        if parts[0] == "from" and len(parts) >= 2:
            mod_root = parts[1].split(".", 1)[0].strip().lower()
            if mod_root:
                roots.add(mod_root)
        elif parts[0] == "import":
            rest = s[len("import"):].strip()
            for item in rest.split(","):
                tok = item.strip().split()[0] if item.strip() else ""
                mod_root = tok.split(".", 1)[0].strip().lower()
                if mod_root:
                    roots.add(mod_root)
        else:
            mod_root = parts[0].split(".", 1)[0].strip().lower()
            if mod_root:
                roots.add(mod_root)
    return roots


def _count_prompt_numeric_tokens(prompt: str) -> int:
    """Count distinct digit runs in `prompt` without regex."""
    s = str(prompt or "")
    count = 0
    in_num = False
    for ch in s:
        if ch.isdigit():
            if not in_num:
                count += 1
                in_num = True
        elif ch not in (".", ","):
            in_num = False
    return count


def _format_repair_candidate_hints(cands_by_term: Dict[str, List[Any]], pre_sigs: Iterable[str]) -> str:
    """Build compact typed operation signatures for failed/matched terms to guide Stage-1 repair."""
    lines: List[str] = []
    for tid, cands in list((cands_by_term or {}).items())[:6]:
        if not cands:
            continue
        c_strs: List[str] = []
        for cm in cands[:2]:
            morph = get_attr(cm, "morphism", cm)
            mid = str(get_attr(morph, "morphism_id", None) or get_attr(cm, "morphism_id", "")).strip()
            raw_dom = get_attr(morph, "domain", {}) or {}
            dom_s = ", ".join(
                f"{sk}:{str(get_attr(sv, 'carrier', None) or 'any')}{'*' if get_attr(sv, 'required', True) and get_attr(sv, 'default_value', None) is None else ''}"
                for sk, sv in list(raw_dom.items())[:5]
            )
            raw_cod = get_attr(morph, "codomain", {}) or {}
            cod_s = ", ".join(str(get_attr(sv, "carrier", None) or "any") for sv in list(raw_cod.values())[:2]) or "Unit"
            c_strs.append(f"{mid}({dom_s}) -> {cod_s}")
        if c_strs:
            lines.append(f"  {tid}: " + " | ".join(c_strs))
    if not lines and pre_sigs:
        for ps in list(pre_sigs)[:8]:
            lines.append(f"  {ps}")
    return "\n".join(lines)


def _should_repair_under_specified(
    reason: Optional[str],
    cands_by_term: Dict[str, List[Any]],
    prompt: str,
    allow_estimated: Optional[bool],
) -> bool:
    """Permit one repair turn on UNDER_SPECIFIED only when missing slot is computable or estimation is enabled."""
    if allow_estimated:
        return True
    if _count_prompt_numeric_tokens(prompt) < 2:
        return False
    msg = str(reason or "")
    numeric_carriers = {"int", "integer", "float", "number", "scalar"}
    for part in msg.split(";"):
        head = part.split(":", 2)[1].strip() if part.count(":") >= 2 else ""
        if "." in head:
            mid, slot = head.rsplit(".", 1)
            for cands in (cands_by_term or {}).values():
                for cm in cands:
                    morph = get_attr(cm, "morphism", cm)
                    if str(get_attr(morph, "morphism_id", "")).strip() == mid:
                        raw_dom = get_attr(morph, "domain", {}) or {}
                        sobj = raw_dom.get(slot)
                        car = str(get_attr(sobj, "carrier", "") or "").strip().lower()
                        if car in numeric_carriers:
                            return True
    return False


_CORE_SAFE_STDLIB_MODULES: Set[str] = {
    "abc", "bisect", "collections", "copy", "csv", "dataclasses", "datetime",
    "decimal", "enum", "fractions", "functools", "heapq", "io", "itertools",
    "json", "math", "operator", "pprint", "random", "re", "statistics", "string",
    "textwrap", "time", "types", "typing", "uuid", "warnings",
}


class StrataPipeline:
    """Single canonical, hot-swappable pipeline orchestrator over a compiled categorical universe."""

    def __init__(
        self,
        morphisms: Iterable[Any],
        lattice: Any,
        *,
        has_llm: bool = False,
        generate_fn: Optional[Callable[..., str]] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        rerank_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        rerank_batch_fn: Optional[Callable[[Sequence[Tuple[str, List[str]]]], List[List[float]]]] = None,
        choice_scorer_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        schema_bind_fn: Optional[Callable[..., Any]] = None,
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        module_runtime_setups: Optional[Dict[str, Dict[str, Any]]] = None,
        module_imports: Optional[Dict[str, List[str]]] = None,
        module_aliases: Optional[Dict[str, List[str]]] = None,
        core_modules: Optional[Iterable[str]] = None,
        language_spec: Optional[Any] = None,
        units: Optional[Dict[str, Any]] = None,
        max_coercion_hops: Optional[int] = None,
        enable_prerequisite_planning: Optional[bool] = None,
        max_prerequisite_hops: Optional[int] = None,
        enable_stage1_preretrieval: Optional[bool] = None,
        max_repair_turns: Optional[int] = None,
        enable_bidirectional_elaboration: Optional[bool] = None,
        max_elaboration_repairs: Optional[int] = None,
        allow_model_estimated_scalars: Optional[bool] = None,
        precomputed_coercion_paths: Optional[Dict[Tuple[str, str, bool], List[Tuple[str, ...]]]] = None,
        precomputed_bm25: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.morphisms: List[Any] = list(morphisms)
        if lattice is not None and hasattr(lattice, "validate_acyclic"):
            cycles = lattice.validate_acyclic()
            if cycles:
                raise ValueError("; ".join(cycles))
        self.lattice = lattice
        self.unit_algebra = UnitAlgebra(units)
        self.has_llm = bool(has_llm)
        self.enable_stage1_preretrieval = (
            bool(settings.enable_stage1_preretrieval)
            if enable_stage1_preretrieval is None
            else bool(enable_stage1_preretrieval)
        )
        self.max_repair_turns = max(
            0,
            int(settings.max_repair_turns if max_repair_turns is None else max_repair_turns),
        )
        self.enable_bidirectional_elaboration = (
            bool(settings.enable_bidirectional_elaboration)
            if enable_bidirectional_elaboration is None
            else bool(enable_bidirectional_elaboration)
        )
        self.max_elaboration_repairs = max(
            0,
            int(settings.max_elaboration_repairs if max_elaboration_repairs is None else max_elaboration_repairs),
        )
        self.allow_model_estimated_scalars = allow_model_estimated_scalars
        self._universe_sig_index: Optional[UniverseSignatureIndex] = None
        self._elaborator: Optional[BidirectionalElaborator] = None
        self.generate_fn = generate_fn
        self.schema_bind_fn = schema_bind_fn
        self.sandbox_exec_fn = sandbox_exec_fn
        self.language_spec = language_spec
        self.language_backend = get_language_backend(language_spec) if language_spec is not None else None
        self.module_runtime_setups: Dict[str, Dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (module_runtime_setups or {}).items()
            if str(k).strip() and isinstance(v, dict)
        }
        self.module_imports: Dict[str, List[str]] = {
            str(k).strip().lower(): [str(imp).strip().lower() for imp in v if str(imp).strip()]
            for k, v in (module_imports or {}).items()
            if str(k).strip() and isinstance(v, (list, tuple))
        }
        self.core_modules: Set[str] = {
            str(m).strip().lower() for m in (core_modules or ()) if str(m).strip()
        }
        self._declared_module_aliases: Dict[str, List[str]] = {
            str(k).strip().lower(): [str(a).strip().lower() for a in v if str(a).strip()]
            for k, v in (module_aliases or {}).items()
            if str(k).strip() and isinstance(v, (list, tuple))
        }
        self.loaded_modules: List[str] = sorted(
            {
                str(get_attr(m, "module_name", None) or "").strip().lower()
                for m in self.morphisms
                if str(get_attr(m, "module_name", None) or "").strip()
            }
            | set(self.module_imports.keys())
        )
        loaded_set: Set[str] = set(self.loaded_modules)
        self._alias_to_module, self._module_to_aliases = self._build_alias_maps(loaded_set)
        self._morphism_prefix_to_module: Dict[str, str] = self._build_morphism_prefix_map(loaded_set)
        self._subcapability_to_modules: Dict[str, Set[str]] = self._build_subcapability_map(loaded_set)
        self._carrier_prototypes: Dict[str, ObjectSignature] = build_carrier_entry_prototypes(self.morphisms, lattice)
        self.missing_imported_modules: Dict[str, List[str]] = {}
        self.import_warnings: Tuple[str, ...] = ()
        imp_warns: List[str] = []
        for mod, imps in sorted(self.module_imports.items()):
            missing = [imp for imp in imps if imp not in loaded_set]
            if missing:
                self.missing_imported_modules[mod] = missing
                imp_warns.append(
                    f"Module '{mod}' declares import(s) {missing} not present in loaded modules."
                )
        self.import_warnings = tuple(imp_warns)

        self.coercion_graph = CoercionSubcategory.build(
            self.morphisms,
            lattice,
            precomputed_paths=precomputed_coercion_paths,
        )
        eff_prereq = (
            bool(settings.enable_prerequisite_planning)
            if enable_prerequisite_planning is None
            else bool(enable_prerequisite_planning)
        )
        self.prerequisite_graph = (
            PrerequisiteGraph.build(self.morphisms, lattice) if eff_prereq else None
        )
        self.retriever = MorphismRetriever(
            self.morphisms,
            embed_fn=embed_fn,
            rerank_fn=rerank_fn,
            rerank_batch_fn=rerank_batch_fn,
            precomputed_bm25=precomputed_bm25,
            module_hint_bonus=settings.retrieval_module_hint_bonus,
            lattice=lattice,
        )
        self.planner = CategoricalPlanner(
            self.coercion_graph,
            lattice,
            choice_scorer_fn=choice_scorer_fn,
            max_coercion_hops=max_coercion_hops,
            prerequisite_graph=self.prerequisite_graph,
            enable_prerequisite_planning=enable_prerequisite_planning,
            max_prerequisite_hops=max_prerequisite_hops,
            unit_algebra=self.unit_algebra,
            allow_model_estimated_scalars=allow_model_estimated_scalars,
            carrier_prototypes=self._carrier_prototypes,
            morphisms=self.morphisms,
        )

    def _build_morphism_prefix_map(self, loaded_set: Set[str]) -> Dict[str, str]:
        """Map unambiguous dotted morphism namespace prefixes (e.g. `prob_dist` from `prob_dist.binomial`) to their loaded module."""
        prefix_mods: Dict[str, Set[str]] = {}
        for m in self.morphisms:
            mid = str(get_attr(m, "morphism_id", None) or "").strip()
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mid or not mod or mod not in loaded_set or "." not in mid:
                continue
            prefix = mid.split(".", 1)[0].strip().lower()
            if prefix:
                prefix_mods.setdefault(prefix, set()).add(mod)
        return {p: next(iter(mods)) for p, mods in prefix_mods.items() if len(mods) == 1}

    def _build_subcapability_map(self, loaded_set: Set[str]) -> Dict[str, Set[str]]:
        """
        Infer module sub-namespaces dynamically from declared dependencies and template chains
        (e.g. `<mod>.<subattr>.<fn>` or `from <mod>.<subattr> import ...`) without hardcoded library lists.
        """
        sub_to_mods: Dict[str, Set[str]] = {}
        for m in self.morphisms:
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mod or mod not in loaded_set or mod in self.core_modules:
                continue
            mod_refs: Set[str] = {mod} | set(self._module_to_aliases.get(mod, ()))
            for raw_dep in (get_attr(m, "dependencies", ()) or ()):
                ds = str(raw_dep or "").strip()
                if not ds:
                    continue
                parts = ds.split()
                if parts[0] == "from" and len(parts) >= 2 and "." in parts[1]:
                    segs = [s.strip().lower() for s in parts[1].split(".") if s.strip()]
                    if len(segs) >= 2 and segs[0] in mod_refs and segs[1].isidentifier():
                        sub_to_mods.setdefault(segs[1], set()).add(mod)
                elif parts[0] == "import":
                    rest = ds[len("import") :].strip()
                    for item in rest.split(","):
                        seg_parts = item.strip().split()
                        if seg_parts and "." in seg_parts[0]:
                            segs = [s.strip().lower() for s in seg_parts[0].split(".") if s.strip()]
                            if len(segs) >= 2 and segs[0] in mod_refs and segs[1].isidentifier():
                                sub_to_mods.setdefault(segs[1], set()).add(mod)
                        if " as " in item.lower():
                            as_name = item.lower().split(" as ", 1)[-1].strip().split()[0]
                            if as_name.isidentifier():
                                mod_refs.add(as_name)
                elif " as " in ds.lower():
                    as_name = ds.lower().split(" as ", 1)[-1].strip().split()[0]
                    if as_name.isidentifier():
                        mod_refs.add(as_name)

            tmpl = str(get_attr(m, "code_template", None) or "")
            if "." in tmpl:
                cleaned = "".join(ch if (ch.isalnum() or ch in ("_", ".")) else " " for ch in tmpl)
                for tok in cleaned.split():
                    if tok.count(".") < 2:
                        continue
                    segs = tok.split(".")
                    if segs[0].lower() in mod_refs and segs[1].isidentifier():
                        sub_l = segs[1].lower()
                        if len(sub_l) >= 3:
                            sub_to_mods.setdefault(sub_l, set()).add(mod)
        return sub_to_mods

    def _build_alias_maps(self, loaded_set: Set[str]) -> Tuple[Dict[str, str], Dict[str, Set[str]]]:
        """Build bidirectional module alias maps from loaded modules, manifest aliases, and morphism dependencies."""
        alias_to_mod: Dict[str, str] = {}
        mod_to_aliases: Dict[str, Set[str]] = {}

        for mod in sorted(loaded_set):
            alias_to_mod[mod] = mod
            mod_to_aliases.setdefault(mod, set()).add(mod)

        for mod, aliases in self._declared_module_aliases.items():
            if mod not in loaded_set:
                continue
            for al in aliases:
                alias_to_mod.setdefault(al, mod)
                mod_to_aliases.setdefault(mod, set()).add(al)

        mod_dep_counts: Dict[str, Dict[str, int]] = {}
        for m in self.morphisms:
            mod = str(get_attr(m, "module_name", None) or "").strip().lower()
            if not mod or mod not in loaded_set:
                continue
            deps = get_attr(m, "dependencies", ()) or ()
            counts = mod_dep_counts.setdefault(mod, {})
            for root in _extract_dep_roots_plain(deps):
                counts[root] = counts.get(root, 0) + 1

        for mod, counts in mod_dep_counts.items():
            if mod in self.core_modules or not counts:
                continue
            foreign_only = {r: cnt for r, cnt in counts.items() if r not in loaded_set}
            if foreign_only:
                top_pkg = max(foreign_only, key=lambda r: (foreign_only[r], r))
                if counts.get(mod, 0) == 0 and foreign_only[top_pkg] >= max(1, sum(foreign_only.values()) // 2):
                    alias_to_mod.setdefault(top_pkg, mod)
                    mod_to_aliases.setdefault(mod, set()).add(top_pkg)

        return alias_to_mod, mod_to_aliases

    def _resolve_module_constraints(
        self, program: ProgramTerm
    ) -> Tuple[Optional[str], Optional[Set[str]], Dict[str, str], List[str]]:
        """
        Resolve explicit user-specified module constraints into per-term strict filters,
        global allowed module subsets, or an unavailable-module refusal.
        """
        raw_prompt_low = str(program.raw_prompt or "").lower()
        prompt_tokens = _tokenize_prompt_words(program.raw_prompt)
        strict_modules_by_term: Dict[str, str] = {}
        warn_list: List[str] = []

        def _is_grounded_module_mention(raw_name: str, resolved_mod: Optional[str]) -> bool:
            name_l = str(raw_name or "").strip().lower()
            if name_l in prompt_tokens:
                return True
            if "-" in name_l:
                hyph_var = name_l.replace("-", " ")
                if hyph_var in prompt_tokens or (hyph_var and " " in hyph_var and hyph_var in raw_prompt_low):
                    return True
            if resolved_mod is not None:
                under_var = name_l.replace("_", " ")
                if under_var in prompt_tokens or (under_var and " " in under_var and under_var in raw_prompt_low):
                    return True
                for al in self._module_to_aliases.get(resolved_mod, ()):
                    if al in prompt_tokens:
                        return True
                    if " " in al and al in raw_prompt_low:
                        return True
            return False

        if program.source_mode == "formal_syntax":
            for term in program.flatten_terms():
                if term.kind != "call" or not term.module_hint:
                    continue
                hint_l = term.module_hint.strip().lower()
                resolved = self._alias_to_module.get(hint_l)
                if resolved is None:
                    return (
                        f"Explicitly specified module '{hint_l}' is not loaded (loaded: {self.loaded_modules}).",
                        None,
                        {},
                        warn_list,
                    )
                strict_modules_by_term[term.id] = resolved
            return None, None, strict_modules_by_term, warn_list

        required_resolved: Set[str] = set()
        unresolved_reqs: List[Tuple[str, str]] = []
        for req in (program.required_modules or ()):
            req_l = str(req or "").strip().lower()
            if not req_l:
                continue
            resolved = self._alias_to_module.get(req_l)
            if resolved is None:
                resolved = self._morphism_prefix_to_module.get(req_l)
            if resolved is None and len(req_l) >= 4:
                pref_matches = [mod for mod in self.loaded_modules if mod.startswith(req_l)]
                if len(pref_matches) == 1:
                    resolved = pref_matches[0]
            if resolved is None and req_l in _CORE_SAFE_STDLIB_MODULES:
                for cm in self.core_modules:
                    if cm in self.loaded_modules:
                        resolved = cm
                        break
            if resolved is not None:
                required_resolved.add(resolved)
            else:
                unresolved_reqs.append((str(req), req_l))

        for req_raw, req_l in unresolved_reqs:
            sub_mods = self._subcapability_to_modules.get(req_l, set())
            if sub_mods:
                matched_parent: Optional[str] = None
                overlap_req = sorted(sub_mods & required_resolved)
                if overlap_req:
                    matched_parent = overlap_req[0]
                else:
                    prompt_matched = sorted(
                        m for m in sub_mods if _is_grounded_module_mention(m, m)
                    )
                    if prompt_matched:
                        matched_parent = prompt_matched[0]
                    elif len(sub_mods) == 1:
                        matched_parent = next(iter(sub_mods))
                if matched_parent is not None:
                    required_resolved.add(matched_parent)
                    warn_list.append(
                        f"Resolved module sub-capability '{req_raw}' under loaded module '{matched_parent}'."
                    )
                    continue

            if req_l not in self._morphism_prefix_to_module and not _is_grounded_module_mention(req_l, None):
                warn_list.append(f"Ignored ungrounded required_module '{req_raw}' absent from user prompt.")
                continue
            return (
                f"Explicitly requested module/library '{req_raw}' is not loaded (loaded: {self.loaded_modules}).",
                None,
                {},
                warn_list,
            )

        if required_resolved:
            allowed_modules = set(required_resolved) | set(self.core_modules)
            for mod in self.loaded_modules:
                if mod in allowed_modules:
                    continue
                aliases_for_mod = set(self._module_to_aliases.get(mod, ()))
                aliases_for_mod.add(mod)
                for al in aliases_for_mod:
                    if al in prompt_tokens or (len(al) >= 3 and " " in al and al in raw_prompt_low):
                        allowed_modules.add(mod)
                        break
            return None, allowed_modules, strict_modules_by_term, warn_list

        return None, None, strict_modules_by_term, warn_list

    @classmethod
    def from_modules(cls, modules: Iterable[Any], **kwargs: Any) -> "StrataPipeline":
        """Build a live pipeline directly from any collection of ModuleManifest / module JSON dicts."""
        type_parents: Dict[str, Set[str]] = {}
        state_parents: Dict[str, Set[str]] = {}
        top_types: List[str] = []
        type_variances: Dict[str, List[str]] = {}
        variadic_variances: Dict[str, str] = {}
        formats_map: Dict[str, Any] = {}
        units_map: Dict[str, Any] = {}
        all_morphisms: List[Any] = []
        setups: Dict[str, Dict[str, Any]] = {}
        imports_map: Dict[str, List[str]] = {}
        aliases_map: Dict[str, List[str]] = {}
        core_set: Set[str] = set()
        lang_spec: Any = kwargs.pop("language_spec", None)
        core_lang_spec: Any = None
        fallback_lang_spec: Any = None

        def _add_type_parent(child: str, parent: str, mod_l: str) -> None:
            child_l = str(child or "").strip().lower()
            parent_l = str(parent or "").strip().lower()
            if not child_l or not parent_l:
                return
            type_parents.setdefault(child_l, set()).add(parent_l)
            if "::" not in child_l and mod_l:
                type_parents.setdefault(f"{mod_l}::{child_l}", set()).add(parent_l)

        for raw_mod in modules:
            manifest = raw_mod if isinstance(raw_mod, ModuleManifest) else ModuleManifest(**raw_mod)
            mod = str(manifest.module or "").strip().lower()
            if mod:
                imports_map[mod] = [str(i).strip().lower() for i in (manifest.imports or ()) if str(i).strip()]
                aliases_map[mod] = [str(a).strip().lower() for a in (manifest.aliases or ()) if str(a).strip()]
                if manifest.is_core:
                    core_set.add(mod)
            if manifest.runtime_setup is not None and mod:
                setups[mod] = manifest.runtime_setup.model_dump()
            if manifest.language_spec is not None:
                for head, v_list in (manifest.language_spec.generic_variance_defaults or {}).items():
                    h_l = str(head or "").strip().lower()
                    if h_l and isinstance(v_list, (list, tuple)) and h_l not in type_variances:
                        type_variances[h_l] = [str(x).strip() for x in v_list]
                if manifest.is_core and core_lang_spec is None:
                    core_lang_spec = manifest.language_spec
                elif fallback_lang_spec is None and mod:
                    fallback_lang_spec = manifest.language_spec

            for fk, fobj in (manifest.formats or {}).items():
                formats_map[str(getattr(fobj, "format_id", None) or fk).strip().lower()] = fobj
            for uk, uobj in (manifest.units or {}).items():
                sym = str(getattr(uobj, "symbol", None) or uk).strip()
                if sym:
                    units_map[sym] = uobj

            for tt in (manifest.top_types or ()):
                tt_s = str(tt or "").strip().lower()
                if tt_s:
                    top_types.append(tt_s)

            raw_types = manifest.types or {}
            if isinstance(raw_types, dict):
                for tname, tinfo in raw_types.items():
                    t_l = str(tname or "").strip().lower()
                    if isinstance(tinfo, dict):
                        for par in (tinfo.get("parents") or ()):
                            _add_type_parent(str(tname), str(par), mod)
                        for k_p in ("parent", "parent_type"):
                            if tinfo.get(k_p):
                                _add_type_parent(str(tname), str(tinfo[k_p]), mod)
                        raw_var = tinfo.get("variance") if tinfo.get("variance") is not None else tinfo.get("variances")
                        if isinstance(raw_var, (list, tuple)) and t_l:
                            type_variances[t_l] = [str(x).strip() for x in raw_var]
                        raw_vv = tinfo.get("variadic_variance")
                        if raw_vv is not None and str(raw_vv).strip() and t_l:
                            variadic_variances[t_l] = str(raw_vv).strip()

            ts_block = manifest.typestates
            states_seq = list(getattr(ts_block, "states", []) or []) if ts_block is not None else []
            for st_item in states_seq:
                sname = st_item.get("name") if isinstance(st_item, dict) else getattr(st_item, "name", None)
                sparent = (
                    st_item.get("parent_state")
                    if isinstance(st_item, dict)
                    else getattr(st_item, "parent_state", None)
                )
                if sname and sparent:
                    sn = normalize_typestate(str(sname), mod)
                    sp_vals = sparent if isinstance(sparent, (list, tuple, set)) else (sparent,)
                    for sp_raw in sp_vals:
                        sp = normalize_typestate(str(sp_raw), mod)
                        if sn != "any" and sp != "any":
                            state_parents.setdefault(sn, set()).add(sp)

            for morph in (manifest.morphisms or ()):
                m_copy = morph.model_copy(deep=True) if hasattr(morph, "model_copy") else morph
                if mod and not getattr(m_copy, "module_name", None):
                    m_copy.module_name = mod
                all_morphisms.append(m_copy)

        if lang_spec is None:
            lang_spec = core_lang_spec or fallback_lang_spec

        lattice = CarrierLattice(
            type_parents=type_parents,
            state_parents=state_parents,
            top_types=top_types,
            type_variances=type_variances,
            variadic_variances=variadic_variances,
            formats=formats_map,
        )
        return cls(
            all_morphisms,
            lattice,
            module_runtime_setups=setups,
            module_imports=imports_map,
            module_aliases=aliases_map,
            core_modules=core_set,
            language_spec=lang_spec,
            units=units_map,
            **kwargs,
        )

    @classmethod
    def from_compiled_universe(cls, compiled: Any, **kwargs: Any) -> "StrataPipeline":
        """Build a live pipeline from a compiled CompiledUniverse snapshot."""
        morphisms = list(getattr(compiled, "morphisms", ()) or ())
        tp = getattr(compiled, "type_parents", None) or {}
        sp = getattr(compiled, "state_parents", None) or {}
        tt = getattr(compiled, "top_types", None) or ()
        tv = getattr(compiled, "type_variances", None) or {}
        vv = getattr(compiled, "variadic_variances", None) or {}
        fmts = getattr(compiled, "formats", None) or {}
        units_map = getattr(compiled, "units", None) or {}
        setups = dict(getattr(compiled, "module_runtime_setups", None) or {})
        imports_map = dict(getattr(compiled, "module_imports", None) or {})
        aliases_map = dict(getattr(compiled, "module_aliases", None) or {})
        core_set = set(getattr(compiled, "core_modules", None) or ())
        lang_spec = kwargs.pop("language_spec", getattr(compiled, "language_spec", None))
        pre_type_ancs = getattr(compiled, "precomputed_type_ancestors", None) or {}
        pre_state_ancs = getattr(compiled, "precomputed_state_ancestors", None) or {}
        pre_type_lubs = getattr(compiled, "precomputed_type_lubs", None) or {}
        pre_coercions = getattr(compiled, "precomputed_coercion_paths", None) or {}
        pre_bm25 = getattr(compiled, "precomputed_bm25", None)
        lattice = CarrierLattice(
            type_parents=tp,
            state_parents=sp,
            top_types=tt,
            type_variances=tv,
            variadic_variances=vv,
            formats=fmts,
            precomputed_type_ancestors=pre_type_ancs,
            precomputed_state_ancestors=pre_state_ancs,
            precomputed_type_lubs=pre_type_lubs,
        )
        return cls(
            morphisms,
            lattice,
            module_runtime_setups=setups,
            module_imports=imports_map,
            module_aliases=aliases_map,
            core_modules=core_set,
            language_spec=lang_spec,
            units=units_map,
            precomputed_coercion_paths=pre_coercions,
            precomputed_bm25=pre_bm25,
            **kwargs,
        )

    @classmethod
    def from_modules_dir(cls, modules_dir: Union[str, os.PathLike[str]], **kwargs: Any) -> "StrataPipeline":
        """Load all *.json manifests from a directory into a live hot-swappable pipeline."""
        root_dir = os.fspath(modules_dir)
        raw_modules: List[Dict[str, Any]] = []
        if os.path.isdir(root_dir):
            for fname in sorted(os.listdir(root_dir)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(root_dir, fname)
                if os.path.isfile(fpath):
                    with open(fpath, "r", encoding="utf-8") as fh:
                        raw_modules.append(json.load(fh))
        return cls.from_modules(raw_modules, **kwargs)

    def _ensure_elaborator(self) -> BidirectionalElaborator:
        if self._universe_sig_index is None:
            self._universe_sig_index = UniverseSignatureIndex.build(
                self.morphisms,
                self.loaded_modules,
                module_aliases=self._declared_module_aliases,
                carrier_prototypes=self._carrier_prototypes,
            )
        if self._elaborator is None:
            self._elaborator = BidirectionalElaborator(
                self._universe_sig_index,
                self.coercion_graph,
                self.lattice,
                unit_algebra=self.unit_algebra,
                retriever=self.retriever,
                hole_solver_fn=self._solve_typed_hole,
            )
        return self._elaborator

    def _solve_typed_hole(
        self,
        *,
        intent: str,
        inputs: Sequence[str] = (),
        output_var: Optional[str] = None,
        initial_env: Optional[Dict[str, ObjectSignature]] = None,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Delegate a `strata_hole(...)` inside Mode B directly to Judgment 1 synthesis."""
        out_sym = str(output_var or "_hole_out").strip() or "_hole_out"
        in_syms = [str(x).strip() for x in inputs if str(x).strip()]
        init_ctx = {
            k: (v.carrier if isinstance(v, ObjectSignature) else str(v))
            for k, v in (initial_env or {}).items()
        }
        term = IntentTerm(
            id="h1",
            kind="call",
            intent=str(intent or "").strip(),
            inputs=in_syms,
            outputs=[out_sym],
            params={},
        )
        prog = ProgramTerm(
            source_mode="slm_compiled",
            raw_prompt=str(intent or ""),
            terms=[term],
            assets={},
            required_modules=[],
            deliverable=out_sym,
            initial_context=init_ctx,
        )
        env_cars = tuple(
            v.carrier for v in (initial_env or {}).values() if isinstance(v, ObjectSignature) and v.carrier
        )
        unit_cars = (
            self.prerequisite_graph.unit_carrier_heads
            if self.prerequisite_graph is not None
            else ()
        )
        ret_res = self.retriever.retrieve_program_with_diagnostics(
            prog,
            top_k=8,
            allowed_modules=allowed_modules,
            initial_env_carriers=env_cars,
            unit_prereq_carriers=unit_cars,
        )
        cands_by_term = dict(ret_res.candidates_by_term)
        h0_map = dict(ret_res.h0_thresholds)
        if self.retriever.embed_fn is None and (ret_res.missing_terms or not cands_by_term.get("h1")):
            sugg = self.retriever.suggest_for_symbol(
                str(intent or ""), top_k=8, allowed_modules=allowed_modules
            )
            if sugg:
                cands_by_term["h1"] = [
                    CandidateMatch(
                        morphism=m,
                        morphism_id=str(get_attr(m, "morphism_id", None) or ""),
                        module=str(get_attr(m, "module_name", None) or ""),
                        score=max(0.50, 0.90 - 0.03 * i),
                        dense_score=max(0.50, 0.90 - 0.03 * i),
                        bm25_score=max(0.10, 1.0 - 0.05 * i),
                        match_mode="bm25",
                        rerank_score=max(0.50, 0.90 - 0.03 * i),
                    )
                    for i, m in enumerate(sugg)
                ]
                h0_map["h1"] = 0.0
                ret_res = None  # resolved via lexical BM25 fallback
        if ret_res is not None:
            if ret_res.ood_terms:
                return {
                    "ok": False,
                    "refusal_kind": "OUT_OF_UNIVERSE",
                    "error": "; ".join(ret_res.ood_terms.values()),
                }
            if ret_res.missing_terms:
                return {
                    "ok": False,
                    "refusal_kind": "NO_MATCHING_OPERATION",
                    "error": ", ".join(ret_res.missing_terms),
                }
        deriv_res = self.planner.derive(
            prog,
            cands_by_term,
            allowed_modules=allowed_modules,
            h0_thresholds=h0_map,
            initial_env=initial_env or None,
        )
        if not deriv_res.ok or deriv_res.chosen_derivation is None:
            return {
                "ok": False,
                "refusal_kind": deriv_res.refusal_kind or "UNCOMPOSABLE_TYPES",
                "error": deriv_res.reason,
            }
        l_res = lower_and_emit(
            deriv_res.chosen_derivation,
            prog,
            language_backend=self.language_backend,
            unit_algebra=self.unit_algebra,
            lattice=self.lattice,
            allow_model_estimated_scalars=self.allow_model_estimated_scalars,
        )
        if not l_res.ok:
            return {
                "ok": False,
                "refusal_kind": l_res.refusal_kind or "ELABORATION_ERROR",
                "error": l_res.error,
            }
        cod_sig = (
            deriv_res.chosen_derivation.steps[-1].codomain_sig
            if deriv_res.chosen_derivation.steps
            else None
        )
        return {
            "ok": True,
            "code": l_res.code,
            "codomain_sig": cod_sig,
        }

    def _run_bidirectional_elaboration(
        self,
        prompt: str,
        *,
        execute: bool,
        normalized_env: Dict[str, ObjectSignature],
        init_ctx: Dict[str, str],
        function_name: Optional[str],
        function_params: Iterable[str],
        function_defaults: Optional[Dict[str, Any]],
        target_var: Optional[str],
        expected_return_arity: Optional[int],
        expected_return_carriers: Sequence[str],
        is_function_body: bool,
        warnings_acc: List[str],
        allow_program_term_passthrough: bool = False,
        candidate_verifier: Optional[Callable[[str], bool]] = None,
    ) -> Optional[PipelineRunResult]:
        """
        Execute Judgment 2 (`lambda_STRATA` bidirectional typed elaboration):
        present retrieved Universe API Card -> SLM candidate -> AST verification, coercion
        elaboration, typed hole splicing, and counterexample-guided repair loop.
        """
        assert self.generate_fn is not None
        elaborator = self._ensure_elaborator()
        assert self._universe_sig_index is not None

        prompt_toks = _tokenize_prompt_words(prompt)
        inferred_mods: Set[str] = {
            str(sig.module or "").strip().lower()
            for sig in normalized_env.values()
            if isinstance(sig, ObjectSignature) and str(sig.module or "").strip()
        }
        for tok in prompt_toks:
            mapped_mod = self._alias_to_module.get(tok)
            if mapped_mod:
                inferred_mods.add(mapped_mod)
        non_core_inferred = inferred_mods - set(self.core_modules)
        scoped_modules: Optional[Set[str]] = (
            (non_core_inferred | set(self.core_modules)) if non_core_inferred else None
        )

        card_morphs = self.retriever.pre_retrieve_morphisms(
            prompt, top_m=12, allowed_modules=scoped_modules
        )
        extra_morphs: List[Any] = []
        fn_params_list = [str(p).strip() for p in function_params if str(p).strip()]
        fn_defs_map = dict(function_defaults or {})
        ctx_items = [f"{k}: {v}" for k, v in sorted(init_ctx.items())]

        goal_lines: List[str] = []
        if function_name:
            sig_parts: List[str] = []
            for fp in fn_params_list:
                if fp in fn_defs_map:
                    sig_parts.append(f"{fp}={fn_defs_map[fp]!r}")
                else:
                    sig_parts.append(fp)
            goal_lines.append(f"Goal function signature: def {function_name}({', '.join(sig_parts)}):")
            if expected_return_carriers:
                ret_desc = (
                    f"tuple of ({', '.join(expected_return_carriers)})"
                    if len(expected_return_carriers) >= 2
                    else str(expected_return_carriers[0])
                )
                goal_lines.append(
                    f"Expected return contract: {ret_desc} (do NOT add unimported carrier names as inline annotations on the def header)."
                )
            elif expected_return_arity and expected_return_arity <= -2:
                goal_lines.append(
                    f"Expected return contract: tuple of >= {abs(expected_return_arity)} items (do NOT add unimported type annotations to the def header)."
                )
            elif expected_return_arity and expected_return_arity >= 2:
                goal_lines.append(
                    f"Expected return contract: {expected_return_arity}-tuple (do NOT add unimported type annotations to the def header)."
                )
        if target_var and not is_function_body:
            goal_lines.append(f"Goal target variable: assign final result to `{target_var}`.")
        if ctx_items:
            goal_lines.append(f"Pre-bound variables in scope (read-before-write; do NOT re-initialize with example data): {', '.join(ctx_items)}")

        repair_feedback: Optional[str] = None
        last_elab = None
        last_code = ""
        loaded_str = ", ".join(self.loaded_modules)
        max_attempts = max(1, self.max_elaboration_repairs + 1)

        for attempt_idx in range(max_attempts):
            merged_card_morphs = list(card_morphs) + list(extra_morphs)
            api_card = self._universe_sig_index.format_api_card(merged_card_morphs[:14])
            sys_prompt = (
                "You synthesize verified executable code inside STRATA's closed module universe.\n"
                f"Loaded modules: {loaded_str}\n"
                + ("\n".join(goal_lines) + "\n" if goal_lines else "")
                + (f"\nUniverse API Specification Card (prefer these exact verified signatures):\n{api_card}\n" if api_card else "")
                + "\nRules:\n"
                + "1. Emit ONLY a single ```python ... ``` code block containing valid, complete executable Python.\n"
                + "2. Import ONLY loaded modules or core language utilities; NEVER invent non-existent APIs.\n"
                + "3. Operate directly on every pre-bound variable and function parameter without overwriting them with example values; avoid chaining void/None commands into value arguments.\n"
                + "4. If exact API usage is unknown, call `var = strata_hole(\"short intent\", input_var)` so STRATA resolves it formally."
            )
            user_msg = str(prompt or "").strip()
            if repair_feedback:
                user_msg = (
                    f"{user_msg}\n\n"
                    f"[Formal Bidirectional Verification Diagnostic — fix ALL reported issues]\n"
                    f"{repair_feedback}"
                )

            try:
                raw_out = self.generate_fn(user_msg, None, sys_prompt)
            except Exception as gen_exc:
                return PipelineRunResult(
                    ok=False,
                    stage_failed="elaboration",
                    refusal_kind="SLM_COMPILE_ERROR",
                    error=f"SLM generation failed: {gen_exc}",
                    warnings=tuple(dict.fromkeys(warnings_acc)),
                )

            if allow_program_term_passthrough and attempt_idx == 0:
                stripped_out = extract_python_code_block(raw_out).strip()
                if stripped_out.startswith("{"):
                    try:
                        parsed_pt = json.loads(stripped_out)
                        if isinstance(parsed_pt, dict) and isinstance(parsed_pt.get("terms"), list):
                            return None
                    except Exception:
                        pass

            elab = elaborator.elaborate_and_verify(
                raw_out,
                initial_env=normalized_env,
                function_name=function_name,
                function_params=fn_params_list,
                function_defaults=fn_defs_map,
                target_var=target_var,
                expected_return_arity=expected_return_arity,
                expected_return_carriers=expected_return_carriers,
                is_function_body=is_function_body,
            )
            if elab.ok:
                compile_err: Optional[str] = None
                try:
                    compile(elab.code, "<strata_elaborated>", "exec")
                except SyntaxError as c_se:
                    compile_err = f"Compiled code syntax error at line {c_se.lineno}: {c_se.msg}"
                if compile_err is None and candidate_verifier is not None:
                    try:
                        if not bool(candidate_verifier(elab.code)):
                            compile_err = "Candidate failed verifier check."
                    except Exception as cv_exc:
                        compile_err = f"Candidate verifier raised error: {cv_exc}"
                if compile_err is not None:
                    elab = BidirectionalElaborationResult(
                        ok=False,
                        code="",
                        refusal_kind="SYNTAX_ERROR" if "syntax error" in compile_err.lower() else "VERIFIER_FAILED",
                        diagnostics=[compile_err],
                        holes_filled=elab.holes_filled,
                        coercions_inserted=elab.coercions_inserted,
                        imports_elaborated=elab.imports_elaborated,
                    )
            last_elab = elab
            if elab.ok:
                last_code = elab.code
                break

            for sm in elab.suggested_morphisms:
                if sm not in extra_morphs:
                    extra_morphs.append(sm)
            sugg_block = self._universe_sig_index.format_api_card(elab.suggested_morphisms[:6])
            repair_feedback = "\n".join(f"- {d}" for d in elab.diagnostics[:6])
            if sugg_block:
                repair_feedback += f"\nValid universe alternatives:\n{sugg_block}"
            if elab.refusal_kind == "SECURITY_VIOLATION":
                break

        warnings_tup = tuple(dict.fromkeys(warnings_acc))
        if last_elab is None or not last_elab.ok:
            r_kind = (last_elab.refusal_kind if last_elab else None) or "ELABORATION_ERROR"
            err_msg = "; ".join(last_elab.diagnostics) if (last_elab and last_elab.diagnostics) else "Elaboration failed."
            return PipelineRunResult(
                ok=False,
                stage_failed="elaboration",
                refusal_kind=r_kind,
                error=err_msg,
                warnings=warnings_tup,
            )

        sb_res: Optional[Dict[str, Any]] = None
        if execute and self.sandbox_exec_fn is not None:
            sb_res = self.sandbox_exec_fn(last_code, runtime_setups=[], input_assets=[], egress_paths=[])
            if not isinstance(sb_res, dict) or not sb_res.get("success", False):
                err_msg = (
                    str(sb_res.get("error") or sb_res.get("stderr") or "Sandbox execution failed")
                    if isinstance(sb_res, dict)
                    else "Sandbox execution returned invalid payload"
                )
                return PipelineRunResult(
                    ok=False,
                    stage_failed="sandbox",
                    refusal_kind="SANDBOX_ERROR",
                    error=err_msg,
                    warnings=warnings_tup,
                    code=last_code,
                    coercion_count=last_elab.coercions_inserted,
                    sandbox_result=sb_res if isinstance(sb_res, dict) else None,
                )

        return PipelineRunResult(
            ok=True,
            warnings=warnings_tup,
            code=last_code,
            coercion_count=last_elab.coercions_inserted,
            sandbox_result=sb_res,
        )

    def run(
        self,
        prompt: str,
        *,
        execute: bool = False,
        top_k: int = 8,
        initial_env: Optional[Dict[str, Union[ObjectSignature, str]]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        return_vars: Iterable[str] = (),
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        synthesis_mode: str = "auto",
        candidate_verifier: Optional[Callable[[str], bool]] = None,
    ) -> PipelineRunResult:
        if self.language_spec is None:
            return self._execute_run(
                prompt,
                execute=execute,
                top_k=top_k,
                initial_env=initial_env,
                function_name=function_name,
                function_params=function_params,
                function_defaults=function_defaults,
                target_var=target_var,
                return_vars=return_vars,
                expected_return_arity=expected_return_arity,
                expected_return_carriers=expected_return_carriers,
                is_function_body=is_function_body,
                synthesis_mode=synthesis_mode,
                candidate_verifier=candidate_verifier,
            )
        prev_spec = get_active_language_spec()
        set_active_language_spec(self.language_spec)
        try:
            return self._execute_run(
                prompt,
                execute=execute,
                top_k=top_k,
                initial_env=initial_env,
                function_name=function_name,
                function_params=function_params,
                function_defaults=function_defaults,
                target_var=target_var,
                return_vars=return_vars,
                expected_return_arity=expected_return_arity,
                expected_return_carriers=expected_return_carriers,
                is_function_body=is_function_body,
                synthesis_mode=synthesis_mode,
                candidate_verifier=candidate_verifier,
            )
        finally:
            set_active_language_spec(prev_spec)

    def _execute_run(
        self,
        prompt: str,
        *,
        execute: bool = False,
        top_k: int = 8,
        initial_env: Optional[Dict[str, Union[ObjectSignature, str]]] = None,
        function_name: Optional[str] = None,
        function_params: Iterable[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        return_vars: Iterable[str] = (),
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        synthesis_mode: str = "auto",
        candidate_verifier: Optional[Callable[[str], bool]] = None,
    ) -> PipelineRunResult:
        active_backend = self.language_backend

        normalized_env: Dict[str, ObjectSignature] = {}
        init_ctx: Dict[str, str] = {}
        for k, val in (initial_env or {}).items():
            k_s = str(k).strip()
            if not k_s:
                continue
            if isinstance(val, ObjectSignature):
                normalized_env[k_s] = val
                init_ctx[k_s] = val.carrier
            else:
                c_s = str(val or "any").strip() or "any"
                c_head = parse_carrier(c_s).head
                proto = self._carrier_prototypes.get(c_head)
                if proto is not None:
                    normalized_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        typestate=proto.typestate,
                        module=proto.module,
                        rank=proto.rank,
                        dtype=proto.dtype,
                        rank_polymorphic=proto.rank_polymorphic,
                    )
                else:
                    normalized_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        rank_polymorphic=True,
                        is_type_var=(c_s.lower() == "any"),
                    )
                init_ctx[k_s] = c_s

        fn_defs_map = dict(function_defaults or {})
        for raw_fp in (function_params or ()):
            fp_s = str(raw_fp or "").strip()
            if not fp_s or fp_s in normalized_env:
                continue
            if fp_s in fn_defs_map and fn_defs_map[fp_s] is not None:
                dv = fn_defs_map[fp_s]
                def_c = (
                    "bool" if isinstance(dv, bool)
                    else ("int" if isinstance(dv, int)
                    else ("float" if isinstance(dv, float)
                    else ("str" if isinstance(dv, str)
                    else ("list" if isinstance(dv, list)
                    else ("tuple" if isinstance(dv, tuple)
                    else ("dict" if isinstance(dv, dict) else "any"))))))
                )
                normalized_env[fp_s] = ObjectSignature(
                    carrier=def_c,
                    rank_polymorphic=(def_c == "any"),
                    is_type_var=(def_c == "any"),
                )
                init_ctx[fp_s] = def_c
            else:
                normalized_env[fp_s] = ObjectSignature(carrier="any", rank_polymorphic=True, is_type_var=True)
                init_ctx[fp_s] = "any"

        # Layer 0: Dispatch Judgment 2 (Bidirectional Typed Elaboration) for general-purpose open-context/function synthesis,
        # preserving Judgment 1 (Categorical Intent-DAG Synthesis) for closed-world NL, blind protocols, and tool schemas.
        non_core_count = sum(
            1
            for m in self.morphisms
            if str(get_attr(m, "module_name", None) or "").strip().lower() not in self.core_modules
        )
        warnings_acc: List[str] = list(self.import_warnings)
        s_mode_l = str(synthesis_mode or "auto").strip().lower()
        want_elaboration = (
            s_mode_l == "elaboration"
            or (
                s_mode_l == "auto"
                and self.enable_bidirectional_elaboration
                and non_core_count > 20
                and not return_vars
                and (bool(normalized_env) or bool(function_name) or bool(target_var))
                and not parse_formal_term(prompt).ok
            )
        )
        if want_elaboration and self.has_llm and self.generate_fn is not None:
            elab_res = self._run_bidirectional_elaboration(
                prompt,
                execute=execute,
                normalized_env=normalized_env,
                init_ctx=init_ctx,
                function_name=function_name,
                function_params=function_params,
                function_defaults=function_defaults,
                target_var=target_var,
                expected_return_arity=expected_return_arity,
                expected_return_carriers=expected_return_carriers,
                is_function_body=is_function_body,
                warnings_acc=warnings_acc,
                allow_program_term_passthrough=(s_mode_l == "auto"),
                candidate_verifier=candidate_verifier,
            )
            if elab_res is not None:
                return elab_res

        use_preretrieval = (
            self.enable_stage1_preretrieval
            or (0 < non_core_count <= 20)
            or bool(normalized_env)
            or bool(function_name)
            or bool(target_var)
        )
        pre_sigs: List[str] = []
        if use_preretrieval and self.has_llm and self.retriever.embed_fn is not None:
            top_m_pre = 10 if non_core_count > 20 else min(10, max(4, non_core_count))
            pre_sigs = self.retriever.pre_retrieve_context(prompt, top_m=top_m_pre)

        eff_max_repair = self.max_repair_turns if self.has_llm else 0
        repair_feedback: Optional[str] = None
        under_spec_repairs = 0

        env_carriers_for_ret = tuple(
            sig.carrier for sig in normalized_env.values() if getattr(sig, "carrier", None)
        )
        unit_carriers_for_ret = (
            self.prerequisite_graph.unit_carrier_heads
            if self.prerequisite_graph is not None
            else ()
        )

        program = None
        deriv_res = None
        chosen = None
        lower_res = None
        coercion_count = 0

        for attempt in range(eff_max_repair + 1):
            fe_res = compile_prompt_to_term(
                prompt,
                has_llm=self.has_llm,
                generate_fn=self.generate_fn,
                loaded_modules=self.loaded_modules,
                candidate_signatures=pre_sigs,
                initial_context=init_ctx,
                function_name=function_name,
                function_params=function_params,
                function_defaults=function_defaults,
                target_var=target_var,
                return_vars=return_vars,
                repair_feedback=repair_feedback,
            )
            warnings_acc.extend(fe_res.warnings)
            warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if not fe_res.ok or fe_res.term is None:
                fe_err = str(fe_res.error or "")
                if (
                    self.has_llm
                    and attempt < eff_max_repair
                    and ("requires non-empty" in fe_err or "empty intent" in fe_err)
                ):
                    repair_feedback = (
                        f"Structural DAG validation failed: {fe_err}. "
                        "If using kind='loop' or kind='branch', populate non-empty 'condition' and 'body' child terms; "
                        "otherwise decompose using kind='call' steps."
                    )
                    continue
                return PipelineRunResult(
                    ok=False,
                    stage_failed="frontend",
                    refusal_kind="SLM_COMPILE_ERROR" if self.has_llm else "FORMAL_SYNTAX_ERROR",
                    error=fe_res.error,
                    warnings=warnings_tup,
                )

            program = fe_res.term
            is_slm_mode = self.has_llm and program.source_mode == "slm_compiled"
            can_retry = is_slm_mode and attempt < eff_max_repair

            # Layer 0.5: Explicit Module Specification Constraints (never retry unavailable domain)
            unavail_err, allowed_modules, strict_modules_by_term, mod_warnings = self._resolve_module_constraints(program)
            if mod_warnings:
                warnings_acc.extend(mod_warnings)
                warnings_tup = tuple(dict.fromkeys(warnings_acc))
            if unavail_err:
                return PipelineRunResult(
                    ok=False,
                    stage_failed="domain_constraint",
                    refusal_kind="UNAVAILABLE_DOMAIN",
                    error=unavail_err,
                    warnings=warnings_tup,
                    program=program,
                )

            # Layer 1: Calibrated Hybrid Per-Subgoal Morphism Retrieval with H_0 OOD Gate
            ret_res = self.retriever.retrieve_program_with_diagnostics(
                program,
                top_k=top_k,
                allowed_modules=allowed_modules,
                strict_modules_by_term=strict_modules_by_term,
                initial_env_carriers=env_carriers_for_ret,
                unit_prereq_carriers=unit_carriers_for_ret,
            )
            if ret_res.ood_terms:
                partial_match = any(bool(cs) for cs in ret_res.candidates_by_term.values())
                if can_retry and partial_match:
                    matched_hint = _format_repair_candidate_hints(ret_res.candidates_by_term, pre_sigs)
                    repair_feedback = (
                        "Out-of-universe filler/unmatched step(s) rejected by H_0 gate: "
                        + ", ".join(ret_res.ood_terms.values())
                        + "\nDrop non-operation meta/output steps or re-phrase to loaded operations:\n"
                        + matched_hint
                    )
                    continue
                return PipelineRunResult(
                    ok=False,
                    stage_failed="retrieval",
                    refusal_kind="OUT_OF_UNIVERSE",
                    error=f"Out-of-universe operation(s) rejected under H_0 calibration: {', '.join(ret_res.ood_terms.values())}",
                    warnings=warnings_tup,
                    program=program,
                )
            if ret_res.missing_terms:
                if can_retry:
                    repair_feedback = (
                        "No loaded operation matched term(s): "
                        + ", ".join(ret_res.missing_terms)
                        + ("\nAvailable operations:\n" + "\n".join(pre_sigs[:10]) if pre_sigs else "")
                    )
                    continue
                return PipelineRunResult(
                    ok=False,
                    stage_failed="retrieval",
                    refusal_kind="NO_MATCHING_OPERATION",
                    error=f"No matching morphisms retrieved for term(s): {', '.join(ret_res.missing_terms)}",
                    warnings=warnings_tup,
                    program=program,
                )
            cands_by_term = ret_res.candidates_by_term

            # Layer 1.5: Stage 2 Closed-Loop Schema-Grounded GBNF Binding
            if program.source_mode == "slm_compiled" and self.schema_bind_fn is not None:
                bind_kwargs: Dict[str, Any] = {"unit_algebra": self.unit_algebra}
                try:
                    sig_params = inspect.signature(self.schema_bind_fn).parameters
                    if "allow_estimated_scalars" in sig_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                    ):
                        bind_kwargs["allow_estimated_scalars"] = self.allow_model_estimated_scalars
                except (TypeError, ValueError):
                    pass
                bind_res = self.schema_bind_fn(
                    program,
                    cands_by_term,
                    **bind_kwargs,
                )
                if bind_res is not None:
                    if getattr(bind_res, "program", None) is not None:
                        program = bind_res.program
                    b_warns = list(getattr(bind_res, "warnings", ()) or ())
                    if b_warns:
                        warnings_acc.extend(b_warns)
                        warnings_tup = tuple(dict.fromkeys(warnings_acc))

            # Layer 2: Categorical Derivation Planning with Coherent Coercions & Control Flow
            deriv_res = self.planner.derive(
                program,
                cands_by_term,
                allowed_modules=allowed_modules,
                h0_thresholds=ret_res.h0_thresholds,
                initial_env=normalized_env or None,
            )

            def _try_cegis_candidates() -> Optional[Tuple[Any, Any]]:
                if candidate_verifier is None or not deriv_res.candidates:
                    return None
                for cand_d in list(deriv_res.candidates)[:5]:
                    l_res = lower_and_emit(
                        cand_d,
                        program,
                        language_backend=active_backend,
                        unit_algebra=self.unit_algebra,
                        lattice=self.lattice,
                        allow_model_estimated_scalars=self.allow_model_estimated_scalars,
                    )
                    if l_res.ok and candidate_verifier(l_res.code):
                        return cand_d, l_res
                return None

            chosen = deriv_res.chosen_derivation
            lower_res = None
            if candidate_verifier is not None and (deriv_res.refusal_kind == "AMBIGUITY" or not deriv_res.ok):
                cegis_hit = _try_cegis_candidates()
                if cegis_hit is not None:
                    chosen, lower_res = cegis_hit

            if lower_res is None and (not deriv_res.ok or chosen is None):
                rkind = deriv_res.refusal_kind
                should_retry_plan = False
                if can_retry:
                    if rkind in ("UNCOMPOSABLE_TYPES", "FORMAT_MISMATCH", "UNBOUND_PORT"):
                        should_retry_plan = True
                    elif (
                        rkind == "UNDER_SPECIFIED"
                        and under_spec_repairs < 1
                        and _should_repair_under_specified(
                            deriv_res.reason,
                            cands_by_term,
                            prompt,
                            self.allow_model_estimated_scalars,
                        )
                    ):
                        under_spec_repairs += 1
                        should_retry_plan = True
                if should_retry_plan:
                    sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                    extra_rule = (
                        " If a parameter requires arithmetic from prompt numbers, compute it via kind='expr'."
                        if rkind == "UNDER_SPECIFIED"
                        else " Ensure term input/output types and dataflow wiring match the candidate signatures."
                    )
                    repair_feedback = (
                        f"Static planner failed with {rkind}: {deriv_res.reason}.{extra_rule}\n"
                        f"Candidate signatures:\n{sig_hints}"
                    )
                    continue
                return PipelineRunResult(
                    ok=False,
                    stage_failed="planning",
                    refusal_kind=deriv_res.refusal_kind,
                    error=deriv_res.reason,
                    warnings=warnings_tup,
                    program=program,
                    derivation_candidates=deriv_res.candidates,
                )

            assert chosen is not None
            coercion_count = _count_coercions(chosen.steps)

            # Layer 3: Algebraic Derivation Lowering & LanguageBackend Emission
            if lower_res is None:
                lower_res = lower_and_emit(
                    chosen,
                    program,
                    language_backend=active_backend,
                    unit_algebra=self.unit_algebra,
                    lattice=self.lattice,
                    allow_model_estimated_scalars=self.allow_model_estimated_scalars,
                )
                if lower_res.ok and candidate_verifier is not None and not candidate_verifier(lower_res.code):
                    cegis_hit = _try_cegis_candidates()
                    if cegis_hit is not None:
                        chosen, lower_res = cegis_hit
                        coercion_count = _count_coercions(chosen.steps)
            if not lower_res.ok:
                if can_retry and lower_res.refusal_kind not in ("MISSING_EXTERNAL_ASSET", "UNDER_SPECIFIED"):
                    sig_hints = _format_repair_candidate_hints(cands_by_term, pre_sigs)
                    repair_feedback = (
                        f"Derivation lowering failed with {lower_res.refusal_kind}: {lower_res.error}\n"
                        f"Candidate signatures:\n{sig_hints}"
                    )
                    continue
                return PipelineRunResult(
                    ok=False,
                    stage_failed="binding",
                    refusal_kind=lower_res.refusal_kind,
                    error=lower_res.error,
                    warnings=warnings_tup,
                    program=program,
                    derivation=chosen,
                    derivation_candidates=deriv_res.candidates,
                    coercion_count=coercion_count,
                )

            break

        # Layer 4/5: Declarative Runtime Setups, Explicit Input Assets & Optional Execution
        used_mods: List[str] = []
        used_setups: List[Dict[str, Any]] = []
        leaf_steps = list(_iter_leaf_steps(chosen.steps))
        for step in leaf_steps:
            s_mod = str(get_attr(step.morphism, "module_name", None) or "").strip().lower()
            if s_mod and s_mod not in used_mods and s_mod in self.module_runtime_setups:
                used_mods.append(s_mod)
                used_setups.append(self.module_runtime_setups[s_mod])

        input_assets = list(lower_res.input_assets)
        egress_paths = list(lower_res.egress_paths)
        if not input_assets and not egress_paths:
            input_assets = [
                str(val) for val in program.grounded_assets().values() if val is not None and str(val).strip()
            ]
        sb_res: Optional[Dict[str, Any]] = None
        if execute and self.sandbox_exec_fn is not None:
            sb_res = self.sandbox_exec_fn(
                lower_res.code,
                runtime_setups=list(used_setups),
                input_assets=input_assets,
                egress_paths=egress_paths,
            )
            if not isinstance(sb_res, dict) or not sb_res.get("success", False):
                err_msg = (
                    str(sb_res.get("error") or sb_res.get("stderr") or "Sandbox execution failed")
                    if isinstance(sb_res, dict)
                    else "Sandbox execution returned invalid payload"
                )
                return PipelineRunResult(
                    ok=False,
                    stage_failed="sandbox",
                    refusal_kind="SANDBOX_ERROR",
                    error=err_msg,
                    warnings=warnings_tup,
                    program=program,
                    derivation=chosen,
                    derivation_candidates=deriv_res.candidates,
                    lowered_steps=lower_res.steps,
                    code=lower_res.code,
                    coercion_count=coercion_count,
                    runtime_setups=tuple(used_setups),
                    sandbox_result=sb_res if isinstance(sb_res, dict) else None,
                )

            if program.deliverable:
                sb_scope = sb_res.get("results") or {}
                planned_vars = {s.output_var for s in leaf_steps if s.output_var}
                if program.deliverable in planned_vars and program.deliverable in sb_scope and sb_scope[program.deliverable] is None:
                    return PipelineRunResult(
                        ok=False,
                        stage_failed="sandbox",
                        refusal_kind="DELIVERABLE_NONE",
                        error=f"Deliverable '{program.deliverable}' evaluated to None in sandbox execution.",
                        warnings=warnings_tup,
                        program=program,
                        derivation=chosen,
                        derivation_candidates=deriv_res.candidates,
                        lowered_steps=lower_res.steps,
                        code=lower_res.code,
                        coercion_count=coercion_count,
                        runtime_setups=tuple(used_setups),
                        sandbox_result=sb_res,
                    )

        return PipelineRunResult(
            ok=True,
            warnings=warnings_tup,
            program=program,
            derivation=chosen,
            derivation_candidates=deriv_res.candidates,
            lowered_steps=lower_res.steps,
            code=lower_res.code,
            coercion_count=coercion_count,
            runtime_setups=tuple(used_setups),
            sandbox_result=sb_res,
        )


__all__ = ["PipelineRunResult", "StrataPipeline"]
