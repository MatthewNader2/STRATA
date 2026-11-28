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
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from .categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
    from .coercion_graph import CarrierLattice, CoercionSubcategory, PrerequisiteGraph
    from .config import settings
    from .derivation_lowerer import LoweredStep, lower_and_emit
    from .frontends import compile_prompt_to_term
    from .intent_ir import ProgramTerm
    from .language_backend import get_active_language_spec, get_language_backend, set_active_language_spec
    from .morphism_retriever import MorphismRetriever
    from .schema import ModuleManifest, get_attr, normalize_typestate
    from .type_system import UnitAlgebra
except (ImportError, ValueError):
    from categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
    from coercion_graph import CarrierLattice, CoercionSubcategory, PrerequisiteGraph
    from config import settings
    from derivation_lowerer import LoweredStep, lower_and_emit
    from frontends import compile_prompt_to_term
    from intent_ir import ProgramTerm
    from language_backend import get_active_language_spec, get_language_backend, set_active_language_spec
    from morphism_retriever import MorphismRetriever
    from schema import ModuleManifest, get_attr, normalize_typestate
    from type_system import UnitAlgebra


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


def _split_alnum_words(text: str) -> List[str]:
    """Split `text` into lowercased contiguous alphanumeric tokens without regex."""
    words: List[str] = []
    cur: List[str] = []
    for ch in str(text or "").lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur.clear()
    if cur:
        words.append("".join(cur))
    return words


_MODULE_PRE_FRAME: Tuple[str, ...] = (
    "using",
    "with",
    "in",
    "via",
    "from",
    "library",
    "module",
    "package",
    "sdk",
    "framework",
    "backend",
    "tool",
)
_MODULE_POST_FRAME: Tuple[str, ...] = (
    "only",
    "library",
    "module",
    "package",
    "sdk",
    "framework",
    "backend",
)


def _has_explicit_module_framing(raw_prompt_low: str, req_l: str) -> bool:
    """Return True iff `req_l` appears adjacent to explicit library-selection framing words."""
    prompt_words = _split_alnum_words(raw_prompt_low)
    req_words = _split_alnum_words(req_l)
    if not prompt_words or not req_words or len(req_words) > len(prompt_words):
        return False
    rw_len = len(req_words)
    limit = len(prompt_words) - rw_len + 1
    for i in range(limit):
        if prompt_words[i : i + rw_len] != req_words:
            continue
        pre_slice = prompt_words[max(0, i - 3) : i]
        if any(w in _MODULE_PRE_FRAME for w in pre_slice):
            return True
        post_idx = i + rw_len
        if post_idx < len(prompt_words) and prompt_words[post_idx] in _MODULE_POST_FRAME:
            return True
    return False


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
        )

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
            for variant in (name_l.replace("-", " "), name_l.replace("_", " ")):
                if variant in prompt_tokens:
                    return True
                if variant and " " in variant and variant in raw_prompt_low:
                    return True
            if resolved_mod is not None:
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
        for req in (program.required_modules or ()):
            req_l = str(req or "").strip().lower()
            if not req_l:
                continue
            resolved = self._alias_to_module.get(req_l)
            if resolved is None and len(req_l) >= 4:
                pref_matches = [mod for mod in self.loaded_modules if mod.startswith(req_l)]
                if len(pref_matches) == 1:
                    resolved = pref_matches[0]
            if not _is_grounded_module_mention(req_l, resolved):
                warn_list.append(f"Ignored ungrounded required_module '{req}' absent from user prompt.")
                continue
            if resolved is None:
                if not _has_explicit_module_framing(raw_prompt_low, req_l):
                    warn_list.append(f"Ignored unframed non-module phrase '{req}' in required_modules.")
                    continue
                return (
                    f"Explicitly requested module/library '{req}' is not loaded (loaded: {self.loaded_modules}).",
                    None,
                    {},
                    warn_list,
                )
            required_resolved.add(resolved)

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

    def run(self, prompt: str, *, execute: bool = False, top_k: int = 8) -> PipelineRunResult:
        if self.language_spec is None:
            return self._execute_run(prompt, execute=execute, top_k=top_k)
        prev_spec = get_active_language_spec()
        set_active_language_spec(self.language_spec)
        try:
            return self._execute_run(prompt, execute=execute, top_k=top_k)
        finally:
            set_active_language_spec(prev_spec)

    def _execute_run(self, prompt: str, *, execute: bool = False, top_k: int = 8) -> PipelineRunResult:
        active_backend = self.language_backend

        # Layer 0: Prompt -> ProgramTerm
        fe_res = compile_prompt_to_term(
            prompt,
            has_llm=self.has_llm,
            generate_fn=self.generate_fn,
            loaded_modules=self.loaded_modules,
        )
        warnings_tup = tuple(dict.fromkeys(list(self.import_warnings) + list(fe_res.warnings)))
        if not fe_res.ok or fe_res.term is None:
            return PipelineRunResult(
                ok=False,
                stage_failed="frontend",
                refusal_kind="SLM_COMPILE_ERROR" if self.has_llm else "FORMAL_SYNTAX_ERROR",
                error=fe_res.error,
                warnings=warnings_tup,
            )

        program = fe_res.term

        # Layer 0.5: Explicit Module Specification Constraints
        unavail_err, allowed_modules, strict_modules_by_term, mod_warnings = self._resolve_module_constraints(program)
        if mod_warnings:
            warnings_tup = tuple(dict.fromkeys(list(warnings_tup) + mod_warnings))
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
        )
        if ret_res.ood_terms:
            return PipelineRunResult(
                ok=False,
                stage_failed="retrieval",
                refusal_kind="OUT_OF_UNIVERSE",
                error=f"Out-of-universe operation(s) rejected under H_0 calibration: {', '.join(ret_res.ood_terms.values())}",
                warnings=warnings_tup,
                program=program,
            )
        if ret_res.missing_terms:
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
            bind_res = self.schema_bind_fn(
                program,
                cands_by_term,
                unit_algebra=self.unit_algebra,
            )
            if bind_res is not None:
                if getattr(bind_res, "program", None) is not None:
                    program = bind_res.program
                b_warns = list(getattr(bind_res, "warnings", ()) or ())
                if b_warns:
                    warnings_tup = tuple(dict.fromkeys(list(warnings_tup) + b_warns))

        # Layer 2: Categorical Derivation Planning with Coherent Coercions & Control Flow
        deriv_res = self.planner.derive(
            program,
            cands_by_term,
            allowed_modules=allowed_modules,
            h0_thresholds=ret_res.h0_thresholds,
        )
        if not deriv_res.ok or deriv_res.chosen_derivation is None:
            return PipelineRunResult(
                ok=False,
                stage_failed="planning",
                refusal_kind=deriv_res.refusal_kind,
                error=deriv_res.reason,
                warnings=warnings_tup,
                program=program,
                derivation_candidates=deriv_res.candidates,
            )

        chosen = deriv_res.chosen_derivation
        coercion_count = _count_coercions(chosen.steps)

        # Layer 3: Algebraic Derivation Lowering & LanguageBackend Emission
        lower_res = lower_and_emit(
            chosen,
            program,
            language_backend=active_backend,
            unit_algebra=self.unit_algebra,
            lattice=self.lattice,
        )
        if not lower_res.ok:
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
