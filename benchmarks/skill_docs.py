"""
benchmarks/skill_docs.py - Neutral module-manifest to SKILL.md serializer & prompt builder.

Builds controlled comparison prompts across five context arms:
  - pure              : Prompt only (no SKILL.md documentation; optional env availability note)
  - skill_md          : Loaded module_set rendered cleanly as SKILL.md / SDK reference docs
  - skill_md_haystack : Full catalog noise + target SDK docs at midpoint
  - rag_skill_md      : Neutral MorphismRetriever (BM25 / dense embeddings) top-K SKILL.md
  - full_skill_md     : 100% of module signatures in loaded domain_set (zero truncation)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
MODULES_DIR = ROOT_DIR / "modules"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

SANDBOX_ENV_RULES = (
    "Runtime environment: headless Linux Python execution with SDL_VIDEODRIVER=dummy, "
    "SDL_AUDIODRIVER=dummy, MPLBACKEND=Agg, QT_QPA_PLATFORM=offscreen, no network access, "
    "and restricted sys module usage (do not mutate sys.path/sys.exit/sys.modules or shell out)."
)

DEFAULT_PURE_SYS = (
    "You are a concise, precise Python developer. Write ONLY clean executable Python code inside a single "
    "```python ... ``` code block solving the user's request. Use standard/installed libraries only. "
    "Preserve every literal value, filename, column name, and parameter specified in the prompt. "
    "If the prompt is genuinely too underspecified to write concrete working code without guessing critical missing rules, "
    "missing required file paths, or requesting an unavailable library, ask 2 concise clarifying questions or state the "
    "missing requirement instead of writing speculative or substitute code.\n"
    f"{SANDBOX_ENV_RULES}"
)

VALID_CONTEXT_MODES: Tuple[str, ...] = (
    "pure",
    "skill_md",
    "skill_md_haystack",
    "rag_skill_md",
    "full_skill_md",
)

BLIND_SDK_NAMES: Tuple[str, ...] = ("cryopulse", "aetheris", "helioflux", "quasarfleet", "bioreactorx", "roboguard")

_SDK_FIXTURE_DIRS: Dict[str, str] = {
    "quasarfleet": "heldout_quasarfleet",
    "bioreactorx": "heldout_bioreactorx",
    "roboguard": "heldout_roboguard",
}


def _sdk_fixture_dir(fixtures_dir: Path, sdk_name: str) -> Path:
    return fixtures_dir / _SDK_FIXTURE_DIRS.get(sdk_name, sdk_name)


def MODULE_SET_PATHS(root_dir: Path, domain_set: str) -> List[Path]:
    """Return ordered list of canonical module manifest JSON paths matching a named module set."""
    modules_dir = Path(root_dir) / "modules"
    fixtures_dir = Path(root_dir) / "benchmarks" / "fixtures"
    std_modules = sorted(
        p for p in modules_dir.glob("*.json")
        if p.name not in {"manifest.json", "index.json"}
    )

    if domain_set == "default":
        return std_modules
    if domain_set == "cryopulse_only":
        return [modules_dir / "python_core.json", fixtures_dir / "cryopulse" / "cryopulse.json"]
    if domain_set == "aetheris_only":
        return [modules_dir / "python_core.json", fixtures_dir / "aetheris" / "aetheris.json"]
    if domain_set == "helioflux_only":
        return [modules_dir / "python_core.json", fixtures_dir / "helioflux" / "helioflux.json"]
    if domain_set == "quasarfleet_only":
        return [modules_dir / "python_core.json", _sdk_fixture_dir(fixtures_dir, "quasarfleet") / "quasarfleet.json"]
    if domain_set == "bioreactorx_only":
        return [
            modules_dir / "python_core.json",
            modules_dir / "pandas.json",
            _sdk_fixture_dir(fixtures_dir, "bioreactorx") / "bioreactorx.json",
        ]
    if domain_set == "bioreactorx_pandas":
        return [
            modules_dir / "python_core.json",
            modules_dir / "numpy.json",
            modules_dir / "pandas.json",
            _sdk_fixture_dir(fixtures_dir, "bioreactorx") / "bioreactorx.json",
        ]
    if domain_set == "haystack_cryopulse":
        return std_modules + [fixtures_dir / "cryopulse" / "cryopulse.json"]
    if domain_set == "haystack_aetheris":
        return std_modules + [fixtures_dir / "aetheris" / "aetheris.json"]
    if domain_set == "haystack_helioflux":
        return std_modules + [fixtures_dir / "helioflux" / "helioflux.json"]
    if domain_set == "haystack_quasarfleet":
        return std_modules + [_sdk_fixture_dir(fixtures_dir, "quasarfleet") / "quasarfleet.json"]
    if domain_set == "haystack_bioreactorx":
        return std_modules + [_sdk_fixture_dir(fixtures_dir, "bioreactorx") / "bioreactorx.json"]
    if domain_set == "roboguard_only":
        return [modules_dir / "python_core.json", _sdk_fixture_dir(fixtures_dir, "roboguard") / "roboguard.json"]
    if domain_set == "haystack_roboguard":
        return std_modules + [_sdk_fixture_dir(fixtures_dir, "roboguard") / "roboguard.json"]
    if domain_set == "sqlite_only":
        return [modules_dir / "python_core.json", modules_dir / "sqlite3.json"]
    if domain_set == "cv2_only":
        return [modules_dir / "python_core.json", modules_dir / "numpy.json", modules_dir / "cv2.json"]
    if domain_set == "cv2_and_pillow":
        return [
            modules_dir / "python_core.json",
            modules_dir / "numpy.json",
            modules_dir / "cv2.json",
            modules_dir / "pillow.json",
        ]
    raise ValueError(f"Unknown domain_set: {domain_set!r}")


def _evenly_sample(items: List[Any], max_items: Optional[int]) -> List[Any]:
    if max_items is None or max_items <= 0 or len(items) <= max_items:
        return items
    n = len(items)
    chosen_idx: List[int] = []
    seen = set()
    for i in range(max_items):
        idx = int(i * n / max_items)
        if idx >= n:
            idx = n - 1
        if idx not in seen:
            seen.add(idx)
            chosen_idx.append(idx)
    return [items[i] for i in chosen_idx]


def _first_sentence(text: str, limit: int = 90) -> str:
    clean = " ".join(str(text or "").split())
    if not clean:
        return ""
    dot = clean.find(". ")
    if 0 < dot <= limit:
        return clean[: dot + 1]
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 3)].rstrip() + "..."


def _format_slot_brief(sname: str, sspec: Dict[str, Any], *, compact: bool) -> str:
    carrier = str(sspec.get("carrier") or "any")
    tstate = str(sspec.get("typestate") or "")
    rmode = str(sspec.get("resource_mode") or "value")
    req = bool(sspec.get("required", True))
    has_def = "default_value" in sspec and sspec.get("default_value") is not None
    type_str = f"{carrier}[{tstate}]" if tstate and tstate != "any" else carrier

    constraints: List[str] = []
    enum_vals = sspec.get("enum_values")
    if isinstance(enum_vals, (list, tuple)) and enum_vals:
        constraints.append(f"enum={list(enum_vals)!r}")
    acc_states = sspec.get("accepted_states")
    if isinstance(acc_states, (list, tuple)) and acc_states:
        constraints.append(f"states={list(acc_states)!r}")
    unit = str(sspec.get("unit") or "").strip()
    if unit:
        constraints.append(f"unit={unit!r}")
    invariants = sspec.get("invariants")
    if isinstance(invariants, (list, tuple)) and invariants:
        inv_txt = ", ".join(str(iv) for iv in invariants[:3])
        if len(invariants) > 3:
            inv_txt += ", ..."
        constraints.append(f"invariants=[{inv_txt}]")
    rec_fields = sspec.get("record_fields")
    if isinstance(rec_fields, dict) and rec_fields:
        fields_txt = ", ".join(f"{fk}: {fv}" for fk, fv in list(rec_fields.items())[:8])
        if len(rec_fields) > 8:
            fields_txt += ", ..."
        constraints.append(f"fields={{{fields_txt}}}")

    if compact:
        suffix = f"={sspec['default_value']!r}" if (not req and has_def) else ("" if req else "=None")
        if rmode in ("acquire", "release", "borrow"):
            type_str = f"{type_str}({rmode})"
        c_part = f" {{{'; '.join(constraints)}}}" if constraints else ""
        return f"{sname}: {type_str}{suffix}{c_part}"
    flags = [
        f"role={sspec.get('value_class', 'data')}",
        f"mode={rmode}",
        "req" if req else f"opt={sspec.get('default_value')!r}",
    ]
    flags.extend(constraints)
    return f"{sname}: {type_str} ({', '.join(flags)})"


def _format_morphism_line(morph: Dict[str, Any], *, compact: bool) -> str:
    mid = str(morph.get("morphism_id") or "")
    dom_slots = morph.get("domain") or {}
    cod_slots = morph.get("codomain") or {}
    in_parts = [_format_slot_brief(sn, ss, compact=compact) for sn, ss in dom_slots.items() if isinstance(ss, dict)]
    out_parts = [_format_slot_brief(sn, ss, compact=compact) for sn, ss in cod_slots.items() if isinstance(ss, dict)]
    out_str = ", ".join(out_parts) if out_parts else "None"
    tmpl = " ".join(str(morph.get("code_template") or "").split())
    raw_doc = " ".join(str(morph.get("docstring") or "").split())
    doc = _first_sentence(raw_doc, limit=160) if compact else (raw_doc if raw_doc else "")
    deps = ", ".join(str(d) for d in (morph.get("dependencies") or ()))
    effects_list = [str(e) for e in (morph.get("effects") or ()) if str(e).strip()]
    eff_str = ", ".join(effects_list)
    if compact:
        imp_part = f" | imports: {deps}" if deps else ""
        eff_part = f" | effects: [{eff_str}]" if eff_str else ""
        return f"- `{mid}({', '.join(in_parts)}) -> {out_str}`{imp_part}{eff_part} | `{tmpl}` — {doc}"
    mut = str(morph.get("mutation_type") or "pure")
    eff_line = f" | Effects: {eff_str}" if eff_str else ""
    return (
        f"### `{mid}` (`{mut}`)\n"
        f"- Domain: {', '.join(in_parts) if in_parts else 'none'}\n"
        f"- Codomain: {out_str}\n"
        f"- Imports: {deps or 'none'}{eff_line} | Template: `{tmpl}`\n"
        f"- Summary: {doc}"
    )


def _extract_type_names(raw_types: Any) -> List[str]:
    if isinstance(raw_types, dict):
        return sorted(str(k) for k in raw_types.keys() if str(k).strip())
    return []


def render_module_skill_md(
    module_path: Path,
    *,
    compact: bool = False,
    max_morphisms: Optional[int] = None,
) -> Tuple[str, int]:
    """Serialize one module JSON manifest into structured SKILL.md reference text."""
    data = json.loads(Path(module_path).read_text(encoding="utf-8"))
    mod = str(data.get("module") or Path(module_path).stem).strip()
    aliases = [str(a) for a in (data.get("aliases") or ()) if str(a).strip()]
    imports = [str(i) for i in (data.get("imports") or ()) if str(i).strip()]
    desc = str(data.get("description") or "").strip()
    morphisms = [m for m in (data.get("morphisms") or ()) if isinstance(m, dict)]
    sampled = _evenly_sample(morphisms, max_morphisms)

    header_parts = [f"## Module: `{mod}` ({len(morphisms)} total morphisms; showing {len(sampled)})"]
    meta_bits: List[str] = []
    if aliases:
        meta_bits.append(f"aliases={aliases}")
    if imports:
        meta_bits.append(f"imports={imports}")
    type_names = _extract_type_names(data.get("types"))
    if type_names:
        shown_types = ", ".join(type_names[:10]) + ("..." if len(type_names) > 10 else "")
        meta_bits.append(f"types=[{shown_types}]")
    if meta_bits:
        header_parts.append("Metadata: " + " | ".join(meta_bits))
    if desc:
        header_parts.append(_first_sentence(desc, limit=180))

    lines = list(header_parts)
    for morph in sampled:
        lines.append(_format_morphism_line(morph, compact=compact))
    return "\n".join(lines), len(sampled)


def _fit_module_sections_to_budget(
    module_paths: List[Path],
    *,
    max_chars: Optional[int],
    compact: bool,
) -> Tuple[List[str], List[str], int, int]:
    """Render each module JSON, scaling per-module morphism caps evenly if constrained by character budget."""
    raw_metas: List[Tuple[Path, str, int]] = []
    total_all_morphisms = 0
    for mp in module_paths:
        data = json.loads(mp.read_text(encoding="utf-8"))
        mod = str(data.get("module") or mp.stem).strip()
        n_morphs = len(data.get("morphisms") or ())
        total_all_morphisms += n_morphs
        raw_metas.append((mp, mod, n_morphs))

    if max_chars is None:
        sections: List[str] = []
        shown_ops = 0
        for mp, _, _ in raw_metas:
            sec, n_op = render_module_skill_md(mp, compact=compact, max_morphisms=None)
            sections.append(sec)
            shown_ops += n_op
        return sections, [m[1] for m in raw_metas], shown_ops, total_all_morphisms

    per_mod_budget = max(450, int(max_chars / max(1, len(raw_metas))))
    approx_chars_per_morph = 115 if compact else 240
    sections = []
    shown_ops = 0
    for mp, _, n_morphs in raw_metas:
        est_cap = max(2, (per_mod_budget - 160) // approx_chars_per_morph)
        cap = None if n_morphs <= est_cap else est_cap
        sec, n_op = render_module_skill_md(mp, compact=compact, max_morphisms=cap)
        if len(sec) > per_mod_budget and cap is not None and cap > 2:
            sec, n_op = render_module_skill_md(mp, compact=compact, max_morphisms=max(2, int(cap * per_mod_budget / len(sec))))
        sections.append(sec)
        shown_ops += n_op
    return sections, [m[1] for m in raw_metas], shown_ops, total_all_morphisms


def _load_authored_sdk_doc(sdk_name: str) -> str:
    return (_sdk_fixture_dir(FIXTURES_DIR, sdk_name) / f"{sdk_name}_docs.md").read_text(encoding="utf-8").strip()


def _infer_domain_set(task: Dict[str, Any]) -> str:
    explicit = str(task.get("domain_set") or "").strip()
    if explicit:
        return explicit
    sdk = str(task.get("sdk") or "").strip().lower()
    if sdk in BLIND_SDK_NAMES:
        return f"{sdk}_only"
    return "default"


def _build_rag_skill_md(
    task: Dict[str, Any],
    domain_set: str,
    *,
    embed_fn: Optional[Callable[..., List[List[float]]]] = None,
    rag_top_k: int = 24,
) -> Tuple[str, Dict[str, Any]]:
    """Retrieve top-K relevant morphisms via STRATA's neutral MorphismRetriever (BM25 + optional embeddings)."""
    from morphism_retriever import MorphismRetriever, _tokenize_bm25

    mod_paths = MODULE_SET_PATHS(ROOT_DIR, domain_set)
    morph_records: List[Dict[str, Any]] = []
    loaded_mods: List[str] = []
    for mp in mod_paths:
        data = json.loads(mp.read_text(encoding="utf-8"))
        mod_name = str(data.get("module") or mp.stem).strip()
        loaded_mods.append(mod_name)
        for raw_m in (data.get("morphisms") or ()):
            if not isinstance(raw_m, dict):
                continue
            item = dict(raw_m)
            item.setdefault("module_name", mod_name)
            morph_records.append(item)

    total_morphisms = len(morph_records)
    if not morph_records:
        return "# Loaded STRATA RAG-SKILL.md (0 morphisms)", {
            "domain_set": domain_set,
            "modules": loaded_mods,
            "ops_documented": 0,
            "total_universe_morphisms": 0,
            "chars": 0,
            "haystack": domain_set.startswith("haystack_"),
            "truncated": False,
        }

    retriever = MorphismRetriever(morph_records, embed_fn=embed_fn)
    query_text = str(task.get("prompt") or "")
    q_tokens = _tokenize_bm25(query_text)
    unique_q = list(dict.fromkeys(q_tokens))
    total_q_idf = sum(retriever._idf.get(tok, retriever._oov_idf) for tok in unique_q)

    dense_scores: List[float] = [0.0] * total_morphisms
    use_dense = False
    if embed_fn is not None:
        doc_index = retriever._ensure_doc_index()
        if doc_index is not None and len(doc_index) == total_morphisms:
            q_vecs = retriever._invoke_embed([query_text], mode="query")
            if q_vecs:
                dense_scores = [float(s) for s in doc_index.score_query(q_vecs[0])]
                use_dense = True

    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for idx, m_dict in enumerate(morph_records):
        bm25_sc, lex_cov = retriever._score_bm25_and_coverage(unique_q, total_q_idf, idx)
        if use_dense:
            s_d = max(0.0, min(1.0, dense_scores[idx]))
            comb = s_d + retriever.bm25_weight * lex_cov * (1.0 - s_d)
        else:
            comb = bm25_sc + lex_cov
        scored.append((comb, -idx, m_dict))

    scored.sort(key=lambda row: (-row[0], row[1]))
    k_eff = min(max(1, int(rag_top_k)), total_morphisms)
    selected = [row[2] for row in scored[:k_eff]]

    by_mod: Dict[str, List[Dict[str, Any]]] = {}
    for m_dict in selected:
        by_mod.setdefault(str(m_dict.get("module_name") or "unknown"), []).append(m_dict)

    sections: List[str] = []
    for mod_name in loaded_mods:
        m_list = by_mod.get(mod_name)
        if not m_list:
            continue
        sec_lines = [f"## Module: `{mod_name}` (top {len(m_list)} retrieved)"]
        for m_dict in m_list:
            sec_lines.append(_format_morphism_line(m_dict, compact=False))
        sections.append("\n".join(sec_lines))

    header = (
        f"# Loaded STRATA RAG-SKILL.md (top-{k_eff} of {total_morphisms} morphisms across {len(loaded_mods)} modules)\n"
        f"Loaded modules ONLY: {', '.join(loaded_mods)}\n"
        f"Do NOT import or call any library outside these loaded modules plus Python stdlib."
    )
    md_text = header + "\n\n" + "\n\n".join(sections)
    return md_text, {
        "domain_set": domain_set,
        "modules": loaded_mods,
        "ops_documented": k_eff,
        "total_universe_morphisms": total_morphisms,
        "chars": len(md_text),
        "haystack": domain_set.startswith("haystack_"),
        "truncated": k_eff < total_morphisms,
        "retrieval_mode": "dense+bm25" if use_dense else "bm25",
    }


def build_skill_md_for_task(
    task: Dict[str, Any],
    *,
    force_haystack: bool = False,
    max_distractor_chars: Optional[int] = 18000,
    full_haystack: bool = False,
    full_domain: bool = False,
    rag: bool = False,
    embed_fn: Optional[Callable[..., List[List[float]]]] = None,
    rag_top_k: int = 24,
) -> Tuple[str, Dict[str, Any]]:
    """Build SKILL.md reference context strictly scoped to the task's domain_set (or haystack/RAG/full)."""
    domain_set = _infer_domain_set(task)
    sdk_name = str(task.get("sdk") or "").strip().lower()
    is_haystack = bool(force_haystack or domain_set.startswith("haystack_"))
    if rag:
        return _build_rag_skill_md(task, domain_set, embed_fn=embed_fn, rag_top_k=rag_top_k)

    budget: Optional[int] = None if (full_haystack or full_domain or max_distractor_chars is None) else int(max_distractor_chars)

    if is_haystack:
        std_paths = MODULE_SET_PATHS(ROOT_DIR, "default")
        sections, mods, shown_ops, total_morphisms = _fit_module_sections_to_budget(
            std_paths,
            max_chars=budget,
            compact=True,
        )
        all_mods = list(mods)
        needle_ops = 0
        if sdk_name in BLIND_SDK_NAMES:
            sdk_doc = _load_authored_sdk_doc(sdk_name)
            sdk_mod = json.loads((_sdk_fixture_dir(FIXTURES_DIR, sdk_name) / f"{sdk_name}.json").read_text(encoding="utf-8"))
            needle_ops = len(sdk_mod.get("morphisms") or ())
            total_morphisms += needle_ops
            shown_ops += needle_ops
            mid = len(sections) // 2
            sections.insert(mid, sdk_doc)
            all_mods.insert(mid, sdk_name)
        header = (
            f"# Loaded STRATA SKILL.md Haystack ({len(all_mods)} modules, "
            f"{total_morphisms} total morphisms in universe, {shown_ops} operations documented)\n"
            f"Loaded modules: {', '.join(all_mods)}"
        )
        md_text = header + "\n\n" + "\n\n".join(sections)
        return md_text, {
            "domain_set": f"haystack_{sdk_name}" if sdk_name else "haystack_default",
            "modules": all_mods,
            "ops_documented": shown_ops,
            "total_universe_morphisms": total_morphisms,
            "chars": len(md_text),
            "haystack": True,
            "truncated": shown_ops < total_morphisms,
        }

    if domain_set in ("cryopulse_only", "aetheris_only", "helioflux_only", "quasarfleet_only", "bioreactorx_only", "roboguard_only") and sdk_name in BLIND_SDK_NAMES:
        sdk_doc = _load_authored_sdk_doc(sdk_name)
        sdk_mod = json.loads((_sdk_fixture_dir(FIXTURES_DIR, sdk_name) / f"{sdk_name}.json").read_text(encoding="utf-8"))
        n_morphs = len(sdk_mod.get("morphisms") or ())
        header = (
            f"# Loaded STRATA SKILL.md (modules: python_core, {sdk_name}; "
            f"{n_morphs} target SDK morphisms)\n"
        )
        md_text = header + "\n" + sdk_doc
        return md_text, {
            "domain_set": domain_set,
            "modules": ["python_core", sdk_name],
            "ops_documented": n_morphs,
            "total_universe_morphisms": n_morphs,
            "chars": len(md_text),
            "haystack": False,
            "truncated": False,
        }

    mod_paths = MODULE_SET_PATHS(ROOT_DIR, domain_set)
    use_compact = (len(mod_paths) >= 3) and not full_domain
    sections, mods, shown_ops, total_morphisms = _fit_module_sections_to_budget(
        mod_paths,
        max_chars=budget,
        compact=use_compact,
    )
    header = (
        f"# Loaded STRATA SKILL.md ({len(mods)} modules, {total_morphisms} total morphisms, "
        f"{shown_ops} operations shown)\n"
        f"Loaded modules ONLY: {', '.join(mods)}\n"
        f"Do NOT import or call any library outside these loaded modules plus Python stdlib."
    )
    md_text = header + "\n\n" + "\n\n".join(sections)
    return md_text, {
        "domain_set": domain_set,
        "modules": mods,
        "ops_documented": shown_ops,
        "total_universe_morphisms": total_morphisms,
        "chars": len(md_text),
        "haystack": False,
        "truncated": shown_ops < total_morphisms,
    }


def build_messages_for_arm(
    task: Dict[str, Any],
    context_mode: str = "skill_md",
    *,
    max_distractor_chars: Optional[int] = 18000,
    full_haystack: bool = False,
    embed_fn: Optional[Callable[..., List[List[float]]]] = None,
    rag_top_k: int = 24,
    suite: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Build chat messages and metadata across all five benchmark context arms."""
    if context_mode not in VALID_CONTEXT_MODES:
        raise ValueError(f"Invalid context_mode {context_mode!r}; expected one of {VALID_CONTEXT_MODES}")

    domain_set = _infer_domain_set(task)
    avail_note = str(task.get("available_libraries_note") or "").strip()
    tid_lower = str(task.get("id") or task.get("task_id") or "").strip().lower()
    suite_name = str(suite or task.get("benchmark_suite") or "").strip().lower()
    is_open_coding_suite = suite_name in ("bigcodebench", "ds1000") or tid_lower.startswith(("bigcodebench_", "ds1000_"))

    if context_mode == "pure":
        if is_open_coding_suite:
            sys_msg = (
                "You are a precise Python coding assistant. Write clean, complete, directly runnable "
                "Python 3 code matching the exact function signature, inputs, and return contract requested. "
                f"Respond inside a ```python code fence. {SANDBOX_ENV_RULES}"
            )
        else:
            sys_msg = DEFAULT_PURE_SYS
        if avail_note:
            sys_msg += f"\n\n{avail_note}"
        meta = {
            "context_mode": "pure",
            "domain_set": domain_set,
            "modules": [],
            "ops_documented": 0,
            "total_universe_morphisms": 0,
            "chars": len(sys_msg),
            "haystack": False,
            "truncated": False,
        }
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": task["prompt"]},
        ], meta

    md_text, ctx_meta = build_skill_md_for_task(
        task,
        force_haystack=(context_mode == "skill_md_haystack"),
        max_distractor_chars=max_distractor_chars,
        full_haystack=full_haystack,
        full_domain=(context_mode == "full_skill_md"),
        rag=(context_mode == "rag_skill_md"),
        embed_fn=embed_fn,
        rag_top_k=rag_top_k,
    )
    ctx_meta["context_mode"] = context_mode

    extra_rule = f"\nAdditional constraint: {avail_note}" if avail_note else ""
    if is_open_coding_suite:
        sys_msg = (
            "You are a precise Python synthesis assistant.\n"
            "Rules:\n"
            "1. Prefer the APIs documented in the loaded SKILL.md specification below when applicable, "
            "and use standard Python 3 / installed scientific libraries as needed to satisfy the exact prompt contract.\n"
            "2. Preserve every requested function name, signature, literal value, and return schema from the prompt.\n"
            "3. Emit complete, directly runnable code inside a ```python code fence.\n"
            f"4. {SANDBOX_ENV_RULES}"
            f"{extra_rule}\n\n"
            + md_text
        )
    else:
        if ctx_meta.get("truncated"):
            rule1 = (
                "1. Use ONLY the libraries listed under Loaded modules below (plus Python stdlib when needed). "
                "When a standard module's catalog is excerpted due to prompt size, standard APIs belonging to "
                "those listed modules are allowed (preferring the documented patterns), while any library outside "
                "Loaded modules is strictly forbidden."
            )
            rule4 = (
                "4. If the prompt is underspecified, omits required external file paths, or requests a library/module "
                "NOT present in Loaded modules below, do NOT substitute another library or write speculative code — "
                "instead ask 2 concise clarifying questions or state the missing module/asset WITHOUT emitting a code block."
            )
        else:
            rule1 = (
                "1. Use ONLY the APIs and libraries documented in the loaded SKILL.md specification below "
                "(plus Python stdlib when needed)."
            )
            rule4 = (
                "4. If the prompt is underspecified, omits required external file paths, or requests a library/module NOT present in the loaded SKILL.md below, "
                "do NOT substitute another library or write speculative code — instead ask 2 concise clarifying questions or state the missing module/asset WITHOUT emitting a code block."
            )
        sys_msg = (
            "You are a precise Python synthesis assistant.\n"
            "Strict Rules:\n"
            f"{rule1}\n"
            "2. Preserve every literal filename, value, identifier, parameter, and order constraint from the prompt.\n"
            "3. Always properly close or release any acquired resource handles using the corresponding cleanup operation documented below.\n"
            f"{rule4}\n"
            f"5. {SANDBOX_ENV_RULES}"
            f"{extra_rule}\n\n"
            + md_text
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ], ctx_meta
