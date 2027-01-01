#!/usr/bin/env python3
"""
scripts/audit_benchmark_fairness.py — Read-Only Static Benchmark Fairness & Universe Coverage Audit.

Exhaustively audits every benchmark suite (`internal_full`, `heldout_unseen`, `BFCL v3`,
`DS-1000`, `BigCodeBench`, and `multilang`) against STRATA's compiled universe (`modules/*.json`,
`modules/universe.db`, and fixture manifests) using local caches on disk.

Strictly read-only: ZERO LLM calls, ZERO GPU benchmark execution, ZERO network downloads.
Writes structured report to `docs/BENCHMARK_FAIRNESS_AUDIT.md`.
"""
from __future__ import annotations

import ast
import collections
import glob
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.domain_coverage import (  # noqa: E402
    extract_bcb_required_domains,
    extract_ds1000_required_domains,
    is_task_basis_complete,
    load_universe_api_symbols,
    load_universe_import_tokens,
)
from benchmarks.external_bfcl import (  # noqa: E402
    BFCL_HF_REPO,
    _even_indices,
    _extract_prompt_text,
    bfcl_functions_to_strata_module,
)
from benchmarks.suites import get_suite_tasks  # noqa: E402
from schema import ModuleManifest  # noqa: E402
from strata_pipeline import StrataPipeline  # noqa: E402


MODULES_DIR = ROOT_DIR / "modules"
REPORT_PATH = ROOT_DIR / "docs" / "BENCHMARK_FAIRNESS_AUDIT.md"


def _load_universe_summary() -> Tuple[Dict[str, ModuleManifest], Set[str], Set[str], Set[str]]:
    manifests: Dict[str, ModuleManifest] = {}
    carriers: Set[str] = set()
    morph_ids: Set[str] = set()
    for p in sorted(MODULES_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        mm = ModuleManifest.model_validate(data)
        manifests[mm.module.lower()] = mm
        for t in (mm.types or {}).keys():
            carriers.add(str(t).strip().lower())
        for m in mm.morphisms or ():
            morph_ids.add(m.morphism_id)
            for s in (m.domain or {}).values():
                if s.carrier:
                    carriers.add(str(s.carrier).strip().lower())
            for s in (m.codomain or {}).values():
                if s.carrier:
                    carriers.add(str(s.carrier).strip().lower())
    return manifests, carriers, morph_ids, load_universe_api_symbols(MODULES_DIR)


def _audit_internal_and_heldout(manifests: Dict[str, ModuleManifest]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    loaded_mods = set(manifests.keys())
    for suite_name in ("internal_full", "heldout_unseen"):
        tasks = get_suite_tasks(suite_name)
        issues: List[Dict[str, Any]] = []
        synth_n = 0
        refuse_n = 0
        for t in tasks:
            tid = str(t.get("id") or "")
            exp = str(t.get("expected") or "")
            if exp == "refuse":
                refuse_n += 1
            else:
                synth_n += 1
            extra_mods: Set[str] = set()
            fix_dirs = t.get("fixture_dirs") or t.get("extra_modules_dirs") or ()
            if isinstance(fix_dirs, (str, Path)):
                fix_dirs = [fix_dirs]
            for fd in fix_dirs:
                fp = (ROOT_DIR / str(fd)) if not Path(str(fd)).is_absolute() else Path(str(fd))
                if fp.is_dir():
                    for jf in fp.glob("*.json"):
                        try:
                            jm = json.loads(jf.read_text(encoding="utf-8"))
                            if isinstance(jm, dict) and jm.get("module"):
                                extra_mods.add(str(jm["module"]).strip().lower())
                        except Exception:
                            pass
            for ep in (t.get("extra_modules") or ()):
                if isinstance(ep, (str, Path)):
                    p_ep = (ROOT_DIR / str(ep)) if not Path(str(ep)).is_absolute() else Path(str(ep))
                    if p_ep.is_file():
                        try:
                            jm = json.loads(p_ep.read_text(encoding="utf-8"))
                            if isinstance(jm, dict) and jm.get("module"):
                                extra_mods.add(str(jm["module"]).strip().lower())
                        except Exception:
                            pass
            domain_set = t.get("domain_set") or t.get("required_modules") or ()
            missing_doms = []
            if isinstance(domain_set, (list, tuple, set)):
                for dm in domain_set:
                    dl = str(dm).strip().lower()
                    if dl and dl not in loaded_mods and dl not in extra_mods:
                        missing_doms.append(dl)
            # Check external asset files declared in task
            missing_assets = []
            for key in ("assets", "input_assets", "files"):
                raw_a = t.get(key)
                if isinstance(raw_a, dict):
                    vals = list(raw_a.values())
                elif isinstance(raw_a, (list, tuple)):
                    vals = list(raw_a)
                else:
                    vals = []
                for av in vals:
                    ap = Path(str(av))
                    if not ap.is_absolute():
                        ap = ROOT_DIR / ap
                    ap_media = ROOT_DIR / "benchmarks" / "fixtures" / "media" / str(av)
                    if not ap.exists() and not ap_media.exists():
                        missing_assets.append(str(av))
            # Check expected_morphisms if listed
            avail_mids = {m.morphism_id for mm in manifests.values() for m in mm.morphisms}
            missing_mids = [mid for mid in (t.get("expected_morphisms") or ()) if mid not in avail_mids]
            if (missing_doms and exp != "refuse") or (missing_assets and exp != "refuse") or (missing_mids and exp != "refuse"):
                issues.append(
                    {
                        "id": tid,
                        "expected": exp,
                        "missing_modules": missing_doms,
                        "missing_assets": missing_assets,
                        "missing_morphisms": missing_mids,
                    }
                )
        out[suite_name] = {
            "total": len(tasks),
            "synthesize": synth_n,
            "refuse": refuse_n,
            "issues": issues,
        }
    return out


def _find_bfcl_snapshot_files() -> Dict[str, Path]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import hf_hub_download

    found: Dict[str, Path] = {}
    cache_candidates = [
        ROOT_DIR / "test_logs" / "bfcl_cache",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    for name in (
        "BFCL_v3_simple.json",
        "BFCL_v3_multiple.json",
        "BFCL_v3_irrelevance.json",
        "possible_answer/BFCL_v3_simple.json",
        "possible_answer/BFCL_v3_multiple.json",
    ):
        for cdir in cache_candidates:
            if not cdir.exists():
                continue
            try:
                p = Path(
                    hf_hub_download(
                        repo_id=BFCL_HF_REPO,
                        repo_type="dataset",
                        filename=name,
                        cache_dir=str(cdir),
                        local_files_only=True,
                    )
                )
                if p.is_file():
                    found[name] = p
                    break
            except Exception:
                continue
    return found


def _audit_bfcl() -> Dict[str, Any]:
    files = _find_bfcl_snapshot_files()
    if "BFCL_v3_simple.json" not in files:
        return {"available": False, "found_files": list(files.keys())}

    splits_out: Dict[str, Any] = {}
    for split in ("simple", "multiple", "irrelevance"):
        q_key = f"BFCL_v3_{split}.json"
        if q_key not in files:
            continue
        q_rows = [json.loads(ln) for ln in files[q_key].read_text(encoding="utf-8").splitlines() if ln.strip()]
        gt_by_id: Dict[str, Any] = {}
        gt_key = f"possible_answer/BFCL_v3_{split}.json"
        if split != "irrelevance" and gt_key in files:
            for ln in files[gt_key].read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    gt_by_id[str(rec["id"])] = rec.get("ground_truth") or []

        def _check_rows(indices: List[int]) -> Dict[str, Any]:
            schema_errors: List[str] = []
            carrier_any_fallbacks: List[str] = []
            gt_missing_tool: List[str] = []
            gt_missing_param: List[str] = []
            enum_loss: List[str] = []
            irrel_exact_overlap = 0
            for idx in indices:
                row = q_rows[idx]
                tid = str(row["id"])
                funcs = list(row.get("function") or ())
                prompt_txt = _extract_prompt_text(row.get("question"))
                try:
                    mod_obj = bfcl_functions_to_strata_module(funcs, module_name=f"bfcl_{tid}")
                    if isinstance(mod_obj, dict):
                        mod = ModuleManifest.model_validate(mod_obj)
                    else:
                        mod = mod_obj
                except Exception as exc:
                    schema_errors.append(f"{tid}: {exc}")
                    continue
                morph_by_name: Dict[str, Any] = {}
                for m in mod.morphisms:
                    morph_by_name[m.morphism_id] = m
                    for fn_obj in funcs:
                        fn_name = str(fn_obj.get("name") or "")
                        if fn_name and fn_name == m.morphism_id:
                            params_spec = (fn_obj.get("parameters") or {}).get("properties") or {}
                            for pname, pspec in params_spec.items():
                                raw_t = str((pspec or {}).get("type") or "").strip().lower()
                                slot = m.domain.get(pname)
                                if slot is None:
                                    continue
                                if raw_t and raw_t not in ("any", "object", "") and str(slot.carrier).lower() in ("any", "object"):
                                    carrier_any_fallbacks.append(f"{tid}:{fn_name}.{pname} ({raw_t}->{slot.carrier})")
                                raw_enum = (pspec or {}).get("enum")
                                if raw_enum and not (slot.enum_values or ()):
                                    enum_loss.append(f"{tid}:{fn_name}.{pname} (enum len={len(raw_enum)} lost)")
                if split != "irrelevance":
                    gts = gt_by_id.get(tid) or []
                    for gt in gts:
                        if not isinstance(gt, dict):
                            continue
                        for gt_fn, gt_args in gt.items():
                            m_hit = morph_by_name.get(gt_fn) or next(
                                (m for m in mod.morphisms if m.morphism_id.endswith(gt_fn.replace(".", "_")) or gt_fn in m.docstring),
                                None,
                            )
                            if m_hit is None:
                                gt_missing_tool.append(f"{tid}:{gt_fn}")
                                continue
                            if isinstance(gt_args, dict):
                                for ak in gt_args.keys():
                                    if ak not in m_hit.domain:
                                        gt_missing_param.append(f"{tid}:{gt_fn}.{ak}")
                else:
                    # Check whether irrelevance prompt verbatim mentions a tool name (sanity note only)
                    pl = prompt_txt.lower()
                    if any(str(f.get("name") or "").lower().replace("_", " ") in pl for f in funcs if f.get("name")):
                        irrel_exact_overlap += 1
            return {
                "checked": len(indices),
                "schema_errors": schema_errors,
                "carrier_any_fallbacks": carrier_any_fallbacks,
                "enum_loss": enum_loss,
                "gt_missing_tool": gt_missing_tool,
                "gt_missing_param": gt_missing_param,
                "irrel_name_overlap": irrel_exact_overlap,
            }

        splits_out[split] = {
            "total_cached": len(q_rows),
            "sample_40": _check_rows(_even_indices(len(q_rows), 40)),
            "all_cached": _check_rows(list(range(len(q_rows)))),
        }
    return {"available": True, "splits": splits_out}


def _audit_ds1000(loaded_tokens: Set[str], universe_apis: Set[str]) -> Dict[str, Any]:
    matches = sorted(
        glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--xlangai--DS-1000/snapshots/*/test.jsonl"))
        + glob.glob(str(ROOT_DIR / "test_logs/ds1000_cache/datasets--xlangai--DS-1000/snapshots/*/test.jsonl"))
    )
    if not matches:
        return {"available": False}
    rows = [json.loads(ln) for ln in Path(matches[0]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    default_libs = {"Numpy", "Pandas", "Matplotlib", "Sklearn"}

    by_lib: Dict[str, Dict[str, Any]] = {}
    missing_modules_global: collections.Counter[str] = collections.Counter()
    missing_apis_by_lib: Dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    missing_api_examples: Dict[str, Dict[str, List[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))

    for row in rows:
        meta = row.get("metadata") or {}
        lib = str(meta.get("library") or "Unknown")
        pid = f"ds1000_{lib.lower()}_{meta.get('problem_id', '?')}"
        rec = by_lib.setdefault(
            lib,
            {"total": 0, "in_domain": 0, "basis_complete": 0, "unparseable_ref": 0, "missing_mod_tasks": 0},
        )
        rec["total"] += 1
        reqs = extract_ds1000_required_domains(row)
        miss_mods = sorted(r for r in reqs if r not in loaded_tokens)
        if miss_mods:
            rec["missing_mod_tasks"] += 1
            for mm in miss_mods:
                missing_modules_global[mm] += 1
        else:
            rec["in_domain"] += 1
        ok_bc, miss_items = is_task_basis_complete(row, reqs, loaded_tokens, "reference_code", universe_apis)
        if ok_bc:
            rec["basis_complete"] += 1
        elif not miss_mods:
            if miss_items == ["UNPARSEABLE_CODE"]:
                rec["unparseable_ref"] += 1
            else:
                for api in miss_items:
                    missing_apis_by_lib[lib][api] += 1
                    ex = missing_api_examples[lib][api]
                    if len(ex) < 3:
                        ex.append(pid)

    def_tot = sum(v["total"] for k, v in by_lib.items() if k in default_libs)
    def_ind = sum(v["in_domain"] for k, v in by_lib.items() if k in default_libs)
    def_bc = sum(v["basis_complete"] for k, v in by_lib.items() if k in default_libs)
    return {
        "available": True,
        "source": matches[0],
        "total_rows": len(rows),
        "default_4lib_summary": {"total": def_tot, "in_domain": def_ind, "basis_complete": def_bc},
        "by_lib": by_lib,
        "missing_modules_global": missing_modules_global.most_common(30),
        "missing_apis_by_lib": {
            lib: [
                {"api": api, "count": cnt, "examples": missing_api_examples[lib][api]}
                for api, cnt in ctr.most_common(40)
            ]
            for lib, ctr in sorted(missing_apis_by_lib.items())
        },
    }


def _audit_bigcodebench(loaded_tokens: Set[str], universe_apis: Set[str]) -> Dict[str, Any]:
    bcb_path = ROOT_DIR / "test_logs" / "bcb_cache" / "bcb_v0.1.3_300.jsonl"
    if not bcb_path.is_file():
        return {"available": False}
    rows = [json.loads(ln) for ln in bcb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    in_domain = 0
    basis_complete = 0
    unparseable = 0
    missing_mods: collections.Counter[str] = collections.Counter()
    missing_apis: collections.Counter[str] = collections.Counter()
    missing_api_ex: Dict[str, List[str]] = collections.defaultdict(list)
    missing_ret_hints: List[str] = []

    for row in rows:
        tid = str(row.get("task_id") or "")
        reqs = extract_bcb_required_domains(row)
        miss_m = sorted(r for r in reqs if r not in loaded_tokens)
        if miss_m:
            for mm in miss_m:
                missing_mods[mm] += 1
        else:
            in_domain += 1
        ok_bc, miss_items = is_task_basis_complete(row, reqs, loaded_tokens, "canonical_solution", universe_apis)
        if ok_bc:
            basis_complete += 1
        elif not miss_m:
            if miss_items == ["UNPARSEABLE_CODE"]:
                unparseable += 1
            else:
                for api in miss_items:
                    missing_apis[api] += 1
                    if len(missing_api_ex[api]) < 3:
                        missing_api_ex[api].append(tid)
        # Check code_prompt return annotations referencing potentially non-universe types
        cp = str(row.get("code_prompt") or "")
        try:
            tr = ast.parse(cp + "\n    pass\n")
            for nd in ast.walk(tr):
                if isinstance(nd, ast.FunctionDef) and nd.returns is not None:
                    r_src = ast.unparse(nd.returns)
                    if r_src and any(ch.isupper() for ch in r_src):
                        if any(tok not in {"List", "Dict", "Tuple", "Set", "Optional", "Union", "Any", "Sequence", "Iterable"} for tok in [r_src]):
                            if not miss_m and len(missing_ret_hints) < 25:
                                missing_ret_hints.append(f"{tid}: -> {r_src}")
        except SyntaxError:
            pass

    return {
        "available": True,
        "source": str(bcb_path),
        "total_rows": len(rows),
        "in_domain": in_domain,
        "basis_complete": basis_complete,
        "unparseable_ref": unparseable,
        "missing_modules_top": missing_mods.most_common(40),
        "missing_apis_in_domain_top": [
            {"api": api, "count": cnt, "examples": missing_api_ex[api]}
            for api, cnt in missing_apis.most_common(50)
        ],
        "sample_in_domain_return_annotations": missing_ret_hints,
    }


def _audit_multilang() -> Dict[str, Any]:
    path = ROOT_DIR / "benchmarks" / "multilang_tasks.json"
    if not path.is_file():
        return {"available": False}
    tasks = json.loads(path.read_text(encoding="utf-8")).get("tasks") or []
    results: List[Dict[str, Any]] = []
    for t in tasks:
        manifests = [
            ModuleManifest.model_validate(json.loads((ROOT_DIR / mp).read_text(encoding="utf-8")))
            for mp in t["manifests"]
        ]
        avail_mids = {m.morphism_id for mm in manifests for m in mm.morphisms}
        missing_mids = [mid for mid in (t.get("expected_morphisms") or ()) if mid not in avail_mids]
        lang_spec = next((m.language_spec for m in manifests if m.language_spec is not None), None)
        pipe = StrataPipeline.from_modules(manifests, has_llm=False, language_spec=lang_spec)
        res = pipe.run(t["formal_program"], execute=False)
        exp = t["expected"]
        if exp == "synthesize":
            ok = bool(res.ok) and not missing_mids
        else:
            exp_refs = set(t.get("expected_refusal") or ())
            ok = (not res.ok) and (not exp_refs or str(res.refusal_kind or "") in exp_refs)
        results.append(
            {
                "id": t["id"],
                "language": t["language"],
                "expected": exp,
                "ok": ok,
                "refusal_kind": res.refusal_kind,
                "missing_morphisms": missing_mids,
                "error": res.error,
            }
        )
    return {
        "available": True,
        "total": len(results),
        "fair_ok": sum(1 for r in results if r["ok"]),
        "results": results,
    }


def _render_markdown(
    manifests: Dict[str, ModuleManifest],
    carriers: Set[str],
    morph_ids: Set[str],
    internal: Dict[str, Any],
    bfcl: Dict[str, Any],
    ds1000: Dict[str, Any],
    bcb: Dict[str, Any],
    multilang: Dict[str, Any],
) -> str:
    lines: List[str] = [
        "# STRATA Benchmark Fairness & Universe Coverage Audit",
        "",
        "Read-only static audit (zero LLM calls, zero benchmark execution) checking every suite",
        "against the compiled Schema v8 universe.",
        "",
        f"- **Default loaded modules (`modules/*.json`):** {len(manifests)} ({', '.join(sorted(manifests.keys()))})",
        f"- **Total compiled morphisms:** {len(morph_ids)}",
        f"- **Distinct declared carrier symbols:** {len(carriers)}",
        "",
        "---",
        "",
        "## 1. `internal_full` & `heldout_unseen` (`benchmarks/suites.py`)",
        "",
    ]
    for sname, sdata in internal.items():
        lines.append(
            f"- **`{sname}`:** {sdata['total']} tasks ({sdata['synthesize']} synthesize, {sdata['refuse']} refuse) — "
            f"**{len(sdata['issues'])} fairness/missing-resource issue(s)**"
        )
        for iss in sdata["issues"]:
            lines.append(f"  - `{iss['id']}` (expected `{iss['expected']}`): {json.dumps(iss)}")
    lines.extend(["", "---", "", "## 2. `BFCL v3` (Dynamic Per-Task Tool Manifests)", ""])
    if not bfcl.get("available"):
        lines.append("- Cache unavailable locally.")
    else:
        for split, sdata in bfcl["splits"].items():
            s40 = sdata["sample_40"]
            sall = sdata["all_cached"]
            lines.append(f"### Split `{split}` (cached total: {sdata['total_cached']})")
            lines.append(
                f"- **`per_split=40` sample ({s40['checked']}):** schema_errors={len(s40['schema_errors'])}, "
                f"carrier_any_fallbacks={len(s40['carrier_any_fallbacks'])}, enum_loss={len(s40['enum_loss'])}, "
                f"gt_missing_tool={len(s40['gt_missing_tool'])}, gt_missing_param={len(s40['gt_missing_param'])}"
            )
            lines.append(
                f"- **All cached ({sall['checked']}):** schema_errors={len(sall['schema_errors'])}, "
                f"carrier_any_fallbacks={len(sall['carrier_any_fallbacks'])}, enum_loss={len(sall['enum_loss'])}, "
                f"gt_missing_tool={len(sall['gt_missing_tool'])}, gt_missing_param={len(sall['gt_missing_param'])}"
            )
            for label, key in (
                ("Schema errors", "schema_errors"),
                ("Carrier `any`/`object` fallbacks", "carrier_any_fallbacks"),
                ("Lost enums", "enum_loss"),
                ("GT missing tools", "gt_missing_tool"),
                ("GT missing params", "gt_missing_param"),
            ):
                items = sall[key]
                if items:
                    lines.append(f"  - **{label} ({len(items)} total, showing up to 15):** " + ", ".join(f"`{x}`" for x in items[:15]))
            lines.append("")

    lines.extend(["---", "", "## 3. `DS-1000` (All 1,000 Cached Rows)", ""])
    if not ds1000.get("available"):
        lines.append("- Cache unavailable locally.")
    else:
        ds4 = ds1000["default_4lib_summary"]
        lines.append(
            f"- **Default 4 libraries (`Numpy`, `Pandas`, `Matplotlib`, `Sklearn`):** "
            f"{ds4['total']} total | **{ds4['in_domain']}** `in_domain` ({ds4['in_domain']/max(1,ds4['total'])*100:.1f}%) | "
            f"**{ds4['basis_complete']}** `basis_complete` ({ds4['basis_complete']/max(1,ds4['total'])*100:.1f}%)"
        )
        lines.append("")
        lines.append("| Library | Total | `in_domain` | `basis_complete` | Missing-Mod Tasks | Unparseable Ref |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for lib, lv in sorted(ds1000["by_lib"].items()):
            lines.append(
                f"| `{lib}` | {lv['total']} | {lv['in_domain']} | {lv['basis_complete']} | {lv['missing_mod_tasks']} | {lv['unparseable_ref']} |"
            )
        lines.append("")
        lines.append("**Top missing modules across all 1,000 DS-1000 rows:**")
        lines.append(
            ", ".join(f"`{m}` ({c})" for m, c in ds1000["missing_modules_global"][:25]) or "None"
        )
        lines.append("")
        for lib, apis in ds1000["missing_apis_by_lib"].items():
            if not apis:
                continue
            lines.append(f"### Missing APIs/Morphisms inside `in_domain` `{lib}` (top {len(apis)})")
            lines.append("| API Symbol | Tasks Affected | Sample Task IDs |")
            lines.append("| :--- | ---: | :--- |")
            for row_a in apis[:25]:
                lines.append(f"| `{row_a['api']}` | {row_a['count']} | {', '.join(f'`{x}`' for x in row_a['examples'])} |")
            lines.append("")

    lines.extend(["---", "", "## 4. `BigCodeBench` (`v0.1.3`, 300 Cached Rows)", ""])
    if not bcb.get("available"):
        lines.append("- Cache unavailable locally.")
    else:
        tot = bcb["total_rows"]
        lines.append(
            f"- **Total cached:** {tot} | **{bcb['in_domain']}** `in_domain` ({bcb['in_domain']/max(1,tot)*100:.1f}%) | "
            f"**{bcb['basis_complete']}** `basis_complete` ({bcb['basis_complete']/max(1,tot)*100:.1f}%) | "
            f"unparseable refs: {bcb['unparseable_ref']}"
        )
        lines.append("")
        lines.append("**Top missing modules/libraries across BigCodeBench 300:**")
        lines.append(
            ", ".join(f"`{m}` ({c})" for m, c in bcb["missing_modules_top"][:35]) or "None"
        )
        lines.append("")
        if bcb["missing_apis_in_domain_top"]:
            lines.append("### Missing APIs/Morphisms inside `in_domain` BigCodeBench (top 35)")
            lines.append("| API Symbol | Tasks Affected | Sample Task IDs |")
            lines.append("| :--- | ---: | :--- |")
            for row_a in bcb["missing_apis_in_domain_top"][:35]:
                lines.append(f"| `{row_a['api']}` | {row_a['count']} | {', '.join(f'`{x}`' for x in row_a['examples'])} |")
            lines.append("")
        if bcb["sample_in_domain_return_annotations"]:
            lines.append("### Sample `in_domain` Return Annotations (for carrier review)")
            for rh in bcb["sample_in_domain_return_annotations"][:20]:
                lines.append(f"- `{rh}`")
            lines.append("")

    lines.extend(["---", "", "## 5. `multilang` (`benchmarks/multilang_tasks.json`)", ""])
    if not multilang.get("available"):
        lines.append("- Task file unavailable.")
    else:
        lines.append(f"- **Total:** {multilang['total']} | **Fair & verified (Profile-0):** {multilang['fair_ok']}/{multilang['total']}")
        lines.append("")
        lines.append("| Task ID | Language | Expected | Result | Refusal / Error |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for r in multilang["results"]:
            status_s = "OK" if r["ok"] else "FAIL"
            note = str(r["refusal_kind"] or r["error"] or "")[:80]
            lines.append(f"| `{r['id']}` | `{r['language']}` | `{r['expected']}` | **{status_s}** | {note} |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    loaded_tokens, _ = load_universe_import_tokens(MODULES_DIR)
    manifests, carriers, morph_ids, universe_apis = _load_universe_summary()
    internal = _audit_internal_and_heldout(manifests)
    bfcl = _audit_bfcl()
    ds1000 = _audit_ds1000(loaded_tokens, universe_apis)
    bcb = _audit_bigcodebench(loaded_tokens, universe_apis)
    multilang = _audit_multilang()
    md = _render_markdown(manifests, carriers, morph_ids, internal, bfcl, ds1000, bcb, multilang)
    REPORT_PATH.write_text(md, encoding="utf-8")
    print(f"[audit_benchmark_fairness] Wrote {REPORT_PATH} ({len(md)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
