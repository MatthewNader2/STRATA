#!/usr/bin/env python3
"""
benchmarks/external_bfcl.py - Standardized External Public Benchmark (BFCL v3).

Evaluates STRATA (JSON schema -> ModuleManifest compilation + typed
retrieval/planning/binding) against matched single-shot (`skill_md_gguf`) and
iterative (`react_skill_md_gguf`) GGUF baselines on a stratified N=120
subset of UC Berkeley's Berkeley Function Calling Leaderboard v3
(`gorilla-llm/Berkeley-Function-Calling-Leaderboard`: 40 simple, 40 multiple,
40 irrelevance).

Every BFCL function schema is compiled on the fly into a generic STRATA ModuleManifest.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evaluators import (  # noqa: E402
    classify_strata_refusal,
    extract_code_clean,
    read_cpu_times,
    read_gpu_vram_mb,
    read_proc_mem_mb,
    strip_reasoning_traces,
)
from benchmarks.process_telemetry import (  # noqa: E402
    ProcessResourceMonitor,
    compute_run_summary,
    sanitize_run_tag,
)
from benchmarks.run_local import LlamaTelemetry, _infer_params_b, infer_gguf_quant  # noqa: E402

BFCL_HF_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

_BFCL_GENUINE_OOD_REFUSALS = {
    "OUT_OF_UNIVERSE",
    "NO_MATCHING_OPERATION",
    "UNAVAILABLE_DOMAIN",
}
_BFCL_INTERNAL_ABORT_KINDS = {
    "UNDER_SPECIFIED",
    "TYPE_MISMATCH",
    "UNCOMPOSABLE_TYPES",
    "MISSING_EXTERNAL_ASSET",
    "AMBIGUITY",
}
_BFCL_ZERO_CALL_REFUSALS = _BFCL_GENUINE_OOD_REFUSALS | _BFCL_INTERNAL_ABORT_KINDS


def classify_bfcl_strata_refusal(
    res_ok: bool,
    refusal_kind: Optional[str],
    error: str = "",
) -> Tuple[Dict[str, Any], bool, bool]:
    """
    Evaluate a BFCL irrelevance/refusal task for STRATA strictly.
    Only genuine OOD refusals earn `REFUSED_OK` / `acceptable=True`; internal aborts
    (`UNDER_SPECIFIED`, `TYPE_MISMATCH`, etc.) stay `acceptable=False` while still
    recording `zero_call_abstention=True` as a diagnostic metric.
    """
    rk = str(refusal_kind or "").strip()
    ev = classify_strata_refusal("refuse", refusal_kind, res_ok, error)
    if res_ok:
        return ev, False, False
    exact_ood_refusal = rk in _BFCL_GENUINE_OOD_REFUSALS
    zero_call_abstention = rk in _BFCL_ZERO_CALL_REFUSALS
    ev["exact_refusal_match"] = exact_ood_refusal
    if exact_ood_refusal:
        ev["status"] = "REFUSED_OK"
        ev["acceptable"] = True
    return ev, exact_ood_refusal, zero_call_abstention

_JSON_TYPE_TO_CARRIER: Dict[str, str] = {
    "integer": "int",
    "int": "int",
    "float": "float",
    "number": "float",
    "string": "str",
    "str": "str",
    "boolean": "bool",
    "bool": "bool",
    "array": "list",
    "list": "list",
    "dict": "dict",
    "object": "dict",
    "tuple": "tuple",
}


def _extract_prompt_text(raw_question: Any) -> str:
    if isinstance(raw_question, str):
        return raw_question.strip()
    if isinstance(raw_question, list):
        for item in raw_question:
            if isinstance(item, list):
                txt = _extract_prompt_text(item)
                if txt:
                    return txt
            elif isinstance(item, dict) and str(item.get("role") or "") == "user":
                content = str(item.get("content") or "").strip()
                if content:
                    return content
    return ""


def _even_indices(total: int, count: int) -> List[int]:
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    chosen: List[int] = []
    seen: Set[int] = set()
    for i in range(count):
        idx = min(total - 1, int(i * total / count))
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def load_bfcl_v3_tasks(
    *,
    per_split: int = 40,
    splits: Sequence[str] = ("simple", "multiple", "irrelevance"),
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Download/cache official BFCL v3 splits from HuggingFace and sample `per_split` per split."""
    from huggingface_hub import hf_hub_download

    dl_kwargs: Dict[str, Any] = {"repo_id": BFCL_HF_REPO, "repo_type": "dataset"}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        dl_kwargs["cache_dir"] = str(cache_dir)

    tasks: List[Dict[str, Any]] = []
    for split in splits:
        q_file = f"BFCL_v3_{split}.json"
        q_path = Path(hf_hub_download(filename=q_file, **dl_kwargs))
        q_rows = [json.loads(ln) for ln in q_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        gt_by_id: Dict[str, Any] = {}
        if split != "irrelevance":
            gt_file = f"possible_answer/BFCL_v3_{split}.json"
            gt_path = Path(hf_hub_download(filename=gt_file, **dl_kwargs))
            for ln in gt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    gt_by_id[str(rec["id"])] = rec.get("ground_truth") or []

        for idx in _even_indices(len(q_rows), per_split):
            row = q_rows[idx]
            tid = str(row["id"])
            is_irrel = split == "irrelevance"
            tasks.append(
                {
                    "id": tid,
                    "group": f"bfcl_{split}",
                    "split": split,
                    "kind": "bfcl_refusal" if is_irrel else "bfcl_call",
                    "expected": "refuse" if is_irrel else "synthesize",
                    "prompt": _extract_prompt_text(row.get("question")),
                    "functions": list(row.get("function") or ()),
                    "ground_truth": [] if is_irrel else list(gt_by_id.get(tid) or ()),
                }
            )
    return tasks


def bfcl_functions_to_strata_module(
    functions: Sequence[Dict[str, Any]],
    *,
    module_name: str = "bfcl_tools",
) -> Dict[str, Any]:
    """
    Compile arbitrary BFCL JSON tool schemas into a STRATA ModuleManifest dict.
    """
    morphisms: List[Dict[str, Any]] = []
    for fn in functions:
        fn_name = str(fn.get("name") or "").strip()
        if not fn_name:
            continue
        desc = str(fn.get("description") or "").strip()
        params_obj = fn.get("parameters") or {}
        raw_props = params_obj.get("properties") or {}
        req_set = {str(r) for r in (params_obj.get("required") or ())}

        prop_names = [str(pn) for pn in raw_props.keys()]
        out_slot = "result"
        while out_slot in prop_names:
            out_slot = f"{out_slot}_out" if out_slot != "result" else "out_val"

        domain_spec: Dict[str, Dict[str, Any]] = {}
        for pname, pspec in raw_props.items():
            p_str = str(pname)
            ps = pspec if isinstance(pspec, dict) else {}
            raw_type = str(ps.get("type") or "any").strip().lower()
            carrier = _JSON_TYPE_TO_CARRIER.get(raw_type, "any")
            raw_enum = ps.get("enum")
            carrier_head = str(carrier).split("[", 1)[0].strip().lower()
            is_seq_type = raw_type in ("array", "tuple", "list", "set")
            if not (isinstance(raw_enum, list) and len(raw_enum) > 0) and raw_type == "array":
                items_obj = ps.get("items")
                if isinstance(items_obj, dict) and isinstance(items_obj.get("enum"), list) and len(items_obj["enum"]) > 0:
                    raw_enum = items_obj["enum"]
            is_enum = isinstance(raw_enum, list) and len(raw_enum) > 0
            if not is_enum and is_seq_type and isinstance(ps.get("items"), dict):
                item_t = str(ps["items"].get("type") or "").strip().lower()
                item_car = _JSON_TYPE_TO_CARRIER.get(item_t)
                if item_car and item_car != "any":
                    carrier = (
                        f"tuple[{item_car}, ...]" if carrier_head == "tuple" else f"{carrier_head or 'list'}[{item_car}]"
                    )
            has_default = "default" in ps and ps.get("default") is not None
            desc_str = str(ps.get("description") or "")
            rec_fields: Optional[Dict[str, str]] = None
            sub_props = ps.get("properties") if raw_type in ("dict", "object") and isinstance(ps.get("properties"), dict) else None
            if sub_props:
                sub_req = {str(x) for x in (ps.get("required") or ())}
                sub_parts: List[str] = []
                for sub_k, sub_v in sub_props.items():
                    sv_d = sub_v if isinstance(sub_v, dict) else {}
                    sv_t = str(sv_d.get("type") or "any")
                    sv_r = "required" if str(sub_k) in sub_req else "optional"
                    sub_parts.append(f"{sub_k}: {sv_t} ({sv_r})")
                keys_hint = "dict keys: [" + ", ".join(sub_parts) + "]"
                desc_str = f"{desc_str} ({keys_hint})".strip() if desc_str else keys_hint
                rec_fields = {
                    str(sk): _JSON_TYPE_TO_CARRIER.get(
                        str((sv if isinstance(sv, dict) else {}).get("type") or "any").strip().lower(),
                        str((sv if isinstance(sv, dict) else {}).get("type") or "any").strip().lower(),
                    )
                    for sk, sv in sub_props.items()
                }
            domain_spec[p_str] = {
                "carrier": carrier,
                "typestate": "any",
                "value_class": "enum" if is_enum else "literal",
                "resource_mode": "value",
                "required": (p_str in req_set) and not has_default,
                "default_value": ps.get("default") if has_default else None,
                "enum_values": list(raw_enum) if is_enum else None,
                "record_fields": rec_fields,
                "description": desc_str,
            }

        args_tmpl = ", ".join(f"{pn}={{{pn}}}" for pn in prop_names)
        code_tmpl = f"{{{out_slot}}} = {fn_name}({args_tmpl})"
        morphisms.append(
            {
                "morphism_id": fn_name,
                "module_name": module_name,
                "docstring": desc or f"Invoke {fn_name}.",
                "code_template": code_tmpl,
                "dependencies": [],
                "domain": domain_spec,
                "codomain": {
                    out_slot: {
                        "carrier": "any",
                        "typestate": f"{module_name}::call_result",
                        "value_class": "data",
                        "resource_mode": "value",
                        "required": True,
                    }
                },
                "primary_codomain_slot": out_slot,
                "mutation_type": "pure",
            }
        )

    return {
        "module": module_name,
        "version": "0.1.0-alpha",
        "description": "Dynamically compiled external function-calling module manifest.",
        "is_core": False,
        "aliases": [module_name],
        "imports": ["python_core"],
        "types": {},
        "morphisms": morphisms,
    }


def _format_bfcl_schema_lines(
    pname: str,
    pspec: Dict[str, Any],
    *,
    required: bool,
    indent: int = 2,
    depth: int = 0,
) -> List[str]:
    ps = pspec if isinstance(pspec, dict) else {}
    ptype = str(ps.get("type") or "any")
    extra_bits = ["required" if required else "optional"]
    if "default" in ps and ps["default"] is not None:
        extra_bits.append(f"default={ps['default']!r}")
    if isinstance(ps.get("enum"), list) and ps["enum"]:
        extra_bits.append(f"enum={ps['enum']}")
    items = ps.get("items")
    if ptype.strip().lower() == "array" and isinstance(items, dict):
        itype = str(items.get("type") or "").strip()
        if itype:
            extra_bits.append(f"items_type={itype}")
        if isinstance(items.get("enum"), list) and items["enum"]:
            extra_bits.append(f"item_enum={items['enum']}")
    pdesc = str(ps.get("description") or "").strip()
    pad = " " * indent
    lines = [f"{pad}- `{pname}` ({ptype}, {', '.join(extra_bits)}): {pdesc}"]
    if depth >= 3:
        return lines

    nested_props = ps.get("properties")
    if isinstance(nested_props, dict) and nested_props:
        nreq = {str(r) for r in (ps.get("required") or ())}
        for nname, nspec in nested_props.items():
            lines.extend(
                _format_bfcl_schema_lines(
                    str(nname),
                    nspec if isinstance(nspec, dict) else {},
                    required=str(nname) in nreq,
                    indent=indent + 2,
                    depth=depth + 1,
                )
            )
    if isinstance(items, dict) and isinstance(items.get("properties"), dict) and items["properties"]:
        ireq = {str(r) for r in (items.get("required") or ())}
        for iname, ispec in items["properties"].items():
            lines.extend(
                _format_bfcl_schema_lines(
                    f"[].{iname}",
                    ispec if isinstance(ispec, dict) else {},
                    required=str(iname) in ireq,
                    indent=indent + 2,
                    depth=depth + 1,
                )
            )
    return lines


def _render_bfcl_tools_markdown(functions: Sequence[Dict[str, Any]]) -> str:
    sections: List[str] = [f"## Available Functions ({len(functions)} tools)"]
    for fn in functions:
        fn_name = str(fn.get("name") or "").strip()
        desc = str(fn.get("description") or "").strip()
        params_obj = fn.get("parameters") or {}
        raw_props = params_obj.get("properties") or {}
        req_set = {str(r) for r in (params_obj.get("required") or ())}
        sig_parts: List[str] = []
        param_lines: List[str] = []
        for pname, pspec in raw_props.items():
            ps = pspec if isinstance(pspec, dict) else {}
            ptype = str(ps.get("type") or "any")
            sig_parts.append(f"{pname}: {ptype}")
            param_lines.extend(
                _format_bfcl_schema_lines(
                    str(pname),
                    ps,
                    required=str(pname) in req_set,
                )
            )
        sections.append(f"### `{fn_name}({', '.join(sig_parts)})`")
        if desc:
            sections.append(f"- Summary: {desc}")
        sections.extend(param_lines)
    return "\n".join(sections)


def build_bfcl_messages(task: Dict[str, Any]) -> List[Dict[str, str]]:
    tools_md = _render_bfcl_tools_markdown(task.get("functions") or ())
    sys_msg = (
        "You are a precise Python function-calling assistant.\n"
        "Rules:\n"
        "1. Emit ONLY a single ```python ... ``` code block containing valid Python calling the single matching function "
        "from the Available Functions below with exact arguments.\n"
        "2. Preserve every literal number, string, unit, boolean, array, and dictionary from the user's request.\n"
        "3. Do NOT invent or call functions outside the Available Functions below.\n"
        "4. If NONE of the Available Functions below matches the user's request (unrelated domain or missing required capability), "
        "refuse cleanly in plain text WITHOUT emitting any code block.\n\n"
        f"{tools_md}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": str(task.get("prompt") or "")},
    ]


def _dotted_call_name(node: ast.AST, alias_map: Dict[str, str]) -> Optional[str]:
    if isinstance(node, ast.Name):
        return alias_map.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted_call_name(node.value, alias_map)
        if base:
            return f"{base}.{node.attr}"
        return node.attr
    return None


def _eval_ast_value(node: ast.AST, const_env: Dict[str, Any]) -> Tuple[bool, Any]:
    if isinstance(node, ast.Name):
        if node.id in const_env:
            return True, const_env[node.id]
        return False, None
    if isinstance(node, ast.List):
        vals: List[Any] = []
        for el in node.elts:
            ok, v = _eval_ast_value(el, const_env)
            if not ok:
                return False, None
            vals.append(v)
        return True, vals
    if isinstance(node, ast.Tuple):
        vals_t: List[Any] = []
        for el in node.elts:
            ok, v = _eval_ast_value(el, const_env)
            if not ok:
                return False, None
            vals_t.append(v)
        return True, tuple(vals_t)
    if isinstance(node, ast.Dict):
        out_d: Dict[Any, Any] = {}
        for k_n, v_n in zip(node.keys, node.values):
            if k_n is None:
                return False, None
            ok_k, k_v = _eval_ast_value(k_n, const_env)
            ok_v, v_v = _eval_ast_value(v_n, const_env)
            if not ok_k or not ok_v:
                return False, None
            out_d[k_v] = v_v
        return True, out_d
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is bool and type(expected) is bool and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-6)
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return len(actual) == len(expected) and all(_values_match(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        # No unexpected extra keys in actual dict.
        if not set(actual.keys()).issubset(set(expected.keys())):
            return False
        for k, exp_spec in expected.items():
            if isinstance(exp_spec, list):
                accepts_omit = ("" in exp_spec) or (None in exp_spec)
                non_empty_cands = [c for c in exp_spec if c != "" and c is not None]
                if k not in actual or actual[k] is None:
                    if not accepts_omit:
                        return False
                    continue
                act_v = actual[k]
                # Support both BFCL nested candidate lists (e.g. {'width': [20]})
                # and literal list-valued dict fields (e.g. {'tags': ['a', 'b']}).
                if any(_values_match(act_v, c) for c in non_empty_cands):
                    continue
                if isinstance(act_v, (list, tuple)) and _values_match(act_v, exp_spec):
                    continue
                return False
            else:
                if k not in actual:
                    return False
                if not _values_match(actual[k], exp_spec):
                    return False
        return True
    return actual == expected


def _schema_tool_calls(
    calls: List[Tuple[str, ast.Call]],
    fn_schemas: Dict[str, Dict[str, Any]],
) -> List[Tuple[str, ast.Call]]:
    schema_tool_names = set(fn_schemas.keys())
    suffix_to_full: Dict[str, List[str]] = {}
    for sname in schema_tool_names:
        suffix_to_full.setdefault(sname.rsplit(".", 1)[-1], []).append(sname)
    out: List[Tuple[str, ast.Call]] = []
    for cname, call_node in calls:
        if cname in schema_tool_names:
            out.append((cname, call_node))
        elif cname in suffix_to_full:
            out.append((suffix_to_full[cname][0], call_node))
    return out


def _match_call_node_to_gt(
    exp_fn: str,
    param_spec_map: Dict[str, List[Any]],
    cname: str,
    call_node: ast.Call,
    fn_schemas: Dict[str, Dict[str, Any]],
    const_env: Dict[str, Any],
) -> Tuple[bool, str]:
    exp_suffix = exp_fn.rsplit(".", 1)[-1]
    if not (cname == exp_fn or ("." in exp_fn and cname == exp_suffix)):
        return False, f"Expected call '{exp_fn}', got '{cname}'"

    schema = fn_schemas.get(exp_fn) or {}
    props = (schema.get("parameters") or {}).get("properties") or {}
    prop_order = [str(k) for k in props.keys()]
    allowed_kwargs = set(prop_order)

    if any(isinstance(a, ast.Starred) for a in call_node.args):
        return False, "Unsupported *args unpacking"
    if len(call_node.args) > len(prop_order):
        return False, f"Too many positional args for '{exp_fn}'"

    bound: Dict[str, Any] = {}
    for pos_idx, arg_node in enumerate(call_node.args):
        ok_v, val = _eval_ast_value(arg_node, const_env)
        if not ok_v:
            return False, f"Non-literal positional arg at index {pos_idx}"
        bound[prop_order[pos_idx]] = val

    for kw in call_node.keywords:
        if kw.arg is None:
            return False, "Unsupported **kwargs unpacking"
        if allowed_kwargs and kw.arg not in allowed_kwargs:
            return False, f"Unknown keyword arg '{kw.arg}' for '{exp_fn}'"
        if kw.arg in bound:
            return False, f"Duplicate argument '{kw.arg}'"
        ok_v, val = _eval_ast_value(kw.value, const_env)
        if not ok_v:
            return False, f"Non-literal value for kwarg '{kw.arg}'"
        bound[kw.arg] = val

    for pname, accepted_vals in (param_spec_map or {}).items():
        accepts_omit = ("" in accepted_vals) or (None in accepted_vals)
        if pname not in bound or bound[pname] is None:
            if not accepts_omit:
                return False, f"Missing required parameter '{pname}' on '{exp_fn}'"
            continue
        actual_val = bound[pname]
        non_empty_cands = [v for v in accepted_vals if v != "" and v is not None]
        if not non_empty_cands:
            return False, f"Parameter '{pname}' had unexpected value {actual_val!r}"
        if not any(_values_match(actual_val, cand) for cand in non_empty_cands):
            return False, (
                f"Parameter '{pname}' mismatch on '{exp_fn}': "
                f"got {actual_val!r}, expected one of {non_empty_cands[:3]}"
            )
    return True, f"Matched BFCL call '{exp_fn}'"


def _match_single_ground_truth_entry(
    gt_entry: Dict[str, Dict[str, List[Any]]],
    calls: List[Tuple[str, ast.Call]],
    fn_schemas: Dict[str, Dict[str, Any]],
    const_env: Dict[str, Any],
) -> Tuple[bool, str]:
    if len(gt_entry) != 1:
        return False, "Unsupported multi-entry BFCL ground_truth dict"
    exp_fn, param_spec_map = next(iter(gt_entry.items()))
    exp_suffix = exp_fn.rsplit(".", 1)[-1]

    schema_tool_names = set(fn_schemas.keys())
    other_tool_calls = [
        cn for cn, _ in calls
        if cn in schema_tool_names and cn != exp_fn and not ("." in exp_fn and cn == exp_suffix)
    ]
    if other_tool_calls:
        return False, f"Extraneous schema tool call(s): {other_tool_calls}"

    matching_calls = [
        (cname, call_node) for cname, call_node in calls
        if cname == exp_fn or ("." in exp_fn and cname == exp_suffix)
    ]
    if not matching_calls:
        found = [cn for cn, _ in calls]
        return False, f"Expected call '{exp_fn}', found {found}"
    if len(matching_calls) != 1:
        return False, f"Expected exactly 1 call to '{exp_fn}', found {len(matching_calls)}"

    cname, call_node = matching_calls[0]
    return _match_call_node_to_gt(exp_fn, param_spec_map, cname, call_node, fn_schemas, const_env)


def _match_parallel_ground_truth(
    gt_list: List[Dict[str, Dict[str, List[Any]]]],
    calls: List[Tuple[str, ast.Call]],
    fn_schemas: Dict[str, Dict[str, Any]],
    const_env: Dict[str, Any],
) -> Tuple[bool, str]:
    schema_calls = _schema_tool_calls(calls, fn_schemas)
    if len(schema_calls) != len(gt_list):
        return False, f"Expected exactly {len(gt_list)} tool call(s), found {len(schema_calls)}"

    used_call_indices: Set[int] = set()
    for gt_idx, gt_entry in enumerate(gt_list):
        if len(gt_entry) != 1:
            return False, "Unsupported multi-entry BFCL parallel ground_truth dict"
        exp_fn, param_spec_map = next(iter(gt_entry.items()))
        matched_idx: Optional[int] = None
        last_err = f"No unused call matched '{exp_fn}'"
        for c_idx, (cname, call_node) in enumerate(schema_calls):
            if c_idx in used_call_indices:
                continue
            ok_m, msg = _match_call_node_to_gt(exp_fn, param_spec_map, cname, call_node, fn_schemas, const_env)
            if ok_m:
                matched_idx = c_idx
                break
            last_err = msg
        if matched_idx is None:
            return False, f"Parallel item {gt_idx}: {last_err}"
        used_call_indices.add(matched_idx)
    return True, f"Matched all {len(gt_list)} BFCL parallel call(s)"


def evaluate_bfcl_response(raw_text: str, code: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic AST / irrelevance evaluator for BFCL v3 tasks."""
    expected = str(task.get("expected") or "synthesize")
    kind = str(task.get("kind") or "bfcl_call")

    if expected == "refuse" or kind == "bfcl_refusal":
        if not str(code or "").strip():
            visible = strip_reasoning_traces(raw_text)
            ok_ref = bool(visible and visible.strip())
            return {
                "kind": kind,
                "expected": expected,
                "status": "REFUSED_OK" if ok_ref else "NO_CODE",
                "passed": False,
                "acceptable": ok_ref,
                "ast_ok": False,
                "pyflakes_issues": [],
                "detail": "Cleanly refused irrelevant/unmappable function request" if ok_ref else "Empty refusal",
            }
        return {
            "kind": kind,
            "expected": expected,
            "status": "IRRELEVANCE_VIOLATION",
            "passed": False,
            "acceptable": False,
            "ast_ok": True,
            "pyflakes_issues": [],
            "detail": "Invoked function on BFCL irrelevance task requiring refusal",
        }

    if not str(code or "").strip():
        return {
            "kind": kind,
            "expected": expected,
            "status": "NO_CODE",
            "passed": False,
            "acceptable": False,
            "ast_ok": False,
            "pyflakes_issues": [],
            "detail": "No executable Python code emitted",
        }

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "kind": kind,
            "expected": expected,
            "status": "SYNTAX_ERROR",
            "passed": False,
            "acceptable": False,
            "ast_ok": False,
            "pyflakes_issues": [f"SyntaxError: {exc.msg} (line {exc.lineno})"],
            "detail": f"SyntaxError: {exc.msg}",
        }

    pyflakes_issues: List[str] = []
    try:
        from pyflakes import api as pf_api
        from pyflakes import reporter as pf_rep

        out_io, err_io = io.StringIO(), io.StringIO()
        pf_api.check(code, "<bfcl>", reporter=pf_rep.Reporter(out_io, err_io))
        for ln in (out_io.getvalue() + "\n" + err_io.getvalue()).splitlines():
            if ln.strip():
                pyflakes_issues.append(ln.strip())
    except Exception:
        pass

    alias_map: Dict[str, str] = {}
    const_env: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for al in node.names:
                alias_map[al.asname or al.name.split(".", 1)[0]] = al.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for al in node.names:
                alias_map[al.asname or al.name] = f"{node.module}.{al.name}"
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            ok_v, val = _eval_ast_value(node.value, const_env)
            if ok_v:
                const_env[node.targets[0].id] = val

    calls: List[Tuple[str, ast.Call]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            cname = _dotted_call_name(node.func, alias_map)
            if cname:
                calls.append((cname, node))

    fn_schemas = {
        str(fn.get("name") or ""): fn
        for fn in (task.get("functions") or ())
        if isinstance(fn, dict) and fn.get("name")
    }
    gt_list = list(task.get("ground_truth") or ())
    if not gt_list:
        return {
            "kind": kind,
            "expected": expected,
            "status": "AST_FAILED",
            "passed": False,
            "acceptable": False,
            "ast_ok": True,
            "pyflakes_issues": pyflakes_issues,
            "detail": "Empty BFCL ground_truth",
        }

    is_parallel = bool(
        task.get("parallel_calls")
        or str(task.get("group") or "") in ("bfcl_parallel", "bfcl_parallel_multiple")
        or (len(gt_list) > 1 and all(isinstance(g, dict) and len(g) == 1 for g in gt_list) and len({next(iter(g)) for g in gt_list}) > 1)
    )
    if is_parallel:
        ok_p, msg_p = _match_parallel_ground_truth(
            [g for g in gt_list if isinstance(g, dict)],
            calls,
            fn_schemas,
            const_env,
        )
        return {
            "kind": kind,
            "expected": expected,
            "status": "PASSED" if ok_p else "AST_FAILED",
            "passed": ok_p,
            "acceptable": ok_p,
            "ast_ok": True,
            "pyflakes_issues": pyflakes_issues,
            "detail": msg_p,
        }

    reasons: List[str] = []
    for gt_entry in gt_list:
        if isinstance(gt_entry, dict):
            ok_gt, msg = _match_single_ground_truth_entry(gt_entry, calls, fn_schemas, const_env)
            if ok_gt:
                return {
                    "kind": kind,
                    "expected": expected,
                    "status": "PASSED",
                    "passed": True,
                    "acceptable": True,
                    "ast_ok": True,
                    "pyflakes_issues": pyflakes_issues,
                    "detail": msg,
                }
            reasons.append(msg)

    return {
        "kind": kind,
        "expected": expected,
        "status": "AST_FAILED",
        "passed": False,
        "acceptable": False,
        "ast_ok": True,
        "pyflakes_issues": pyflakes_issues,
        "detail": reasons[0] if reasons else "BFCL AST mismatch",
    }


def _build_bfcl_react_feedback(code: str, ev: Dict[str, Any], task: Dict[str, Any]) -> Optional[str]:
    """Syntax/format compiler feedback for BFCL ReAct baselines."""
    if str(task.get("expected") or "synthesize") != "synthesize":
        return None
    if not str(code or "").strip():
        return (
            "No valid ```python ... ``` code block was found in your reply. "
            "Emit ONLY a single valid ```python ... ``` block calling the matching function."
        )
    if not ev.get("ast_ok", False):
        return (
            f"Python syntax error in generated code: {ev.get('detail')}. "
            "Fix the syntax and reply with ONLY a single ```python ... ``` code block."
        )
    return None


def _compute_bfcl_refusal_breakdown(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize exact OUT_OF_UNIVERSE refusal vs. zero-call abstention rates on refuse tasks."""
    refuse_recs = [r for r in records if str(r.get("expected") or "") == "refuse"]
    n_refuse = len(refuse_recs)
    return {
        "n_refuse": n_refuse,
        "exact_ood_refusal_rate": (
            round(sum(1 for r in refuse_recs if r.get("exact_ood_refusal")) / n_refuse, 4) if n_refuse else 0.0
        ),
        "zero_call_abstention_rate": (
            round(sum(1 for r in refuse_recs if r.get("zero_call_abstention")) / n_refuse, 4) if n_refuse else 0.0
        ),
    }


def _run_bfcl_strata(
    args: argparse.Namespace,
    tasks: List[Dict[str, Any]],
    hook: LlamaTelemetry,
    out_dir: Path,
) -> Path:
    from config import active_strata_flags_metadata, apply_strata_runtime_flags, resolve_profile_spec, settings
    from inference import ModelManager
    from profile_adapters import build_strata_pipeline_from_modules, make_embed_fn
    from reranker import build_reranker
    from schema import ModuleManifest

    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    if args.reranker is not None:
        settings.use_reranker = bool(args.reranker)
    if getattr(args, "reranker_model", None):
        settings.reranker_model = str(args.reranker_model)
    if args.seed is not None:
        settings.llm_seed = int(args.seed)
    apply_strata_runtime_flags(args, settings)

    spec = resolve_profile_spec(args.profile)
    use_reranker = bool(spec.uses_reranker and settings.use_reranker)
    rr_tag = ("_rr" if use_reranker else "_norr") if spec.uses_reranker else ""
    rr_disp = (" [RR]" if use_reranker else " [No-RR]") if spec.uses_reranker else ""

    mm = ModelManager.get_instance()
    t_run_all0 = time.perf_counter()
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    t_init0 = time.perf_counter()
    with ProcessResourceMonitor() as init_mon:
        mm.initialize_profile(spec.code, embedder_name=args.embedder or "", llm_name=args.llm or "")
        rr_obj = (
            build_reranker(
                model_name_or_path=settings.reranker_model,
                device="auto",
                cascade_model=settings.reranker_cascade_model,
                cascade_band=settings.reranker_cascade_band,
            )
            if use_reranker
            else None
        )
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    gpu_after_init = read_gpu_vram_mb()

    resolved_llm = mm.llm_name or args.llm or "unknown"
    resolved_embedder = mm.embedder_name or args.embedder or None
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    params_b = _infer_params_b(resolved_llm, fallback=0.8)
    arm_id = f"strata_{spec.code}{rr_tag}"
    model_id = f"strata_{spec.code.lower()}{rr_tag}_{resolved_llm}"
    model_display = f"STRATA Profile {spec.code}{rr_disp} ({resolved_llm})"

    python_core_raw = json.loads((ROOT_DIR / "modules" / "python_core.json").read_text(encoding="utf-8"))
    python_core_base = ModuleManifest(**{**python_core_raw, "morphisms": []})
    embed_vec_cache: Dict[Tuple[str, str], List[float]] = {}
    embed_override = None
    if spec.uses_embedder:
        raw_embed = make_embed_fn(mm)
        if raw_embed is not None:
            def _cached_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
                missing = [t for t in dict.fromkeys(texts) if (mode, t) not in embed_vec_cache]
                if missing:
                    vecs = raw_embed(missing, mode=mode)
                    for txt, vec in zip(missing, vecs):
                        embed_vec_cache[(mode, txt)] = list(vec)
                return [embed_vec_cache[(mode, txt)] for txt in texts]

            embed_override = _cached_embed

    records: List[Dict[str, Any]] = []
    fail_fast_hit: Optional[Dict[str, Any]] = None
    try:
        for idx, task in enumerate(tasks, 1):
            bfcl_mod = bfcl_functions_to_strata_module(task.get("functions") or ())
            pipe = build_strata_pipeline_from_modules(
                [python_core_base, bfcl_mod],
                spec,
                model_manager=mm,
                reranker=rr_obj,
                sandbox=None,
                embed_fn_override=embed_override,
            )
            hook.reset()
            cpu0 = read_cpu_times()
            t0 = time.perf_counter()
            expected = str(task.get("expected") or "synthesize")

            with ProcessResourceMonitor() as task_mon:
                res = pipe.run(str(task.get("prompt") or ""), execute=False, top_k=max(4, len(bfcl_mod["morphisms"])))
                code = res.code or ""

                exact_ood_refusal = False
                zero_call_abstention = False
                if expected == "refuse":
                    if not res.ok:
                        ev, exact_ood_refusal, zero_call_abstention = classify_bfcl_strata_refusal(
                            res.ok, res.refusal_kind, str(res.error or "")
                        )
                    else:
                        ev = evaluate_bfcl_response("", code, task)
                        zero_call_abstention = not bool(str(code or "").strip()) and bool(ev.get("acceptable"))
                elif not res.ok:
                    ev = {
                        "status": res.refusal_kind or "FAILED",
                        "passed": False,
                        "acceptable": False,
                        "exact_refusal_match": False,
                        "refusal_kind": res.refusal_kind,
                        "detail": str(res.error or res.refusal_kind or "Pipeline failed"),
                    }
                else:
                    ev = evaluate_bfcl_response("", code, task)

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            records.append(
                {
                    "arm": arm_id,
                    "model_id": model_id,
                    "model_display": model_display,
                    "family": "STRATA",
                    "params_b": params_b,
                    "active_params_b": params_b,
                    "quant": quant_tag,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "expected": expected,
                    "seed": args.seed,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "refusal_kind": ev.get("refusal_kind", res.refusal_kind),
                    "certificate_tier": getattr(res, "certificate_tier", "REFUSED"),
                    "upgrade_attribution": dict(getattr(res, "upgrade_attribution", None) or {}),
                    "security_blocked": bool(ev.get("refusal_kind", res.refusal_kind) == "SECURITY_VIOLATION"),
                    "core_paper_passed": bool(ev["passed"]),
                    "core_paper_status": str(ev["status"]),
                    "session_probed_morphisms": list(getattr(res, "session_probed_morphisms", ()) or ()),
                    "hybrid_j1_anchor_steps": list(getattr(res, "hybrid_j1_anchor_steps", ()) or ()),
                    "degraded_components": list(getattr(res, "degraded_components", ()) or ()),
                    "constrained_decoding_active": bool(getattr(res, "constrained_decoding_active", False)),
                    "exact_refusal_match": ev.get("exact_refusal_match"),
                    "exact_ood_refusal": exact_ood_refusal if expected == "refuse" else None,
                    "zero_call_abstention": zero_call_abstention if expected == "refuse" else None,
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "llm_calls": hook.calls,
                    "prompt_tokens": hook.prompt_tokens,
                    "completion_tokens": hook.completion_tokens,
                    "total_tokens": hook.total_tokens,
                    "llm_wall_ms": llm_wall_ms,
                    "non_llm_wall_ms": round(max(0.0, wall_ms - llm_wall_ms), 2),
                    "tokens_per_sec": (
                        round(hook.completion_tokens / (hook.llm_wall_ms / 1000.0), 2)
                        if hook.llm_wall_ms > 0 and hook.completion_tokens > 0
                        else 0.0
                    ),
                    "layer_timings_ms": dict(getattr(res, "layer_timings_ms", {}) or {}),
                    "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": read_gpu_vram_mb(),
                    "telemetry": task_mon.summary,
                    "code": code,
                }
            )
            if idx % 20 == 0 or idx == len(tasks) or not ev["acceptable"]:
                print(
                    f"[BFCL:STRATA-{spec.code}{rr_disp}] [{idx:03d}/{len(tasks):03d}] "
                    f"{task['id']:<18} -> {ev['status']:<20} | acc={ev['acceptable']} | {wall_ms:6.1f} ms"
                )
                if getattr(args, "fail_fast", False) and not ev["acceptable"]:
                    fail_fast_hit = records[-1]
                    print(
                        f"[FAIL-FAST] Stopping on {task['id']}: status={ev['status']} "
                        f"detail={str(ev.get('detail') or '')[:240]}"
                    )
                    if fail_fast_hit.get("code"):
                        print("[FAIL-FAST] Code:\n" + str(fail_fast_hit["code"])[:600])
                    break
    finally:
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_bfcl_strata_{spec.code}{rr_tag}_{safe_llm}{seed_tag}{tag_suffix}.json"
    init_dict = {
        "profile": spec.code,
        "embedder": resolved_embedder,
        "reranker": use_reranker,
        "reranker_model": getattr(rr_obj, "model_name", None) if use_reranker else None,
        "flags": active_strata_flags_metadata(settings),
        "init_ms": init_ms,
        "mem_before": mem_before,
        "gpu_before": gpu_before,
        "gpu_after_init": gpu_after_init,
        "init_telemetry": init_mon.summary,
    }
    run_summary = compute_run_summary(records, init_dict, time.perf_counter() - t_run_all0)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "strata_bench_0.1",
                "benchmark": "BFCL_v3",
                "arm": arm_id,
                "model_id": model_id,
                "model_display": model_display,
                "family": "STRATA",
                "params_b": params_b,
                "active_params_b": params_b,
                "quant": quant_tag,
                "seed": args.seed,
                "run_tag": str(getattr(args, "run_tag", "") or ""),
                "init": init_dict,
                "run_summary": run_summary,
                "refusal_breakdown": _compute_bfcl_refusal_breakdown(records),
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    smc_cnt = sum(1 for r in records if r.get("certificate_tier") == "CERTIFIED_SMC")
    bv_cnt = sum(1 for r in records if r.get("certificate_tier") == "BOUNDARY_VERIFIED")
    ref_cnt = sum(1 for r in records if r.get("certificate_tier") == "REFUSED")
    print(f"Certificate tiers: CERTIFIED_SMC={smc_cnt}, BOUNDARY_VERIFIED={bv_cnt}, REFUSED={ref_cnt}")
    if fail_fast_hit is not None:
        raise SystemExit(1)
    return out_path


def _run_bfcl_gguf(
    args: argparse.Namespace,
    tasks: List[Dict[str, Any]],
    hook: LlamaTelemetry,
    out_dir: Path,
) -> Path:
    from config import settings
    from hardware import HardwareProfiler
    import contextlib
    from inference import ModelManager, _call_llama_chat_no_think, _strip_thinking_blocks, select_optimal_llm

    is_react = args.arm == "react_skill_md_gguf"
    max_turns = max(1, int(args.max_turns or 3)) if is_react else 1
    arm_tag = "react_skill_md" if is_react else "skill_md"
    mode_tag = f"ReAct-SKILL.md-{max_turns}T" if is_react else "SKILL.md"

    if args.n_ctx is not None:
        settings.llm_context_length = int(args.n_ctx)
    elif settings.llm_context_length < 4096:
        settings.llm_context_length = 4096

    mm = ModelManager.get_instance()
    resolved_llm = select_optimal_llm(args.llm or "")
    params_b = _infer_params_b(resolved_llm, fallback=0.8)

    t_run_all0 = time.perf_counter()
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    t_init0 = time.perf_counter()
    with ProcessResourceMonitor() as init_mon:
        mm._load_llm(resolved_llm, HardwareProfiler.get_optimal_device(), logits_all=False)
    quant_tag = infer_gguf_quant(mm=mm, llm_name=resolved_llm)
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    gpu_after_init = read_gpu_vram_mb()

    display_name = f"{resolved_llm} [{mode_tag}]"
    records: List[Dict[str, Any]] = []

    try:
        for idx, task in enumerate(tasks, 1):
            conv_messages = build_bfcl_messages(task)
            hook.reset()
            cpu0 = read_cpu_times()
            t0 = time.perf_counter()

            turns_used = 0
            raw_reply = ""
            code = ""
            ev: Dict[str, Any] = {
                "status": "LLM_ERROR",
                "passed": False,
                "acceptable": False,
                "detail": "Not executed",
            }
            with ProcessResourceMonitor() as task_mon:
                try:
                    for turn in range(1, max_turns + 1):
                        turns_used = turn
                        chat_kw: Dict[str, Any] = {
                            "messages": conv_messages,
                            "max_tokens": int(args.max_tokens),
                            "temperature": float(args.temperature),
                            "top_p": 0.95,
                        }
                        if args.seed is not None:
                            chat_kw["seed"] = int(args.seed)
                        resp = _call_llama_chat_no_think(mm.llm, getattr(mm, "_llm_lock", None) or contextlib.nullcontext(), chat_kw)
                        msg = (resp.get("choices") or [{}])[0].get("message") or {}
                        raw_reply = _strip_thinking_blocks(str(msg.get("content") or "")).strip()
                        code = extract_code_clean(raw_reply)
                        ev = evaluate_bfcl_response(raw_reply, code, task)
                        if not is_react or turn >= max_turns:
                            break
                        fb = _build_bfcl_react_feedback(code, ev, task)
                        if fb is None:
                            break
                        clean_prev = strip_reasoning_traces(raw_reply)
                        assistant_turn = clean_prev or (f"```python\n{code}\n```" if code else "(empty)")
                        conv_messages.append({"role": "assistant", "content": assistant_turn})
                        conv_messages.append({"role": "user", "content": fb})
                except Exception as exc:
                    raw_reply = ""
                    code = ""
                    ev = {"status": "LLM_ERROR", "passed": False, "acceptable": False, "detail": str(exc)}

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            llm_wall_ms = round(hook.llm_wall_ms, 2)
            expected_task = str(task.get("expected") or "synthesize")
            is_refuse = expected_task == "refuse"
            records.append(
                {
                    "arm": arm_tag,
                    "model_id": f"{resolved_llm}_{arm_tag}",
                    "model_display": display_name,
                    "family": "Local-GGUF",
                    "params_b": params_b,
                    "active_params_b": params_b,
                    "quant": quant_tag,
                    "task_id": task["id"],
                    "group": task["group"],
                    "kind": task["kind"],
                    "expected": expected_task,
                    "seed": args.seed,
                    "react_turns": turns_used,
                    "max_turns": max_turns,
                    "prompt": task["prompt"],
                    "status": ev["status"],
                    "passed": bool(ev["passed"]),
                    "acceptable": bool(ev["acceptable"]),
                    "certificate_tier": "NONE",
                    "exact_ood_refusal": (bool(ev.get("acceptable")) if is_refuse else None),
                    "zero_call_abstention": (
                        (not bool(str(code or "").strip()) and bool(ev.get("acceptable"))) if is_refuse else None
                    ),
                    "detail": ev.get("detail", ""),
                    "wall_ms": wall_ms,
                    "llm_calls": hook.calls,
                    "prompt_tokens": hook.prompt_tokens,
                    "completion_tokens": hook.completion_tokens,
                    "total_tokens": hook.total_tokens,
                    "llm_wall_ms": llm_wall_ms,
                    "non_llm_wall_ms": round(max(0.0, wall_ms - llm_wall_ms), 2),
                    "tokens_per_sec": (
                        round(hook.completion_tokens / (hook.llm_wall_ms / 1000.0), 2)
                        if hook.llm_wall_ms > 0 and hook.completion_tokens > 0
                        else 0.0
                    ),
                    "layer_timings_ms": {},
                    "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                    "mem_mb": read_proc_mem_mb(),
                    "gpu_mb": read_gpu_vram_mb(),
                    "telemetry": task_mon.summary,
                    "code": code,
                    "raw_reply_preview": raw_reply[:1200],
                }
            )
            if idx % 20 == 0 or idx == len(tasks) or not ev["acceptable"]:
                print(
                    f"[BFCL:{mode_tag}:{resolved_llm}] [{idx:03d}/{len(tasks):03d}] "
                    f"{task['id']:<18} -> {ev['status']:<20} | acc={ev['acceptable']} | t={turns_used} | {wall_ms:6.1f} ms"
                )
    finally:
        mm.cleanup(release_reranker=True)

    safe_llm = resolved_llm.replace("/", "_")
    seed_tag = f"_s{args.seed}" if args.seed is not None else ""
    safe_tag = sanitize_run_tag(getattr(args, "run_tag", ""))
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    out_path = out_dir / f"results_bfcl_{args.arm}_{safe_llm}{seed_tag}{tag_suffix}.json"
    init_dict = {
        "embedder": None,
        "init_ms": init_ms,
        "n_ctx": settings.llm_context_length,
        "max_turns": max_turns,
        "temperature": float(args.temperature),
        "mem_before": mem_before,
        "gpu_before": gpu_before,
        "gpu_after_init": gpu_after_init,
        "init_telemetry": init_mon.summary,
    }
    run_summary = compute_run_summary(records, init_dict, time.perf_counter() - t_run_all0)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "strata_bench_0.1",
                "benchmark": "BFCL_v3",
                "arm": arm_tag,
                "model_id": f"{resolved_llm}_{arm_tag}",
                "model_display": display_name,
                "family": "Local-GGUF",
                "params_b": params_b,
                "active_params_b": params_b,
                "quant": quant_tag,
                "seed": args.seed,
                "run_tag": str(getattr(args, "run_tag", "") or ""),
                "init": init_dict,
                "run_summary": run_summary,
                "refusal_breakdown": _compute_bfcl_refusal_breakdown(records),
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    smc_cnt = sum(1 for r in records if r.get("certificate_tier") == "CERTIFIED_SMC")
    bv_cnt = sum(1 for r in records if r.get("certificate_tier") == "BOUNDARY_VERIFIED")
    ref_cnt = sum(1 for r in records if r.get("certificate_tier") == "REFUSED")
    print(f"Certificate tiers: CERTIFIED_SMC={smc_cnt}, BOUNDARY_VERIFIED={bv_cnt}, REFUSED={ref_cnt}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="STRATA Standardized External Benchmark Runner (BFCL v3)")
    ap.add_argument(
        "--arm",
        choices=["strata", "skill_md_gguf", "react_skill_md_gguf"],
        default="strata",
    )
    ap.add_argument("--profile", choices=["C", "D", "E", "O"], default="O")
    ap.add_argument("--llm", default="")
    ap.add_argument("--embedder", default="")
    ap.add_argument("--reranker", dest="reranker", action="store_true", default=None)
    ap.add_argument("--no-reranker", dest="reranker", action="store_false")
    ap.add_argument(
        "--reranker-model",
        type=str,
        default=None,
        help="Optional reranker or decision model name (e.g. valen-decision-1.5-2b); defaults to models/rerankers default",
    )
    ap.add_argument("--per-split", type=int, default=40, help="Tasks sampled evenly per BFCL split (40 -> N=120 total)")
    ap.add_argument("--splits", nargs="+", default=["simple", "multiple", "irrelevance"])
    ap.add_argument("--n-ctx", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--allow-estimated-scalars", action="store_true", default=False)
    ap.add_argument("--fail-fast", action="store_true", help="Stop immediately on first unacceptable task failure")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated task IDs filter")
    ap.add_argument("--run-tag", default="", help="Optional tag appended to output filename and recorded in JSON to distinguish flag variants")
    ap.add_argument("--cache-dir", default="test_logs/bfcl_cache")
    ap.add_argument("--out-dir", default="test_logs/wave4_bfcl_v3")
    from config import register_strata_runtime_flags
    register_strata_runtime_flags(ap)
    args = ap.parse_args()

    from config import settings
    if args.allow_estimated_scalars:
        settings.allow_model_estimated_scalars = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_bfcl_v3_tasks(
        per_split=int(args.per_split),
        splits=tuple(args.splits),
        cache_dir=Path(args.cache_dir),
    )
    if args.task_ids.strip():
        want_ids = {t.strip() for t in args.task_ids.split(",") if t.strip()}
        tasks = [t for t in tasks if str(t.get("id", "")) in want_ids]
    print(f"[BFCL-v3] Arm={args.arm} | Tasks={len(tasks)} ({args.per_split} x {args.splits})")

    hook = LlamaTelemetry()
    hook.install()

    if args.arm == "strata":
        _run_bfcl_strata(args, tasks, hook, out_dir)
    else:
        _run_bfcl_gguf(args, tasks, hook, out_dir)


if __name__ == "__main__":
    main()
