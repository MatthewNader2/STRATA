"""
src/introspector.py — Python API introspection into canonical five-axis STRATA morphisms.

Inspects arbitrary Python modules, submodules, classes, methods, and properties via `importlib`
and `inspect`, emitting schema-valid `MorphismSpec` entries.
"""
from __future__ import annotations

import importlib
import inspect
import json
import keyword
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, get_args, get_origin

try:
    from ...schema import ModuleManifest, MorphismSpec
except (ImportError, ValueError):
    from schema import ModuleManifest, MorphismSpec


_PRIMITIVE_CARRIERS: Set[str] = {
    "int",
    "float",
    "str",
    "bool",
    "bytes",
    "list",
    "tuple",
    "dict",
    "set",
    "any",
}


def _is_json_scalar(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, float, str)):
        return True
    if isinstance(val, (list, tuple)):
        return len(val) <= 8 and all(v is None or isinstance(v, (bool, int, float, str)) for v in val)
    return False


def _json_safe_default(val: Any) -> Tuple[bool, Any]:
    """Return `(has_safe_default, json_value)` preserving exact runtime semantics."""
    if val is inspect.Parameter.empty:
        return False, None
    if val is None:
        return True, None
    if isinstance(val, bool):
        return True, val
    if isinstance(val, int):
        return True, val
    if isinstance(val, float):
        return True, val
    if isinstance(val, str):
        return True, val
    if isinstance(val, tuple) and _is_json_scalar(val):
        return True, list(val)
    if isinstance(val, list) and _is_json_scalar(val):
        return True, list(val)
    return False, None


def _carrier_from_default(val: Any) -> Optional[str]:
    if val is inspect.Parameter.empty or val is None:
        return None
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, bytes):
        return "bytes"
    if isinstance(val, list):
        return "list"
    if isinstance(val, tuple):
        return "tuple"
    if isinstance(val, dict):
        return "dict"
    if isinstance(val, set):
        return "set"
    return None


def _carrier_from_annotation(ann: Any) -> Optional[str]:
    if ann is inspect.Parameter.empty or ann is None:
        return None
    if isinstance(ann, str):
        s = ann.strip()
        if not s or s == "None":
            return None
        if "|" in s:
            parts = [p.strip() for p in s.split("|") if p.strip() and p.strip() != "None"]
            if len(parts) == 1:
                return _carrier_from_annotation(parts[0])
            return "any"
        head = s.split("[", 1)[0].strip()
        if "." in head:
            head = head.rsplit(".", 1)[-1].strip()
        if head in ("Optional", "Union", "Any", "object"):
            return "any"
        if head in ("Sequence", "Iterable", "ArrayLike"):
            return "array-like" if "Array" in head else head.lower()
        return head
    origin = get_origin(ann)
    if origin is not None:
        args = [a for a in get_args(ann) if a is not type(None)]
        if origin is list or origin is tuple or origin is dict or origin is set:
            return origin.__name__
        if len(args) == 1:
            return _carrier_from_annotation(args[0])
        return "any"
    if isinstance(ann, type):
        return ann.__name__
    return None


def _resolve_attr_path(root_obj: Any, dotted_path: str) -> Any:
    cur = root_obj
    for part in dotted_path.split("."):
        part_s = part.strip()
        if not part_s:
            continue
        cur = getattr(cur, part_s)
    return cur


def _first_docstring_sentence(obj: Any, fallback: str) -> str:
    doc = inspect.getdoc(obj) or ""
    if not doc:
        return fallback
    paras: List[str] = []
    for raw_ln in doc.splitlines():
        ln = raw_ln.strip()
        if not ln:
            if paras:
                break
            continue
        # Skip numpy/C-extension signature header lines like "fn(x, /)"
        if not paras and "(" in ln and ")" in ln and ln.endswith(")") and "=" not in ln and " " not in ln.split("(", 1)[0]:
            continue
        paras.append(ln)
    text = " ".join(paras).strip()
    if not text:
        return fallback
    dot_i = text.find(". ")
    if dot_i != -1:
        text = text[: dot_i + 1]
    elif len(text) > 180:
        text = text[:177].rstrip() + "..."
    return text or fallback


def _extract_signature_params_fallback(obj: Any) -> Tuple[List[Tuple[str, bool, Any, Optional[str]]], bool]:
    """
    Extract `[(param_name, is_required, default_val, carrier_hint)]` plus `is_callable`.
    Handles Python callables, C-extension ufuncs via docstring signature header, and properties.
    """
    if isinstance(obj, property) or not callable(obj):
        return [], False
    try:
        sig = inspect.signature(obj)
        out: List[Tuple[str, bool, Any, Optional[str]]] = []
        var_pos_name: Optional[str] = None
        for pname, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                if var_pos_name is None:
                    var_pos_name = pname
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                continue
            if pname in ("self", "cls"):
                continue
            car_hint = _carrier_from_annotation(param.annotation)
            if param.default is inspect.Parameter.empty:
                out.append((pname, True, None, car_hint))
            else:
                has_def, jdef = _json_safe_default(param.default)
                if has_def:
                    if not car_hint:
                        car_hint = _carrier_from_default(param.default)
                    out.append((pname, False, jdef, car_hint))
        if var_pos_name and not any(item[1] for item in out):
            slot_fallback = "data" if var_pos_name in ("args", "operands") else var_pos_name
            out.insert(0, (slot_fallback, True, None, "any"))
        return out, True
    except (ValueError, TypeError):
        pass

    # C-extension / ufunc header fallback from `inspect.getdoc(obj)` first line
    doc = inspect.getdoc(obj) or ""
    first_ln = doc.splitlines()[0].strip() if doc else ""
    if "(" in first_ln and ")" in first_ln:
        inside = first_ln.split("(", 1)[1].split(")", 1)[0]
        parsed: List[Tuple[str, bool, Any, Optional[str]]] = []
        for raw_arg in inside.split(","):
            tok = raw_arg.strip().lstrip("*")
            if not tok or tok in ("/", "*", "..."):
                continue
            if "=" in tok:
                aname, adef = tok.split("=", 1)
                aname = aname.strip()
                adef = adef.strip()
                if aname.isidentifier() and not keyword.iskeyword(aname):
                    dval: Any = None
                    if adef == "True":
                        dval = True
                    elif adef == "False":
                        dval = False
                    elif adef == "None":
                        dval = None
                    else:
                        try:
                            dval = int(adef)
                        except ValueError:
                            try:
                                dval = float(adef)
                            except ValueError:
                                if (adef.startswith("'") and adef.endswith("'")) or (
                                    adef.startswith('"') and adef.endswith('"')
                                ):
                                    dval = adef[1:-1]
                                else:
                                    continue
                    parsed.append((aname, False, dval, _carrier_from_default(dval)))
            elif tok.isidentifier() and not keyword.iskeyword(tok):
                parsed.append((tok, True, None, None))
        if parsed:
            return parsed, True

    return [("x", True, None, None)], True


def _sanitize_placeholder(raw_name: str, used: Set[str]) -> str:
    cand = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(raw_name or "")).strip("_")
    if not cand or cand[0].isdigit() or keyword.iskeyword(cand):
        cand = f"arg_{cand or 'x'}"
    base = cand
    idx = 2
    while cand in used or cand in ("output_var", "result"):
        cand = f"{base}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def _infer_value_class(pname: str, carrier: str, required: bool, default_val: Any) -> str:
    c_l = carrier.lower()
    if not required:
        if c_l in _PRIMITIVE_CARRIERS or default_val is not None:
            return "literal"
    if c_l in ("int", "float", "bool", "str", "list", "tuple", "dict", "set"):
        return "literal"
    return "data"


def _make_five_axis_slot(
    *,
    carrier: str,
    value_class: str,
    required: bool,
    description: str,
    slot_role: str,
    default_value: Any = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "carrier": carrier or "any",
        "typestate": "any",
        "accepted_states": ["any"],
        "properties": {},
        "property_polymorphic": False,
        "invariants": [],
        "value_class": value_class,
        "resource_mode": "value",
        "required": bool(required),
        "description": description or "Parameter value.",
        "slot_role": slot_role,
    }
    if not required or default_value is not None:
        out["default_value"] = default_value
    return out


def _format_morphism_id(prefix: str, symbol: str) -> str:
    cleaned = symbol.replace(".", "_").replace("-", "_").upper()
    pref = prefix.replace(".", "_").replace("-", "_").upper().strip("_")
    if pref and not cleaned.startswith(pref + "_"):
        return f"{pref}_{cleaned}"
    return cleaned


def introspect_python_target(
    module_name: str,
    symbols: Sequence[str],
    *,
    import_target: Optional[str] = None,
    import_alias: Optional[str] = None,
    class_target: Optional[str] = None,
    receiver_carrier: Optional[str] = None,
    receiver_slot: Optional[str] = None,
    codomain_carrier: Optional[str] = None,
    id_prefix: Optional[str] = None,
    mutation_type: str = "pure",
    max_optional_params: int = 2,
    skip_kwargs: Optional[Sequence[str]] = None,
    existing_manifest: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Introspect `symbols` from Python `import_target` (or `module_name`) into canonical five-axis MorphismSpec dicts.
    Deduplicates strictly against `existing_manifest` by `morphism_id` and `code_template`.
    """
    mod_clean = str(module_name or "").strip().lower()
    imp_path = str(import_target or mod_clean).strip()
    target_mod = importlib.import_module(imp_path)

    recv_cls_obj: Any = None
    recv_accessor = ""
    if class_target:
        if "." in class_target and not hasattr(target_mod, class_target.split(".", 1)[0]):
            raise ValueError(f"Class target '{class_target}' not found on '{imp_path}'.")
        parts = class_target.split(".")
        recv_cls_obj = getattr(target_mod, parts[0])
        if len(parts) > 1:
            recv_accessor = ".".join(parts[1:])

    existing_ids_low: Set[str] = set()
    existing_calls: Set[str] = set()
    if isinstance(existing_manifest, dict):
        for m in existing_manifest.get("morphisms") or ():
            if not isinstance(m, dict):
                continue
            mid_e = str(m.get("morphism_id") or "").strip().lower()
            if mid_e:
                existing_ids_low.add(mid_e)
            ct_e = str(m.get("code_template") or "").strip()
            if "(" in ct_e and "=" in ct_e:
                rhs = ct_e.split("=", 1)[1].strip().split("(", 1)[0].strip()
                if "." in rhs:
                    existing_calls.add(rhs.rsplit(".", 1)[-1])

    alias = str(import_alias or "").strip()
    if not class_target:
        if alias:
            dep_str = f"import {imp_path} as {alias}"
            call_root = alias
        elif "." in imp_path:
            dep_str = f"import {imp_path}"
            call_root = imp_path
        else:
            dep_str = f"import {imp_path}"
            call_root = imp_path
        deps_list = [dep_str]
    else:
        call_root = ""
        deps_list = []

    eff_prefix = str(
        id_prefix
        or (f"{mod_clean}_{recv_accessor}" if recv_accessor else mod_clean)
    ).strip("_")

    generated: List[Dict[str, Any]] = []
    for raw_sym in symbols:
        sym = str(raw_sym or "").strip()
        if not sym:
            continue
        short_sym = sym.rsplit(".", 1)[-1]
        if short_sym in existing_calls and not class_target:
            continue

        target_root = recv_cls_obj if recv_cls_obj is not None else target_mod
        lookup_path = f"{recv_accessor}.{sym}" if recv_accessor else sym
        try:
            obj = _resolve_attr_path(target_root, lookup_path)
        except AttributeError:
            continue

        mid = _format_morphism_id(eff_prefix, sym)
        if mid.lower() in existing_ids_low:
            continue

        skip_set = {str(k).strip() for k in (skip_kwargs or ()) if str(k).strip()}
        raw_params, is_callable = _extract_signature_params_fallback(obj)
        req_params = [p for p in raw_params if p[1]]
        opt_params = [
            p for p in raw_params
            if not p[1] and not p[0].startswith("_") and p[0] not in skip_set
        ]
        selected_params = req_params + opt_params[: max(0, int(max_optional_params))]

        domain: Dict[str, Dict[str, Any]] = {}
        used_names: Set[str] = set()
        recv_key: Optional[str] = None
        if class_target:
            eff_recv_car = str(receiver_carrier or class_target.split(".", 1)[0]).strip()
            raw_recv_slot = str(receiver_slot or eff_recv_car.lower()).strip()
            recv_key = _sanitize_placeholder(raw_recv_slot, used_names)
            domain[recv_key] = _make_five_axis_slot(
                carrier=eff_recv_car,
                value_class="data",
                required=True,
                description=f"Input {eff_recv_car} object.",
                slot_role="data_input",
            )

        call_args: List[str] = []
        default_data_carrier = (
            (str(receiver_carrier or class_target.split(".", 1)[0]) if class_target else None)
            or "any"
        )
        for p_i, (pname, is_req, jdef, car_hint) in enumerate(selected_params):
            slot_key = _sanitize_placeholder(pname, used_names)
            eff_car = car_hint or (default_data_carrier if (p_i == 0 and recv_key is None and is_req) else "any")
            vc = _infer_value_class(pname, eff_car, is_req, jdef)
            domain[slot_key] = _make_five_axis_slot(
                carrier=eff_car,
                value_class=vc,
                required=is_req,
                description=f"Parameter {pname}.",
                slot_role="data_input" if vc == "data" else "literal_parameter",
                default_value=jdef,
            )
            if is_req:
                call_args.append(f"{{{slot_key}}}")
            else:
                call_args.append(f"{pname}={{{slot_key}}}")

        ret_car = None
        ret_is_none = False
        try:
            sig_r = inspect.signature(obj)
            if sig_r.return_annotation is None:
                ret_is_none = True
            ret_car = _carrier_from_annotation(sig_r.return_annotation)
        except (ValueError, TypeError):
            ret_car = None
        if ret_is_none and codomain_carrier is None:
            eff_cod_car = "None"
        else:
            eff_cod_car = str(ret_car or codomain_carrier or (receiver_carrier or class_target.split(".", 1)[0] if class_target else "any")).strip()
        if eff_cod_car in ("None", "NoneType"):
            eff_cod_car = str(receiver_carrier or codomain_carrier or "None").strip()

        out_key = "result"
        if out_key in domain:
            out_key = "output_var"

        eff_mut = str(mutation_type or "pure").strip().lower() or "pure"
        if eff_mut not in ("pure", "in_place", "sink", "ambient_state"):
            eff_mut = "pure"

        if class_target and recv_key:
            attr_expr = f"{{{recv_key}}}.{recv_accessor}.{sym}" if recv_accessor else f"{{{recv_key}}}.{sym}"
            rhs = f"{attr_expr}({', '.join(call_args)})" if is_callable else attr_expr
            if eff_mut == "in_place":
                tmpl = f"{rhs}\n{{{out_key}}} = {{{recv_key}}}"
                if not codomain_carrier:
                    eff_cod_car = str(receiver_carrier or class_target.split(".", 1)[0]).strip()
            else:
                tmpl = f"{{{out_key}}} = {rhs}"
        else:
            rhs = f"{call_root}.{sym}({', '.join(call_args)})" if is_callable else f"{call_root}.{sym}"
            if (eff_mut in ("in_place", "sink", "ambient_state") or ret_is_none) and eff_cod_car in ("None", "void"):
                tmpl = rhs
            else:
                tmpl = f"{{{out_key}}} = {rhs}"

        doc = _first_docstring_sentence(obj, f"Invoke {sym}.")

        primary_dom = recv_key or (next(iter(domain.keys())) if domain else None)
        codomain_dict: Dict[str, Dict[str, Any]] = {}
        primary_cod: Optional[str] = None
        if not ((eff_mut in ("in_place", "sink", "ambient_state") or ret_is_none) and eff_cod_car in ("None", "void")):
            codomain_dict[out_key] = _make_five_axis_slot(
                carrier=eff_cod_car,
                value_class="data",
                required=True,
                description=f"Result produced by {sym}.",
                slot_role="data_output",
            )
            primary_cod = out_key

        morph_dict: Dict[str, Any] = {
            "morphism_id": mid,
            "module_name": mod_clean,
            "docstring": doc,
            "code_template": tmpl,
            "code_templates": {},
            "dependencies": deps_list,
            "domain": domain,
            "codomain": codomain_dict,
            "primary_domain_slot": primary_dom,
            "primary_codomain_slot": primary_cod,
            "effects": [] if eff_mut == "pure" else [{"target": recv_key or mod_clean}],
            "mutation_type": eff_mut,
            "is_context_manager": False,
        }
        # Pydantic schema sanity check
        MorphismSpec(**morph_dict)
        existing_ids_low.add(mid.lower())
        existing_calls.add(short_sym)
        generated.append(morph_dict)

    return generated


def merge_introspected_morphisms(
    manifest_path: Path,
    new_morphisms: List[Dict[str, Any]],
    *,
    dry_run: bool = False,
) -> Tuple[int, List[str]]:
    """
    Validate and merge `new_morphisms` into an existing `ModuleManifest` JSON file.
    Returns `(added_count, added_morphism_ids)`.
    """
    p = Path(manifest_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest {p} must be a JSON object.")
    morphs = list(raw.get("morphisms") or ())
    seen_ids_low = {str(m.get("morphism_id") or "").lower() for m in morphs if isinstance(m, dict)}
    added_ids: List[str] = []
    for nm in new_morphisms:
        mid = str(nm.get("morphism_id") or "")
        if not mid or mid.lower() in seen_ids_low:
            continue
        seen_ids_low.add(mid.lower())
        morphs.append(nm)
        added_ids.append(mid)

    candidate = dict(raw)
    candidate["morphisms"] = morphs
    ModuleManifest(**candidate)
    if not dry_run and added_ids:
        p.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    return len(added_ids), added_ids


__all__ = ["introspect_python_target", "merge_introspected_morphisms"]
