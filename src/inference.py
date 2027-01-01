"""
src/inference.py — STRATA Unified Multi-Profile Inference Runtime.

Manages lazy neural model discovery and execution (SentenceTransformer embedders,
GGUF Llama models, and first-token logprob choice scoring) driven by
`ProfileSpec` and `StrataSettings`.
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from .telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.inference")

import gc
import inspect
import json
import math
import os
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .config import MODELS_DIR, ProfileSpec, resolve_profile_spec, settings
    from .hardware import HardwareProfiler
    from .log_config import get_logger
    from .utils import extract_json_object, is_oom_error, is_split_gguf_shard
except (ImportError, ValueError):
    from config import MODELS_DIR, ProfileSpec, resolve_profile_spec, settings
    from hardware import HardwareProfiler
    from log_config import get_logger
    from utils import extract_json_object, is_oom_error, is_split_gguf_shard

logger = get_logger("inference")

if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

torch = None  # type: ignore[assignment]
TORCH_AVAILABLE: Optional[bool] = None


def _ensure_torch() -> bool:
    """Lazily import PyTorch once on first neural inference use."""
    global torch, TORCH_AVAILABLE
    if TORCH_AVAILABLE is not None:
        return TORCH_AVAILABLE
    try:
        import torch as _torch
        torch = _torch
        TORCH_AVAILABLE = True
    except ImportError:  # pragma: no cover
        torch = None  # type: ignore[assignment]
        TORCH_AVAILABLE = False
    return TORCH_AVAILABLE


def _trim_host_memory() -> None:
    """Return freed glibc heap arenas back to the OS on Linux."""
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L61", _sw_exc)


def _resolve_kv_cache_ggml_type(kv_type_str: str) -> Optional[int]:
    """Map KV-cache quantization string ('f16', 'q8_0', 'q4_0') to llama_cpp GGML_TYPE_* enum."""
    key = str(kv_type_str or "").strip().lower()
    attr_map = {
        "f16": "GGML_TYPE_F16",
        "q8_0": "GGML_TYPE_Q8_0",
        "q4_0": "GGML_TYPE_Q4_0",
    }
    attr_name = attr_map.get(key)
    if not attr_name:
        return None
    try:
        import llama_cpp
        val = getattr(llama_cpp, attr_name, None)
        return int(val) if val is not None else None
    except Exception:
        return None


def _estimate_kv_bytes_per_token(model_bytes: int, kv_type_str: str) -> int:
    """Estimate realistic GQA KV-cache bytes per token from quantized GGUF size and KV dtype."""
    key = str(kv_type_str or "q8_0").strip().lower()
    elem_bytes = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}.get(key, 1.0625)
    gb = float(max(0, model_bytes)) / float(1024 ** 3)
    if gb <= 1.2:
        kv_elems = 14_000
    elif gb <= 3.0:
        kv_elems = 22_000
    elif gb <= 6.5:
        kv_elems = 32_000
    else:
        kv_elems = 56_000
    return max(16_384, int(kv_elems * elem_bytes))


def _instantiate_llama(llama_cls: Any, **kwargs: Any) -> Any:
    """Instantiate Llama with flash_attn and optional KV-cache quantization, falling back cleanly."""
    call_kw = dict(kwargs)
    use_fa = bool(getattr(settings, "llm_flash_attn", True)) and "flash_attn" not in call_kw
    kv_type = str(getattr(settings, "llm_kv_cache_type", "q8_0") or "q8_0").strip().lower()
    kv_enum = (
        _resolve_kv_cache_ggml_type(kv_type)
        if (use_fa and kv_type != "f16" and "type_k" not in call_kw and "type_v" not in call_kw)
        else None
    )
    if use_fa:
        if kv_enum is not None:
            try:
                return llama_cls(**call_kw, flash_attn=True, type_k=kv_enum, type_v=kv_enum)
            except TypeError:
                pass
        try:
            return llama_cls(**call_kw, flash_attn=True)
        except TypeError:
            pass
    try:
        return llama_cls(**call_kw)
    except TypeError:
        if "n_batch" in call_kw:
            call_kw.pop("n_batch", None)
            if use_fa:
                if kv_enum is not None:
                    try:
                        return llama_cls(**call_kw, flash_attn=True, type_k=kv_enum, type_v=kv_enum)
                    except TypeError:
                        pass
                try:
                    return llama_cls(**call_kw, flash_attn=True)
                except TypeError:
                    pass
            return llama_cls(**call_kw)
        raise


def _compute_safe_gpu_layers(model_file: str, device: str, n_ctx: int) -> int:
    """Determine GPU layer offload count from settings override or free CUDA VRAM headroom."""
    override = getattr(settings, "llm_n_gpu_layers", None)
    if override is not None:
        return int(override)
    if device not in ("cuda", "mps", "metal", "rocm"):
        return 0
    if device == "cuda" and _ensure_torch() and torch is not None and torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            model_bytes = os.path.getsize(model_file) if os.path.isfile(model_file) else 0
            kv_type = str(getattr(settings, "llm_kv_cache_type", "q8_0") or "q8_0")
            bytes_per_tok = _estimate_kv_bytes_per_token(model_bytes, kv_type)
            needed = model_bytes + int(n_ctx) * bytes_per_tok + 512 * 1024 * 1024
            if needed <= free_b:
                return -1
            avail_for_layers = max(0, free_b - 768 * 1024 * 1024)
            return max(0, min(64, int(36 * avail_for_layers / max(1, model_bytes))))
        except Exception:
            return -1
    return -1


def _compute_optimal_context_and_gpu_layers(
    model_file: str,
    device: str,
    requested_ctx: int,
) -> Tuple[int, int]:
    """Fit the largest GPU-resident context up to `requested_ctx` before spilling layers to CPU."""
    req = max(512, int(requested_ctx))
    override = getattr(settings, "llm_n_gpu_layers", None)
    dyn_ctx = bool(getattr(settings, "llm_dynamic_context", True))
    if not dyn_ctx or override is not None or device != "cuda":
        return req, _compute_safe_gpu_layers(model_file, device, req)
    if not (_ensure_torch() and torch is not None and torch.cuda.is_available()):
        return req, _compute_safe_gpu_layers(model_file, device, req)
    try:
        free_b, _ = torch.cuda.mem_get_info()
        model_bytes = os.path.getsize(model_file) if os.path.isfile(model_file) else 0
        kv_type = str(getattr(settings, "llm_kv_cache_type", "q8_0") or "q8_0")
        bytes_per_tok = _estimate_kv_bytes_per_token(model_bytes, kv_type)
        reserve_b = 512 * 1024 * 1024
        if model_bytes + req * bytes_per_tok + reserve_b <= free_b:
            return req, -1
        max_fit_ctx = max(0, (free_b - model_bytes - reserve_b) // bytes_per_tok)
        max_fit_ctx = (max_fit_ctx // 1024) * 1024
        if max_fit_ctx >= 4096:
            return min(req, max_fit_ctx), -1
        eff_ctx = min(req, 4096)
        return eff_ctx, _compute_safe_gpu_layers(model_file, device, eff_ctx)
    except Exception:
        return req, _compute_safe_gpu_layers(model_file, device, req)


try:
    from .constrained_decoder import DEFAULT_GRAMMAR_ENGINE, StructuredGrammarEngine
except (ImportError, ValueError):
    from constrained_decoder import DEFAULT_GRAMMAR_ENGINE, StructuredGrammarEngine


def clear_gbnf_grammar_cache() -> None:
    """Clear compiled GBNF grammar cache and reset hit/miss telemetry counters."""
    DEFAULT_GRAMMAR_ENGINE.clear()


def get_gbnf_grammar_cache_stats() -> Dict[str, int]:
    """Return compiled GBNF grammar cache hit/miss/size statistics."""
    st = DEFAULT_GRAMMAR_ENGINE.stats()
    return {
        "hits": int(st["hits"]),
        "misses": int(st["misses"]),
        "size": int(st["size"]),
    }


def _canonicalize_schema_for_grammar(node: Any) -> Any:
    """Strip non-structural metadata keys so identical JSON Schema shapes share one compiled grammar."""
    return StructuredGrammarEngine.canonicalize_schema(node)


def _get_cached_llama_grammar(schema: Dict[str, Any]) -> Optional[Any]:
    """Compile and LRU-cache a LlamaGrammar instance keyed by canonical structural JSON Schema SHA-256."""
    return DEFAULT_GRAMMAR_ENGINE.compile_for_llama(schema)


def _validate_json_schema(val: Any, schema: Optional[Dict[str, Any]], _depth: int = 0) -> bool:
    """Lightweight recursive JSON Schema validator for fast unconstrained JSON verification."""
    if not isinstance(schema, dict) or _depth > 8:
        return True
    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        if not any(_validate_json_schema(val, sub, _depth + 1) for sub in any_of if isinstance(sub, dict)):
            return False
    if "enum" in schema and val not in (schema.get("enum") or ()):
        return False
    expected_t = schema.get("type")
    if expected_t is not None:
        t_list = [expected_t] if isinstance(expected_t, str) else list(expected_t)
        ok_t = False
        for t_s in t_list:
            if t_s == "object" and isinstance(val, dict):
                ok_t = True
            elif t_s == "array" and isinstance(val, list):
                ok_t = True
            elif t_s == "string" and isinstance(val, str):
                ok_t = True
            elif t_s == "integer" and isinstance(val, int) and not isinstance(val, bool):
                ok_t = True
            elif t_s == "number" and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                ok_t = True
            elif t_s == "boolean" and isinstance(val, bool):
                ok_t = True
            elif t_s == "null" and val is None:
                ok_t = True
        if not ok_t:
            return False
    if isinstance(val, dict):
        max_props = schema.get("maxProperties")
        if max_props is not None and len(val) > int(max_props):
            return False
        for req_k in schema.get("required") or ():
            if req_k not in val:
                return False
        props = schema.get("properties")
        if isinstance(props, dict):
            for pk, p_sch in props.items():
                if pk in val and not _validate_json_schema(val[pk], p_sch, _depth + 1):
                    return False
        add_p = schema.get("additionalProperties")
        if add_p is False and isinstance(props, dict):
            declared = set(props.keys())
            for vk in val.keys():
                if vk not in declared:
                    return False
        elif isinstance(add_p, dict):
            declared = set(props.keys()) if isinstance(props, dict) else set()
            for vk, vv in val.items():
                if vk not in declared and not _validate_json_schema(vv, add_p, _depth + 1):
                    return False
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        min_v = schema.get("minimum")
        if isinstance(min_v, (int, float)) and not isinstance(min_v, bool) and float(val) < float(min_v):
            return False
        max_v = schema.get("maximum")
        if isinstance(max_v, (int, float)) and not isinstance(max_v, bool) and float(val) > float(max_v):
            return False
    elif isinstance(val, str):
        min_len = schema.get("minLength")
        if min_len is not None and len(val) < int(min_len):
            return False
    elif isinstance(val, list):
        min_items = schema.get("minItems")
        if min_items is not None and len(val) < int(min_items):
            return False
        max_items = schema.get("maxItems")
        if max_items is not None and len(val) > int(max_items):
            return False
        item_sch = schema.get("items")
        if isinstance(item_sch, dict):
            for elem in val:
                if not _validate_json_schema(elem, item_sch, _depth + 1):
                    return False
    return True


def _render_schema_skeleton(schema: Any, depth: int = 0) -> str:
    """Render a JSON Schema into a concise structural type-spec."""
    if not isinstance(schema, dict) or depth > 5:
        return "any"
    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        rendered = [
            _render_schema_skeleton(sub, depth + 1)
            for sub in any_of[:4]
            if isinstance(sub, dict)
        ]
        rendered = [r for r in rendered if r]
        return "|".join(dict.fromkeys(rendered)) if rendered else "any"
    enums = schema.get("enum")
    if isinstance(enums, list) and enums:
        shown = [json.dumps(x) for x in enums[:12]]
        suffix = ", ..." if len(enums) > 12 else ""
        return "one of (" + "|".join(shown) + suffix + ")"
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), t[0] if t else None)
    if t == "object" or ("properties" in schema and t is None):
        props = schema.get("properties")
        if isinstance(props, dict) and props:
            parts = []
            for k, v in list(props.items())[:24]:
                parts.append(f"{json.dumps(k)}: {_render_schema_skeleton(v, depth + 1)}")
            return "{" + ", ".join(parts) + "}"
        return "object"
    if t == "array" or ("items" in schema and t is None):
        items = schema.get("items")
        if isinstance(items, dict):
            return "list<" + _render_schema_skeleton(items, depth + 1) + ">"
        return "list<any>"
    if t == "null":
        return "null"
    if t in ("string", "number", "integer", "boolean"):
        return t
    return "any"


def _schema_accepts_object(sch: Any) -> bool:
    if not isinstance(sch, dict):
        return False
    if sch.get("type") == "object" or "properties" in sch:
        return True
    any_of = sch.get("anyOf")
    return isinstance(any_of, list) and any(_schema_accepts_object(b) for b in any_of)


def _schema_object_properties(sch: Any) -> Set[str]:
    if not isinstance(sch, dict):
        return set()
    keys: Set[str] = set()
    props = sch.get("properties")
    if isinstance(props, dict):
        keys.update(str(k) for k in props.keys())
    any_of = sch.get("anyOf")
    if isinstance(any_of, list):
        for b in any_of:
            keys.update(_schema_object_properties(b))
    return keys


def _select_anyof_object_branch(val: Dict[str, Any], any_of: Sequence[Any]) -> Optional[Dict[str, Any]]:
    obj_branches = [b for b in any_of if isinstance(b, dict) and b.get("type") == "object"]
    if not obj_branches:
        return None
    val_kind = val.get("kind")
    if isinstance(val_kind, str) and val_kind.strip():
        for b in obj_branches:
            k_sch = (b.get("properties") or {}).get("kind")
            if isinstance(k_sch, dict) and isinstance(k_sch.get("enum"), list):
                if val_kind.strip() in k_sch["enum"]:
                    return b
    for b in obj_branches:
        req = b.get("required") or ()
        if all(r in val for r in req):
            return b
    return obj_branches[0]


def _normalize_item_to_schema(elem: Any, item_sch: Dict[str, Any], idx: int, depth: int) -> Any:
    eff_sch = item_sch
    if isinstance(elem, dict) and isinstance(item_sch.get("anyOf"), list):
        sel = _select_anyof_object_branch(elem, item_sch["anyOf"])
        if sel is not None:
            eff_sch = sel
    if isinstance(elem, dict):
        props = eff_sch.get("properties")
        req = set(eff_sch.get("required") or ())
        if isinstance(props, dict):
            patched = dict(elem)
            if "id" in req and (not isinstance(patched.get("id"), str) or not str(patched.get("id")).strip()):
                patched["id"] = f"n{idx + 1}"
            elem = patched
    return _normalize_json_to_schema(elem, eff_sch, depth + 1)


def _normalize_json_to_schema(val: Any, schema: Optional[Dict[str, Any]], _depth: int = 0) -> Any:
    """Losslessly coerce minor wrapper shape mismatches to satisfy JSON schema."""
    if not isinstance(schema, dict) or _depth > 8:
        return val
    any_of = schema.get("anyOf")
    if isinstance(any_of, list):
        if isinstance(val, list):
            for branch in any_of:
                if isinstance(branch, dict) and branch.get("type") == "array":
                    max_items = branch.get("maxItems")
                    if max_items is not None and len(val) > int(max_items):
                        val = val[: int(max_items)]
                    b_items = branch.get("items")
                    if isinstance(b_items, dict):
                        return [_normalize_json_to_schema(el, b_items, _depth + 1) for el in val]
                    return val
        elif isinstance(val, dict):
            sel = _select_anyof_object_branch(val, any_of)
            if sel is not None:
                return _normalize_json_to_schema(val, sel, _depth + 1)
    expected_t = schema.get("type")
    t_list = [expected_t] if isinstance(expected_t, str) else (list(expected_t) if isinstance(expected_t, list) else [])
    allows_null = "null" in t_list
    primary_t = next((x for x in t_list if x != "null"), None)
    if "enum" in schema and val is None:
        enum_opts = schema.get("enum") or ()
        if None not in enum_opts and enum_opts:
            schema_default = schema.get("default")
            if schema_default in enum_opts:
                return schema_default
            return val
    if primary_t == "string":
        if val is None and not allows_null:
            return ""
        if isinstance(val, (int, float, bool)) and not any(x in t_list for x in ("number", "integer", "boolean")):
            return str(val)
        if isinstance(val, (list, tuple)) and val and all(isinstance(x, (str, int, float, bool)) for x in val):
            return str(val[0]) if len(val) == 1 else ", ".join(str(x) for x in val)
        return val
    if primary_t == "array" or ("items" in schema and primary_t is None):
        item_sch = schema.get("items")
        if val is None and not allows_null:
            val = []
        elif isinstance(val, str):
            val = [val] if val.strip() else []
        elif isinstance(val, dict) and isinstance(item_sch, dict) and _schema_accepts_object(item_sch):
            val = [val]
        if isinstance(val, list):
            if isinstance(item_sch, dict) and _schema_accepts_object(item_sch):
                val = [el for el in val if isinstance(el, dict)]
            max_items = schema.get("maxItems")
            if max_items is not None and len(val) > int(max_items):
                val = val[: int(max_items)]
            if isinstance(item_sch, dict):
                return [_normalize_item_to_schema(elem, item_sch, idx, _depth) for idx, elem in enumerate(val)]
        return val
    if primary_t == "object" or ("properties" in schema and primary_t is None):
        if val is None and not allows_null:
            val = {}
        elif isinstance(val, list) and not val:
            val = {}
        if isinstance(val, dict):
            props = schema.get("properties")
            add_p = schema.get("additionalProperties")
            req_set = set(schema.get("required") or ())
            out = dict(val)
            if isinstance(props, dict):
                for req_k in req_set:
                    if req_k not in out and isinstance(props.get(req_k), dict):
                        rp = props[req_k]
                        rp_items = rp.get("items") if isinstance(rp, dict) else None
                        rp_item_props = _schema_object_properties(rp_items)
                        if (
                            rp.get("type") == "array"
                            and isinstance(rp_items, dict)
                            and _schema_accepts_object(rp_items)
                            and rp_item_props
                            and (set(out.keys()) & rp_item_props)
                        ):
                            out = {req_k: [out]}
                            break
                for pk, p_sch in props.items():
                    if pk not in out:
                        continue
                    if out[pk] is None and pk not in req_set and isinstance(p_sch, dict):
                        pt = p_sch.get("type")
                        pt_list = [pt] if isinstance(pt, str) else (list(pt) if isinstance(pt, list) else [])
                        if "null" not in pt_list and None not in (p_sch.get("enum") or ()):
                            del out[pk]
                            continue
                    if (
                        isinstance(p_sch, dict)
                        and isinstance(p_sch.get("enum"), list)
                        and p_sch["enum"]
                        and out[pk] not in p_sch["enum"]
                    ):
                        p_default = p_sch.get("default")
                        if p_default in p_sch["enum"]:
                            out[pk] = p_default
                    out[pk] = _normalize_json_to_schema(out[pk], p_sch, _depth + 1)
                if add_p is False:
                    for extra_k in [k for k in out.keys() if k not in props]:
                        del out[extra_k]
            if isinstance(add_p, dict):
                declared = set(props.keys()) if isinstance(props, dict) else set()
                for vk in list(out.keys()):
                    if vk not in declared:
                        norm_v = _normalize_json_to_schema(out[vk], add_p, _depth + 1)
                        if _validate_json_schema(norm_v, add_p, _depth + 1):
                            out[vk] = norm_v
                        else:
                            del out[vk]
            max_props = schema.get("maxProperties")
            if max_props is not None and len(out) > int(max_props):
                limit = int(max_props)
                kept: Dict[str, Any] = {}
                for k in list(req_set) + list(out.keys()):
                    if k in out and k not in kept and len(kept) < limit:
                        kept[k] = out[k]
                out = kept
            return out
    return val


def _strip_thinking_blocks(text: str) -> str:
    """Strip <think>...</think> reasoning traces."""
    if not text:
        return ""
    s = str(text)
    while True:
        low = s.lower()
        start = low.find("<think>")
        if start == -1:
            break
        end = low.find("</think>", start + 7)
        if end != -1:
            s = s[:start] + s[end + 8 :]
        else:
            s = s[:start]
            break
    low_rem = s.lower()
    tail_idx = low_rem.rfind("</think>")
    if tail_idx != -1:
        s = s[tail_idx + 8 :]
    return s.strip()


def _llm_supports_kwarg(llm: Any, method_name: str, kwarg_name: str) -> bool:
    fn = getattr(llm, method_name, None)
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn, follow_wrapped=True)
    except (TypeError, ValueError):
        return False
    if kwarg_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _get_no_think_chat_handler(llm: Any) -> Optional[Any]:
    """Build or return a cached llama_cpp chat handler with enable_thinking=False forced."""
    cached = getattr(llm, "_strata_no_think_handler", None)
    if cached is not None:
        return cached
    meta = getattr(llm, "metadata", None)
    if not isinstance(meta, dict):
        return None
    tmpl = str(meta.get("tokenizer.chat_template", "") or "")
    if "enable_thinking" not in tmpl:
        return None
    try:
        import llama_cpp.llama_chat_format as cf

        def _decode_tok(tok_fn_name: str) -> Tuple[str, Optional[int]]:
            detok = getattr(llm, "detokenize", None)
            tok_fn = getattr(llm, tok_fn_name, None)
            if callable(detok) and callable(tok_fn):
                tok_id = tok_fn()
                try:
                    raw = detok([tok_id], special=True)
                except TypeError:
                    raw = detok([tok_id])
                txt = raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else str(raw or "")
                parsed_id = tok_id if isinstance(tok_id, int) and not isinstance(tok_id, bool) and tok_id >= 0 else None
                return txt, parsed_id
            return "", None

        eos, eos_id = _decode_tok("token_eos")
        if not eos:
            return None
        bos, _ = _decode_tok("token_bos")

        class _NoThinkJinja2Formatter(cf.Jinja2ChatFormatter):
            def __call__(self, *args: Any, **kw: Any) -> Any:
                kw["enable_thinking"] = False
                return super().__call__(*args, **kw)

        stop_ids = [eos_id] if eos_id is not None else None
        try:
            formatter = _NoThinkJinja2Formatter(
                template=tmpl, eos_token=eos, bos_token=bos, stop_token_ids=stop_ids
            )
        except TypeError:
            formatter = _NoThinkJinja2Formatter(template=tmpl, eos_token=eos, bos_token=bos)
        handler = formatter.to_chat_handler()
        try:
            setattr(llm, "_strata_no_think_handler", handler)
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L614", _sw_exc)
        return handler
    except Exception:
        return None


def _call_llama_chat_no_think(
    llm: Any,
    lock: threading.Lock,
    call_kwargs: Dict[str, Any],
    *,
    disable_thinking_override: Optional[bool] = None,
) -> Any:
    """Invoke create_chat_completion with thinking suppressed when enabled."""
    kw = dict(call_kwargs)
    kw["messages"] = [dict(m) for m in (kw.get("messages") or [])]
    disable_thinking = (
        bool(getattr(settings, "llm_disable_thinking", True))
        if disable_thinking_override is None
        else bool(disable_thinking_override)
    )
    supports_ctk = _llm_supports_kwarg(llm, "create_chat_completion", "chat_template_kwargs")
    if supports_ctk:
        ctk = dict(kw.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = not disable_thinking
        kw["chat_template_kwargs"] = ctk

    with lock:
        if kw.get("seed") is not None and callable(getattr(llm, "reset", None)):
            try:
                llm.reset()
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "inference:L647", _sw_exc)
        if disable_thinking and not supports_ctk:
            nt_handler = _get_no_think_chat_handler(llm)
            if nt_handler is not None and hasattr(llm, "chat_handler"):
                prev_handler = llm.chat_handler
                llm.chat_handler = nt_handler
                try:
                    return llm.create_chat_completion(**kw)
                finally:
                    llm.chat_handler = prev_handler
        return llm.create_chat_completion(**kw)


def _count_fixed_leaves(sch: Any, depth: int) -> Optional[int]:
    if not isinstance(sch, dict) or depth > 3:
        return None
    if any(k in sch for k in ("anyOf", "oneOf", "allOf")):
        return None
    add_p = sch.get("additionalProperties")
    if isinstance(add_p, dict) or add_p is True:
        return None
    t = sch.get("type")
    t_list = [t] if isinstance(t, str) else (list(t) if isinstance(t, list) else [])
    prims = ("string", "integer", "number", "boolean", "null")
    if "enum" in sch and (not t_list or all(x in prims for x in t_list)):
        return 1
    if t_list and all(x in prims for x in t_list):
        return 1
    if "array" in t_list or ("items" in sch and not t_list):
        item_sch = sch.get("items")
        if not isinstance(item_sch, dict) or "properties" in item_sch or item_sch.get("type") in ("object", "array"):
            return None
        return 1 if _count_fixed_leaves(item_sch, depth + 1) == 1 else None
    if "object" in t_list or ("properties" in sch and not t_list):
        props = sch.get("properties")
        if not isinstance(props, dict) or not props:
            return None
        total = 0
        for p_sch in props.values():
            sub = _count_fixed_leaves(p_sch, depth + 1)
            if sub is None:
                return None
            total += sub
        return total
    return None


def _parse_and_validate_schema_output(raw_text: str, schema: Dict[str, Any]) -> Optional[str]:
    cleaned = _strip_thinking_blocks(raw_text)
    if not cleaned:
        return None
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = extract_json_object(cleaned)
    if isinstance(parsed, list) and isinstance(schema, dict):
        expected_t = schema.get("type")
        req_keys = list(schema.get("required") or ())
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        if expected_t == "object" and len(req_keys) == 1:
            rk = req_keys[0]
            r_prop = props.get(rk)
            if isinstance(r_prop, dict) and r_prop.get("type") == "array":
                parsed = {rk: parsed}
    if isinstance(parsed, dict):
        parsed = _normalize_json_to_schema(parsed, schema)
        if _validate_json_schema(parsed, schema):
            return json.dumps(parsed)
    return None


def _logsumexp(vals: List[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _extract_first_token_top_logprobs(response: Any) -> Dict[str, float]:
    """Extract first generated token logprobs `{token: float}` from chat or completion output."""
    if not isinstance(response, dict):
        return {}
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return {}
    lp_block = choices[0].get("logprobs")
    if not isinstance(lp_block, dict):
        return {}

    out: Dict[str, float] = {}

    def _record(tok: Any, lp: Any) -> None:
        if tok is None:
            return
        try:
            f = float(lp)
        except (TypeError, ValueError):
            return
        if not math.isfinite(f):
            return
        ts = str(tok)
        if ts not in out or f > out[ts]:
            out[ts] = f

    content_lps = lp_block.get("content")
    if isinstance(content_lps, list) and content_lps and isinstance(content_lps[0], dict):
        entry0 = content_lps[0]
        _record(entry0.get("token"), entry0.get("logprob"))
        tops = entry0.get("top_logprobs")
        if isinstance(tops, list):
            for item in tops:
                if isinstance(item, dict):
                    _record(item.get("token"), item.get("logprob"))
        elif isinstance(tops, dict):
            for tk, lv in tops.items():
                _record(tk, lv)
        if out:
            return out

    tokens = lp_block.get("tokens")
    tok_lps = lp_block.get("token_logprobs")
    if isinstance(tokens, list) and isinstance(tok_lps, list) and tokens and tok_lps:
        _record(tokens[0], tok_lps[0])
    raw_tops = lp_block.get("top_logprobs")
    if isinstance(raw_tops, list) and raw_tops and isinstance(raw_tops[0], dict):
        for tk, lv in raw_tops[0].items():
            _record(tk, lv)
    elif isinstance(raw_tops, dict):
        for tk, lv in raw_tops.items():
            _record(tk, lv)
    return out


def _map_label_logprobs_to_probs(token_lps: Dict[str, float], label_to_cid: Dict[str, str]) -> Dict[str, float]:
    """Map first-token option-label logprobs (A, B, ...) to normalized softmax probabilities."""
    if not token_lps or not label_to_cid:
        return {}
    strip_chars = " \t\r\n()[]*:\"'."
    label_lps: Dict[str, float] = {}
    for lbl in label_to_cid:
        exact_matches = [lv for tk, lv in token_lps.items() if tk.strip(strip_chars) == lbl]
        if exact_matches:
            label_lps[lbl] = _logsumexp(exact_matches)
            continue
        ci_matches = [lv for tk, lv in token_lps.items() if tk.strip(strip_chars).upper() == lbl]
        if ci_matches:
            label_lps[lbl] = _logsumexp(ci_matches)

    if not label_lps:
        return {}

    tail_floor = min(token_lps.values()) - 2.0
    full_lps = {lbl: label_lps.get(lbl, tail_floor) for lbl in label_to_cid}
    max_lp = max(full_lps.values())
    exps = {lbl: math.exp(lp - max_lp) for lbl, lp in full_lps.items()}
    z = sum(exps.values())
    if z <= 0.0 or not math.isfinite(z):
        return {}
    return {label_to_cid[lbl]: exps[lbl] / z for lbl in label_to_cid}


def _record_chat_usage(response: Any, usage_out: Optional[Dict[str, int]]) -> None:
    if usage_out is None or not isinstance(response, dict):
        return
    u = response.get("usage")
    if not isinstance(u, dict):
        return
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    tt = int(u.get("total_tokens") or (pt + ct))
    usage_out["prompt_tokens"] = usage_out.get("prompt_tokens", 0) + pt
    usage_out["completion_tokens"] = usage_out.get("completion_tokens", 0) + ct
    usage_out["total_tokens"] = usage_out.get("total_tokens", 0) + tt


def _apply_schema_grammar(llm: Any, gbnf_kwargs: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Attach a cached LlamaGrammar when supported; avoid passing response_format alongside grammar."""
    gram = (
        _get_cached_llama_grammar(schema)
        if _llm_supports_kwarg(llm, "create_chat_completion", "grammar")
        else None
    )
    if gram is not None:
        gbnf_kwargs.pop("response_format", None)
        gbnf_kwargs["grammar"] = gram
    else:
        gbnf_kwargs.pop("grammar", None)
        gbnf_kwargs["response_format"] = {"type": "json_object", "schema": schema}


def _attach_schema_hint_messages(
    messages: List[Dict[str, str]],
    schema: Dict[str, Any],
    *,
    attach_schema_hint: Optional[bool] = None,
) -> List[Dict[str, str]]:
    """Attach compact single-line TypeSpec hint unless explicitly suppressed or already present."""
    hinted = [dict(m) for m in messages]
    if attach_schema_hint is False:
        return hinted
    sys_txt = hinted[0]["content"] if (hinted and hinted[0].get("role") == "system") else ""
    should_attach = (
        "TypeSpec:" not in sys_txt
        and (attach_schema_hint is True or len(hinted) <= 2)
    )
    if should_attach:
        spec_str = _render_schema_skeleton(schema)
        if len(spec_str) > 2000:
            spec_str = spec_str[:2000] + "...}"
        req_keys = list(schema.get("required") or ()) if isinstance(schema, dict) else []
        req_note = (
            f" MUST include all required keys ({', '.join(req_keys)} — use [] or \"\" if none)."
            if req_keys
            else ""
        )
        schema_hint = (
            "\nOutput ONLY ONE valid minified single-line JSON object adhering to this type specification:"
            f"{req_note}\nTypeSpec: {spec_str}"
        )
        if hinted and hinted[0].get("role") == "system":
            hinted[0]["content"] = sys_txt + schema_hint
        else:
            hinted.insert(0, {"role": "system", "content": schema_hint.strip()})
    return hinted


def _model_requires_custom_code(model_path: str) -> bool:
    """Return True iff local model metadata declares `auto_map` custom modeling code."""
    if not model_path or not os.path.isdir(model_path):
        # Non-local repo IDs cannot be inspected offline; assume custom code is not pre-vetted.
        return False
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("auto_map"):
            return True
    except Exception:
        return False
    return False


def _is_under_models_dir(model_path: str) -> bool:
    try:
        target = os.path.realpath(model_path)
        root = os.path.realpath(MODELS_DIR)
        return os.path.commonpath([target, root]) == root
    except Exception:
        return False


def resolve_trust_remote_code(model_path: str) -> bool:
    """
    Safely decide `trust_remote_code` from model metadata and security settings:
      - Native Transformers/SentenceTransformers models (`auto_map` absent) ALWAYS return False.
      - Models declaring `auto_map` return True only when permitted by
        `allow_remote_model_code` or (under `MODELS_DIR` and `allow_local_custom_model_code`).
    """
    if not _model_requires_custom_code(model_path):
        return False
    if bool(getattr(settings, "allow_remote_model_code", False)):
        logger.warning("[INFERENCE] Allowing remote custom model code for '%s' (allow_remote_model_code=True).", model_path)
        return True
    if _is_under_models_dir(model_path) and bool(getattr(settings, "allow_local_custom_model_code", False)):
        logger.info("[INFERENCE] Model '%s' declares local auto_map; loading vetted local code from MODELS_DIR.", model_path)
        return True
    raise PermissionError(
        f"Model '{model_path}' requires custom Python code (config.json auto_map). "
        "Enable STRATA_ALLOW_REMOTE_MODEL_CODE=1 or enable STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE=1 for vetted weights under MODELS_DIR."
    )


def _gguf_quant_rank(filename: str) -> Tuple[int, str]:
    """Extract numeric precision rank from a GGUF filename quantization tag (higher = higher precision)."""
    low = os.path.basename(filename).lower()
    ordered = (
        ("f32", 100, "f32"),
        ("fp32", 100, "f32"),
        ("bf16", 92, "bf16"),
        ("f16", 90, "f16"),
        ("fp16", 90, "f16"),
        ("q8_0", 82, "q8_0"),
        ("q8", 80, "q8"),
        ("q6_k_l", 64, "q6_k_l"),
        ("q6_k", 62, "q6_k"),
        ("q6", 60, "q6"),
        ("q5_k_m", 54, "q5_k_m"),
        ("q5_k_s", 52, "q5_k_s"),
        ("q5_1", 51, "q5_1"),
        ("q5_0", 50, "q5_0"),
        ("q5", 50, "q5"),
        ("q4_k_m", 44, "q4_k_m"),
        ("q4_k_s", 42, "q4_k_s"),
        ("q4_1", 41, "q4_1"),
        ("q4_0", 40, "q4_0"),
        ("iq4_nl", 39, "iq4_nl"),
        ("iq4_xs", 38, "iq4_xs"),
        ("q4", 40, "q4"),
        ("q3_k_l", 34, "q3_k_l"),
        ("q3_k_m", 32, "q3_k_m"),
        ("q3_k_s", 30, "q3_k_s"),
        ("iq3_m", 29, "iq3_m"),
        ("iq3_xs", 28, "iq3_xs"),
        ("iq3_xxs", 27, "iq3_xxs"),
        ("q3", 30, "q3"),
        ("q2_k", 22, "q2_k"),
        ("iq2_xs", 20, "iq2_xs"),
        ("q2", 20, "q2"),
    )
    for tok, rank, lbl in ordered:
        if tok in low:
            return (rank, lbl)
    return (45, "unknown")


def _select_best_gguf_file(llm_dir: str, device: str, requested_ctx: int) -> str:
    """
    Select GGUF weight file inside `llm_dir` honoring `settings.llm_quant_preference`.
    Under 'auto', picks the highest-precision non-shard GGUF fitting GPU-resident VRAM.
    """
    ggufs = sorted(f for f in os.listdir(llm_dir) if f.endswith(".gguf"))
    if not ggufs:
        raise FileNotFoundError(f"No GGUF model file found in {llm_dir}")
    unified = [f for f in ggufs if not is_split_gguf_shard(f)]
    pool = unified if unified else ggufs
    if len(pool) == 1:
        return os.path.join(llm_dir, pool[0])

    pref = str(getattr(settings, "llm_quant_preference", "auto") or "auto").strip().lower()
    if pref != "auto":
        pref_matches = [f for f in pool if _gguf_quant_rank(f)[1].startswith(pref[:2])]
        if pref_matches:
            pref_matches.sort(key=lambda f: _gguf_quant_rank(f)[0], reverse=True)
            return os.path.join(llm_dir, pref_matches[0])

    # Under 'auto' on CUDA, pick highest precision that fits fully GPU-resident.
    pool_ranked = sorted(pool, key=lambda f: (_gguf_quant_rank(f)[0], f), reverse=True)
    if device == "cuda" and _ensure_torch() and torch is not None and torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            kv_type = str(getattr(settings, "llm_kv_cache_type", "q8_0") or "q8_0")
            reserve_b = 512 * 1024 * 1024
            for fname in pool_ranked:
                fpath = os.path.join(llm_dir, fname)
                m_bytes = os.path.getsize(fpath) if os.path.isfile(fpath) else 0
                kv_bytes = _estimate_kv_bytes_per_token(m_bytes, kv_type) * max(512, min(int(requested_ctx), 4096))
                if m_bytes + kv_bytes + reserve_b <= free_b:
                    return fpath
            # Fallback to smallest available GGUF when tight on VRAM.
            smallest = min(pool, key=lambda f: os.path.getsize(os.path.join(llm_dir, f)))
            return os.path.join(llm_dir, smallest)
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L973", _sw_exc)
    return os.path.join(llm_dir, pool_ranked[0])


def _generate_llama_with_optional_schema(
    llm: Any,
    lock: threading.Lock,
    messages: List[Dict[str, str]],
    kwargs: Dict[str, Any],
    schema: Optional[dict],
    usage_out: Optional[Dict[str, int]] = None,
    disable_thinking: Optional[bool] = None,
    attach_schema_hint: Optional[bool] = None,
    logits_processor: Optional[Any] = None,
    schema_decode_mode: Optional[str] = None,
) -> str:
    """Run llama_cpp chat completion with cached GBNF JSON Schema enforcement, optional logits_processor, and per-call thinking control."""
    eff_dt = (
        bool(getattr(settings, "llm_disable_thinking", True))
        if disable_thinking is None
        else bool(disable_thinking)
    )
    if not schema:
        call_kwargs = dict(kwargs)
        call_kwargs["messages"] = [dict(m) for m in messages]
        if logits_processor is not None and _llm_supports_kwarg(llm, "create_chat_completion", "logits_processor"):
            if isinstance(logits_processor, (list, tuple)):
                call_kwargs["logits_processor"] = logits_processor
            elif callable(logits_processor):
                try:
                    from llama_cpp import LogitsProcessorList

                    call_kwargs["logits_processor"] = LogitsProcessorList([logits_processor])
                except Exception:
                    call_kwargs["logits_processor"] = [logits_processor]
            else:
                call_kwargs["logits_processor"] = logits_processor
        response = _call_llama_chat_no_think(llm, lock, call_kwargs, disable_thinking_override=eff_dt)
        _record_chat_usage(response, usage_out)
        raw_txt = (response["choices"][0]["message"]["content"] or "").strip()
        if eff_dt:
            return _strip_thinking_blocks(raw_txt)
        return raw_txt

    hinted_msgs = _attach_schema_hint_messages(messages, schema, attach_schema_hint=attach_schema_hint)
    decode_mode = str(
        schema_decode_mode
        if schema_decode_mode is not None
        else (getattr(settings, "llm_schema_decode_mode", "three_pass_fallback") or "three_pass_fallback")
    ).strip().lower()
    eff_cfg_max = int(getattr(settings, "llm_max_tokens", 1536) or 1536)
    eff_max_tok = int(kwargs.get("max_tokens", eff_cfg_max) or eff_cfg_max)

    if decode_mode in ("gbnf_only", "direct_gbnf"):
        gbnf_kwargs = dict(kwargs)
        gbnf_kwargs["messages"] = [dict(m) for m in hinted_msgs]
        gbnf_kwargs["temperature"] = 0.0
        gbnf_kwargs["repeat_penalty"] = 1.0
        gbnf_kwargs["max_tokens"] = eff_max_tok
        _apply_schema_grammar(llm, gbnf_kwargs, schema)
        response = _call_llama_chat_no_think(
            llm, lock, gbnf_kwargs, disable_thinking_override=eff_dt
        )
        _record_chat_usage(response, usage_out)
        raw = (response["choices"][0]["message"]["content"] or "").strip()
        validated = _parse_and_validate_schema_output(raw, schema)
        if validated is not None:
            return validated
        raise ValueError("Structured LLM output failed single-pass GBNF JSON schema validation.")

    if decode_mode != "three_pass_fallback":
        try:
            gbnf_kwargs = dict(kwargs)
            gbnf_kwargs["messages"] = [dict(m) for m in hinted_msgs]
            gbnf_kwargs["temperature"] = 0.0
            gbnf_kwargs["repeat_penalty"] = 1.0
            gbnf_kwargs["max_tokens"] = eff_max_tok
            _apply_schema_grammar(llm, gbnf_kwargs, schema)
            response = _call_llama_chat_no_think(
                llm, lock, gbnf_kwargs, disable_thinking_override=eff_dt
            )
            _record_chat_usage(response, usage_out)
            raw = (response["choices"][0]["message"]["content"] or "").strip()
            validated = _parse_and_validate_schema_output(raw, schema)
            if validated is not None:
                return validated
        except Exception as exc:
            logger.debug("[INFERENCE] Direct GBNF schema pass fell back to plain retry: %s", exc)

        retry_msgs = [dict(m) for m in hinted_msgs] + [
            {
                "role": "user",
                "content": "Output ONLY one valid minified JSON object matching the required schema keys; do not include prose or markdown.",
            }
        ]
        plain_retry_kwargs = dict(kwargs)
        plain_retry_kwargs["messages"] = retry_msgs
        plain_retry_kwargs["temperature"] = 0.0
        plain_retry_kwargs["repeat_penalty"] = 1.0
        plain_retry_kwargs["max_tokens"] = eff_max_tok
        plain_retry_kwargs.pop("grammar", None)
        plain_retry_kwargs.pop("response_format", None)
        retry_resp = _call_llama_chat_no_think(
            llm, lock, plain_retry_kwargs, disable_thinking_override=eff_dt
        )
        _record_chat_usage(retry_resp, usage_out)
        retry_raw = (retry_resp["choices"][0]["message"]["content"] or "").strip()
        validated_retry = _parse_and_validate_schema_output(retry_raw, schema)
        if validated_retry is not None:
            return validated_retry
        raise ValueError("Structured LLM output failed JSON schema validation.")

    leaves = _count_fixed_leaves(schema, 0)
    if leaves is not None and 1 <= leaves <= 4:
        gbnf_kwargs = dict(kwargs)
        gbnf_kwargs["messages"] = [dict(m) for m in hinted_msgs]
        gbnf_kwargs["temperature"] = 0.0
        gbnf_kwargs["repeat_penalty"] = 1.0
        _apply_schema_grammar(llm, gbnf_kwargs, schema)
        response = _call_llama_chat_no_think(llm, lock, gbnf_kwargs, disable_thinking_override=eff_dt)
        _record_chat_usage(response, usage_out)
        raw = (response["choices"][0]["message"]["content"] or "").strip()
        validated = _parse_and_validate_schema_output(raw, schema)
        if validated is not None:
            return validated
        gbnf_retry_kwargs = dict(gbnf_kwargs)
        gbnf_retry_kwargs["messages"] = [dict(m) for m in hinted_msgs] + [
            {
                "role": "user",
                "content": "Return ONLY a valid minified JSON object matching every required schema field.",
            }
        ]
        gbnf_retry_kwargs["temperature"] = 0.15
        gbnf_retry_resp = _call_llama_chat_no_think(llm, lock, gbnf_retry_kwargs, disable_thinking_override=eff_dt)
        _record_chat_usage(gbnf_retry_resp, usage_out)
        gbnf_retry_raw = (gbnf_retry_resp["choices"][0]["message"]["content"] or "").strip()
        validated_gbnf_retry = _parse_and_validate_schema_output(gbnf_retry_raw, schema)
        if validated_gbnf_retry is not None:
            return validated_gbnf_retry
        raise ValueError("Structured LLM output failed JSON schema validation.")

    try:
        fast_kwargs = dict(kwargs)
        fast_kwargs["messages"] = [dict(m) for m in hinted_msgs]
        fast_kwargs["temperature"] = 0.0
        fast_kwargs["repeat_penalty"] = 1.0
        fast_kwargs["max_tokens"] = eff_max_tok
        fast_resp = _call_llama_chat_no_think(llm, lock, fast_kwargs, disable_thinking_override=eff_dt)
        _record_chat_usage(fast_resp, usage_out)
        fast_raw = (fast_resp["choices"][0]["message"]["content"] or "").strip()
        validated_fast = _parse_and_validate_schema_output(fast_raw, schema)
        if validated_fast is not None:
            return validated_fast
    except Exception as exc:
        logger.debug("[INFERENCE] Fast JSON path fell back to plain retry/GBNF schema: %s", exc)

    try:
        retry_msgs = [dict(m) for m in hinted_msgs] + [
            {
                "role": "user",
                "content": "Output ONLY one valid minified JSON object matching the required schema keys; do not include prose or markdown.",
            }
        ]
        plain_retry_kwargs = dict(kwargs)
        plain_retry_kwargs["messages"] = retry_msgs
        plain_retry_kwargs["temperature"] = 0.0
        plain_retry_kwargs["repeat_penalty"] = 1.0
        plain_retry_kwargs["max_tokens"] = eff_max_tok
        plain_retry_kwargs.pop("grammar", None)
        plain_retry_kwargs.pop("response_format", None)
        retry_resp = _call_llama_chat_no_think(llm, lock, plain_retry_kwargs, disable_thinking_override=eff_dt)
        _record_chat_usage(retry_resp, usage_out)
        retry_raw = (retry_resp["choices"][0]["message"]["content"] or "").strip()
        validated_retry = _parse_and_validate_schema_output(retry_raw, schema)
        if validated_retry is not None:
            return validated_retry
    except Exception as exc:
        logger.debug("[INFERENCE] Plain JSON retry fell back to GBNF schema: %s", exc)

    gbnf_kwargs = dict(kwargs)
    gbnf_kwargs["messages"] = [dict(m) for m in hinted_msgs]
    gbnf_kwargs["temperature"] = 0.0
    gbnf_kwargs["repeat_penalty"] = 1.0
    gbnf_kwargs["max_tokens"] = min(eff_max_tok, 1280)
    _apply_schema_grammar(llm, gbnf_kwargs, schema)
    response = _call_llama_chat_no_think(llm, lock, gbnf_kwargs, disable_thinking_override=eff_dt)
    _record_chat_usage(response, usage_out)
    raw = (response["choices"][0]["message"]["content"] or "").strip()
    validated = _parse_and_validate_schema_output(raw, schema)
    if validated is not None:
        return validated
    gbnf_retry2 = dict(gbnf_kwargs)
    gbnf_retry2["messages"] = [dict(m) for m in hinted_msgs] + [
        {
            "role": "user",
            "content": "Return ONLY a valid minified JSON object matching every required schema field.",
        }
    ]
    gbnf_retry2["temperature"] = 0.15
    resp2 = _call_llama_chat_no_think(llm, lock, gbnf_retry2, disable_thinking_override=eff_dt)
    _record_chat_usage(resp2, usage_out)
    raw2 = (resp2["choices"][0]["message"]["content"] or "").strip()
    validated2 = _parse_and_validate_schema_output(raw2, schema)
    if validated2 is not None:
        return validated2
    raise ValueError("Structured LLM output failed JSON schema validation.")


def _has_retrieval_prompt_metadata(emb_path: str) -> bool:
    """Return True if an embedder declares retrieval task/prompt metadata."""
    if _resolve_embedder_task(emb_path) == "retrieval":
        return True
    st_file = os.path.join(emb_path, "config_sentence_transformers.json")
    if not os.path.isfile(st_file):
        return False
    try:
        with open(st_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        prompts = data.get("prompts") if isinstance(data, dict) else None
        if isinstance(prompts, dict):
            keys_l = {str(k).strip().lower() for k in prompts.keys()}
            if "retrieval" in keys_l or ("query" in keys_l and "document" in keys_l):
                return True
    except Exception as _sw_exc:
        _log_swallowed(_strata_mod_logger, "inference:L1168", _sw_exc)
    return False


def _discover_local_embedders() -> List[str]:
    """
    Scan MODELS_DIR/embeddings and rank models strictly via neutral model metadata:
    asymmetric retrieval declaration first, then shallower depth / narrower hidden width,
    with lexicographical tie-breaking (zero model-name hardcodes).
    """
    emb_base_dir = os.path.join(MODELS_DIR, "embeddings")
    if not os.path.isdir(emb_base_dir):
        return []
    candidates: List[Tuple[int, int, int, str]] = []
    for d in os.listdir(emb_base_dir):
        full_dir = os.path.join(emb_base_dir, d)
        if not os.path.isdir(full_dir) or d.endswith("-GGUF"):
            continue
        has_retrieval_rank = 0 if _has_retrieval_prompt_metadata(full_dir) else 1
        needs_remote_rank = 0
        num_layers = 999
        hidden_size = 9999
        cfg_file = os.path.join(full_dir, "config.json")
        if os.path.isfile(cfg_file):
            try:
                with open(cfg_file, "r", encoding="utf-8") as fh:
                    cfg_data = json.load(fh)
                if isinstance(cfg_data, dict):
                    if cfg_data.get("auto_map"):
                        needs_remote_rank = 1
                    raw_l = cfg_data.get("num_hidden_layers") or cfg_data.get("n_layers")
                    raw_h = cfg_data.get("hidden_size")
                    if (raw_l is None or raw_h is None) and isinstance(cfg_data.get("text_config"), dict):
                        tc = cfg_data["text_config"]
                        if raw_l is None:
                            raw_l = tc.get("num_hidden_layers") or tc.get("n_layers")
                        if raw_h is None:
                            raw_h = tc.get("hidden_size")
                    if raw_l is not None:
                        num_layers = int(raw_l)
                    if raw_h is not None:
                        hidden_size = int(raw_h)
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                logger.debug("[INFERENCE] Could not parse embedder config '%s': %s", cfg_file, exc)
        candidates.append((needs_remote_rank, has_retrieval_rank, num_layers, hidden_size, d))
    candidates.sort()
    return [c[4] for c in candidates]


def select_optimal_embedder(requested_name: str = "") -> str:
    """
    Resolve an embedding model strictly from explicit argument, configured setting,
    `settings.preferred_embedders`, or sorted local discovery — zero name hardcodes.
    """
    available = _discover_local_embedders()
    req = (requested_name or settings.embedder_model or "").strip()
    if not available:
        return req if req and req.lower() not in ("auto", "default") else "default"

    if req and req.lower() not in ("auto", "default"):
        if req in available:
            return req
        for cand in available:
            if req.lower() in cand.lower():
                return cand
        raise FileNotFoundError(f"Requested embedder '{req}' not found among local models: {available}")

    for pref in (settings.preferred_embedders or ()):
        p_s = str(pref or "").strip()
        if not p_s:
            continue
        if p_s in available:
            return p_s
        for cand in available:
            if p_s.lower() in cand.lower():
                return cand

    return available[0]


def select_optimal_llm(requested_name: str = "") -> str:
    """Resolve a local GGUF LLM from MODELS_DIR/llms via explicit preference or discovery order."""
    llm_base_dir = os.path.join(MODELS_DIR, "llms")
    if not os.path.exists(llm_base_dir):
        raise FileNotFoundError(f"LLM directory does not exist: {llm_base_dir}")

    available = sorted(
        d for d in os.listdir(llm_base_dir)
        if os.path.isdir(os.path.join(llm_base_dir, d))
        and any(f.endswith(".gguf") for f in os.listdir(os.path.join(llm_base_dir, d)))
    )
    if not available:
        raise FileNotFoundError(f"No GGUF LLM models found under {llm_base_dir}")

    req = (requested_name or settings.llm_model or "").strip()
    if req and req.lower() not in ("auto", "default"):
        if req in available:
            return req
        for cand in available:
            if req.lower() in cand.lower():
                return cand
        raise FileNotFoundError(f"Requested LLM '{req}' not found among local models: {available}")

    for pref in (settings.preferred_llms or ()):
        p_s = str(pref or "").strip()
        if p_s in available:
            return p_s
    return available[0]


_GLOBAL_EMBED_CACHE: Dict[Tuple[Any, str, str], List[float]] = {}
_GLOBAL_EMBED_CACHE_LOCK = threading.RLock()


def clear_embedding_cache() -> None:
    """Clear the global in-memory embedding cache."""
    with _GLOBAL_EMBED_CACHE_LOCK:
        _GLOBAL_EMBED_CACHE.clear()


def _encode_with_modes(
    model: Any,
    texts: List[str],
    mode: str = "query",
    batch_size: int = 32,
    lock: Optional[threading.Lock] = None,
) -> List[List[float]]:
    """Encode texts with query/document mode handling and OOM micro-batch recovery."""
    if not texts:
        return []

    if not hasattr(model, "_model_cache_id"):
        try:
            import uuid
            model._model_cache_id = f"{type(model).__name__}_{id(model)}_{uuid.uuid4().hex}"
        except Exception:
            model._model_cache_id = f"{type(model).__name__}_{id(model)}"
    m_id = model._model_cache_id
    cached_map: Dict[int, List[float]] = {}
    missing_indices: List[int] = []
    missing_texts: List[str] = []

    with _GLOBAL_EMBED_CACHE_LOCK:
        for idx, txt in enumerate(texts):
            key = (m_id, txt, mode)
            if key in _GLOBAL_EMBED_CACHE:
                cached_map[idx] = _GLOBAL_EMBED_CACHE[key]
            else:
                missing_indices.append(idx)
                missing_texts.append(txt)

    if not missing_texts:
        return [cached_map[i] for i in range(len(texts))]

    prompt_name = "query" if mode == "query" else "document"
    has_torch = _ensure_torch()

    def _invoke(p_name: Optional[str], t_name: Optional[str], b_size: int, input_texts: List[str]):
        kwargs: Dict[str, Any] = {"convert_to_numpy": True, "batch_size": b_size, "show_progress_bar": False}
        if p_name:
            kwargs["prompt_name"] = p_name
        if t_name:
            kwargs["task"] = t_name
        if lock is not None:
            with lock:
                if has_torch:
                    with torch.inference_mode():
                        return model.encode(input_texts, **kwargs)
                return model.encode(input_texts, **kwargs)
        if has_torch:
            with torch.inference_mode():
                return model.encode(input_texts, **kwargs)
        return model.encode(input_texts, **kwargs)

    attempts = [(prompt_name, "retrieval"), (prompt_name, None), (None, "retrieval"), (None, None)]
    sig_cache = getattr(model, "_working_encode_sig", None)
    if isinstance(sig_cache, dict) and prompt_name in sig_cache and sig_cache[prompt_name] in attempts:
        pref = sig_cache[prompt_name]
        attempts = [pref] + [a for a in attempts if a != pref]

    last_sig_error = None
    computed: Optional[List[List[float]]] = None

    def _remember_sig(p_name: Optional[str], t_name: Optional[str]) -> None:
        try:
            sc = getattr(model, "_working_encode_sig", None)
            if not isinstance(sc, dict):
                sc = {}
                setattr(model, "_working_encode_sig", sc)
            sc[prompt_name] = (p_name, t_name)
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L1359", _sw_exc)

    for p_name, t_name in attempts:
        try:
            res = _invoke(p_name, t_name, batch_size, missing_texts)
            computed = res.tolist() if hasattr(res, "tolist") else [list(r) for r in res]
            _remember_sig(p_name, t_name)
            break
        except (TypeError, ValueError) as arg_err:
            last_sig_error = arg_err
            continue
        except Exception as err:
            if not is_oom_error(err):
                raise err
            if has_torch and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            micro_bs = max(1, batch_size // 4)
            micro_results: List[List[float]] = []
            try:
                for i in range(0, len(missing_texts), micro_bs):
                    sub_res = _invoke(p_name, t_name, micro_bs, missing_texts[i : i + micro_bs])
                    micro_results.extend(sub_res.tolist() if hasattr(sub_res, "tolist") else [list(r) for r in sub_res])
                computed = micro_results
                _remember_sig(p_name, t_name)
                break
            except (TypeError, ValueError) as arg_err:
                last_sig_error = arg_err
                continue
            except Exception as sub_err:
                if is_oom_error(sub_err):
                    if has_torch and torch.cuda.is_available():
                        gc.collect()
                        torch.cuda.empty_cache()
                    continue
                raise sub_err

    if computed is None:
        try:
            if lock is not None:
                with lock:
                    res = model.encode(missing_texts, convert_to_numpy=True)
            else:
                res = model.encode(missing_texts, convert_to_numpy=True)
            computed = res.tolist() if hasattr(res, "tolist") else [list(r) for r in res]
        except Exception as final_err:
            if is_oom_error(final_err) and has_torch and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
                orig_dev = None
                try:
                    orig_dev = getattr(model, "device", None)
                    model.to("cpu")
                    if lock is not None:
                        with lock:
                            res = model.encode(missing_texts, convert_to_numpy=True)
                    else:
                        res = model.encode(missing_texts, convert_to_numpy=True)
                    computed = res.tolist() if hasattr(res, "tolist") else [list(r) for r in res]
                except Exception:
                    raise final_err from last_sig_error
                finally:
                    if orig_dev is not None and str(orig_dev) != "cpu":
                        try:
                            model.to(orig_dev)
                        except Exception:
                            pass
            else:
                raise final_err from last_sig_error

    with _GLOBAL_EMBED_CACHE_LOCK:
        max_size = settings.max_embedding_cache_size
        for idx, txt, emb in zip(missing_indices, missing_texts, computed):
            _GLOBAL_EMBED_CACHE[(m_id, txt, mode)] = emb
            cached_map[idx] = emb
        while len(_GLOBAL_EMBED_CACHE) > max_size:
            try:
                del _GLOBAL_EMBED_CACHE[next(iter(_GLOBAL_EMBED_CACHE))]
            except (StopIteration, KeyError):
                break

    return [cached_map[i] for i in range(len(texts))]


def _resolve_embedder_task(emb_path: str) -> Optional[str]:
    """Read configured or model-declared default task metadata without name heuristics."""
    if getattr(settings, "embedder_task", None):
        return str(settings.embedder_task)
    if not emb_path or not os.path.isdir(emb_path):
        return None
    declared_tasks: List[str] = []
    explicit_default: Optional[str] = None
    for cfg_name in ("config.json", "config_sentence_transformers.json"):
        cfg_file = os.path.join(emb_path, cfg_name)
        if not os.path.isfile(cfg_file):
            continue
        try:
            with open(cfg_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L1437", _sw_exc)
            continue
        if not isinstance(data, dict):
            continue
        if not explicit_default and isinstance(data.get("default_task"), str) and data["default_task"].strip():
            explicit_default = data["default_task"].strip()
        for list_key in ("task_names", "lora_adaptors", "adapters"):
            vals = data.get(list_key)
            if isinstance(vals, list):
                declared_tasks.extend(str(v).strip() for v in vals if isinstance(v, str) and v.strip())
            elif isinstance(vals, dict):
                declared_tasks.extend(str(k).strip() for k in vals.keys() if isinstance(k, str) and k.strip())
        if isinstance(data.get("prompts"), dict) and "retrieval" in data["prompts"]:
            declared_tasks.append("retrieval")
    if explicit_default:
        return explicit_default
    if "retrieval" in declared_tasks:
        return "retrieval"
    return declared_tasks[0] if declared_tasks else None


def _build_embedder_config_kwargs(emb_path: str) -> Dict[str, Any]:
    """
    For multimodal embedder architectures declaring `text_config` alongside
    optional non-text encoder sub-configs (`vision_config`, `audio_config`),
    disable unused encoders when loading for text-only retrieval (zero name hardcodes).
    """
    cfg_file = os.path.join(str(emb_path or ""), "config.json")
    if not os.path.isfile(cfg_file):
        return {}
    try:
        with open(cfg_file, "r", encoding="utf-8") as fh:
            cfg_data = json.load(fh)
        if not isinstance(cfg_data, dict) or not isinstance(cfg_data.get("text_config"), dict):
            return {}
        return {
            k: None
            for k in ("vision_config", "audio_config")
            if cfg_data.get(k) is not None
        }
    except Exception:
        return {}


def _build_embedder_model_kwargs(task_name: Optional[str], device: str) -> Dict[str, Any]:
    mk: Dict[str, Any] = {}
    if task_name:
        mk["default_task"] = task_name
    if "cuda" in str(device).lower() and _ensure_torch() and torch.cuda.is_available():
        mk["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        mk["low_cpu_mem_usage"] = True
    return mk


def _cast_embedder_half_precision(model: Any, device: str) -> Any:
    if model is None or "cuda" not in str(device).lower() or not _ensure_torch():
        return model
    try:
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = model.to(target_dtype)
        torch.cuda.empty_cache()
    except Exception as _sw_exc:
        _log_swallowed(_strata_mod_logger, "inference:L1498", _sw_exc)
    return model


def resolve_embedding_dimension(model: Any) -> int:
    """Resolve embedding dimension of a loaded SentenceTransformer model."""
    import warnings

    modern = getattr(model, "get_embedding_dimension", None)
    if callable(modern):
        try:
            dim = int(modern())
            if dim > 0:
                return dim
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L1513", _sw_exc)
    legacy = getattr(model, "get_sentence_embedding_dimension", None)
    if callable(legacy):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                dim = int(legacy())
            if dim > 0:
                return dim
        except Exception as _sw_exc:
            _log_swallowed(_strata_mod_logger, "inference:L1523", _sw_exc)
    vecs = _encode_with_modes(model, ["strata dimension probe"], mode="document")
    dim = len(vecs[0]) if vecs and vecs[0] else 0
    if dim > 0:
        return dim
    raise RuntimeError("Could not resolve embedding dimension from loaded model.")


def get_adaptive_batch_size(device: str = "cuda", min_batch: int = 8, max_batch: int = 128) -> int:
    """Compute batch size dynamically from free CUDA VRAM headroom."""
    if "cuda" not in str(device).lower() or not _ensure_torch() or not torch.cuda.is_available():
        return 32
    try:
        free_mem, _ = torch.cuda.mem_get_info()
        free_gb = free_mem / (1024 ** 3)
        power = max(3, min(7, math.floor(math.log2(max(1.0, free_gb * 8.0)))))
        return max(min_batch, min(max_batch, int(2 ** power)))
    except Exception:
        return 32


class ModelManager:
    """Capability-driven singleton managing loaded embedder and GGUF LLM weights."""

    _instance: Optional["ModelManager"] = None
    _lock = threading.RLock()

    def __init__(self) -> None:
        self.active_spec: Optional[ProfileSpec] = None
        self.current_profile_name: Optional[str] = None
        self.embedder: Any = None
        self.embedder_name: str = ""
        self.llm: Any = None
        self.llm_name: str = ""
        self.llm_model_path: str = ""
        self._llm_logits_all: bool = False
        self._dim: int = 0
        self._embedder_lock = threading.Lock()
        self._llm_lock = threading.Lock()
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.last_token_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def reset_token_stats(self) -> None:
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def get_token_stats(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "last": dict(self.last_token_usage),
        }

    def _accumulate_usage(self, usage: Dict[str, int]) -> None:
        if not usage:
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        self.total_prompt_tokens += pt
        self.total_completion_tokens += ct
        self.last_token_usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}

    @classmethod
    def get_instance(cls) -> "ModelManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @property
    def profile(self) -> Optional[ProfileSpec]:
        return self.active_spec

    @property
    def active_profile(self) -> Optional[ProfileSpec]:
        return self.active_spec

    def _load_embedder(self, emb_name: str, device: str) -> None:
        from sentence_transformers import SentenceTransformer

        emb_path = os.path.join(MODELS_DIR, "embeddings", emb_name)
        trust_code = resolve_trust_remote_code(emb_path)
        task_name = _resolve_embedder_task(emb_path)
        model_kwargs = _build_embedder_model_kwargs(task_name, device)
        config_kwargs = _build_embedder_config_kwargs(emb_path)
        load_attempts: List[Dict[str, Any]] = []
        if config_kwargs:
            load_attempts.append({"model_kwargs": model_kwargs, "config_kwargs": config_kwargs})
            if task_name:
                load_attempts.append({"model_kwargs": {"default_task": task_name}, "config_kwargs": config_kwargs})
            load_attempts.append({"config_kwargs": config_kwargs})
        load_attempts.append({"model_kwargs": model_kwargs})
        if task_name:
            load_attempts.append({"model_kwargs": {"default_task": task_name}})
        load_attempts.append({})
        last_exc: Optional[Exception] = None
        loaded_emb = None
        for kw in load_attempts:
            try:
                loaded_emb = SentenceTransformer(emb_path, device=device, trust_remote_code=trust_code, **kw)
                break
            except Exception as exc:
                last_exc = exc
        if loaded_emb is None:
            raise last_exc if last_exc is not None else RuntimeError(f"Failed to load embedder: {emb_path}")
        self.embedder = _cast_embedder_half_precision(loaded_emb, device)
        self.embedder_name = emb_name
        self._dim = resolve_embedding_dimension(self.embedder)

    def _load_llm(self, llm_name: str, device: str, *, logits_all: bool) -> None:
        from llama_cpp import Llama

        llm_dir = os.path.join(MODELS_DIR, "llms", llm_name)
        if not os.path.isdir(llm_dir):
            raise FileNotFoundError(f"LLM directory not found: {llm_dir}")
        req_ctx = int(settings.llm_context_length)
        model_file = _select_best_gguf_file(llm_dir, device, req_ctx)
        if device == "cuda":
            try:
                try:
                    from .reranker import LocalReranker
                except (ImportError, ValueError):
                    from reranker import LocalReranker
                if hasattr(LocalReranker, "offload_shared_to_cpu"):
                    LocalReranker.offload_shared_to_cpu()
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "inference:L1653", _sw_exc)
            if _ensure_torch() and torch is not None and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
        eff_ctx, gpu_layers = _compute_optimal_context_and_gpu_layers(model_file, device, req_ctx)
        if eff_ctx != req_ctx:
            logger.info(
                "[INFERENCE] Dynamic context fit adjusted n_ctx %d -> %d (gpu_layers=%d, kv_cache=%s).",
                req_ctx,
                eff_ctx,
                gpu_layers,
                getattr(settings, "llm_kv_cache_type", "q8_0"),
            )
        n_threads = max(1, (os.cpu_count() or 4) - 1)
        self.llm = _instantiate_llama(
            Llama,
            model_path=model_file,
            n_ctx=eff_ctx,
            n_gpu_layers=gpu_layers,
            n_batch=512,
            n_threads=n_threads,
            logits_all=bool(logits_all),
            verbose=False,
        )
        self.llm_name = llm_name
        self.llm_model_path = str(model_file)
        self._llm_logits_all = bool(logits_all)

    def cleanup(self, release_reranker: bool = True) -> None:
        """Release active embedder/LLM weights and reclaim GPU/host memory."""
        with self._lock:
            if self.llm is not None:
                try:
                    self.llm.close()
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "inference:L1688", _sw_exc)
                self.llm = None
            self.llm_name = ""
            self.llm_model_path = ""
            self._llm_logits_all = False
            self.embedder = None
            self.embedder_name = ""
            self._dim = 0
            self.active_spec = None
            self.current_profile_name = None

            if release_reranker:
                try:
                    try:
                        from .reranker import LocalReranker
                    except (ImportError, ValueError):
                        from reranker import LocalReranker
                    LocalReranker.release_shared()
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "inference:L1707", _sw_exc)

            gc.collect()
            if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            _trim_host_memory()

    def initialize_profile(self, profile_type: str, embedder_name: str = "", llm_name: str = "") -> None:
        with self._lock:
            spec = resolve_profile_spec(profile_type)
            device = HardwareProfiler.get_optimal_device()

            if not spec.uses_embedder:
                self.embedder = None
                self.embedder_name = ""
                self._dim = 0
            else:
                target_emb = select_optimal_embedder(embedder_name)
                if self.embedder is None or self.embedder_name != target_emb:
                    self.embedder = None
                    self._load_embedder(target_emb, device)

            if not spec.uses_llm:
                if self.llm is not None:
                    try:
                        self.llm.close()
                    except Exception as _sw_exc:
                        _log_swallowed(_strata_mod_logger, "inference:L1735", _sw_exc)
                self.llm = None
                self.llm_name = ""
                self._llm_logits_all = False
            else:
                target_llm = select_optimal_llm(llm_name)
                cs_mode = str(getattr(settings, "choice_scorer_mode", "auto") or "auto").strip().lower()
                need_logits = bool(
                    spec.uses_choice_scorer
                    and (
                        cs_mode == "llm"
                        or (
                            cs_mode == "auto"
                            and not (spec.uses_reranker and bool(getattr(settings, "use_reranker", False)))
                        )
                    )
                )
                can_reuse_llm = (
                    self.llm is not None
                    and self.llm_name == target_llm
                    and (not need_logits or self._llm_logits_all)
                )
                if not can_reuse_llm:
                    if self.llm is not None:
                        try:
                            self.llm.close()
                        except Exception as _sw_exc:
                            _log_swallowed(_strata_mod_logger, "inference:L1762", _sw_exc)
                        self.llm = None
                    self._llm_logits_all = False
                    self._load_llm(target_llm, device, logits_all=need_logits)

            if os.environ.get("STRATA_LOW_VRAM") == "1" and not spec.uses_reranker:
                try:
                    try:
                        from .reranker import LocalReranker
                    except (ImportError, ValueError):
                        from reranker import LocalReranker
                    LocalReranker.release_shared()
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "inference:L1775", _sw_exc)

            self.active_spec = spec
            self.current_profile_name = spec.code
            gc.collect()
            _trim_host_memory()

    def is_pure_symbolic(self) -> bool:
        return self.current_profile_name == "0"

    def has_embedder(self) -> bool:
        return self.embedder is not None and self._dim > 0

    def has_llm(self) -> bool:
        return self.llm is not None

    def can_synthesize(self) -> bool:
        return self.has_llm()

    def uses_reranker(self) -> bool:
        return bool(self.active_spec.uses_reranker) if self.active_spec is not None else False

    def has_choice_scorer(self) -> bool:
        return self.llm is not None and bool(
            self.active_spec and self.active_spec.uses_choice_scorer and self._llm_logits_all
        )

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    def get_embedding(self, text: str, mode: str = "query") -> List[float]:
        res = self.get_embeddings([text], mode=mode)
        return res[0] if res else []

    def get_embeddings(self, texts: List[str], mode: str = "query") -> List[List[float]]:
        if not texts or self.embedder is None:
            return []
        device = getattr(self.embedder, "device", None)
        dev_str = str(device) if device else "cpu"
        batch_size = get_adaptive_batch_size(dev_str)
        return _encode_with_modes(self.embedder, texts, mode=mode, batch_size=batch_size, lock=self._embedder_lock)

    def generate_text(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        schema: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        few_shot: Optional[List[Dict[str, str]]] = None,
        disable_thinking: Optional[bool] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        attach_schema_hint: Optional[bool] = None,
        logits_processor: Optional[Any] = None,
        schema_decode_mode: Optional[str] = None,
    ) -> str:
        if self.llm is None:
            raise RuntimeError("LLM is not loaded for the active profile.")
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for ex in few_shot or ():
            if isinstance(ex, dict) and ex.get("role") and ex.get("content") is not None:
                messages.append({"role": str(ex["role"]), "content": str(ex["content"])})
        messages.append({"role": "user", "content": prompt})
        eff_temp = float(settings.llm_temperature if temperature is None else temperature)
        eff_seed = settings.llm_seed if seed is None else seed
        kwargs: Dict[str, Any] = {
            "max_tokens": int(max_tokens if max_tokens is not None else settings.llm_max_tokens),
            "temperature": eff_temp,
            "top_p": settings.llm_top_p,
            "repeat_penalty": settings.llm_repeat_penalty,
        }
        if settings.llm_stop_tokens:
            kwargs["stop"] = list(settings.llm_stop_tokens)
        if eff_seed is not None:
            kwargs["seed"] = int(eff_seed)
        usage_out: Dict[str, int] = {}
        try:
            return _generate_llama_with_optional_schema(
                self.llm,
                self._llm_lock,
                messages,
                kwargs,
                schema,
                usage_out=usage_out,
                disable_thinking=disable_thinking,
                attach_schema_hint=attach_schema_hint,
                logits_processor=logits_processor,
                schema_decode_mode=schema_decode_mode,
            )
        finally:
            self._accumulate_usage(usage_out)

    def score_choices(
        self,
        prompt: str,
        candidates: List[str],
        context_desc: str = "",
        candidate_docs: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        """Single-pass 1-token option-label logprob scorer over candidate operation cards."""
        clean_cands: List[str] = []
        seen = set()
        for c in (candidates or ()):
            s = str(c).strip() if c is not None else ""
            if s and s not in seen:
                seen.add(s)
                clean_cands.append(s)
        if not clean_cands or self.llm is None:
            return {}
        capped = clean_cands[:12]
        if len(capped) == 1:
            return {capped[0]: 1.0}

        labels = [chr(ord("A") + i) for i in range(len(capped))]
        label_to_cid = dict(zip(labels, capped))
        ctx_line = f"\nContext: {context_desc}" if context_desc else ""
        docs_map = candidate_docs or {}

        def _fmt_opt(cid: str) -> str:
            doc = str(docs_map.get(cid, "") or "").strip()
            if not doc or doc == cid:
                return cid
            compact = " ".join(doc.split())
            if len(compact) > 160:
                compact = compact[:157] + "..."
            return f"{cid} — {compact}"

        opts_block = "\n".join(f"{lbl}) {_fmt_opt(cid)}" for lbl, cid in zip(labels, capped))
        sys_p = (
            f"Select the single best next operation option ({labels[0]}-{labels[-1]}). "
            "Reply with ONLY the single capital letter."
        )
        usr_p = f"Goal: {prompt}{ctx_line}\nOptions:\n{opts_block}\nAnswer ({labels[0]}-{labels[-1]}):"
        call_kwargs: Dict[str, Any] = {
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": max(20, len(capped) * 2),
        }
        if settings.llm_seed is not None:
            call_kwargs["seed"] = int(settings.llm_seed)
        try:
            resp = _call_llama_chat_no_think(self.llm, self._llm_lock, call_kwargs)
            token_lps = _extract_first_token_top_logprobs(resp)
            return _map_label_logprobs_to_probs(token_lps, label_to_cid)
        except Exception as err:
            logger.debug("[INFERENCE] Constrained choice scoring skipped: %s", err)
            return {}
