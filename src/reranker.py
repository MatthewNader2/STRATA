"""
src/reranker.py — Pluggable neural cross-encoder / listwise reranker for STRATA Layer 1.

Ranks API documentation strings cleanly via batched FP16/BF16 inference
with score calibration and VRAM-aware GPU residency.
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from .telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.reranker")

import inspect
import json
import math
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, TypeVar

_T = TypeVar("_T")

try:
    from .config import MODELS_DIR, settings
    from .conformal_calibrator import analytical_conformal_band
    from .log_config import get_logger
    from .token_budget import fit_text_to_token_budget, resolve_reranker_max_length
    from .utils import is_oom_error
except (ImportError, ValueError):
    from config import MODELS_DIR, settings
    from conformal_calibrator import analytical_conformal_band
    from log_config import get_logger
    from token_budget import fit_text_to_token_budget, resolve_reranker_max_length
    from utils import is_oom_error

torch = None
AutoModel = None
AutoModelForSequenceClassification = None
AutoTokenizer = None
_TORCH_AVAILABLE: Optional[bool] = None

_SHARED_RERANKERS: Dict[Tuple[str, str, bool], "LocalReranker"] = {}
_SHARED_RERANKER_LOCK = threading.RLock()

logger = get_logger("reranker")


def _ensure_reranker_imports() -> bool:
    """Lazily import torch and transformers auto classes only when reranking is active."""
    global torch, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, _TORCH_AVAILABLE
    if _TORCH_AVAILABLE is not None:
        return _TORCH_AVAILABLE
    try:
        import torch as _torch
        from transformers import (
            AutoModel as _AutoModel,
            AutoModelForSequenceClassification as _AutoSeqCls,
            AutoTokenizer as _AutoTokenizer,
        )

        torch = _torch
        AutoModel = _AutoModel
        AutoModelForSequenceClassification = _AutoSeqCls
        AutoTokenizer = _AutoTokenizer
        _TORCH_AVAILABLE = True
    except ImportError:
        torch = None
        AutoModel = None
        AutoModelForSequenceClassification = None
        AutoTokenizer = None
        _TORCH_AVAILABLE = False
    return _TORCH_AVAILABLE


def get_available_rerankers() -> List[str]:
    """Scan configured rerankers directory cleanly for available local reranker models."""
    r_dir = settings.rerankers_dir or os.path.join(MODELS_DIR, "rerankers")
    if not os.path.exists(r_dir):
        return []
    discovered = sorted(
        d for d in os.listdir(r_dir)
        if os.path.isdir(os.path.join(r_dir, d)) and not d.startswith(".")
    )
    prefs = [str(p).strip() for p in (settings.preferred_rerankers or ()) if str(p).strip()]
    if not prefs:
        return discovered
    ordered = [d for p in prefs for d in discovered if p == d or p.lower() in d.lower()]
    ordered.extend(d for d in discovered if d not in ordered)
    return list(dict.fromkeys(ordered))


def get_available_decision_models() -> List[str]:
    """Scan configured decision_models directory for opt-in System-One decision models."""
    d_dir = getattr(settings, "decision_models_dir", None) or os.path.join(MODELS_DIR, "decision_models")
    if not d_dir or not os.path.exists(d_dir):
        return []
    return sorted(
        d
        for d in os.listdir(d_dir)
        if not d.startswith(".")
        and os.path.isdir(os.path.join(d_dir, d))
        and os.path.isfile(os.path.join(d_dir, d, "config.json"))
    )


class LocalReranker:
    """Pluggable local cross-encoder / listwise neural document reranker."""

    @classmethod
    def get_shared(cls, model_name_or_path: Optional[str] = None, device: str = "auto") -> "LocalReranker":
        """Return a process-wide cached LocalReranker instance."""
        with _SHARED_RERANKER_LOCK:
            norm_name = model_name_or_path or settings.reranker_model or ""
            if not norm_name:
                avail = get_available_rerankers()
                if not avail:
                    raise FileNotFoundError(
                        f"No reranker model specified and none found in '{settings.rerankers_dir}'."
                    )
                norm_name = avail[0]

            norm_dev = device
            if device == "auto":
                env_dev = os.environ.get("STRATA_RERANKER_DEVICE", "").strip().lower()
                if env_dev:
                    norm_dev = env_dev
                else:
                    norm_dev = "cuda" if (_ensure_reranker_imports() and torch.cuda.is_available()) else "cpu"

            key = (norm_name, norm_dev, bool(os.environ.get("STRATA_RERANKER_CPU_OFFLOAD") == "1"))
            inst = _SHARED_RERANKERS.get(key)
            if inst is None or getattr(inst, "model", None) is None:
                inst = cls(model_name_or_path=norm_name, device=norm_dev)
                _SHARED_RERANKERS[key] = inst
            return inst

    @classmethod
    def offload_shared_to_cpu(cls) -> None:
        """Move cached shared reranker weights to CPU to free GPU VRAM without unloading."""
        with _SHARED_RERANKER_LOCK:
            moved = False
            for inst in _SHARED_RERANKERS.values():
                if getattr(inst, "model", None) is None:
                    continue
                with inst._lock:
                    try:
                        if inst._model_device_type() != "cpu":
                            inst.model.to("cpu")
                            moved = True
                    except Exception as _sw_exc:
                        _log_swallowed(_strata_mod_logger, "reranker:L145", _sw_exc)
            if moved and torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "reranker:L150", _sw_exc)

    @classmethod
    def release_shared(cls) -> None:
        """Release cached shared reranker instances to reclaim VRAM/RAM."""
        with _SHARED_RERANKER_LOCK:
            for inst in _SHARED_RERANKERS.values():
                try:
                    if hasattr(inst, "model"):
                        inst.model = None
                    if hasattr(inst, "_tokenizer"):
                        inst._tokenizer = None
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "reranker:L163", _sw_exc)
            _SHARED_RERANKERS.clear()
            if torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "reranker:L169", _sw_exc)

    @staticmethod
    def _resolve_device_and_dtype(device: str) -> Tuple[str, object, bool]:
        _ensure_reranker_imports()
        cuda_available = bool(torch is not None and torch.cuda.is_available())
        req = str(device or "auto").strip().lower()
        env_dev = os.environ.get("STRATA_RERANKER_DEVICE", "").strip().lower() if req == "auto" else ""
        eff_req = env_dev or req
        eff_dev = ("cuda" if cuda_available else "cpu") if eff_req == "auto" else eff_req

        if not cuda_available or eff_dev == "cpu":
            return ("cpu", "auto", False)

        force_offload = os.environ.get("STRATA_RERANKER_CPU_OFFLOAD") == "1"
        if eff_dev == "cuda":
            use_bf16 = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            target_dtype = torch.bfloat16 if use_bf16 else torch.float16
            if force_offload:
                return ("cuda", target_dtype, True)
            headroom_bytes = int(getattr(settings, "reranker_vram_headroom_mb", 1600) or 1600) * 1024 * 1024
            try:
                free_b, _ = torch.cuda.mem_get_info()
                low_vram = free_b < headroom_bytes
            except Exception:
                low_vram = False
            return ("cuda", target_dtype, low_vram)
        return (eff_dev, "auto", force_offload)

    def __init__(self, model_name_or_path: Optional[str] = None, device: str = "auto") -> None:
        self._force_cpu_offload = bool(os.environ.get("STRATA_RERANKER_CPU_OFFLOAD") == "1")
        self._tokenizer: Any = None
        self._is_cross_encoder = False
        self._is_decision_model = False
        self._cached_param_bytes: Optional[int] = None
        if not _ensure_reranker_imports():
            logger.warning("[RERANKER] torch/transformers unavailable; neural reranking disabled.")
            self.device = "cpu"
            self.target_dtype: object = "auto"
            self.offload_to_cpu = False
            self.model_name = model_name_or_path or self._resolve_default_model()
            self.model = None
            self._supports_max_query_len = False
            self._lock = threading.Lock()
            return

        self.device, self.target_dtype, self.offload_to_cpu = self._resolve_device_and_dtype(device)
        self.model_name = model_name_or_path or self._resolve_default_model()
        self.model = None
        self._supports_max_query_len = False
        self._lock = threading.Lock()
        self._load_model()
        self._cached_param_bytes = None
        self._model_param_bytes()

    def _resolve_default_model(self) -> str:
        if settings.reranker_model:
            return settings.reranker_model
        available = get_available_rerankers()
        if available:
            return available[0]
        raise FileNotFoundError(
            f"No reranker model configured or present in '{settings.rerankers_dir}'."
        )

    def _model_device_type(self) -> str:
        if self.model is None:
            return "cpu"
        try:
            return str(next(self.model.parameters()).device.type).lower()
        except StopIteration:
            return str(self.device).lower()
        except Exception:
            return "cpu"

    def _load_model(self) -> None:
        r_dir = settings.rerankers_dir or os.path.join(MODELS_DIR, "rerankers")
        d_dir = getattr(settings, "decision_models_dir", None) or os.path.join(MODELS_DIR, "decision_models")
        cand_paths = [
            self.model_name,
            os.path.join(r_dir, self.model_name),
            os.path.join(str(d_dir), self.model_name),
        ]
        model_path = next((str(p) for p in cand_paths if os.path.exists(p)), self.model_name)
        load_target = "cpu" if self.offload_to_cpu else self.device

        load_dtype: object = self.target_dtype
        in_decision_dir = False
        try:
            in_decision_dir = (
                os.path.commonpath([os.path.abspath(model_path), os.path.abspath(str(d_dir))])
                == os.path.abspath(str(d_dir))
            )
        except ValueError:
            in_decision_dir = False
        has_decision_meta = False
        has_auto_map = False
        arch_list: List[str] = []
        cfg_path = os.path.join(model_path, "config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as cfg_fh:
                    cfg_data = json.load(cfg_fh)
                if isinstance(cfg_data, dict):
                    has_decision_meta = any(str(k).endswith("_decision_version") for k in cfg_data)
                    has_auto_map = bool(cfg_data.get("auto_map"))
                    raw_arch = cfg_data.get("architectures")
                    if isinstance(raw_arch, list):
                        arch_list = [str(a) for a in raw_arch]
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                logger.debug("[RERANKER] Could not inspect config '%s': %s", cfg_path, exc)
        if in_decision_dir or has_decision_meta:
            load_dtype = "auto"

        trust_code = False
        try:
            try:
                from .inference import resolve_trust_remote_code
            except (ImportError, ValueError):
                from inference import resolve_trust_remote_code
            trust_code = resolve_trust_remote_code(model_path)
        except PermissionError:
            raise
        except Exception:
            trust_code = False

        prefer_seq_cls = (
            not has_auto_map
            and not in_decision_dir
            and not has_decision_meta
            and (
                any("SequenceClassification" in a for a in arch_list)
                or not arch_list
            )
        )
        self._score_is_cosine: bool = False
        try:
            if prefer_seq_cls:
                try:
                    loaded = AutoModelForSequenceClassification.from_pretrained(
                        model_path,
                        trust_remote_code=trust_code,
                        torch_dtype=self.target_dtype if self.target_dtype != "auto" else None,
                    )
                    self._is_cross_encoder = True
                    self._is_decision_model = False
                    self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_code)
                except Exception as seq_err:
                    logger.debug("[RERANKER] SeqCls load skipped for '%s', trying AutoModel: %s", self.model_name, seq_err)
                    prefer_seq_cls = False
            if not prefer_seq_cls:
                try:
                    loaded = AutoModel.from_pretrained(
                        model_path,
                        trust_remote_code=trust_code,
                        dtype=load_dtype,
                    )
                except TypeError:
                    loaded = AutoModel.from_pretrained(
                        model_path,
                        trust_remote_code=trust_code,
                        torch_dtype=load_dtype,
                    )
                self._is_cross_encoder = False
                self._is_decision_model = False
            try:
                self.model = loaded.to(load_target)
            except Exception as move_err:
                if is_oom_error(move_err) and load_target != "cpu":
                    logger.warning("[RERANKER] CUDA OOM moving '%s'; falling back to CPU offload.", self.model_name)
                    if torch is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.offload_to_cpu = True
                    self.model = loaded.to("cpu")
                else:
                    raise
            self.model.eval()
            if self._is_cross_encoder:
                self._supports_max_query_len = False
                self._score_is_cosine = False
            elif hasattr(self.model, "rerank"):
                self._is_cross_encoder = False
                self._is_decision_model = False
                self._score_is_cosine = True
                try:
                    self._supports_max_query_len = "max_query_length" in inspect.signature(self.model.rerank).parameters
                except Exception:
                    self._supports_max_query_len = False
            elif callable(getattr(self.model, "predict", None)):
                self._is_decision_model = True
                self._is_cross_encoder = False
                self._supports_max_query_len = False
                self._score_is_cosine = False
            else:
                # Last resort: free bare AutoModel before attempting SequenceClassification
                del loaded
                self.model = None
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cls_loaded = AutoModelForSequenceClassification.from_pretrained(
                    model_path,
                    trust_remote_code=trust_code,
                    torch_dtype=self.target_dtype if self.target_dtype != "auto" else None,
                )
                self.model = cls_loaded.to("cpu" if self.offload_to_cpu else load_target)
                self.model.eval()
                self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_code)
                self._is_cross_encoder = True
                self._is_decision_model = False
                self._score_is_cosine = False
                self._supports_max_query_len = False
        except Exception as e:
            logger.error("[RERANKER] Failed to load reranker '%s': %s", self.model_name, e)
            self.model = None
            self._tokenizer = None
            self._is_cross_encoder = False
            self._is_decision_model = False
            self._score_is_cosine = False
            self._supports_max_query_len = False
        self._platt_calibration: Optional[Any] = None

    def fit_platt_calibration(
        self,
        raw_scores: Sequence[float],
        labels: Sequence[int],
        *,
        l2_reg: float = 1e-3,
    ) -> Any:
        """
        Fit monotonic temperature / Platt probability calibration (`optimization.retrieval_opt`)
        from held-out reranker `(score, binary_label)` pairs. Activates only when converged
        and `calibrated_ece <= raw_ece`.
        """
        try:
            from .optimization.retrieval_opt import fit_temperature_platt_calibration
        except (ImportError, ValueError):
            from optimization.retrieval_opt import fit_temperature_platt_calibration
        res = fit_temperature_platt_calibration(raw_scores, labels, l2_reg=l2_reg)
        if res.converged and res.calibrated_ece <= res.raw_ece + 1e-6:
            self._platt_calibration = res
        return res

    def apply_calibrated_score(self, raw_sc: float) -> float:
        """Return Platt-calibrated probability when fitted, else default monotonic mapping."""
        cal = getattr(self, "_platt_calibration", None)
        if cal is not None:
            return float(cal.calibrate_scalar(raw_sc))
        return self._calibrate_score(raw_sc, is_cosine_model=self._score_is_cosine)

    def auto_calibrate_platt_from_pairs(
        self,
        query_doc_pairs: Sequence[Tuple[str, str]],
        labels: Sequence[int],
        *,
        l2_reg: float = 1e-3,
    ) -> Optional[Any]:
        """
        Score `(query, doc)` pairs with this reranker, recover logits if bounded in
        `(0, 1)`, and fit convex Platt calibration to slash ECE while preserving AUC.
        """
        if not query_doc_pairs or len(query_doc_pairs) != len(labels):
            return None
        scores: List[float] = []
        for q_txt, d_txt in query_doc_pairs:
            sc_list = self.score_documents(str(q_txt), [str(d_txt)])
            scores.append(float(sc_list[0]) if sc_list else 0.0)
        if scores and min(scores) >= 0.0 and max(scores) <= 1.0:
            logits = [
                math.log(max(1e-4, min(1.0 - 1e-4, s)) / (1.0 - max(1e-4, min(1.0 - 1e-4, s))))
                for s in scores
            ]
        else:
            logits = scores
        return self.fit_platt_calibration(logits, labels, l2_reg=l2_reg)

    @staticmethod
    def _calibrate_score(raw_sc: float, is_cosine_model: bool = False) -> float:
        """
        Map raw reranker scores monotonically onto (0, 1):
          - Bounded similarity scores [-1, 1] scale linearly to [0, 1].
          - Unbounded logit scores map via standard logistic sigmoid.
        """
        val = float(raw_sc)
        if is_cosine_model:
            return (max(-1.0, min(1.0, val)) + 1.0) / 2.0
        logit = max(-60.0, min(60.0, val))
        return 1.0 / (1.0 + math.exp(-logit))

    @staticmethod
    def _autocast_context(active_dev: str, target_dtype: Any) -> Any:
        if (
            torch is not None
            and active_dev == "cuda"
            and target_dtype in (torch.float16, torch.bfloat16)
            and hasattr(torch, "amp")
            and hasattr(torch.amp, "autocast")
        ):
            return torch.amp.autocast("cuda", dtype=target_dtype)
        import contextlib
        return contextlib.nullcontext()

    def _model_param_bytes(self) -> int:
        if self._cached_param_bytes is not None:
            return self._cached_param_bytes
        if getattr(self, "model", None) is None:
            return 0
        total = 0
        try:
            for p in self.model.parameters():
                total += int(p.numel()) * int(p.element_size())
        except Exception:
            total = 0
        self._cached_param_bytes = total
        return total

    def _should_offload_after_batch(self) -> bool:
        if self._force_cpu_offload:
            return True
        if torch is None or self.device != "cuda" or not torch.cuda.is_available():
            return False
        headroom_bytes = int(getattr(settings, "reranker_vram_headroom_mb", 1600) or 1600) * 1024 * 1024
        keep_bytes = min(headroom_bytes, 512 * 1024 * 1024)
        try:
            free_b, _ = torch.cuda.mem_get_info()
            return free_b < keep_bytes
        except Exception:
            return False

    def _has_gpu_promotion_headroom(self) -> bool:
        if torch is None or self.device != "cuda" or not torch.cuda.is_available():
            return False
        headroom_bytes = int(getattr(settings, "reranker_vram_headroom_mb", 1600) or 1600) * 1024 * 1024
        keep_bytes = min(headroom_bytes, 512 * 1024 * 1024)
        min_bytes = self._model_param_bytes() + keep_bytes + 256 * 1024 * 1024
        try:
            free_b, _ = torch.cuda.mem_get_info()
            return free_b >= min_bytes
        except Exception:
            return True

    def _infer_cross_encoder_batch(
        self,
        items: Sequence[Tuple[str, List[str]]],
        active_dev: str,
    ) -> Optional[List[Optional[List[Tuple[int, float]]]]]:
        if self._tokenizer is None or torch is None:
            return None
        flat_q: List[str] = []
        flat_d: List[str] = []
        spans: List[Optional[Tuple[int, int]]] = []
        for query, docs in items:
            if not docs:
                spans.append(None)
                continue
            start = len(flat_q)
            for doc in docs:
                flat_q.append(query)
                flat_d.append(doc)
            spans.append((start, len(flat_q)))

        if not flat_q:
            return [[] for _ in items]

        all_logits: List[float] = []
        chunk_size = 64
        idx = 0
        while idx < len(flat_q):
            sub_q = flat_q[idx : idx + chunk_size]
            sub_d = flat_d[idx : idx + chunk_size]
            try:
                enc = self._tokenizer(
                    sub_q,
                    sub_d,
                    padding=True,
                    truncation=True,
                    max_length=self._effective_max_length(),
                    return_tensors="pt",
                )
                enc = {k: v.to(active_dev) for k, v in enc.items()}
                outputs = self.model(**enc)
                logits = outputs.logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    vals = logits[:, -1].detach().float().cpu().tolist()
                else:
                    vals = logits.view(-1).detach().float().cpu().tolist()
                all_logits.extend(float(v) for v in vals)
                idx += len(sub_q)
            except Exception as err:
                is_oom = is_oom_error(err)
                if is_oom and chunk_size > 1:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    chunk_size = max(1, chunk_size // 2)
                    continue
                raise

        out: List[Optional[List[Tuple[int, float]]]] = []
        for span in spans:
            if span is None:
                out.append([])
            else:
                s, e = span
                out.append([(doc_i, all_logits[s + doc_i]) for doc_i in range(e - s)])
        return out

    def _effective_max_length(self) -> int:
        return resolve_reranker_max_length(self.model, getattr(self, "_tokenizer", None))

    @staticmethod
    def _is_overflow_err(exc: Exception) -> bool:
        return isinstance(exc, (ValueError, IndexError, RuntimeError))

    def _run_with_device_residency(self, fn: Callable[[str], _T]) -> _T:
        """Promote CPU-offloaded weights to CUDA when headroom allows, run `fn(active_dev)`, and offload if tight."""
        active_dev = self._model_device_type()
        try:
            if (
                self.device == "cuda"
                and not self._force_cpu_offload
                and active_dev != "cuda"
                and self._has_gpu_promotion_headroom()
            ):
                try:
                    self.model.to("cuda")
                    active_dev = "cuda"
                except Exception as move_err:
                    logger.debug("[RERANKER] GPU promotion skipped, running on '%s': %s", active_dev, move_err)
                    active_dev = self._model_device_type()
            return fn(active_dev)
        finally:
            if active_dev == "cuda" and self.model is not None and self._should_offload_after_batch():
                try:
                    self.model.to("cpu")
                    if torch is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as _sw_exc:
                    _log_swallowed(_strata_mod_logger, "reranker:L519", _sw_exc)

    @property
    def is_decision_model(self) -> bool:
        return bool(self._is_decision_model)

    @staticmethod
    def _extract_decision_candidate_key(doc: str, idx: int, used: Set[str]) -> str:
        """Extract a clean, unique candidate identifier (preferring explicit `operation:` metadata line)."""
        lines = [ln.strip() for ln in (doc or "").strip().splitlines() if ln.strip()]
        raw_id = ""
        for ln in lines:
            low_ln = ln.lower()
            if low_ln.startswith("operation:") or low_ln.startswith("id:") or low_ln.startswith("morphism_id:"):
                raw_id = ln.split(":", 1)[1].strip()
                break
        if not raw_id and lines:
            first_line = lines[0]
            if ":" in first_line and first_line.split(":", 1)[0].strip().lower() in ("module", "domain", "package"):
                raw_id = first_line.split(":", 1)[1].strip()
            else:
                head = first_line
                for sep in (":", "(", "—", "|"):
                    if sep in head:
                        head = head.split(sep, 1)[0].strip()
                raw_id = head
        tok = raw_id.split()[0] if raw_id.split() else ""
        cleaned = "".join(ch for ch in tok if ch.isalnum() or ch in ("_", ".", "-")).strip("._-")
        cleaned = cleaned[:48]
        if not cleaned or cleaned == "__none__":
            cleaned = f"op_{idx}"
        cand = cleaned
        suffix = 2
        while cand in used or cand == "__none__":
            cand = f"{cleaned[:42]}_{suffix}"
            suffix += 1
        used.add(cand)
        return cand

    def _predict_decision_noul(self, query: str, doc: str) -> float:
        """Evaluate step/capability semantic relevance (`noul`) for a single candidate document against `query`."""
        def _call(doc_txt: str) -> float:
            out = self.model.predict({
                "state": f"User request:\n{query}\n\nCandidate operation specification:\n{doc_txt}",
                "questions": {
                    "entail": {
                        "type": "noul",
                        "instructions": (
                            "Is the candidate operation semantically relevant for performing the requested step "
                            "or capability (even if some arguments are supplied separately or other steps are needed)?"
                        ),
                        "criteria": None,
                    }
                },
            })
            val = float(out["answers"]["entail"]["noul"])
            return max(0.0, min(1.0, val))

        clean_doc = (doc or "").strip() or "candidate operation"
        try:
            return _call(clean_doc)
        except ValueError as exc:
            if self._is_overflow_err(exc):
                _doc_cap = max(64, self._effective_max_length() // 2)
                return _call(fit_text_to_token_budget(clean_doc, _doc_cap))
            raise

    def _infer_decision_model_scores(
        self,
        query: str,
        documents: List[str],
        *,
        independent: bool = False,
    ) -> List[float]:
        """Score documents using single-pass `shared_state` (`noul` batch or `choice` with real keys + `__none__`)."""
        if not documents:
            return []
        clean_docs = [(d or "").strip() or f"candidate operation {i}" for i, d in enumerate(documents)]
        if len(clean_docs) == 1:
            return [self._predict_decision_noul(query, clean_docs[0])]

        if independent:
            def _call_shared_noul(docs_list: Sequence[str]) -> List[float]:
                questions = {
                    f"doc_{i}": {
                        "type": "noul",
                        "instructions": (
                            "Is the following operation semantically relevant to the user request "
                            "(even if part of a multi-step workflow or missing arguments)?\n\n"
                            f"Operation:\n{doc_i}"
                        ),
                        "criteria": None,
                    }
                    for i, doc_i in enumerate(docs_list)
                }
                out = self.model.predict({
                    "state": f"User request:\n{query}",
                    "questions": questions,
                })
                answers = out["answers"]
                return [max(0.0, min(1.0, float(answers[f"doc_{i}"]["noul"]))) for i in range(len(docs_list))]

            try:
                return _call_shared_noul(clean_docs)
            except ValueError as exc:
                if self._is_overflow_err(exc):
                    try:
                        _doc_cap = max(64, self._effective_max_length() // 2)
                        return _call_shared_noul([fit_text_to_token_budget(d, _doc_cap) for d in clean_docs])
                    except ValueError as exc2:
                        if self._is_overflow_err(exc2):
                            return [self._predict_decision_noul(query, d) for d in clean_docs]
                        raise
                raise

        used_keys: Set[str] = set()
        cand_keys = [self._extract_decision_candidate_key(d, i, used_keys) for i, d in enumerate(clean_docs)]

        def _call_choice(docs_list: Sequence[str]) -> Dict[str, float]:
            criteria = {k: d for k, d in zip(cand_keys, docs_list)}
            criteria["__none__"] = "None of the listed operations are relevant to this request."
            out = self.model.predict({
                "state": query,
                "questions": {
                    "pick": {
                        "type": "choice",
                        "instructions": (
                            "Select the single operation most semantically relevant to performing this step, "
                            "or __none__ if no listed operation applies."
                        ),
                        "criteria": criteria,
                    }
                },
            })
            return out["answers"]["pick"]["probabilities"]

        try:
            probs = _call_choice(clean_docs)
        except ValueError as exc:
            if self._is_overflow_err(exc):
                _doc_cap = max(64, self._effective_max_length() // 2)
                probs = _call_choice([fit_text_to_token_budget(d, _doc_cap) for d in clean_docs])
            else:
                raise

        c_probs = [max(0.0, float(probs.get(k, 0.0))) for k in cand_keys]
        p_none = max(0.0, min(1.0, float(probs.get("__none__", 0.0))))
        p_in = max(0.0, min(1.0, 1.0 - p_none))
        c_max = max(c_probs, default=0.0)
        if c_max <= 0.0:
            return [0.0] * len(clean_docs)
        return [max(0.0, min(1.0, p_in * (c / c_max))) for c in c_probs]

    def score_typed_choices(
        self,
        state: str,
        choices: Dict[str, str],
        instructions: str,
        *,
        include_none: bool = False,
    ) -> Dict[str, float]:
        """Score a calibrated multi-way `choice` over named candidates (with optional `__none__` abstention)."""
        if self.model is None or not self._is_decision_model or not choices:
            return {}

        def _exec(_dev: str) -> Dict[str, float]:
            def _call(max_chars: Optional[int]) -> Dict[str, float]:
                criteria: Dict[str, str] = {}
                for k, desc in choices.items():
                    ks = str(k)
                    ds = (str(desc or "").strip() or ks)
                    if max_chars is not None:
                        ds = ds[:max_chars]
                    criteria[ks] = ds
                if include_none and "__none__" not in criteria:
                    criteria["__none__"] = "None of the listed options apply to the user request."
                out = self.model.predict({
                    "state": state,
                    "questions": {
                        "pick": {
                            "type": "choice",
                            "instructions": instructions,
                            "criteria": criteria,
                        }
                    },
                })
                probs = out["answers"]["pick"]["probabilities"]
                return {k: max(0.0, min(1.0, float(probs.get(k, 0.0)))) for k in criteria}

            try:
                return _call(None)
            except ValueError as exc:
                if self._is_overflow_err(exc):
                    return _call(512)
                raise

        with self._lock:
            try:
                return self._run_with_device_residency(_exec)
            except Exception as e:
                logger.error("[RERANKER] Typed choice scoring failed: %s", e)
                return {}

    def verify_entailment(self, user_prompt: str, pipeline_summary: str) -> Optional[float]:
        """Evaluate binary compositional entailment (`noul`) for a candidate pipeline against `user_prompt`."""
        if self.model is None or not self._is_decision_model:
            return None

        def _exec(_dev: str) -> float:
            def _call(summary_txt: str) -> float:
                out = self.model.predict({
                    "state": f"User request:\n{user_prompt}\n\nCandidate operation pipeline:\n{summary_txt}",
                    "questions": {
                        "entailed": {
                            "type": "noul",
                            "instructions": (
                                "Do the listed candidate operation(s), taken together as a pipeline, "
                                "faithfully match the user request's requested actions, direction/polarity, "
                                "and deliverable without substituting an incompatible or unrelated operation?"
                            ),
                            "criteria": None,
                        }
                    },
                })
                return max(0.0, min(1.0, float(out["answers"]["entailed"]["noul"])))

            clean_sum = (pipeline_summary or "").strip() or "(empty pipeline)"
            try:
                return _call(clean_sum)
            except ValueError as exc:
                if self._is_overflow_err(exc):
                    _sum_cap = max(64, self._effective_max_length() // 2)
                    return _call(fit_text_to_token_budget(clean_sum, _sum_cap))
                raise

        with self._lock:
            try:
                return self._run_with_device_residency(_exec)
            except Exception as e:
                logger.error("[RERANKER] Decision entailment verification failed: %s", e)
                return None

    def decide_slots_shared_state(
        self,
        raw_prompt: str,
        slot_questions: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Answer all boolean/closed-enum slot questions in ONE single `shared_state` forward pass."""
        if self.model is None or not self._is_decision_model or not slot_questions:
            return {}

        def _exec(_dev: str) -> Dict[str, Dict[str, Any]]:
            out = self.model.predict({
                "state": raw_prompt,
                "questions": slot_questions,
            })
            return dict(out.get("answers") or {})

        with self._lock:
            try:
                return self._run_with_device_residency(_exec)
            except Exception as e:
                logger.error("[RERANKER] Shared-state slot decision failed: %s", e)
                return {}

    def _infer_batch_raw_scores(
        self,
        items: Sequence[Tuple[str, List[str]]],
    ) -> List[Optional[List[Tuple[int, float]]]]:
        if not items:
            return []

        def _exec(active_dev: str) -> List[Optional[List[Tuple[int, float]]]]:
            if self._is_decision_model:
                dec_out: List[Optional[List[Tuple[int, float]]]] = []
                for query, documents in items:
                    if not documents:
                        dec_out.append([])
                        continue
                    try:
                        scores = self._infer_decision_model_scores(query, list(documents), independent=False)
                        dec_out.append([(doc_i, sc) for doc_i, sc in enumerate(scores)])
                    except Exception as item_err:
                        logger.error("[RERANKER] Decision model scoring failed: %s", item_err)
                        dec_out.append(None)
                return dec_out

            if torch is not None:
                with torch.inference_mode(), self._autocast_context(active_dev, self.target_dtype):
                    if self._is_cross_encoder:
                        ce_res = self._infer_cross_encoder_batch(items, active_dev)
                        if ce_res is not None:
                            return ce_res
                    results_out: List[Optional[List[Tuple[int, float]]]] = []
                    for query, documents in items:
                        if not documents:
                            results_out.append([])
                            continue
                        rerank_kwargs: Dict[str, Any] = {"top_n": len(documents)}
                        if self._supports_max_query_len:
                            rerank_kwargs["max_query_length"] = 512
                        try:
                            raw_res = self.model.rerank(query, documents, **rerank_kwargs)
                        except Exception as item_err:
                            logger.error("[RERANKER] Batch item execution failed: %s", item_err)
                            results_out.append(None)
                            continue
                        parsed: List[Tuple[int, float]] = []
                        for idx, res in enumerate(raw_res or ()):
                            if isinstance(res, dict):
                                doc_idx = int(res.get("index", idx))
                                raw_score = float(res.get("relevance_score", res.get("score", 0.0)))
                            else:
                                doc_idx = idx
                                raw_score = float(res)
                            parsed.append((doc_idx, raw_score))
                        results_out.append(parsed)
                    return results_out

            results_no_torch: List[Optional[List[Tuple[int, float]]]] = []
            for query, documents in items:
                if not documents:
                    results_no_torch.append([])
                    continue
                rerank_kwargs = {"top_n": len(documents)}
                if self._supports_max_query_len:
                    rerank_kwargs["max_query_length"] = 512
                raw_res = self.model.rerank(query, documents, **rerank_kwargs)
                parsed_nt: List[Tuple[int, float]] = []
                for idx, res in enumerate(raw_res or ()):
                    if isinstance(res, dict):
                        doc_idx = int(res.get("index", idx))
                        raw_score = float(res.get("relevance_score", res.get("score", 0.0)))
                    else:
                        doc_idx = idx
                        raw_score = float(res)
                    parsed_nt.append((doc_idx, raw_score))
                results_no_torch.append(parsed_nt)
            return results_no_torch

        try:
            return self._run_with_device_residency(_exec)
        except Exception as e:
            logger.error("[RERANKER] Batched execution failed: %s", e)
            return [None for _ in items]

    def score_batch(self, items: Sequence[Tuple[str, List[str]]]) -> List[List[float]]:
        """Score multiple `(query, documents)` batches while keeping reranker resident across the batch."""
        if not items:
            return []
        if self.model is None:
            return [[0.0] * len(docs) for _, docs in items]

        with self._lock:
            raw_batches = self._infer_batch_raw_scores(items)

        calibrated_batches: List[List[float]] = []
        for (_, documents), parsed in zip(items, raw_batches):
            if not documents or parsed is None:
                calibrated_batches.append([0.0] * len(documents))
                continue
            scores = [0.0] * len(documents)
            if self._is_decision_model:
                for doc_idx, raw_sc in parsed:
                    if 0 <= doc_idx < len(documents):
                        scores[doc_idx] = max(0.0, min(1.0, float(raw_sc)))
                calibrated_batches.append(scores)
                continue
            is_cosine_model = bool(getattr(self, "_score_is_cosine", False))
            for doc_idx, raw_sc in parsed:
                if 0 <= doc_idx < len(documents):
                    scores[doc_idx] = self._calibrate_score(raw_sc, is_cosine_model=is_cosine_model)
            calibrated_batches.append(scores)
        return calibrated_batches

    def score_documents(self, query: str, documents: List[str]) -> List[float]:
        """Score arbitrary neutral text documents against `query` in input order."""
        if not documents:
            return []
        batches = self.score_batch([(query, documents)])
        return batches[0] if batches else [0.0] * len(documents)

    def score_entailment(self, query: str, documents: List[str]) -> List[float]:
        """Score each document independently against `query` (uses native `noul` probabilities on decision models)."""
        if not documents:
            return []
        if not self._is_decision_model:
            return self.score_documents(query, documents)
        if self.model is None:
            return [0.0] * len(documents)
        with self._lock:
            try:
                return self._run_with_device_residency(
                    lambda _dev: self._infer_decision_model_scores(query, list(documents), independent=True)
                )
            except Exception as e:
                logger.error("[RERANKER] Independent entailment scoring failed: %s", e)
                return [0.0] * len(documents)


def parse_cascade_band(raw: Optional[str]) -> Optional[Tuple[float, float]]:
    """Parse an explicit 'low,high' uncertainty band or return None for 'auto' calibration."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "auto":
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Cascade band must be 'auto' or 'low,high' (got {raw!r}).")
    low = float(parts[0])
    high = float(parts[1])
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(f"Cascade band bounds must satisfy 0.0 <= low < high <= 1.0 (got {low}, {high}).")
    return (low, high)


class CascadeReranker:
    """Two-stage uncertainty cascade invoking a secondary model only inside [low, high)."""

    def __init__(
        self,
        primary: LocalReranker,
        secondary: LocalReranker,
        band: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self._explicit_band = band
        self._dynamic_band: Optional[Tuple[float, float]] = None
        _def_band = analytical_conformal_band(0.5, float(getattr(settings, "conformal_alpha", 0.05)))
        self.default_band: Tuple[float, float] = (round(_def_band.tau_low, 4), round(_def_band.tau_upper, 4))
        self._tau_primary: Optional[float] = None
        self._tau_secondary: Optional[float] = None
        self.total_queries: int = 0
        self.escalated_queries: int = 0
        self._lock = threading.Lock()
        self.model_name = f"{primary.model_name}+{secondary.model_name}"

    @property
    def is_decision_model(self) -> bool:
        return bool(getattr(self.primary, "is_decision_model", False))

    def verify_entailment(self, *args: Any, **kwargs: Any) -> Any:
        target = self.secondary if getattr(self.secondary, "is_decision_model", False) else self.primary
        fn = getattr(target, "verify_entailment", None)
        return fn(*args, **kwargs) if callable(fn) else None

    def score_typed_choices(self, *args: Any, **kwargs: Any) -> Any:
        target = self.secondary if getattr(self.secondary, "is_decision_model", False) else self.primary
        fn = getattr(target, "score_typed_choices", None)
        return fn(*args, **kwargs) if callable(fn) else None

    def decide_slots_shared_state(self, *args: Any, **kwargs: Any) -> Any:
        target = self.secondary if getattr(self.secondary, "is_decision_model", False) else self.primary
        fn = getattr(target, "decide_slots_shared_state", None)
        return fn(*args, **kwargs) if callable(fn) else None

    @property
    def model(self) -> Any:
        return self.primary.model

    @property
    def active_band(self) -> Tuple[float, float]:
        return self._explicit_band or self._dynamic_band or self.default_band

    def set_dynamic_band(self, low: float, high: float) -> None:
        """Apply dynamically calibrated cascade bounds when no explicit band was specified."""
        if self._explicit_band is None and 0.0 <= float(low) < float(high) <= 1.0:
            self._dynamic_band = (float(low), float(high))

    def set_secondary_alignment(self, tau_primary: float, tau_secondary: float) -> None:
        """Align secondary model scores monotonically so `tau_secondary` maps to `tau_primary`."""
        tp = float(tau_primary)
        ts = float(tau_secondary)
        if 0.0 < tp < 1.0 and 0.0 < ts < 1.0:
            self._tau_primary = tp
            self._tau_secondary = ts

    def _align_secondary_score(self, s: float) -> float:
        x = max(0.0, min(1.0, float(s)))
        tp = self._tau_primary
        ts = self._tau_secondary
        if tp is None or ts is None:
            return x
        if x <= ts:
            return max(0.0, min(1.0, (x / ts) * tp))
        return max(0.0, min(1.0, tp + ((x - ts) / (1.0 - ts)) * (1.0 - tp)))

    def score_documents(self, query: str, documents: Sequence[str]) -> List[float]:
        doc_list = list(documents)
        s_p = self.primary.score_documents(query, doc_list)
        low, high = self.active_band
        escalate = bool(s_p) and low <= max(s_p) < high
        with self._lock:
            self.total_queries += 1
            if escalate:
                self.escalated_queries += 1
        if escalate:
            return [self._align_secondary_score(v) for v in self.secondary.score_documents(query, doc_list)]
        return s_p

    def score_primary_batch(self, items: Sequence[Tuple[str, Sequence[str]]]) -> List[List[float]]:
        """Score items strictly with the primary reranker (used by conformal band calibration without escalating or polluting counters)."""
        if not items:
            return []
        norm_items = [(q, list(docs)) for q, docs in items]
        return self.primary.score_batch(norm_items)

    def score_secondary_batch(self, items: Sequence[Tuple[str, Sequence[str]]]) -> List[List[float]]:
        """Score items strictly with the secondary model (used to calibrate quantile threshold alignment)."""
        if not items:
            return []
        norm_items = [(q, list(docs)) for q, docs in items]
        return self.secondary.score_batch(norm_items)

    def score_batch(self, items: Sequence[Tuple[str, Sequence[str]]]) -> List[List[float]]:
        if not items:
            return []
        norm_items = [(q, list(docs)) for q, docs in items]
        prim_out = self.primary.score_batch(norm_items)
        low, high = self.active_band
        esc_indices = [
            i
            for i, scs in enumerate(prim_out)
            if scs and low <= max(scs) < high
        ]
        with self._lock:
            self.total_queries += len(norm_items)
            self.escalated_queries += len(esc_indices)
        if esc_indices:
            sec_out = self.secondary.score_batch([norm_items[i] for i in esc_indices])
            for idx, sec_scores in zip(esc_indices, sec_out):
                prim_out[idx] = [self._align_secondary_score(v) for v in sec_scores]
        return prim_out

    def score_entailment(self, query: str, documents: Sequence[str]) -> List[float]:
        doc_list = list(documents)
        prim = self.primary.score_entailment(query, doc_list)
        low, high = self.active_band
        esc_indices = [i for i, sc in enumerate(prim) if low <= float(sc) < high]
        if esc_indices:
            sec = self.secondary.score_entailment(query, [doc_list[i] for i in esc_indices])
            for idx, sc in zip(esc_indices, sec):
                prim[idx] = self._align_secondary_score(sc)
        with self._lock:
            self.total_queries += 1
            if esc_indices:
                self.escalated_queries += 1
        return prim


def build_reranker(
    model_name_or_path: Optional[str] = None,
    device: str = "auto",
    cascade_model: Optional[str] = None,
    cascade_band: Optional[str] = None,
) -> "LocalReranker | CascadeReranker":
    """Construct either a standalone LocalReranker or a CascadeReranker when cascade_model is enabled."""
    primary = LocalReranker.get_shared(model_name_or_path=model_name_or_path, device=device)
    eff_cascade = (cascade_model if cascade_model is not None else getattr(settings, "reranker_cascade_model", None)) or ""
    eff_cascade = str(eff_cascade).strip()
    if not eff_cascade or eff_cascade == primary.model_name:
        return primary
    secondary = LocalReranker.get_shared(model_name_or_path=eff_cascade, device=device)
    raw_band = cascade_band if cascade_band is not None else getattr(settings, "reranker_cascade_band", "auto")
    return CascadeReranker(primary, secondary, band=parse_cascade_band(raw_band))


__all__ = [
    "get_available_rerankers",
    "get_available_decision_models",
    "LocalReranker",
    "CascadeReranker",
    "parse_cascade_band",
    "build_reranker",
]
