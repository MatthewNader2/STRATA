"""
src/reranker.py — Pluggable neural cross-encoder / listwise reranker for STRATA Layer 1.

Ranks API documentation strings cleanly via batched FP16/BF16 inference
with score calibration and VRAM-aware GPU residency.
"""
from __future__ import annotations

import inspect
import math
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .config import MODELS_DIR, settings
    from .log_config import get_logger
except (ImportError, ValueError):
    from config import MODELS_DIR, settings
    from log_config import get_logger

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
                    except Exception:
                        pass
            if moved and torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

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
                except Exception:
                    pass
            _SHARED_RERANKERS.clear()
            if torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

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
        local_path = os.path.join(r_dir, self.model_name)
        model_path = local_path if os.path.exists(local_path) else self.model_name
        load_target = "cpu" if self.offload_to_cpu else self.device

        try:
            try:
                self.model = AutoModel.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    dtype=self.target_dtype,
                ).to(load_target)
            except TypeError:
                self.model = AutoModel.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=self.target_dtype,
                ).to(load_target)
            self.model.eval()
            if hasattr(self.model, "rerank"):
                self._is_cross_encoder = False
                try:
                    self._supports_max_query_len = "max_query_length" in inspect.signature(self.model.rerank).parameters
                except Exception:
                    self._supports_max_query_len = False
            else:
                try:
                    self.model = AutoModelForSequenceClassification.from_pretrained(
                        model_path,
                        trust_remote_code=True,
                        torch_dtype=self.target_dtype if self.target_dtype != "auto" else None,
                    ).to(load_target)
                    self.model.eval()
                except Exception:
                    pass
                self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                self._is_cross_encoder = True
                self._supports_max_query_len = False
        except Exception as e:
            logger.error("[RERANKER] Failed to load reranker '%s': %s", self.model_name, e)
            self.model = None
            self._tokenizer = None
            self._is_cross_encoder = False
            self._supports_max_query_len = False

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
                    max_length=512,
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
                is_oom = "out of memory" in str(err).lower()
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

    def _infer_batch_raw_scores(
        self,
        items: Sequence[Tuple[str, List[str]]],
    ) -> List[Optional[List[Tuple[int, float]]]]:
        if not items:
            return []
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
        except Exception as e:
            logger.error("[RERANKER] Batched execution failed: %s", e)
            return [None for _ in items]
        finally:
            if active_dev == "cuda" and self.model is not None and self._should_offload_after_batch():
                try:
                    self.model.to("cpu")
                    if torch is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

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
            is_cosine_model = bool(parsed) and all(-1.05 <= raw_sc <= 1.05 for _, raw_sc in parsed)
            scores = [0.0] * len(documents)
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


__all__ = ["get_available_rerankers", "LocalReranker"]
