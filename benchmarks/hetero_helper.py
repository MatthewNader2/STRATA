"""
benchmarks/hetero_helper.py — VRAM-safe heterogeneous router/J2 helper for benchmarks.

Loads the small Stage-1/Stage-2 router LLM strictly on CPU RAM (`n_gpu_layers=0`) while the
primary `ModelManager` keeps the larger J2 generator/hole-filler and embedder on GPU,
ensuring peak VRAM never exceeds a single-7B run on 8 GB GPUs.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_cpu_router_generate_fn(
    router_llm_name: str,
    *,
    n_ctx: int = 4096,
) -> Tuple[Callable[..., str], Callable[[], None]]:
    """
    Load a small local GGUF router model strictly on CPU (`n_gpu_layers=0`) and return
    `(generate_fn, close_fn)` compatible with `StrataPipeline.generate_fn`.
    """
    from config import settings
    from inference import (
        _generate_llama_with_optional_schema,
        _instantiate_llama,
        _select_best_gguf_file,
        select_optimal_llm,
    )
    from llama_cpp import Llama

    resolved = select_optimal_llm(router_llm_name)
    llm_path = Path(settings.models_dir) / "llms" / resolved
    gguf_file = _select_best_gguf_file(str(llm_path), "cpu", int(n_ctx))
    llm = _instantiate_llama(
        Llama,
        model_path=gguf_file,
        n_ctx=int(n_ctx),
        n_gpu_layers=0,
        verbose=False,
    )
    lock = threading.Lock()

    def _router_gen(
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": str(system_prompt)})
        messages.append({"role": "user", "content": str(prompt)})
        gen_kwargs: Dict[str, Any] = {
            "max_tokens": int(kwargs.get("max_tokens") or 1024),
            "temperature": float(kwargs["temperature"]) if kwargs.get("temperature") is not None else 0.0,
        }
        eff_seed = kwargs.get("seed", settings.llm_seed)
        if eff_seed is not None:
            gen_kwargs["seed"] = int(eff_seed)
        disable_th = kwargs.get("disable_thinking", settings.llm_disable_thinking)
        return _generate_llama_with_optional_schema(
            llm,
            lock,
            messages,
            gen_kwargs,
            schema,
            disable_thinking=bool(disable_th),
            logits_processor=kwargs.get("logits_processor"),
        )

    setattr(_router_gen, "_strata_n_ctx", int(n_ctx))
    setattr(_router_gen, "_strata_n_embd", int(llm.n_embd()) if hasattr(llm, "n_embd") else 0)
    setattr(_router_gen, "supports_structured_aux_calls", False)

    def _close() -> None:
        try:
            close_fn = getattr(llm, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            pass

    return _router_gen, _close


__all__ = ["load_cpu_router_generate_fn"]
