"""
src/profile_adapters.py — Capability-driven profile adapters wiring model interfaces into StrataPipeline.

Maps ProfileSpec orthogonal capability flags (`uses_embedder`, `uses_reranker`,
`uses_llm`, `uses_slot_fill`, `uses_choice_scorer`) directly to callbacks.
"""
from __future__ import annotations

import inspect
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from .config import settings
    from .embedding_cache import wrap_persistent_embed_fn
    from .frontends.neural_frontend import SchemaGroundedBinder
    from .strata_pipeline import StrataPipeline
except (ImportError, ValueError):
    from config import settings
    from embedding_cache import wrap_persistent_embed_fn
    from frontends.neural_frontend import SchemaGroundedBinder
    from strata_pipeline import StrataPipeline


def make_embed_fn(model_manager: Any) -> Optional[Callable[..., List[List[float]]]]:
    """Build an asymmetric embedding callback supporting `mode='query'|'document'`."""
    if model_manager is None or not getattr(model_manager, "has_embedder", lambda: False)():
        return None

    def _embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
        return model_manager.get_embeddings(list(texts), mode=mode)

    if os.environ.get("STRATA_DISABLE_DISK_EMBED_CACHE") == "1":
        return _embed
    emb_id = str(getattr(model_manager, "embedder_name", "") or "default").strip() or "default"
    dim = int(getattr(model_manager, "embedding_dimension", 0) or 0) or None
    return wrap_persistent_embed_fn(_embed, emb_id, dim=dim)


def make_rerank_fn(reranker: Any) -> Optional[Callable[[str, List[str]], List[float]]]:
    """Build a listwise/cross-encoder document scorer callback when a reranker model is loaded."""
    if reranker is None or getattr(reranker, "model", None) is None or not hasattr(reranker, "score_documents"):
        return None

    def _rerank(query: str, docs: List[str]) -> List[float]:
        return reranker.score_documents(query, list(docs))

    return _rerank


def make_rerank_batch_fn(
    reranker: Any,
) -> Optional[Callable[[Sequence[Tuple[str, List[str]]]], List[List[float]]]]:
    """Build a batched listwise/cross-encoder scorer callback when supported by the loaded reranker."""
    if reranker is None or getattr(reranker, "model", None) is None or not hasattr(reranker, "score_batch"):
        return None

    def _rerank_batch(items: Sequence[Tuple[str, List[str]]]) -> List[List[float]]:
        return reranker.score_batch(items)

    return _rerank_batch


def make_generate_fn(model_manager: Any) -> Optional[Callable[..., str]]:
    """Build a schema-constrained text generation callback for neural ProgramTerm compilation."""
    if model_manager is None or not getattr(model_manager, "has_llm", lambda: False)():
        return None

    accepts_few_shot = False
    gen_method = getattr(model_manager, "generate_text", None)
    if callable(gen_method):
        try:
            sig = inspect.signature(gen_method)
            accepts_few_shot = "few_shot" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_few_shot = False

    def _generate(
        user_prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        system_prompt: str = "",
        few_shot: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        eff_max_tokens = int(getattr(settings, "llm_max_tokens", 1024) or 1024)
        if accepts_few_shot and few_shot is not None:
            return model_manager.generate_text(
                user_prompt,
                max_tokens=eff_max_tokens,
                schema=json_schema,
                system_prompt=system_prompt,
                few_shot=few_shot,
            )
        return model_manager.generate_text(
            user_prompt,
            max_tokens=eff_max_tokens,
            schema=json_schema,
            system_prompt=system_prompt,
        )

    return _generate


def make_choice_scorer_fn(model_manager: Any) -> Optional[Callable[[str, List[str]], List[float]]]:
    """Build a calibrated constrained-choice scorer callback when supported by the profile."""
    if model_manager is None or not getattr(model_manager, "has_choice_scorer", lambda: False)():
        return None

    def _score_choices(prompt: str, candidates: List[str]) -> List[float]:
        cand_list = list(candidates)
        score_map = model_manager.score_choices(prompt, cand_list) or {}
        return [float(score_map.get(c, 0.0)) for c in cand_list]

    return _score_choices


def make_schema_binder_fn(
    model_manager: Any,
    *,
    allow_estimated_scalars: Optional[bool] = None,
) -> Optional[Callable[..., Any]]:
    """Build a closed-loop batched Stage-2 schema-grounded GBNF parameter binder callback."""
    gen_fn = make_generate_fn(model_manager)
    if gen_fn is None:
        return None
    binder = SchemaGroundedBinder(gen_fn, allow_estimated_scalars=allow_estimated_scalars)
    return binder.bind


def make_sandbox_exec_fn(sandbox: Any, timeout: float = 30.0) -> Optional[Callable[..., Dict[str, Any]]]:
    """Build a declarative sandbox execution adapter forwarding runtime_setups, input_assets, and egress_paths."""
    if sandbox is None:
        return None

    def _exec(
        code: str,
        *,
        runtime_setups: Optional[List[Dict[str, Any]]] = None,
        input_assets: Optional[List[str]] = None,
        egress_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return sandbox.execute(
            code,
            timeout=timeout,
            runtime_setups=runtime_setups,
            input_assets=input_assets,
            egress_paths=egress_paths,
        )

    return _exec


def _resolve_profile_callbacks(
    profile_spec: Any,
    model_manager: Any = None,
    *,
    reranker: Any = None,
    sandbox: Any = None,
    timeout: float = 30.0,
    embed_fn_override: Optional[Callable[..., List[List[float]]]] = None,
    allow_model_estimated_scalars: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve capability-gated callbacks from a ProfileSpec."""
    has_llm = bool(getattr(profile_spec, "uses_llm", False))
    embed_fn = (
        embed_fn_override
        if (embed_fn_override is not None and getattr(profile_spec, "uses_embedder", False))
        else (make_embed_fn(model_manager) if getattr(profile_spec, "uses_embedder", False) else None)
    )
    return {
        "has_llm": has_llm,
        "embed_fn": embed_fn,
        "rerank_fn": make_rerank_fn(reranker) if getattr(profile_spec, "uses_reranker", False) else None,
        "rerank_batch_fn": make_rerank_batch_fn(reranker) if getattr(profile_spec, "uses_reranker", False) else None,
        "generate_fn": make_generate_fn(model_manager) if has_llm else None,
        "schema_bind_fn": (
            make_schema_binder_fn(model_manager, allow_estimated_scalars=allow_model_estimated_scalars)
            if getattr(profile_spec, "uses_slot_fill", False)
            else None
        ),
        "choice_scorer_fn": (
            make_choice_scorer_fn(model_manager)
            if getattr(profile_spec, "uses_choice_scorer", False)
            else None
        ),
        "sandbox_exec_fn": make_sandbox_exec_fn(sandbox, timeout=timeout),
    }


def build_strata_pipeline_for_profile(
    compiled: Any,
    profile_spec: Any,
    model_manager: Any = None,
    *,
    reranker: Any = None,
    sandbox: Any = None,
    timeout: float = 30.0,
    max_coercion_hops: Optional[int] = None,
    enable_prerequisite_planning: Optional[bool] = None,
    max_prerequisite_hops: Optional[int] = None,
    embed_fn_override: Optional[Callable[..., List[List[float]]]] = None,
    allow_model_estimated_scalars: Optional[bool] = None,
) -> StrataPipeline:
    """Construct a StrataPipeline wired strictly according to ProfileSpec capability flags."""
    callbacks = _resolve_profile_callbacks(
        profile_spec,
        model_manager=model_manager,
        reranker=reranker,
        sandbox=sandbox,
        timeout=timeout,
        embed_fn_override=embed_fn_override,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
    )
    return StrataPipeline.from_compiled_universe(
        compiled,
        max_coercion_hops=max_coercion_hops,
        enable_prerequisite_planning=enable_prerequisite_planning,
        max_prerequisite_hops=max_prerequisite_hops,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
        **callbacks,
    )


def build_strata_pipeline_from_modules(
    modules: Iterable[Any],
    profile_spec: Any,
    model_manager: Any = None,
    *,
    reranker: Any = None,
    sandbox: Any = None,
    timeout: float = 30.0,
    max_coercion_hops: Optional[int] = None,
    enable_prerequisite_planning: Optional[bool] = None,
    max_prerequisite_hops: Optional[int] = None,
    embed_fn_override: Optional[Callable[..., List[List[float]]]] = None,
    allow_model_estimated_scalars: Optional[bool] = None,
) -> StrataPipeline:
    """Construct a StrataPipeline from explicit module manifests strictly according to ProfileSpec flags."""
    callbacks = _resolve_profile_callbacks(
        profile_spec,
        model_manager=model_manager,
        reranker=reranker,
        sandbox=sandbox,
        timeout=timeout,
        embed_fn_override=embed_fn_override,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
    )
    return StrataPipeline.from_modules(
        modules,
        max_coercion_hops=max_coercion_hops,
        enable_prerequisite_planning=enable_prerequisite_planning,
        max_prerequisite_hops=max_prerequisite_hops,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
        **callbacks,
    )


__all__ = [
    "make_embed_fn",
    "make_rerank_fn",
    "make_rerank_batch_fn",
    "make_generate_fn",
    "make_choice_scorer_fn",
    "make_schema_binder_fn",
    "make_sandbox_exec_fn",
    "build_strata_pipeline_for_profile",
    "build_strata_pipeline_from_modules",
]
