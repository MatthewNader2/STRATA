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
    from .config import parse_decision_roles, settings
    from .embedding_cache import wrap_persistent_embed_fn
    from .frontends.neural_frontend import SchemaGroundedBinder
    from .morphism_retriever import build_morphism_document
    from .schema import get_attr
    from .strata_pipeline import StrataPipeline
except (ImportError, ValueError):
    from config import parse_decision_roles, settings
    from embedding_cache import wrap_persistent_embed_fn
    from frontends.neural_frontend import SchemaGroundedBinder
    from morphism_retriever import build_morphism_document
    from schema import get_attr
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

    if callable(getattr(reranker, "set_dynamic_band", None)):
        _rerank.set_dynamic_band = reranker.set_dynamic_band  # type: ignore[attr-defined]
    if callable(getattr(reranker, "set_secondary_alignment", None)):
        _rerank.set_secondary_alignment = reranker.set_secondary_alignment  # type: ignore[attr-defined]
    return _rerank


def make_rerank_batch_fn(
    reranker: Any,
) -> Optional[Callable[[Sequence[Tuple[str, List[str]]]], List[List[float]]]]:
    """Build a batched listwise/cross-encoder scorer callback when supported by the loaded reranker."""
    if reranker is None or getattr(reranker, "model", None) is None or not hasattr(reranker, "score_batch"):
        return None

    def _rerank_batch(items: Sequence[Tuple[str, List[str]]]) -> List[List[float]]:
        return reranker.score_batch(items)

    if callable(getattr(reranker, "set_dynamic_band", None)):
        _rerank_batch.set_dynamic_band = reranker.set_dynamic_band  # type: ignore[attr-defined]
    if callable(getattr(reranker, "score_primary_batch", None)):
        _rerank_batch.score_primary_batch = reranker.score_primary_batch  # type: ignore[attr-defined]
    if callable(getattr(reranker, "score_secondary_batch", None)):
        _rerank_batch.score_secondary_batch = reranker.score_secondary_batch  # type: ignore[attr-defined]
    if callable(getattr(reranker, "set_secondary_alignment", None)):
        _rerank_batch.set_secondary_alignment = reranker.set_secondary_alignment  # type: ignore[attr-defined]
    return _rerank_batch


def make_rerank_entailment_fn(
    reranker: Any,
) -> Optional[Callable[[str, List[str]], List[float]]]:
    """Build an independent prompt-to-operation entailment scorer callback when supported."""
    if reranker is None or getattr(reranker, "model", None) is None or not hasattr(reranker, "score_entailment"):
        return None

    def _rerank_entailment(query: str, docs: List[str]) -> List[float]:
        return reranker.score_entailment(query, list(docs))

    if callable(getattr(reranker, "set_dynamic_band", None)):
        _rerank_entailment.set_dynamic_band = reranker.set_dynamic_band  # type: ignore[attr-defined]
    if callable(getattr(reranker, "set_secondary_alignment", None)):
        _rerank_entailment.set_secondary_alignment = reranker.set_secondary_alignment  # type: ignore[attr-defined]
    return _rerank_entailment


def make_generate_fn(model_manager: Any) -> Optional[Callable[..., str]]:
    """Build a schema-constrained text generation callback for neural ProgramTerm compilation."""
    if model_manager is None or not getattr(model_manager, "has_llm", lambda: False)():
        return None

    accepts_few_shot = False
    accepts_disable_thinking = False
    accepts_temperature = False
    accepts_seed = False
    accepts_attach_schema_hint = False
    accepts_logits_processor = False
    gen_method = getattr(model_manager, "generate_text", None)
    accepts_few_shot = False
    accepts_disable_thinking = False
    accepts_temperature = False
    accepts_seed = False
    accepts_attach_schema_hint = False
    accepts_logits_processor = False
    accepts_schema_decode_mode = False
    if callable(gen_method):
        try:
            sig = inspect.signature(gen_method)
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            accepts_few_shot = "few_shot" in sig.parameters or has_varkw
            accepts_disable_thinking = "disable_thinking" in sig.parameters or has_varkw
            accepts_temperature = "temperature" in sig.parameters or has_varkw
            accepts_seed = "seed" in sig.parameters or has_varkw
            accepts_attach_schema_hint = "attach_schema_hint" in sig.parameters or has_varkw
            accepts_logits_processor = "logits_processor" in sig.parameters or has_varkw
            accepts_schema_decode_mode = "schema_decode_mode" in sig.parameters or has_varkw
        except (TypeError, ValueError):
            accepts_few_shot = False
            accepts_disable_thinking = False
            accepts_temperature = False
            accepts_seed = False
            accepts_attach_schema_hint = False
            accepts_logits_processor = False
            accepts_schema_decode_mode = False

    def _generate(
        user_prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        system_prompt: str = "",
        few_shot: Optional[List[Dict[str, str]]] = None,
        *,
        max_tokens: Optional[int] = None,
        disable_thinking: Optional[bool] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        attach_schema_hint: Optional[bool] = None,
        logits_processor: Optional[Any] = None,
        schema_decode_mode: Optional[str] = None,
    ) -> str:
        eff_max_tokens = int(max_tokens if max_tokens is not None else (getattr(settings, "llm_max_tokens", 1024) or 1024))
        extra_kw: Dict[str, Any] = {}
        if accepts_few_shot and few_shot is not None:
            extra_kw["few_shot"] = few_shot
        if accepts_disable_thinking and disable_thinking is not None:
            extra_kw["disable_thinking"] = disable_thinking
        if accepts_temperature and temperature is not None:
            extra_kw["temperature"] = float(temperature)
        if accepts_seed and seed is not None:
            extra_kw["seed"] = int(seed)
        if accepts_attach_schema_hint and attach_schema_hint is not None:
            extra_kw["attach_schema_hint"] = bool(attach_schema_hint)
        if accepts_logits_processor and logits_processor is not None:
            extra_kw["logits_processor"] = logits_processor
        if accepts_schema_decode_mode and schema_decode_mode is not None:
            extra_kw["schema_decode_mode"] = str(schema_decode_mode)
        return model_manager.generate_text(
            user_prompt,
            max_tokens=eff_max_tokens,
            schema=json_schema,
            system_prompt=system_prompt,
            **extra_kw,
        )

    def _build_type_logits_processor(oracle: Any) -> Optional[Any]:
        llm = getattr(model_manager, "llm", None)
        if llm is None or oracle is None:
            return None
        try:
            try:
                from .constrained_decoder import build_llama_type_constrained_processor
            except (ImportError, ValueError):
                from constrained_decoder import build_llama_type_constrained_processor
            return build_llama_type_constrained_processor(llm, oracle)
        except Exception:
            return None

    _generate.build_type_logits_processor = _build_type_logits_processor  # type: ignore[attr-defined]
    _generate.supports_structured_aux_calls = True  # type: ignore[attr-defined]
    llm_obj = getattr(model_manager, "llm", None)
    live_n_ctx: Optional[int] = None
    if llm_obj is not None:
        raw_ctx = getattr(llm_obj, "n_ctx", None)
        if callable(raw_ctx):
            try:
                raw_ctx = raw_ctx()
            except Exception:
                raw_ctx = None
        if isinstance(raw_ctx, (int, float)) and not isinstance(raw_ctx, bool) and int(raw_ctx) > 0:
            live_n_ctx = int(raw_ctx)
    if live_n_ctx is None:
        cfg_ctx = getattr(settings, "llm_context_length", None)
        if isinstance(cfg_ctx, (int, float)) and not isinstance(cfg_ctx, bool) and int(cfg_ctx) > 0:
            live_n_ctx = int(cfg_ctx)
    if live_n_ctx is not None:
        _generate._strata_n_ctx = live_n_ctx  # type: ignore[attr-defined]
        _generate.n_ctx = live_n_ctx  # type: ignore[attr-defined]
    if llm_obj is not None:
        raw_embd = getattr(llm_obj, "n_embd", None)
        if callable(raw_embd):
            try:
                raw_embd = raw_embd()
            except Exception:
                raw_embd = None
        if isinstance(raw_embd, (int, float)) and not isinstance(raw_embd, bool) and int(raw_embd) > 0:
            _generate._strata_n_embd = int(raw_embd)  # type: ignore[attr-defined]
    return _generate


def make_choice_scorer_fn(
    model_manager: Any,
    morphism_docs: Optional[Dict[str, str]] = None,
) -> Optional[Callable[[str, List[str]], List[float]]]:
    """Build a calibrated constrained-choice scorer callback when supported by the profile."""
    if model_manager is None or not getattr(model_manager, "has_choice_scorer", lambda: False)():
        return None
    docs_map = morphism_docs or {}

    def _score_choices(prompt: str, candidates: List[str]) -> List[float]:
        cand_list = list(candidates)
        try:
            score_map = model_manager.score_choices(prompt, cand_list, candidate_docs=docs_map) or {}
        except TypeError:
            score_map = model_manager.score_choices(prompt, cand_list) or {}
        return [float(score_map.get(c, 0.0)) for c in cand_list]

    _score_choices._is_morphism_choice_scorer = True  # type: ignore[attr-defined]
    return _score_choices


def _resolve_configured_decision_model(decision_model: Any = None) -> Any:
    """Resolve an explicit or configured opt-in System-One decision model instance."""
    if decision_model is not None:
        return decision_model
    model_name = str(getattr(settings, "decision_model", None) or "").strip()
    if not model_name:
        return None
    try:
        from .reranker import LocalReranker
    except (ImportError, ValueError):
        from reranker import LocalReranker
    try:
        return LocalReranker.get_shared(model_name_or_path=model_name)
    except Exception:
        return None


def make_decision_choice_scorer_fn(
    decision_model: Any,
    morphism_docs: Optional[Dict[str, str]] = None,
) -> Optional[Callable[..., List[float]]]:
    """Build a native System-One Layer-2 `choice` scorer over real morphism IDs."""
    if (
        decision_model is None
        or getattr(decision_model, "model", None) is None
        or not getattr(decision_model, "is_decision_model", False)
        or not callable(getattr(decision_model, "score_typed_choices", None))
    ):
        return None
    docs_map = morphism_docs or {}

    def _score_choices(
        prompt: str,
        candidates: List[str],
        *,
        prev_morphism_id: Optional[str] = None,
        goal_hint: Optional[str] = None,
    ) -> List[float]:
        del prev_morphism_id
        cand_list = list(candidates)
        if not cand_list:
            return []
        if len(cand_list) == 1:
            return [1.0]
        state = str(prompt or "").strip()
        if goal_hint and goal_hint.strip() and goal_hint.strip().lower() not in state.lower():
            state = f"{state}\nSubgoal context: {goal_hint.strip()[:300]}"
        choices = {cid: docs_map.get(cid, cid) for cid in cand_list}
        probs = decision_model.score_typed_choices(
            state,
            choices,
            instructions="Select the single candidate operation that best matches the user's intent for this step.",
        )
        return [float(probs.get(cid, 0.0)) for cid in cand_list]

    _score_choices._is_morphism_choice_scorer = True  # type: ignore[attr-defined]
    return _score_choices


def make_decision_entailment_fn(
    decision_model: Any,
) -> Optional[Callable[[str, str], Tuple[bool, str]]]:
    """Build a native System-One Layer-3.5 binary entailment verifier callback."""
    if (
        decision_model is None
        or getattr(decision_model, "model", None) is None
        or not getattr(decision_model, "is_decision_model", False)
        or not callable(getattr(decision_model, "verify_entailment", None))
    ):
        return None

    def _verify(prompt: str, pipeline_summary: str) -> Tuple[bool, str]:
        prob = decision_model.verify_entailment(prompt, pipeline_summary)
        if prob is None:
            return True, ""
        thr = float(getattr(settings, "decision_entailment_threshold", 0.5))
        if float(prob) < thr:
            return False, f"Decision model rejected semantic entailment (p={float(prob):.3f} < {thr:.2f})."
        return True, ""

    return _verify


def make_decision_slot_fn(
    decision_model: Any,
) -> Optional[Callable[[str, Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]]:
    """Build a native System-One single-pass `shared_state` bool/enum slot binder callback."""
    if (
        decision_model is None
        or getattr(decision_model, "model", None) is None
        or not getattr(decision_model, "is_decision_model", False)
        or not callable(getattr(decision_model, "decide_slots_shared_state", None))
    ):
        return None
    return decision_model.decide_slots_shared_state


def make_reranker_choice_scorer_fn(
    reranker: Any,
    morphism_docs: Optional[Dict[str, str]] = None,
) -> Optional[Callable[..., List[float]]]:
    """Build a zero-VRAM-overhead Layer-3 choice scorer delegating to the active Layer-1 reranker."""
    if reranker is None or getattr(reranker, "model", None) is None or not hasattr(reranker, "score_documents"):
        return None
    primary_candidate = getattr(reranker, "primary", None)
    scorer_target = primary_candidate if callable(getattr(primary_candidate, "score_documents", None)) else reranker
    docs_map = morphism_docs or {}

    if (
        getattr(scorer_target, "is_decision_model", False)
        and callable(getattr(scorer_target, "score_typed_choices", None))
    ):
        return make_decision_choice_scorer_fn(scorer_target, morphism_docs=docs_map)

    def _score_choices(
        prompt: str,
        candidates: List[str],
        *,
        prev_morphism_id: Optional[str] = None,
        goal_hint: Optional[str] = None,
    ) -> List[float]:
        del prev_morphism_id
        cand_list = list(candidates)
        if not cand_list:
            return []
        if len(cand_list) == 1:
            return [1.0]
        docs = [docs_map.get(cid, cid) for cid in cand_list]
        q = str(prompt or "").strip()
        if goal_hint and goal_hint.strip() and goal_hint.strip().lower() not in q.lower():
            q = f"{q} | context: {goal_hint.strip()[:300]}"
        return [float(s) for s in scorer_target.score_documents(q, docs)]

    _score_choices._is_morphism_choice_scorer = True  # type: ignore[attr-defined]
    return _score_choices


def make_schema_binder_fn(
    model_manager: Any,
    *,
    allow_estimated_scalars: Optional[bool] = None,
    grounding_mode: Optional[str] = None,
    decision_slot_fn: Optional[Callable[[str, Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]] = None,
) -> Optional[Callable[..., Any]]:
    """Build a closed-loop batched Stage-2 schema-grounded GBNF parameter binder callback."""
    gen_fn = make_generate_fn(model_manager)
    if gen_fn is None:
        return None
    binder = SchemaGroundedBinder(
        gen_fn,
        allow_estimated_scalars=allow_estimated_scalars,
        grounding_mode=grounding_mode,
        decision_slot_fn=decision_slot_fn,
    )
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
    decision_model: Any = None,
    sandbox: Any = None,
    timeout: float = 30.0,
    embed_fn_override: Optional[Callable[..., List[List[float]]]] = None,
    allow_model_estimated_scalars: Optional[bool] = None,
    morphism_docs: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Resolve capability-gated callbacks from a ProfileSpec."""
    has_llm = bool(getattr(profile_spec, "uses_llm", False))
    embed_fn = (
        embed_fn_override
        if (embed_fn_override is not None and getattr(profile_spec, "uses_embedder", False))
        else (make_embed_fn(model_manager) if getattr(profile_spec, "uses_embedder", False) else None)
    )
    cs_mode = str(getattr(settings, "choice_scorer_mode", "auto") or "auto").strip().lower()
    dec_mod = _resolve_configured_decision_model(decision_model)
    dec_roles = (
        parse_decision_roles(getattr(settings, "decision_roles", "choice,entailment"))
        if (dec_mod is not None and getattr(dec_mod, "is_decision_model", False))
        else set()
    )
    uses_cs = bool(getattr(profile_spec, "uses_choice_scorer", False))
    uses_rr = bool(getattr(profile_spec, "uses_reranker", False))
    dec_choice = (
        make_decision_choice_scorer_fn(dec_mod, morphism_docs=morphism_docs)
        if (dec_mod is not None and (uses_cs or cs_mode == "decision") and ("choice" in dec_roles or cs_mode == "decision"))
        else None
    )
    rr_choice = (
        make_reranker_choice_scorer_fn(reranker, morphism_docs=morphism_docs)
        if (uses_rr and reranker is not None and cs_mode == "reranker")
        else None
    )
    llm_choice = make_choice_scorer_fn(model_manager, morphism_docs=morphism_docs) if uses_cs else None
    if cs_mode == "none":
        choice_fn = None
    elif cs_mode == "decision":
        choice_fn = dec_choice
    elif cs_mode == "llm":
        choice_fn = llm_choice
    elif cs_mode == "reranker":
        choice_fn = rr_choice
    else:
        # In auto mode, Layer 1 already cross-encoder-scored candidates; avoid redundant
        # reranker re-scoring inside beam search unless a dedicated decision model or LLM choice scorer is enabled.
        choice_fn = dec_choice if dec_choice is not None else llm_choice
    entailment_verify_fn = make_decision_entailment_fn(dec_mod) if "entailment" in dec_roles else None
    decision_slot_fn = make_decision_slot_fn(dec_mod) if "slots" in dec_roles else None
    return {
        "has_llm": has_llm,
        "embed_fn": embed_fn,
        "rerank_fn": make_rerank_fn(reranker) if getattr(profile_spec, "uses_reranker", False) else None,
        "rerank_batch_fn": make_rerank_batch_fn(reranker) if getattr(profile_spec, "uses_reranker", False) else None,
        "rerank_entailment_fn": make_rerank_entailment_fn(reranker) if getattr(profile_spec, "uses_reranker", False) else None,
        "generate_fn": make_generate_fn(model_manager) if has_llm else None,
        "schema_bind_fn": (
            make_schema_binder_fn(
                model_manager,
                allow_estimated_scalars=allow_model_estimated_scalars,
                decision_slot_fn=decision_slot_fn,
            )
            if getattr(profile_spec, "uses_slot_fill", False)
            else None
        ),
        "choice_scorer_fn": choice_fn,
        "entailment_verify_fn": entailment_verify_fn,
        "sandbox_exec_fn": make_sandbox_exec_fn(sandbox, timeout=timeout),
    }


def _collect_morphism_docs_from_compiled(compiled: Any) -> Dict[str, str]:
    docs: Dict[str, str] = {}
    for m in getattr(compiled, "morphisms", ()) or ():
        mid = str(get_attr(m, "morphism_id", "") or "").strip()
        if mid:
            docs[mid] = build_morphism_document(m)
    return docs


def _collect_morphism_docs_from_modules(modules: Iterable[Any]) -> Tuple[List[Any], Dict[str, str]]:
    mod_list = list(modules)
    docs: Dict[str, str] = {}
    for mod in mod_list:
        for m in get_attr(mod, "morphisms", None) or ():
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            if mid:
                docs[mid] = build_morphism_document(m)
    return mod_list, docs


def build_strata_pipeline_for_profile(
    compiled: Any,
    profile_spec: Any,
    model_manager: Any = None,
    *,
    reranker: Any = None,
    decision_model: Any = None,
    sandbox: Any = None,
    timeout: float = 30.0,
    max_coercion_hops: Optional[int] = None,
    enable_prerequisite_planning: Optional[bool] = None,
    max_prerequisite_hops: Optional[int] = None,
    embed_fn_override: Optional[Callable[..., List[List[float]]]] = None,
    allow_model_estimated_scalars: Optional[bool] = None,
    max_repair_turns: Optional[int] = None,
    max_elaboration_repairs: Optional[int] = None,
    enable_dynamic_contract_synthesis: Optional[bool] = None,
    enable_behavioral_oracle: Optional[bool] = None,
    enable_micro_universe_injection: Optional[bool] = None,
    contract_generate_fn: Optional[Callable[..., str]] = None,
    oracle_generate_fn: Optional[Callable[..., str]] = None,
    generate_fn_override: Optional[Callable[..., str]] = None,
    j2_generate_fn: Optional[Callable[..., str]] = None,
) -> StrataPipeline:
    """Construct a StrataPipeline wired strictly according to ProfileSpec capability flags."""
    morphism_docs = _collect_morphism_docs_from_compiled(compiled)
    callbacks = _resolve_profile_callbacks(
        profile_spec,
        model_manager=model_manager,
        reranker=reranker,
        decision_model=decision_model,
        sandbox=sandbox,
        timeout=timeout,
        embed_fn_override=embed_fn_override,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
        morphism_docs=morphism_docs,
    )
    if generate_fn_override is not None:
        callbacks["generate_fn"] = generate_fn_override
    return StrataPipeline.from_compiled_universe(
        compiled,
        max_coercion_hops=max_coercion_hops,
        enable_prerequisite_planning=enable_prerequisite_planning,
        max_prerequisite_hops=max_prerequisite_hops,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
        max_repair_turns=max_repair_turns,
        max_elaboration_repairs=max_elaboration_repairs,
        enable_dynamic_contract_synthesis=enable_dynamic_contract_synthesis,
        enable_behavioral_oracle=enable_behavioral_oracle,
        enable_micro_universe_injection=enable_micro_universe_injection,
        contract_generate_fn=contract_generate_fn,
        oracle_generate_fn=oracle_generate_fn,
        j2_generate_fn=j2_generate_fn,
        **callbacks,
    )


def build_strata_pipeline_from_modules(
    modules: Iterable[Any],
    profile_spec: Any,
    model_manager: Any = None,
    *,
    reranker: Any = None,
    decision_model: Any = None,
    sandbox: Any = None,
    timeout: float = 30.0,
    max_coercion_hops: Optional[int] = None,
    enable_prerequisite_planning: Optional[bool] = None,
    max_prerequisite_hops: Optional[int] = None,
    embed_fn_override: Optional[Callable[..., List[List[float]]]] = None,
    allow_model_estimated_scalars: Optional[bool] = None,
    max_repair_turns: Optional[int] = None,
    max_elaboration_repairs: Optional[int] = None,
    enable_dynamic_contract_synthesis: Optional[bool] = None,
    enable_behavioral_oracle: Optional[bool] = None,
    enable_micro_universe_injection: Optional[bool] = None,
    contract_generate_fn: Optional[Callable[..., str]] = None,
    oracle_generate_fn: Optional[Callable[..., str]] = None,
    generate_fn_override: Optional[Callable[..., str]] = None,
    j2_generate_fn: Optional[Callable[..., str]] = None,
) -> StrataPipeline:
    """Construct a StrataPipeline from explicit module manifests strictly according to ProfileSpec flags."""
    mod_list, morphism_docs = _collect_morphism_docs_from_modules(modules)
    callbacks = _resolve_profile_callbacks(
        profile_spec,
        model_manager=model_manager,
        reranker=reranker,
        decision_model=decision_model,
        sandbox=sandbox,
        timeout=timeout,
        embed_fn_override=embed_fn_override,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
        morphism_docs=morphism_docs,
    )
    if generate_fn_override is not None:
        callbacks["generate_fn"] = generate_fn_override
    return StrataPipeline.from_modules(
        mod_list,
        max_coercion_hops=max_coercion_hops,
        enable_prerequisite_planning=enable_prerequisite_planning,
        max_prerequisite_hops=max_prerequisite_hops,
        allow_model_estimated_scalars=allow_model_estimated_scalars,
        max_repair_turns=max_repair_turns,
        max_elaboration_repairs=max_elaboration_repairs,
        enable_dynamic_contract_synthesis=enable_dynamic_contract_synthesis,
        enable_behavioral_oracle=enable_behavioral_oracle,
        enable_micro_universe_injection=enable_micro_universe_injection,
        contract_generate_fn=contract_generate_fn,
        oracle_generate_fn=oracle_generate_fn,
        j2_generate_fn=j2_generate_fn,
        **callbacks,
    )


__all__ = [
    "make_embed_fn",
    "make_rerank_fn",
    "make_rerank_batch_fn",
    "make_rerank_entailment_fn",
    "make_reranker_choice_scorer_fn",
    "make_generate_fn",
    "make_choice_scorer_fn",
    "make_schema_binder_fn",
    "make_sandbox_exec_fn",
    "build_strata_pipeline_for_profile",
    "build_strata_pipeline_from_modules",
]
