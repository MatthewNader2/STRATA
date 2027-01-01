"""
src/config.py — Centralized configuration for STRATA
(Symbolic Topological Routing Architecture for Typed Automata).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ProfileSpec:
    """Single source of truth for orthogonal STRATA research profile capabilities."""
    code: str
    aliases: Tuple[str, ...]
    display_name: str
    short_label: str
    description: str
    pure_symbolic: bool = False
    uses_embedder: bool = False
    uses_reranker: bool = False
    uses_llm: bool = False
    uses_slot_fill: bool = False
    uses_choice_scorer: bool = False
    quick_shortcut: Optional[str] = None


PROFILE_SPECS: Dict[str, ProfileSpec] = {
    "0": ProfileSpec(
        code="0",
        aliases=("0", "SYMBOLIC", "ZERO", "PURE"),
        display_name="Profile 0 (Pure Symbolic)",
        short_label="Symbolic",
        description="Deterministic formal-syntax parsing + exact morphism lookup + categorical coercion synthesis (zero neural models).",
        pure_symbolic=True,
        quick_shortcut="1",
    ),
    "A": ProfileSpec(
        code="A",
        aliases=("A",),
        display_name="Profile A (Dense Embedder Only)",
        short_label="Embedder",
        description="Formal-syntax frontend with dense bi-encoder retrieval over neutral morphism signatures (no reranker, no LLM).",
        uses_embedder=True,
        quick_shortcut="2",
    ),
    "B": ProfileSpec(
        code="B",
        aliases=("B",),
        display_name="Profile B (Dense Embedder + Neural Reranker)",
        short_label="Reranked",
        description="Formal-syntax frontend with dense bi-encoder retrieval + calibrated cross-encoder/listwise reranking (no LLM).",
        uses_embedder=True,
        uses_reranker=True,
        quick_shortcut="3",
    ),
    "C": ProfileSpec(
        code="C",
        aliases=("C",),
        display_name="Profile C (Neural Frontend + Hybrid Retrieval)",
        short_label="SLM+Hybrid",
        description="Natural-language Stage-1 IntentDecomposer + calibrated hybrid retrieval + categorical coercion synthesis (no Stage-2 schema binder, no reranker).",
        uses_embedder=True,
        uses_llm=True,
        quick_shortcut="4",
    ),
    "D": ProfileSpec(
        code="D",
        aliases=("D",),
        display_name="Profile D (Neural Frontend + Hybrid + Schema Binder)",
        short_label="SLM+Binder",
        description="Natural-language Stage-1 IntentDecomposer + calibrated hybrid retrieval + Stage-2 closed-loop SchemaGroundedBinder.",
        uses_embedder=True,
        uses_llm=True,
        uses_slot_fill=True,
        quick_shortcut="5",
    ),
    "E": ProfileSpec(
        code="E",
        aliases=("E",),
        display_name="Profile E (Neural Frontend + Hybrid + Reranker + Schema Binder)",
        short_label="SLM+Rerank+Bind",
        description="Natural-language Stage-1 IntentDecomposer + calibrated hybrid retrieval + neural reranker + Stage-2 closed-loop SchemaGroundedBinder.",
        uses_embedder=True,
        uses_reranker=True,
        uses_llm=True,
        uses_slot_fill=True,
        quick_shortcut="6",
    ),
    "O": ProfileSpec(
        code="O",
        aliases=("O", "OMEGA", "Ω"),
        display_name="Profile Omega (Full STRATA Pipeline)",
        short_label="Omega",
        description="Full STRATA: Stage-1 IntentDecomposer + calibrated hybrid retrieval + neural reranking + logprob choice scoring + Stage-2 SchemaGroundedBinder.",
        uses_embedder=True,
        uses_reranker=True,
        uses_llm=True,
        uses_slot_fill=True,
        uses_choice_scorer=True,
        quick_shortcut="7",
    ),
}

PROFILE_ALIAS_MAP: Dict[str, str] = {
    alias: spec.code for spec in PROFILE_SPECS.values() for alias in spec.aliases
}


def resolve_profile_spec(profile: Optional[str]) -> ProfileSpec:
    """Resolve a profile identifier or alias to its authoritative ProfileSpec."""
    key = str(profile or "0").strip().upper()
    canonical = PROFILE_ALIAS_MAP.get(key)
    if canonical is None:
        raise ValueError(f"Unknown profile type: {profile}")
    return PROFILE_SPECS[canonical]


def active_profile_spec() -> ProfileSpec:
    """Return the currently active ProfileSpec from environment or settings."""
    env_p = os.environ.get("STRATA_PROFILE")
    raw = env_p if env_p is not None and env_p.strip() else settings.profile
    return resolve_profile_spec(raw or "0")


class StrataSettings(BaseSettings):
    """All STRATA configuration values, resolved from environment variables with STRATA_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="STRATA_",
        env_file=(str(Path(__file__).resolve().parent.parent / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    modules_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None
    models_dir: Optional[Path] = None
    rerankers_dir: Optional[Path] = None
    decision_models_dir: Optional[Path] = None

    # Sandbox
    sandbox_enabled: bool = Field(default=True, description="Whether sandbox execution isolation is enabled.")
    sandbox_timeout: float = Field(default=30.0, gt=0, description="Sandbox execution timeout in seconds.")
    sandbox_max_memory_mb: int = Field(default=8192, ge=64, description="Sandbox POSIX memory limit in MB.")
    sandbox_max_cpu_seconds: int = Field(default=30, ge=1, description="Sandbox CPU runtime limit in seconds.")
    smoke_test_loop_bound: int = Field(default=2, ge=1, description="Loop unroll bound used by static sandbox smoke tests.")

    # Inference (discovered dynamically from models/ unless configured via env or CLI)
    profile: Optional[str] = Field(default="0", description="Active profile identifier (0, A, B, C, D, E, O).")
    embedder_model: Optional[str] = Field(default=None, description="Configured text embedding model identifier.")
    embedder_task: Optional[str] = Field(default=None, description="Optional SentenceTransformer default task prompt name.")
    llm_model: Optional[str] = Field(default=None, description="Configured GGUF LLM model identifier.")
    reranker_model: Optional[str] = Field(default=None, description="Configured neural reranker identifier.")
    reranker_cascade_model: Optional[str] = Field(
        default=None,
        description="Optional Stage-2 cascade decision/reranker model (e.g. '<local-decision-model>') invoked only in the uncertainty band.",
    )
    reranker_cascade_band: str = Field(
        default="auto",
        description="Uncertainty escalation band for cascade reranking: 'auto' (dynamically calibrated via split-conformal quantiles) or explicit 'low,high' (e.g. '0.50,0.75').",
    )
    decision_model: Optional[str] = Field(
        default=None,
        description="Optional dedicated System-One decision model (e.g. '<local-decision-model>') wired into native STRATA decision roles without replacing the Layer-1 cross-encoder.",
    )
    decision_roles: str = Field(
        default="choice,entailment",
        description="Comma-separated native STRATA decision roles enabled when decision_model is set: subset of {choice, entailment, slots}.",
    )
    decision_entailment_threshold: float = Field(
        default=0.5,
        ge=0.05,
        le=0.95,
        description="Calibrated probability midpoint for decision-model Layer-3.5 binary entailment verification.",
    )
    decision_slot_confidence: float = Field(
        default=0.75,
        ge=0.5,
        le=0.99,
        description="Confidence threshold for optional Layer-1.5 bool/enum decision-model slot binding (abstains to LLM below threshold).",
    )
    use_reranker: bool = Field(default=False, description="Whether neural reranking is explicitly forced on/off.")
    preferred_embedders: List[str] = Field(
        default_factory=list,
        description="Optional preference order for embedder discovery (overridable via --embedder or STRATA_EMBEDDER_MODEL). When empty, local discovery prefers native PyTorch embedders without remote model code.",
    )
    preferred_llms: List[str] = Field(default_factory=list, description="Optional preference order for LLM discovery.")
    preferred_rerankers: List[str] = Field(default_factory=list, description="Optional preference order for reranker discovery.")
    llm_context_length: int = Field(default=16384, ge=512)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    llm_repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64)
    llm_stop_tokens: List[str] = Field(default_factory=list, description="Optional extra stop sequences for LLM generation.")
    llm_seed: Optional[int] = Field(default=None, description="Optional deterministic RNG seed passed to GGUF chat completions.")
    llm_n_gpu_layers: Optional[int] = Field(
        default=None,
        description="Override GPU offload layer count (-1 for all, 0 for CPU, None for VRAM-aware auto).",
    )
    llm_flash_attn: bool = Field(
        default=True,
        description="Enable flash attention in GGUF runtime when supported.",
    )
    llm_kv_cache_type: str = Field(
        default="q8_0",
        description="KV-cache quantization for llama.cpp ('f16', 'q8_0', 'q4_0'). With flash_attn=True, 'q8_0' cuts KV VRAM by ~2x with negligible perplexity impact.",
    )
    llm_dynamic_context: bool = Field(
        default=True,
        description="Automatically fit the largest GPU-resident context up to llm_context_length (keeping n_gpu_layers=-1 whenever possible without CPU spill).",
    )
    llm_disable_thinking: bool = Field(
        default=True,
        description="Suppress chain-of-thought reasoning blocks for low-latency structured synthesis.",
    )
    llm_schema_decode_mode: str = Field(
        default="three_pass_fallback",
        description="Structured JSON decoding mode: 'three_pass_fallback' (default: 2-unconstrained + GBNF ladder) or 'direct_gbnf' (opt-in single-pass GBNF).",
    )
    binder_grounding_mode: str = Field(
        default="schema_aware",
        description="Stage-2 SchemaGroundedBinder grounding mode: 'schema_aware' (default: plain bool GBNF + closed-enum/schema-documented grounding), 'schema_aware_estimated' (allows valid omitted required scalars), or 'legacy_strict' (boolean evidence-span wrapper + strict literal grounding).",
    )
    choice_scorer_mode: str = Field(
        default="auto",
        description="Layer-3 choice scorer backend: 'auto' (prefer loaded Layer-1 reranker, fallback to Profile O LLM logprobs), 'reranker', 'llm' (legacy Profile O), or 'none' (legacy Profile E).",
    )
    embedding_cache_path: Optional[Path] = Field(
        default=None,
        description="Path to persistent content-addressed float16 embedding cache database.",
    )
    reranker_vram_headroom_mb: int = Field(
        default=1600,
        ge=256,
        description="Minimum free GPU memory (MB) required to keep reranker resident on GPU after a batch.",
    )
    max_embedding_cache_size: int = Field(default=16384, ge=128)

    # Retrieval & Categorical Planning
    retrieval_module_hint_bonus: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional additive similarity tie-breaker when subgoal module_hint matches candidate module.",
    )
    retrieval_bm25_weight: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Noisy-OR weight on IDF-weighted lexical coverage in non-reranked hybrid retrieval.",
    )
    retrieval_rrf_k: int = Field(
        default=60,
        ge=1,
        description="Reciprocal Rank Fusion constant combining dense and BM25 rankings.",
    )
    retrieval_rrf_dense_weight_mode: str = Field(
        default="auto",
        description="RRF dense-to-BM25 weighting mode: 'auto' (dynamically derived from self-calibrated embedder separation), 'uniform' (legacy 1:1), or 'dense_2_1'.",
    )
    ood_dense_threshold: float = Field(
        default=0.38,
        ge=0.0,
        le=1.0,
        description="Calibrated H_0 out-of-universe minimum dense cosine similarity floor.",
    )
    ood_lex_override_coverage: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Minimum IDF lexical coverage permitting dense-OOD override when dense similarity >= 0.20.",
    )
    ood_rerank_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Fallback H_0 out-of-universe minimum reranker probability floor when auto-calibration is skipped.",
    )
    conformal_alpha: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="Target finite-sample split-conformal significance level alpha for universe self-calibrated H_0 gating.",
    )
    enable_auto_conformal_calibration: bool = Field(
        default=True,
        description="Automatically self-calibrate dense and reranker H_0 thresholds from loaded universe signatures via split-conformal quantiles.",
    )
    enable_dynamic_small_universe_calibration: bool = Field(
        default=True,
        description="Automatically transfer or self-calibrate dense H_0 thresholds on small (<5 non-core) universes.",
    )
    mdl_coercion_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description="Unit Shannon-MDL prior weight (nats) per unit lossless coercion cost.",
    )
    enable_prerequisite_planning: bool = Field(
        default=True,
        description="Opt-in bounded same-module stateful prerequisite planning fallback.",
    )
    enable_local_schema_provider: bool = Field(
        default=True,
        description="Probe read-only local asset headers/tables/keys before Layer-2 planning for gradual dependent typing.",
    )
    enable_stage1_preretrieval: bool = Field(
        default=False,
        description="Opt-in global Stage-1 pre-retrieval (open-context coding enables it automatically).",
    )
    stage1_complete_catalog_max_ops: int = Field(
        default=16,
        ge=0,
        le=64,
        description="Maximum non-core universe size for passing compact complete operation headers to Stage 1 on closed-context tasks.",
    )
    max_repair_turns: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Maximum static type/schema verification repair turns for neural decomposition.",
    )
    enable_bidirectional_elaboration: bool = Field(
        default=True,
        description="Enable two-level lambda_STRATA bidirectional typed elaboration for open-context/function algorithmic synthesis.",
    )
    max_elaboration_repairs: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum formal counterexample-guided repair turns in bidirectional elaboration mode.",
    )
    j2_best_of_k_temperature: float = Field(
        default=0.45,
        ge=0.0,
        le=1.5,
        description="Sampling temperature for non-greedy Best-of-K exploration candidates in Judgment 2.",
    )
    j2_adaptive_clause_threshold: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Minimum structural clause count enabling adaptive Best-of-2 sampling on witness-backed open-world J2 tasks.",
    )
    enable_residual_identity_shortcut: bool = Field(
        default=True,
        description="Preserve the clean base-model output as identity shortcut c_0 in open-world J2 (ResNet dominance invariant).",
    )
    j2_best_of_k: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Number of open-world J2 candidate samples evaluated by VerifiedResidualSelector.",
    )
    j2_adaptive_best_of_k: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Adaptive Best-of-K exploration budget triggered in open-world J2 when Attempt 0 fails a hard/witness/edge check.",
    )
    enable_adaptive_aux_gating: bool = Field(
        default=True,
        description="Gate noisy auxiliary LLM synthesis (Layer S / Layer M) on neutral model capacity metadata (n_embd) and grounding.",
    )
    aux_synthesis_min_n_embd: int = Field(
        default=2048,
        ge=0,
        description="Minimum model embedding dimension (n_embd) required before running auxiliary Layer S / Layer M LLM calls.",
    )
    enable_j2_edge_witnesses: bool = Field(
        default=True,
        description="Run deterministic zero-LLM adversarial edge witnesses in Judgment 2 ranking and repair.",
    )
    enable_dual_execution_consensus: bool = Field(
        default=True,
        description="Enable CodeT-style dual-execution consensus over Best-of-K candidates in open-world J2 (capacity-gated).",
    )
    consensus_num_candidates: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Candidate pool size for CodeT dual-execution consensus.",
    )
    consensus_num_tests: int = Field(
        default=3,
        ge=0,
        le=8,
        description="Number of independent prompt-derived self-tests for dual-execution consensus.",
    )
    capability_policy_mode: str = Field(
        default="paper_strict",
        description="Sandbox capability policy: 'paper_strict' (Core Paper default, CSPRNG only) or 'software_scoped' (opt-in Tool Mode).",
    )
    ambiguity_policy: str = Field(
        default="refuse_strict",
        description="Policy on under-specified/ambiguous prompts: 'refuse_strict' (Core Paper default), 'clarify', or 'assume_with_warning' (Software Tool mode).",
    )
    emit_refusal_preview: bool = Field(
        default=False,
        description="When True under refuse_strict, attach a non-certified diagnostic preview on ambiguous refusals (OFF by default in Core Paper mode).",
    )
    enable_macro_promotion: bool = Field(
        default=False,
        description="Opt-in Wake-Sleep session promotion of verified multi-step CERTIFIED_SMC derivations into reusable MacroSchemeBank entries.",
    )
    enable_hierarchical_retrieval: bool = Field(
        default=True,
        description="Enable 2-stage module/capability cluster routing before dense+BM25+reranker retrieval on large universes.",
    )
    hierarchical_retrieval_min_morphisms: int = Field(
        default=2500,
        ge=1,
        description="Universe morphism count threshold triggering automatic hierarchical 2-stage retrieval.",
    )
    hierarchical_routing_min_morphisms: int = Field(
        default=200,
        ge=16,
        description="Minimum universe size before sub-namespace routing activates inside crowded modules.",
    )
    enable_property_edge_fuzzing: bool = Field(
        default=True,
        description="Include deterministic carrier-typed property/edge probes in J2 consensus ranking.",
    )
    j2_hole_repair_attempts: int = Field(
        default=2,
        ge=0,
        le=4,
        description="Maximum targeted hole-only CEGIS repair attempts inside J1-skeleton + J2-hole splicing.",
    )
    max_prerequisite_hops: int = Field(
        default=3,
        ge=0,
        le=5,
        description="Maximum hop depth for opt-in bounded stateful prerequisite search (pruned via TYGAR coarse-to-fine abstraction).",
    )
    enable_tygar_abstraction: bool = Field(
        default=True,
        description="Enable TYGAR-style coarse-to-fine carrier-head abstraction pruning inside PrerequisiteGraph.",
    )
    enable_j2_type_constrained_decoding: bool = Field(
        default=True,
        description="Enable incremental type- and import-constrained token masking inside Tier-2 elaboration when logits_processor is supported.",
    )
    enable_weighted_hole_search: bool = Field(
        default=True,
        description="Use neural choice_scorer_fn priors (when available) + Shannon-MDL energy to weight typed-hole enumerative search.",
    )
    enable_dynamic_few_shot: bool = Field(
        default=True,
        description="Retrieve structurally similar universe-derived 1-step/2-step few-shot exemplars for Stage-1 IntentDecomposer.",
    )
    enable_hierarchical_stage1: bool = Field(
        default=True,
        description="Enable macro-stage clause-segmented hierarchical decomposition for long-horizon Stage-1 prompts.",
    )
    hierarchical_stage1_min_chars: int = Field(
        default=420,
        ge=120,
        le=4000,
        description="Minimum prompt length (characters) to trigger hierarchical Stage-1 decomposition.",
    )
    hierarchical_stage1_min_clauses: int = Field(
        default=7,
        ge=3,
        le=32,
        description="Minimum structural punctuation-delimited clause count to trigger hierarchical Stage-1 decomposition.",
    )
    hierarchical_stage1_leaf_clauses: int = Field(
        default=4,
        ge=2,
        le=16,
        description="Target maximum structural clause budget per leaf segment in recursive D-depth Stage-1 decomposition.",
    )
    dynamic_budget_mode: str = Field(
        default="auto",
        description="Search/decomposition/repair budgeting mode: 'auto' (dynamically derived from graph diameter, conformal entropy, clause complexity, and monotone CEGIS progress) or 'fixed' (static configured ceilings).",
    )
    dynamic_few_shot_k: int = Field(
        default=2,
        ge=0,
        le=6,
        description="Maximum number of dynamic universe-derived few-shot exemplars injected into Stage 1.",
    )
    grammar_backend: str = Field(
        default="llama_gbnf",
        description="Structured grammar engine backend: 'llama_gbnf' (cached LlamaGrammar GBNF compiler).",
    )
    allow_remote_model_code: bool = Field(
        default=False,
        description="Allow loading custom Python model code from remote/non-local paths (default False for supply-chain safety).",
    )
    allow_local_custom_model_code: bool = Field(
        default=False,
        description="Allow loading custom Python modeling files ONLY when strictly required by config.json auto_map and residing under MODELS_DIR.",
    )
    allowed_external_syntax_checkers: List[str] = Field(
        default_factory=list,
        description="Optional override allowlist of bare binary names permitted by ExternalCommandDriver.check_syntax.",
    )
    llm_quant_preference: str = Field(
        default="auto",
        description="GGUF quantization selection policy when multiple variants exist: 'auto' (highest precision fitting GPU-resident VRAM), 'q4', 'q6', 'q8', or 'f16'.",
    )
    max_coercion_hops: int = Field(default=4, ge=0, le=8)
    ambiguity_temperature: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional override for softmax posterior temperature; None auto-derives from calibrated conformal scale.",
    )
    ambiguity_entropy_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for normalized entropy ambiguity cutoff; None uses top-2 Shannon information deficit <= conformal_alpha.",
    )
    ambiguity_margin_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for probability margin ambiguity cutoff; None uses top-2 Shannon information deficit <= conformal_alpha.",
    )
    allow_model_estimated_scalars: bool = Field(
        default=False,
        description=(
            "Opt-in flag allowing the SLM to propose carrier- and refinement-valid scalar/enum/"
            "identifier values when omitted from the prompt (provenance='estimated'). Never permits "
            "fabricating external_asset paths."
        ),
    )
    enable_gnn_scorer: bool = Field(
        default=False,
        description="Enable optional learned BipartiteAStarGNN choice_scorer_fn when checkpoint exists.",
    )
    gnn_checkpoint_path: str = Field(
        default="models/gnn/bipartite_astar_gnn.pt",
        description="Default filesystem path for trained BipartiteAStarGNN weights.",
    )
    gnn_scorer_temperature: float = Field(
        default=1.0,
        gt=0.0,
        description="Softmax temperature scaling for BipartiteAStarGNN candidate logits.",
    )
    gnn_scorer_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description="Unit Bayes/MDL log-likelihood ratio weight (nats) for optional GNN choice probabilities in CategoricalPlanner.",
    )
    enable_tool_extensions: bool = Field(
        default=False,
        description=(
            "Master flag for optional end-to-end Software Tool Extensions (Option B: SMT contracts, "
            "behavioral oracle, micro-universe probing, effect calculus). Default False keeps runs "
            "strictly within the Core Paper Engine scope (Option A)."
        ),
    )
    enable_witness_cegis: bool = Field(
        default=True,
        description="Enable dependent public-prompt witness execution inside bidirectional CEGIS elaboration.",
    )
    enable_algebraic_schemes: bool = Field(
        default=True,
        description="Enable separate trait-projected Algebraic Schemes DB (schemes/schemes.db) inside Judgment 1.",
    )
    schemes_db_path: str = Field(
        default="schemes/schemes.db",
        description="Path to compiled algebraic schemes SQLite database.",
    )
    prefer_judgment1_over_elaboration: bool = Field(
        default=True,
        description="Run Judgment 1 (with algebraic schemes & typed holes) before Judgment 2 fallback in auto mode.",
    )
    elaboration_best_of_k: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Number of diverse candidate samples ranked by formal and witness checks in elaboration mode.",
    )
    enable_semantic_entailment_gate: bool = Field(
        default=True,
        description="Enable GBNF binary semantic entailment verification on borderline H_0 derivations.",
    )
    enable_dynamic_contract_synthesis: bool = Field(
        default=True,
        description="Enable Layer S dynamic Hoare contract synthesis and SMT-filtered assertions in J2.",
    )
    enable_behavioral_oracle: bool = Field(
        default=True,
        description="Enable Layer M dynamic metamorphic & boundary behavioral oracle in J2.",
    )
    enable_micro_universe_injection: bool = Field(
        default=True,
        description="Enable Layer U live contract-probed micro-universe injection in open-world mode (closed_verified stays strictly closed).",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.modules_dir is None:
            self.modules_dir = self.project_root / "modules"
        if self.embedding_cache_path is None:
            self.embedding_cache_path = (self.modules_dir or (self.project_root / "modules")) / "embedding_cache.db"
        if self.logs_dir is None:
            self.logs_dir = self.project_root / "logs"
        if self.models_dir is None:
            self.models_dir = self.project_root / "models"
        if self.rerankers_dir is None:
            self.rerankers_dir = (self.models_dir or (self.project_root / "models")) / "rerankers"
        if self.decision_models_dir is None:
            self.decision_models_dir = (self.models_dir or (self.project_root / "models")) / "decision_models"


settings = StrataSettings()


def effective_allow_estimated_scalars(
    override: Optional[bool] = None,
    target_settings: Any = None,
) -> bool:
    """Resolve whether model-estimated required scalars are allowed (never permits external_asset fabrication)."""
    if override is not None:
        return bool(override)
    st = settings if target_settings is None else target_settings
    return bool(getattr(st, "allow_model_estimated_scalars", False)) or (
        str(getattr(st, "binder_grounding_mode", "schema_aware") or "").strip().lower()
        == "schema_aware_estimated"
    )


VALID_DECISION_ROLES: Tuple[str, ...] = ("choice", "entailment", "slots")


def parse_decision_roles(raw: Optional[str]) -> set[str]:
    """Parse comma-separated native decision model roles from `VALID_DECISION_ROLES`."""
    if raw is None:
        return set()
    tokens = [tok.strip().lower() for tok in str(raw).split(",") if tok.strip()]
    unknown = [tok for tok in tokens if tok not in VALID_DECISION_ROLES]
    if unknown:
        raise ValueError(
            f"Unknown decision role(s): {unknown}. Valid roles are {list(VALID_DECISION_ROLES)}."
        )
    return set(tokens)


def register_strata_runtime_flags(parser: Any) -> None:
    """Register STRATA layer strategy and calibration override flags on an argparse parser."""
    parser.add_argument(
        "--schema-decode-mode",
        choices=["direct_gbnf", "three_pass_fallback"],
        default=None,
        help="Structured JSON decoding mode (default: three_pass_fallback)",
    )
    parser.add_argument(
        "--binder-grounding-mode",
        choices=["schema_aware", "schema_aware_estimated", "legacy_strict"],
        default=None,
        help="Stage-2 parameter binder grounding mode (default: schema_aware)",
    )
    parser.add_argument(
        "--choice-scorer-mode",
        choices=["auto", "reranker", "decision", "llm", "none"],
        default=None,
        help="Layer-3 hom-set tie choice scorer backend (default: auto)",
    )
    parser.add_argument(
        "--decision-model",
        type=str,
        default=None,
        help="Optional dedicated System-One decision model (e.g. <local-decision-model>) for native decision roles",
    )
    parser.add_argument(
        "--decision-roles",
        type=str,
        default=None,
        help="Comma-separated roles for --decision-model: subset of choice,entailment,slots (default: choice,entailment)",
    )
    parser.add_argument(
        "--reranker-cascade-model",
        type=str,
        default=None,
        help="Optional secondary cascade reranker/decision model (e.g. <local-decision-model>)",
    )
    parser.add_argument(
        "--reranker-cascade-band",
        type=str,
        default=None,
        help="Cascade uncertainty band ('auto' or 'low,high' such as '0.50,0.75')",
    )
    parser.add_argument(
        "--rrf-dense-weight-mode",
        choices=["auto", "uniform", "dense_2_1"],
        default=None,
        help="RRF dense-to-BM25 weighting mode (default: auto)",
    )
    parser.add_argument(
        "--max-coercion-hops",
        type=int,
        default=None,
        help="Override maximum categorical coercion chain depth (default: 4)",
    )
    parser.add_argument(
        "--elaboration-best-of-k",
        type=int,
        default=None,
        help="Number of diverse candidates sampled and verifier-ranked in J2 elaboration (default: 1)",
    )
    parser.add_argument(
        "--no-small-universe-calibration",
        action="store_true",
        default=False,
        help="Disable dynamic conformal transfer/calibration on small (<5 non-core) universes",
    )
    parser.add_argument(
        "--no-j2-type-constrained-decoding",
        action="store_true",
        default=False,
        help="Disable incremental import/attribute type-constrained token masking in Tier-2 elaboration",
    )
    parser.add_argument(
        "--no-weighted-hole-search",
        action="store_true",
        default=False,
        help="Disable neural-weighted Shannon-MDL ranking in typed-hole enumerative search",
    )
    parser.add_argument(
        "--no-dynamic-few-shot",
        action="store_true",
        default=False,
        help="Disable dynamic universe-derived few-shot exemplar retrieval in Stage 1",
    )
    parser.add_argument(
        "--no-tygar-abstraction",
        action="store_true",
        default=False,
        help="Disable TYGAR coarse-to-fine carrier-head abstraction pruning in PrerequisiteGraph",
    )
    parser.add_argument(
        "--grammar-backend",
        choices=["llama_gbnf", "auto"],
        default=None,
        help="Structured grammar engine backend (default: llama_gbnf)",
    )
    parser.add_argument(
        "--tool-extensions",
        action="store_true",
        default=False,
        help=(
            "Enable optional end-to-end Software Tool Extensions (Option B: SMT contracts, "
            "behavioral oracle, micro-universe probing, effect calculus). Disabled by default "
            "in Core Paper Mode (Option A)."
        ),
    )
    parser.add_argument(
        "--llm-quant-preference",
        choices=["auto", "q4", "q6", "q8", "f16"],
        default=None,
        help="GGUF quantization selection policy when multiple variants exist (default: auto)",
    )
    parser.add_argument(
        "--allow-remote-model-code",
        action="store_true",
        default=False,
        help="Allow loading remote custom Python modeling code outside MODELS_DIR",
    )


def apply_strata_runtime_flags(args: Any, target_settings: Any = None) -> None:
    """Apply explicitly passed CLI strategy/calibration flags onto `target_settings`."""
    st = settings if target_settings is None else target_settings
    if getattr(args, "schema_decode_mode", None) is not None:
        st.llm_schema_decode_mode = str(args.schema_decode_mode)
    if getattr(args, "binder_grounding_mode", None) is not None:
        st.binder_grounding_mode = str(args.binder_grounding_mode)
        if str(st.binder_grounding_mode).strip().lower() == "schema_aware_estimated":
            st.allow_model_estimated_scalars = True
    if getattr(args, "choice_scorer_mode", None) is not None:
        st.choice_scorer_mode = str(args.choice_scorer_mode)
    if getattr(args, "decision_model", None) is not None:
        st.decision_model = str(args.decision_model).strip() or None
    if getattr(args, "decision_roles", None) is not None:
        parse_decision_roles(str(args.decision_roles))
        st.decision_roles = str(args.decision_roles).strip()
    if getattr(args, "reranker_cascade_model", None) is not None:
        st.reranker_cascade_model = str(args.reranker_cascade_model)
    if getattr(args, "reranker_cascade_band", None) is not None:
        st.reranker_cascade_band = str(args.reranker_cascade_band)
    if getattr(args, "rrf_dense_weight_mode", None) is not None:
        st.retrieval_rrf_dense_weight_mode = str(args.rrf_dense_weight_mode)
    if getattr(args, "max_coercion_hops", None) is not None:
        st.max_coercion_hops = max(0, int(args.max_coercion_hops))
    if getattr(args, "elaboration_best_of_k", None) is not None:
        st.elaboration_best_of_k = max(1, min(8, int(args.elaboration_best_of_k)))
    if bool(getattr(args, "no_small_universe_calibration", False)):
        st.enable_dynamic_small_universe_calibration = False
    if bool(getattr(args, "no_j2_type_constrained_decoding", False)):
        st.enable_j2_type_constrained_decoding = False
    if bool(getattr(args, "no_weighted_hole_search", False)):
        st.enable_weighted_hole_search = False
    if bool(getattr(args, "no_dynamic_few_shot", False)):
        st.enable_dynamic_few_shot = False
    if bool(getattr(args, "no_tygar_abstraction", False)):
        st.enable_tygar_abstraction = False
    if getattr(args, "grammar_backend", None) is not None:
        st.grammar_backend = str(args.grammar_backend)
    if getattr(args, "llm_quant_preference", None) is not None:
        st.llm_quant_preference = str(args.llm_quant_preference)
    if bool(getattr(args, "allow_remote_model_code", False)):
        st.allow_remote_model_code = True
    if bool(getattr(args, "tool_extensions", False)):
        st.enable_tool_extensions = True
        st.enable_dynamic_contract_synthesis = True
        st.enable_behavioral_oracle = True
        st.enable_micro_universe_injection = True


def active_strata_flags_metadata(target_settings: Any = None) -> Dict[str, Any]:
    """Return active strategy and calibration flag values for telemetry/benchmark logs."""
    st = settings if target_settings is None else target_settings
    return {
        "schema_decode_mode": st.llm_schema_decode_mode,
        "binder_grounding_mode": st.binder_grounding_mode,
        "allow_model_estimated_scalars": effective_allow_estimated_scalars(None, st),
        "choice_scorer_mode": st.choice_scorer_mode,
        "decision_model": st.decision_model,
        "decision_roles": st.decision_roles,
        "reranker_cascade_model": st.reranker_cascade_model,
        "reranker_cascade_band": st.reranker_cascade_band,
        "rrf_dense_weight_mode": st.retrieval_rrf_dense_weight_mode,
        "max_coercion_hops": int(st.max_coercion_hops),
        "max_prerequisite_hops": int(st.max_prerequisite_hops),
        "elaboration_best_of_k": int(st.elaboration_best_of_k),
        "small_universe_calibration": bool(st.enable_dynamic_small_universe_calibration),
        "j2_type_constrained_decoding": bool(st.enable_j2_type_constrained_decoding),
        "weighted_hole_search": bool(st.enable_weighted_hole_search),
        "dynamic_few_shot": bool(st.enable_dynamic_few_shot),
        "tygar_abstraction": bool(st.enable_tygar_abstraction),
        "grammar_backend": str(st.grammar_backend),
        "enable_tool_extensions": bool(getattr(st, "enable_tool_extensions", False)),
        "llm_quant_preference": str(st.llm_quant_preference),
        "allow_remote_model_code": bool(st.allow_remote_model_code),
    }


PROJECT_ROOT = settings.project_root
MODULES_DIR = str(settings.modules_dir)
LOGS_DIR = str(settings.logs_dir)
MODELS_DIR = str(settings.models_dir)
RERANKERS_DIR = str(settings.rerankers_dir)
DECISION_MODELS_DIR = str(settings.decision_models_dir)
USE_RERANKER = settings.use_reranker
RERANKER_MODEL = settings.reranker_model
