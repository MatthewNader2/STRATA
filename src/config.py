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
    use_reranker: bool = Field(default=False, description="Whether neural reranking is explicitly forced on/off.")
    preferred_embedders: List[str] = Field(default_factory=list, description="Optional preference order for embedder discovery.")
    preferred_llms: List[str] = Field(default_factory=list, description="Optional preference order for LLM discovery.")
    preferred_rerankers: List[str] = Field(default_factory=list, description="Optional preference order for reranker discovery.")
    llm_context_length: int = Field(default=4096, ge=512)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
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
    llm_disable_thinking: bool = Field(
        default=True,
        description="Suppress chain-of-thought reasoning blocks for low-latency structured synthesis.",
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
        description="Calibrated H_0 out-of-universe minimum reranker probability floor.",
    )
    mdl_coercion_weight: float = Field(
        default=0.25,
        ge=0.0,
        le=5.0,
        description="MDL prior weight per unit lossless coercion cost.",
    )
    enable_prerequisite_planning: bool = Field(
        default=True,
        description="Opt-in bounded same-module stateful prerequisite planning fallback.",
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
    max_prerequisite_hops: int = Field(
        default=2,
        ge=0,
        le=4,
        description="Maximum hop depth for opt-in bounded stateful prerequisite search.",
    )
    max_coercion_hops: int = Field(default=3, ge=0, le=8)
    ambiguity_temperature: float = Field(default=0.10, gt=0.0)
    ambiguity_entropy_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    ambiguity_margin_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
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
        default=0.35,
        ge=0.0,
        le=5.0,
        description="Prior blending weight for optional GNN choice probabilities in CategoricalPlanner.",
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


settings = StrataSettings()

PROJECT_ROOT = settings.project_root
MODULES_DIR = str(settings.modules_dir)
LOGS_DIR = str(settings.logs_dir)
MODELS_DIR = str(settings.models_dir)
RERANKERS_DIR = str(settings.rerankers_dir)
USE_RERANKER = settings.use_reranker
RERANKER_MODEL = settings.reranker_model
