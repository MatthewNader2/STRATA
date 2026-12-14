# STRATA — Agent & Architecture Guide (`Agents.md`)

> **STRATA** (*Symbolic Topological Routing Architecture for Typed Automata*) is a proof-carrying neuro-symbolic program synthesis engine built around a graded substructural type system and a resource-aware Symmetric Monoidal Category (SMC) planner over hot-swappable JSON module manifests (`modules/*.json`).

This document explains STRATA from first principles — its mission, mathematical theory, non-negotiable engineering rules (and **why English heuristics, hardcodes, and shortcuts must never be used**), end-to-end execution pipeline, domain universes, and contributor/agent verification workflows.

---

## 1. Goals & Aims

Open-ended autoregressive code generation with small local language models (`0.8B`–`7B`) suffers from four systemic failure modes: **API hallucination**, **silent type/shape/unit mismatches**, **resource & lifecycle leaks** (unclosed handles, use-after-close, leaked ambient states), and **uncalibrated overconfidence** when asked to solve out-of-universe tasks.

STRATA's core aims are:

1. **Proof-Carrying Composition over Open-Ended Guessing:** Replace free-form token prediction of library calls with typed categorical derivation planning over declarative `ModuleManifest` schemas, so every emitted program is backed by a checked derivation proof.
2. **Decoupled Synthesis Kernel & Hot-Swappable Universes:** Keep the entire synthesis kernel (`src/`) 100% independent of any domain, API, Python package, benchmark, or target programming language. Adding, removing, or swapping a universe (even an unseen proprietary SDK or a non-Python target like Rust or HTML5) requires zero changes to `src/`.
3. **High Soundness & Calibrated Abstention on Small Local Models:** Enable compact local models (primary `qwen3.5-0.8b-instruct` + `jina-embeddings-v5-text-nano` + cross-encoder reranker, with optional `7B` reference backbones) to synthesize complex multi-domain pipelines while cleanly refusing infeasible (`OUT_OF_UNIVERSE`, `UNDER_SPECIFIED`, `AMBIGUITY`, `MISSING_EXTERNAL_ASSET`, `UNCOMPOSABLE_TYPES`, `UNAVAILABLE_MODULE`) requests via formal $H_0$ statistical gating rather than fabricating buggy code.
4. **Cross-Domain Interoperability Without Leakage:** Allow dependent domains (e.g., `pandas` or `cv2` depending on `numpy`, or `seaborn` on `pandas` and `matplotlib`) to declare official bridge morphisms in the *dependent* manifest while keeping upstream/root domains strictly neutral and decoupled.

---

## 2. Non-Negotiable Engineering Principles

### Why We Cannot Rely on English Heuristics, Hardcodes, or Domain Cheats

STRATA is designed as a **general formal system across arbitrary domains and target languages** and is audited strictly against peer-review hygiene rules ([scripts/check_static.py](scripts/check_static.py), [scripts/lint_modules.py](scripts/lint_modules.py), [scripts/audit_modules.py](scripts/audit_modules.py)). Any shortcut using English heuristics or hardcoded domain knowledge fails on three fundamental fronts:

1. **Unseen & Blind Universes Break Hardcoded Knowledge:**
   STRATA is evaluated on blind synthetic SDKs (`aetheris`, `cryopulse`, `helioflux`), dynamically generated per-task BFCL schemas, and unseen manifests. Hardcoding library names (`"numpy"`, `"pandas"`, `"pygame"`), API names, function-to-carrier maps, or static stdlib lists inside `src/` violates domain agnosticism — `[check_static]` actively scans `src/` to reject hardcoded domain/library assumptions.
2. **Multi-Language & Multi-Universe Correctness Breaks Python/Type-Name Hardcodes:**
   Checking `if carrier == "int"` or `if carrier in ("list", "tuple")` inside frontend, planner, or schema logic silently breaks custom sub-types (`Port <: int`, `SignalArray <: ndarray`), generic parameterized carriers (`list[float]`, `tuple[int, int]`), carrier aliases, and non-Python `LanguageSpec` manifests (`rust` `Vec<T>`, `html`). **Every type/carrier/conversion decision must query `CarrierLattice`, `LanguageBackend`, `UnitAlgebra`, `TemporalAlgebra`, and `RefinementAlgebra` dynamically at runtime** using declared subtypes, supertypes, traits, and coercion edges.
3. **English-Keyword Heuristics Are Brittle & Non-Compositional:**
   Matching arbitrary English trigger phrases to select operations, invent boolean flags, force parameter values, or guess defaults creates false positives on negation/contrastive prompts and collapses when wording changes, paraphrasing is introduced, or prompts arrive in formal IR / non-English / technical jargon.
   - Retrieval must come from semantic embeddings, BM25 IDF overlap, cross-encoder scores, and type-directed categorical feasibility ($\text{Hom}_{\mathcal{C}}(\Gamma, \tau)$), never keyword `if "plot" in prompt` rules.
   - Grounding of user literals must verify actual numeric/unit/date/enum/surface presence or explicit negation scope around the schema's declared slot name and morphological stem — never fabricating ungrounded scalars (except when `allow_model_estimated_scalars=True`) or coercing incompatible meanings.
   - Coercions and prerequisites must exist explicitly as typed morphisms in `modules/*.json` (and official bridges belong only in dependent manifests or explicit `coercion_spec` declarations, never smuggled into neutral upstream manifests or hardcoded in Python).
   - **No promotional comments, benchmark-specific hacks, or test-oracle leakage** anywhere in `src/` or `modules/`.

### Sanctioned Dynamic Design Rules (Summary Checklist for Agents)

| Instead of... | Always use... |
| :--- | :--- |
| Hardcoding Python type names (`int`, `list`, `str`) | Query `CarrierLattice.is_subtype(...)`, `LanguageBackend.canonical_type_head(...)`, and `LanguageBackend.coerce_value_to_carrier(...)` |
| Hardcoding conversion tables or library methods | Declare typed morphisms with `coercion_spec` / traits in manifests (`modules/*.json`, `schemes/core_algebra.json`) |
| Guessing missing allocators/constructors by name | Use `PrerequisiteGraph.find_unit_prerequisite_chain` (unique minimal-cost $f \circ u: \mathbf{1} \to A \to B$, refusing ties) |
| Matching English verbs to pick APIs or force defaults | Use `IntentDecomposer` + asymmetric `MorphismRetriever` + cross-encoder $H_0$ / entailment verification + `SchemaGroundedBinder` |
| Modifying `src/` to support a new library or language | Author a 5-axis `ModuleManifest` (`*.json` with optional `language_spec`), run `lint_modules`, `audit_modules --strict-five-axis --strict-neutral`, and recompile `universe.db` |

---

## 3. End-to-End Architecture & Synthesis Methods

STRATA implements two coordinated judgments — **Judgment 1 (J1)** closed-world proof-carrying composition as the primary path, and **Judgment 2 (J2)** open-context bidirectional elaboration ($\lambda_{\text{STRATA}}$) as a final-resort fallback when enabled — orchestrated by `StrataPipeline` ([src/strata_pipeline.py](src/strata_pipeline.py)).

```mermaid
flowchart TD
    P["User Prompt (NL or Formal IR)"] --> L0{"Layer 0: Frontend<br/>Formal DSL or IntentDecomposer (GBNF)"}
    L0 -->|"ProgramTerm (call / loop / branch / expr)"| L1["Layer 1: MorphismRetriever<br/>Dense + BM25 RRF + Cross-Encoder + H0 Gate"]
    L1 -->|"eta-contraction + tau_H0 distractor pruning"| B["Stage 2: SchemaGroundedBinder<br/>Closed-Loop GBNF Prompt Grounding"]
    B --> L2["Layer 2: CategoricalPlanner<br/>SMC Best-First Search + Coercions + Prereqs + Linear/Ambient"]
    L2 -->|"Derivation + Groupoid Iso Cancellation"| L3["Layer 3: DerivationLowerer<br/>LanguageSpec Code Emission + Algebraic Schemes"]
    L3 -->|"Return Contract / Smoke Witness / Entailment Gates"| L45["Layer 4/5: GEVRSandbox<br/>AST SecurityPolicy + RLIMIT + Confined FS"]
    L1 & B & L2 & L3 -->|"J1 exhausted (Profile E open-context only)"| J2["Judgment 2: BidirectionalElaborator<br/>lambda_STRATA + strata_hole Synthesis"]
    J2 --> L45
```

### 3.1 The 5-Axis Graded Object Contract (`SlotSpec` & `ObjectSignature`)

Defined in [src/schema.py](src/schema.py) and [src/coercion_graph.py](src/coercion_graph.py), every domain and codomain slot declares $\mathcal{T} = \langle \tau, \rho, (\sigma, \mu), \varphi \rangle$ plus `schema_meta`:

1. **Carrier Poset, Functors & Variance ($\tau$, [src/type_system.py](src/type_system.py)):**
   Multi-parent carrier DAG, parametric generic variance (`+`, `-`, `=`), union types, cross-slot single-environment HM type-variable unification (`UnificationEnv`), covariant unary container lifting (`fmap`), declarative format subtyping (`File[...] <: str`), and row-polymorphic `schema_meta` propagation (e.g., tracking column names across transforms).
2. **Strict Symbolic Layouts ($\rho$):**
   Separates explicit `rank_polymorphic=True` from unconstrained `rank=None`, unifies array `dtype`, channel counts/axes, isotropic tuple broadcasting (`isotropic_scalar_broadcast`), and symbolic shapes (e.g., `(N, M)`).
3. **Qualified Typestates, Groupoid Core & Linear/Ambient Lifetimes ($(\sigma, \mu)$):**
   Module-namespaced typestate DAGs (`module::state`, e.g., `python_core::raw_bytes`, `cryptography::authenticated_ciphertext`), disjunctive `accepted_states`, linear resource tracking (`acquire` / `borrow` / `release` validated via `BorrowDAG` to forbid double-release, leaked handles, or use-after-close), singleton `AmbientEffectSpec` capabilities (e.g., global runtime subsystems), and Groupoid Core ($\mathrm{Iso}(\mathcal{C})$) round-trip algebraic cancellation.
4. **Tri-Valued Refinements & Unit Algebra ($\varphi$):**
   Decidable constraint checking (`Interval`, `Parity`, `NonEmpty`, `Positive`, enum canonicalization, etc.) returning `(SAT | UNSAT | UNDECIDED)`, static contradiction ($\bot$) rejection, and dimensional scalar conversion (`UnitAlgebra`) plus date grounding (`TemporalAlgebra`).
5. **Declarative Language Specs & Benton's LNL Adjunction ($F \dashv G$):**
   Open-context pre-bound variables ($\Gamma_0$) and `LanguageSpec` templates allow code emission to Python, Rust, or HTML5 solely from manifest declarations.

### 3.2 Layer 0 — Unified Program IR & Two-Stage Neural Frontend

- **Formal Syntax vs. Neural Compilation ([src/intent_ir.py](src/intent_ir.py), [src/frontends/neural_frontend.py](src/frontends/neural_frontend.py)):**
  Deterministic DSL/IR parses directly into `ProgramTerm` (`formal_syntax`). Natural-language prompts go through **Stage 1 (`IntentDecomposer`)** using GBNF-constrained JSON decoding (`SLM_PROGRAM_JSON_SCHEMA`) to emit `assets`, explicit `required_modules`, and a typed DAG of `call`, `loop`, `branch`, `expr`, and `bind` terms.
- **Strict Grounding & Schema-Grounded Binding (`SchemaGroundedBinder`):**
  After retrieval surfaces top candidate signatures per term, **Stage 2** re-binds missing/incompatible parameters directly from the prompt under GBNF schema constraints, enforcing:
  - Concrete numeric/multiset capacity accounting, unit conversion, and date parsing (`TemporalAlgebra`).
  - Syntactic identifier checking and `allow_normalized_span` + surface-span restoration (`_restore_prompt_surface`, e.g., `"ice_age"` → `"Ice age"`).
  - Boolean slot grounding via exact/segment/`_inflection_stem` matching combined with prompt negation polarity (`_bool_polarity_from_prompt`).
  - Dynamic carrier compatibility and sequence element typing (`coerce_literal_for_slot` using runtime `CarrierLattice` + `LanguageBackend`).

### 3.3 Layer 1 — Hybrid Asymmetric Retrieval & Calibrated $H_0$ Gating

Implemented in [src/morphism_retriever.py](src/morphism_retriever.py) and [src/embedding_cache.py](src/embedding_cache.py):

- **Hybrid Bi-Encoder + BM25 RRF + Cross-Encoder:** Embeds user subgoal queries (`mode="query"`) against indexed morphism signature/docstring documents (`mode="document"`), fuses dense cosine similarity and corpus-IDF BM25 via Reciprocal Rank Fusion (RRF), and re-scores the top pool with `LocalReranker` ([src/reranker.py](src/reranker.py)).
- **Context Conditioning for Under-Informative Queries:** When a non-formal subgoal has fewer than 2 content tokens (`len(unique_q_tokens) < 2`), the dense query is conditioned with a truncated snippet of `raw_prompt` so generic verbs (like `"find"`) resolve in context.
- **Type-Directed Feasibility & $H_0$ Calibration:** `_is_morphism_type_feasible` checks format compatibility and entry-term carrier reachability from $\Gamma_0$ and unit allocators. Out-of-universe inputs fail cleanly via `ood_dense_threshold` (`0.38` default, with multi-token IDF override) and `ood_rerank_threshold` (`0.55` default or split-conformal $\tau_\alpha$ via `calibrate_conformal`).
- **Pre-Planning Graph Contractions ([src/strata_pipeline.py](src/strata_pipeline.py)):**
  - `_eta_contract_phantom_asset_loaders`: Removes phantom ungrounded file-load terms when the target carrier is already bound in $\Gamma_0$.
  - `_prune_unentailed_disconnected_terms`: In multi-term SLM programs with a reranker, drops disconnected non-lifecycle distractor terms whose prompt entailment falls below $\tau_{H_0}$ (and below `max_score - 0.15`) *without* dropping prompt-overlapping intents or masking true OOD inputs (`max_score < tau_h0`).

### 3.4 Layer 2 — Categorical Derivation Planning (`CategoricalPlanner`)

Implemented in [src/categorical_planner.py](src/categorical_planner.py), optional GNN path guidance in [src/gnn/](src/gnn/), and graph search in [src/coercion_graph.py](src/coercion_graph.py):

- **Bounded Coercion & Prerequisite Synthesis:**
  - **Coercions (`CoercionSubcategory`):** Bounded shortest-path search (`max_coercion_hops`) over pure/lossless/optional-lossy coercion morphisms (`coercion_spec.is_coercion=True`), plus unary `fmap` lifting.
  - **Prerequisites & Unit-Prerequisite Chains (`PrerequisiteGraph`):** Synthesizes bounded same-module preparation chains `f: A -> B`, terminal allocators `u: 1 -> B`, and composed unit chains `find_unit_prerequisite_chain` ($f \circ u: \mathbf{1} \to A \to B$, e.g., `KEY_GEN -> CIPHER_INIT -> ENCRYPT`), **strictly refusing ambiguous minimum-cost ties** rather than guessing between sibling constructors.
- **Linear, Borrow, Ambient & Control-Flow Soundness:**
  - Tracks open `acquire` variables, read-only `borrow` owners, `release` consumption, and balanced branch/loop post-conditions.
  - Collapses duplicate live linear resource acquisitions whose coerced parameter maps unify; automatically appends missing cleanups in exit canonicalization (`_canonicalize_lifecycle_order`) with alias back-propagation.
- **Energy Decomposition & Calibrated $H_0$ Reject Option:**
  - Total derivation energy $E(d) = \text{semantic\_nll} + \text{mdl\_cost} + \lambda_{\text{t2}} \text{tier2} + \lambda_{\text{ctx}} \text{unused\_ctx} + \lambda_{\text{param}} \text{dropped\_params} + \lambda_{\text{prereq}} \text{prereqs}$.
  - Crucial invariant: retrieval-calibrated `semantic_nll` is compared against $E_{H_0} = \sum_t (-\ln \tau_{H_0, t})$, whereas within-universe choice-scorer disambiguation priors (`ch_pen`) contribute strictly to `mdl_cost` / total energy so valid constrained paths never trigger false `OUT_OF_UNIVERSE` refusals.
- **Post-Derivation Verification Gates:**
  - Return-contract checking for function targets (arity + carrier match), optional smoke witness execution, single-op prompt entailment $\tau_{H_0}$ verification, and GBNF semantic entailment checks (`_verify_semantic_entailment`) for borderline scores or minimal-pair modifier contrasts.

### 3.5 Judgment 2 — Open-Context Bidirectional Elaboration ($\lambda_{\text{STRATA}}$)

Implemented in [src/bidirectional_elaborator.py](src/bidirectional_elaborator.py) and [src/hole_synthesizer.py](src/hole_synthesizer.py).
When **Profile E** runs in open-context mode (`eligible_elaboration_fallback=True`, i.e., `initial_env`, `function_name`, or `target_var` present) and J1 fails with a non-preservable refusal (such as `AMBIGUITY`, `UNDER_SPECIFIED`, `ENTAILMENT_MISMATCH`, witness/return-contract failure, etc.), STRATA invokes Judgment 2 as a last resort:
- Elaborates `def ...` function signatures or target assignments with typed `strata_hole` splicing, unclosed markdown fence prose trimming (`extract_python_code_block`), and AST/contract verification against loaded universe symbols.

### 3.6 Layer 3 & Layer 4/5 — Lowering, Algebraic Schemes & Sandboxed Execution

- **Algebraic Lowering ([src/derivation_lowerer.py](src/derivation_lowerer.py), [src/language_backend.py](src/language_backend.py), [src/scheme_db.py](src/scheme_db.py)):**
  Renders verified derivation trees into concrete source code using each morphism's declarative `code_template` and `LanguageSpec` formatting/import rules, plus compiled algebraic expression schemes (`schemes/core_algebra.json` -> `ALG_SHAPE_OF`, `ALG_LEN_OF`, indexing, slicing, arithmetic, etc.). Applies sound pure CSE and Groupoid inverse cancellation before emission.
- **GEVR Sandbox ([src/gevr_sandbox.py](src/gevr_sandbox.py), [src/security_policy.py](src/security_policy.py)):**
  Validates AST against `SecurityPolicy`, isolates processes via POSIX `RLIMIT_*`, blocks raw sockets/network, confines filesystem reads/writes to staged ephemeral directories (permitting only CPython stdlib internal pipe FDs needed by sanctioned C/subprocess wrappers such as fontconfig lookup inside `pygame.font.SysFont`, while blocking direct `<sandbox>` raw-fd opens), executes declarative `runtime_setup` hooks (e.g., headless SDL/matplotlib backends), and verifies non-empty expected egress artifacts.

### 3.7 Execution Profiles ([src/config.py](src/config.py))

| Profile | Description |
| :--- | :--- |
| **`0`** (`PURE` / `SYMBOLIC`) | Deterministic formal-syntax parsing + exact morphism lookup + categorical planner (0 neural models). |
| **`A`** | Formal syntax + dense embedding retrieval (no reranker, no LLM). |
| **`B`** | Formal syntax + dense retrieval + neural cross-encoder reranker (no LLM). |
| **`C`** | Neural `IntentDecomposer` (SLM) + hybrid retrieval + categorical planner. |
| **`D`** | Profile `C` + Stage-2 closed-loop `SchemaGroundedBinder`. |
| **`E`** | Profile `D` + cross-encoder reranker + J2 bidirectional elaboration fallback on open-context tasks (`DS-1000`, `BigCodeBench`). |
| **`O`** (`OMEGA`) | Profile `E` + logprob choice-scorer guidance (full primary closed-world STRATA pipeline). |

---

## 4. Domains & Universes

### 4.1 Compiled Default Universe (`modules/*.json` → `modules/universe.db`, SQLite Schema v7)

Compiles **`15` default manifests** totaling **`1,275` morphisms**, **`218` carrier edges**, and **`742` typestates**:

| Module | Morphisms | Role & Dependencies |
| :--- | :---: | :--- |
| `python_core` (`is_core=True`) | 32 | Core scalar/collection types, UTF-8 `str`/`bytes` coercions, `LanguageSpec`, base carriers (`imports: []`). |
| `control_flow` | 33 | Structured loops, conditionals, branches, exception blocks (`imports: ['python_core']`). |
| `numpy` | 154 | N-dimensional array creation, shapes, linear algebra, FFT, set ops, reductions (`imports: ['python_core']`). |
| `pandas` | 221 | DataFrames, Series, CSV/JSON/SQL I/O, transforms, dtype checks, NumPy/CSV bridges (`imports: ['numpy', 'python_core']`). |
| `matplotlib` | 79 | Figures, Axes, subplots, ticks, contours, plotting primitives (`imports: ['numpy', 'python_core']`). |
| `seaborn` | 57 | Statistical visualizations built atop pandas & matplotlib (`imports: ['matplotlib', 'pandas', 'python_core']`). |
| `sklearn` | 132 | Estimators, pipelines, splits, metrics, scoring, inverse transforms (`imports: ['numpy', 'pandas', 'python_core']`). |
| `cv2` | 87 | Image I/O, color conversions, Gaussian blur, Canny edges, morphology, contours (`imports: ['numpy', 'python_core']`). |
| `pillow` | 82 | Image open/convert/filter/save & array coercions (`imports: ['numpy', 'python_core']`). |
| `audio` | 45 | Audio loading, STFT/spectrograms, filtering, signal plotting (`imports: ['matplotlib', 'numpy', 'python_core']`). |
| `cryptography` | 81 | CSPRNG allocators (`stateful_allocation`), SHA/HMAC, Fernet/AESGCM/ChaCha20/RSA, Base64 (`imports: ['python_core']`). |
| `pathlib` | 65 | Confined path inspection, globbing, directory traversal, reading/writing (`imports: ['python_core']`). |
| `requests` | 66 | HTTP sessions, GET/POST requests, headers, auth, streaming responses (`imports: ['python_core']`). |
| `pygame` | 94 | Headless-capable runtime/font ambient states, surfaces, rects, events, clocks (`imports: ['python_core']`). |
| `sqlite3` | 47 | Connection/cursor linear lifecycles, parameterized queries, schema/table writes (`imports: ['python_core']`). |

### 4.2 Unseen / Blind Fixtures & External Universes

- **Blind Synthetic SDKs (`benchmarks/fixtures/`):**
  - `aetheris` (`15` morphisms): Optical interferometry & Zernike wavefront SDK (`mount_optical_table` → `lock_reference_laser` → `arm_phase_modulator` → `sweep_fringe_interferogram` → `unwrap_phase_residues` → `solve_zernike_wavefront` → `export_phase_lut` → `park_optical_table`).
  - `cryopulse` (`11` morphisms): Cryogenic vessel & SQUID flux pulse compiler (`CRYOPULSE_INIT_VESSEL` → `CHILL` → `ENERGIZE` → `CAPTURE` → ... → `EXPORT`).
  - `helioflux` (`9` morphisms): Solar sail bus telemetry & thermal radiator lifecycle SDK.
  - Note: Including all `3` blind fixtures brings the strict manifest audit total to **`18` manifests, `1,310` morphisms, `4,472` strict 5-axis slots**.
- **Multi-Language Target Fixtures (`benchmarks/fixtures/multilang/`):** Declarative `rust` and `html` universe tests verifying `LanguageBackend` emission beyond Python.
- **Dynamic Per-Task Universes (BFCL v3):** `benchmarks/external_bfcl.py` dynamically compiles each BFCL task's OpenAI-style JSON tool definitions into an ephemeral `ModuleManifest` paired with `python_core` carriers (preserving nested list/tuple/enum/dict contracts) at evaluation time.
- **Algebraic Core Schemes (`schemes/core_algebra.json`):** `14` language-agnostic core trait/algebraic schemes compiled via `tools/compile_schemes.py` into `src/scheme_db.py`.

---

## 5. Verification & Development Workflow for Agents

Before committing **any** change to `src/`, `modules/`, `schemes/`, or `benchmarks/`:

```bash
PY=/home/matthew/.pyenv/shims/python

# 1. Static hygiene (zero hardcoded domain leakage / undefined names), lint, strict 5-axis & neutrality audits
"$PY" scripts/check_static.py \
  && "$PY" scripts/lint_modules.py --include-fixtures \
  && "$PY" scripts/audit_modules.py --strict-five-axis --strict-neutral --include-fixtures \
  && "$PY" tools/compile_schemes.py \
  && "$PY" -m src.cli compile --clean \
  && "$PY" -m src.cli validate \
  && "$PY" -m pytest tests/ -q
```

### Fast Targeted Benchmark Debugging (`--task-ids` & `--fail-fast`)

Avoid waiting on full 30–120 task sweeps when diagnosing specific failures; every runner supports `--task-ids` and `--fail-fast` (stopping immediately on the first unacceptable result):

```bash
PY=/home/matthew/.pyenv/shims/python
EMB=jina-embeddings-v5-text-nano
SLM=qwen3.5-0.8b-instruct

# Internal suite
"$PY" -m benchmarks.run_local --arm strata --profile O --reranker --suite internal_full \
  --task-ids "crypto,v2_blind_aetheris_nl" --fail-fast --llm "$SLM" --embedder "$EMB" --seed 42

# BFCL v3 (120 tasks total: 40 simple / 40 multiple / 40 irrelevance)
"$PY" -m benchmarks.external_bfcl --arm strata --profile O --reranker \
  --task-ids "multiple_115,multiple_160,irrelevance_72" --fail-fast --llm "$SLM" --embedder "$EMB" --seed 42

# BigCodeBench & DS-1000 (Profile E + RR, basis_complete)
"$PY" -m benchmarks.external_bigcodebench --arm strata --profile E --reranker \
  --filter-mode basis_complete --task-ids "BigCodeBench_9" --fail-fast --llm "$SLM" --embedder "$EMB" --seed 42

"$PY" -m benchmarks.external_ds1000 --arm strata --profile E --reranker \
  --filter-mode basis_complete --task-ids "ds1000_numpy_330" --fail-fast --llm "$SLM" --embedder "$EMB" --seed 42
```

### Key Codebase Map

- Core types, lattice, coercions, prerequisites: [src/schema.py](src/schema.py), [src/type_system.py](src/type_system.py), [src/coercion_graph.py](src/coercion_graph.py), [src/core_calculus.py](src/core_calculus.py), [src/language_backend.py](src/language_backend.py)
- Frontends & retrieval: [src/intent_ir.py](src/intent_ir.py), [src/frontends/neural_frontend.py](src/frontends/neural_frontend.py), [src/morphism_retriever.py](src/morphism_retriever.py), [src/reranker.py](src/reranker.py), [src/embedding_cache.py](src/embedding_cache.py)
- Planning, J2 elaboration, lowering, sandbox: [src/categorical_planner.py](src/categorical_planner.py), [src/bidirectional_elaborator.py](src/bidirectional_elaborator.py), [src/hole_synthesizer.py](src/hole_synthesizer.py), [src/derivation_lowerer.py](src/derivation_lowerer.py), [src/scheme_db.py](src/scheme_db.py), [src/gevr_sandbox.py](src/gevr_sandbox.py), [src/security_policy.py](src/security_policy.py)
- Pipeline orchestration & CLI: [src/strata_pipeline.py](src/strata_pipeline.py), [src/cli.py](src/cli.py), [src/config.py](src/config.py), [src/universe_db.py](src/universe_db.py)
- Audits & compiler tools: [scripts/check_static.py](scripts/check_static.py), [scripts/lint_modules.py](scripts/lint_modules.py), [scripts/audit_modules.py](scripts/audit_modules.py), [tools/compile_universe.py](tools/compile_universe.py), [tools/compile_schemes.py](tools/compile_schemes.py)
