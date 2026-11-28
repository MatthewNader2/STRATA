# STRATA Master Remediation Plan (Pre-Alpha `0.1.0-alpha`)

> **Status:** Pre-Alpha (`0.1.0-alpha`) — Not yet released.
> **Target Standard:** Peer-review / ICML submission readiness with exact spec-to-code alignment, zero ad-hoc hardcodes, neutral benchmarks, and transparent scope limitations.

---

## 1. Hard Engineering & Research Constraints

- **Budget & Compute:** Strictly **\$0** budget on local laptop hardware (**RTX 3070 Ti Laptop GPU, 8 GB VRAM**, 14 GB host RAM, local GGUF/embedding/reranker weights under `models/`, local CPU sandbox execution). No paid APIs or cloud GPU assumptions.
- **Zero Slopware / Zero Band-Aid Discipline:** Do **not** blindly delete hardcodes, and do **not** replace an ad-hoc hack with another heuristic. Always trace the underlying missing formal concept or universe information that forced the hack and upgrade the schema, algebraic representation, or closed-loop interface so the behavior emerges universally.
- **Strict Execution Order:**
  1. Clean hygiene, pre-alpha versioning, and mathematical naming (**Phase 0**).
  2. Fix STRATA's Universe schema, formal soundness, prototype manifests, closed-loop NL architecture, and performance (**Phases 1–4**) *first*.
  3. Fix benchmark harnesses, confounds, and evaluators (**Phase 5**).
  4. Evaluate STRATA, fair local baselines, and neutral external benchmarks (**Phase 6**).
  5. Finalize spec-to-code proofs and ICML artifact documentation (**Phase 7**).
- **Strict Anti-Cheating Verification Protocol:** Execution steps modify only implementation/manifest/infrastructure code and never author self-grading test suites or weaken evaluators. After every atomic fix, the planner directly inspects the diff and runs independent targeted falsification probes to verify legitimacy before advancing.

---

## 2. Root-Cause Concept Map (Ad-Hoc Hack $\to$ True Universal Fix)

| Existing Hardcode / Band-Aid | Failure That Caused It | Missing Mathematical / Architectural Concept | True Universal Fix |
| :--- | :--- | :--- | :--- |
| `_FORMAT_EXT_EQUIV` & `file[...]` parsing (`src/typed_planner.py`) | `photo.jpeg` rejected where `File[Image, JPG]` expected | **Declarative Format / Media Carrier Ontology** in the Universe | Format objects declare canonical extensions/MIME aliases and subsumption (`JPEG <= ImageFormat`, `File[+M, +F]`); a pure path-to-carrier typifier reads them declaratively from $\mathcal{U}$ |
| 5-pass fuzzy parameter matching & scalar-to-tuple hack (`src/schema.py`) | Open-loop SLM guessed parameter names (`kernel=5`) without seeing morphism domains (`ksize: Tuple[int,int]`) | **Closed-Loop Schema-Grounded Binding** + explicit coercions | Retrieve candidate morphisms first, expose their exact domain signatures to constrained extraction; express shape promotions as explicit Universe coercions, never silent binder duplication |
| Blind `make_slot_fill_fn` omitting `raw_prompt` (`src/profile_adapters.py`) | Missing optional parameters caused `UNBOUND_PORT` | **Separation of Prompt Extraction vs. Declared Default Policy** | Extractor sees `raw_prompt` + candidate domain schema; absent optional slots use declared `default_value` (with explicit provenance); absent required slots refuse cleanly (`UNDER_SPECIFIED`) |
| ~350-line SLM heuristics & unit suffix stripping (`src/frontends/slm_compiler.py`) | Unconstrained 0.8B JSON output drifted & included physical units (`15 mK`, `500 ms`) | **GBNF Constrained Decoding** + **Declarative Unit Algebra** | Compile compact JSON grammar once (cached GBNF); declare optional SI/domain units on scalar slots so `"15 mK"` converts algebraically instead of regex-stripping suffixes |
| Magic cost penalties (`+0.85, +0.65, +10.0`) & fake Shannon posterior (`src/typed_planner.py`) | Needed to rank feasible plans & reject vague/ambiguous tasks | **Separation of Hard Algebraic Feasibility vs. Calibrated Likelihood + $H_\varnothing$** | Hard algebraic rules filter infeasible morphisms strictly ($P=0$); feasible plans are ranked by calibrated log-likelihood + MDL coercion prior with explicit $H_\varnothing$ abstain mass |
| `min_dense_sim = 1e-6` (`src/subgoal_retrieval.py`) | Avoided empty candidate sets on noisy paraphrases | **Calibrated OOD Rejection Floor** | Fit/calibrate cosine + lexical margin thresholds against an explicit $H_\varnothing$ OOD hypothesis so wrong-domain / irrelevance queries reject directly at retrieval (`OUT_OF_UNIVERSE`) |
| `if {trigger} and {screen} is not None: pygame.quit()` & unused `status` ports (`pygame.json`, `pandas.json`) | Libraries mutate global state (`pygame.init`/`quit`) or return `None` (`df.to_csv`) | **Ambient Linear Capabilities** & **Unit Codomain (`1`)** | Linear context tracks ambient singleton tokens (`pygame::runtime`) acquired/borrowed/released independently of Python variables; sink morphisms declare empty Unit codomain (`{}`) |
| Python `import`/`keyword.kwlist`/variance hardcodes (`src/port_binder.py`, `src/type_system.py`) | `LanguageSpec` omitted reserved keywords, variance, and import extraction | **Complete Declarative `LanguageSpec` & Constructor Variance** | Move reserved keywords, import grammar, literal formatters, and generic constructor variance (`+`, `-`, `=`) into the Universe's core specification |
| `exit_borrow_owners` dropped, independent port unification, unsound covariance, silent opaque refinements, gradual `None` layout | Incomplete formal implementation vs. paper theorems | **Exact Graded Linear Monoidal Type Theory** | Implement full borrow-DAG propagation across control flow, single-environment cross-port unification with poset LUB, variance-respecting generics, tri-valued refinements with $\bot$, and strict vs. explicit-gradual layout checking |

---

## 3. Mathematical Naming & Pre-Alpha Versioning Specification

All premature `v2` / `2.0.0` labels and legacy `NSTL` / `nstl` identifiers are replaced across metadata, configuration, engine code, manifests, tools, and benchmarks:

| Current Sloppy / Legacy Name | Mathematical / Canonical Replacement | Formal Role |
| :--- | :--- | :--- |
| `STRATA v2`, `2.0.0`, `v2_expanded` | `STRATA` (`0.1.0-alpha`), `strata_suite` | Honest pre-alpha version identifier |
| `NSTL*`, `nstl.log`, `NSTLInteractiveShell` | `STRATA*`, `strata.log`, `StrataShell` | Remove legacy predecessor branding |
| `Tree` / `Domain` (`trees/*.json`) | `ModuleManifest` / `Subcategory` (`modules/*.json`) | Hot-swappable org package (avoids colliding with categorical *domain*) |
| `CompiledLattice` / `lattice.db` | `CompiledUniverse` / `universe.db` | Composed hot-swappable routing Universe $\mathcal{U}$ |
| `Cell` / `cell_id` / `domain_name` | `Morphism` / `morphism_id` / `module_name` | Morphism $f : \mathrm{dom}(f) \to \mathrm{cod}(f)$ |
| `inputs` / `outputs` / `PortSchema` | `domain` / `codomain` / `SlotSpec` | Categorical domain & codomain of $f$ |
| `TypePoset` | `CarrierLattice` | Bounded carrier poset $(\mathrm{Ob}, \le_{\mathrm{Ob}}, \top, \bot, \mathrm{Var})$ |
| `RefinementSet` | `RefinementAlgebra` | Tri-valued decidable refinement lattice |
| `LiveBridgeGraph` / `bridge_profile` | `CoercionSubcategory` / `coercion_spec` | Pure lossless coercion subcategory $\mathcal{C}_{\mathrm{coerce}}$ |
| `TypedIR` / `IRNode` / `IRProgram` | `IntentTerm` / `ApplyTerm` / `BranchTerm` / `LoopTerm` / `ProgramTerm` | Surface AST of user intent |
| `TypedIRPlanner` / `ExecutionPlan` / `PlanStep` | `CategoricalPlanner` / `TypedDerivation` / `DerivationStep` | Proof-carrying morphism composition |
| `PortBinder` | `DerivationLowerer` | Target-language code emitter driven by `LanguageSpec` |
| `NeutralSubgoalRetriever` | `MorphismRetriever` | Calibrated hybrid retriever with $H_\varnothing$ OOD gate |
| `SLMCompiler` (+ blind `slot_fill_fn`) | `IntentDecomposer` + `SchemaGroundedBinder` | Two-stage closed-loop GBNF neural frontend |

---

## 4. Full Master Task List (Phases 0–7)

### Phase 0 — Repository Hygiene, Pre-Alpha Versioning & Mathematical Naming Refactor
- [x] **0.1** Create `docs/MASTER_REMEDIATION_PLAN.md` and archive/clean workspace clutter (stale `.rag_cache/`, `.tmp_venv/`, root `total*.log`).
- [x] **0.2** Purge all premature `v2` / `2.0.0` labels across packaging, configuration, schemas, scripts, and CLI $\to$ `0.1.0-alpha`; purge all legacy `nstl` / `NSTL` identifiers $\to$ `STRATA` / `strata` without compatibility shims.
- [x] **0.3** Execute full Mathematical Naming Refactor across `src/`, `tools/`, `scripts/`, `strata_cli.py`, and module manifests (`Tree`/`Domain` $\to$ `ModuleManifest`/`Subcategory` under `modules/*.json`, `CompiledLattice` $\to$ `CompiledUniverse` / `universe.db`, `Cell` $\to$ `Morphism`, `inputs`/`outputs`/`PortSchema` $\to$ `domain`/`codomain`/`SlotSpec`, `TypePoset` $\to$ `CarrierLattice`, `RefinementSet` $\to$ `RefinementAlgebra`, `LiveBridgeGraph` $\to$ `CoercionSubcategory`, `TypedIR` $\to$ `IntentTerm`, `TypedIRPlanner`/`ExecutionPlan`/`PlanStep` $\to$ `CategoricalPlanner`/`TypedDerivation`/`DerivationStep`, `PortBinder` $\to$ `DerivationLowerer`, `NeutralSubgoalRetriever` $\to$ `MorphismRetriever`, `SLMCompiler` $\to$ `IntentDecomposer` + `SchemaGroundedBinder`).
- [x] **0.4** Planner Verification: run static checks (`check_static.py`, `pyflakes`), verify zero leftover legacy `nstl`/`2.0.0`/`v2` leaks, and smoke-test CLI and imports.

### Phase 1 — Universe Schema Upgrade & Formal Soundness Fixes
- [x] **1.1** Upgrade Universe & `ModuleManifest` Schema: normalize `types` strictly to `dict` (reject legacy `list`); add declarative constructor variance (`covariant | contravariant | invariant`), Format Ontology (extensions & MIME aliases), Unit Algebra (scalar unit + conversion factor), `ambient_effects` on singleton capabilities, Unit (`1`, empty `codomain: {}`) for sinks, complete `LanguageSpec` (`reserved_keywords`, `import_extraction_patterns`, `literal_formatters`, `generic_variance_defaults`), symbolic qualifier tags; delete 5-pass fuzzy parameter matcher and scalar-to-tuple broadcast hack.
- [x] **1.2** Fix `CarrierLattice` & Unification Soundness: replace hardcoded Python container variance with declarative `LanguageSpec`/`CarrierLattice` variance (`List[=T]`, `Dict[=K,=V]`, `Set[=T]` invariant; `Sequence[+T]`, `Tuple[+T...]`, `File[+M,+F]` covariant; `Callable[(-A),+R]` contravariant in args); implement true poset LUB ($a \vee b$) in `_bind_var_lower`; implement single-environment unified cross-port substitution $\theta$ across all domain slots and reject uninstantiated free codomain variables.
- [x] **1.3** Fix Tri-Valued Decidable `RefinementAlgebra`: add $\bot$ unsatisfiability detection (`min=10, max=5`, contradictory bounds/parity) rejected at manifest compile time; complete decidable literal checker (`gt/ge/lt/le/eq/ne/range`, `positive`, `negative`, `non_negative`, `nonzero`, `odd`, `even`, `divisible_by(k)`, `non_empty`, `enum_values`, `len_min/max`); return tri-valued `(SAT | UNSAT | UNDECIDED)` so unknown predicates never silently pass as `SAT`; implement unit conversion.
- [x] **1.4** Enforce Strict Layout Contract Semantics: separate explicit `rank_polymorphic=True` ($\top_{\mathrm{layout}}$) from unspecified `rank=None`; reject unverified `rank=None` sources feeding strict `rank`/`channel_count` requirements in sound mode.
- [x] **1.5** Fix Exact Linear & Ambient Resource Safety Across Control Flow: propagate full `BorrowDAG` (`borrow_owners`) out of `_plan_block`, `branch` joins, and `loop` fixed-point checks; enforce $x \in \mathrm{Live}$ on `release(x)` (rejecting double-close and unacquired close) and transitively invalidate borrows; track `Ambient` singleton linear tokens (`pygame::runtime`, `cv2::gui_window`, etc.) with leak-free block exit $\mathrm{Ambient} = \emptyset$; enforce `[T-Branch]` and `[T-Loop]` resource invariance.
- [x] **1.6** Fix Surface Control Flow & `DerivationLowerer`: support `BranchTerm` (`if/else`) and `LoopTerm` (`while`/`for`) in `FormalTermParser`; fix missing `var_remap` substitution on `step.condition`; drive all reserved keywords, import extraction, and literal formatting from `LanguageSpec`.
- [x] **1.7** Audit & Remediate All 17 Prototype Manifests (`modules/*.json` + `benchmarks/fixtures/*/*.json`): convert `PYGAME_QUIT`/`FONT_QUIT`/`MIXER_QUIT`/`MUSIC_*` to ambient capabilities + Unit codomain; change unused `PD_TO_*` `status` outputs to `codomain: {}`; remove fake `sns_bridge_dataframe_to_axes`; replace raw `{body}` string-injection templates; balance `acquire`/`release` pairs in `requests`, `pygame`, `matplotlib`, `sqlite3`, `aetheris` (`AETHERIS_SWEEP_FRINGE_INTERFEROGRAM` verified accurate); migrate 32 opaque invariants (`cleaned`, `scaled_features`, `sorted`, `normalized`, `complex`) to explicit typestate/qualifier tags/dtypes; retain `db_connection` in `python_core` as PEP 249 protocol interface; populate declarative Format Ontology & variance; namespace all colliding typestate vocabularies; populate all missing slot descriptions.

### Phase 2 — Universal Closed-Loop NL Architecture & Ad-Hoc Band-Aid Removal
- [x] **2.1** Declarative Format & File-Path Typing: delete `_FORMAT_EXT_EQUIV` and hardcoded `file[...]` parsing; resolve path literals strictly via the Universe's Format Ontology + `File[+M, +F]`.
- [x] **2.2** Calibrated Retrieval & Explicit $H_\varnothing$ OOD Gate: delete `min_dense_sim = 1e-6`; implement hybrid dense + BM25 RRF scoring with calibrated out-of-universe floor $\tau_{\mathrm{OOD}}$ + score-margin check emitting `OUT_OF_UNIVERSE` directly (not accidental `UNCLOSED_RESOURCE`).
- [x] **2.3** Closed-Loop Schema-Grounded GBNF Frontend: delete the ~350-line heuristic post-processor in `slm_compiler.py` and the blind `make_slot_fill_fn`; build a 2-stage frontend (`IntentDecomposer` + single batched `SchemaGroundedBinder` using `raw_prompt` + candidate morphism domain signatures under cached GBNF grammar + explicit `ABSTAIN` option); enforce strict argument provenance (`PROMPT_GROUNDED` vs. `DECLARED_DEFAULT` vs. `UNDER_SPECIFIED`).
- [x] **2.4** Principled Hard-Feasibility + Calibrated Scoring Planner: delete magic penalties (`+0.85, +0.65, +0.08, +0.35, +0.05, +10.0`) and uncalibrated entropy; separate hard algebraic feasibility ($P=0$), MDL coercion depth prior, calibrated semantic log-likelihood with $H_\varnothing$ mass, and explicit opt-in bounded stateful prerequisite planning; fix duplicate post-release emission (Aetheris haystack `export_phase_lut` after `park_optical_table`).

### Phase 3 — Performance Optimization (\$0 / RTX 3070 Ti 8 GB VRAM)
- [x] **3.1** Cache compiled `LlamaGrammar` GBNF instances by schema hash; verify `enable_thinking=False` suppresses `<think>` token waste cleanly; tune GPU layer offload + `flash_attn=True` within 8 GB VRAM.
- [x] **3.2** Persist content-addressed float16 embeddings keyed by `(morphism_sha256, embedder_id, dim)` in SQLite/mmap so hot-swapped universes embed only unseen morphisms (< 15 ms load).
- [x] **3.3** Precompute carrier transitive closure, LUB table, coercion shortest paths, and BM25 postings inside `universe.db` during compilation (< 15 ms load).
- [x] **3.4** Vectorize cross-encoder reranking into one batched FP16 `torch.inference_mode()` forward pass and manage VRAM residency alongside SLM + embedder.
- [x] **3.5** Reduce sandbox startup overhead via pre-warmed clean fork-per-execution worker preserving strict `RLIMIT`s and AST confinement.
- [x] **3.6** Planner Performance Benchmark Probe: measure wall latency, token count, RAM HWM, and peak VRAM across 5 representative query classes vs. pre-remediation baseline.

### Phase 4 — Planner-Authored Soundness & Regression Verification Suite
- [ ] **4.1** Planner authors/curates permanent unit, property-based soundness, and adversarial regression tests covering every theorem, every counterexample, hot-swapped custom universes, format/unit algebra, ambient resources, control-flow borrow propagation, OOD rejection, and GBNF closed-loop binding.
- [ ] **4.2** Execute full STRATA-only verification matrix (Profile 0 + local neural profiles on RTX 3070 Ti) confirming zero soundness violations and zero accidental-crash passes before benchmarking baselines.

### Phase 5 — Fix Benchmark Harnesses & Eliminate Confounds
- [ ] **5.1** Fix `benchmarks/skill_docs.py` truncation & asymmetry confounds: replace silent 4.5% (`47/1,038`) truncation with honest **`RAG-SKILL.md`** (matched retriever + top-$K$ budget) and **`Full-Domain SKILL.md`** (100% of domain signatures); stop stripping `Imports:`; provide identical headless/no-`sys` sandbox environment rules to baselines.
- [ ] **5.2** Fix `benchmarks/evaluators.py`, `benchmarks/external_bfcl.py`, and `benchmarks/run_local.py`: make `audit_sdk_code` reject duplicate calls, post-teardown calls, and handle mismatches; make `evaluate_bfcl_response` enforce exact call-count/multiset matching (no ignored duplicate calls); require exact refusal category matching (`OUT_OF_UNIVERSE` for OOD/irrelevance, `UNDER_SPECIFIED`/`AMBIGUOUS_DERIVATION` for clarify — never reward crashes or `UNCLOSED_RESOURCE` as `REFUSED_OK`).
- [ ] **5.3** Restore full internal suite in `benchmarks/suites.py` (`canonical`, `unvague_game`, `control_flow`, `crypto`, `cryo_implicit`, `aetheris_implicit`, `user_etl_sqlite`, `bound_custom_algo`), remove duplicated prompts, and construct one brand-new held-out blind SDK fixture *after* STRATA is frozen.
- [ ] **5.4** Upgrade `benchmarks/visualize_results.py` to report Synthesizable Recall, Refusal Specificity, Precision, F1, Balanced Accuracy, Exact-Category Refusal Accuracy, Soundness Violation Rate, latency, tokens, and VRAM with 3-seed mean ± std, 95% Wilson CIs, and paired McNemar tests.

### Phase 6 — Honest Evaluation on \$0 Local Compute
- [ ] **6.1** Neutral External Benchmark 1 — **BFCL v3** (`simple`, `multiple`, `parallel`, `irrelevance`, `multi_turn_base`), 3 seeds, local `0.8B` / `1.5B` / `7B` comparisons.
- [ ] **6.2** Neutral External Benchmark 2 — **DS-1000** execution-verified slice (`numpy`, `pandas`, `sklearn`, `matplotlib`), graded by official DS-1000 tests + honest out-of-basis refusal accounting.
- [ ] **6.3** Neutral External Benchmark 3 — **BigCodeBench-Instruct** library slice graded by official execution tests.
- [ ] **6.4** Restored Full Internal & 3 Unseen Blind SDKs (including 1K haystack) comparing STRATA vs. fair `RAG-SKILL.md`, `Full-Domain SKILL.md`, `Pure`, and `ReAct-3T` across 3 seeds.
- [ ] **6.5** Systematic Axis-by-Axis Ablation Study (no typestate, no linear/ambient resources, no refinement algebra, no coercion graph, no $H_\varnothing$ OOD gate, no closed-loop schema grounding, reranker ON vs. OFF).

### Phase 7 — ICML Peer-Review & Artifact Readiness
- [ ] **7.1** Align `docs/STRATA_FORMAL_SPEC.md` line-for-line with the implemented typing rules, categorical universe definition, and Theorems 1–4 proofs under explicit scope assumptions.
- [ ] **7.2** Audit `README.md`, `docs/BENCHMARKS.md`, and `docs/REPRODUCIBILITY.md` for total honesty (upfront limitations, failure-case taxonomy tables, zero unverified claims) and verify clean CPU + single-GPU CI reproducibility.

---

## 5. Honest Scope & Real Limitations (Required for Peer Review)

1. **Closed-World Morphism Basis:** STRATA synthesizes compositions in the free graded monoidal category generated by the loaded Universe $\mathcal{U}$ (plus `BranchTerm`/`LoopTerm`). It cannot invent arbitrary imperative algorithms from scratch (e.g., A* pathfinding or custom dynamic programming) when no corresponding morphisms exist in $\mathcal{U}$.
2. **Soundness Modulo Axiom Fidelity:** Compositional soundness theorems guarantee carrier, layout, qualified typestate, decidable refinement, and linear/ambient resource safety *assuming each `ModuleManifest` accurately models the behavior of its underlying templates*. Bugs inside opaque external libraries or misannotated manifests remain outside static proof scope (Rice's theorem).
3. **Decidability Ceiling & Data-Dependent Shapes:** Static refinements cover only a decidable quantifier-free fragment (intervals, parity, finiteness, non-emptiness, finite enums, symbolic qualifier tags). Data-dependent runtime cardinalities (e.g., filtered rows in a `DataFrame`) remain symbolic dimensions and cannot statically prevent runtime data failures (singular matrices, corrupt external files).
4. **Neural Intent Fidelity Ceiling:** Static verification guarantees *algebraic validity* ("no ill-typed or resource-leaking composition is emitted"), not *semantic intent equivalence* ("the valid derivation matches subtle user phrasing"). Closed-loop schema grounding and $H_\varnothing$ OOD gating reduce hallucinations but remain bounded by local 0.8B–7B reasoning accuracy.
5. **Universe Authoring Cost & Annotation Granularity:** Hot-swappable organizations must author (or extract via AST / stub / OpenAPI generators) typed `ModuleManifest`s. Coarse annotations (`Any`, missing `resource_mode`, omitted `ambient_effects`) gracefully weaken static precision rather than fabricating guarantees.
6. **Stateful Prerequisite Search Complexity:** Pure lossless coercion search over $\mathcal{C}_{\mathrm{coerce}}$ is polynomial, whereas unconstrained stateful prerequisite synthesis across arbitrary morphisms is PSPACE-hard in general and requires bounded search depth (explicitly trading completeness for deterministic latency).
