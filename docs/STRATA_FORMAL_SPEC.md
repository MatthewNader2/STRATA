# STRATA Formal Specification: Graded Substructural Type System & Symmetric Monoidal Category Semantics (`0.1.0-alpha`)

> **Status:** Pre-Alpha (`0.1.0-alpha`). All mathematical constructs, judgments, and theorems below map line-for-line to the implemented synthesis kernel under [`src/`](../src/) and declarative manifests under [`modules/`](../modules/).
>
> **Core Paper Boundary (Option A vs. Option B):** STRATA's core paper specification covers **Option A** (J1 SMC planning, split-conformal/entailment refusal, honest J2 static boundary elaboration, replayable certificates with security + code-derivation + linear-resource checks, and hardened sandbox). Optional end-to-end software tool extensions (**Option B**: `contract_ir.py`, `smt_refinement.py`, `behavioral_oracle.py`, `micro_universe.py`, `effect_calculus.py`) are disabled by default (`enable_tool_extensions=False`, opt-in via `--tool-extensions` and `pip install ".[tool-extensions]"`) and recorded in every certificate's `tool_extensions_enabled` field (`[]` for core paper runs).

---

## 1. Overview & Motivation

**STRATA** (*Symbolic Topological Routing Architecture for Typed Automata*) formulates typed program synthesis as **proof search inside a Resource-Aware Symmetric Monoidal Category (SMC)** induced by hot-swappable JSON [`ModuleManifest`](../src/schema.py) packages under [`modules/*.json`](../modules/) compiled into [`modules/universe.db`](../src/universe_db.py) (SQLite schema v`8`). The synthesis kernel dispatches over declarative manifests and pluggable [`LanguageDriver`](../src/drivers/base.py) adapters rather than fixed library, domain, target-language, or model rules (checked statically by [`scripts/check_static.py`](../scripts/check_static.py)).

Every typed domain or codomain port [`SlotSpec`](../src/schema.py) declares a 5-axis specification whose semantics collapse into a 4-component formal object signature [`ObjectSignature`](../src/coercion_graph.py) $\mathcal{T} = \langle \tau, \rho, (\sigma, \mu), \varphi \rangle$, augmented at the manifest level with declarative property schemas ([`PropertyLawSpec`](../src/schema.py), [`PropertyAlgebra`](../src/type_system.py)), 4-grade effect semilattices ([`EffectGrade`](../src/schema.py)), explicit module dependencies (`depends_on`), format ontologies ([`FormatSpec`](../src/schema.py)), scalar unit algebras ([`UnitSpec`](../src/schema.py), [`UnitAlgebra`](../src/type_system.py)), and singleton ambient capabilities ([`AmbientEffectSpec`](../src/schema.py)):

$$\mathcal{T} = \langle \tau,\ \rho,\ (\sigma, \mu),\ \varphi \rangle$$

| Component | Formal Structure | Authoritative Runtime Carrier |
| :--- | :--- | :--- |
| **$\tau$** | Parametric Carrier Type over Bounded Multi-Parent DAG Poset $(\mathcal{C}, \le_{\mathcal{C}}, \top, \bot, \mathrm{Var})$ with Constructor Variance & Union Subtyping | [`SlotSpec.carrier`](../src/schema.py), [`CarrierType`](../src/type_system.py), [`CarrierLattice`](../src/type_system.py) |
| **$\rho$** | Domain-Agnostic Indexed Property Algebra (`discrete_eq`, `indexed_product`, `superset_of`, `poset_order`) paired with Explicit `property_polymorphic` Top | [`SlotSpec.properties`](../src/schema.py), [`PropertyAlgebra`](../src/type_system.py), [`unify_indexed_product`](../src/type_system.py), [`join_indexed_product`](../src/type_system.py) |
| **$(\sigma, \mu)$** | Domain-Qualified Typestate $\sigma$ over Multi-Parent DAG $(\mathcal{S}, \le_{\mathcal{S}}, \top_{\mathcal{S}})$ paired with Linear Multiplicity $\mu$ | [`SlotSpec.typestate`](../src/schema.py) / `accepted_states`, `resource_mode` |
| **$\varphi$** | Tri-Valued Decidable Numeric, Parity, Length, Enum & Qualifier Refinement Lattice `(SAT \| UNSAT \| UNDECIDED)` | [`SlotSpec.invariants`](../src/schema.py), [`RefinementAlgebra`](../src/type_system.py) |

---

## 2. The 4-Component Object Structure $\mathcal{T} = \langle \tau, \rho, (\sigma, \mu), \varphi \rangle$

### 2.1 Parametric Carrier Poset $(\mathcal{C}, \le_{\mathcal{C}}, \top, \bot)$, Variance & Format Ontology

Module manifests declare type subsumption edges in `ModuleManifest.types` (normalized strictly as a mapping, rejecting legacy lists) using `parent` or multi-inheritance `parents: [...]`. Their union across loaded modules forms a finite directed graph $G_{\mathcal{C}} = (V_{\mathcal{C}}, E_{\mathcal{C}})$ checked for acyclicity at compile time (`CarrierLattice.validate_acyclic()`), completed by universal top [`TOP_CARRIERS`](../src/type_system.py) (`("", "any", "object", "*", "top", "unknown", "generic", "⊤")`) and bottom [`BOTTOM_CARRIERS`](../src/type_system.py) (`("void", "unit", "never", "bottom", "⊥")`).

Reflexive-transitive closure induces the partial order $A \le_{\mathcal{C}} B$ on ground carriers, extended structurally to parametric type constructors [`CarrierType`](../src/type_system.py) under declarative variance `CarrierLattice.param_variance(head, idx)` (loaded from [`LanguageSpec.generic_variance_defaults`](../src/schema.py) and module manifests: `List[=T]`, `Dict[=K,=V]`, `Set[=T]` invariant; `Sequence[+T]`, `Tuple[+T...]`, `File[+M,+F]` covariant; `Callable[(-A),+R]` contravariant in parameter slots and covariant in return):

- **[Sub-Top / Bottom]**: $\forall \tau.\ \tau \le_{\mathcal{C}} \top$ and $\bot \le_{\mathcal{C}} \tau$.
- **[Sub-Var (Single-Environment Unification)]**: Type variables $\alpha$ unify across *all* domain slots of a [`MorphismSpec`](../src/schema.py) under a single shared [`UnificationEnv`](../src/type_system.py) (`lo_bounds` / `hi_bounds`), rejecting inconsistent multi-occurrence bindings and uninstantiated free codomain type variables. Lower-bound joins use poset LUB (`CarrierLattice._bind_var_lower`).
- **[Sub-Union]**: $(S_1 \mid S_2) \le_{\mathcal{C}} T \iff S_1 \le_{\mathcal{C}} T \wedge S_2 \le_{\mathcal{C}} T$, and $S \le_{\mathcal{C}} (T_1 \mid T_2) \iff S \le_{\mathcal{C}} T_1 \vee S \le_{\mathcal{C}} T_2$.
- **[Sub-Optional]**: `None <= Optional[T]`, $A \le_{\mathcal{C}} T \implies A \le_{\mathcal{C}} \texttt{Optional}[T]$, and $A \le_{\mathcal{C}} B \implies \texttt{Optional}[A] \le_{\mathcal{C}} \texttt{Optional}[B]$.
- **[Sub-Container (Variance-Respecting)]**: For head $F_1 \le_{\text{head}} F_2$ and constructor slot $i$ with declared variance $v_i = \texttt{param\_variance}(F_2, i)$:
  - `covariant` (`+`): requires $A_i \le_{\mathcal{C}} B_i$
  - `contravariant` (`-`): requires $B_i \le_{\mathcal{C}} A_i$
  - `invariant` (`=`): requires $A_i \le_{\mathcal{C}} B_i \wedge B_i \le_{\mathcal{C}} A_i$
  with safe forward erasure $F_1[A_1,\dots,A_k] \le_{\mathcal{C}} F_2$, restricted reverse erasure $F_1 \le_{\mathcal{C}} F_2[B_1,\dots,B_k]$ only when every $B_i$ is unconstrained ($\top$, type variable, or `...`), and `File[+M, +F]` trailing-format canonicalization (`CarrierLattice._canonicalize_file_args`).
- **[Sub-Tuple-Variadic]**: $(\forall i \le k.\ A_i \le_{\mathcal{C}} T) \implies \texttt{Tuple}[A_1,\dots,A_k] \le_{\mathcal{C}} \texttt{Tuple}[T, \dots]$.
- **[Sub-Callable (Contravariant / Covariant)]**: Argument lists check contravariantly ($B_i \le_{\mathcal{C}} A_i$) and return types check covariantly ($R_1 \le_{\mathcal{C}} R_2$).
- **[Format Ontology for Paths]**: Literal external paths (e.g., `"photo.jpeg"`) are typed purely from [`FormatSpec`](../src/schema.py) declarations (`canonical_format`, `extensions`, `mime_aliases`, `media_carrier`) via `CarrierLattice.resolve_path_formats` and `path_satisfies_file_carrier` against `File[+M, +F]`.

### 2.2 Domain-Agnostic Indexed Property Algebra $\rho$ (`PropertyAlgebra`)

$$\rho = \langle M : \text{Key} \rightharpoonup \text{Val},\ \mathcal{S}_{\text{prop}},\ p_{\text{poly}} \rangle$$

where $M$ maps arbitrary manifest-declared property keys (e.g., array `rank`/`shape`/`dtype`, Rust `mutability`/`traits`/`alignment`, HTML `attributes`/`role`, or tabular `columns`) to structured values, governed by the algebraic law declaration $\mathcal{S}_{\text{prop}}$ (`ModuleManifest.property_schema`, compiled into `PropertyAlgebra`), and $p_{\text{poly}} \in \mathbb{B}$ (`property_polymorphic`) explicitly denotes $\top_{\text{prop}}$.

Every property key $k$ unifies and joins according to its declared [`PropertyLawSpec`](../src/schema.py) law (defaulting to `discrete_eq` when undeclared):
1. **`discrete_eq`:** Strict equality on concrete values (`rank`, `dtype`, `mutability`); if a consumer requires a property key $k$ with $\neg p_{\text{poly},2}$, a producer lacking $k$ is **rejected** in strict mode unless $p_{\text{poly},2} = \text{True}$.
2. **`indexed_product`:** Positional tuple/shape vector unification [`unify_indexed_product`](../src/type_system.py) ($\neg p_{\text{poly},2}$) enforcing $|v_1| = |v_2|$ under a single-valued symbolic substitution environment (`["N", "N"]` matches `[4, 4]` and rejects `[3, 4]`), with component-wise wildcard join [`join_indexed_product`](../src/type_system.py).
3. **`superset_of`:** Set/collection containment ($v_1 \supseteq v_2$, e.g., Rust `traits`, HTML `attributes`, DataFrame `columns`), joined by intersection ($v_1 \cap v_2$). Also supports declarative slot mutations via `SlotSpec.mutates_property` without encoding field names in `src/`.
4. **`poset_order`:** Scalar inequality order (`ge` $\ge$ or `le` $\le$, e.g., byte `alignment`, precision bounds), joined by conservative bound (`min` or `max`).

### 2.3 Domain-Qualified Typestate, Linear Multiplicity & Ambient Capabilities $(\sigma, \mu, \mathcal{A})$

Typestates are namespaced per module (`module::state`, normalized by [`normalize_typestate`](../src/schema.py) with universal top `"any"`) in an acyclic multi-parent DAG $(\mathcal{S}, \le_{\mathcal{S}}, \top_{\mathcal{S}})$. A consumer port accepting state $\sigma_2$ and optional disjunctive `accepted_states` $A_{\text{acc}}$ is satisfied iff:

$$\sigma_1 \le_{\mathcal{S}} \sigma_2 \ \vee\ \exists s \in A_{\text{acc}}.\ \sigma_1 \le_{\mathcal{S}} s$$

Every port carries linear multiplicity $\mu \in \{\texttt{value}, \texttt{borrow}, \texttt{acquire}, \texttt{release}\}$:
- `value`: unrestricted value (weakening and contraction admissible).
- `borrow`: shared non-consuming borrow; records owner provenance in the `BorrowDAG` $\mathcal{B}$.
- `acquire` ($+\text{Lin}$): introduces a fresh live linear handle token into $\Delta$.
- `release` ($-\text{Lin}$): requires $v \in \Delta$ (rejecting unacquired or double-close releases) and moves $v$ monotonically into $\mathcal{R}$, transitively invalidating dependent borrows in $\mathcal{B}$.

Pure effectful sinks (e.g., `df.to_csv`, `plt.close`, hardware teardown calls) declare the **monoidal unit codomain `1`** (`codomain: {}`) rather than dummy return ports. Singleton global runtime resources (e.g., `pygame::runtime`, `cv2::gui_window`) are tracked separately via [`AmbientEffectSpec`](../src/schema.py) (`token`, `action` $\in \{\texttt{acquire}, \texttt{require}, \texttt{release}\}$), forming an ambient capability set $\mathcal{A}$ checked for leak freedom ($\mathcal{A}_{\text{exit}} = \emptyset$) and branch/loop invariance.

### 2.4 Tri-Valued Decidable `RefinementAlgebra` $\varphi$ & `UnitAlgebra`

Each slot's `invariants` compile into [`RefinementAlgebra`](../src/type_system.py) with bounds `(lo, lo_strict, hi, hi_strict)`, boolean/structural flags `(nonzero, non_empty, finite)`, arithmetic predicates `(parity, divisible_by)`, inequalities `ne_vals`, length bounds `(len_min, len_max)`, finite enumerations `enum_values` (via `eval` / set constraints), `dtype`, and residual symbolic qualifier/unknown predicates `predicates`.

- **Compile-Time $\bot$ Detection:** Contradictory specifications (e.g., `min=10, max=5`, `even` + `odd`, empty intersection of bounds) set `unsatisfiable = True` (`unsat_reason`) and are rejected during manifest auditing and compilation.
- **Tri-Valued Semantics (`SAT | UNSAT | UNDECIDED`):** Both `entails_status` and `evaluate_literal` return [`REFINEMENT_SAT`](../src/type_system.py), [`REFINEMENT_UNSAT`](../src/type_system.py), or [`REFINEMENT_UNDECIDED`](../src/type_system.py). Unknown unparsed predicates enter `unknown_predicates` and return `UNDECIDED` rather than silently succeeding as `SAT`.
- **Scalar Unit Algebra:** [`UnitAlgebra`](../src/type_system.py) parses quantity strings (`parse_quantity`, e.g., `"15 mK"` or `"500 ms"`) against declared [`UnitSpec`](../src/schema.py) dimensions (`base_unit`, `scale`, `offset`, `aliases`) and converts values (`convert`, `coerce_value`) before refinement checking.

---

## 3. Symmetric Monoidal Category, Coercion Coherence & Closed-Loop Grounding

### 3.1 Objects and Morphisms

Loaded [`ModuleManifest`](../src/schema.py) modules induce a Resource-Aware Symmetric Monoidal Category $\mathcal{C}$:
- **Objects:** Tensor products of [`ObjectSignature`](../src/coercion_graph.py) with monoidal unit $I = \mathbf{1}$ (empty codomain `{}` or `void`).
- **Morphisms & 4-Grade Effect Semilattice:** Every [`MorphismSpec`](../src/schema.py) $f$ denotes a resource-, effect-, and ambient-graded morphism:
  $$f : \bigotimes_{i=1}^{n} \mathcal{T}^{\text{in}}_i \multimap^{\varepsilon,\ \mathcal{A}}_{m} \bigotimes_{j=1}^{k} \mathcal{T}^{\text{out}}_j$$
  parameterized by `mutation_type` $m$, `effects` $\varepsilon$ mapped through the monotonic 4-grade join-semilattice [`EffectGrade`](../src/schema.py) ($\texttt{PURE} < \texttt{ALLOC} < \texttt{MUTATING} < \texttt{EXTERNAL\_IO}$, extensible via manifest `effect_grades`), `ambient_effects`, `polymorphic_propagation`, explicit `depends_on` dependency closure, and optional `coercion_spec` ([`CoercionSpec`](../src/schema.py)).

### 3.2 Strict Coercion Subcategory $\mathcal{C}_{\text{coerce}}$ (`CoercionSubcategory`)

[`is_coercion_morphism`](../src/schema.py) and [`CoercionSubcategory.build`](../src/coercion_graph.py) restrict silent representation coercions to `EffectGrade.PURE`, non-destructive, single-required-domain-input, zero-external-asset, linear-neutral (`value`/`borrow`) morphisms bearing an explicit [`CoercionSpec`](../src/schema.py) (`is_coercion = True`) that strictly changes at least one observable signature axis. Meanwhile [`PrerequisiteGraph.build`](../src/coercion_graph.py) admits only `EffectGrade <= ALLOC` allocators/setups (`PURE` or `ALLOC`, excluding `MUTATING` and `EXTERNAL_IO`). Coercion search (`CoercionSubcategory.find_coercions`, bounded by `max_coercion_hops = 3`) enforces Two-Tier Coherence ordered lexicographically by `(is_tier2, total_cost, hop_count)`:
- **Tier 1 (Lossless):** $\neg\texttt{lossy} \wedge \neg\texttt{requires\_intent}$, admissible whenever alignment requires zero information loss.
- **Tier 2 (Lossy / Intent-Bearing):** $\texttt{lossy} \vee \texttt{requires\_intent} \vee \text{order-lossy}(\rho_{\text{in}}, \rho_{\text{out}})$, admitted iff `allow_lossy` holds and the target slot explicitly constrains at least one changed axis.

Bounded stateful setup insertion (`PrerequisiteGraph`, `max_prerequisite_hops = 2`) is strictly **opt-in** at the manifest/kernel boundary (`settings.enable_prerequisite_planning = True` over $\mathcal{C}_{\text{prereq}}$) and confined exclusively to the **Safe Prerequisite Subcategory $\mathcal{C}_{\text{prereq}}$** to separate non-destructive lifecycle/setup preparations from arbitrary data-destroying reductions:
- A 1-input non-coercion morphism $f$ belongs to $\mathcal{C}_{\text{prereq}}$ iff it is explicitly tagged `prerequisite_safe = True`, carries a linear resource transition (`acquire`/`borrow` on domain or codomain), OR advances a concrete declared typestate ($\sigma_1 \to \sigma_2$ with $\sigma_1, \sigma_2 \notin \top, \sigma_1 \ne \sigma_2$), and never crosses carriers into an unconstrained (`any`) sink without explicit `prerequisite_safe = True`.
- `PrerequisiteGraph.find_prerequisites`, `find_unit_prerequisites`, and `find_unit_prerequisite_chain` enforce **strict unique minimal-cost tie refusal**: whenever two or more distinct chains share the minimum `(total_cost, hop_count)` tier, the planner returns empty (`[]` / `None`) rather than guessing alphabetically between sibling constructors or transforms. Single-module protocol coherence permits edges within `M` whose input or output slot carries a dependency module's carrier/typestate (e.g., `ThermalCulture` $\to$ `pandas::DataFrame`) without allowing cross-module hops outside `M`.
- **Counterexample-Guided Protocol Path Completion (CEG-PPC):** When an SLM plan omits a parametric FSM transition along a unique shortest `PrerequisitePath` (`UNCOMPOSABLE_TYPES` / `UNDER_SPECIFIED`), `CategoricalPlanner` exposes `ProtocolBridgeGap` counterexamples (while preserving functorial `connects_explicit` connectivity across coerced/bridged inputs) and [`StrataPipeline._attempt_ceg_ppc`](../src/strata_pipeline.py) splices at most 1 unique bridge pass, invokes `SchemaGroundedBinder` strictly for verbatim prompt grounding while enforcing global cross-term prompt-literal multiset conservation ($\text{bound\_count}(v) \le \text{prompt\_count}(v)$, refusing `UNDER_SPECIFIED` if an entity literal is already claimed by another step or absent from the prompt), and preserves Theorems 1–4 monotonically. Borderline derivations inside the calibrated conformal uncertainty band undergo step-count-agnostic full-chain compositional entailment checks (`_verify_semantic_entailment`) with zero English surface-contrast heuristics.

#### 3.2.1 Groupoid Core $\mathrm{Iso}(\mathcal{C})$ (`CoercionSubcategory.cancel_round_trip`)

Inside $\mathcal{C}_{\text{coerce}}$, edges flagged with `CoercionSpec.is_isomorphism = True` and `inverse_morphism_id` (validated strictly as Tier-1 lossless, single-input, linear-neutral morphisms with inverse witness) generate the maximal Groupoid Core $\mathrm{Iso}(\mathcal{C}) \subseteq \mathcal{C}_{\text{coerce}}$. Before emitting or chaining conversions, [`CoercionSubcategory._compute_groupoid_core`](../src/coercion_graph.py), [`CoercionSubcategory.cancel_round_trip`](../src/coercion_graph.py), and [`CategoricalPlanner._build_iso_origin_map`](../src/categorical_planner.py) algebraically simplify inverse round-trips ($f^{-1} \circ f \simeq \mathrm{id}_A$ and $f \circ f^{-1} \simeq \mathrm{id}_B$), recovering the pre-coercion handle directly without redundant representation hops.

### 3.3 Calibrated $H_\varnothing$ Retrieval, Evidence-Span GBNF Frontend & Feasibility Separation

1. **Universe Self-Calibrated Conformal Retrieval + $H_\varnothing$ OOD Gate ([`MorphismRetriever`](../src/morphism_retriever.py)):** Combines dense cosine similarity and BM25 lexical scores via Reciprocal Rank Fusion (`retrieval_bm25_weight = 0.25`, `retrieval_rrf_k = 60`), followed by optional batched FP16 cross-encoder reranking. For universes with $\ge 5$ non-core morphisms, `MorphismRetriever.auto_calibrate_conformal` self-calibrates dense and reranker $H_\varnothing$ thresholds from neutral subgoal queries over the loaded universe's own positive vs. cross-module negative pairs via split-conformal quantiles at target false-rejection level `conformal_alpha = 0.05` (with zero benchmark data leakage, falling back to `ood_dense_threshold = 0.38` / `ood_rerank_threshold = 0.55` on tiny `< 5`-op universes).
2. **Closed-Loop Verbatim Evidence-Span GBNF Frontend ([`IntentDecomposer`](../src/frontends/neural_frontend.py) + [`SchemaGroundedBinder`](../src/frontends/neural_frontend.py)):** Stage 1 decomposes NL requests into an abstract [`ProgramTerm`](../src/intent_ir.py) skeleton supporting explicit SSA variable aliasing (`kind="bind"`) and sound SSA common subexpression elimination; Stage 2 retrieves candidate [`MorphismSpec`](../src/schema.py) domain schemas first and binds literal/enum/identifier/asset arguments via a cached GBNF JSON grammar requiring either `null` abstention or a `{"value": v, "span": s}` evidence pair, verified **language-agnostically** without English heuristics (`_is_span_in_prompt(s, raw_prompt)` verbatim substring check, Theorem-3 verbatim `external_asset` verification, syntactic identifier rules, `UnitAlgebra`, `TemporalAlgebra`, `CarrierLattice`, and `RefinementAlgebra`), tracking provenance (`prompt` vs. `estimated` vs. `missing`) on every [`TermArg`](../src/intent_ir.py).
3. **Hard Feasibility vs. Calibrated Posterior Scoring ([`CategoricalPlanner`](../src/categorical_planner.py)):** Algebraic checks (carriers, strict layouts, qualified typestates, tri-valued refinements, linear handles, ambient capabilities, asset honesty) strictly filter infeasible candidates ($P = 0$). Surviving valid derivations solve $O(S^3)$ Hungarian bipartite slot assignment and are ranked by unified energy $E(d)$ (semantic NLL plus MDL coercion depth prior `mdl_coercion_weight = 0.25` and relevant-context penalty `lambda_ctx = 2.0`), calibrated against an explicit $H_\varnothing$ mass using `ambiguity_temperature = 0.1`, `ambiguity_entropy_threshold = 0.85`, and `ambiguity_margin_threshold = 0.15`.

### 3.4 LNL-Inspired Two-Layer Realization ($\mathcal{N} \to \mathcal{L} \to \mathcal{N}$)

End-to-end orchestration in [`StrataPipeline`](../src/strata_pipeline.py) separates unrestricted surface intent realization from resource-linear categorical planning, inspired by Benton's Linear/Non-Linear (LNL) architecture:

$$\text{Surface } \Sigma^* \xrightarrow{\ R_\theta\ (\text{GBNF + Evidence-Span Grounding})\ } \text{ProgramTerm} \xrightarrow{\ \mathcal{L}\ (\text{Graded SMC Planner})\ } \text{Derivation} \xrightarrow{\ G\ (\text{LanguageSpec Lowering})\ } \text{Code}$$

- **Provenance-Verified Neural Front-End Realizer $R_\theta$:** [`compile_prompt_to_term`](../src/frontends/__init__.py) ([`IntentDecomposer`](../src/frontends/neural_frontend.py), [`parse_formal_term`](../src/frontends/formal_parser.py)) together with [`MorphismRetriever`](../src/morphism_retriever.py) and [`SchemaGroundedBinder`](../src/frontends/neural_frontend.py) compile surface natural language or formal pipelines plus open-context bindings $\Gamma_0$ into a validated [`ProgramTerm`](../src/intent_ir.py) DAG whose handles enter $\mathcal{L}$ under substructural discipline.
- **Deterministic Symbolic Lowering $G$:** [`lower_and_emit`](../src/derivation_lowerer.py) driven by [`LexicalLanguageBackend`](../src/language_backend.py) / [`PythonASTBackend`](../src/language_backend.py) projects verified linear derivations into executable surface syntax (`format_function_header`, `format_return_statement`, `render_fmap_assignment`) and execution artifacts (`PipelineRunResult`). Pure `value`-mode objects (`resource_mode == "value"`) permit contraction across multiple consumers and container `fmap` lifting without violating linear resource safety on `acquire`/`release` handles.

---

## 4. Typing Judgments & Substructural Inference Rules

Planning constructs derivations in context $\Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A} \vdash \vec{n} \dashv \Gamma'; \Delta'; \mathcal{R}'; \mathcal{B}'; \mathcal{A}'$, where $\Gamma : \text{Var} \to \mathcal{T}$ maps variables to signatures, $\Delta$ tracks active linear handles (`acquire` minus `release`), $\mathcal{R}$ is the monotonic tombstone set of released handles, $\mathcal{B}$ maps borrowed/derived handles to transitive owning linear handles (`borrow_owners`), and $\mathcal{A}$ tracks live singleton ambient capabilities.

### [T-Var / T-Sub] Liveness, Owner Check & Unification
$$\frac{\Gamma(x) = \mathcal{T}_1 \quad x \notin \mathcal{R} \quad \mathcal{B}(x) \cap \mathcal{R} = \emptyset \quad \text{signatures\_unify}(\mathcal{T}_1, \mathcal{T}_2, \theta)}{\Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A} \vdash x : \mathcal{T}_2 \dashv \Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A}}$$

### [T-Coerce] Multi-Hop Coercion Insertion
$$\frac{\Gamma(x) = \mathcal{T}_{\text{src}} \quad x \notin \mathcal{R} \quad \mathcal{B}(x) \cap \mathcal{R} = \emptyset \quad p = [e_1; \dots; e_k] \in \mathcal{C}_{\text{coerce}}(\mathcal{T}_{\text{src}}, \mathcal{T}_{\text{dst}}) \quad \mathcal{T}' = \text{apply}^*_p(\mathcal{T}_{\text{src}})}{\Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A} \vdash p(x) : \mathcal{T}' \dashv \Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A}}$$

### [T-Call] Multi-Output Application, Linear Handles & Ambient Capabilities
For [`MorphismSpec`](../src/schema.py) $f$ with domain slots wired via shared [`UnificationEnv`](../src/type_system.py) $\theta$, literal/enum slots unit-coerced and validated by `RefinementAlgebra.evaluate_literal`, external asset slots verified as `provenance == "prompt"`, linear release set $\Delta_{\text{rel}} \subseteq \Delta$, linear acquire set $\Delta_{\text{acq}}$, borrow ownership edges $\mathcal{B}_{\text{new}}$, and ambient acquire/require/release actions ($\mathcal{A}_{\text{req}} \subseteq \mathcal{A}$ and $\mathcal{A}_{\text{rel}} \subseteq \mathcal{A}$):

$$\frac{\begin{array}{c}
\forall i.\ \Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A} \vdash \text{wire}(p_i) : \mathcal{T}^{\text{in}}_i \quad
\forall k.\ \varphi_k(\text{lit}_k) = \texttt{SAT} \quad
\mathcal{T}'_j = \text{prop}_f(\theta, \mathcal{T}_{\text{src}}, \mathcal{T}^{\text{out}}_j) \\
\Delta_{\text{rel}} \subseteq \Delta \quad
\mathcal{A}_{\text{req}} \cup \mathcal{A}_{\text{rel}} \subseteq \mathcal{A} \quad
\Delta' = (\Delta \setminus \Delta_{\text{rel}}) \cup \Delta_{\text{acq}} \quad
\mathcal{A}' = (\mathcal{A} \setminus \mathcal{A}_{\text{rel}}) \cup \mathcal{A}_{\text{acq}}
\end{array}}{\Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A} \vdash \vec{y} = f(\dots) \dashv \Gamma[\vec{y} \mapsto \mathcal{T}'];\ \Delta';\ \mathcal{R} \cup \Delta_{\text{rel}};\ \mathcal{B} \cup \mathcal{B}_{\text{new}};\ \mathcal{A}'}$$

Free codomain type variables not determined by $\theta$ fail static unification. For `mutation_type == "in_place"`, matching wired aliases update directly in $\Gamma$.

### [T-Branch] Balanced Linear Choice, Ambient Equality & Lattice Join
For `BranchTerm(cond, body, else_body)`:
- **Two-Branch:** Both arms evaluate from $(\Gamma, \Delta, \mathcal{R}, \mathcal{B}, \mathcal{A})$ with `require_all_closed = False`. Soundness requires $\Delta_{\text{then}} = \Delta_{\text{else}}$ and $\mathcal{A}_{\text{then}} = \mathcal{A}_{\text{else}}$ (`UNBALANCED_BRANCH_RESOURCES`). Exit state becomes $\Delta' = \Delta_{\text{then}}$, $\mathcal{A}' = \mathcal{A}_{\text{then}}$, $\mathcal{R}' = \mathcal{R}_{\text{then}} \cup \mathcal{R}_{\text{else}}$, $\mathcal{B}' = \mathcal{B}_{\text{then}} \cup \mathcal{B}_{\text{else}}$, and output types join via [`join_object_signatures`](../src/coercion_graph.py).
- **One-Sided (`else_body = []`):** Requires $\Delta_{\text{then}} = \Delta$, $\mathcal{A}_{\text{then}} = \mathcal{A}$, and $\mathcal{R}_{\text{then}} = \mathcal{R}$, widening unaligned branches via `Optional[T]`.

### [T-Loop] Resource-Neutral Iteration
For `LoopTerm(cond, iter, body)`:
- Body evaluates under $(\Gamma[x \mapsto \mathcal{T}_x], \Delta, \mathcal{R}, \mathcal{B}, \mathcal{A})$ with `require_all_closed = False`.
- Requires **Resource & Ambient Neutrality**: $\Delta_{\text{body}} = \Delta$, $\mathcal{A}_{\text{body}} = \mathcal{A}$, and $(\mathcal{R}_{\text{body}} \setminus \mathcal{R}) \cap \Delta = \emptyset$, rejecting loop leaks or outer handle double-releases with `UNBALANCED_LOOP_RESOURCES`.

### [T-FMap] Unary Covariant Container Endofunctor Lifting
For a unary pure/value morphism $g : A \multimap B$ (`_is_functor_liftable_morphism`: `resource_mode == "value"`, immutable `mutation_type`, zero linear/ambient effects) applied to an upstream value container $x : F[A]$ (`unwrap_unary_functor_carrier`) whose active [`LanguageSpec.functor_map_templates`](../src/schema.py) declares a lowering template for $F$:

$$\frac{\Gamma(x) = F[A] \quad \texttt{resource\_mode}(x) = \texttt{value} \quad g : A \to B \in \text{PureValue} \quad F \in \text{dom}(\texttt{functor\_map\_templates})}{\Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A} \vdash \texttt{fmap}(g)(x) : F[B] \dashv \Gamma; \Delta; \mathcal{R}; \mathcal{B}; \mathcal{A}}$$

Implemented via [`CategoricalPlanner._try_functor_lifting`](../src/categorical_planner.py) and lowered via [`LexicalLanguageBackend.render_fmap_assignment`](../src/language_backend.py).

### [T-OpenCtx / T-Lam] Open-Context $\Gamma_0$ Seeding & Closed Monoidal `LambdaTerm`
For a [`ProgramTerm`](../src/intent_ir.py) declaring open pre-bound context bindings `initial_context` ($\Gamma_0$) or closed monoidal curried parameters (`function_name`, `function_params` $\vec{p}$, `function_defaults` $\vec{v}_0$):

$$\frac{\Gamma_0 = \text{initial\_context} \cup [p_i \mapsto \tau_i]_{p_i \in \text{function\_params}} \quad \Gamma_0; \emptyset; \emptyset; \emptyset; \emptyset \vdash \vec{n} : \tau_{\text{ret}} \dashv \Gamma'; \Delta'; \mathcal{R}'; \mathcal{B}'; \mathcal{A}'}{\emptyset; \emptyset; \emptyset; \emptyset; \emptyset \vdash \lambda(\vec{p} = \vec{v}_0).\ \vec{n} : \left(\bigotimes_i \tau_i\right) \multimap \tau_{\text{ret}}}$$

[`CategoricalPlanner.derive`](../src/categorical_planner.py) seeds `_plan_block` with `initial_env` derived from $\Gamma_0$, `function_params`, and inferred `function_defaults` carriers, `_wire_domain_inputs` permits wiring pre-bound context variables into scalar/identifier/enum slots, and [`lower_and_emit`](../src/derivation_lowerer.py) emits `format_function_header` + indented body + `format_return_statement` when `function_name` is specified.

---

## 5. Soundness Theorems, Proof Sketches & Scope Assumptions

### Theorem 1 (Type, Layout, Variance & Refinement Preservation)
*If `CategoricalPlanner.derive` returns `ok = True` and `derivation_lowerer.lower_and_emit` succeeds cleanly, then under manifest fidelity every domain slot's carrier $\tau$ (including constructor variance and multi-slot shared type variables), strict layout $\rho$, qualified typestate $\sigma$, and decidable refinement invariants $\varphi$ are satisfied, and every constant literal satisfies $\varphi(\text{lit}) = \texttt{SAT}$.*

**Proof Sketch**: By structural induction over derivations generated in [`CategoricalPlanner._plan_block`](../src/categorical_planner.py) and `_wire_domain_inputs`. Multi-slot calls thread a single shared [`UnificationEnv`](../src/type_system.py) across `signatures_unify`, forcing consistent instantiations and rejecting free codomain variables. `PropertyAlgebra` rejects missing required properties on producers when a concrete law is demanded unless `property_polymorphic=True`. `RefinementAlgebra.entails_status` and `evaluate_literal` operate tri-valuably (`SAT | UNSAT | UNDECIDED`) with compile-time $\bot$ rejection. Control-flow branches join via `join_object_signatures`, preserving sound upper bounds in $\Gamma'$. $\square$

### Theorem 2 (Substructural Linear, Borrow-Lifetime & Ambient Safety)
*For any top-level derivation accepted for deliverable $d$, every linear handle in $\Delta$ is either returned as $d$ or released at most and at least once on every path, every ambient capability token in $\mathcal{A}$ is released cleanly ($\mathcal{A}_{\text{exit}} = \emptyset$), and no released handle or borrow whose transitive owner is in $\mathcal{R}$ is dereferenced.*

**Proof Sketch**: `_check_var_live` checks both $x \notin \mathcal{R}$ and $\forall o \in \mathcal{B}(x).\ o \notin \mathcal{R}$ prior to every slot wire and control-flow header. `[T-Call]` enforces $v \in \Delta$ prior to `release(v)`, preventing unacquired or duplicate releases, while updating $\mathcal{B}$ for `borrow` outputs and enforcing $\mathcal{A}_{\text{req}} \cup \mathcal{A}_{\text{rel}} \subseteq \mathcal{A}$ on ambient capabilities. `[T-Branch]` and `[T-Loop]` propagate `exit_released_resources`, `exit_borrow_owners`, and `exit_ambient_tokens` out of blocks and assert equality/neutrality. At top-level exit (`require_all_closed = True`), planning asserts $\Delta_{\text{exit}} \subseteq \{d\}$ and $\mathcal{A}_{\text{exit}} = \emptyset$. $\square$

### Theorem 3 (Refinement & External Asset Honesty)
*No accepted derivation fabricates an external filesystem/network asset (`value_class = "external_asset"`) via `declared_default` or LLM estimation, and no literal violating a decidable refinement passes `lower_and_emit`.*

**Proof Sketch**: [`TermArg._validate_asset_honesty`](../src/intent_ir.py) rejects `value_class == "external_asset"` paired with estimated provenance; `CategoricalPlanner` (`_check_external_assets`) rejects missing/unprompted assets prior to lowering; and `derivation_lowerer.lower_and_emit` verifies literal bounds via `RefinementAlgebra` and [`UnitAlgebra`](../src/type_system.py). $\square$

### Theorem 4 (Coercion & Safe-Prerequisite Coherence)
*Every auto-inserted bridge edge $e$ lies strictly in $\mathcal{C}_{\text{coerce}}$ (`is_coercion = True`, pure/immutable, non-destructive, single domain input, linear-neutral), Tier-2 lossy coercions are never inserted unless an explicit downstream axis constraint triggers them, and every auto-inserted setup prerequisite $p \in \mathcal{C}_{\text{prereq}}$ is either explicitly marked `prerequisite_safe = True` or carries a linear resource transition with strict unique minimal-cost tie refusal.*

**Proof Sketch**: Guaranteed directly by `is_coercion_morphism`, `CoercionSubcategory.build`, lexicographic shortest-path filtering `(is_tier2, total_cost, hop_count)` inside `CoercionSubcategory.find_coercions`, and the `PrerequisiteGraph.build` / `find_prerequisites` tie-refusal invariants. $\square$

### Theorem 5 (Two-Tier Gradual Boundary Soundness: `CERTIFIED_SMC` vs. `BOUNDARY_VERIFIED`)
*Every accepted `StrataPipeline` derivation carries an explicit certificate tier (`PipelineRunResult.certificate_tier` $\in \{\texttt{CERTIFIED\_SMC}, \texttt{BOUNDARY\_VERIFIED}, \texttt{REFUSED}\}$):*
1. *If `certificate_tier == "CERTIFIED_SMC"` ($\vdash_{\text{J1}}$), Theorems 1–4 hold unconditionally over every statement in the emitted program.*
2. *If `certificate_tier == "BOUNDARY_VERIFIED"` ($\vdash_{\text{J2}}$, dispatched through the loaded [`LanguageDriver`](../src/drivers/base.py) — e.g., [`PythonLanguageDriver`](../src/drivers/python_driver.py) wrapping [`BidirectionalElaborator`](../src/bidirectional_elaborator.py), or [`ExternalCommandDriver`](../src/drivers/external_driver.py) for non-Python manifests), every imported module, universe API call, receiver carrier and explicit typestate transition, literal enum/unit/refinement bound, pre-bound variable read-before-write hygiene (`INPUT_VAR_CLOBBERED`), and function return arity/carrier contract holds modulo dynamic internal host expressions (`is_dynamic = True`), enforced via retriever-assisted Counterexample-Guided Inductive Synthesis (CEGIS).*

### Theorem 6 (Finite-Sample Split-Conformal $H_\varnothing$ Coverage)
*Given $n$ exchangeable positive calibration scores $\{s^+_i\}_{i=1}^n$ drawn from loaded universe signatures in `MorphismRetriever.auto_calibrate_conformal` and significance level $\alpha \in (0, 0.5)$, the positive split-conformal quantile $\hat{\tau}^+_\alpha = 1 - \text{Quantile}_{\lceil(n+1)(1-\alpha)\rceil/n}(\{1 - s^+_i\})$ satisfies $\mathbb{P}(S_{\text{new}} \ge \hat{\tau}^+_\alpha) \ge 1 - \alpha$ for exchangeable in-universe queries, and taking $\hat{\tau}_\alpha \le \hat{\tau}^+_\alpha$ (midpoint with cross-module negative quantile $\hat{\tau}^-_\alpha$ when $\hat{\tau}^-_\alpha \le \hat{\tau}^+_\alpha$) preserves the finite-sample recall bound while rejecting out-of-universe inputs.*

### 5.1 Explicit Scope Assumptions & Formal Limitations

Soundness clarity requires stating the exact boundaries outside Theorems 1–6:
1. **Closed-World Morphism Basis (Tier 1) vs. Algorithmic Glue (Tier 2):** Judgment 1 (`CERTIFIED_SMC`) composes morphisms strictly from the free graded monoidal category of loaded manifests + algebraic schemes. Arbitrary open-world algorithms (`DS-1000`, `BigCodeBench`, explicit `def f(...)` requests) escalate to Judgment 2 (`BOUNDARY_VERIFIED`), which certifies API-boundary and resource contracts without claiming full loop-invariant verification over arbitrary Python expressions.
2. **Soundness Modulo Axiom Fidelity:** Proofs hold relative to loaded [`ModuleManifest`](../src/schema.py) specifications. Inaccurate manifest annotations (e.g., misclassifying an `external_asset` slot as `"literal"` or omitting an `ambient_effects` entry) propagate linearly to planning behavior.
3. **Decidability Ceiling & Data-Dependent Shapes:** Static refinements cover a decidable quantifier-free fragment (bounds, parity, divisibility, non-empty, finite enums, symbolic qualifier tags). Data-dependent runtime cardinalities (e.g., filtered rows) remain symbolic dimensions and cannot statically prevent runtime data exceptions.
4. **Neural Intent Fidelity Ceiling:** Static soundness proves *algebraic validity*, not semantic intent equivalence under ambiguous phrasing or small-model misextraction (0.8B vs. 7B intent classification limits).
5. **Universe Authoring Cost & Annotation Granularity:** Organizations supplying hot-swappable SDKs must author accurate manifests; coarse `Any` annotations reduce static precision without compromising runtime honesty.
6. **Stateful Prerequisite Search Complexity:** Lossless coercion search over $\mathcal{C}_{\text{coerce}}$ is polynomial, whereas unconstrained stateful prerequisite synthesis across general morphisms is PSPACE-hard and remains bounded to $\mathcal{C}_{\text{prereq}}$ (`max_prerequisite_hops = 2`) with unique minimal-cost tie refusal.

---

## 6. Specification-to-Implementation Mapping

| Formal Construct | Authoritative Implementation Module & Symbol |
| :--- | :--- |
| Manifest, Slot, Property Law, Effect Semilattice, Format, Unit, Ambient, Language & Coercion Schemas | [src/schema.py](../src/schema.py): `ModuleManifest` (`depends_on`, `property_schema`, `effect_grades`), `MorphismSpec`, `SlotSpec` (`properties`, `property_polymorphic`, `isotropic_arity`, `mutates_property`, `hole_spec`, `record_fields`), `PropertyLawSpec`, `EffectGrade`, `FormatSpec`, `UnitSpec`, `AmbientEffectSpec`, `LanguageSpec`, `CoercionSpec` |
| Carrier Poset $\mathcal{C}$, Variance, Union, Property Algebra $\rho$, Refinement $\varphi$ & Units | [src/type_system.py](../src/type_system.py): `CarrierType`, `CarrierLattice`, `UnificationEnv`, `PropertyAlgebra`, `RefinementAlgebra`, `UnitAlgebra`, `unify_indexed_product`, `join_indexed_product`, `unwrap_unary_functor_carrier` |
| 4-Component Subsumption, Join, $\mathcal{C}_{\text{coerce}}$ & Groupoid Core $\mathrm{Iso}(\mathcal{C})$ | [src/coercion_graph.py](../src/coercion_graph.py): `ObjectSignature`, `signatures_unify`, `join_object_signatures`, `propagate_polymorphic_signature`, `CoercionSubcategory` (`is_isomorphism`, `inverse_of`, `cancel_round_trip`), `PrerequisiteGraph` |
| Surface Intent AST (`BranchTerm`, `LoopTerm`, `ApplyTerm`, Open Context $\Gamma_0$, `LambdaTerm`) | [src/intent_ir.py](../src/intent_ir.py): `IntentTerm`, `ProgramTerm` (`initial_context`, `function_name`, `function_params`, `function_defaults`), `TermArg`; [src/frontends/formal_parser.py](../src/frontends/formal_parser.py): `parse_formal_term` |
| Two-Stage Closed-Loop GBNF Neural Frontend ($F$ Surface $\to$ IR) | [src/frontends/neural_frontend.py](../src/frontends/neural_frontend.py): `IntentDecomposer`, `SchemaGroundedBinder`, `compile_neural_program_term`, `bind_program_to_schemas` |
| Calibrated Hybrid Retrieval & $H_\varnothing$ OOD Gate | [src/morphism_retriever.py](../src/morphism_retriever.py): `MorphismRetriever`, `build_morphism_document` |
| Substructural Linear Planner, Groupoid Simplification & `fmap` Lifting ($\mathcal{L}$) | [src/categorical_planner.py](../src/categorical_planner.py): `CategoricalPlanner`, `DerivationResult`, `DerivationStep` (`fmap_container`, `fmap_slot`), `CandidateDerivation` |
| Language-Driven Lowering & Adjunction Right Adjoint $G$ (`DerivationLowerer`) | [src/derivation_lowerer.py](../src/derivation_lowerer.py): `lower_and_emit`, `LoweredStep`, `LowerEmitResult`; [src/language_backend.py](../src/language_backend.py): `PythonASTBackend`, `LexicalLanguageBackend` (`render_fmap_assignment`, `format_function_header`, `format_return_statement`) |
| Pluggable Target-Language Drivers & Isolation Adapters | [src/drivers/](../src/drivers/): `LanguageDriver`, `ElaborationOutcome`, `get_language_driver`, `PythonLanguageDriver`, `ExternalCommandDriver`, `GenericSignatureIndex`; [src/core_calculus.py](../src/core_calculus.py) (`validate_core_expr`), [src/hole_synthesizer.py](../src/hole_synthesizer.py) (`synthesize_typed_hole`) |
| Compiled SQLite v`8` Universe & LNL End-to-End Pipeline ($F \dashv G$) | [src/universe_db.py](../src/universe_db.py): `CompiledUniverse`, `ensure_universe_compiled`, `load_compiled_universe`; [src/strata_pipeline.py](../src/strata_pipeline.py): `StrataPipeline`, `StrataPipeline.from_modules` |

---

## 7. Algebraic Scheme Category $\mathcal{C}_{\text{alg}}$, Type-Directed Hole Synthesis, and Judgment-1 Primary Dispatch

To eliminate open-context algorithmic dependence on unconstrained LLM generation without polluting domain manifests with flat task macros, STRATA maintains a separate polymorphic **Algebraic Schemes & Traits Database** (`schemes/schemes.db`, SQLite `scheme_v1`):

1. **Parametric Traits & Orthogonal Realizations ($\mathcal{C}_{\text{alg}}$ in [`src/scheme_db.py`](../src/scheme_db.py)):** Type-class traits (`HasShape`, `Indexable`, `Sliceable`, `SequenceLike`, `MappingLike`, `NumericLike`, `TensorLike`, `Tabular`) in an acyclic DAG project minimal orthogonal [`AlgebraicSchemeSpec`](../src/schema.py) combinators (`schemes/core_algebra.json`) strictly for active carriers and manifest-declared `TraitInstanceDecl` realizations into Judgment 1 without mutating `modules/*.json`. `CompiledSchemeUniverse.augment_lattice` extends the runtime [`CarrierLattice`](../src/type_system.py) with `trait::<T>` poset nodes (`T<:trait::Bound`), preventing unsound trait crossings.
2. **Type-Directed Hole Synthesis (`? : \tau` via [`LanguageDriver`](../src/drivers/base.py) in [`src/hole_synthesizer.py`](../src/hole_synthesizer.py)):** Functional comprehension/predicate slots annotated with `HoleSpec(bound_vars, expected_carrier)` enumerate target-agnostic or driver-supplied expressions checked by [`validate_core_expr`](../src/core_calculus.py) (`LanguageDriver.validate_core_expression`) against live scope $\Gamma \cup \text{bound\_vars}$ and ranked by exact lexicographic fit/coverage/brevity, with scoped single-expression SLM fallback strictly bounded to $\Gamma$.
3. **Relevant Context, Pure Shannon-MDL Energy & Dynamic Hungarian Assignment ([`src/categorical_planner.py`](../src/categorical_planner.py), [`src/coercion_graph.py`](../src/coercion_graph.py)):** Under non-empty open context $\Gamma_0$, candidate derivations optimize pure information-theoretic MDL energy $E(d) = \text{semantic\_nll} + \text{mdl\_cost} + \lambda_{\text{t2}}\text{tier2} + \lambda_{\text{ctx}}\text{unused\_ctx} + \lambda_{\text{param}}\text{dropped\_params} + \lambda_{\text{prereq}}\text{prereqs}$, where every structural penalty derives directly from Shannon self-information nats ($\lambda_{\text{t2}} = \ln(|\mathcal{U}|+1)$, $\lambda_{\text{ctx}} = \ln(2(|\Gamma_0|+1))$, $\lambda_{\text{param}} = \ln(\max(2, \overline{\text{arity}}+1))$, $\lambda_{\text{prereq}} = \texttt{mdl\_coercion\_weight}\cdot\ln(\max(2, |\mathcal{P}|)+1)$ over the prerequisite pool $\mathcal{P}$, `fmap` overhead $\texttt{mdl\_coercion\_weight}\cdot\ln 2$) alongside A\* bounded binary scheme composition ($f ; g$) and dynamic lexicographic $O(S^3)$ Hungarian radices. Meanwhile, Type-to-GBNF lowering in [`src/frontends/neural_frontend.py`](../src/frontends/neural_frontend.py) folds arbitrary `Union[...]` carriers structurally without domain special cases.
4. **Two-Tier Gradual Soundness, Explicit Synthesis Modes, Bounded 2-Level Skeletons & Type-Directed Witness Synthesis ([`src/strata_pipeline.py`](../src/strata_pipeline.py), [`src/drivers/`](../src/drivers/), [`src/bidirectional_elaborator.py`](../src/bidirectional_elaborator.py), [`src/witness_synthesizer.py`](../src/witness_synthesizer.py), [`src/type_system.py`](../src/type_system.py)):** STRATA exposes an explicit caller mode contract `synthesis_mode` $\in \{\texttt{"closed\_verified"}, \texttt{"open\_assisted"}, \texttt{"auto"}\}$ (`"judgment1_only"` / `"elaboration"` preserved as aliases) with **zero regex prompt-sniffing** for function-definition escalation. In `"closed_verified"`, execution remains strictly on Judgment 1 (`CERTIFIED_SMC`) over `universe.db ⊕ schemes.db` and refuses OOD/algorithmic gaps cleanly. In `"open_assisted"` (or open-context `"auto"` fallback under Profile E, or when explicit `function_name`/`is_function_body`/`public_spec` is provided), STRATA dispatches to Judgment 2 (`BOUNDARY_VERIFIED`) via the loaded [`LanguageDriver`](../src/drivers/base.py); when `enable_skeleton_decomposition=True`, `_run_skeleton_decomposition_elaboration` executes bounded 2-level typed-skeleton synthesis (Level 1 emits shared types/signatures with `STRATA_HOLE(id: contract)`, Level 2 fills each bounded hole and verifies the assembled artifact monotonically). `RefinementAlgebra.evaluate_relational_invariants` extends decidable refinements with exact `Fraction` rational arithmetic over cross-slot linear/relational predicates (`lt:@slot`, `sum_lte:@slot:c`, `prod_eq:@slot:c`). When no caller witness is provided for a function task, [`synthesize_type_directed_witness`](../src/witness_synthesizer.py) queries `LanguageDriver.format_sample_literal` to construct standalone typed inputs from declared parameter carriers and `EffectGrade <= ALLOC` universe producers (`Schema/ValueError/KeyError` treated as `WITNESS_INAPPLICABLE`, while genuine structural runtime crashes feed CEGIS repair turns). Judgment 2 uses reference Universe API cards alongside loaded-module full-universe verification, reasoning tokens (`disable_thinking=False` up to `llm_context_length=8192`), `WITNESS_INAPPLICABLE` confinement semantics, structural early-exit guard & union return checking, constructor-chained in-place typestate updates, call-site overload narrowing with parametric `T` codomain substitution, and retriever-assisted CEGIS.
5. **Global Min-Sum Viterbi DAG Optimization, Conformal Pool Quantiles & Categorical Feasibility ([`src/morphism_retriever.py`](../src/morphism_retriever.py), [`src/frontends/neural_frontend.py`](../src/frontends/neural_frontend.py)):** `MorphismRetriever` excludes fixture generators (`is_synthetic_fixture=True`) on SLM prompts unless referenced by their manifest-declared identifier or suffix (zero English keyword sets in `src/`), derives candidate pool guards from secondary split-conformal quantiles ($\alpha/2$) and parameter-free RRF, enforces entry-term domain satisfiability $\text{Hom}_{\mathcal{C}}(\Gamma_0, \text{dom}(m))$ (rejecting unconstrained `TOP_CARRIERS` / data consumers on $\Gamma_0 = \emptyset$ whenever valid zero-input producers exist), propagates concrete upstream codomain carriers along program `inputs -> outputs` edges across exact match, lattice subtyping, and 2-hop coercion/prerequisite reachability, runs global forward/backward Min-Sum Viterbi message passing (`_joint_dag_type_consistent_rerank`) over connected DAG assignments without bypassing calibrated $H_\varnothing$, and enforces non-empty `condition` and `body` on Stage-1 `loop`/`branch` control terms.
