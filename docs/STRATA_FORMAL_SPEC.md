# STRATA Formal Specification: Graded Substructural Type System & Symmetric Monoidal Category Semantics (`0.1.0-alpha`)

> **Status:** Pre-Alpha (`0.1.0-alpha`). All mathematical constructs, judgments, and theorems below map line-for-line to the implemented synthesis kernel under [`src/`](../src/) and declarative manifests under [`modules/`](../modules/).

---

## 1. Overview & Motivation

**STRATA** (*Symbolic Topological Routing Architecture for Typed Automata*) formulates typed program synthesis as **proof search inside a Resource-Aware Symmetric Monoidal Category (SMC)** induced by hot-swappable JSON [`ModuleManifest`](../src/schema.py) packages under [`modules/*.json`](../modules/) compiled into [`modules/universe.db`](../src/universe_db.py) (SQLite schema v`7`). The synthesis kernel dispatches over declarative manifests rather than fixed library, domain, or model rules (checked statically by [`scripts/check_static.py`](../scripts/check_static.py)).

Every typed domain or codomain port [`SlotSpec`](../src/schema.py) declares a 5-axis specification whose semantics collapse into a 4-component formal object signature [`ObjectSignature`](../src/coercion_graph.py) $\mathcal{T} = \langle \tau, \rho, (\sigma, \mu), \varphi \rangle$, augmented at the manifest level with declarative format ontologies ([`FormatSpec`](../src/schema.py)), scalar unit algebras ([`UnitSpec`](../src/schema.py), [`UnitAlgebra`](../src/type_system.py)), and singleton ambient capabilities ([`AmbientEffectSpec`](../src/schema.py)):

$$\mathcal{T} = \langle \tau,\ \rho,\ (\sigma, \mu),\ \varphi \rangle$$

| Component | Formal Structure | Authoritative Runtime Carrier |
| :--- | :--- | :--- |
| **$\tau$** | Parametric Carrier Type over Bounded Multi-Parent DAG Poset $(\mathcal{C}, \le_{\mathcal{C}}, \top, \bot, \mathrm{Var})$ with Constructor Variance & Union Subtyping | [`SlotSpec.carrier`](../src/schema.py), [`CarrierType`](../src/type_system.py), [`CarrierLattice`](../src/type_system.py) |
| **$\rho$** | Strict vs. Explicit Rank-Polymorphic Shape Index `(rank, shape, dtype, channel_count, channel_axis, length, rank_polymorphic)` | [`LayoutContract`](../src/schema.py), [`unify_shapes`](../src/type_system.py), [`join_shapes`](../src/type_system.py) |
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

### 2.2 Layout & Symbolic Shape Index $\rho$

$$\rho = \langle r,\ \vec{d},\ \delta,\ c,\ a,\ \ell,\ p_{\text{poly}} \rangle$$

where $r \in \mathbb{N} \cup \{\bot\}$ (`rank`), $\vec{d} \in (\mathbb{N} \cup \text{Sym} \cup \{\bot\})^*$ (`shape`), $\delta$ (`dtype`), $c$ (`channel_count`), $a$ (`channel_axis`), $\ell \in \mathbb{N} \cup \text{Sym} \cup \{\bot\}$ (`length`), and $p_{\text{poly}} \in \mathbb{B}$ (`rank_polymorphic`).

Unlike naive gradual checking that treats missing `rank=None` as top $\top$, STRATA strictly distinguishes explicit `rank_polymorphic = True` ($\top_{\text{layout}}$) from unspecified `rank = None`:
1. If consumer specifies concrete $r_2 \in \mathbb{N}$ (with $\neg p_{\text{poly},2}$), a producer with `rank = None` is **rejected** in strict mode unless `rank_polymorphic = True` or concrete matching `r_1 == r_2` holds. The same strictness governs `channel_count` and concrete `dtype`.
2. Symbolic length compatibility enforces concrete integer equality $\ell_1, \ell_2 \in \mathbb{N} \implies \ell_1 = \ell_2$.
3. Shape vector unification `unify_shapes` ($\neg p_{\text{poly},2}$) enforces $|\vec{d}_1| = |\vec{d}_2|$ under a single-valued symbolic substitution environment so repeated dimensions such as `["N", "N"]` require square shapes (`[4, 4]`, `["M", "M"]`) and reject `[3, 4]` or `["M", "K"]`.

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
- **Morphisms:** Every [`MorphismSpec`](../src/schema.py) $f$ denotes a resource- and ambient-graded morphism:
  $$f : \bigotimes_{i=1}^{n} \mathcal{T}^{\text{in}}_i \multimap^{\varepsilon,\ \mathcal{A}}_{m} \bigotimes_{j=1}^{k} \mathcal{T}^{\text{out}}_j$$
  parameterized by `mutation_type` $m$, `effects` $\varepsilon$, `ambient_effects`, `polymorphic_propagation`, and optional `coercion_spec` ([`CoercionSpec`](../src/schema.py)).

### 3.2 Strict Coercion Subcategory $\mathcal{C}_{\text{coerce}}$ (`CoercionSubcategory`)

[`is_coercion_morphism`](../src/schema.py) and [`CoercionSubcategory.build`](../src/coercion_graph.py) restrict silent representation coercions to pure/immutable, non-destructive, single-required-domain-input, zero-external-asset, linear-neutral (`value`/`borrow`) morphisms bearing an explicit [`CoercionSpec`](../src/schema.py) (`is_coercion = True`) that strictly changes at least one observable signature axis. Coercion search (`CoercionSubcategory.find_coercions`, bounded by `max_coercion_hops = 3`) enforces Two-Tier Coherence ordered lexicographically by `(is_tier2, total_cost, hop_count)`:
- **Tier 1 (Lossless):** $\neg\texttt{lossy} \wedge \neg\texttt{requires\_intent}$, admissible whenever alignment requires zero information loss.
- **Tier 2 (Lossy / Intent-Bearing):** $\texttt{lossy} \vee \texttt{requires\_intent} \vee (r_{\text{out}} < r_{\text{in}})$, admitted iff `allow_lossy` holds and the target slot explicitly constrains at least one changed axis.

Bounded stateful setup insertion (`PrerequisiteGraph`, `max_prerequisite_hops = 2`) is strictly **opt-in** (`settings.enable_prerequisite_planning = False` by default) to separate lossless categorical coercions from PSPACE-hard general prerequisite synthesis.

#### 3.2.1 Groupoid Core $\mathrm{Iso}(\mathcal{C})$ (`CoercionSubcategory.cancel_round_trip`)

Inside $\mathcal{C}_{\text{coerce}}$, edges flagged with `CoercionSpec.is_isomorphism = True` and `inverse_morphism_id` (validated strictly as Tier-1 lossless, single-input, linear-neutral morphisms with inverse witness) generate the maximal Groupoid Core $\mathrm{Iso}(\mathcal{C}) \subseteq \mathcal{C}_{\text{coerce}}$. Before emitting or chaining conversions, [`CoercionSubcategory._compute_groupoid_core`](../src/coercion_graph.py), [`CoercionSubcategory.cancel_round_trip`](../src/coercion_graph.py), and [`CategoricalPlanner._build_iso_origin_map`](../src/categorical_planner.py) algebraically simplify inverse round-trips ($f^{-1} \circ f \simeq \mathrm{id}_A$ and $f \circ f^{-1} \simeq \mathrm{id}_B$), recovering the pre-coercion handle directly without redundant representation hops.

### 3.3 Calibrated $H_\varnothing$ Retrieval, Two-Stage GBNF Frontend & Feasibility Separation

1. **Calibrated Hybrid Retrieval + $H_\varnothing$ OOD Gate ([`MorphismRetriever`](../src/morphism_retriever.py)):** Combines dense cosine similarity and BM25 lexical scores via Reciprocal Rank Fusion (`retrieval_bm25_weight = 0.25`, `retrieval_rrf_k = 60`), followed by optional batched FP16 cross-encoder reranking. Out-of-universe queries fail early with `OUT_OF_UNIVERSE` under explicit null-hypothesis thresholds (`ood_dense_threshold = 0.38`, `ood_lex_override_coverage = 0.45`, `ood_rerank_threshold = 0.55`) or optional split-conformal quantile calibration (`calibrate_conformal`).
2. **Closed-Loop GBNF Neural Frontend ([`IntentDecomposer`](../src/frontends/neural_frontend.py) + [`SchemaGroundedBinder`](../src/frontends/neural_frontend.py)):** Stage 1 decomposes NL requests into an abstract [`ProgramTerm`](../src/intent_ir.py) skeleton supporting explicit SSA variable aliasing (`kind="bind"`) and sound SSA common subexpression elimination; Stage 2 retrieves candidate [`MorphismSpec`](../src/schema.py) domain schemas first and binds literal/enum/identifier/asset arguments via a cached hash-keyed GBNF JSON grammar with an explicit `ABSTAIN` signal, symmetric boolean grounding, and provenance tracking (`prompt` vs. `declared_default` vs. `under_specified`) on every [`TermArg`](../src/intent_ir.py).
3. **Hard Feasibility vs. Calibrated Posterior Scoring ([`CategoricalPlanner`](../src/categorical_planner.py)):** Algebraic checks (carriers, strict layouts, qualified typestates, tri-valued refinements, linear handles, ambient capabilities, asset honesty) strictly filter infeasible candidates ($P = 0$). Surviving valid derivations solve $O(S^3)$ Hungarian bipartite slot assignment and are ranked by unified energy $E(d)$ (semantic NLL plus MDL coercion depth prior `mdl_coercion_weight = 0.25` and relevant-context penalty `lambda_ctx = 2.0`), calibrated against an explicit $H_\varnothing$ mass using `ambiguity_temperature = 0.1`, `ambiguity_entropy_threshold = 0.85`, and `ambiguity_margin_threshold = 0.15`.

### 3.4 Benton's Linear/Non-Linear (LNL) Adjunction $F \dashv G$

End-to-end orchestration in [`StrataPipeline`](../src/strata_pipeline.py) realizes Benton's Linear/Non-Linear (LNL) adjunction between a Cartesian Closed surface category $\mathcal{N}$ (probabilistic neural/lexical intent) and the Symmetric Monoidal resource-linear category $\mathcal{L}$ (`CategoricalPlanner`):

$$\mathcal{N} \underset{G}{\overset{F}{\rightleftarrows}} \mathcal{L} \qquad (F \dashv G,\quad != F \circ G)$$

- **Left Adjoint $F : \mathcal{N} \to \mathcal{L}$ (Realization & Linearization):** [`compile_prompt_to_term`](../src/frontends/__init__.py) ([`IntentDecomposer`](../src/frontends/neural_frontend.py), [`parse_formal_term`](../src/frontends/formal_parser.py)) together with [`MorphismRetriever`](../src/morphism_retriever.py) and [`SchemaGroundedBinder`](../src/frontends/neural_frontend.py) map surface natural language or formal pipelines plus open-context bindings $\Gamma_0$ into a validated [`ProgramTerm`](../src/intent_ir.py) DAG whose handles enter $\mathcal{L}$ under substructural discipline.
- **Right Adjoint $G : \mathcal{L} \to \mathcal{N}$ (Lowering & Surface Embedding):** [`lower_and_emit`](../src/derivation_lowerer.py) driven by [`LexicalLanguageBackend`](../src/language_backend.py) / [`PythonASTBackend`](../src/language_backend.py) projects valid linear derivations back into executable surface syntax (`format_function_header`, `format_return_statement`, `render_fmap_assignment`) and execution artifacts (`PipelineRunResult`). Pure `value`-mode objects (`resource_mode == "value"`) witness the exponential comonad $! = F \circ G$ permitting contraction across multiple consumers and container `fmap` lifting without violating linear resource safety on `acquire`/`release` handles.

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

**Proof Sketch**: By structural induction over derivations generated in [`CategoricalPlanner._plan_block`](../src/categorical_planner.py) and `_wire_domain_inputs`. Multi-slot calls thread a single shared [`UnificationEnv`](../src/type_system.py) across `signatures_unify`, forcing consistent instantiations and rejecting free codomain variables. Strict layouts reject unverified `rank=None` producers when a concrete rank is demanded unless `rank_polymorphic=True`. `RefinementAlgebra.entails_status` and `evaluate_literal` operate tri-valuably (`SAT | UNSAT | UNDECIDED`) with compile-time $\bot$ rejection. Control-flow branches join via `join_object_signatures`, preserving sound upper bounds in $\Gamma'$. $\square$

### Theorem 2 (Substructural Linear, Borrow-Lifetime & Ambient Safety)
*For any top-level derivation accepted for deliverable $d$, every linear handle in $\Delta$ is either returned as $d$ or released at most and at least once on every path, every ambient capability token in $\mathcal{A}$ is released cleanly ($\mathcal{A}_{\text{exit}} = \emptyset$), and no released handle or borrow whose transitive owner is in $\mathcal{R}$ is dereferenced.*

**Proof Sketch**: `_check_var_live` checks both $x \notin \mathcal{R}$ and $\forall o \in \mathcal{B}(x).\ o \notin \mathcal{R}$ prior to every slot wire and control-flow header. `[T-Call]` enforces $v \in \Delta$ prior to `release(v)`, preventing unacquired or duplicate releases, while updating $\mathcal{B}$ for `borrow` outputs and enforcing $\mathcal{A}_{\text{req}} \cup \mathcal{A}_{\text{rel}} \subseteq \mathcal{A}$ on ambient capabilities. `[T-Branch]` and `[T-Loop]` propagate `exit_released_resources`, `exit_borrow_owners`, and `exit_ambient_tokens` out of blocks and assert equality/neutrality. At top-level exit (`require_all_closed = True`), planning asserts $\Delta_{\text{exit}} \subseteq \{d\}$ and $\mathcal{A}_{\text{exit}} = \emptyset$. $\square$

### Theorem 3 (Refinement & External Asset Honesty)
*No accepted derivation fabricates an external filesystem/network asset (`value_class = "external_asset"`) via `declared_default` or LLM estimation, and no literal violating a decidable refinement passes `lower_and_emit`.*

**Proof Sketch**: [`TermArg._validate_asset_honesty`](../src/intent_ir.py) rejects `value_class == "external_asset"` paired with estimated provenance; `CategoricalPlanner` (`_check_external_assets`) rejects missing/unprompted assets prior to lowering; and `derivation_lowerer.lower_and_emit` verifies literal bounds via `RefinementAlgebra` and [`UnitAlgebra`](../src/type_system.py). $\square$

### Theorem 4 (Coercion Coherence)
*Every auto-inserted bridge edge $e$ lies strictly in $\mathcal{C}_{\text{coerce}}$ (`is_coercion = True`, pure/immutable, non-destructive, single domain input, linear-neutral), and Tier-2 lossy coercions are never inserted unless an explicit downstream axis constraint triggers them.*

**Proof Sketch**: Guaranteed directly by `is_coercion_morphism`, `CoercionSubcategory.build`, and lexicographic shortest-path filtering `(is_tier2, total_cost, hop_count)` inside `CoercionSubcategory.find_coercions`. $\square$

### 5.1 Explicit Scope Assumptions & Formal Limitations

Soundness clarity requires stating the exact boundaries outside Theorems 1–4:
1. **Closed-World Morphism Basis:** Synthesis composes morphisms from the free graded monoidal category of loaded manifests (plus `BranchTerm`/`LoopTerm`). Arbitrary from-scratch imperative algorithms (e.g., general `DS-1000` / `BigCodeBench` snippets without loaded basis primitives) cannot be synthesized and are refused as out-of-basis.
2. **Soundness Modulo Axiom Fidelity:** Proofs hold relative to loaded [`ModuleManifest`](../src/schema.py) specifications. Inaccurate manifest annotations (e.g., misclassifying an `external_asset` slot as `"literal"` or omitting an `ambient_effects` entry) propagate linearly to planning behavior.
3. **Decidability Ceiling & Data-Dependent Shapes:** Static refinements cover a decidable quantifier-free fragment (bounds, parity, divisibility, non-empty, finite enums, symbolic qualifier tags). Data-dependent runtime cardinalities (e.g., filtered rows) remain symbolic dimensions and cannot statically prevent runtime data exceptions.
4. **Neural Intent Fidelity Ceiling:** Static soundness proves *algebraic validity*, not semantic intent equivalence under ambiguous phrasing or small-model misextraction (0.8B vs. 7B intent classification limits).
5. **Universe Authoring Cost & Annotation Granularity:** Organizations supplying hot-swappable SDKs must author accurate manifests; coarse `Any` annotations reduce static precision without compromising runtime honesty.
6. **Stateful Prerequisite Search Complexity:** Lossless coercion search over $\mathcal{C}_{\text{coerce}}$ is polynomial, whereas unconstrained stateful prerequisite synthesis across general morphisms is PSPACE-hard and remains gated (`enable_prerequisite_planning = False`, depth $\le 2$).

---

## 6. Specification-to-Implementation Mapping

| Formal Construct | Authoritative Implementation Module & Symbol |
| :--- | :--- |
| Manifest, Slot, Format, Unit, Ambient, Language & Coercion Schemas | [src/schema.py](../src/schema.py): `ModuleManifest`, `MorphismSpec`, `SlotSpec`, `FormatSpec`, `UnitSpec`, `AmbientEffectSpec`, `LanguageSpec`, `CoercionSpec`, `LayoutContract` |
| Carrier Poset $\mathcal{C}$, Variance, Union, Shape $\rho$, Refinement $\varphi$ & Units | [src/type_system.py](../src/type_system.py): `CarrierType`, `CarrierLattice`, `UnificationEnv`, `RefinementAlgebra`, `UnitAlgebra`, `unify_shapes`, `join_shapes`, `unwrap_unary_functor_carrier` |
| 4-Component Subsumption, Join, $\mathcal{C}_{\text{coerce}}$ & Groupoid Core $\mathrm{Iso}(\mathcal{C})$ | [src/coercion_graph.py](../src/coercion_graph.py): `ObjectSignature`, `signatures_unify`, `join_object_signatures`, `propagate_polymorphic_signature`, `CoercionSubcategory` (`is_isomorphism`, `inverse_of`, `cancel_round_trip`), `PrerequisiteGraph` |
| Surface Intent AST (`BranchTerm`, `LoopTerm`, `ApplyTerm`, Open Context $\Gamma_0$, `LambdaTerm`) | [src/intent_ir.py](../src/intent_ir.py): `IntentTerm`, `ProgramTerm` (`initial_context`, `function_name`, `function_params`, `function_defaults`), `TermArg`; [src/frontends/formal_parser.py](../src/frontends/formal_parser.py): `parse_formal_term` |
| Two-Stage Closed-Loop GBNF Neural Frontend ($F$ Surface $\to$ IR) | [src/frontends/neural_frontend.py](../src/frontends/neural_frontend.py): `IntentDecomposer`, `SchemaGroundedBinder`, `compile_neural_program_term`, `bind_program_to_schemas` |
| Calibrated Hybrid Retrieval & $H_\varnothing$ OOD Gate | [src/morphism_retriever.py](../src/morphism_retriever.py): `MorphismRetriever`, `build_morphism_document` |
| Substructural Linear Planner, Groupoid Simplification & `fmap` Lifting ($\mathcal{L}$) | [src/categorical_planner.py](../src/categorical_planner.py): `CategoricalPlanner`, `DerivationResult`, `DerivationStep` (`fmap_container`, `fmap_slot`), `CandidateDerivation` |
| Language-Driven Lowering & Adjunction Right Adjoint $G$ (`DerivationLowerer`) | [src/derivation_lowerer.py](../src/derivation_lowerer.py): `lower_and_emit`, `LoweredStep`, `LowerEmitResult`; [src/language_backend.py](../src/language_backend.py): `PythonASTBackend`, `LexicalLanguageBackend` (`render_fmap_assignment`, `format_function_header`, `format_return_statement`) |
| Compiled SQLite v`7` Universe & LNL End-to-End Pipeline ($F \dashv G$) | [src/universe_db.py](../src/universe_db.py): `CompiledUniverse`, `ensure_universe_compiled`, `load_compiled_universe`; [src/strata_pipeline.py](../src/strata_pipeline.py): `StrataPipeline`, `StrataPipeline.from_modules` |

---

## 7. Algebraic Scheme Category $\mathcal{C}_{\text{alg}}$, Type-Directed Hole Synthesis, and Judgment-1 Primary Dispatch

To eliminate open-context algorithmic dependence on unconstrained LLM generation without polluting domain manifests with flat task macros, STRATA maintains a separate polymorphic **Algebraic Schemes & Traits Database** (`schemes/schemes.db`, SQLite `scheme_v1`):

1. **Parametric Traits & Orthogonal Realizations ($\mathcal{C}_{\text{alg}}$ in [`src/scheme_db.py`](../src/scheme_db.py)):** Type-class traits (`HasShape`, `Indexable`, `Sliceable`, `SequenceLike`, `MappingLike`, `NumericLike`, `TensorLike`, `Tabular`) in an acyclic DAG project minimal orthogonal [`AlgebraicSchemeSpec`](../src/schema.py) combinators (`schemes/core_algebra.json`) strictly for active carriers and manifest-declared `TraitInstanceDecl` realizations into Judgment 1 without mutating `modules/*.json`. `CompiledSchemeUniverse.augment_lattice` extends the runtime [`CarrierLattice`](../src/type_system.py) with `trait::<T>` poset nodes (`T<:trait::Bound`), preventing unsound trait crossings.
2. **Type-Directed Hole Synthesis (`? : \tau` in [`src/hole_synthesizer.py`](../src/hole_synthesizer.py)):** Functional comprehension/predicate slots annotated with `HoleSpec(bound_vars, expected_carrier)` synthesize pure inline expressions via depth-bounded type-directed enumeration checked by [`validate_core_expr`](../src/core_calculus.py) against live scope $\Gamma \cup \text{bound\_vars}$ and an explicit pure-method whitelist (`_SAFE_PURE_METHODS`), with language-backend-driven single-expression SLM fallback strictly scoped to $\Gamma$.
3. **Relevant Context & Bounded Binary Composition (`lambda_ctx`, `f ; g` in [`src/categorical_planner.py`](../src/categorical_planner.py)):** Under non-empty open context $\Gamma_0$, candidate derivations incur relevant-context energy (`lambda_ctx = 2.0` per unused context variable plus dropped-parameter penalties) and $O(S^3)$ Hungarian bipartite slot assignment; when unused concrete context variables `u` remain, A\* bounded binary scheme composition ($f ; g$) unifies `u` against concrete typed secondary slots alongside base derivations and ranks strictly via unified Boltzmann energy $E(d)$.
4. **Judgment-1-Primary / Confined Witness CEGIS / Judgment-2-Fallback ([`src/strata_pipeline.py`](../src/strata_pipeline.py)):** In `synthesis_mode="auto"`, STRATA runs Judgment 1 over `universe.db ⊕ schemes.db`, validates formal doctest or 0-arg callable witnesses inside a confined `GEVRSandbox` (or caller-supplied `public_spec` / `candidate_verifier`), preserves structured Judgment-1 refusals (`AMBIGUITY`, `UNAVAILABLE_MODULE`, `MISSING_EXTERNAL_ASSET`, `FORMAT_MISMATCH`), and invokes Judgment 2 ([`BidirectionalElaborator`](../src/bidirectional_elaborator.py)) only as a fallback when Judgment 1 fails to produce a valid derivation.
5. **SSA Normalization & Bidirectional Elaboration Guards ([`src/frontends/neural_frontend.py`](../src/frontends/neural_frontend.py), [`src/bidirectional_elaborator.py`](../src/bidirectional_elaborator.py)):** Stage 1 $\to$ Stage 2 lowering preserves provenance, eliminates dead steps and redundant copies via SSA `bind` aliases and sound SSA CSE, and guards free parameters against prompt identifiers and symmetric booleans; Judgment 2 checks method typestates (`TYPESTATE_MISMATCH`) and scalar units via `UnitAlgebra.coerce_value` (`UNIT_MISMATCH`) while keeping `parse_carrier` / `RefinementAlgebra` / BM25 / schema-augmentation caches bounded and incremental.
