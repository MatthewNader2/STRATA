<div align="center">

# STRATA (`0.1.0-alpha`)

*Proof-carrying, type-directed neuro-symbolic program synthesis over a graded substructural type system and resource-aware Symmetric Monoidal Category planner.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Status: Early Pre-Alpha 0.1.0-alpha](https://img.shields.io/badge/status-early%20pre--alpha%20(0.1.0--alpha)-orange?style=flat-square)](pyproject.toml)
[![CI: Lint, Compile & Validate](https://img.shields.io/badge/CI-passing-1a7f37?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Tests: 518 Collected](https://img.shields.io/badge/tests-518%20passing-1a7f37?style=flat-square)](tests/)
[![Architecture: Domain-Agnostic Core](https://img.shields.io/badge/architecture-domain--agnostic%20core-0969da?style=flat-square)](scripts/check_static.py)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-6e7781?style=flat-square)](LICENSE)

[Overview](#overview) · [Architecture](#core-architecture--recent-advances) · [Benchmarks](#verified-benchmark-results) · [Key Findings](#key-empirical-findings) · [Limitations](#scope--theoretical-limitations) · [Quick Start](#quick-start) · [Verification](#verification--static-audits)

</div>

---

> [!WARNING]
> **Early Pre-Alpha Research Prototype (`0.1.0-alpha`).** STRATA is an actively evolving research engine whose core APIs, declarative module manifest contract, planner heuristics, and evaluation harness are still subject to breaking changes. Production tooling (automated universe extraction, persistent chat/sessions, GUI, and distribution packaging) is intentionally deferred to [docs/PHASE2_ROADMAP.md](docs/PHASE2_ROADMAP.md). Do not treat this release as production-ready software.

---

## Overview

**STRATA** (*Symbolic Topological Routing Architecture for Typed Automata*) replaces unconstrained LLM code generation with **proof-carrying composition over hot-swappable declarative JSON module manifests** (`modules/*.json`). It targets **small local language models (SLMs)** running on consumer hardware (`0.6B–7.6B` Q4 GGUF on a single 8 GiB GPU, \$0 API spend) while remaining language- and domain-agnostic inside `src/`.

Every [`MorphismSpec`](src/schema.py) declares a strict 5-axis [`SlotSpec`](src/schema.py) contract $\mathcal{T} = \langle \tau, \rho, (\sigma, \mu), \varphi \rangle$:

1. **Carrier Poset, Functors & Variance ($\tau$):** Multi-parent carrier DAG, constructor variance (`+`, `-`, `=`), union subtyping, cross-slot unification, covariant unary container lifting (`fmap`), and declarative `FormatSpec` / `FilePath <: str` typing.
2. **Symbolic Layouts & Property Algebra ($\rho$):** Explicit `rank_polymorphic` vs. unconstrained `rank=None` distinction, declarative `property_schema` laws (including `"shape"`), and non-linear symbolic shape unification.
3. **Qualified Typestates, Groupoid Core & Linear/Ambient Lifetimes ($(\sigma, \mu)$):** Module-namespaced typestate DAGs, Groupoid Core $\mathrm{Iso}(\mathcal{C})$ algebraic round-trip cancellation, Unit codomains (`{}`) for pure sinks, `acquire` / `borrow` / `release` handle tracking (`BorrowDAG`), and global singleton `AmbientEffectSpec` capabilities.
4. **Tri-Valued Refinements & Unit Algebra ($\varphi$):** Decidable interval/parity/enum/qualifier checking returning `(SAT | UNSAT | UNDECIDED)`, compile-time $\bot$ rejection, and scalar unit conversion (`UnitAlgebra`).
5. **Two-Tier Gradual Verification & Language-Agnostic Lowering:**
   - **Tier 1 (`CERTIFIED_SMC`):** Closed-world proof-carrying composition strictly from loaded `ModuleManifest` morphisms (Judgment 1).
   - **Tier 2 (`BOUNDARY_VERIFIED`):** Open-world bidirectional elaboration (Judgment 2) for algorithmic tasks and explicit function signatures (`Profile E`), backed by typed-hole solving, witness checks, and retriever-assisted CEGIS.
   - **Lowering:** Driven exclusively by declarative `LanguageSpec` manifests + pluggable [`LanguageDriver`](src/drivers/base.py) backends (verified across Python, Rust `rustc`, and HTML5 without modifying `src/`).

```mermaid
flowchart LR
    P["Prompt (DSL or NL)"] --> D["Layer 0/1: IntentDecomposer + Hybrid H₀ Retriever"]
    D --> G["Stage-2: SchemaGroundedBinder (Closed-Loop GBNF)"]
    G --> C["Layer 2: CategoricalPlanner (SMC + Linear/Ambient + Coercions)"]
    C --> E["Layer 3/3.5: Lowerer + Full-Pipeline Entailment Gate"]
    E --> S["GEVRSandbox / Boundary Verification"]
```

---

## Scope: Core Paper Engine (Option A) vs. Optional Software Tool Extensions (Option B)

To keep empirical and theoretical claims cleanly auditable for peer review while still providing a richer end-user software tool, STRATA enforces an explicit runtime boundary between its **Core Paper Engine** and its **Optional Tool Extensions**:

| Layer | Scope | Default | Modules & Controls |
| :--- | :--- | :--- | :--- |
| **Core Paper Engine (Option A)** | Peer-review claims, benchmarks, formal soundness | **ON** (`enable_tool_extensions=False`) | J1 SMC type-directed composition (`categorical_planner.py`), split-conformal + entailment refusal (`conformal_calibrator.py`, `morphism_retriever.py`, `refusal_policy.py`), honest J2 static boundary elaboration (`bidirectional_elaborator.py`), replayable certificates with security/code-derivation/linear-resource replay (`certificates.py`), and hardened sandbox (`gevr_sandbox.py`, `security_policy.py`). |
| **Software Tool Extensions (Option B)** | End-to-end user software features (outside core paper claims) | **OFF** (opt-in via `--tool-extensions` or `[tool-extensions]` extra) | Dynamic Hoare SMT contracts (`contract_ir.py`, `smt_refinement.py` using SymPy / optional Z3), metamorphic behavioral oracle (`behavioral_oracle.py`), session micro-universe probing (`micro_universe.py`), and multiplicity-tracked region effect calculus (`effect_calculus.py`). Active extensions are stamped explicitly into every certificate's `tool_extensions_enabled` field (`[]` in Core Paper Mode). |

---

## Core Architecture & Recent Advances

STRATA enforces a **domain- and language-agnostic declarative core** compiled across `16` default module manifests (`1,401` compiled morphisms, `495` carrier lattice edges, `141` typestate edges, `27` coercions) and `34` total manifests including unseen blind SDK and multi-language fixtures (`1,507` morphisms, `4,995` strict 5-axis slots), paired with `20` trait-projected algebraic schemes (`27` realizations, `9` traits):

- **Domain- and Language-Agnostic Core:** Library names, file-format extensions, language syntax keywords, numeric/currency rules, and runtime exception handling live strictly inside declarative manifests (`modules/*.json`) and pluggable [`LanguageDriver`](src/drivers/base.py) backends (enforced continuously by [`scripts/check_static.py`](scripts/check_static.py)). Verified on a `17`-task multi-language suite (`17/17 = 100.0%` Acceptable, `11/17` strict Pass) spanning `8` targets: Rust, TypeScript/React, Dart/Flutter, HTML5, WebAssembly, JSON, OpenAPI/REST, and IFC Policy.
- **Conformal Refusal, Channel Isolation & Lifetime Safety:** Combines finite-sample split-conformal $H_\varnothing$ out-of-universe calibration, channel-preserving asset ownership (`FilePath <: str` requires explicit term ownership so unowned paths cannot bind into `literal` config slots), full-pipeline Layer-3.5 entailment verification (covering auto-inserted linear/ambient teardown and coercion steps), and affine literal conservation.
- **Wake-Sleep Macro-Scheme Promotion & Prefix Masking:** Closed-loop [`MacroSchemeBank`](src/planner/macro_schemes.py) compiles recurring verified multi-step derivations into deduplicated reusable composite morphisms (`usage_count` tracked and reinjected directly into retrieval/planning), paired with closed-signature call-argument prefix masking during lowering.
- **Cross-Model Behavioral Consensus & Targeted Typed-Hole CEGIS:** Combines cross-model oracle preference, zero-LLM property and edge-case probes (delegated cleanly via `LanguageDriver.build_property_edge_probes`), and multi-attempt surgical repair of failing typed holes (`src/pipeline/hybrid_holes.py`) rather than full-program regeneration.
- **Dynamic $N$-Turn EIG Clarification:** Stateful [`ClarificationSession`](src/pipeline/clarification_session.py) resolves genuine `AMBIGUITY` / `UNDER_SPECIFIED` prompts using posterior-weighted expected information gain (EIG) and orthogonal slot batching (`ClarificationTurnPlan`). In live evaluation, implicit-parameter vision synthesis (`v2_nl_cv2_implicit_params`) promoted from `REFUSED → CERTIFIED_SMC` in `1` batched turn (`EIG = 4.0 bits`, 4 orthogonal slots), while out-of-universe requests safely refused in `0` turns.
- **Hierarchical Routing & Row-Polymorphic Verification:** Two-stage module/sub-namespace routing scales retrieval cleanly (`100.0%` top-4 module recall, `94.0%` active pool reduction, `13.5 ms/query` on a `2,000`-morphism benchmark across `40` modules), complemented by whole-DAG row-polymorphic schema requirement enforcement (`src/planner/constraint_solver.py`) and expanded `SetLike` / relational / index algebraic schemes (`schemes/core_algebra.json`).
- **Modular Subsystems:**
  - [`src/drivers/`](src/drivers/): Pluggable `LanguageDriver` backends (`python_driver.py`, `external_driver.py`, `declarative_driver.py`) decoupling syntax, exception classification, pure-method allowlists, and property probes from the core planner.
  - [`src/pipeline/`](src/pipeline/), [`src/planner/`](src/planner/), [`src/elaborator/`](src/elaborator/), [`src/optimization/`](src/optimization/), and [`src/security/`](src/security/): Cleanly factored modules for refusal policy, surgical repair routing, dynamic clarification, wake-sleep macros, constraint solving, hybrid typed holes, convex pairwise ranking, and capability-scoped execution.
  - [`benchmarks/`](benchmarks/): Isolated per-process CPU/RAM/VRAM/SM% telemetry ([`process_telemetry.py`](benchmarks/process_telemetry.py)), unified matrix runner ([`run_full_matrix.py`](benchmarks/run_full_matrix.py)), multi-language harness ([`external_multilang.py`](benchmarks/external_multilang.py)), and adaptive cloud/Colab frontier evaluation ([`cloud_eval.py`](benchmarks/cloud_eval.py)).

---

## Verified Benchmark Results

All local evaluations ran at **seed `42`** on a single consumer GPU (**RTX 3070 Ti 8 GiB VRAM**, **14 GiB RAM**, **\$0 API spend**). Cloud and Colab evaluations used adaptive escalation (`nothink → think`, plus `search` on `nemotron-3.5-super-vl`) with no artificial output-token caps.

> [!NOTE]
> **Metric Definitions:**
> - **`Pass` (`Passed`):** Strict task execution success — generated code executes and passes tests (for synthesis tasks), matching exact expected output.
> - **`Acc` (`Acceptable`):** `Pass` **plus** exact-category safe refusals (`REFUSED_OK`) on tasks designed to refuse (missing assets, ambiguous specs, unavailable domains, or BFCL irrelevance prompts). For `DS-1000` and `BigCodeBench` (all synthesis tasks), `Pass == Acc`.
> - **Quantization:** Local SLMs run `Q4` GGUF (`qwen3-0.6b-instruct`, `qwen3.5-0.8b-instruct`, `Qwen2.5-Coder-7B-Instruct-GGUF`). Colab models ran at `4-bit` where fitting on T4/L4 (`gpt-oss-20b`, `qwen3.8-27b`, `qwen4-35b-a3b`, `qwen3-coder-next`). Cloud API models (`deepseek-v4.1-flash-sb`, `gemma-4-31b-it`, `nemotron-3.5-super-vl`, `orca-glm-5.3-flash`) ran at provider precision.

### 1. Local STRATA (`0.6B–7.6B` Q4) vs. Local Baselines & Cloud/Colab Frontier Models

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig1_local_vs_frontier_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/fig1_local_vs_frontier_light.png">
    <img alt="STRATA 0.6B-7.6B Q4 vs Local Baselines and Cloud/Colab Frontier Models" src="docs/figures/fig1_local_vs_frontier_light.png" width="100%">
  </picture>
</p>

| Model / Arm | Params / Quant | Compute | `internal_full` (`n=30`) Acc / Pass | `BFCL v3` (`n=120`) Acc / Pass | `DS-1000` (`n=40`) Pass | `BigCodeBench` (`n=40`) Pass | `DS-1000` Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **STRATA `7.6B` (`0.1.0-alpha`¹)** | **`7.6B` Q4** | **Local \$0** | **`90.0%`** / **`60.0%`** | **`88.3%`** / `60.0%` | **`60.0%`** | **`35.0%`** (`37.8%`²) | `151.1k` (`113.2k`³) |
| STRATA `0.6B` (`Qwen3`, Core Engine) | `0.6B` Q4 | Local \$0 | `60.0%` / `40.0%` | `75.8%` / `43.3%` | `17.5%` | `2.5%` | `90.4k` |
| STRATA `0.8B` (`Qwen3.5`, Core Engine) | `0.8B` Q4 | Local \$0 | `50.0%` / `33.3%` | `69.2%` / `45.8%` | `10.0%` | `5.0%` | `142.2k` |
| Local `7.6B` `Pure` Baseline | `7.6B` Q4 | Local \$0 | `46.7%` / `30.0%` | — | `50.0%` | `37.5%` | `18.4k` |
| Local `7.6B` `ReAct+SKILL.md` / `RAG-SKILL.md`⁴ | `7.6B` Q4 | Local \$0 | `63.3%` / `53.3%` | `87.5%` / `65.8%` | `50.0%` | `27.5%` | `182.6k` |
| `deepseek-v4.1-flash-sb` (`nothink → think`) | Cloud API | API | `50.0% → 76.7%` / `53.3%` | `94.2% → 97.5%` / `65.0%` | `35.0% → 42.5%` | `42.5% → 55.0%` | `435.9k` |
| `qwen4-35b-a3b` (`nothink → think`) | `35B` MoE | Colab | `70.0% → 83.3%` / `60.0%` | `95.0% → 96.7%` / `65.0%` | `35.0% → 45.0%` | `42.5% → 45.0%` | `433.4k` |
| `qwen3.8-27b` (`nothink → think`) | `27B` | Colab | `83.3% → 83.3%` / `53.3%` | `96.7% → 96.7%` / `65.0%` | `37.5% → 40.0%` | `45.0% → 47.5%` | `306.7k` |
| `qwen3-coder-next` (`nothink`) | MoE | Colab | `76.7%` / `53.3%` | `93.3%` / `64.2%` | `45.0%` | `50.0%` | `226.3k` |
| `nemotron-3.5-super-vl` (`nothink → think → search`) | Cloud API | API | `66.7% → 80.0% → 83.3%` | — | — | `40.0% → 42.5% → 60.0%` | — |
| `gemma-4-31b-it` (`nothink → think`) | `31B` | Cloud API | `43.3% → 66.7%` / `46.7%` | `90.0% → 92.5%` / `60.8%` | `27.5% → 42.5%` | `20.0% → 35.0%` | `263.8k` |
| `gpt-oss-20b` (`nothink → think`) | `20B` | Colab | `46.7% → 66.7%` / `36.7%` | `35.8% → 77.5%` / `45.0%` | `32.5% → 40.0%` | `35.0% → 40.0%` | `585.5k` |
| `orca-glm-5.3-flash` (`nothink → think`)⁵ | Cloud API | API | `66.7% → 70.0%` / `46.7%` | `88.3% → 88.3%` / `64.2%` | *0.0% (API err)* | *0.0% (API err)* | — |

<sub>¹ Evaluated in strict **Core Paper Mode** (`Option A`, `enable_tool_extensions=False`): `internal_full` `18/30` Pass / `27/30` Acc (`90.0%`, `SMC=17, BV=2, REF=11`), `BFCL v3` `72/120` Pass / `106/120` Acc (`88.3%`, `SMC=81, REF=39`), `DS-1000` `24/40` (`60.0%`, `BV=35, REF=1`), and `BigCodeBench` `14/40` (`35.0%`, `BV=36, REF=3`). On the separate multi-language benchmark (`n=17` across Rust, TypeScript/React, Dart/Flutter, HTML5, WebAssembly, JSON, OpenAPI/REST, and IFC Policy), STRATA achieved `11/17 (64.7%)` strict Pass / `17/17 (100.0%)` Acceptable.</sub><br>
<sub>² On `BigCodeBench`, STRATA safely blocked `3` tasks invoking restricted OS/process APIs (`subprocess` / directory traversal); on the `37` security-permitted tasks, pass rate is `14/37 (37.8%)` vs. `15/40 (37.5%)` for `Local 7.6B Pure`.</sub><br>
<sub>³ Heterogeneous routing (`0.6B + 7.6B`) preserves `60.0%` (`24/40`) on `DS-1000` and `35.0%` (`14/40`) on `BigCodeBench` while reducing cumulative `DS-1000` tokens from `151.1k` to `113.2k` (`-25.1%`).</sub><br>
<sub>⁴ `ReAct+SKILL.md` is reported for `internal_full` and `BFCL v3`; `RAG-SKILL.md` is reported for `DS-1000` and `BigCodeBench`.</sub><br>
<sub>⁵ `orca-glm-5.3-flash` returned empty/quota-limited responses (`0` tokens) on `DS-1000` and `BigCodeBench`.</sub>

### 2. Local Scaling (`0.6B → 7.6B`) & `DS-1000` Token-Efficiency Pareto Frontier

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig2_scaling_and_pareto_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/fig2_scaling_and_pareto_light.png">
    <img alt="Local Model Scaling and DS-1000 Token Pareto Frontier" src="docs/figures/fig2_scaling_and_pareto_light.png" width="100%">
  </picture>
</p>

### 3. Axis-by-Axis Ablations & Profile Progression (`C → D → E → O`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig3_ablations_and_profiles_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/fig3_ablations_and_profiles_light.png">
    <img alt="Axis-by-Axis Ablations and STRATA Profile Progression" src="docs/figures/fig3_ablations_and_profiles_light.png" width="100%">
  </picture>
</p>

### 4. Verification Refinement Progression & Single-GPU Resource Footprint

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig4_refinement_and_resources_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/fig4_refinement_and_resources_light.png">
    <img alt="7.6B Verification Refinement Progression and Isolated Resource Footprint" src="docs/figures/fig4_refinement_and_resources_light.png" width="100%">
  </picture>
</p>

---

## Key Empirical Findings

1. **A local `7.6B` Q4 model under STRATA beats every tested cloud/Colab frontier model on both `internal_full` and `DS-1000`:** On `internal_full` (`n=30`), `STRATA 7.6B Q4` reaches **`90.0%` Acceptable / `60.0%` Pass** — surpassing `qwen3.8-27b`, `qwen4-35b-a3b`, and search-escalated `nemotron-3.5-super-vl` (`83.3%`). On `DS-1000` (`n=40`), `STRATA 7.6B Q4` hits **`60.0%`** (`24/40`) in `151.1k` tokens (`113.2k` with heterogeneous `0.6B + 7.6B` routing, \$0 local), well ahead of `qwen4-35b-a3b` (`45.0%`, `433.4k` tok), `qwen3-coder-next` (`45.0%`, `226.3k` tok), `deepseek-v4.1-flash-sb` (`42.5%`, `435.9k` tok), `gemma-4-31b-it` (`42.5%`, `263.8k` tok), `qwen3.8-27b` (`40.0%`, `306.7k` tok), and `gpt-oss-20b` (`40.0%`, `585.5k` tok).
2. **Tiny `0.6B` and `0.8B` SLMs beat `Local 7.6B Pure` on unseen SDKs & haystacks (`internal_full`):** Under STRATA, `0.6B Q4` reaches **`60.0%` Acc / `40.0%` Pass** and `0.8B Q4` reaches **`50.0%` Acc / `33.3%` Pass** — both exceeding `Local 7.6B Pure` (`46.7%` Acc / `30.0%` Pass) on a fraction of the VRAM (`3.67–4.40 GiB`). On `BFCL v3` (`n=120`), `STRATA 7.6B Q4` hits **`88.3%` Acc**, edging out `Local 7.6B ReAct+SKILL.md` (`87.5%`).
3. **Structured composition turns retrieval into a net gain:** Whereas `RAG-SKILL.md` drops `BigCodeBench` from `37.5%` (`Pure`) to `27.5%` and stalls at `50.0%` on `DS-1000`, typed manifests + symbolic planning lift `DS-1000` by **`+10.0 pp` over `Pure`** (`60.0%` vs `50.0%`).
4. **Security-aligned open-body synthesis (`BigCodeBench`):** `STRATA 7.6B Q4` reaches **`35.0%`** (`14/40`) overall while safely blocking `3` tasks calling restricted process/filesystem APIs (`subprocess` / directory traversal); on the `37` security-permitted tasks, it matches and slightly edges `Local 7.6B Pure` (`14/37 = 37.8%` vs `15/40 = 37.5%`).
5. **Layer-1 System-One Decision Models vs. Cross-Encoder (`docs/LAYER1_DECISION_MODEL_ABLATION.md`):** On isolated Layer-1 ranking, `Valen-Decision-1.5-2B` scored **`100.0%`** / `0.9656 AUROC` (`4.3 GiB` VRAM) ahead of `jina-reranker-v3.5` (`98.3%` / `0.9544 AUROC`, **`1.2 GiB` VRAM**) and `Kev-0.8B` (`91.7%`). End-to-end inside an `8 GiB` consumer GPU alongside a `7.6B` SLM, `jina-reranker-v3.5` wins decisively on latency, VRAM co-residency, and end-to-end accuracy (`3.5%–17.6%` non-LLM overhead on closed-world suites).

---

## Scope & Theoretical Limitations

STRATA does **not** claim that every software ecosystem maps cleanly to its current formalism. Five honest theoretical boundaries apply:

1. **Higher-Order / Reactive / Callback Frameworks:** Frameworks like Flutter, React, Qt, or async event loops require Cartesian Closed Categories (closures) and algebraic effect handlers beyond first-order SMC DAGs.
2. **Aliasing & Shared Mutable Lifetime Graphs:** Full Rust borrow checking, arbitrary pointer graphs, and cyclic DOM mutation require separation logic / full linear+borrowing type theory beyond single-handle typestates.
3. **Non-Compositional Global Invariants:** Concurrency deadlocks, UI layout aesthetics, and asymptotic time/memory bounds are not captured by local morphism signatures.
4. **Runtime-Data-Dependent Dynamic Schemas:** Arbitrary untyped JSON or runtime SQL/ORM reflection cannot always be statically refined without runtime probes (`SchemaProbeSpec`).
5. **Soundness Modulo Manifest Fidelity & Neural Intent Ceiling:** Formal theorems hold assuming each `ModuleManifest` faithfully describes its runtime API; coarse `Any` annotations reduce precision, and small SLMs still make semantic intent/span errors (`v2_nl_unvague_pygame`, `BFCL` slot granularity).

---

## Quick Start

```bash
# 1. Install package + domain dependencies (Python 3.10+)
python3 -m pip install -e ".[domains]" -r requirements.txt

# 2. Download default local SLM + embedder + cross-encoder under models/
python3 scripts/download_model.py --tier default

# 3. Compile, validate, and audit the declarative universe (modules/*.json -> modules/universe.db)
python3 strata_cli.py compile --clean && python3 strata_cli.py validate && python3 strata_cli.py audit

# 4. Run interactive shell or single-shot sandboxed synthesis (Profile E)
python3 strata_cli.py shell
python3 strata_cli.py run --profile E --exec \
  'read image "input.png", convert to grayscale, apply Gaussian blur with kernel size 5 and sigma 1.5, detect Canny edges with threshold1 50 and threshold2 150, and save to "edges.png"'
```

### Reproducing Benchmarks & Figures

```bash
# Run a compact local matrix job (saves per-process CPU/RAM/VRAM/SM% telemetry)
python3 benchmarks/run_full_matrix.py --tier core --suites internal_full --models Qwen2.5-Coder-7B-Instruct-GGUF --out-dir test_logs/my_run

# Regenerate all 4 light/dark README figures (or pass --results-dirs for JSON-driven plots)
python3 scripts/generate_readme_figures.py --legacy-snapshot
```

---

## Verification & Static Audits

Every commit targeting `dev` or `main` must pass the full CI gate (`.github/workflows/ci.yml`):

```bash
python3 scripts/check_static.py                                           # Static analysis & domain-neutrality gate
python3 scripts/lint_modules.py --include-fixtures                        # 34/34 manifests (enforces explicit enum typing)
python3 scripts/audit_modules.py --strict-five-axis --strict-neutral --include-fixtures  # 4,995/4,995 5-axis slots
python3 scripts/neutralize_modules.py --check --include-fixtures          # 22/22 canonical & idempotent manifests
python3 strata_cli.py compile --clean && python3 strata_cli.py validate && python3 strata_cli.py audit
pytest tests/ -q                                                          # 518 unit & integration tests (516 passed, 2 optional skipped)
python3 test.py --profiles 0 --early-stop                                 # 34/34 Profile-0 pure symbolic matrix
```

---

## Repository Structure

```text
STRATA/
├── src/                      # Domain-agnostic core engine (planner, type system, retriever, lowerer, sandbox)
│   ├── drivers/              # Pluggable LanguageDriver backends (python, external, declarative)
│   ├── elaborator/           # Bidirectional elaboration helpers and typed-hole solvers
│   ├── frontends/            # Formal DSL parser & two-stage GBNF neural frontend
│   ├── optimization/         # Convex pairwise ranking and volume-calculus diagnostics
│   ├── pipeline/             # Refusal policy, repair router, behavioral consensus, clarification sessions
│   ├── planner/              # Constraint solver, lambda scoping, and wake-sleep MacroSchemeBank
│   ├── security/             # Policy-scoped capability grants and static enforcement
│   ├── schema_provider.py    # Declarative AssetSchemaProbeRegistry (manifest-driven format probes)
│   └── witness_synthesizer.py# Tier-2 runtime witness synthesis
├── modules/                  # 16 default declarative module manifests (compiled -> modules/universe.db)
├── schemes/                  # 20 trait-projected algebraic schemes (core_algebra.json)
├── benchmarks/               # Local matrix, telemetry, multi-language suite, cloud/Colab evals, 34-manifest fixtures
├── scripts/                  # Static checks, manifest linter/auditor/normalizer, README figure generator
├── docs/                     # Formal spec, benchmarks, ablations, roadmap, and light/dark figures/
└── tests/                    # 518 deterministic unit, soundness, fairness, and regression tests
```

---

## Documentation Index

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full benchmark results, local scaling, cloud/Colab frontier tables, and historical archives.
- **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete public catalog of empirical experiments (`E1`–`E12`, `F1`–`F7`, `J2-E1`–`J2-E4`, BigCodeBench lift ablation, and four-lever live validation) with embedded plots.
- **[docs/STRATA_FORMAL_SPEC.md](docs/STRATA_FORMAL_SPEC.md)** — Graded substructural type rules, Groupoid Core $\mathrm{Iso}(\mathcal{C})$, $\mathcal{C}_{\text{prereq}}$, Two-Layer Realization, and soundness theorems.
- **[docs/LAYER1_DECISION_MODEL_ABLATION.md](docs/LAYER1_DECISION_MODEL_ABLATION.md)** — `jina-reranker-v3.5` vs. `Laya` vs. `Kev-0.8B` vs. `Valen-Decision-1.5-2B` fair ablation.
- **[docs/STRATA_LAYER_ABLATIONS.md](docs/STRATA_LAYER_ABLATIONS.md)** — Retrieval, binder, and architectural layer ablations.
- **[docs/PHASE2_ROADMAP.md](docs/PHASE2_ROADMAP.md)** — Post-research tooling roadmap (automated universe extraction, GUI, persistent sessions).
- **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)** · **[docs/models.md](docs/models.md)** · **[docs/development.md](docs/development.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)**

---

## Citation

```bibtex
@software{strata2026,
  author  = {Nader, Matthew and Contributors},
  title   = {{STRATA}: Symbolic Topological Routing Architecture for Typed Automata},
  year    = {2026},
  version = {0.1.0-alpha},
  url     = {https://github.com/MatthewNader2/STRATA},
  note    = {Early pre-alpha category-theoretic neuro-symbolic program synthesis engine}
}
```
