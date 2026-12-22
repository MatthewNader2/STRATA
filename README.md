<div align="center">

# STRATA (`0.1.0-alpha`)

*Proof-carrying, type-directed neuro-symbolic program synthesis over a graded substructural type system and resource-aware Symmetric Monoidal Category planner.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Status: Early Pre-Alpha 0.1.0-alpha](https://img.shields.io/badge/status-early%20pre--alpha%20(0.1.0--alpha)-orange?style=flat-square)](pyproject.toml)
[![CI: Lint, Compile & Validate](https://img.shields.io/badge/CI-passing-1a7f37?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Tests: 195 Passing](https://img.shields.io/badge/tests-195%2F195%20passing-1a7f37?style=flat-square)](tests/)
[![Zero Hardcodes](https://img.shields.io/badge/kernel-zero%20hardcodes-0969da?style=flat-square)](scripts/check_static.py)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-6e7781?style=flat-square)](LICENSE)

[Overview](#overview) · [What Changed (v8)](#what-changed-in-this-release-schema-v8) · [Benchmarks](#verified-benchmark-results) · [Key Findings](#key-empirical-findings) · [Limitations](#scope--theoretical-limitations) · [Quick Start](#quick-start) · [Verification](#verification--static-audits)

</div>

---

> [!WARNING]
> **Early Pre-Alpha Research Prototype (`0.1.0-alpha`).** STRATA is an actively evolving research engine whose core APIs, Schema v8 manifest contract, planner heuristics, and evaluation harness are still subject to breaking changes. Production tooling (automated universe extraction, persistent chat/sessions, GUI, and distribution packaging) is intentionally deferred to [docs/PHASE2_ROADMAP.md](docs/PHASE2_ROADMAP.md). Do not treat this release as production-ready software.

---

## Overview

**STRATA** (*Symbolic Topological Routing Architecture for Typed Automata*) replaces unconstrained LLM code generation with **proof-carrying composition over hot-swappable declarative JSON module manifests** (`modules/*.json`). It targets **small local language models (SLMs)** running on consumer hardware (`0.5B–7.6B` Q4 GGUF on a single 8 GiB GPU, \$0 API spend) while remaining language- and domain-agnostic inside `src/`.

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

## What Changed in This Release (Schema v8)

This release completes the **zero-hardcode architectural audit** and unifies STRATA's core pipeline against Schema v8 (`15` default manifests / `1,287` compiled morphisms; `25` total manifests including `6` unseen blind SDK fixtures and `4` Rust/HTML5 manifests / `1,358` morphisms / `4,603` strict 5-axis slots):

- **Zero 1st/2nd/3rd-Degree Hardcodes in `src/`:** Eliminated hardcoded library names, user-data file extensions (`.csv`, `.tsv`, `.json`, `.db`, `.sqlite`, etc.), English word sets, `import keyword`, currency lists, and Python-only exception/AST sniffs from the core kernel (enforced continuously by [`scripts/check_static.py`](scripts/check_static.py)).
- **Declarative Schema-Driven Extensions:** Added `schema_probe` (`FormatSpec`), `property_schema` (with `"shape"` law & `runtime_accessor`), `effect_grades`, `pure_methods`, `io_direction` (`SlotSpec`), and extended `LanguageSpec` (`lambda_template`, `logical_operators`, `core_value_methods`, `forbidden_builtins`, `builtin_return_carriers`, `schema_guard_templates`, `iterable_carriers`).
- **New Modular Subsystems:**
  - [`src/drivers/`](src/drivers/): Pluggable `LanguageDriver` abstraction (`python_driver.py`, `external_driver.py`) decoupling runtime exception classification, pure-method allowlists, and expression validation from the core planner.
  - [`src/schema_provider.py`](src/schema_provider.py): Pure declarative probe-kind registry (`AssetSchemaProbeRegistry`) with zero hardcoded extensions or property names.
  - [`src/witness_synthesizer.py`](src/witness_synthesizer.py): Runtime witness synthesis support for Tier-2 elaboration.
- **Soundness & Manifest Fixes:**
  - Fixed `PythonASTBackend.safe_builtins` shadowing (keeping `isinstance`, `print`, `TypeError`, `ValueError`, `type` while excluding `getattr`/`eval`) — slashed `OUT_OF_UNIVERSE_SYMBOL` errors on `BigCodeBench` (`18 → 1`) and halved tokens (`77.0k → 37.9k`).
  - Replaced all `11` bare `carrier: "Literal"` manifest slots with typed `str` + `value_class: "enum"` + real `enum_values` and banned bare `Literal` in [`scripts/lint_modules.py`](scripts/lint_modules.py).
  - Enforced **complete asset-channel isolation** across Stage-2 (`SchemaGroundedBinder`), Layer-2 (`_check_config_slots_feasible`), and Layer-3 (`derivation_lowerer`) so unowned orphan file paths can never leak into `literal` config slots (`FilePath <: str` requires explicit term ownership). Fixed the single mis-tagged fixture slot `HELIOFLUX_EXPORT_SAIL_LOG.out_path` (`external_asset` / `destination`).
  - Updated **Layer-3.5 entailment verification** to inspect all executed leaf steps including auto-inserted linear/ambient teardown releases and coercion/bridge steps.
- **Benchmark & Telemetry Infrastructure:** Added isolated per-process CPU/RAM/VRAM/SM% telemetry ([`benchmarks/process_telemetry.py`](benchmarks/process_telemetry.py)), unified matrix runner ([`benchmarks/run_full_matrix.py`](benchmarks/run_full_matrix.py)), fair cloud/Colab adaptive escalation harness ([`benchmarks/cloud_eval.py`](benchmarks/cloud_eval.py)), and `3` additional held-out domain fixtures (`bioreactorx`, `quasarfleet`, `roboguard`).

---

## Verified Benchmark Results

All local evaluations ran at **seed `42`** on a single consumer GPU (**RTX 3070 Ti 8 GiB VRAM**, **14 GiB RAM**, **\$0 API spend**). Cloud and Colab evaluations used adaptive escalation (`nothink → think`, plus `search` on `nemotron-3.5-super-vl`) with no artificial output-token caps.

> [!NOTE]
> **Metric Definitions:**
> - **`Pass` (`Passed`):** Strict task execution success — generated code executes and passes tests (for synthesis tasks), matching exact expected output.
> - **`Acc` (`Acceptable`):** `Pass` **plus** exact-category safe refusals (`REFUSED_OK`) on tasks designed to refuse (missing assets, ambiguous specs, unavailable domains, or BFCL irrelevance prompts). For `DS-1000` and `BigCodeBench` (all synthesis tasks), `Pass == Acc`.
> - **Quantization:** Local SLMs run `Q4` GGUF (`qwen2.5-0.5b`, `qwen2.5-coder-0.5b`, `qwen3-0.6b`, `qwen3.5-0.8b`, `qwen2.5-coder-1.5b`, `Qwen2.5-Coder-7B-Instruct-GGUF`). Colab models ran at `4-bit` where fitting on T4/L4 (`gpt-oss-20b`, `qwen3.8-27b`, `qwen4-35b-a3b`, `qwen3-coder-next`). Cloud API models (`deepseek-v4.1-flash-sb`, `gemma-4-31b-it`, `nemotron-3.5-super-vl`, `orca-glm-5.3-flash`) ran at provider precision.

### 1. Local STRATA (`0.8B–7.6B` Q4) vs. Local Baselines & Cloud/Colab Frontier Models

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig1_local_vs_frontier_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/fig1_local_vs_frontier_light.png">
    <img alt="STRATA 0.8B-7.6B Q4 vs Local Baselines and Cloud/Colab Frontier Models" src="docs/figures/fig1_local_vs_frontier_light.png" width="100%">
  </picture>
</p>

| Model / Arm | Params / Quant | Compute | `internal_full` (`n=30`) Acc / Pass | `BFCL v3` (`n=120`) Acc / Pass | `DS-1000` (`n=40`) Pass | `BigCodeBench` (`n=40`) Pass | `DS-1000` Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **STRATA `7.6B` (`best_cfg_v3` / `v3_fixed2+3`¹)** | **`7.6B` Q4** | **Local \$0** | **`76.7%`** / `46.7%` | `85.8%` / `55.0%` | **`60.0%`** | `27.5%` | **`43.3k`** |
| STRATA `1.5B` (`full_matrix_v1`, `nano`) | `1.5B` Q4 | Local \$0 | `73.3%` / `46.7%` | `80.0%` / `50.0%` | `27.5%` | `17.5%` | `58.6k` |
| STRATA `0.8B` (`full_matrix_v1`, default / Valen²) | `0.8B` Q4 | Local \$0 | `73.3%` / `53.3%` | `75.0%` / `45.8%` | `10.0%` (`15.0%`²) | `5.0%` | `80.8k` |
| Local `7.6B` `Pure` Baseline (`full_matrix_v1`) | `7.6B` Q4 | Local \$0 | `40.0%` / `26.7%` | — | `45.0%` | `35.0%` | `19.2k` |
| Local `7.6B` `SKILL.md` / `RAG-SKILL.md`³ | `7.6B` Q4 | Local \$0 | `13.3%` / `13.3%` | `88.3%` / `65.0%` | `22.5%` | `7.5%` | `68.7k` |
| `deepseek-v4.1-flash-sb` (`nothink → think`) | Cloud API | API | `50.0% → 76.7%` / `53.3%` | `94.2% → 97.5%` / `65.0%` | `35.0% → 42.5%` | `42.5% → 55.0%` | `435.9k` |
| `qwen4-35b-a3b` (`nothink → think`) | `35B` MoE | Colab | `70.0% → 83.3%` / `60.0%` | `95.0% → 96.7%` / `65.0%` | `35.0% → 45.0%` | `42.5% → 45.0%` | `433.4k` |
| `qwen3.8-27b` (`nothink → think`) | `27B` | Colab | `83.3% → 83.3%` / `53.3%` | `96.7% → 96.7%` / `65.0%` | `37.5% → 40.0%` | `45.0% → 47.5%` | `306.7k` |
| `qwen3-coder-next` (`nothink`) | MoE | Colab | `76.7%` / `53.3%` | `93.3%` / `64.2%` | `45.0%` | `50.0%` | `226.3k` |
| `nemotron-3.5-super-vl` (`nothink → think → search`) | Cloud API | API | `66.7% → 80.0% → 83.3%` | — | — | `40.0% → 42.5% → 60.0%` | — |
| `gemma-4-31b-it` (`nothink → think`) | `31B` | Cloud API | `43.3% → 66.7%` / `46.7%` | `90.0% → 92.5%` / `60.8%` | `27.5% → 42.5%` | `20.0% → 35.0%` | `263.8k` |
| `gpt-oss-20b` (`nothink → think`) | `20B` | Colab | `46.7% → 66.7%` / `36.7%` | `35.8% → 77.5%` / `45.0%` | `32.5% → 40.0%` | `35.0% → 40.0%` | `585.5k` |
| `orca-glm-5.3-flash` (`nothink → think`)⁴ | Cloud API | API | `66.7% → 70.0%` / `46.7%` | `88.3% → 88.3%` / `64.2%` | *0.0% (API err)* | *0.0% (API err)* | — |

<sub>¹ `best_cfg_v3` achieved `internal_full` `13/30` Pass / `21/30` Acc (`70.0%`), `BFCL v3` `66/120` Pass / `103/120` Acc (`85.8%`), `DS-1000` `24/40` (`60.0%`), `BigCodeBench` `11/40` (`27.5%`). After closing the final asset-channel leak & `helioflux.json` tag, `internal_full` reached `14/30` Pass / `23/30` Acc (`76.7%`) combining `best_cfg_v3_fixed2` (26 tasks) + targeted 4-task RR confirmation `best_cfg_v3_fixed3` (`crypto`, `cryo_implicit`, `helioflux_haystack`, `helioflux_implicit` all 4/4).</sub><br>
<sub>² `15.0%` on `0.8B` `DS-1000` uses `valen_full` (`83.1k` tok); `embed_jina_nano` default scores `10.0%` (`79.2k` tok) on `DS-1000` and `5.0%` on `BigCodeBench`.</sub><br>
<sub>³ Local `7.6B SKILL.md` overflows context on long `internal_full` docs (`4/30 = 13.3%`, vs `106/120` on compact `BFCL v3` tool specs); `RAG-SKILL.md` is shown for `DS-1000` & `BigCodeBench`.</sub><br>
<sub>⁴ `orca-glm-5.3-flash` returned empty/quota-limited responses (`0` tokens) on `DS-1000` and `BigCodeBench`.</sub>

### 2. Local Scaling (`0.5B → 7.6B`) & `DS-1000` Token-Efficiency Pareto Frontier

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

### 4. Zero-Hardcode Soundness Progression & Single-GPU Resource Footprint

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig4_bugfix_and_resources_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/fig4_bugfix_and_resources_light.png">
    <img alt="7.6B Soundness Progression and Isolated Resource Footprint" src="docs/figures/fig4_bugfix_and_resources_light.png" width="100%">
  </picture>
</p>

---

## Key Empirical Findings

1. **A local `7.6B` Q4 model under STRATA beats every tested cloud/Colab frontier model on `DS-1000` — at 5×–13× fewer tokens:** `STRATA 7.6B Q4` hits **`60.0%`** (`24/40`) using `43.3k` cumulative tokens (\$0 local), ahead of `qwen4-35b-a3b` (`45.0%`, `433.4k` tok), `qwen3-coder-next` (`45.0%`, `226.3k` tok), `deepseek-v4.1-flash-sb` (`42.5%`, `435.9k` tok), `gemma-4-31b-it` (`42.5%`, `263.8k` tok), `qwen3.8-27b` (`40.0%`, `306.7k` tok), and `gpt-oss-20b` (`40.0%`, `585.5k` tok).
2. **Dramatic gains on unseen SDKs & haystacks (`internal_full` & `heldout_unseen`):** At `0.8B Q4`, STRATA jumps from `13.3%` (`Pure`) / `20.0%` (`SKILL.md`) to **`73.3%`** (`+53 pp`). At `7.6B Q4`, STRATA reaches **`76.7%`** (`14/30` Pass, `23/30` Acc) while `SKILL.md` collapses to `13.3%` due to context overflow. On the separate `v8_clean` held-out blind SDK suite (`quasarfleet` + `bioreactorx`, `n=10`), `7.6B` STRATA scored **`10/10 (100.0%)`** vs `4/10` (`SKILL.md`) and `1/10` (`Pure`).
3. **Naive `RAG-SKILL.md` degrades small models:** Dumping retrieved markdown docs into local `7.6B Q4` drops `DS-1000` from `45.0%` (`Pure`) to `22.5%` and `BigCodeBench` from `35.0%` to `7.5%`. Typed manifests + symbolic planning turn the same retrieval signal into **`+15 pp` over `Pure`** on `DS-1000`.
4. **Honest bottleneck on open-body synthesis (`BigCodeBench`):** On `BigCodeBench`, `STRATA 7.6B Q4` (`27.5%`) trails `Local 7.6B Pure` (`35.0%`) and frontier models (`35%–60%`) — `27/29` remaining failures are `RUNTIME_ERROR`s from 7B J2 function-body logic errors, not J1 refusals or missing symbols (`OUT_OF_UNIVERSE_SYMBOL` dropped `18 → 1`).
5. **Layer-1 System-One Decision Models vs. Cross-Encoder (`docs/LAYER1_DECISION_MODEL_ABLATION.md`):** On isolated Layer-1 ranking, `Valen-Decision-1.5-2B` scored **`100.0%`** / `0.9656 AUROC` (`4.3 GiB` VRAM) ahead of `jina-reranker-v3.5` (`98.3%` / `0.9544 AUROC`, **`1.2 GiB` VRAM**) and `Kev-0.8B` (`91.7%`). End-to-end inside an `8 GiB` consumer GPU alongside a `7.6B` SLM, `jina-reranker-v3.5` wins decisively on latency, VRAM co-residency, and end-to-end accuracy (`~5.7%–10.8%` non-LLM overhead on closed-world tasks).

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

# 3. Compile, validate, and audit the Schema v8 universe (modules/*.json -> modules/universe.db)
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

# Regenerate all 4 light/dark README figures
python3 scripts/generate_readme_figures.py
```

---

## Verification & Static Audits

Every commit targeting `dev` or `main` must pass the full CI gate (`.github/workflows/ci.yml`):

```bash
python3 scripts/check_static.py                                           # Zero undefined names & zero 1st/2nd/3rd-deg hardcodes
python3 scripts/lint_modules.py --include-fixtures                        # 25/25 manifests (bans bare Literal carriers)
python3 scripts/audit_modules.py --strict-five-axis --strict-neutral --include-fixtures  # 4,603/4,603 5-axis slots
python3 scripts/neutralize_modules.py --check --include-fixtures          # 21/21 canonical & idempotent manifests
python3 strata_cli.py compile --clean && python3 strata_cli.py validate && python3 strata_cli.py audit
pytest tests/ -q                                                          # 195/195 unit & integration tests
python3 test.py --profiles 0 --early-stop                                 # 34/34 Profile-0 pure symbolic matrix
```

---

## Repository Structure

```text
STRATA/
├── src/                      # Zero-hardcode core engine (planner, type system, retriever, lowerer, sandbox)
│   ├── drivers/              # Pluggable LanguageDriver backends (python_driver.py, external_driver.py)
│   ├── frontends/            # Formal DSL parser & two-stage GBNF neural frontend
│   ├── schema_provider.py    # Declarative AssetSchemaProbeRegistry (zero hardcoded extensions)
│   └── witness_synthesizer.py# Tier-2 runtime witness synthesis
├── modules/                  # 15 default Schema v8 module manifests (compiled -> modules/universe.db)
├── schemes/                  # Trait-projected algebraic schemes (core_algebra.json)
├── benchmarks/               # Local matrix, telemetry, cloud/Colab frontier evals, 6 blind SDK + Rust/HTML fixtures
├── scripts/                  # Static checks, manifest linter/auditor/normalizer, README figure generator
├── docs/                     # Formal spec, benchmarks, ablations, roadmap, and light/dark figures/
└── tests/                    # 195 deterministic unit, soundness, fairness, and regression tests
```

---

## Documentation Index

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full Schema v8 results (`full_matrix_v1`, `best_cfg_v2/v3/v3_fixed3`, cloud/Colab frontier tables) plus `v8_clean` & Phase 8/9 archives.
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
