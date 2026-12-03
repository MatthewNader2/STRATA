<div align="center">

# STRATA (`0.1.0-alpha`)

*Type-directed neuro-symbolic program synthesis via a graded substructural type system and resource-aware Symmetric Monoidal Category planner.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)
[![Pre-Alpha: 0.1.0-alpha](https://img.shields.io/badge/release-0.1.0--alpha-orange?style=flat-square)](pyproject.toml)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue?style=flat-square)](LICENSE)

[Benchmarks & Failure Taxonomy](docs/BENCHMARKS.md) · [Formal Spec](docs/STRATA_FORMAL_SPEC.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Remediation Plan](docs/MASTER_REMEDIATION_PLAN.md) · [Models & Profiles](docs/models.md)

</div>

---

## Overview

**STRATA** (*Symbolic Topological Routing Architecture for Typed Automata*, Pre-Alpha `0.1.0-alpha`) replaces open-ended code guessing with **proof-carrying composition over hot-swappable JSON module manifests** (`modules/*.json`) paired with a compact local SLM (`qwen3.5-0.8b-instruct` `0.8B` primary backbone, or optional `1.5B` / `7B` references).

Every [`MorphismSpec`](src/schema.py) declares a 5-axis [`SlotSpec`](src/schema.py) contract $\mathcal{T} = \langle \tau, \rho, (\sigma, \mu), \varphi \rangle$ spanning:
1. **Carrier Poset, Functors & Variance ($\tau$):** Multi-parent carrier DAG, constructor variance (`+`, `-`, `=`), union subtyping, cross-slot single-environment unification, covariant unary container endofunctor lifting (`fmap`), and declarative `FormatSpec` / `FilePath <: str` typing.
2. **Strict Symbolic Layouts ($\rho$):** Explicit distinction between `rank_polymorphic=True` and unconstrained `rank=None`, plus non-linear symbolic shape unification.
3. **Qualified Typestates, Groupoid Core & Linear/Ambient Lifetimes ($(\sigma, \mu)$):** Module-namespaced typestate DAGs, Groupoid Core $\mathrm{Iso}(\mathcal{C})$ algebraic round-trip cancellation, Unit codomains (`{}`) for pure sinks, `acquire` / `borrow` / `release` handle tracking (`BorrowDAG`), and global singleton `AmbientEffectSpec` capabilities.
4. **Tri-Valued Refinements & Unit Algebra ($\varphi$):** Decidable interval/parity/enum/qualifier checking returning `(SAT | UNSAT | UNDECIDED)`, compile-time $\bot$ rejection, and scalar unit conversion (`UnitAlgebra`).
5. **Benton's LNL Adjunction $F \dashv G$ & Language-Agnostic Lowering:** Open-context $\Gamma_0$ seeding and Closed-Monoidal `LambdaTerm` synthesis backed purely by declarative `LanguageSpec` manifests (verified across Python, Rust `rustc`, and HTML5 without touching `src/`).

The synthesis kernel (`src/`) contains zero hardcoded domain, library, or model names (enforced statically by [`scripts/check_static.py`](scripts/check_static.py)). It compiles the `15` default manifests (`1,037` typed morphisms, `22` verified cross-domain coercions) — `18` total manifests (`1,072` morphisms, `3,663` strict 5-axis slots) including `3` blind SDK test fixtures — into `modules/universe.db` (SQLite schema v`7`), uses metadata-selected asymmetric retrieval (`jina-embeddings-v5-text-nano` + `jina-reranker-v3.5` + calibrated $H_\varnothing$ / corpus-IDF lexical gating), a two-stage closed-loop GBNF frontend (`IntentDecomposer` + `SchemaGroundedBinder`), and executes verified derivations inside `GEVRSandbox`.

```mermaid
flowchart LR
    P["Prompt (DSL or NL)"] --> D["IntentDecomposer + Hybrid H0 Retriever"]
    D --> G["SchemaGroundedBinder (Closed-Loop GBNF)"]
    G --> C["CategoricalPlanner (SMC + Linear/Ambient + Coercions)"]
    C --> L["DerivationLowerer (LanguageSpec)"]
    L --> S["GEVRSandbox Verification"]
```

---

## Scope & Known Limitations (Peer-Review Summary)

STRATA is an explicit **closed-world algebraic synthesizer**, not a drop-in unconstrained Python autocomplete engine:

1. **Closed-World Morphism Basis:** Synthesizes compositions solely from loaded `ModuleManifest` morphisms (plus `BranchTerm`/`LoopTerm`). General imperative tasks lacking primitives (`DS-1000`, `BigCodeBench`) fail cleanly via refusal (`0/40`) rather than inventing unverified code.
2. **Soundness Modulo Manifest Fidelity:** Static theorems hold assuming each `ModuleManifest` accurately reflects its runtime code; misannotated slots degrade recall or fail cleanly without hidden patches (`FilePath <: str` subtyping in Phase 8.2 recovers `6/9 (66.7%)` on blind `helioflux.json` at `7B`).
3. **Decidability Ceiling:** Static refinements cover a quantifier-free decidable fragment and cannot statically guard runtime data-dependent failures (e.g., singular matrices or corrupt external inputs).
4. **Neural Intent Fidelity Ceiling:** Small local backbones (`0.8B`) guarantee algebraic validity when a plan succeeds, but still misclassify subtle phrasing — e.g., over-triggering `OUT_OF_UNIVERSE` on terse single-step BFCL queries (`33.8%` overall / `18.3%` Synthesizable Recall at `0.8B` vs. `58.8%` / `56.7%` at `7B`) and on vague NL prompts.
5. **Universe Authoring Cost:** Adopters must declare or generate accurate manifests; coarse `Any` annotations reduce static precision.
6. **Stateful Prerequisite Search Complexity:** Pure lossless coercion search over $\mathcal{C}_{\text{coerce}}$ is polynomial, whereas general prerequisite synthesis is PSPACE-hard and gated (`enable_prerequisite_planning = False` by default).

---

## Verified Local Benchmarks (`0.8B` Primary + `7B` Scale Reference, \$0 Compute)

All results below were measured on local hardware (**RTX 3070 Ti 8 GiB VRAM**, **14 GiB RAM**, **\$0 API spend**) **after freezing `src/` and `modules/`**. Unsound crashes or out-of-basis refusals are **never** scored as passes. Full tables, 95% Wilson CIs, paired McNemar exact tests, and failure-case taxonomies appear in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

| Suite & Scope | Primary `0.8B` (`STRATA Profile E [RR]`) | Matched `0.8B` Best Baseline | `7B` Reference (`STRATA` vs. Best Baseline) | Key Verified Finding |
| :--- | ---: | ---: | ---: | :--- |
| **`internal_full` (`N=30 × 3` seeds)** | **43.3%** (`48.1%` Bal. Acc, `10.0%` viol.) | `30.0%` `[ReAct-3T]` (`39.4%` Bal. Acc, `23.3%` viol.) | `60.0%` (**69.0%** Bal. Acc, **3.3%** viol.) vs. `66.7%` `[ReAct-3T]` (`6.7%` viol.) | Highest `0.8B` accuracy, `100%` `v2_haystack`, `helioflux` `66.7%` at `7B`, `2.3x`–`4x` lower soundness violations |
| **BFCL v3 (`N=80 × 3` seeds)** | **33.8%** (**80.0%** Irrelevance, `18.3%` SynRec, **5.0%** viol.) | `27.5%` `[SKILL.md]` (`25.0%` Irrelevance, `28.3%` SynRec, `18.8%` viol.) | `58.8%` (`60.9%` Bal. Acc, `56.7%` SynRec) vs. **87.5%** `[SKILL.md]` ($p = 6\times 10^{-6}$) | STRATA `0.8B` beats matched `0.8B [SKILL.md]` in Acceptable & Bal. Acc while keeping `80.0%` irrelevance refusal |
| **DS-1000 `in_domain` (`N=40`, Seed `42`)** | `0/40 (0.0%)` (`0.0%` viol.) | **4/40 (10.0%)** `[Pure]` | `0/40 (0.0%)` vs. **11/40 (27.5%)** `[Pure]` / `[RAG-SKILL.md]` | $\Gamma_0$ drops `MISSING_EXTERNAL_ASSET` `21->4`; open-world Python idioms refuse cleanly as `OUT_OF_BASIS_REFUSAL` |
| **BigCodeBench `in_domain` (`N=40`, Seed `42`)** | `0/40 (0.0%)` (`0.0%` viol.) | **2/40 (5.0%)** `[Pure]` / `[RAG-SKILL.md]` | `0/40 (0.0%)` vs. **16/40 (40.0%)** `[Pure]` | `LambdaTerm` drops `MISSING_EXTERNAL_ASSET` `13->4` (`7B`); refuses unmodeled Python helpers with `0%` hallucinations |
| **Symbolic Ablations (Profile `0`, `N=14`)** | **14/14 (100.0%, `0.0%` viol.)** | — | — | Dropping Linear/Ambient causes `21.4%` viol.; Refinements `14.3%`; Coercions `66.7%` SynRec; Typestates `7.1%` |
| **Neural Ablations (`v2_expanded`, `N=19`)** | **12/19 (63.2%)** (`66.7%` SynRec) | — | **16/19 (84.2%)** (`83.3%` SynRec) | Removing Schema Grounding crashes SynRec (`16.7%` `0.8B`, `25.0%` `7B`); removing $H_\varnothing$ drops `v2_wrong_domain` to `0/2` |

```mermaid
xychart-beta horizontal
    title "Phase 8/9 Internal Full Balanced Accuracy across 0.8B and 7B Arms (%)"
    x-axis ["STRATA Profile E 7B", "ReAct-3T 7B", "RAG-SKILL.md 7B", "SKILL.md 7B", "Pure 7B", "STRATA Profile E 0.8B", "ReAct-3T 0.8B", "SKILL.md 0.8B", "RAG-SKILL.md 0.8B", "Pure 0.8B"]
    y-axis "Balanced Accuracy (%)" 0 --> 100
    bar [69.0, 63.3, 61.2, 61.2, 50.9, 48.1, 39.4, 37.2, 25.1, 8.7]
```

---

## Quick Start

```bash
# Install package + domain dependencies (Python 3.10+)
python3 -m pip install -e ".[domains]" -r requirements.txt

# Optional: download 0.8B GGUF model + nano embedder + cross-encoder under models/
python3 scripts/download_model.py --tier default

# Compile and validate domain universe (modules/*.json -> modules/universe.db, SQLite v7)
python3 strata_cli.py compile --clean && python3 strata_cli.py validate && python3 strata_cli.py audit

# Launch interactive studio or run single-shot sandboxed synthesis (Profile E)
python3 strata_cli.py shell
python3 strata_cli.py run --profile E --exec \
  'read image "input.png", convert to grayscale, apply Gaussian blur with kernel size 5 and sigma 1.5, detect Canny edges with threshold1 50 and threshold2 150, and save to "edges.png"'
```

---

## Verification & Audits

```bash
python3 scripts/check_static.py
python3 scripts/lint_modules.py --include-fixtures
python3 scripts/audit_modules.py --strict-five-axis --strict-neutral --include-fixtures
python3 scripts/neutralize_modules.py --check --include-fixtures
python3 -m pytest tests/ -v
python3 test.py --profiles 0 --early-stop
```

## Documentation & Citation

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Phase 8/9 verified metrics, 95% Wilson CIs, McNemar tests, ablations & failure taxonomy.
- [docs/STRATA_FORMAL_SPEC.md](docs/STRATA_FORMAL_SPEC.md) — Substructural type rules, Groupoid Core $\mathrm{Iso}(\mathcal{C})$, `fmap`, LNL $F \dashv G$, & Theorems 1–4.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — Artifact evaluation, CPU static gates (`70` pytest tests) & local GPU commands.
- [docs/MASTER_REMEDIATION_PLAN.md](docs/MASTER_REMEDIATION_PLAN.md) — Full Phase 0–9 remediation & extension audit trail.
- [docs/development.md](docs/development.md) · [docs/models.md](docs/models.md) · [docs/FUTURE_ROADMAP.md](docs/FUTURE_ROADMAP.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

```bibtex
@software{strata2026,
  author = {Nader, Matthew and Contributors},
  title = {{STRATA}: Symbolic Topological Routing Architecture for Typed Automata},
  year = {2026},
  version = {0.1.0-alpha},
  url = {https://github.com/MatthewNader2/STRATA},
  note = {Category-theoretic neuro-symbolic program synthesis engine (Pre-Alpha)}
}
```
