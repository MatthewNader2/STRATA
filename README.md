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
5. **LNL-Inspired Two-Layer Realization & Language-Agnostic Lowering:** Open-context $\Gamma_0$ seeding and Two-Tier Gradual Verification (`CERTIFIED_SMC` closed-world SMC composition + `BOUNDARY_VERIFIED` bidirectional elaboration) backed purely by declarative `LanguageSpec` manifests (verified across Python, Rust `rustc`, and HTML5 without touching `src/`).

The synthesis kernel (`src/`) contains zero hardcoded domain, library, model names, English word sets, or magic GraphRAG score bonuses (enforced statically by [`scripts/check_static.py`](scripts/check_static.py)). It compiles the `15` default manifests (`1,284` typed morphisms, `221` carrier edges, `742` typestates) — `20` total manifests (`1,336` morphisms, `4,552` strict 5-axis slots, `26` coercions) including `5` blind SDK test fixtures (`cryopulse`, `aetheris`, `helioflux`, plus held-out `quasarfleet` and `bioreactorx`) — into `modules/universe.db` (SQLite schema v`7`), uses metadata-selected asymmetric retrieval (`jina-embeddings-v5-text-nano` + `jina-reranker-v3.5` + DAG-wide $\text{Hom}_{\mathcal{C}_{\text{coerce}}}$ feasibility + universe split-conformal $H_\varnothing$ gating at `alpha=0.05`), deterministic `llm_temperature=0.0`, a two-stage closed-loop GBNF frontend (`IntentDecomposer` + `SchemaGroundedBinder` with boolean evidence-span provenance), and executes verified derivations inside `GEVRSandbox`.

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

STRATA unifies closed-world proof-carrying synthesis (**Tier 1: `CERTIFIED_SMC`**) with open-world type-checked bidirectional elaboration (**Tier 2: `BOUNDARY_VERIFIED`**):

1. **Gradual Two-Tier Synthesis:** Closed-world pipelines assemble strictly from loaded `ModuleManifest` morphisms under Judgment 1 (`CERTIFIED_SMC`). Open-world algorithmic tasks and explicit function signatures (`Profile E`) fall back to Judgment 2 (`BOUNDARY_VERIFIED`), verifying Python bodies via bidirectional five-axis typing, typed-hole solving, dependent runtime witness checks, and retriever-assisted CEGIS.
2. **Soundness Modulo Manifest Fidelity:** Static theorems hold assuming each `ModuleManifest` accurately reflects its runtime code; misannotated slots degrade recall or refuse cleanly without hidden patches.
3. **Decidability Ceiling:** Static refinements cover a quantifier-free decidable fragment and cannot statically guard runtime data-dependent failures (e.g., singular matrices or corrupt external inputs).
4. **Neural Intent Fidelity Ceiling:** Small local backbones (`0.8B`) guarantee algebraic validity on `CERTIFIED_SMC` plans, while open-context algorithmic bodies (`BigCodeBench`) and fine-grained span extraction (`BFCL`) still scale strongly with backbone reasoning capacity (`0.8B` -> `7B`).
5. **Universe Authoring Cost:** Adopters must declare or generate accurate manifests; coarse `Any` annotations reduce static precision.
6. **Safe Prerequisite Subcategory $\mathcal{C}_{\text{prereq}}$:** Coercion search over $\mathcal{C}_{\text{coerce}}$ is lossless and polynomial; bounded prerequisite bridging (`enable_prerequisite_planning = True` by default) is strictly gated to `prerequisite_safe=True`, linear resource edges, or concrete declared typestate transitions with strict minimal-cost tie refusal.

---

## Verified Local Benchmarks (`v8_clean`, `0.8B` & `7B`, Seed `42`, \$0 Compute)

Measured on local hardware (**RTX 3070 Ti 8 GiB VRAM**, **14 GiB RAM**, **\$0 API spend**) using zero English word sets, zero magic GraphRAG floats, DAG-wide $\text{Hom}_{\mathcal{C}_{\text{coerce}}}$ reachability, `llm_context_length=8192`, and split-conformal $H_\varnothing$ calibration (`alpha=0.05`). Full tables, `v6_unified -> v7_final -> v8_clean` deltas, and Phase 8/9 archives appear in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

| Suite & Scope | Primary `0.8B` (`STRATA`) | Matched `0.8B` Baseline | `7B` Reference (`STRATA` vs. Baseline) | Key Verified Finding (`v8_clean`) |
| :--- | ---: | ---: | ---: | :--- |
| **`heldout_unseen` (`n=10`, Profile `O [RR]`)** | `7/10 (70.0%)` (`4 PASSED`, `3 REFUSED_OK`, `6 SMC`) | `2/10 (20.0%)` `[SKILL.md]` / `0/10` `[Pure]` (`v6`) | **10/10 (100.0%, `7 SMC`)** vs. `4/10` `[SKILL.md]` / `1/10` `[Pure]` (`v6`) | Unseen QuasarFleet & BioreactorX SDKs: `+60 pp` over `SKILL.md` at `7B` (`100.0%` acc) |
| **`internal_full` (`n=30`, Profile `O [RR]`)** | **24/30 (80.0%)** (`17 PASSED`, `17 SMC / 1 BV`) | — | `23/30 (76.7%, 15 SMC / 1 BV)` | `0.8B` reaches `17/30` strict `PASSED` (**+1** vs `v7`), gaining `crypto` & `v2_wrong_domain_cryo_not_loaded` |
| **`BFCL v3` (`n=120`, Profile `O [RR]`)** | **91/120 (75.8%)** (`54 PASSED`, `37/40` Irrel., `72 SMC`) | — | — | **+2** vs `v7` (`simple 26/40`, `multiple 28/40`, `irrelevance 37/40`) via `anyOf` schema normalization |
| **`DS-1000` (`n=40`, `basis_complete`, `E [RR]`)** | **6/40 (15.0%)** (`3 SMC / 29 BV / 8 REF`) | `3/40 (7.5%)` `[Pure]` | **21/40 (52.5%, `3 SMC / 34 BV`)** vs. `13/40 (32.5%)` `[Pure]` | `0.8B` doubles `Pure` (**+7.5 pp**); `7B` beats `Pure` by **+20.0 pp** with only `3` refusals |
| **`BigCodeBench` (`n=40`, `basis_complete`, `E [RR]`)** | `0/40 (0.0%)` (`0 SMC / 34 BV / 6 REF`) | **2/40 (5.0%)** `[Pure]` | `11/40 (27.5%, 0 SMC / 37 BV)` vs. **16/40 (40.0%)** `[Pure]` | Only `3` refusals at `7B` (fixes `BigCodeBench_38`); remaining failures are J2 function-body logic |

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

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — `v8_clean` Two-Tier STRATA results, `heldout_unseen`, `v6_unified -> v7_final -> v8_clean` deltas, & Phase 8/9 archives.
- [docs/STRATA_FORMAL_SPEC.md](docs/STRATA_FORMAL_SPEC.md) — Substructural type rules, Groupoid Core $\mathrm{Iso}(\mathcal{C})$, $\mathcal{C}_{\text{prereq}}$, Two-Layer Realization, & Theorems 1–6.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — Artifact evaluation, CPU static gates (`154` pytest tests) & local GPU commands.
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
