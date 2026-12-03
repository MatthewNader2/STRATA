# STRATA (`0.1.0-alpha`) Benchmarks & Evaluation Guide

Complete verified Phase 8/9 methodology, matched **\$0 local compute** comparisons (leading with primary `0.8B` `qwen3.5-0.8b-instruct` + `jina-embeddings-v5-text-nano` + `jina-reranker-v3.5`, alongside `Qwen2.5-Coder-7B-Instruct-GGUF` scale reference), external public benchmarks (**BFCL v3**, **filtered `--filter-mode in_domain` DS-1000** & **BigCodeBench-Instruct**), axis-by-axis ablations, multi-language Rust + HTML5 verification, and empirical failure-case taxonomy.

> [!IMPORTANT]
> **Frozen Engine Integrity:** All files under [`src/`](../src/) and [`modules/`](../modules/) were frozen after Phase 8 (`8.1`–`8.5`) and Phase 9 (`9.1`–`9.4`) completion and CPU CI verification (`70/70` pytest tests, `18/18` linted manifests, `3,663/3,663` 5-axis slots). Every benchmark run below ran strictly against that frozen engine on local hardware (**RTX 3070 Ti Laptop GPU 8 GiB VRAM**, **14 GiB host RAM**, **\$0 budget**).

Jump to: [Protocol & Anti-Confound Controls](#protocol--anti-confound-controls) · [Internal Full & 3 Blind SDKs](#1-internal-full-suite--3-blind-sdks-n--30--3-seeds) · [BFCL v3](#2-external-neutral-benchmark-bfcl-v3-n--80--3-seeds) · [In-Domain DS-1000 & BigCodeBench](#3-external-neutral-benchmarks-in-domain-ds-1000-n--40--bigcodebench-n--40) · [Axis-by-Axis Ablations](#4-axis-by-axis-ablation-study-phase-89) · [Failure-Case Taxonomy](#5-failure-case-taxonomy--empirical-evidence-of-limitations) · [Reproducibility](#reproduce-locally)

---

## Protocol & Anti-Confound Controls

Every evaluation arm follows strict benchmark hygiene enforced across [`benchmarks/`](../benchmarks/):

- **Primary Model vs. Scale Reference:** Primary comparisons pair **STRATA Profile E [RR]** (`qwen3.5-0.8b-instruct` `0.8B` + `jina-embeddings-v5-text-nano` + `jina-reranker-v3.5`) directly against matched `0.8B` baselines (`RAG-SKILL.md` also using `jina-embeddings-v5-text-nano`). `Qwen2.5-Coder-7B-Instruct-GGUF` (`7.6B`) serves as the `10x` local scale reference.
- **Equalized Baseline Regimes (`benchmarks/skill_docs.py`):**
  - `Pure`: Zero repository/SDK docs; parametric weights only.
  - `SKILL.md`: Compact formatted module documentation matching STRATA's universe signatures (preserving `Imports:`).
  - `RAG-SKILL.md`: Matched hybrid `MorphismRetriever` (`jina-embeddings-v5-text-nano` + BM25, `top_k=12`) formatted into doc blocks.
  - `ReAct-SKILL.md-3T`: Up to `3` zero-oracle stderr feedback turns over `SKILL.md`.
- **Dynamic In-Domain Benchmark Filtering (`benchmarks/domain_coverage.py`):** External suites support `--filter-mode in_domain`, partitioning official datasets cleanly without hardcoded library lists (`742/1000` DS-1000 and `79/300` BigCodeBench rows where all required imports exist in loaded `modules/*.json`, logging missing future domains in [`future_domain_expansion.md`](benchmarks/future_domain_expansion.md)).
- **Zero-Oracle Open-Context & Function Extraction (`Phase 9.3`):** DS-1000 uses deterministic AST extraction over public `prompt` / `code_context` setup bindings (`Gamma_0`) and BigCodeBench uses AST signature extraction over public `code_prompt` (`LambdaTerm`), never inspecting `reference_code`, `canonical_solution`, or `test`.
- **No Unsound Refusal Inflation & Hardened Confinement:** Out-of-basis refusals (`OUT_OF_BASIS_REFUSAL`), `SLM_COMPILE_ERROR`, or `UNCLOSED_RESOURCE` are **never** scored as passes. Untrusted child execution runs inside `run_confined_python_script` (`RLIMIT_AS=3072 MB`, single-thread BLAS/OMP, process-group cleanup).

---

## 1. Internal Full Suite + 3 Blind SDKs (`internal_full`, `N = 30` × 3 Seeds = 90 Trials)

Evaluates `30` tasks spanning NL pipelines (`v2_nl_core`), explicit library disambiguation (`v2_domain_spec`), out-of-domain traps (`v2_wrong_domain`), two established blind SDKs (`cryopulse`, `aetheris`, including `1K+`-op haystacks `v2_haystack`), the post-freeze 3rd blind SDK (`helioflux`), plus open-world algorithmic/control-flow/crypto tasks (`core8`, `user_real`, `boundary`, `cryo_implicit`, `aetheris_implicit`).

### Primary `0.8B` & `7B` Comparison (`internal_full`, Seeds `42, 43, 44`)

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Wall (s) | Tokens | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **STRATA Profile E [RR] (`0.8B`)** | **0.8** | 30 (3s) | **27/90 (30.0%)** | **39/90 (43.3% ±0.0%, [27.4-60.8%])** | **48.1%** | **39.1% [22.2-59.2%]** | **57.1% [25.0-84.2%]** | **75.0%** | **51.4%** | **57.1%** | **10.0%** | 7.7s | **218,058** | 3.0 GiB |
| `qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T]` | 0.8 | 30 (3s) | 15/90 (16.7%) | 27/90 (30.0% ±0.0%, [16.7-47.9%]) | 39.4% | 21.7% [9.7-41.9%] | 57.1% [25.0-84.2%] | 62.5% | 32.3% | 57.1% | 23.3% | 6.9s | 960,009 | 1.3 GiB |
| `qwen3.5-0.8b-instruct [SKILL.md]` | 0.8 | 30 (3s) | 12/90 (13.3%) | 24/90 (26.7% ±0.0%, [14.2-44.4%]) | 37.2% | 17.4% [7.0-37.1%] | 57.1% [25.0-84.2%] | 57.1% | 26.7% | 57.1% | 26.7% | 5.0s | 507,639 | 1.3 GiB |
| `qwen3.5-0.8b-instruct [RAG-SKILL.md]` | 0.8 | 30 (3s) | 18/90 (20.0%) | 21/90 (23.3% ±0.0%, [11.8-40.9%]) | 25.1% | 21.7% [9.7-41.9%] | 28.6% [8.2-64.1%] | 50.0% | 30.3% | 14.3% | 30.0% | 4.8s | 402,954 | 1.8 GiB |
| `qwen3.5-0.8b-instruct [Pure]` | 0.8 | 30 (3s) | 12/90 (13.3%) | 12/90 (13.3% ±0.0%, [5.3-29.7%]) | 8.7% | 17.4% [7.0-37.1%] | 0.0% [0.0-35.4%] | 36.4% | 23.5% | 0.0% | 40.0% | 4.8s | 101,616 | 1.2 GiB |
| **STRATA Profile E [RR] (`7B`)** | **7.6** | 30 (3s) | 36/90 (40.0%) | 54/90 (60.0% ±0.0%, [42.3-75.4%]) | **69.0%** | 52.2% [33.0-70.8%] | **85.7% [48.7-97.4%]** | **92.3%** | 66.7% | **85.7%** | **3.3%** | 10.1s | **186,705** | 5.3 GiB |
| `Qwen2.5-Coder-7B [ReAct-SKILL.md-3T]` | 7.6 | 30 (3s) | 51/90 (56.7%) | **60/90 (66.7% ±0.0%, [48.8-80.8%])** | 63.3% | **69.6% [49.1-84.4%]** | 57.1% [25.0-84.2%] | 84.2% | **76.2%** | 42.9% | 6.7% | 8.7s | 588,810 | 5.0 GiB |
| `Qwen2.5-Coder-7B [RAG-SKILL.md]` | 7.6 | 30 (3s) | 48/90 (53.3%) | 57/90 (63.3% ±0.0%, [45.5-78.1%]) | 61.2% | 65.2% [44.9-81.2%] | 57.1% [25.0-84.2%] | 83.3% | 73.2% | 42.9% | 6.7% | 8.0s | 351,384 | 5.5 GiB |
| `Qwen2.5-Coder-7B [SKILL.md]` | 7.6 | 30 (3s) | 48/90 (53.3%) | 57/90 (63.3% ±0.0%, [45.5-78.1%]) | 61.2% | 65.2% [44.9-81.2%] | 57.1% [25.0-84.2%] | 83.3% | 73.2% | 42.9% | 6.7% | 7.1s | 453,705 | 5.0 GiB |
| `Qwen2.5-Coder-7B [Pure]` | 7.6 | 30 (3s) | 24/90 (26.7%) | 36/90 (40.0% ±0.0%, [24.6-57.7%]) | 50.9% | 30.4% [15.6-50.9%] | 71.4% [35.9-91.8%] | 77.8% | 43.8% | 57.1% | 40.0% | 5.6s | 48,822 | 4.8 GiB |

- **At `0.8B`:** STRATA dominates every matched `0.8B` baseline across Acceptable Rate (`43.3%` vs. `30.0%` `ReAct-3T`, `26.7%` `SKILL.md`, `23.3%` `RAG-SKILL.md`, `13.3%` `Pure`; McNemar $p = 0.02246$ vs. `Pure`), Balanced Accuracy (`48.1%`), F1 (`51.4%`), Soundness Violation Rate (`10.0%`, 2.3x–4x lower than baselines), and **`100.0%` (`6/6`) on `1K`-op `v2_haystack`** vs. **`0/6 (0.0%)`** for every `0.8B` baseline!
- **At `7B`:** Task `8.2` (`FilePath <: str` + pre-rerank asset-pool unioning) raised STRATA `7B` from `56.7% -> 60.0%` (`69.0%` Balanced Accuracy — **highest across all `10` arms** — with `92.3%` Precision and `3.3%` Soundness Violations), lifting `helioflux` from `0/9 -> 6/9 (66.7%)` while achieving `100.0%` on `v2_domain_spec` (`9/9`), `v2_haystack` (`6/6`), `v2_unseen` (`6/6`), and `v2_wrong_domain` (`6/6`). Reports: [0.8B Summary](benchmarks/phase8/6.4_internal_full/summary_08b/comparison_summary.md) · [Combined Summary](benchmarks/phase8/6.4_internal_full/summary/comparison_summary.md).

```mermaid
xychart-beta horizontal
    title "Phase 8/9 Internal Full Balanced Accuracy across 0.8B and 7B Arms (%)"
    x-axis ["STRATA Profile E 7B", "ReAct-3T 7B", "RAG-SKILL.md 7B", "SKILL.md 7B", "Pure 7B", "STRATA Profile E 0.8B", "ReAct-3T 0.8B", "SKILL.md 0.8B", "RAG-SKILL.md 0.8B", "Pure 0.8B"]
    y-axis "Balanced Accuracy (%)" 0 --> 100
    bar [69.0, 63.3, 61.2, 61.2, 50.9, 48.1, 39.4, 37.2, 25.1, 8.7]
```

---

## 2. External Neutral Benchmark: BFCL v3 (`N = 80` × 3 Seeds)

Evaluated on `80` balanced BFCL v3 function-calling queries (`20 simple`, `20 multiple`, `20 parallel`, `20 irrelevance`) across seeds `[42, 43, 44]` under exact single/parallel multiset grading and exact refusal categorization.

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Soundness Viol. | `simple` | `multiple` | `parallel` | `irrelevance` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **STRATA Profile E [RR] (`0.8B`)** | **0.8** | 80 (3s) | 33/240 (13.8%) | **81/240 (33.8% ±0.0%, [24.3-44.6%])** | **49.1%** | 18.3% [10.6-29.9%] | **80.0% [58.4-91.9%]** | **73.3%** | 29.3% | **5.0%** | 12/60 (20.0%) | 15/60 (25.0%) | 6/60 (10.0%) | **48/60 (80.0%)** |
| `qwen3.5-0.8b-instruct [SKILL.md]` | 0.8 | 80 (3s) | **51/240 (21.2%)** | 66/240 (27.5% ±0.0%, [18.9-38.1%]) | 26.6% | **28.3% [18.5-40.8%]** | 25.0% [11.2-46.9%] | 53.1% | **37.0%** | 18.8% | 18/60 (30.0%) | 24/60 (40.0%) | 9/60 (15.0%) | 15/60 (25.0%) |
| `qwen3.5-0.8b-instruct [ReAct-3T]` | 0.8 | 80 (1s) | 17/80 (21.2%) | 22/80 (27.5%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | **37.0%** | 18.8% | 6/20 (30.0%) | 8/20 (40.0%) | 3/20 (15.0%) | 5/20 (25.0%) |
| `STRATA Profile E [RR] (7B)` | 7.6 | 80 (3s) | 102/240 (42.5%) | 141/240 (58.8% ±0.0%, [47.8-68.9%]) | 60.9% | 56.7% [44.1-68.4%] | 65.0% [43.3-81.9%] | 82.9% | 67.3% | 8.8% | 42/60 (70.0%) | 42/60 (70.0%) | 18/60 (30.0%) | 39/60 (65.0%) |
| `Qwen2.5-Coder-7B [SKILL.md]` | 7.6 | 80 (3s) | **168/240 (70.0%)** | **210/240 (87.5% ±0.0%, [78.5-93.1%])** | **81.7%** | **93.3% [84.1-97.4%]** | **70.0% [48.1-85.5%]** | **90.3%** | **91.8%** | **7.5%** | 54/60 (90.0%) | 57/60 (95.0%) | 57/60 (95.0%) | 42/60 (70.0%) |
| `Qwen2.5-Coder-7B [ReAct-3T]` | 7.6 | 80 (1s) | 56/80 (70.0%) | 70/80 (87.5%, [78.5-93.1%]) | **81.7%** | **93.3% [84.1-97.4%]** | **70.0% [48.1-85.5%]** | **90.3%** | **91.8%** | **7.5%** | 18/20 (90.0%) | 19/20 (95.0%) | 19/20 (95.0%) | 14/20 (70.0%) |

```mermaid
xychart-beta horizontal
    title "Phase 8/9 BFCL v3 Improvement: 0.8B & 7B Balanced Accuracy and SynRecall (%)"
    x-axis ["STRATA 7B BalAcc", "STRATA 7B SynRec", "7B SKILL BalAcc", "STRATA 0.8B BalAcc", "0.8B SKILL BalAcc", "STRATA 0.8B Irrelevance"]
    y-axis "Score (%)" 0 --> 100
    bar [60.9, 56.7, 81.7, 49.1, 26.6, 80.0]
```

**Honest Interpretation:** Phase 8.1 (`jina-embeddings-v5-text-nano` + IDF lex override) drove dramatic BFCL v3 gains: `0.8B` STRATA rose from **`1.7% -> 18.3%` Synthesizable Recall (`21.2% -> 33.8%` Acceptable, `49.1%` Balanced Accuracy)** — now beating matched `0.8B [SKILL.md]` (`27.5%` Acceptable, `26.6%` Balanced Accuracy) with **`80.0%` irrelevance refusal vs. `25.0%`** and **`5.0%` soundness violations vs. `18.8%`**. At `7B`, STRATA rose from `43.3% -> 56.7%` Synthesizable Recall (`52.5% -> 58.8%` Acceptable, `70.0%` on `simple` and `multiple`), though `7B [SKILL.md]` remains stronger on raw single-turn JSON schema matching (`87.5%`, McNemar $p = 6\times 10^{-6}$). Reports: [0.8B BFCL Summary](benchmarks/phase8/6.1_bfcl/summary_08b/comparison_summary.md) · [Combined BFCL Summary](benchmarks/phase8/6.1_bfcl/summary/comparison_summary.md).

---

## 3. External Neutral Benchmarks: In-Domain DS-1000 (`N = 40`) & BigCodeBench (`N = 40`)

Evaluated under `--filter-mode in_domain` (restricting exclusively to `742/1000` DS-1000 rows and `79/300` BigCodeBench rows whose required library imports are loaded in STRATA's `15`-module `1,037`-morphism universe) paired with zero-oracle Phase 9.3 open-context $\Gamma_0$ (`DS-1000`) and closed-monoidal `LambdaTerm` (`BigCodeBench`) AST extraction. Missing external domains excluded from `in_domain` are tracked automatically in [`future_domain_expansion.md`](benchmarks/future_domain_expansion.md).

### DS-1000 In-Domain (`N = 40`: `10 Numpy, 10 Pandas, 10 Sklearn, 10 Matplotlib`, Seed `42`)

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Soundness Viol. | Wall (s) | Tokens | Status Breakdown |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `STRATA Profile E [RR] (0.8B)` | 0.8 | 40 | **0/40 (0.0%, [0.0-8.8%])** | **0.0%** | 6.9s | 102,977 | `31 OUT_OF_BASIS_REFUSAL` (`28 UNCOMPOSABLE_TYPES`, `3 OUT_OF_UNIVERSE`), `4 MISSING_EXTERNAL_ASSET`, `2 SLM_COMPILE_ERROR`, `2 RUNTIME_ERROR`, `1 AMBIGUITY` |
| `STRATA Profile E [RR] (7B)` | 7.6 | 40 | **0/40 (0.0%, [0.0-8.8%])** | **0.0%** | 6.7s | 80,927 | `32 OUT_OF_BASIS_REFUSAL` (`24 UNCOMPOSABLE_TYPES`, `8 OUT_OF_UNIVERSE`), `4 MISSING_EXTERNAL_ASSET`, `3 RUNTIME_ERROR`, `1 AMBIGUITY` |
| `qwen3.5-0.8b-instruct [Pure]` | 0.8 | 40 | **4/40 (10.0%, [4.0-23.1%])** | 0.0% | 1.9s | 28,838 | `4/10 Matplotlib`, `0/30` others |
| `qwen3.5-0.8b-instruct [RAG-SKILL.md]` | 0.8 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 3.2s | 180,403 | `26 NO_CODE`, `13 RUNTIME_ERROR`, `1 SYNTAX_ERROR` |
| `Qwen2.5-Coder-7B [Pure]` | 7.6 | 40 | **11/40 (27.5%, [16.1-42.8%])** | 0.0% | 2.9s | 21,888 | `7/10 Matplotlib`, `3/10 Pandas`, `1/10 Sklearn`, `0/10 Numpy` |
| `Qwen2.5-Coder-7B [RAG-SKILL.md]` | 7.6 | 40 | **11/40 (27.5%, [16.1-42.8%])** | 0.0% | 5.6s | 162,521 | `5/10 Numpy`, `4/10 Matplotlib`, `2/10 Sklearn`, `0/10 Pandas` |

### BigCodeBench-Instruct In-Domain (`N = 40`, Seed `42`)

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Soundness Viol. | Wall (s) | Tokens | Status Breakdown |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `STRATA Profile E [RR] (0.8B)` | 0.8 | 40 | **0/40 (0.0%, [0.0-8.8%])** | **0.0%** | 10.4s | 136,946 | `33 OUT_OF_BASIS_REFUSAL` (`21 UNCOMPOSABLE_TYPES`, `10 OUT_OF_UNIVERSE`, `2 UNDER_SPECIFIED`), `6 MISSING_EXTERNAL_ASSET`, `1 RUNTIME_ERROR` |
| `STRATA Profile E [RR] (7B)` | 7.6 | 40 | **0/40 (0.0%, [0.0-8.8%])** | **0.0%** | 9.0s | 77,965 | `35 OUT_OF_BASIS_REFUSAL` (`21 OUT_OF_UNIVERSE`, `13 UNCOMPOSABLE_TYPES`, `1 UNDER_SPECIFIED`), `4 MISSING_EXTERNAL_ASSET`, `1 RUNTIME_ERROR` |
| `qwen3.5-0.8b-instruct [Pure]` | 0.8 | 40 | **2/40 (5.0%, [1.4-16.5%])** | 0.0% | 2.4s | 25,163 | `2/28 Matplotlib`, `0/12` others |
| `qwen3.5-0.8b-instruct [RAG-SKILL.md]` | 0.8 | 40 | **2/40 (5.0%, [1.4-16.5%])** | 0.0% | 3.2s | 191,132 | `1/28 Matplotlib`, `1/6 Pandas`, `0/6 Numpy` |
| `Qwen2.5-Coder-7B [Pure]` | 7.6 | 40 | **16/40 (40.0%, [26.3-55.4%])** | 0.0% | 4.4s | 20,033 | `9/28 Matplotlib`, `4/6 Pandas`, `3/6 Numpy` |
| `Qwen2.5-Coder-7B [RAG-SKILL.md]` | 7.6 | 40 | 11/40 (27.5%, [16.1-42.8%]) | 0.0% | 6.5s | 178,639 | `5/28 Matplotlib`, `3/6 Numpy`, `3/6 Pandas` |

**Honest Architectural Proof:** Phase 9.3 ($\Gamma_0$ open-context seeding + `LambdaTerm`) directly eliminated most spurious pre-bound-variable rejections (`MISSING_EXTERNAL_ASSET` dropped from `21 -> 4` on DS-1000 `0.8B`, `18 -> 4` on DS-1000 `7B`, and `13 -> 4` on BigCodeBench `7B`). Yet even when all imported libraries (`numpy`, `pandas`, `sklearn`, `matplotlib`) exist in STRATA's universe, open-world DS-1000 & BigCodeBench problems demand unconstrained inline Python expressions (slice indexing, boolean masks, custom lambda predicates, comprehensions, OO subplot formulas) absent from the finite morphism catalog, so STRATA consistently refuses via `OUT_OF_BASIS_REFUSAL` with `0.0%` unsound hallucinations. Reports: [DS-1000 In-Domain Summary](benchmarks/phase8/6.2_ds1000_indomain/summary/comparison_summary.md) · [BigCodeBench In-Domain Summary](benchmarks/phase8/6.3_bigcodebench_indomain/summary/comparison_summary.md).

---

## 4. Axis-by-Axis Ablation Study (Phase 8/9)

### Symbolic Formal-Soundness Ablations (Profile `0`, `N = 14` Theorem Probes)

| Configuration | Acceptable (`14`) | Bal. Acc | Syn Recall | Refusal Spec | Soundness Viol. | Effect Observed |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Full STRATA (All Axes ON)** | **14/14 (100.0%)** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | Zero soundness violations across double-close, use-after-release, ambient leaks, typestates, and refinements |
| Ablation: No Qualified Typestates | 13/14 (92.9%) | 93.8% | 100.0% | 87.5% | 7.1% | Admits domain state mismatches silently |
| Ablation: No Refinement Algebra | 12/14 (85.7%) | 87.5% | 100.0% | 75.0% | 14.3% | Passes numeric interval & parity violations |
| Ablation: No Coercion Graph | 11/14 (78.6%) | 77.1% | 66.7% | 87.5% | 7.1% | Breaks multi-hop representation bridges |
| Ablation: No Linear / Ambient Resources | 11/14 (78.6%) | 81.2% | 100.0% | 62.5% | 21.4% | Leaks handles (`sqlite3`, `cryopulse`, `pygame::runtime`) silently |

### Neural End-to-End Ablations (`v2_expanded`, `N = 19`, Seed `42`)

```mermaid
xychart-beta horizontal
    title "Phase 8/9 Neural Ablations: Overall Acceptable Score (%, N = 19)"
    x-axis ["Full STRATA 7B", "No H0 OOD Gate 7B", "No Reranker 7B", "No Linear/Ambient 7B", "No Schema Grounding 7B", "Full STRATA 0.8B", "No Reranker 0.8B", "No Schema Grounding 0.8B"]
    y-axis "Acceptable (%)" 0 --> 100
    bar [84.2, 78.9, 73.7, 73.7, 47.4, 63.2, 57.9, 42.1]
```

| Ablation Arm (`v2_expanded`, `N = 19`) | `0.8B` Acc | `0.8B` SynRec | `0.8B` RefSpec | `0.8B` Viol | `7B` Acc | `7B` SynRec | `7B` RefSpec | `7B` Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full STRATA (Profile E [RR])** | **12/19 (63.2%)** | **66.7%** | 57.1% | **15.8%** | **16/19 (84.2%)** | **83.3%** | **85.7%** | **5.3%** |
| No $H_\varnothing$ OOD Gate | 12/19 (63.2%) | 58.3% | 71.4% | **31.6%** | 15/19 (78.9%) | **83.3%** | 71.4% | **15.8%** |
| No Cross-Encoder Reranker (Profile D) | 11/19 (57.9%) | **41.7%** | **85.7%** | 21.1% | 14/19 (73.7%) | **66.7%** | **85.7%** | 5.3% |
| No Linear / Ambient Resources | 11/19 (57.9%) | 58.3% | 57.1% | 21.1% | 14/19 (73.7%) | **66.7%** | **85.7%** | **15.8%** |
| No Schema Grounding (Profile C) | **8/19 (42.1%)** | **16.7%** | **85.7%** | **15.8%** | **9/19 (47.4%)** | **25.0%** | **85.7%** | 5.3% |
| No Typestates / No Coercions / No Ref | 12/19 (63.2%) | 66.7% | 57.1% | 15.8% | 16/19 (84.2%) | 83.3% | 85.7% | 5.3% |

Reports: [Symbolic Ablations](benchmarks/phase8/6.5_ablations/symbolic/summary/comparison_summary.md) · [0.8B Neural Ablations](benchmarks/phase8/6.5_ablations/neural_08b/summary/comparison_summary.md) · [7B Neural Ablations](benchmarks/phase8/6.5_ablations/neural/summary/comparison_summary.md).

---

## 5. Failure-Case Taxonomy & Empirical Evidence of Limitations

Every remaining failure on frozen STRATA maps transparently to either a small-model (`0.8B`) Stage-1 capacity limit or an explicit architectural boundary in [`docs/STRATA_FORMAL_SPEC.md`](STRATA_FORMAL_SPEC.md#51-explicit-scope-assumptions--formal-limitations):

| Failure Mode | Phase 6 vs. Phase 8/9 Change | Root Cause Observed in Logs | Linked Formal Limitation |
| :--- | :--- | :--- | :--- |
| **Blind SDK `helioflux` (`out_path` slot mismatch)** | Fixed `0/9 -> 6/9 (66.7%)` (`7B`) and `0/9 -> 3/9 (33.3%)` (`0.8B`) | Resolved natively by Task `8.2` (`FilePath <: str` canonical subtyping + pre-rerank asset-pool unioning); remaining `helioflux_implicit` fails cleanly by gating omitted setup chains. | **Limitation #5 & #6** (Fixed cleanly without manifest patching) |
| **Stage-2 false syntactic identifier grounding** | Fixed `0.8B` `v2_nl_unvague_pandas_etl` binding (`dropna(subset=['missing'])` eliminated) | Resolved cleanly by Task `8.5` syntactic identifier check (requiring quoted/marked identifiers). | **Limitation #4** (Fixed via grammar/grounding refinement) |
| **Omitted multi-step stateful setup (`*_implicit`)** | `0/6` (`0.8B`, `7B`: `cryo_implicit`, `aetheris_implicit`) | Deliberate `enable_prerequisite_planning = False` default avoids PSPACE-hard arbitrary stateful chain fabrication (`UNCOMPOSABLE_TYPES`). | **Limitation #6** (Prerequisite Search Complexity) |
| **Open-world general Python synthesis (`in_domain` external)** | `0/40` (`DS-1000`), `0/40` (`BigCodeBench`); `MISSING_EXTERNAL_ASSET` dropped `21->4` (`DS-1000`), `13->4` (`BCB`) | $\Gamma_0$ + `LambdaTerm` (`Phase 9.3`) binds open variables cleanly, while arbitrary Python slicing/lambdas/comprehensions outside the `15`-module catalog trigger honest `OUT_OF_BASIS_REFUSAL`. | **Limitation #1** (Closed-World Morphism Basis) |
| **`0.8B` Stage-1 phrasing & OOD boundary errors** | `nl_sqlite_pandas`, `nl_unvague_pandas_etl`, `blind_cryopulse_nl` on `0.8B`; `3` wrong-category refusals on vague prompts | `0.8B` misroutes `"save"` as `params` instead of `inputs`, merges two actions into one term, or triggers $H_\varnothing$ `OUT_OF_UNIVERSE` where `UNDER_SPECIFIED` applies. | **Limitation #4** (Neural Intent Fidelity Ceiling) |
| **Cross-language generality check (`Rust` & `HTML5`)** | Verified `3/3` in [`tests/test_multilanguage_proof.py`](../tests/test_multilanguage_proof.py) | Untouched kernel synthesizes, inserts Tier-1 coercions, enforces linear/ambient safety, and compiles runnable `rustc` binaries and valid HTML5 documents solely from `.json` manifests. | Architectural Neutrality Confirmation |

---

## Reproduce Locally

See **[docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md)** for full CPU-only static gates, pytest verification (`70` tests), `test.py` profile matrices, and exact Phase 8/9 local commands. *(Historical pre-Phase-8 archives remain under [`docs/benchmarks/phase6/`](benchmarks/phase6/) for comparison continuity.)*
