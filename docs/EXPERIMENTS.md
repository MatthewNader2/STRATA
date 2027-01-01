# STRATA — Empirical Experiments & Findings Compendium

Complete public catalog of STRATA's empirical studies, ablation suites, mathematical scaling experiments, live GPU validations, and diagnostic error analyses — with exact verified numbers, tables, embedded plots, and links to reproducible scripts.

> [!NOTE]
> **Evaluation Environment & Integrity:** All local evaluations ran at seed `42` on a single consumer GPU (**RTX 3070 Ti Laptop, 8 GiB VRAM**, **14 GiB RAM**, **\$0 API spend**) strictly in **Core Paper Mode (Option A)** unless explicitly noted as an Option-B or standalone experiment. All external benchmarks (`BFCL v3`, `DS-1000`, `BigCodeBench`) enforce **zero oracle leakage** (`test` and `canonical_solution` are never inspected during synthesis, testing, selection, or repair).

Jump to: [1. Optimization, Geometry & Info-Theory (`E1`–`E12`)](#1-core-optimization-universe-volume-calculus--information-theory-e1e12) · [2. Follow-Up Suite (`F1`–`F6`) & Live Validation (`F7`)](#2-verdict-driven-follow-up-experiments-f1f6--live-gpu-validation-f7) · [3. J2 / Open-Domain & BigCodeBench Lift](#3-j2--open-domain-improvement--bigcodebench-lift-experiments) · [4. Four-Lever Validation & Final Benchmark Matrix](#4-four-lever-live-validation--final-benchmark-matrix) · [5. GNN Pathfinding Research](#5-gnn-pathfinding-research-line)

---

## 1. Core Optimization, Universe-Volume Calculus & Information Theory (`E1`–`E12`)

### Summary Table

| ID | Experiment | Script / Report | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **E1** | Discrete Universe-Volume Calculus ($V_{\text{sem}}, \rho, V_{\text{cat}}, dA/dV$) | [`run_volume_experiment.py`](../experiments/volume_calculus/run_volume_experiment.py) · [`REPORT.md`](../experiments/volume_calculus/REPORT.md) | As $N: 50 \to 3{,}000$, crowding $\rho$ jumps **11.4×** (`1.14 → 13.05`). Marginal $dA/dV$ peaks at full coverage (`+0.036`) then collapses to **`0.000`** under redundant growth. Module routing beats flat retrieval by **`+3.0 pp`** at $N \ge 1{,}401$. |
| **E2** | Continuous Active Sub-Volume ($V_{\text{eff}}(\beta), dA/dV_{\text{eff}}$) on Real Neural Embedder | [`run_neural_volume_experiment.py`](../experiments/volume_calculus/run_neural_volume_experiment.py) · [`NEURAL_REPORT.md`](../experiments/volume_calculus/NEURAL_REPORT.md) | On `embeddinggemma-2` (`1,401` morphisms): real neural crowding **`rho = 123.08`** (`V_sem = 11.38`). True interior optima $V^* > 1$ for all interference weights (`α=0.02 → V*=3.54`, `0.04/0.08 → V*=1.82`). Zero-shot OOD $V_{\text{eff}}$ is **`1.34×`** higher than in-bench (`3.26` vs `2.43`). |
| **E3** | Pairwise Convex Ranking Fusion (`L-BFGS-B`) vs. Pointwise vs. RRF | [`run_neural_volume_experiment.py`](../experiments/volume_calculus/run_neural_volume_experiment.py) · [`results_neural_volume.json`](../experiments/volume_calculus/results_neural_volume.json) | Dense-Only `0.587` → RRF `0.753` → Pointwise `0.840` → **Pairwise Convex `0.853` (`+10.0 pp` over RRF, `+26.7 pp` over Dense-Only; Top-5 `0.973`, MRR `0.910`)**. |
| **E4** | Exact 0-1 HiGHS MILP vs. Greedy Local Selection (Multi-Step DAGs) | [`run_volume_experiment.py`](../experiments/volume_calculus/run_volume_experiment.py) · [`REPORT.md`](../experiments/volume_calculus/REPORT.md) | Across 50 constrained asset + resource DAGs: Greedy feasible rate **`0.000`** vs. **Exact HiGHS MILP `1.000`** in **`7.09 ms`** mean solve time. |
| **E5** | Vector Calculus & Differential Geometry Audit | [`exp_vector_calculus.py`](../experiments/math_foundations/exp_vector_calculus.py) · [`REPORT.md`](../experiments/math_foundations/REPORT.md) | Margin-gradient cliff AUROC **`0.957`** (margin-only `0.984`); subgoal decomposition sink rate **`1.000`** (`-0.542 rad`); path detour ratio separates clean (`3.01`) vs bloated (`4.21`) chains at **AUROC `0.995`**. |
| **E6** | Complete-Universe Scaling (`1,401 → 30,000` Morphisms) | [`exp_complete_universe_scaling.py`](../experiments/math_foundations/exp_complete_universe_scaling.py) · [`REPORT.md`](../experiments/math_foundations/REPORT.md) | At `30,000` morphisms: Flat RAG crashes **`0.485 → 0.175`**, 1-level mod **`0.345`**, 2-level sub-NS **`0.655`**, **Full 5-Pillar Stack holds `0.950` (`+77.5 pp` vs Flat, `dA/dlogN = 0.000`)**. |
| **E7** | SuperGlue $(M+1)\times(N+1)$ Entropic OT vs. Independent Greedy | [`exp_optimal_transport.py`](../experiments/math_foundations/exp_optimal_transport.py) · [`REPORT.md`](../experiments/math_foundations/REPORT.md) | 120 multi-clause programs: Exact-match Greedy `0.300` vs. **Sinkhorn OT `1.000`**; duplicate collisions **`132 → 0`**; OOD dustbin F1 **`1.000`** in **`1.23 ms`**. |
| **E8** | Submodular Log-Det Compression & Lagrangian Pareto Frontier | [`exp_submodular_pareto.py`](../experiments/math_foundations/exp_submodular_pareto.py) · [`REPORT.md`](../experiments/math_foundations/REPORT.md) | At `B=128`: Submodular `V_sem = 78.39` (`100%` module coverage) vs Random `70.99` vs Top-Rel `64.03` (`68.8%`). Pareto optimum: `V_eff=3.0, K=4, CEGIS=3`. |
| **E9** | All 5 Local Embedders: InfoNCE MI, Fano Ceiling & Raw Riemannian Ablation | [`exp1_embedders_fano_capacity.py`](../experiments/info_theory/exp1_embedders_fano_capacity.py) · [`REPORT.md`](../experiments/info_theory/REPORT.md) | **`embeddinggemma-300m`** wins MI (`7.97 bits`, Top-1 `0.587`, Fano `0.826`); **`embeddinggemma-2`** wins OOD JS (`0.241 bits`). **Negative finding:** unshrunk PCA whitening hurts zero-shot Top-1 on all 5 embedders (`-7 to -24 pp`). |
| **E10** | Cross-Encoder Reranker vs. Decision Models (Top-8 Pool) | [`exp2_reranker_and_decision_models.py`](../experiments/info_theory/exp2_reranker_and_decision_models.py) · [`REPORT.md`](../experiments/info_theory/REPORT.md) | **`jina-reranker-v3.5`**: Top-1 **`0.750`** vs Dense `0.613` (`+13.7 pp`, **`+0.73 bits`**, `+17/-6`), needs calibration (`ECE=0.413`). `valen-decision-1.5-2b`: `0.512` (`-0.68 bits`, rejected). |
| **E11** | All 6 Local LLMs (`0.5B → 7B`): GBNF Entropy Cut & STRATA Surprisal | [`exp3_llms_capacity_gbnf_and_passk.py`](../experiments/info_theory/exp3_llms_capacity_gbnf_and_passk.py) · [`REPORT.md`](../experiments/info_theory/REPORT.md) | STRATA cuts ground-truth code surprisal by **`+38.8` to `+55.4 bits`** (`2.6×–3.3×`). **`qwen3-0.6b-instruct` ties `Qwen2.5-Coder-7B` at `0.95` Choice Top-1** (`86%` vs `91%` entropy cut). |
| **E12** | STRATA Layer DPI Ledger, Clarification EIG & MDL Gain | [`exp4_strata_dpi_and_clarification.py`](../experiments/info_theory/exp4_strata_dpi_and_clarification.py) · [`REPORT.md`](../experiments/info_theory/REPORT.md) | **#1 bottleneck:** `Universe H(U) = 10.45 → L1 Dense = 7.97` (**`-2.48 bits`**). Clarification EIG = **`1.000 bit/question`**. MDL factoring = **`5.95×`** (`1.4K`) and **`6.29×`** (`30K`). |

### Key Figures (`E1`–`E12`)

![Universe Volume Calculus](../experiments/volume_calculus/plots/accuracy_vs_volume_and_dAdV.png)

![Neural Active Sub-Volume](../experiments/volume_calculus/plots/neural_accuracy_vs_volume_and_dAdV.png)

![Math Foundations Summary](../experiments/math_foundations/plots/math_foundations_summary.png)

![Information Theory Model Ceilings](../experiments/info_theory/plots/info_theory_model_ceilings.png)

---

## 2. Verdict-Driven Follow-Up Experiments (`F1`–`F6`) & Live GPU Validation (`F7`)

Combined runner: [`experiments/followup_suite/run_all.py`](../experiments/followup_suite/run_all.py) · Report: [`experiments/followup_suite/REPORT.md`](../experiments/followup_suite/REPORT.md).

| ID | Experiment | Trigger | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **`F1`** | Contrastive Residual Metric Adapter vs. PCA Whitening | E9 | Recovers **`+12 to +24 pp`** vs. PCA whitening on all 5 embedders. Beats raw on `Qwen3-Embedding-0.6B-GGUF` (`0.367 → 0.407`, **`+4.0 pp`**) and `jina-v5-small` (`0.453 → 0.467`, **`+1.3 pp`**); `embeddinggemma-300m` stays aligned (`0.633` raw vs `0.627` contrastive, MI `8.30 → 8.32`). |
| **`F2`** | Platt-Calibrated `jina-reranker-v3.5` Conformal Bands | E10 | Held-out **ECE `0.4160 → 0.0271` (`-93.5%`)**, **Brier `0.2306 → 0.0385` (`6.0×` lower)**, **NLL `0.6531 → 0.1409` (`4.6×` lower)**, Top-1 invariant **`0.783 → 0.783`**. |
| **`F3`** | Asymmetric Dual-Encoder Channel (`embeddinggemma-300m` + `embeddinggemma-2`) | E9 | **Top-1 `0.853` (`+22.0 pp`), Top-5 `0.973`, MRR `0.910`, MI `10.01 / 10.45 bits` (`95.8%` of universe entropy!), OOD AUROC `0.763`**, OOD JS `0.241 bits`. |
| **`F4`** | Small-Model Choice-vs-Open-Body Scaling Law | E11 | **`qwen3-0.6b-instruct` hits `1.00` Choice Top-1 (`16/16`), tying `Qwen2.5-Coder-7B` (`1.00`)** at 1/12th the size. On open-body J2 expressions, `7B` wins monotonically (`11.2` bits vs `12.7 / 13.7 / 15.2`). **Validates heterogeneous `0.6B` router + `7B` J2 hole-filler.** |
| **`F5`** | Semantic-Span Rate–Distortion Curve $R(D)$ (`R0 → R1 → R2`) | E11 | STRATA context (`R2`, ~56 tokens) cuts canonical API-span surprisal **`3.1×–3.8×`** across all 4 LLMs (`qwen3.5-0.8b`: `36.6 → 9.7 bits`; `qwen3-0.6b`: `40.0 → 11.1 bits`; `7B`: `33.4 → 10.6 bits`). |
| **`F6`** | Real Library Sub-Namespace Partitioning (`pandas` & `numpy`) | E1 + E6 | Crowding drops **`3.57×`** on `pandas` (`22.6 → 6.3`) and **`2.90×`** on `numpy` (`14.9 → 5.2`). Oracle sub-NS Top-1 jumps **`+21.9 pp`** on `pandas` and **`+15.2 pp`** on `numpy`; naive hard top-2 centroid pruning loses recall — motivating soft-routed / reranker-gated hierarchies. |
| **`F7`** | Live End-to-End GPU Validation ([`REPORT.md`](../experiments/f7_live_validation/REPORT.md)) | `M8` | `qwen3-0.6b` (`2/5` in `56.4s`) outperformed `qwen3.5-0.8b` (`1/5` in `103.0s`) live (**`1.8×` faster**), directly confirming `F4`. Dynamic $V_{\text{eff}}$ stayed tight (`1.00–7.07`). All `5/5` `BigCodeBench` tasks hit `BOUNDARY_VERIFIED` while failing hidden unit assertions. |

![Follow-Up F1-F6 Summary](../experiments/followup_suite/plots/followup_f1_to_f6_summary.png)

---

## 3. J2 / Open-Domain Improvement & BigCodeBench Lift Experiments

### 3A. `J2-E1`–`J2-E4` ([`experiments/j2_open_domain/REPORT.md`](../experiments/j2_open_domain/REPORT.md))

| ID | Experiment | Headline Verified Result |
| :--- | :--- | :--- |
| **`J2-E1`** | Bounded $k$-Hop Coercion & Local Deterministic AST Patching | 30 broken snippets (24 repairable, 6 OOD): `baseline_1h` **`7/24 (29.2%)`** → `khop_2h` **`12/24 (50.0%)`** → `khop_2h_plus_local_sig` **`24/24 (100.0%)`**, **`0/6 (0.0%)` false-repair** in `<0.1 ms` (0 LLM tokens). |
| **`J2-E2`** | Best-of-$K$ + Edge Witnesses + Dual-Execution Consensus (`BigCodeBench 7B`) | Scaling `K=1 → 3 → 6` kept `5/5 BOUNDARY_VERIFIED` and improved `BigCodeBench_208` (`errors=5 → failures=1`), but real `Pass@1` remained `0/5` due to correlated same-model blind spots. |
| **`J2-E3`** | Pure J1 vs. STRATA Hybrid (`J1 → J2`) vs. Whole-Function J2 (`7B`) | `n=4` multi-step tasks (all `4/4` resource-balanced): `pure_j1` `1/4` (`CERTIFIED_SMC`) → **`strata_hybrid` `2/4`** (kept `CERTIFIED_SMC` on SQLite + rescued `control_flow`) vs. `whole_j2` `2/4` (`BOUNDARY_VERIFIED`, `4.5×` faster). |
| **`J2-E4`** | Static Reverse-Lifting Verification Audit (`52` trajectories) | `spec_anchor_coverage` AUROC **`0.566`**, `lifted_morphism_coverage` **`0.430`**, `composite_score` **`0.407`** — confirming static AST checks alone cannot break the `BOUNDARY_VERIFIED` algorithmic gap without executable behavioral oracles. |

![J2 Open-Domain Summary](../experiments/j2_open_domain/plots/j2_open_domain_summary.png)

### 3B. BigCodeBench J2 Lift Controlled Ablation ([`experiments/j2_bigcodebench_lift/REPORT.md`](../experiments/j2_bigcodebench_lift/REPORT.md))

Controlled ablation testing whether clean de-diluted prompting, checklist-first dual-family consensus, CEGIS repair, and a spec critic could lift `Qwen2.5-Coder-7B Q4` past `Local 7.6B Pure` (`15/40 = 37.5%`) and `Current STRATA 7.6B` (`14/40 = 35.0%`) on the exact `40` frozen `BigCodeBench-Instruct` tasks (zero `src/` edits, full `SecurityPolicy` floor enforced).

#### Stage 1 — 12-Task Diagnostic Pilot (`n=12`)

| Arm | Mechanism | Passed | Tokens | Key Flips vs. Current STRATA |
| :--- | :--- | :---: | ---: | :--- |
| Current STRATA `7.6B` | Existing Profile `E` + RR | `1/12 (8.3%)` | — | Only `261` |
| `Local 7.6B Pure` | Single greedy call | `2/12 (16.7%)` | — | `110`, `142` |
| **`E1` (winner)** | Dual-family pool (`clean` + `checklist`) + spec anchors + self-tests + family-balanced ResNet consensus | **`3/12 (25.0%)`** | **`45,659`** | Gained **`110`**, **`142`**, and **`201`** (`chk_t0.55`); lost `261` |
| `E2` | `E1` + up to 2 traceback-driven CEGIS repair turns | `3/12 (25.0%)` | `66,810` | `+21.2k` tokens, `0` extra passes |
| `E3` | `E2` + Spec Critic + Differential Judge | `3/12 (25.0%)` | `85,873` | `+40.2k` tokens, `0` extra passes |

#### Stage 2 — Full 40-Task Frozen Evaluation (`E1`, `n=40`)

| Model / Arm | Passed (`n=40`) | Security-Permitted (`n=37`) | Security Blocked | Tokens |
| :--- | :---: | :---: | :---: | ---: |
| Current STRATA `7.6B` | `14/40 (35.0%)` | **`14/37 (37.8%)`** | `3` | `184,309` |
| `Local 7.6B Pure` | **`15/40 (37.5%)`** | — | `0` | `~18,984` |
| `Arm E1` (experiment) | `13/40 (32.5%)` | `13/37 (35.1%)` | `3` | `150,590` |
| **Oracle `Union(STRATA, E1)`** | **`17/40 (42.5%)`** | **`17/37 (45.9%)`** | `3` | — |
| Oracle `Union(STRATA, Pure, E1)` | `17/40 (42.5%)` | — | `3` | — |

**Key Diagnostic Findings:**
- **Over-defensive hallucinated `raise` guards caused 3/4 regressions:** Asking the 7B model to satisfy *"every ... exception condition and edge case"* caused it to invent unrequested `raise ValueError` guards on `BigCodeBench_0` (expects `0`), `BigCodeBench_22` (sampling with replacement), and `BigCodeBench_268` (expects `{}`).
- **Same-model blind spots capped CEGIS & Spec Critic:** `E2` (`+21.2k` tok) and `E3` (`+40.2k` tok) produced `0` additional passes over `E1`.
- **Empirical 7B Q4 ceiling:** `23/40 (57.5%)` tasks fail in **every** tested 7B arm (`STRATA`, `Pure`, `E1`).
- **Actionable engine fixes applied (minimal & principled):** Added the explicit *"Raise exceptions ONLY for error conditions explicitly specified in the prompt; do not invent extra defensive raises"* rule in [`src/drivers/base.py`](../src/drivers/base.py) and [`src/drivers/python_driver.py`](../src/drivers/python_driver.py), and enabled source-family-balanced ResNet consensus with `prefer_identity_on_tie=bool(identity_shortcut_enabled)` in [`src/pipeline/behavioral_consensus.py`](../src/pipeline/behavioral_consensus.py) and [`src/strata_pipeline.py`](../src/strata_pipeline.py).

---

## 4. Four-Lever Live Validation & Final Benchmark Matrix

### Latest Core Paper Mode Results (`0.1.0-alpha`, Seed `42`, Option A)

| Suite | `7.6B` Q4 (`O+RR` / `E+RR`) | `0.6B` Q4 (`Qwen3`) | `0.8B` Q4 (`Qwen3.5`) | `Hetero 0.6B+7.6B` Tokens | Key Comparison |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`internal_full` (`n=30`)** | **`90.0%` Acc / `60.0%` Pass** | `60.0%` / `40.0%` | `50.0%` / `33.3%` | `—` | Beats every tested frontier model (`83.3%` max) |
| **`BFCL v3` (`n=120`)** | **`88.3%` Acc / `60.0%` Pass** | `75.8%` / `43.3%` | `69.2%` / `45.8%` | `—` | Beats `Local 7.6B ReAct+SKILL.md` (`87.5%` Acc) |
| **`DS-1000` (`n=40` in-domain)** | **`60.0%` Pass** | `17.5%` | `10.0%` | **`113.2k` (`-25.1%`)** | Beats every tested frontier model (`45.0%` max) |
| **`BigCodeBench` (`n=40` in-domain)** | **`35.0%` Pass** (`37.8%` perm.) | `2.5%` | `5.0%` | **`136.5k` (`-25.9%`)** | Safely blocks `3` restricted OS/subprocess tasks |
| **`multilang` (`n=17`, 8 targets)** | **`100.0%` Acc / `64.7%` Pass** (`P0`) | — | — | `0` tok (`0.1s`) | Rust, TS/React, Dart/Flutter, HTML5, WASM, JSON, OpenAPI, IFC |

### Live Four-Lever Verification (`live_four_levers.json`)
- **Lever 1 (Wake-Sleep `MacroSchemeBank`):** Promoted `MACRO_1_HELIOFLUX_OPEN_SAIL_BUS__HELIOFLUX_DEPLOY_VANE_A`, injected it into `_get_scheme_augmented_engines`, and deduplicated cleanly on pass 2 (`bank_len=1`, `usage_count=2`).
- **Lever 3 (Dynamic $N$-Turn EIG Clarification):** `v2_nl_cv2_implicit_params` resolved `REFUSED → CERTIFIED_SMC` in **`1` batched turn** (`EIG = 4.0 bits`, 4 orthogonal slots); `v2_nl_bound_ambiguous` safely refused `OUT_OF_UNIVERSE` in `0` turns.
- **Lever 4 (Two-Stage Hierarchical Routing @ `2,000` Morphisms, `40` Modules):** **`100.0%` top-4 module recall**, **`94.0%` active pool reduction** (`6.0%` active fraction), **`13.51 ms/query`**.

See the publication figures in [`docs/BENCHMARKS.md`](BENCHMARKS.md) and `docs/figures/`:
[`fig1_local_vs_frontier`](figures/fig1_local_vs_frontier_light.png) · [`fig2_scaling_and_pareto`](figures/fig2_scaling_and_pareto_light.png) · [`fig3_ablations_and_profiles`](figures/fig3_ablations_and_profiles_light.png) · [`fig4_refinement_and_resources`](figures/fig4_refinement_and_resources_light.png).

---

## 5. GNN Pathfinding Research Line

Experimental inductive graph neural pathfinding over STRATA's bipartite function–typestate lattice lives strictly outside `src/` under [`experiments/gnn/`](../experiments/gnn/):
- Research notes & ablations: [`docs/gnn_pathfinding_research_notes.md`](gnn_pathfinding_research_notes.md)
- Pluggable feature encoders (`hash`, `dense`, `hybrid`), trajectory-aware `fast`/`full` `GNNChoiceScorer`, hard held-out / deep-bridge splits, and blind-SDK evaluation suite: [`experiments/gnn/eval_gnn_strata.py`](../experiments/gnn/eval_gnn_strata.py), [`experiments/gnn/run_gnn_colab_suite.py`](../experiments/gnn/run_gnn_colab_suite.py)
- Colab benchmark notebook: [`benchmarks/STRATA_GNN_Colab_Benchmark.ipynb`](../benchmarks/STRATA_GNN_Colab_Benchmark.ipynb)
