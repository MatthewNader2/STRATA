# STRATA Paper — Complete Experiments Catalog & Verdict-Driven Roadmap

This catalog records **all 23 verified empirical experiments (`E1`–`E12`, `F1`–`F7`, `J2-E1`–`J2-E4`) plus the locked 16-stage `final_matrix_v9` benchmark suite** (exact scripts, artifacts, plots, and headline numbers).

---

## Section A — Core Optimization, Geometry & Information-Theory Suite (`E1`–`E12`)

| ID | Experiment | Script / Artifact | Plot | Headline Verified Result |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | **Discrete Universe-Volume Calculus ($V_{\text{sem}}, \rho, V_{\text{cat}}, A(V), dA/dV$)** | [`run_volume_experiment.py`](../experiments/volume_calculus/run_volume_experiment.py) / [`REPORT.md`](../experiments/volume_calculus/REPORT.md) | [`accuracy_vs_volume_and_dAdV.png`](../experiments/volume_calculus/plots/accuracy_vs_volume_and_dAdV.png) | As $N: 50 \to 3{,}000$, crowding $\rho$ jumps **11.4×** (`1.14 → 13.05`). Marginal $dA/dV$ peaks at full coverage (`+0.036`) then collapses to **`0.000`** under redundant growth. Module routing beats flat retrieval by **`+3.0 pp`** at $N \ge 1{,}401$. |
| **E2** | **Continuous Active Sub-Volume ($V_{\text{eff}}(\beta), dA/dV_{\text{eff}}$) on Real Neural Embedder** | [`run_neural_volume_experiment.py`](../experiments/volume_calculus/run_neural_volume_experiment.py) / [`NEURAL_REPORT.md`](../experiments/volume_calculus/NEURAL_REPORT.md) | [`neural_accuracy_vs_volume_and_dAdV.png`](../experiments/volume_calculus/plots/neural_accuracy_vs_volume_and_dAdV.png) | On `embeddinggemma-2` (`1,401` morphisms): real neural crowding **`rho = 123.08`** (`V_sem = 11.38`). True interior optima $V^* > 1$ for all 3 interference weights (`alpha=0.02 -> V*=3.54`, `0.04/0.08 -> V*=1.82`). Zero-shot OOD $V_{\text{eff}}$ is **`1.34×`** higher than in-bench (`3.26` vs `2.43`). |
| **E3** | **Pairwise Convex Ranking Fusion (`L-BFGS-B`) vs. Pointwise vs. RRF** | [`run_neural_volume_experiment.py`](../experiments/volume_calculus/run_neural_volume_experiment.py) / [`results_neural_volume.json`](../experiments/volume_calculus/results_neural_volume.json) | *(same)* | Dense-Only `0.587` → RRF `0.753` → Pointwise `0.840` → **Pairwise Convex `0.853` (`+10.0 pp` over RRF, `+26.7 pp` over Dense-Only; Top-5 `0.973`, MRR `0.910`)**. |
| **E4** | **Exact 0-1 MILP vs. Greedy Local Selection (Multi-Step DAGs)** | [`run_volume_experiment.py`](../experiments/volume_calculus/run_volume_experiment.py) / [`REPORT.md`](../experiments/volume_calculus/REPORT.md) | — | Across 50 constrained asset + resource DAGs: Greedy feasible rate **`0.000`** vs. **Exact HiGHS MILP `1.000`** in **`7.09 ms`** mean solve time. |
| **E5** | **Vector Calculus & Differential Geometry Audit** | [`exp_vector_calculus.py`](../experiments/math_foundations/exp_vector_calculus.py) / [`REPORT.md`](../experiments/math_foundations/REPORT.md) | [`math_foundations_summary.png`](../experiments/math_foundations/plots/math_foundations_summary.png) | Margin-gradient cliff AUROC **`0.957`** (margin-only `0.984`); subgoal decomposition sink rate **`1.000`** (`-0.542 rad`); path detour ratio separates clean (`3.01`) vs bloated (`4.21`) chains at **AUROC `0.995`**. |
| **E6** | **Complete-Universe Scaling (`1,401 → 30,000` Morphisms, 4 Architectures)** | [`exp_complete_universe_scaling.py`](../experiments/math_foundations/exp_complete_universe_scaling.py) / [`REPORT.md`](../experiments/math_foundations/REPORT.md) | [`math_foundations_summary.png`](../experiments/math_foundations/plots/math_foundations_summary.png) | At `30,000` morphisms: Flat RAG crashes **`0.485 → 0.175`**, 1-level mod **`0.345`**, 2-level sub-NS **`0.655`**, **Full 5-Pillar Stack holds `0.950` (`+77.5 pp` vs Flat, `dA/dlogN = 0.000`)**. |
| **E7** | **SuperGlue $(M+1)\times(N+1)$ Entropic OT vs. Independent Greedy** | [`exp_optimal_transport.py`](../experiments/math_foundations/exp_optimal_transport.py) / [`REPORT.md`](../experiments/math_foundations/REPORT.md) | [`math_foundations_summary.png`](../experiments/math_foundations/plots/math_foundations_summary.png) | 120 multi-clause programs: Exact-match Greedy `0.300` vs. **Sinkhorn OT `1.000`**; duplicate collisions **`132 → 0`**; OOD dustbin F1 **`1.000`** in **`1.23 ms`**. |
| **E8** | **Submodular Log-Det Compression & Lagrangian Pareto Frontier** | [`exp_submodular_pareto.py`](../experiments/math_foundations/exp_submodular_pareto.py) / [`REPORT.md`](../experiments/math_foundations/REPORT.md) | [`math_foundations_summary.png`](../experiments/math_foundations/plots/math_foundations_summary.png) | At `B=128`: Submodular `V_sem = 78.39` (`100%` module coverage) vs Random `70.99` vs Top-Rel `64.03` (`68.8%`). Pareto optimum: `V_eff=3.0, K=4, CEGIS=3`. |
| **E9** | **All 5 Local Embedders: InfoNCE MI, Fano Ceiling & Raw Riemannian Ablation** | [`exp1_embedders_fano_capacity.py`](../experiments/info_theory/exp1_embedders_fano_capacity.py) / [`REPORT.md`](../experiments/info_theory/REPORT.md) | [`info_theory_model_ceilings.png`](../experiments/info_theory/plots/info_theory_model_ceilings.png) | **`embeddinggemma-300m`** wins MI (`7.97 bits`, Top-1 `0.587`, Fano `0.826`); **`embeddinggemma-2`** wins OOD JS (`0.241 bits`). **Key negative finding:** unshrunk PCA whitening hurts zero-shot Top-1 on all 5 embedders (`-7 to -24 pp`). |
| **E10** | **Cross-Encoder Reranker vs. Decision Models (Top-8 Pool)** | [`exp2_reranker_and_decision_models.py`](../experiments/info_theory/exp2_reranker_and_decision_models.py) / [`REPORT.md`](../experiments/info_theory/REPORT.md) | [`info_theory_model_ceilings.png`](../experiments/info_theory/plots/info_theory_model_ceilings.png) | **`jina-reranker-v3.5`**: Top-1 **`0.750`** vs Dense `0.613` (`+13.7 pp`, **`+0.73 bits`**, `+17/-6`), needs calibration (`ECE=0.413`). `valen-decision-1.5-2b`: `0.512` (`-0.68 bits`, rejected). `laya`: unsupported arch. |
| **E11** | **All 6 Local LLMs (`0.5B → 7B`): GBNF Entropy Cut & STRATA Surprisal** | [`exp3_llms_capacity_gbnf_and_passk.py`](../experiments/info_theory/exp3_llms_capacity_gbnf_and_passk.py) / [`REPORT.md`](../experiments/info_theory/REPORT.md) | [`info_theory_model_ceilings.png`](../experiments/info_theory/plots/info_theory_model_ceilings.png) | STRATA cuts ground-truth code surprisal by **`+38.8` to `+55.4 bits`** (2.6×–3.3×). **`qwen3-0.6b-instruct` ties `Qwen2.5-Coder-7B` at `0.95` Choice Top-1** (`86%` vs `91%` entropy cut). |
| **E12** | **STRATA Layer DPI Ledger, Clarification EIG & MDL Gain** | [`exp4_strata_dpi_and_clarification.py`](../experiments/info_theory/exp4_strata_dpi_and_clarification.py) / [`REPORT.md`](../experiments/info_theory/REPORT.md) | — | **#1 bottleneck:** `Universe H(U) = 10.45 → L1 Dense = 7.97` (**`-2.48 bits`**). Clarification EIG = **`1.000 bit/question`**. MDL factoring = **`5.95×`** (1.4K) and **`6.29×`** (30K). |

*(Plus M8 Upgrade Verification: [`exp5_m8_upgrade_verification.py`](../experiments/info_theory/exp5_m8_upgrade_verification.py) / [`results_exp5_m8_verify.json`](../experiments/info_theory/results_exp5_m8_verify.json).)*

---

## Section B — Completed Verdict-Driven Follow-Up Experiments (`F1`–`F6`)

Combined runner: [`run_all.py`](../experiments/followup_suite/run_all.py) | Full report: [`REPORT.md`](../experiments/followup_suite/REPORT.md) | Plot: [`followup_f1_to_f6_summary.png`](../experiments/followup_suite/plots/followup_f1_to_f6_summary.png) (`54.58s`).

| ID | Experiment | Trigger | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **`F1`** | **Contrastive Residual Metric Adapter vs. Doc-Only PCA Whitening** ([`exp_f1_contrastive_residual_metric.py`](../experiments/followup_suite/exp_f1_contrastive_residual_metric.py)) | E9 | Recovers **`+12 to +24 pp`** vs. PCA whitening on all 5 embedders. Beats raw on `Qwen3-Embedding-0.6B-GGUF` (`0.367 → 0.407`, **`+4.0 pp`**) and `jina-v5-small` (`0.453 → 0.467`, **`+1.3 pp`**); `embeddinggemma-300m` stays tightly aligned (`0.633` raw vs `0.627` contrastive, MI `8.30 → 8.32`). |
| **`F2`** | **Platt-Calibrated `jina-reranker-v3.5` Conformal Bands** ([`exp_f2_platt_conformal_reranker.py`](../experiments/followup_suite/exp_f2_platt_conformal_reranker.py)) | E10 | Held-out **ECE `0.4160 → 0.0271` (`-93.5%`)**, **Brier `0.2306 → 0.0385` (`6.0×` lower)**, **NLL `0.6531 → 0.1409` (`4.6×` lower)**, Top-1 invariant **`0.783 → 0.783`**. Conformal set size `1.43` (`α=0.05`, cov `0.900`) and `1.27` (`α=0.10`, cov `0.883`). |
| **`F3`** | **Asymmetric Dual-Encoder Channel (`embeddinggemma-300m` + `embeddinggemma-2`)** ([`exp_f3_dual_encoder_channel.py`](../experiments/followup_suite/exp_f3_dual_encoder_channel.py)) | E9 | Symmetric 50/50 blend lifts Top-1 to `0.653` (MI `8.44 bits`). **Asymmetric Dual-Channel (`300m + g2 + BM25 Pairwise Convex` + `g2` OOD gate)** achieves **Top-1 `0.853` (`+22.0 pp`), Top-5 `0.973`, MRR `0.910`, MI `10.01 / 10.45 bits` (`95.8%` of universe entropy!), OOD AUROC `0.763`, OOD JS `0.241 bits`**. |
| **`F4`** | **Small-Model Choice-vs-Open-Body Scaling Law** ([`exp_f4_f5_llm_scaling_and_semantic_passk.py`](../experiments/followup_suite/exp_f4_f5_llm_scaling_and_semantic_passk.py)) | E11 | **`qwen3-0.6b-instruct` hits `1.00` Choice Top-1 (16/16), tying `Qwen2.5-Coder-7B` (`1.00`)** at 1/12th the size (vs. `qwen2.5-coder-1.5b` `0.88`, `qwen3.5-0.8b` `0.31`). On open-body J2 expressions, `7B` wins monotonically (`11.2` bits vs `12.7 / 13.7 / 15.2`). **Validates heterogeneous `0.6B` router + `7B` J2 hole-filler!** |
| **`F5`** | **Semantic-Span Rate–Distortion Curve $R(D)$ (`R0 → R1 → R2`)** ([`exp_f4_f5_llm_scaling_and_semantic_passk.py`](../experiments/followup_suite/exp_f4_f5_llm_scaling_and_semantic_passk.py)) | E11 | STRATA context (`R2`, ~56 tokens) cuts canonical API-span surprisal **`3.1×–3.8×`** across all 4 LLMs (`qwen3.5-0.8b`: `36.6 → 9.7 bits`, `API Pass@8: 0.007 → 0.046`; `qwen3-0.6b`: `40.0 → 11.1 bits`, `Pass@8: 0.004 → 0.028`; `7B`: `33.4 → 10.6 bits`, `Pass@8: 0.002 → 0.017`). |
| **`F6`** | **Real Library Sub-Namespace Partitioning (`pandas` & `numpy`)** ([`exp_f6_real_library_subnamespaces.py`](../experiments/followup_suite/exp_f6_real_library_subnamespaces.py)) | E1 + E6 | Crowding drops **`3.57×`** on `pandas` (`22.6 → 6.3`) and **`2.90×`** on `numpy` (`14.9 → 5.2`). **Oracle sub-NS Top-1 jumps `+21.9 pp` on `pandas` (`0.537 → 0.756`) and `+15.2 pp` on `numpy` (`0.565 → 0.717`)**, while naive hard top-2 centroid routing loses recall (`0.658 / 0.783`, Top-1 `0.488 / 0.543`) — proving production should **soft-boost** or **reranker-route** sub-namespaces rather than hard-pruning! |

---

## Section C — Completed Live End-to-End GPU Validation (`F7`)

Aggregator: [`summarize_f7.py`](../experiments/f7_live_validation/summarize_f7.py) | Full report: [`REPORT.md`](../experiments/f7_live_validation/REPORT.md) | JSON: [`results_f7_spot_v22.json`](../experiments/f7_live_validation/results_f7_spot_v22.json).

- **Live stack (`spot_v22` vs. `spot_v21`):** `embeddinggemma-300m` + `jina-reranker-v3.5`, dynamic $V_{\text{eff}}(\beta)$ Stage-2 grammar pruning, default HiGHS MILP warm-start (`.values()` bug fixed), SuperGlue OT & path-detour telemetry, shrinkage Riemannian MRR gate, Platt calibration helper, and strict intent gates.

| Arm (5 tasks each) | `spot_v21` Pass | `spot_v22` Pass | Wall (`v22`) | Dynamic `V_eff / k_eff` Range | Key Verified Outcome |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`internal_full_08`** (`qwen3.5-0.8b`) | `1/5` | **`1/5`** | `103.0s` | `1.00–7.07` / `1.00–7.33` | `v2_nl_vague_ml`: `UNEXPECTED_SYNTHESIS` → safely refused (`ENTAILMENT_MISMATCH`); `haystack_1049`: `ENTAILMENT_MISMATCH` → `CERTIFIED_SMC` (`SPEC_FAILED`); `canonical`: `UNCOMPOSABLE_TYPES` → `FORMAT_MISMATCH` (`joblib.load` on `input.csv`). |
| **`internal_full_06`** (`qwen3-0.6b`, **`F4` live**) | — | **`2/5` (`40%`)** | **`56.4s`** | `1.00–3.87` / `1.00–4.00` | **Directly validates `F4` live:** beats `qwen3.5-0.8b` (`2/5` vs `1/5`) at **`1.8×` faster total wall time** (`56.4s` vs `103.0s`). Passed `v2_nl_sqlite_pandas` (`5.6s`, `V_eff=1.18`) and `v2_haystack_aetheris_1049_noise` (`27.9s`, `V_eff=1.03`, `SDK spec compliant`). |
| **`internal_full_7b`** (`Qwen2.5-Coder-7B`) | `1/5` | **`1/5`** | `449.8s` | `1.65–5.29` / `1.95–5.71` | `control_flow` `PASSED` (`25.1s`, `BOUNDARY_VERIFIED`). `unvague_game`: `ENTAILMENT_MISMATCH` → `AMBIGUITY` (22 tied derivations, `H_norm=0.827, I_top2=0.0003 bits`). `canonical` & `user_etl_sqlite` remained `UNCOMPOSABLE_TYPES`. |
| **`bigcodebench_7b`** (`7B`, Profile E) | `0/5` | **`0/5`** | `512.6s` | — *(J2 direct)* | All `5/5` tasks reached **`BOUNDARY_VERIFIED`** (`BigCodeBench_142` upgraded from `OPEN_WORLD_UNVERIFIED`), `0` refused; all failed unit assertions (`1–5` failures) — confirming the open-body semantic/algorithmic oracle gap. |

### Honest Remaining Bottlenecks Surfaced by `F7`
- **`canonical`:** `0.8b` binds `input.csv` to `joblib.load` (`FORMAT_MISMATCH`); `0.6b` calls `'str'.read_text` (`SANDBOX_ERROR`); `7B` emits `PD_SERIES_INIT` without an upstream carrier (`UNCOMPOSABLE_TYPES`).
- **`user_etl_sqlite` (`7B`):** `PD_SET_COLUMN:degenerate_self_alias(df1)` and `PD_TO_SQL.con` wiring mismatch (`UNCOMPOSABLE_TYPES`).
- **`unvague_game` (`7B`):** Exact `AMBIGUITY` across 22 winning-tier derivations (`H_norm=0.827`) — prime target for EIG-based active clarification (`E12`).
- **`v2_nl_vague_game` / `v2_nl_vague_ml`:** Safely refused on all 3 models, scored as `WRONG_REFUSAL_CATEGORY` (`ENTAILMENT_MISMATCH` / `OUT_OF_UNIVERSE` vs. benchmark's expected refusal taxonomy list).
- **`BigCodeBench` (`7B`, Profile E):** `5/5` `BOUNDARY_VERIFIED` with `1–5` failing unit assertions — motivates executable behavioral oracles / Best-of-$K$ J2 hole selection.

*(Next full benchmark matrix: `v9` across `internal_full`, `BFCL`, `DS-1000`, and `BigCodeBench` adding `qwen3-0.6b-instruct` and Heterogeneous `0.6B` Router + `7B` J2 Hole-Filler.)*

---

## Section D — J2 / Open-Domain Improvement Experiments (`J2-E1`–`J2-E4`)

Full report: [`REPORT.md`](../experiments/j2_open_domain/REPORT.md) | Plot: [`j2_open_domain_summary.png`](../experiments/j2_open_domain/plots/j2_open_domain_summary.png).

| ID | Experiment | Script / Artifact | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **`J2-E1`** | **Bounded $k$-Hop Coercion & Local Deterministic AST Patching** | [`exp_j2_e1_local_ast_patching.py`](../experiments/j2_open_domain/exp_j2_e1_local_ast_patching.py) / [`results_j2_e1.json`](../experiments/j2_open_domain/results_j2_e1.json) | 30 broken snippets (24 repairable, 6 OOD negative controls): `baseline_1h` **`7/24 (29.2%)`** → `khop_2h` **`12/24 (50.0%)`** → `khop_2h_plus_local_sig` **`24/24 (100.0%)`**, ALL with **`0/6 (0.0%)` false-repair** in `<0.1 ms` (0 LLM tokens). |
| **`J2-E2`** | **Best-of-$K$ + Edge Witnesses + Dual-Execution Consensus (`BigCodeBench`, `7B`)** | [`results_j2_e2_summary.json`](../experiments/j2_open_domain/results_j2_e2_summary.json) | Scaling `K=1 → 3 → 6` kept **`5/5 BOUNDARY_VERIFIED`** and fixed `BigCodeBench_208` from `errors=5` → `failures=1` (`best_of_k`), but real `Pass@1` remained `0/5`: self-tests reached `3/3`, `4/5`, `5/6` while hidden tests failed (correlated LLM blind spots + `edge_witnesses_checked=0` due to unannotated starter signatures & missed `SpecAnchors`). |
| **`J2-E3`** | **Pure J1 vs. STRATA Hybrid (`J1 → J2`) vs. Whole-Function J2 (`7B`)** | [`exp_j2_e3_j1_skeleton_vs_j2.py`](../experiments/j2_open_domain/exp_j2_e3_j1_skeleton_vs_j2.py) / [`results_j2_e3_7b.json`](../experiments/j2_open_domain/results_j2_e3_7b.json) | `n=4` multi-step tasks (all `4/4` resource-balanced): `pure_j1` `1/4` (`CERTIFIED_SMC`, `153.1s`) → **`strata_hybrid` `2/4`** (kept `CERTIFIED_SMC` on SQLite + rescued `control_flow`, `169.6s`) vs. `whole_j2` `2/4` (`BOUNDARY_VERIFIED`, `37.3s`, **`4.5×` faster**). |
| **`J2-E4`** | **Static Reverse-Lifting Verification Audit (Free J2 Code → Morphism Graph)** | [`exp_j2_e4_reverse_lifting.py`](../experiments/j2_open_domain/exp_j2_e4_reverse_lifting.py) / [`results_j2_e4.json`](../experiments/j2_open_domain/results_j2_e4.json) | Across `52` trajectories (`9` pass / `43` fail): `spec_anchor_coverage` AUROC **`0.566`**, `lifted_morphism_coverage` **`0.430`**, `composite_score` **`0.407`**, `-dead_intermediates` **`0.305`** — confirming empirically that static AST checks cannot break the `BOUNDARY_VERIFIED` algorithmic gap without executable semantic/behavioral oracles. |

---

## Section E — Locked Final Benchmark Matrix (`final_matrix_v9` vs. `final_matrix_v8_final`)

Runner: [`run_v9.sh`](../test_logs/final_matrix_v9/run_v9.sh) | Aggregator: [`summarize_v9.py`](../test_logs/final_matrix_v9/summarize_v9.py) | Master table: [`master_summary.md`](../test_logs/final_matrix_v9/master_summary.md) | JSON: [`master_summary.json`](../test_logs/final_matrix_v9/master_summary.json).

- **All 16/16 sequential stages completed cleanly (`exit 0`)** on `embeddinggemma-300m` + `jina-reranker-v3.5`, Schema v9 (`1,401` morphisms, `273` carrier edges, `741` typestates), exact frozen `v5`/`v8` slices (`--seed 42`).

| Suite | Arm | `v8` Pass / Acc | `v9` Pass / Acc | Tiers (`SMC / BV / REF`) | `v9` Wall (s) | Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `internal_full` (30) | `7B` (`O+RR`) | `53.3% / 80.0%` | **`46.7% / 73.3%`** (`14 / 22`) | `15 / 2 / 13` | `896.6` | `175,637` |
| `internal_full` (30) | `Hetero 0.6B+7B` | `—` | **`40.0% / 63.3%`** (`12 / 19`) | `14 / 2 / 14` | `12,149.8`* | `192,450` |
| `internal_full` (30) | `0.6B` (`O+RR`) | `—` | **`40.0% / 60.0%`** (`12 / 18`) | `12 / 0 / 18` | **`548.0`** | `253,310` |
| `internal_full` (30) | `0.8B` (`O+RR`) | `16.7% / 40.0%` | **`26.7% / 43.3%`** (`8 / 13`) | `12 / 0 / 18` | `1,016.2` | `226,405` |
| `bfcl` (120) | `7B` (`O+RR`) | `58.3% / 85.0%` | **`59.2% / 87.5%`** (`71 / 105`) | `80 / 0 / 40` | `707.4` | `340,507` |
| `bfcl` (120) | `0.6B` (`O+RR`) | `—` | **`42.5% / 75.0%`** (`51 / 90`) | `65 / 0 / 55` | **`239.6`** | `373,497` |
| `bfcl` (120) | `0.8B` (`O+RR`) | `46.7% / 66.7%` | **`45.8% / 69.2%`** (`55 / 83`) | `74 / 0 / 46` | `560.6` | `400,747` |
| `ds1000` (40) | `7B` (`E+RR`) | `57.5%` | **`60.0%`** (`24/40`) | `0 / 35 / 1` | `1,000.9` | `149,449` |
| `ds1000` (40) | `Hetero 0.6B+7B` | `—` | **`60.0%`** (`24/40`) | `0 / 35 / 1` | `2,093.8`* | **`113,174`** (`-24.3%`) |
| `ds1000` (40) | `0.6B` (`E+RR`) | `—` | **`17.5%`** (`7/40`) | `0 / 27 / 10` | **`183.2`** | `83,642` |
| `ds1000` (40) | `0.8B` (`E+RR`) | `12.5%` | **`10.0%`** (`4/40`) | `0 / 31 / 6` | `422.9` | `142,246` |
| `bigcodebench` (40) | `7B` (`E+RR`) | `35.0%` | **`35.0%`** (`14/40`) | `0 / 36 / 3` | `2,773.1` | `184,309` |
| `bigcodebench` (40) | `Hetero 0.6B+7B` | `—` | **`35.0%`** (`14/40`) | `0 / 36 / 3` | `3,630.2`* | **`136,533`** (`-25.9%`) |
| `bigcodebench` (40) | `0.6B` (`E+RR`) | `—` | **`2.5%`** (`1/40`) | `0 / 35 / 5` | **`509.8`** | `110,770` |
| `bigcodebench` (40) | `0.8B` (`E+RR`) | `2.5%` | **`5.0%`** (`2/40`) | `0 / 32 / 6` | `778.3` | `169,148` |
| `multilang` (17) | `P0` (Symbolic) | `64.7% / 100.0%` | **`64.7% / 100.0%`** (`11 / 17`) | `11 / 0 / 6` | **`0.1`** | `0` |

*(\*Hetero wall times reflect CPU `n_gpu_layers=0` routing used to fit inside 8 GB VRAM alongside the `7B` J2 model; token counts drop `24–26%` vs. standalone `7B`.)*
