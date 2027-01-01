# J2 / Open-Domain Improvement Experiments (`J2-E1`–`J2-E4`)

Summary plot: [`plots/j2_open_domain_summary.png`](plots/j2_open_domain_summary.png)

## Phase I Core Fixes Landed Before Experiments
- **Primary Typestate Specificity (`src/categorical_planner.py`):** `_match_slot_var` now ranks unifying candidates by exact primary typestate match, exact carrier match, then recency (fixing `PD_TO_SQL.df` selecting `df4: aggregated` over `df2: cleaned`).
- **`sklearn.json` Top-Carrier Hardening:** Tightened 11 estimator/transformer slots (`SK_SELECT_FROM_MODEL`, `SKLEARN_MS_CROSS_VAL_SCORE`, `SK_CROSS_VAL_PREDICT`, `SK_LINEAR_SVC`, `SK_CALIBRATED_CV`, `SK_MULTILABEL_BINARIZER`, `SK_COUNT_VECTORIZER`, `SK_DICT_VECTORIZER`, `SK_GET_FEATURE_NAMES_OUT`, `SK_GET_SUPPORT`) to `BaseEstimator` + exact `sklearn::unfit_estimator` / `sklearn::fit_estimator`.
- **Bounded 2-Hop Lossless AST Coercion (`src/drivers/python/bidirectional_elaborator.py`):** `_find_tier1_coercion_ast(max_hops=2)` composes `e2(e1(arg))` deterministically with `allow_lossy=False`.
- **Compound Edge Witnesses & Latent Crash Fix:** Extended `PythonLanguageDriver.synthesize_edge_witnesses` to handle compound containers + `function_defaults` + `env_sig.module`, wired `synthesize_minimax_adversarial_witness` fallback in `src/strata_pipeline.py`, and fixed a real latent crash in `src/witness_synthesizer.py` (`ct.args[0].lower()` on `CarrierType` objects).
- **Gates:** `check_static.py` OK, `lint_modules.py` `34/34`, `audit_modules.py` `0` errors (`4,995/4,995` 5-axis slots), `contract_test_manifests.py` `487/487`, `pytest tests/` `499/499`.

---

## `J2-E1` — Bounded $k$-Hop Coercion & Local Deterministic AST Patching
Script: [`exp_j2_e1_local_ast_patching.py`](exp_j2_e1_local_ast_patching.py) | Data: [`results_j2_e1.json`](results_j2_e1.json)

| Config | Auto-Repair (24 broken) | False-Repair (6 OOD controls) | Mean Latency |
| :--- | :---: | :---: | :---: |
| `baseline_1h` (`max_hops=1`) | **`7/24` (29.2%)** | `0/6` (`0.0%`) | `0.059 ms` |
| `khop_2h` (`max_hops=2`) | **`12/24` (50.0%)** | `0/6` (`0.0%`) | `0.098 ms` |
| `khop_2h_plus_local_sig` (`2h + unique ED<=2`) | **`24/24` (100.0%)** | `0/6` (`0.0%`) | `0.098 ms` |

*(Note: `baseline_1h` hit `7/24` rather than `6/24` because `CleanTable <: TableFrame` collapsed `2h_6` to a 1-hop `TableFrame -> SeriesVec` edge.)*

---

## `J2-E2` — Best-of-$K$ + Edge Witnesses + Dual-Execution Consensus (`BigCodeBench`, `7B`)
Data: [`results_j2_e2_summary.json`](results_j2_e2_summary.json)

| Arm | Real `Pass@1` | `BOUNDARY_VERIFIED` | LLM Calls | Total Wall | Notable Task Shift |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`arm_a_k1`** (`K=1`, no EW/cons) | `0/5` | **`5/5`** | `26` | `167.0s` | `BigCodeBench_208`: `FAILED (errors=5)` |
| **`arm_b_k3`** (`K=3`, EW+cons) | `0/5` | **`5/5`** | `42` | `511.9s` | `BigCodeBench_208`: **`errors=5 → failures=1`** (`best_of_k`) |
| **`arm_c_k6`** (`K=6`, EW+MM+cons) | `0/5` | **`5/5`** | `48` | `567.9s` | `BigCodeBench_222`: self-test `3/5 → 3/3`, hidden test still `failures=5` |

**Key empirical finding:** Scaling `K` (`1 → 3 → 6`) eliminates runtime crashes (`BigCodeBench_208`: `errors=5 → failures=1`), but **does not break the correlated-error ceiling of LLM-authored self-tests**: candidates pass `3/3`, `4/5`, and `5/6` self-tests while failing hidden semantic assertions. Moreover, `edge_witnesses_checked=0` persisted across all 5 tasks because `BigCodeBench` starter signatures lack type annotations and `extract_specification_anchors` missed `quoted_columns` (`"col3"`, `'Date'`, `'Sales'`) and `expects_dataframe` on `BigCodeBench_110`.

---

## `J2-E3` — Pure J1 vs. STRATA Hybrid vs. Whole-Function J2 (`7B`)
Script: [`exp_j2_e3_j1_skeleton_vs_j2.py`](exp_j2_e3_j1_skeleton_vs_j2.py) | Data: [`results_j2_e3_7b.json`](results_j2_e3_7b.json)

| Mode (`n=4` multi-step tasks) | Exec Pass | Resource Balanced | Total Wall | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`pure_j1`** (SMC only) | `1/4` | **`4/4`** | `153.1s` | Passed `v2_nl_sqlite_pandas` (`CERTIFIED_SMC`) |
| **`strata_hybrid`** (J1 → J2) | **`2/4`** | **`4/4`** | `169.6s` | Kept `CERTIFIED_SMC` on SQLite + rescued `control_flow` (`BOUNDARY_VERIFIED`) |
| **`whole_j2`** (Direct J2) | **`2/4`** | **`4/4`** | **`37.3s`** | `4.5×` faster; `user_etl_sqlite`/`canonical` hit `FileNotFoundError` (no fixture file) |

---

## `J2-E4` — Static Reverse-Lifting Audit (Free J2 Code → Morphism Graph)
Script: [`exp_j2_e4_reverse_lifting.py`](exp_j2_e4_reverse_lifting.py) | Data: [`results_j2_e4.json`](results_j2_e4.json)

- **Trajectories audited:** `52` (`9` pass / `43` fail across `J2-E2`, `J2-E3`, `spot_v22`, `spot_v23`)
- **AUROC:** `spec_anchor_coverage = 0.5659`, `lifted_morphism_coverage = 0.4302`, `composite_score = 0.407`, `neg_dead_intermediates = 0.3049`
- **`composite >= 0.65`:** precision = `0.1538`, recall = `0.4444` (`TP=4, FP=22, FN=5, TN=21`)

**Takeaway:** Once trajectories clear `BOUNDARY_VERIFIED`, static reverse-lifting alone cannot separate hidden algorithmic passes from failures (`AUROC ≈ 0.41–0.57`). Only `spec_anchor_coverage` exceeded random (`0.566`). Closing the `BigCodeBench` gap therefore requires **executable semantic/behavioral oracles** and stronger spec extraction rather than deeper AST heuristics.

---

## Remaining Theory-Limit Gaps Identified by Audit
1. **Manifest top-carrier holes:** `229` remaining `carrier: "any" / "object"` data slots across `modules/*.json` (mainly `numpy`: 81, `pandas`: 48, `cryptography`: 31, `matplotlib`: 23, `python_core`: 22, `sklearn`: 19 after tightening 11).
2. **`extract_specification_anchors` recall gap:** Missed quoted columns (`"col3"`, `'Date'`, `'Sales'`) and prose carrier cues (`'df' is not a DataFrame`) on `BigCodeBench`.
3. **`TypeConstraintOracle` gated off in open-world J2:** `CONSTR: False` on all `BigCodeBench` runs (`allow_external_open_world=True`).
4. **`dual_exec_consensus` weak pass bar:** Accepted candidates passing only `1/4` self-tests (`BigCodeBench_110`).
5. **LLM-authored self-test correlation:** Same 7B model makes aligned mistakes in code and self-tests; true gain needs independent spec-derived/property oracles or stronger verifier models.
