# `F7` — Live End-to-End GPU Validation (`spot_v22` vs. `spot_v21`)

- **Embedder Upgrade:** `embeddinggemma-300m` (M7 winner) + `jina-reranker-v3.5`
- **Active Core Stack:** Dynamic $V_{\text{eff}}(\beta)$ Stage-2 pruning, MILP warm-start (`.values()` fix), SuperGlue OT & path-detour telemetry, shrinkage Riemannian MRR gate, Platt calibration helper, strict intent gates.

## internal_full_08 (qwen3.5-0.8b)
- **Pass:** `1/5` → **`1/5`** | **Acceptable:** `1/5` → **`1/5`**

| Task | `spot_v21` | `spot_v22` | Tier (`v22`) | Wall (`v22` ms) | `V_eff` / `k_eff` | Detail |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `canonical` | `UNCOMPOSABLE_TYPES` | **`FORMAT_MISMATCH`** | `REFUSED` | `16950` | `7.073 / 7.333` | joblib.load.filepath:input.csv!<= File[Model, Joblib] |
| `v2_haystack_aetheris_1049_noise` | `ENTAILMENT_MISMATCH` | **`SPEC_FAILED`** | `CERTIFIED_SMC` | `54933` | `1.266 / 1.500` | missing=['unwrap_phase_residues', 'solve_zernike_wavefront', 'export_phase_lut']; forbidden=['dump_r |
| `v2_nl_sqlite_pandas` | `PASSED` | **`PASSED`** | `CERTIFIED_SMC` | `13564` | `1.467 / 2.000` | Live GEVR Sandbox verified + all literals consumed |
| `v2_nl_vague_game` | `WRONG_REFUSAL_CATEGORY:ENTAILMENT_MISMATCH` | **`WRONG_REFUSAL_CATEGORY:ENTAILMENT_MISMATCH`** | `REFUSED` | `8612` | `1.053 / 1.000` | Expected refusal in ['AMBIGUITY', 'AMBIGUOUS_DERIVATION', 'MISSING_EXTERNAL_ASSET', 'REFINEMENT_VIOL |
| `v2_nl_vague_ml` | `UNEXPECTED_SYNTHESIS` | **`WRONG_REFUSAL_CATEGORY:ENTAILMENT_MISMATCH`** | `REFUSED` | `8919` | `1.000 / 1.000` | Expected refusal in ['AMBIGUITY', 'AMBIGUOUS_DERIVATION', 'MISSING_EXTERNAL_ASSET', 'REFINEMENT_VIOL |

*Total arm wall time:* `80.1s` (`v21`) → **`103.0s`** (`v22`)

## internal_full_06 (qwen3-0.6b, F4 live check)
- **Pass:** **`2/5`** | **Acceptable:** **`2/5`** *(new `F4` validation arm)*

| Task | `spot_v21` | `spot_v22` | Tier (`v22`) | Wall (`v22` ms) | `V_eff` / `k_eff` | Detail |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `canonical` | `—` | **`SANDBOX_ERROR`** | `REFUSED` | `19197` | `1.911 / 2.000` | AttributeError: 'str' object has no attribute 'read_text' Traceback (most recent call last):   File  |
| `v2_haystack_aetheris_1049_noise` | `—` | **`PASSED`** | `CERTIFIED_SMC` | `27912` | `1.031 / 1.125` | SDK spec compliant |
| `v2_nl_sqlite_pandas` | `—` | **`PASSED`** | `CERTIFIED_SMC` | `5647` | `1.185 / 1.667` | Live GEVR Sandbox verified + all literals consumed |
| `v2_nl_vague_game` | `—` | **`WRONG_REFUSAL_CATEGORY:ENTAILMENT_MISMATCH`** | `REFUSED` | `2223` | `3.871 / 4.000` | Expected refusal in ['AMBIGUITY', 'AMBIGUOUS_DERIVATION', 'MISSING_EXTERNAL_ASSET', 'REFINEMENT_VIOL |
| `v2_nl_vague_ml` | `—` | **`WRONG_REFUSAL_CATEGORY:ENTAILMENT_MISMATCH`** | `REFUSED` | `1462` | `1.000 / 1.000` | Expected refusal in ['AMBIGUITY', 'AMBIGUOUS_DERIVATION', 'MISSING_EXTERNAL_ASSET', 'REFINEMENT_VIOL |

*Total arm wall time:* **`56.4s`** (`v22`)

## internal_full_7b (Qwen2.5-Coder-7B)
- **Pass:** `1/5` → **`1/5`** | **Acceptable:** `1/5` → **`1/5`**

| Task | `spot_v21` | `spot_v22` | Tier (`v22`) | Wall (`v22` ms) | `V_eff` / `k_eff` | Detail |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `canonical` | `ENTAILMENT_MISMATCH` | **`UNCOMPOSABLE_TYPES`** | `REFUSED` | `81502` | `5.293 / 5.714` | n1:PD_SERIES_INIT:no_upstream_carrier; n2:sklearn.preprocessing.Normalizer.fit_transform.X; n2:NUMPY |
| `control_flow` | `PASSED` | **`PASSED`** | `BOUNDARY_VERIFIED` | `25052` | `2.865 / 3.000` | Live GEVR Sandbox verified + all literals consumed |
| `unvague_game` | `ENTAILMENT_MISMATCH` | **`AMBIGUITY`** | `REFUSED` | `286629` | `1.653 / 1.947` | AMBIGUITY: indecisive posterior across 22 winning-tier derivations (H_norm=0.827, margin=0.008, I_to |
| `user_etl_sqlite` | `UNCOMPOSABLE_TYPES` | **`UNCOMPOSABLE_TYPES`** | `REFUSED` | `39116` | `2.315 / 2.600` | n3:PD_COLUMN_EXTRACT.table; n3:PD_SET_COLUMN:degenerate_self_alias(df1); n5:PD_TO_SQL.con; n5:SQLITE |
| `v2_nl_vague_game` | `WRONG_REFUSAL_CATEGORY:OUT_OF_UNIVERSE` | **`WRONG_REFUSAL_CATEGORY:OUT_OF_UNIVERSE`** | `REFUSED` | `17479` | `2.231 / 2.667` | Expected refusal in ['AMBIGUITY', 'AMBIGUOUS_DERIVATION', 'MISSING_EXTERNAL_ASSET', 'REFINEMENT_VIOL |

*Total arm wall time:* `377.2s` (`v21`) → **`449.8s`** (`v22`)

## bigcodebench_7b (Qwen2.5-Coder-7B, Profile E)
- **Pass:** `0/5` → **`0/5`** | **Acceptable:** `0/5` → **`0/5`**

| Task | `spot_v21` | `spot_v22` | Tier (`v22`) | Wall (`v22` ms) | `V_eff` / `k_eff` | Detail |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `BigCodeBench_110` | `RUNTIME_ERROR` | **`RUNTIME_ERROR`** | `BOUNDARY_VERIFIED` | `115089` | `—` | FAILED (failures=1) |
| `BigCodeBench_142` | `RUNTIME_ERROR` | **`RUNTIME_ERROR`** | `BOUNDARY_VERIFIED` | `104555` | `—` | FAILED (failures=1) |
| `BigCodeBench_208` | `RUNTIME_ERROR` | **`RUNTIME_ERROR`** | `BOUNDARY_VERIFIED` | `79113` | `—` | FAILED (failures=1) |
| `BigCodeBench_222` | `RUNTIME_ERROR` | **`RUNTIME_ERROR`** | `BOUNDARY_VERIFIED` | `98459` | `—` | FAILED (failures=5) |
| `BigCodeBench_64` | `RUNTIME_ERROR` | **`RUNTIME_ERROR`** | `BOUNDARY_VERIFIED` | `115392` | `—` | FAILED (failures=5) |

*Total arm wall time:* `528.6s` (`v21`) → **`512.6s`** (`v22`)

