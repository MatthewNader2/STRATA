# STRATA Layer-1 Decision & Reranking Ablation Study: Cross-Encoder Reranking vs. Open-Weight "System One" Decision Models

**Clean (`v2`) Results JSON:** [layer1_decision_ablation_results.json](file:///media/matthew/New%20Volume/grad_test/nstl_prototype/docs/layer1_decision_ablation_results.json)  
**Archived (`v1`, Pre-Audit) Results JSON:** [layer1_decision_ablation_results_v1.json](file:///media/matthew/New%20Volume/grad_test/nstl_prototype/docs/layer1_decision_ablation_results_v1.json)  
**Clean Unified Benchmark Runner:** [eval_decision_layer_v2.py](file:///home/matthew/.gemini/antigravity/brain/f8fc9b8f-86a5-47c3-8dd4-eac64456ba52/scratch/eval_decision_layer_v2.py)

---

## 1. Motivation & Research Question

STRATA's Layer-1 retrieval stack pairs hybrid sparse+dense retrieval (`BM25 + jina-embeddings-v5-text-nano` via Reciprocal Rank Fusion, RRF) with a cross-encoder reranker (`jina-reranker-v3.5`) before Stage-2 categorical composition and schema-grounded parameter binding. Two architectural questions matter for both publication and single-GPU Small Language Model (SLM) deployment:

1. **Reranker Necessity:** Can STRATA disable `jina-reranker-v3.5` (`No Reranker`) to save VRAM and model count without degrading Layer-1 tool selection or out-of-distribution (OOD) rejection?
2. **System-One Decision Model Replacement:** Open-weight "System One" typed decision models (`Laya`, `Kev-0.8B`, `Valen-Decision-1.5-2B`) evaluate structured state + typed questions (`choice`, `noul` predicate) and return calibrated probabilities in a single forward pass without autoregressive decoding. Evaluated fairly on identical full schemas, do they outperform `jina-reranker-v3.5`, and at what VRAM/latency cost?

---

## 2. Experimental Protocol, Hardware & Benchmark Hygiene (`v1 -> v2`)

- **GPU Hardware:** NVIDIA GeForce RTX 3070 Ti Laptop GPU (`8192 MiB` total VRAM; `~7829 MiB` free before runs).
- **Software Environment:** PyTorch `2.8.0+cu129`, `transformers 5.16.1`, `peft 0.19.1`.
- **Sequential Isolation:** Models ran sequentially after releasing prior CUDA state (`gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.reset_peak_memory_stats()`). Query latencies combine hybrid retrieval (`emb_ms`) and CUDA-synchronized (`torch.cuda.synchronize()`) scoring latency.

### Test-Harness Audit & Fixes Between `v1` and `v2`

An audit of `v1` ([layer1_decision_ablation_results_v1.json](file:///media/matthew/New%20Volume/grad_test/nstl_prototype/docs/layer1_decision_ablation_results_v1.json)) uncovered four objective test-construction bugs that unfairly penalized System-One models relative to `jina-reranker-v3.5` (fixed in `v2` without any model-specific tuning or heuristics):

1. **Cross-Task Duplicate Poisoning in BFCL `multiple` (`27/40` tasks):** `v1` padded BFCL `multiple`'s native 2–4 function pools (`avg = 2.77`) up to 8 candidates from a global pool across *other* tasks, injecting semantically identical tools (e.g., `convert_currency` alongside `currency_exchange.convert`, `calculate_gcd` alongside `math.hcf`, `calculate_vehicle_emission` alongside `calculate_emissions`) and scoring them as wrong. `v2` uses each task's authentic local function pool (`2–4` candidates), preserving every pool member even if `MorphismRetriever` gives a low-similarity distractor `0.0` score (which previously left `multiple_145` with only 1 candidate).
2. **Ground-Truth Contradiction (`uni_1_PD_SERIES_NORMALIZE`):** `v1` asked for `"z-score standardization"` while marking `PD_SERIES_NORMALIZE` (`"Normalize values of a pandas Series using min-max scaling."`) as ground truth. `v2` aligns the query to `"normalize series column using min-max scaling"`.
3. **Task B Input Asymmetry & 96-Char Truncation:** `v1` gave `jina-reranker-v3.5` the full `build_morphism_document` (`doc`: module, operation, full typed domain, codomain, complete docstring), whereas System-One models received only a 96-character truncated summary without parameter types stuffed inside `noul` `instructions`, phrased with category-theory jargon (`"with its available domain"`) and custom `criteria`. `v2` passes the exact same `it["doc"]` in `state` and calls each System-One model's native calibrated `noul` head (`criteria = None`).
4. **Prompt Duplication & `Laya` Multi-Choice Budget:** `v2` avoids duplicating `prompt` twice when `query == prompt`, gives `Kev-0.8B` and `Valen-Decision-1.5-2B` full `c["doc"]` on Task A (`0` overflows), and places concise specs in `state` for `Laya` when `len(candidates) > 4` so its `head_max_len = 192` cap does not destroy candidate semantics.

### Frozen Benchmark Tasks (`n = 140` queries total)

- **Task A — Morphism / Tool Routing (`n = 60`):** `40` BFCL `multiple` authentic local pools (`2–4` tools) + `20` single-subgoal NL queries retrieving top-`8` candidates from the compiled STRATA `universe.db` plus `3` held-out unseen domain fixtures (`cryopulse`, `roboguard`, `bioreactorx`).
- **Task B — Binary OOD / Irrelevance Gating (`n = 80`):** `40` BFCL `simple` positives (`label = 1`) vs. `40` BFCL `irrelevance` negatives (`label = 0`) paired with the top-1 local RRF candidate (`it["doc"]`).

### Excluded Larger / Incompatible Candidates

- **`vllm-sr/d3.1-nano` (`2.21B`, `4.15 GB`):** Hub `config.json` pins `transformers_version: 5.17.0` vs. environment `5.16.1`.
- **`Kev-4B`, `Wald-4B`, `Valen-Decision-1.5-4B`, `vllm-sr/d3-mini` (`~8.5–8.7 GB` BF16):** Exceed an `8192 MiB` consumer GPU even standalone under BF16 inference and cannot co-reside with STRATA's generator SLM and embedder.

---

## 3. Clean (`v2`) 5-Way Quantitative Results

All metrics below match [layer1_decision_ablation_results.json](file:///media/matthew/New%20Volume/grad_test/nstl_prototype/docs/layer1_decision_ablation_results.json) verbatim.

| Model | Load (s) | Peak VRAM | Task A Top-1 (`n=60`) | BFCL / Universe Split | Top-3 / MRR | Task A Latency | Task B AUROC (`n=80`) | Best F1 / Acc (`opt th`) | Acc@0.55 (`FP`/`FN`) | Task B Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Reranker** (`Bi-Encoder + BM25 RRF`) | `3.583` | **`1099.2 MB`** | `91.67%` | `38/40 (0.950)` / `17/20 (0.850)` | `100.0%` / `0.9556` | **`111.06 ms/q`** | `0.8469` | `0.8276` / `81.25%` (`0.4549`) | `71.25%` (`7` / `16`) | **`57.44 ms/q`** |
| **Current Reranker** (`jina-reranker-v3.5`) | **`1.161`** | `1222.7 MB` | `98.33%` | `40/40 (1.000)` / `19/20 (0.950)` | `100.0%` / `0.9917` | `153.48 ms/q` | `0.9544` | `0.9136` / `91.25%` (`0.6335`) | `87.50%` (`10` / **`0`**) | `79.25 ms/q` |
| **Laya** (`ModernBERT-large RLCD`) | `4.876` | `2329.8 MB` | `86.67%` | `37/40 (0.925)` / `15/20 (0.750)` | `96.67%` / `0.9228` | `136.06 ms/q` | `0.7472` | `0.7835` / `73.75%` (`0.7214`) | `68.75%` (`24` / `1`) | `78.68 ms/q` |
| **Kev-0.8B** (`Qwen3.5-0.8B-Base`, `bf16`) | `3.996` | `1579.8 MB` | `91.67%` | `39/40 (0.975)` / `16/20 (0.800)` | `100.0%` / `0.9556` | `279.86 ms/q` | `0.9437` | `0.9286` / `92.50%` (`0.5762`) | `91.25%` (`6` / `1`) | `205.25 ms/q` |
| **Valen-Decision-1.5-2B** (`Qwen3.5-2B`, `bf16`) | `5.258` | `4348.8 MB` | **`100.00%`** | **`40/40 (1.000)` / `20/20 (1.000)`** | **`100.0%` / `1.0000`** | `237.98 ms/q` | **`0.9656`** | **`0.9524` / `95.00%`** (`0.5564`) | **`93.75%` (`5` / `0`)** | `135.88 ms/q` |

---

## 4. Detailed Per-Trial Observations & Failure Analysis (`v2`)

### Trial 1 — `No Reranker` (`Bi-Encoder + BM25 RRF`)
- **Task A (`91.67%`, `5` errors):** Confused `weather.get_by_coordinates_date` vs. `weather.get_forecast_by_coordinates` (`multiple_5`), `electromagnetism.biot_savart_law` vs. `ampere_law` (`multiple_40`), `NUMPY_MEAN_ALL` vs. `NUMPY_NDARRAY_MEAN`, `CV2_GAUSSIAN_BLUR` vs. `PILLOW_FILTER_GAUSSIAN_BLUR`, and `CRYPTO_SHA256_ONESHOT_DIGEST` vs. `CRYPTO_SHA256_ONESHOT_HEX`.
- **Task B (`0.8469` AUROC, `71.25%` Acc@0.55):** Cosine/RRF similarity cannot act as an entailment probability (`16` false negatives + `7` false positives at `0.55`). Disabling the reranker remains clearly harmful.

### Trial 2 — `Current Reranker` (`jina-reranker-v3.5`, Compute-Pareto Winner)
- **Task A (`98.33%`, `1` error):** `40/40 (1.000)` on BFCL `multiple` and `19/20` on Universe+Fixtures; its single miss is `uni_8_CV2_GAUSSIAN_BLUR` (scored `PILLOW_FILTER_GAUSSIAN_BLUR` `0.7441` above `CV2_GAUSSIAN_BLUR` `0.6390`).
- **Task B (`0.9544` AUROC, `87.50%` Acc@0.55 -> `91.25%` Best Acc at `0.6335`):** `0` false negatives at `0.55`, `10` false positives (`calculateFinalPrice` `0.8159`, `sports_analyzer.get_schedule` `0.7065`, `calculate_internal_rate_of_return` `0.6729`, `search_holy_books` `0.6625`, `emission_estimator` `0.6321`, etc.). Raising the cross-encoder threshold near `~0.63` gains `+3.75%` accuracy at zero VRAM/latency cost.
- **Efficiency Advantage:** Only **`1222.7 MB` peak VRAM** (`+123.5 MB` over bi-encoder alone), **`1.161 s` load**, `153.48 ms/q` Task A / `79.25 ms/q` Task B.

### Trial 3 — `Laya` (`ModernBERT-large` RLCD)
- **Task A (`86.67%`, `8` errors):** Fixing the BFCL duplicate bug lifted BFCL `multiple` from `77.5%` to `92.5%` (`37/40`), but 8-way Universe selection remained weak (`15/20 = 75.0%`: confused `PD_SERIES_NORMALIZE` with `MinMaxScaler.transform`, `NUMPY_MEAN_ALL` with `NUMPY_NDARRAY_MEAN`, `CV2_*` with `PILLOW_*`, and `CRYOPULSE_OPEN_CRYO_VESSEL` with `BIOREACTORX_OPEN_VESSEL`).
- **Task B (`0.7472` AUROC, `68.75%` Acc@0.55):** With full structured `build_morphism_document` specs in `state` and `criteria=None`, Laya produced **`24/40` false positives** (`0.60–0.96`), confirming that this `512`-token ModernBERT encoder is unstable on dense typed API specifications without custom rubric engineering.

### Trial 4 — `Kev-0.8B` (`jaredpalmer/kev-0.8b`, `Qwen3.5-0.8B-Base` LoRA)
- **Task A (`91.67%`, `5` errors):** Cleanly removes the `v1` artifact (`BFCL multiple` jumped from `90.0%` to `39/40 = 97.5%`, only missing `multiple_5`), though 8-way STRATA universe routing (`16/20 = 80.0%`) still confused typed variants (`PD_DF_CORR` vs. `PD_CORR`, `NUMPY_MEAN_ALL` vs. `NUMPY_NDARRAY_MEAN`, `CV2_GAUSSIAN_BLUR` vs. `PILLOW_FILTER_GAUSSIAN_BLUR`, `CRYPTO_SHA256_ONESHOT_DIGEST` vs. `HEX`).
- **Task B (`0.9437` AUROC, `91.25%` Acc@0.55):** Well calibrated (`best_acc_th = 0.5762`, `92.50%` best accuracy, `6 FP / 1 FN` at `0.55`), outperforming `jina-reranker-v3.5` on `Acc@0.55` (`91.25%` vs. `87.50%`) and Best Acc (`92.50%` vs. `91.25%`), at **`2.6x` slower latency** (`205.25 ms/q` vs. `79.25 ms/q`) due to row-by-row hybrid GatedDeltaNet execution.

### Trial 5 — `Valen-Decision-1.5-2B` (`Valen-Team/Valen-Decision-1.5-2B`, Accuracy Winner Across Both Tasks)
Once `v1`'s duplicate distractors, contradictory GT label, and `96`-char truncation bugs were fixed:
- **Task A — Perfect `100.0%` (`60/60`, `0` errors, `1.0000` MRR):** Scored **`40/40 (1.000)`** on BFCL `multiple` and **`20/20 (1.000)`** on Universe + Unseen Fixtures, resolving all fine-grained type/module pairs (`CV2_GAUSSIAN_BLUR` vs. `PILLOW_FILTER_GAUSSIAN_BLUR`, `PD_SERIES_NORMALIZE` vs. `MinMaxScaler.transform`, `NUMPY_MEAN_ALL` vs. `NUMPY_NDARRAY_MEAN`, `CRYPTO_SHA256_ONESHOT_DIGEST` vs. `HEX`, plus all unseen hardware/bio fixtures).
- **Task B — Highest Overall Discrimination & Tight Default Calibration (`0.9656` AUROC, `95.00%` Best Acc, `93.75%` Acc@0.55):**
  - Beat **every** tested model on AUROC (`0.9656` vs. `0.9544` `jina`, `0.9437` `Kev`, `0.8469` `RRF`, `0.7472` `Laya`).
  - Optimal threshold is naturally calibrated right at STRATA's existing `0.55` gate (`best_acc_th = 0.5564`), giving **`93.75%` Acc@0.55 (`5 FP / 0 FN`)** vs. `jina-reranker-v3.5`'s `87.50%` (`10 FP / 0 FN`).
  - Its `5` remaining FPs at `0.55` are genuinely subtle semantic traps also shared by `jina-reranker-v3.5` and `Kev-0.8B` (e.g., `irrelevance_60` asking for final price with discount + tax but omitting `price` -> `0.9957`; `irrelevance_228` asking local time in Sydney against `get_local_time` -> `0.9749`; `irrelevance_180` asking *who* plays vs. `sports_analyzer.get_schedule` -> `0.9204`; `irrelevance_108` `emission_estimator` -> `0.7436`; `irrelevance_222` `grocery_store.item_details` -> `0.5516`).
- **Compute Cost Trade-Off:** Consumes **`4348.8 MB` peak VRAM (`3.56x` `jina-reranker-v3.5`)** and runs at **`237.98 ms/q` Task A / `135.88 ms/q` Task B (`1.55x–1.71x` slower)** with `5.258 s` cold load.

---

## 5. Paper Synthesis: Dual-Optima Pareto Frontier

Clean evaluation establishes a clear **Accuracy vs. Resource Pareto Frontier** rather than a trivial winner:

1. **System-One Block-Bidirectional Decision Models (`Valen-Decision-1.5-2B`) Are Strictly More Accurate When Fed Clean Typed Schemas:** Under the fixed protocol (`0` duplicate poisoning, consistent docstrings, full typed `build_morphism_document` specs, native `criteria=None`), `Valen-Decision-1.5-2B` achieves **`100.0%` Layer-1 routing** (`+1.67 pts` over `jina-reranker-v3.5`, `+8.33 pts` over `Kev-0.8B`/`No Reranker`) and **`0.9656` OOD AUROC / `95.00%` best accuracy** (`+6.25 pts` at `@0.55` over `jina-reranker-v3.5`) **zero-shot**, with zero domain fine-tuning.
2. **Cross-Encoder Rerankers (`jina-reranker-v3.5`) Remain Optimal for Tight-VRAM Single-GPU SLM Co-Residency (`<= 8 GB`):** `Valen-Decision-1.5-2B` requires **`4348.8 MB`** just for Layer 1 (`>55%` of an `8192 MiB` GPU before loading an SLM generator and `1099.2 MB` embedder). By contrast, `jina-reranker-v3.5` fits in **`1222.7 MB`** (`3.56x` smaller), runs **`1.55x–1.71x` faster**, and retains **`98.33%` Task A / `0.9544` Task B AUROC** (`91.25%` accuracy once thresholded at `~0.63`).
3. **Practical Recommendation:**
   - **Resource-Constrained Edge / 8 GB Single-GPU Default:** Retain **`jina-reranker-v3.5`** (with threshold calibration toward `~0.63`), never disable reranking (`-6.66 pts` Task A, `-0.1075` AUROC).
   - **High-Accuracy Tier / Sequential VRAM Offload or >=12 GB GPU:** **`Valen-Decision-1.5-2B`** is verified superior to `jina-reranker-v3.5` across both candidate routing and OOD rejection and is a strong drop-in Layer-1 decision upgrade.
