# Phase M7 — Information-Theory & Local-Model Theoretical Ceiling Suite

- Total Runtime: `127.07s` | Universe: `1401` morphisms (`H(U) = 10.45 bits`)
- Best Embedder by InfoNCE MI: **`embeddinggemma-300m`**

## Experiment 1 — All Local Embedders: Capacity, Fano Ceiling & Riemannian Gain
| Embedder | Dim | $V_{\text{sem}}$ (Raw→Riem) | $\rho$ (Raw→Riem) | MI (bits) | Top-1 (Raw→Riem) | Fano Ceiling | Gap | OOD JS (bits) | $V^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `embeddinggemma-2` | `768` | `11.4→63.5` | `123.1→22.1` | `7.77` | `0.553→0.360` | `0.810` | `+0.257` | `0.241` | `2.75` |
| `embeddinggemma-300m` | `768` | `47.2→63.4` | `29.7→22.1` | `7.97` | `0.587→0.343` | `0.826` | `+0.240` | `0.175` | `3.69` |
| `jina-embeddings-v5-text-nano` | `768` | `65.1→63.2` | `21.5→22.2` | `7.13` | `0.450→0.327` | `0.758` | `+0.308` | `0.155` | `4.20` |
| `jina-embeddings-v5-text-small` | `1024` | `74.3→63.3` | `18.9→22.1` | `6.97` | `0.423→0.303` | `0.745` | `+0.322` | `0.193` | `3.72` |
| `Qwen3-Embedding-0.6B-GGUF` | `1024` | `21.3→63.0` | `65.7→22.2` | `5.90` | `0.350→0.277` | `0.654` | `+0.304` | `0.119` | `4.83` |

## Experiment 2 — Reranker & Decision Models (80-Query Top-8 Pool from `embeddinggemma-300m`)
- Dense Top-8 Baseline: Top-1 `0.613`, MRR `0.765`, InfoNCE MI `1.46 bits`, OOD JS `0.175 bits`

| Model | Kind | Top-1 | MRR | MI (bits) | $\Delta I$ vs Dense | Rescues/Reg | OOD JS | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `jina-reranker-v3.5` | `reranker` | `0.750` | `0.865` | `2.19` | `+0.73` | `+17/-6` | `0.191` | `0.237` | `0.413` |
| `laya` | `decision_model` | `0.613` | `1.000` | `0.00` | `-1.46` | `+0/-0` | `0.000` | `0.125` | `0.125` |
| `valen-decision-1.5-2b` | `decision_model` | `0.512` | `0.674` | `0.78` | `-0.68` | `+8/-16` | `0.039` | `0.126` | `0.118` |

## Experiment 3 — All 6 Local LLMs (`0.5B -> 7B`): GBNF Entropy Cut, Surprisal & Pass@K Ceilings (`20` tasks)
| Model | Choice Top-1 | $H_{\text{free}}→H_{\text{choice}}$ (bits) | GBNF Cut | Surprisal Pure→STRATA (bits) | Bit Gain | Pass@1 (P→S) | Pass@8 (P→S) | Pass@16 (P→S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-Coder-7B-Instruct-GGUF` | `0.95` | `1.07→0.10` | `91%` | `63.4→24.6` | `+38.8` | `0.000→0.000` | `0.000→0.000` | `0.000→0.000` |
| `qwen2.5-0.5b-instruct` | `0.60` | `1.33→1.24` | `7%` | `79.5→30.3` | `+49.3` | `0.000→0.000` | `0.000→0.000` | `0.000→0.001` |
| `qwen2.5-coder-0.5b-instruct` | `0.40` | `2.17→2.67` | `-23%` | `73.5→24.2` | `+49.3` | `0.000→0.000` | `0.000→0.000` | `0.000→0.000` |
| `qwen2.5-coder-1.5b-instruct` | `0.90` | `1.19→1.48` | `-25%` | `69.9→24.1` | `+45.8` | `0.000→0.000` | `0.000→0.001` | `0.000→0.002` |
| `qwen3-0.6b-instruct` | `0.95` | `2.07→0.30` | `86%` | `83.2→28.1` | `+55.1` | `0.000→0.000` | `0.000→0.000` | `0.000→0.001` |
| `qwen3.5-0.8b-instruct` | `0.55` | `2.90→1.86` | `36%` | `80.7→25.2` | `+55.4` | `0.000→0.001` | `0.000→0.007` | `0.000→0.013` |

## Experiment 4 — STRATA Layer DPI Bit-Loss Ledger, Clarification EIG & MDL Gain
- **Stage bits:** `[('Universe_H(U)', 10.4522), ('L1_Dense_Raw', 7.9699), ('L1_Riemannian+Rerank', 8.6984), ('L1.5_LLM_Choice', 8.4134)]`
- **Worst Bottleneck:** **`Universe_H(U)->L1_Dense_Raw`** (DPI monotone: `False`)
- **Mean Best-Slot Active Clarification EIG:** `1.000 bits/question`
- **MDL Factoring Compression:** `1,401 -> 70` schemes = **`5.95x`**; `30,000 -> 350` schemes = **`6.29x`**

Plot saved to `/media/matthew/New Volume/grad_test/nstl_prototype/experiments/info_theory/plots/info_theory_model_ceilings.png`.
