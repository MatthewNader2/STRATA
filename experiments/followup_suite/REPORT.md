# Follow-Up Experiments Suite (`F1`–`F6`) Report

- Total Runtime: `54.58s` | Plot: `plots/followup_f1_to_f6_summary.png`

## `F1` — Contrastive Residual Metric vs. Doc-Only PCA Whitening (Held-Out 150 Queries)
| Embedder | Raw Top-1 | PCA Whiten Top-1 | **Contrastive Top-1** | $\alpha^*$ | Raw→Contrastive MRR | Raw→Contrastive MI | $V_{\text{sem}}$ (Raw→Contr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `embeddinggemma-2` | `0.587` | `0.400` | **`0.520`** (`-0.067`) | `1.00` | `0.704→0.657` | `8.02→7.84` | `11.4→12.3` |
| `embeddinggemma-300m` | `0.633` | `0.387` | **`0.627`** (`-0.007`) | `0.30` | `0.734→0.733` | `8.30→8.32` | `47.2→49.1` |
| `jina-embeddings-v5-text-nano` | `0.507` | `0.367` | **`0.493`** (`-0.013`) | `1.00` | `0.624→0.621` | `7.50→7.48` | `65.1→62.4` |
| `jina-embeddings-v5-text-small` | `0.453` | `0.327` | **`0.467`** (`+0.013`) | `1.00` | `0.585→0.594` | `7.30→7.33` | `74.3→74.0` |
| `Qwen3-Embedding-0.6B-GGUF` | `0.367` | `0.253` | **`0.407`** (`+0.040`) | `0.75` | `0.491→0.524` | `6.30→6.34` | `21.3→21.5` |

## `F2` — Platt-Calibrated `jina-reranker-v3.5` Conformal Bands (`60` cal / `60` test)
- Scale `5.7996`, bias `-3.5619`, Top-1 invariant: `0.783` → `0.783`
- Held-Out **ECE:** `0.4160` → **`0.0271`** (**`-93.5%`**)
- Held-Out **Brier:** `0.2306` → **`0.0385`** | **NLL:** `0.6531` → **`0.1409`**
- Conformal Set Size (`alpha=0.05`): raw `1.43` (cov `0.900`) → Platt **`1.43`** (cov `0.900`)
- Conformal Set Size (`alpha=0.10`): raw `1.27` (cov `0.883`) → Platt **`1.27`** (cov `0.883`)

## `F3` — Asymmetric Dual-Encoder Channel (`embeddinggemma-300m` + `embeddinggemma-2`)
| Config | Top-1 | Top-5 | MRR | MI (bits) | OOD AUROC | OOD JS (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `300m_only` | `0.633` | `0.873` | `0.734` | `8.30` | `0.719` | `0.175` |
| `blend_w0.75` | `0.647` | `0.893` | `0.749` | `8.38` | `0.711` | `0.192` |
| `blend_w0.65` | `0.653` | `0.893` | `0.752` | `8.41` | `0.711` | `0.199` |
| `blend_w0.50` | `0.653` | `0.900` | `0.755` | `8.44` | `0.722` | `0.211` |
| `blend_w0.25` | `0.620` | `0.893` | `0.739` | `8.39` | `0.737` | `0.231` |
| `g2_only` | `0.587` | `0.873` | `0.704` | `8.02` | `0.763` | `0.241` |
| `asymmetric_dual_pairwise+g2_ood` | `0.853` | `0.973` | `0.910` | `10.01` | `0.763` | `0.241` |

## `F4` & `F5` — LLM Scaling Law & Semantic-Span Rate–Distortion `Pass@K`
| Model | Choice Top-1 | API Surp `R0→R1→R2` (bits) | API `Pass@1` (`R0→R2`) | API `Pass@8` (`R0→R2`) | Open-Body Surp (bits) | Open `Pass@8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3-0.6b-instruct` | `1.00` | `40.0→34.9→11.1` | `0.001→0.004` | `0.004→0.028` | `15.2` | `0.002` |
| `qwen3.5-0.8b-instruct` | `0.31` | `36.6→35.1→9.7` | `0.001→0.008` | `0.007→0.046` | `12.7` | `0.003` |
| `qwen2.5-coder-1.5b-instruct` | `0.88` | `32.8→33.4→11.8` | `0.000→0.001` | `0.001→0.007` | `13.7` | `0.003` |
| `Qwen2.5-Coder-7B-Instruct-GGUF` | `1.00` | `33.4→34.8→10.6` | `0.000→0.002` | `0.002→0.017` | `11.2` | `0.006` |

## `F6` — Real Library Sub-Namespace Partitioning (`pandas` & `numpy`, `embeddinggemma-300m`)
| Library | $N$ | Slices | Flat $\rho$ → Mean Slice $\rho$ | Flat Top-1 | Top-2 Routed Top-1 (Recall) | Oracle Sub-NS Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pandas` | `244` | `8` | `22.6 → 6.3` (**`3.57×`**) | `0.537` | **`0.488`** (`0.658`) | `0.756` |
| `numpy` | `187` | `9` | `14.9 → 5.2` (**`2.90×`**) | `0.565` | **`0.543`** (`0.783`) | `0.717` |
