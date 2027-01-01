# Phase M5 — Mathematical Foundations Suite Report

- Total Runtime: `3.91s` (CPU-only, deterministic seeds)

## 1. Vector Calculus & Differential Geometry Audit
- Margin-gradient cliff AUROC (predicting Top-1 perturbation flip): `0.9570` (margin-only: `0.9844`, flip rate: `0.087`)
- Subgoal decomposition radial contraction (sink rate): `1.000` (mean Δr: `-0.5424 rad`)
- Compositional path detour ratio: clean `3.01` vs. bloated `4.21` (**AUROC `0.9949`**, turning angle AUROC `0.4767`)

## 2. Complete-Universe Scaling (`1,401 -> 30,000` Morphisms)
| $N$ | $V_{\text{sem}}$ (Flat) | $\rho$ (Flat) | Flat RAG | 1-Level Mod | 2-Level Sub-NS | **Full 5-Pillar** | $dA/d\log N$ (Flat) | $dA/d\log N$ (5-Pillar) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1401` | `105.5` | `13.3` | `0.485` | `0.660` | `0.900` | **`0.950`** | `+0.000` | `+0.000` |
| `5000` | `116.4` | `43.0` | `0.335` | `0.575` | `0.845` | **`0.950`** | `-0.118` | `+0.000` |
| `15000` | `118.1` | `127.0` | `0.225` | `0.450` | `0.750` | **`0.950`** | `-0.100` | `+0.000` |
| `30000` | `118.7` | `252.8` | `0.175` | `0.345` | `0.655` | **`0.950`** | `-0.072` | `+0.000` |

### Real-Neural Riemannian Metric Ablation (`embeddinggemma-2_morphs_document_45946473871331e6.npy`)
- `dim_in=768 -> rank=64` | converged: `True`
- Semantic Volume $V_{\text{sem}}$: `11.38` -> **`63.53`** (**`5.58x`** expansion!)
- Crowding Density $\rho$: `123.08` -> **`22.05`**
- Type-Incompatible Margin: `+0.0080` -> **`+0.0289`**

## 3. SuperGlue Entropic Optimal Transport vs. Independent Greedy
- Programs tested: `120` (half all-in-universe, half with OOD clauses)
- Exact-Match Assignment: Greedy `0.300` vs. **Sinkhorn OT `1.000`**
- Duplicate-Call Collisions: Greedy `132` vs. **Sinkhorn OT `0`**
- OOD Dustbin F1: Greedy `1.000` vs. **Sinkhorn OT `1.000`** (mean solve `1.23 ms`)

## 4. Submodular Compression & Lagrangian Pareto Frontier
| Budget $B$ | Submodular $V_{\text{sem}}$ | Random $V_{\text{sem}}$ | Top-Rel $V_{\text{sem}}$ | Submod Mod Cov | Top-Rel Mod Cov |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | **`4.0`** | `3.9` | `3.6` | `0.188` | `0.062` |
| `8` | **`8.0`** | `7.7` | `6.5` | `0.312` | `0.062` |
| `16` | **`15.7`** | `14.7` | `11.9` | `0.625` | `0.062` |
| `32` | **`29.9`** | `27.3` | `20.9` | `0.812` | `0.062` |
| `64` | **`52.8`** | `47.1` | `38.2` | `0.938` | `0.375` |
| `128` | **`78.4`** | `71.0` | `64.0` | `1.000` | `0.688` |

- Pareto non-dominated points: `28` / `64` configs
- **Paper Strict-Safety Point:** `V_eff=3.0, K=4, CEGIS=3` (acc `0.967`, latency `5.77s`, risk `0.0080`)
- **Software Balanced Point:** `V_eff=3.0, K=4, CEGIS=3` (acc `0.967`, latency `5.77s`, risk `0.0080`)

Plot saved to `/media/matthew/New Volume/grad_test/nstl_prototype/experiments/math_foundations/plots/math_foundations_summary.png`.
