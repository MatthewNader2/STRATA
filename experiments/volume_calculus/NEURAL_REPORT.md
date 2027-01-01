# Neural Universe-Volume Calculus (`embeddinggemma-2`)

- Universe: `1401` real morphisms (`modules/universe.db`)
- Real Neural $V_{\text{sem}}$: `11.4` | Crowding $\rho = N / V_{\text{sem}}$: `123.08`
- Hard Queries: `300` (module & ID tokens stripped) | In-Bench: `30` | OOD/Boundary: `9`
- Runtime: `17.13s`

## Neural Experiment 2 — Optimal Active Sub-Volume $V^*$ & Sensitivity
| $\alpha$ | $V^*$ | $A(V^*)$ | $\left.dA/dV_{\text{eff}}\right|_{V^*}$ | Interior Peak? |
| :---: | :---: | :---: | :---: | :---: |
| `0.02` | `3.543` | `0.7518` | `+0.000050` | `True` |
| `0.04` | `1.818` | `0.7171` | `-0.000844` | `True` |
| `0.08` | `1.818` | `0.6956` | `-0.004563` | `True` |

### Active Volume Separation at $\beta_{\text{ref}} = 234.31$
- Hard Paraphrase mean $V_{\text{eff}}$: `1.80`
- Internal Bench mean $V_{\text{eff}}$: `2.43`
- OOD / Boundary mean $V_{\text{eff}}$: `3.26` (ratio vs. in-bench: `1.34x`)

## Neural Experiment 3a — Multi-Channel Retrieval Fusion (Held-Out Half)
| Method | Top-1 | Top-5 | MRR |
| :--- | :---: | :---: | :---: |
| Dense Only (`embeddinggemma-2`) | `0.587` | `0.873` | `0.704` |
| Heuristic RRF | `0.753` | `0.947` | `0.843` |
| Pointwise Convex (`L-BFGS-B`) | `0.840` | `0.973` | `0.905` |
| Pairwise Convex Ranking (`L-BFGS-B`) | `0.853` | `0.973` | `0.910` |

- Pairwise weights `(dense_rr, bm25_rr, dense_cos, bm25_cov)`: `[0.0518, 0.333, 0.0287, 0.8998]` (converged: `True`)
- Plot saved to `/media/matthew/New Volume/grad_test/nstl_prototype/experiments/volume_calculus/plots/neural_accuracy_vs_volume_and_dAdV.png`.
