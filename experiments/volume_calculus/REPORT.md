# Universe-Volume Calculus ($A(V)$ & $dA/dV$) & Optimization Ablations

- Universe: `1401` real morphisms (`modules/universe.db`)
- Queries: `300` paraphrased queries (module-preserving + lexical drop)
- Runtime: `3.98s` (CPU-only, deterministic seed 42)

## Experiment 1 — Discrete Stored Volume Sweep (`V_sem` vs `A(V)`)
| $N$ | $V_{\text{sem}}$ | $\rho = N/V_{\text{sem}}$ | $V_{\text{cat}}$ | $P_{\text{cov}}$ | $A_{\text{flat}}$ | $A_{\text{routed}}$ | $dA_{\text{flat}}/dV$ | $dA_{\text{routed}}/dV$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 43.8 | 1.14 | 29.6 | 0.033 | 0.033 | 0.033 | +0.00000 | +0.00000 |
| 100 | 75.6 | 1.32 | 53.7 | 0.070 | 0.067 | 0.067 | +0.00105 | +0.00105 |
| 200 | 117.9 | 1.70 | 93.1 | 0.133 | 0.130 | 0.130 | +0.00150 | +0.00150 |
| 400 | 155.4 | 2.57 | 161.6 | 0.283 | 0.260 | 0.263 | +0.00347 | +0.00356 |
| 700 | 174.9 | 4.00 | 249.6 | 0.497 | 0.420 | 0.437 | +0.00819 | +0.00888 |
| 1000 | 182.9 | 5.47 | 327.4 | 0.740 | 0.603 | 0.623 | +0.02300 | +0.02342 |
| 1401 | 188.9 | 7.42 | 411.5 | 1.000 | 0.810 | 0.840 | +0.03440 | +0.03606 |
| 2000 | 212.9 | 9.39 | 488.1 | 1.000 | 0.817 | 0.847 | +0.00028 | +0.00028 |
| 3000 | 229.8 | 13.05 | 589.0 | 1.000 | 0.817 | 0.847 | +0.00000 | +0.00000 |

## Experiment 2 — Continuous Active Sub-Volume (`V_eff(beta)` & `dA/dV_eff`)
- **Optimal Active Volume:** $V^* = 1.372$
- **Peak Composite Accuracy:** $A(V^*) = 0.9262$
- **Derivative at Optimum:** $\left.\frac{dA}{dV_{\text{eff}}}\right|_{V^*} = -0.053611$

## Experiment 3 — Optimization Ablations
### (a) Heuristic RRF vs. Pointwise & Pairwise Convex Ranking Fusion (`L-BFGS-B`)
- Pointwise weights: `[0.2026, 0.4921]`, bias: `-0.4678`, converged: `True`
- Pairwise weights `(dense_rr, lex_rr, dense, lex, type_compat)`: `[0.109, 0.2747, 0.3184, 0.7755, 0.0257]`, converged: `True`
- RRF: Top-1 `0.873`, Top-5 `0.973`, MRR `0.920`
- Pointwise Convex: Top-1 `0.873`, Top-5 `0.973`, MRR `0.920`
- Pairwise Convex Ranking: Top-1 `0.873`, Top-5 `0.973`, MRR `0.920`

### (b) Greedy Local Selection vs. Exact 0-1 MILP (`HiGHS`)
- Greedy Feasible Rate: `0.000`
- MILP Feasible Rate: `1.000` (mean solve time `7.09 ms`)

Plot saved to `/media/matthew/New Volume/grad_test/nstl_prototype/experiments/volume_calculus/plots/accuracy_vs_volume_and_dAdV.png`.
