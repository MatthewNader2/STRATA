# Phase 8/9 Symbolic Ablations — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Profile 0 · Full STRATA (All Axes ON) |  | 14 | 6/14 (42.9%, [21.4-67.4%]) | 14/14 (100.0%, [78.5-100.0%]) | 100.0% | 100.0% [61.0-100.0%] | 100.0% [67.6-100.0%] | 100.0% | 100.0% | 100.0% | 0.0% | 0.1s | 0 | 120.1 | 0.0 |
| Profile 0 · Ablation: No Qualified Typestates |  | 14 | 6/14 (42.9%, [21.4-67.4%]) | 13/14 (92.9%, [68.5-98.7%]) | 93.8% | 100.0% [61.0-100.0%] | 87.5% [52.9-97.8%] | 85.7% | 92.3% | 87.5% | 7.1% | 0.0s | 0 | 123.8 | 0.0 |
| Profile 0 · Ablation: No Refinement Algebra |  | 14 | 6/14 (42.9%, [21.4-67.4%]) | 12/14 (85.7%, [60.1-96.0%]) | 87.5% | 100.0% [61.0-100.0%] | 75.0% [40.9-92.9%] | 75.0% | 85.7% | 75.0% | 14.3% | 0.0s | 0 | 124.1 | 0.0 |
| Profile 0 · Ablation: No Coercion Graph |  | 14 | 4/14 (28.6%, [11.7-54.6%]) | 11/14 (78.6%, [52.4-92.4%]) | 77.1% | 66.7% [30.0-90.3%] | 87.5% [52.9-97.8%] | 80.0% | 72.7% | 87.5% | 7.1% | 0.0s | 0 | 123.8 | 0.0 |
| Profile 0 · Ablation: No Linear/Ambient Resources |  | 14 | 6/14 (42.9%, [21.4-67.4%]) | 11/14 (78.6%, [52.4-92.4%]) | 81.2% | 100.0% [61.0-100.0%] | 62.5% [30.6-86.3%] | 66.7% | 80.0% | 62.5% | 21.4% | 0.0s | 0 | 123.8 | 0.0 |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| Profile 0 · Full STRATA (All Axes ON) | Profile 0 · Ablation: No Coercion Graph | 14 | 3 |  | 100.0% | 78.6% | 0.25 |
| Profile 0 · Full STRATA (All Axes ON) | Profile 0 · Ablation: No Linear/Ambient Resources | 14 | 3 |  | 100.0% | 78.6% | 0.25 |
| Profile 0 · Full STRATA (All Axes ON) | Profile 0 · Ablation: No Refinement Algebra | 14 | 2 |  | 100.0% | 85.7% | 0.5 |
| Profile 0 · Full STRATA (All Axes ON) | Profile 0 · Ablation: No Qualified Typestates | 14 | 1 |  | 100.0% | 92.9% | 1 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | symbolic_soundness |
|---|---:|
| Profile 0 · Full STRATA (All Axes ON) | 14/14 (100.0%) |
| Profile 0 · Ablation: No Qualified Typestates | 13/14 (92.9%) |
| Profile 0 · Ablation: No Refinement Algebra | 12/14 (85.7%) |
| Profile 0 · Ablation: No Coercion Graph | 11/14 (78.6%) |
| Profile 0 · Ablation: No Linear/Ambient Resources | 11/14 (78.6%) |
