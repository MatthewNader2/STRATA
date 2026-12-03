# Phase 6.1 BFCL v3 (0.8B Primary, N=80): STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 80 (3s) | 3/240 (1.2%, [0.2-6.7%]) | 51/240 (21.2% ±0.0%, [13.7-31.4%]) | 40.9% | 1.7% [0.3-8.9%] | 80.0% [58.4-91.9%] | 20.0% | 3.1% | 80.0% | 5.0% | 5.7s | 471,231 | 2652.4 | 3.0 GiB |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 0.8 | 80 | 17/80 (21.2%, [13.7-31.4%]) | 22/80 (27.5%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | 37.0% | 25.0% | 18.8% | 1.4s | 56,423 | 1213.4 | 1.2 GiB |
| qwen3.5-0.8b-instruct [SKILL.md] | 0.8 | 80 (3s) | 51/240 (21.2%, [13.7-31.4%]) | 66/240 (27.5% ±0.0%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | 37.0% | 25.0% | 18.8% | 1.1s | 134,217 | 1213.4 | 1.2 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 80 | 12 | 17 | 21.2% | 27.5% | 0.4583 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [SKILL.md] | 80 | 12 | 17 | 21.2% | 27.5% | 0.4583 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | bfcl_irrelevance | bfcl_multiple | bfcl_parallel | bfcl_simple |
|---|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 48/60 (80.0%) | 0/60 (0.0%) | 3/60 (5.0%) | 0/60 (0.0%) |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 5/20 (25.0%) | 8/20 (40.0%) | 3/20 (15.0%) | 6/20 (30.0%) |
| qwen3.5-0.8b-instruct [SKILL.md] | 15/60 (25.0%) | 24/60 (40.0%) | 9/60 (15.0%) | 18/60 (30.0%) |
