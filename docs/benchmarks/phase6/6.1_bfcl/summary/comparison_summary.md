# Phase 6.1 BFCL v3 (N=80, 0.8B Primary + 7B Scale Ref): STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 80 (3s) | 3/240 (1.2%, [0.2-6.7%]) | 51/240 (21.2% ±0.0%, [13.7-31.4%]) | 40.9% | 1.7% [0.3-8.9%] | 80.0% [58.4-91.9%] | 20.0% | 3.1% | 80.0% | 5.0% | 5.7s | 471,231 | 2652.4 | 3.0 GiB |
| STRATA Profile E [RR] (qwen2.5-coder-1.5b-instruct) | 1.5 | 80 | 24/80 (30.0%, [21.1-40.8%]) | 38/80 (47.5%, [36.9-58.3%]) | 55.0% | 40.0% [28.6-52.6%] | 70.0% [48.1-85.5%] | 80.0% | 53.3% | 70.0% | 7.5% | 2.1s | 139,348 | 2534.8 | 3.3 GiB |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 80 (3s) | 78/240 (32.5%, [23.2-43.4%]) | 126/240 (52.5% ±0.0%, [41.7-63.1%]) | 61.6% | 43.3% [31.6-55.9%] | 80.0% [58.4-91.9%] | 86.7% | 57.8% | 80.0% | 5.0% | 3.9s | 379,152 | 5888.7 | 5.4 GiB |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 0.8 | 80 | 17/80 (21.2%, [13.7-31.4%]) | 22/80 (27.5%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | 37.0% | 25.0% | 18.8% | 1.4s | 56,423 | 1213.4 | 1.2 GiB |
| qwen3.5-0.8b-instruct [SKILL.md] | 0.8 | 80 (3s) | 51/240 (21.2%, [13.7-31.4%]) | 66/240 (27.5% ±0.0%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | 37.0% | 25.0% | 18.8% | 1.1s | 134,217 | 1213.4 | 1.2 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 7.6 | 80 | 56/80 (70.0%, [59.2-78.9%]) | 70/80 (87.5%, [78.5-93.1%]) | 81.7% | 93.3% [84.1-97.4%] | 70.0% [48.1-85.5%] | 90.3% | 91.8% | 70.0% | 7.5% | 0.6s | 27,215 | 5128.4 | 4.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 7.6 | 80 (3s) | 168/240 (70.0%, [59.2-78.9%]) | 210/240 (87.5% ±0.0%, [78.5-93.1%]) | 81.7% | 93.3% [84.1-97.4%] | 70.0% [48.1-85.5%] | 90.3% | 91.8% | 70.0% | 7.5% | 0.6s | 81,645 | 5130.2 | 4.8 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 80 | 4 | 32 | 52.5% | 87.5% | 2e-06 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 80 | 26 | 6 | 52.5% | 27.5% | 0.000535 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 80 | 4 | 32 | 52.5% | 87.5% | 2e-06 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [SKILL.md] | 80 | 26 | 6 | 52.5% | 27.5% | 0.000535 |
| STRATA Profile E [RR] (qwen2.5-coder-1.5b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 80 | 3 | 35 | 47.5% | 87.5% | 0 |
| STRATA Profile E [RR] (qwen2.5-coder-1.5b-instruct) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 80 | 24 | 8 | 47.5% | 27.5% | 0.007 |
| STRATA Profile E [RR] (qwen2.5-coder-1.5b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 80 | 3 | 35 | 47.5% | 87.5% | 0 |
| STRATA Profile E [RR] (qwen2.5-coder-1.5b-instruct) | qwen3.5-0.8b-instruct [SKILL.md] | 80 | 24 | 8 | 47.5% | 27.5% | 0.007 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 80 | 4 | 57 | 21.2% | 87.5% | 0 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 80 | 12 | 17 | 21.2% | 27.5% | 0.4583 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 80 | 4 | 57 | 21.2% | 87.5% | 0 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [SKILL.md] | 80 | 12 | 17 | 21.2% | 27.5% | 0.4583 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | bfcl_irrelevance | bfcl_multiple | bfcl_parallel | bfcl_simple |
|---|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 48/60 (80.0%) | 0/60 (0.0%) | 3/60 (5.0%) | 0/60 (0.0%) |
| STRATA Profile E [RR] (qwen2.5-coder-1.5b-instruct) | 14/20 (70.0%) | 13/20 (65.0%) | 2/20 (10.0%) | 9/20 (45.0%) |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 48/60 (80.0%) | 33/60 (55.0%) | 15/60 (25.0%) | 30/60 (50.0%) |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 5/20 (25.0%) | 8/20 (40.0%) | 3/20 (15.0%) | 6/20 (30.0%) |
| qwen3.5-0.8b-instruct [SKILL.md] | 15/60 (25.0%) | 24/60 (40.0%) | 9/60 (15.0%) | 18/60 (30.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 14/20 (70.0%) | 19/20 (95.0%) | 19/20 (95.0%) | 18/20 (90.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 42/60 (70.0%) | 57/60 (95.0%) | 57/60 (95.0%) | 54/60 (90.0%) |
