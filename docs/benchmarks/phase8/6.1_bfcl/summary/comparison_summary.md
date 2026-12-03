# Phase 8/9 BFCL v3 — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 80 (3s) | 33/240 (13.8%, [7.9-23.0%]) | 81/240 (33.8% ±0.0%, [24.3-44.6%]) | 49.1% | 18.3% [10.6-29.9%] | 80.0% [58.4-91.9%] | 73.3% | 29.3% | 80.0% | 5.0% | 2.3s | 358,401 | 3165.7 | 2.9 GiB |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 80 (3s) | 102/240 (42.5%, [32.3-53.4%]) | 141/240 (58.8% ±0.0%, [47.8-68.9%]) | 60.9% | 56.7% [44.1-68.4%] | 65.0% [43.3-81.9%] | 82.9% | 67.3% | 65.0% | 8.8% | 3.6s | 324,996 | 6326.4 | 5.3 GiB |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 0.8 | 80 | 17/80 (21.2%, [13.7-31.4%]) | 22/80 (27.5%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | 37.0% | 25.0% | 18.8% | 1.4s | 56,423 | 1213.4 | 1.2 GiB |
| qwen3.5-0.8b-instruct [SKILL.md] | 0.8 | 80 (3s) | 51/240 (21.2%, [13.7-31.4%]) | 66/240 (27.5% ±0.0%, [18.9-38.1%]) | 26.6% | 28.3% [18.5-40.8%] | 25.0% [11.2-46.9%] | 53.1% | 37.0% | 25.0% | 18.8% | 1.1s | 134,217 | 1213.4 | 1.2 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 7.6 | 80 | 56/80 (70.0%, [59.2-78.9%]) | 70/80 (87.5%, [78.5-93.1%]) | 81.7% | 93.3% [84.1-97.4%] | 70.0% [48.1-85.5%] | 90.3% | 91.8% | 70.0% | 7.5% | 0.6s | 27,215 | 5128.4 | 4.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 7.6 | 80 (3s) | 168/240 (70.0%, [59.2-78.9%]) | 210/240 (87.5% ±0.0%, [78.5-93.1%]) | 81.7% | 93.3% [84.1-97.4%] | 70.0% [48.1-85.5%] | 90.3% | 91.8% | 70.0% | 7.5% | 0.6s | 81,645 | 5130.2 | 4.8 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 80 | 2 | 25 | 58.8% | 87.5% | 6e-06 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 80 | 31 | 6 | 58.8% | 27.5% | 4.1e-05 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 80 | 2 | 25 | 58.8% | 87.5% | 6e-06 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [SKILL.md] | 80 | 31 | 6 | 58.8% | 27.5% | 4.1e-05 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 80 | 5 | 48 | 33.8% | 87.5% | 0 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 80 | 20 | 15 | 33.8% | 27.5% | 0.4996 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 80 | 5 | 48 | 33.8% | 87.5% | 0 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [SKILL.md] | 80 | 20 | 15 | 33.8% | 27.5% | 0.4996 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | bfcl_irrelevance | bfcl_multiple | bfcl_parallel | bfcl_simple |
|---|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 48/60 (80.0%) | 15/60 (25.0%) | 6/60 (10.0%) | 12/60 (20.0%) |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 39/60 (65.0%) | 42/60 (70.0%) | 18/60 (30.0%) | 42/60 (70.0%) |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 5/20 (25.0%) | 8/20 (40.0%) | 3/20 (15.0%) | 6/20 (30.0%) |
| qwen3.5-0.8b-instruct [SKILL.md] | 15/60 (25.0%) | 24/60 (40.0%) | 9/60 (15.0%) | 18/60 (30.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [ReAct-SKILL.md-3T] | 14/20 (70.0%) | 19/20 (95.0%) | 19/20 (95.0%) | 18/20 (90.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [SKILL.md] | 42/60 (70.0%) | 57/60 (95.0%) | 57/60 (95.0%) | 54/60 (90.0%) |
