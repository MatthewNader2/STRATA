# Phase 8/9 0.8B Internal Full — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 30 (3s) | 27/90 (30.0%, [16.7-47.9%]) | 39/90 (43.3% ±0.0%, [27.4-60.8%]) | 48.1% | 39.1% [22.2-59.2%] | 57.1% [25.0-84.2%] | 75.0% | 51.4% | 57.1% | 10.0% | 7.7s | 218,058 | 3153.5 | 3.0 GiB |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 0.8 | 30 (3s) | 15/90 (16.7%, [7.3-33.6%]) | 27/90 (30.0% ±0.0%, [16.7-47.9%]) | 39.4% | 21.7% [9.7-41.9%] | 57.1% [25.0-84.2%] | 62.5% | 32.3% | 57.1% | 23.3% | 6.9s | 960,009 | 1199.2 | 1.3 GiB |
| qwen3.5-0.8b-instruct [SKILL.md] | 0.8 | 30 (3s) | 12/90 (13.3%, [5.3-29.7%]) | 24/90 (26.7% ±0.0%, [14.2-44.4%]) | 37.2% | 17.4% [7.0-37.1%] | 57.1% [25.0-84.2%] | 57.1% | 26.7% | 57.1% | 26.7% | 5.0s | 507,639 | 1199.4 | 1.3 GiB |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0.8 | 30 (3s) | 18/90 (20.0%, [9.5-37.3%]) | 21/90 (23.3% ±0.0%, [11.8-40.9%]) | 25.1% | 21.7% [9.7-41.9%] | 28.6% [8.2-64.1%] | 50.0% | 30.3% | 14.3% | 30.0% | 4.8s | 402,954 | 2394.7 | 1.8 GiB |
| qwen3.5-0.8b-instruct [Pure] | 0.8 | 30 (3s) | 12/90 (13.3%, [5.3-29.7%]) | 12/90 (13.3% ±0.0%, [5.3-29.7%]) | 8.7% | 17.4% [7.0-37.1%] | 0.0% [0.0-35.4%] | 36.4% | 23.5% | 0.0% | 40.0% | 4.8s | 101,616 | 1199.5 | 1.2 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [Pure] | 30 | 11 | 2 | 43.3% | 13.3% | 0.02246 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 30 | 9 | 3 | 43.3% | 23.3% | 0.146 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 30 | 7 | 3 | 43.3% | 30.0% | 0.3438 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [SKILL.md] | 30 | 7 | 2 | 43.3% | 26.7% | 0.1797 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | aetheris | boundary | core8 | cryopulse | helioflux | user_real | v2_domain_spec | v2_haystack | v2_nl_core | v2_unseen | v2_wrong_domain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0/3 (0.0%) | 0/3 (0.0%) | 0/12 (0.0%) | 0/3 (0.0%) | 3/9 (33.3%) | 0/3 (0.0%) | 9/9 (100.0%) | 6/6 (100.0%) | 12/30 (40.0%) | 3/6 (50.0%) | 6/6 (100.0%) |
| qwen3.5-0.8b-instruct [ReAct-SKILL.md-3T] | 0/3 (0.0%) | 0/3 (0.0%) | 0/12 (0.0%) | 0/3 (0.0%) | 3/9 (33.3%) | 0/3 (0.0%) | 6/9 (66.7%) | 0/6 (0.0%) | 12/30 (40.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| qwen3.5-0.8b-instruct [SKILL.md] | 0/3 (0.0%) | 0/3 (0.0%) | 0/12 (0.0%) | 0/3 (0.0%) | 3/9 (33.3%) | 0/3 (0.0%) | 6/9 (66.7%) | 0/6 (0.0%) | 9/30 (30.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0/3 (0.0%) | 0/3 (0.0%) | 3/12 (25.0%) | 0/3 (0.0%) | 6/9 (66.7%) | 0/3 (0.0%) | 6/9 (66.7%) | 0/6 (0.0%) | 3/30 (10.0%) | 0/6 (0.0%) | 3/6 (50.0%) |
| qwen3.5-0.8b-instruct [Pure] | 0/3 (0.0%) | 0/3 (0.0%) | 3/12 (25.0%) | 0/3 (0.0%) | 0/9 (0.0%) | 0/3 (0.0%) | 3/9 (33.3%) | 0/6 (0.0%) | 6/30 (20.0%) | 0/6 (0.0%) | 0/6 (0.0%) |
