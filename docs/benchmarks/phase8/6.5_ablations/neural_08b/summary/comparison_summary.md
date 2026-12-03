# Phase 8/9 0.8B Neural Ablations — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Ablation: No Coercion Graph (qwen3.5-0.8b-instruct) | 0.8 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 12/19 (63.2%, [41.0-80.9%]) | 61.9% | 66.7% [39.1-86.2%] | 57.1% [25.0-84.2%] | 72.7% | 69.6% | 57.1% | 15.8% | 6.8s | 41,609 | 3164.5 | 3.0 GiB |
| STRATA Ablation: No H0 OOD Gate (qwen3.5-0.8b-instruct) | 0.8 | 19 | 7/19 (36.8%, [19.1-59.0%]) | 12/19 (63.2%, [41.0-80.9%]) | 64.8% | 58.3% [32.0-80.7%] | 71.4% [35.9-91.8%] | 77.8% | 66.7% | 71.4% | 31.6% | 7.5s | 50,077 | 3164.5 | 3.0 GiB |
| STRATA Ablation: No Qualified Typestates (qwen3.5-0.8b-instruct) | 0.8 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 12/19 (63.2%, [41.0-80.9%]) | 61.9% | 66.7% [39.1-86.2%] | 57.1% [25.0-84.2%] | 72.7% | 69.6% | 57.1% | 15.8% | 6.8s | 41,700 | 3164.5 | 3.0 GiB |
| STRATA Ablation: No Refinement Algebra (qwen3.5-0.8b-instruct) | 0.8 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 12/19 (63.2%, [41.0-80.9%]) | 61.9% | 66.7% [39.1-86.2%] | 57.1% [25.0-84.2%] | 72.7% | 69.6% | 57.1% | 15.8% | 7.0s | 40,362 | 3164.5 | 3.0 GiB |
| STRATA Full STRATA (All Axes ON) (qwen3.5-0.8b-instruct) | 0.8 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 12/19 (63.2%, [41.0-80.9%]) | 61.9% | 66.7% [39.1-86.2%] | 57.1% [25.0-84.2%] | 72.7% | 69.6% | 57.1% | 15.8% | 7.0s | 41,609 | 3164.5 | 3.0 GiB |
| STRATA Ablation: No Linear/Ambient Resources (qwen3.5-0.8b-instruct) | 0.8 | 19 | 7/19 (36.8%, [19.1-59.0%]) | 11/19 (57.9%, [36.3-76.9%]) | 57.7% | 58.3% [32.0-80.7%] | 57.1% [25.0-84.2%] | 70.0% | 63.6% | 57.1% | 21.1% | 7.0s | 41,609 | 3164.5 | 3.0 GiB |
| STRATA Ablation: No Reranker (Profile D) (qwen3.5-0.8b-instruct) | 0.8 | 19 | 5/19 (26.3%, [11.8-48.8%]) | 11/19 (57.9%, [36.3-76.9%]) | 63.7% | 41.7% [19.3-68.0%] | 85.7% [48.7-97.4%] | 83.3% | 55.6% | 85.7% | 21.1% | 6.7s | 45,288 | 3164.5 | 3.0 GiB |
| STRATA Ablation: No Schema Grounding (Profile C) (qwen3.5-0.8b-instruct) | 0.8 | 19 | 2/19 (10.5%, [2.9-31.4%]) | 8/19 (42.1%, [23.1-63.7%]) | 51.2% | 16.7% [4.7-44.8%] | 85.7% [48.7-97.4%] | 66.7% | 26.7% | 85.7% | 15.8% | 6.1s | 31,577 | 3164.5 | 3.0 GiB |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | v2_domain_spec | v2_haystack | v2_nl_core | v2_unseen | v2_wrong_domain |
|---|---:|---:|---:|---:|---:|
| STRATA Ablation: No Coercion Graph (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 4/10 (40.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No H0 OOD Gate (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 7/10 (70.0%) | 0/2 (0.0%) | 0/2 (0.0%) |
| STRATA Ablation: No Qualified Typestates (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 4/10 (40.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Refinement Algebra (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 4/10 (40.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Full STRATA (All Axes ON) (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 4/10 (40.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Linear/Ambient Resources (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 1/2 (50.0%) | 4/10 (40.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Reranker (Profile D) (qwen3.5-0.8b-instruct) | 2/3 (66.7%) | 0/2 (0.0%) | 6/10 (60.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Schema Grounding (Profile C) (qwen3.5-0.8b-instruct) | 2/3 (66.7%) | 0/2 (0.0%) | 4/10 (40.0%) | 0/2 (0.0%) | 2/2 (100.0%) |
