# Phase 6.5 Neural Ablations (0.8B, s42): STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Ablation: No Qualified Typestates (qwen3.5-0.8b-instruct) | 0.8 | 19 | 10/19 (52.6%, [31.7-72.7%]) | 16/19 (84.2%, [62.4-94.5%]) | 84.5% | 83.3% [55.2-95.3%] | 85.7% [48.7-97.4%] | 90.9% | 87.0% | 85.7% | 5.3% | 5.4s | 42,579 | 2715.3 | 3.2 GiB |
| STRATA Ablation: No Reranker (Profile D) (qwen3.5-0.8b-instruct) | 0.8 | 19 | 7/19 (36.8%, [19.1-59.0%]) | 14/19 (73.7%, [51.2-88.2%]) | 79.2% | 58.3% [32.0-80.7%] | 100.0% [64.6-100.0%] | 100.0% | 73.7% | 100.0% | 5.3% | 5.4s | 47,202 | 2677.5 | 3.2 GiB |
| STRATA Ablation: No Coercion Graph (qwen3.5-0.8b-instruct) | 0.8 | 19 | 9/19 (47.4%, [27.3-68.3%]) | 13/19 (68.4%, [46.0-84.6%]) | 66.0% | 75.0% [46.8-91.1%] | 57.1% [25.0-84.2%] | 75.0% | 75.0% | 57.1% | 15.8% | 5.4s | 41,695 | 2691.5 | 3.2 GiB |
| STRATA Ablation: No H0 OOD Gate (qwen3.5-0.8b-instruct) | 0.8 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 13/19 (68.4%, [46.0-84.6%]) | 69.1% | 66.7% [39.1-86.2%] | 71.4% [35.9-91.8%] | 80.0% | 72.7% | 71.4% | 21.1% | 8.8s | 54,113 | 2691.5 | 3.2 GiB |
| STRATA Ablation: No Linear/Ambient Resources (qwen3.5-0.8b-instruct) | 0.8 | 19 | 9/19 (47.4%, [27.3-68.3%]) | 13/19 (68.4%, [46.0-84.6%]) | 66.0% | 75.0% [46.8-91.1%] | 57.1% [25.0-84.2%] | 75.0% | 75.0% | 57.1% | 15.8% | 5.4s | 41,695 | 2712.5 | 3.2 GiB |
| STRATA Ablation: No Refinement Algebra (qwen3.5-0.8b-instruct) | 0.8 | 19 | 9/19 (47.4%, [27.3-68.3%]) | 13/19 (68.4%, [46.0-84.6%]) | 66.0% | 75.0% [46.8-91.1%] | 57.1% [25.0-84.2%] | 75.0% | 75.0% | 57.1% | 15.8% | 5.4s | 41,240 | 2712.5 | 3.2 GiB |
| STRATA Full STRATA (All Axes ON) (qwen3.5-0.8b-instruct) | 0.8 | 19 | 9/19 (47.4%, [27.3-68.3%]) | 13/19 (68.4%, [46.0-84.6%]) | 66.0% | 75.0% [46.8-91.1%] | 57.1% [25.0-84.2%] | 75.0% | 75.0% | 57.1% | 15.8% | 5.5s | 41,695 | 2673.8 | 3.2 GiB |
| STRATA Ablation: No Schema Grounding (Profile C) (qwen3.5-0.8b-instruct) | 0.8 | 19 | 3/19 (15.8%, [5.5-37.6%]) | 10/19 (52.6%, [31.7-72.7%]) | 62.5% | 25.0% [8.9-53.2%] | 100.0% [64.6-100.0%] | 100.0% | 40.0% | 100.0% | 10.5% | 4.7s | 33,512 | 2680.5 | 3.2 GiB |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | v2_domain_spec | v2_haystack | v2_nl_core | v2_unseen | v2_wrong_domain |
|---|---:|---:|---:|---:|---:|
| STRATA Ablation: No Qualified Typestates (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Reranker (Profile D) (qwen3.5-0.8b-instruct) | 2/3 (66.7%) | 2/2 (100.0%) | 7/10 (70.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Coercion Graph (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 5/10 (50.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No H0 OOD Gate (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 7/10 (70.0%) | 1/2 (50.0%) | 0/2 (0.0%) |
| STRATA Ablation: No Linear/Ambient Resources (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 5/10 (50.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Refinement Algebra (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 5/10 (50.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Full STRATA (All Axes ON) (qwen3.5-0.8b-instruct) | 3/3 (100.0%) | 2/2 (100.0%) | 5/10 (50.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Schema Grounding (Profile C) (qwen3.5-0.8b-instruct) | 2/3 (66.7%) | 0/2 (0.0%) | 6/10 (60.0%) | 0/2 (0.0%) | 2/2 (100.0%) |
