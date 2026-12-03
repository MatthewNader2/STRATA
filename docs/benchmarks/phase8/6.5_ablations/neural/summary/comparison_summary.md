# Phase 8/9 7B Neural Ablations — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Ablation: No Coercion Graph (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 10/19 (52.6%, [31.7-72.7%]) | 16/19 (84.2%, [62.4-94.5%]) | 84.5% | 83.3% [55.2-95.3%] | 85.7% [48.7-97.4%] | 90.9% | 87.0% | 85.7% | 5.3% | 8.8s | 36,277 | 6314.8 | 5.3 GiB |
| STRATA Ablation: No Qualified Typestates (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 10/19 (52.6%, [31.7-72.7%]) | 16/19 (84.2%, [62.4-94.5%]) | 84.5% | 83.3% [55.2-95.3%] | 85.7% [48.7-97.4%] | 90.9% | 87.0% | 85.7% | 5.3% | 8.7s | 35,730 | 6314.8 | 5.3 GiB |
| STRATA Ablation: No Refinement Algebra (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 10/19 (52.6%, [31.7-72.7%]) | 16/19 (84.2%, [62.4-94.5%]) | 84.5% | 83.3% [55.2-95.3%] | 85.7% [48.7-97.4%] | 90.9% | 87.0% | 85.7% | 5.3% | 8.8s | 34,938 | 6314.8 | 5.3 GiB |
| STRATA Full STRATA (All Axes ON) (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 10/19 (52.6%, [31.7-72.7%]) | 16/19 (84.2%, [62.4-94.5%]) | 84.5% | 83.3% [55.2-95.3%] | 85.7% [48.7-97.4%] | 90.9% | 87.0% | 85.7% | 5.3% | 9.0s | 36,277 | 6314.8 | 5.3 GiB |
| STRATA Ablation: No H0 OOD Gate (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 10/19 (52.6%, [31.7-72.7%]) | 15/19 (78.9%, [56.7-91.5%]) | 77.3% | 83.3% [55.2-95.3%] | 71.4% [35.9-91.8%] | 83.3% | 83.3% | 71.4% | 15.8% | 10.8s | 46,988 | 6314.8 | 5.3 GiB |
| STRATA Ablation: No Linear/Ambient Resources (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 14/19 (73.7%, [51.2-88.2%]) | 76.2% | 66.7% [39.1-86.2%] | 85.7% [48.7-97.4%] | 88.9% | 76.2% | 85.7% | 15.8% | 8.9s | 36,277 | 6314.8 | 5.3 GiB |
| STRATA Ablation: No Reranker (Profile D) (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 8/19 (42.1%, [23.1-63.7%]) | 14/19 (73.7%, [51.2-88.2%]) | 76.2% | 66.7% [39.1-86.2%] | 85.7% [48.7-97.4%] | 88.9% | 76.2% | 85.7% | 5.3% | 9.9s | 45,671 | 6314.8 | 5.3 GiB |
| STRATA Ablation: No Schema Grounding (Profile C) (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 3/19 (15.8%, [5.5-37.6%]) | 9/19 (47.4%, [27.3-68.3%]) | 55.4% | 25.0% [8.9-53.2%] | 85.7% [48.7-97.4%] | 75.0% | 37.5% | 85.7% | 5.3% | 5.4s | 21,977 | 6314.8 | 5.3 GiB |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | v2_domain_spec | v2_haystack | v2_nl_core | v2_unseen | v2_wrong_domain |
|---|---:|---:|---:|---:|---:|
| STRATA Ablation: No Coercion Graph (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 7/10 (70.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Qualified Typestates (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 7/10 (70.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Refinement Algebra (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 7/10 (70.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Full STRATA (All Axes ON) (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 7/10 (70.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No H0 OOD Gate (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 2/2 (100.0%) | 0/2 (0.0%) |
| STRATA Ablation: No Linear/Ambient Resources (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 1/2 (50.0%) | 7/10 (70.0%) | 1/2 (50.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Reranker (Profile D) (Qwen2.5-Coder-7B-Instruct-GGUF) | 2/3 (66.7%) | 2/2 (100.0%) | 6/10 (60.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Schema Grounding (Profile C) (Qwen2.5-Coder-7B-Instruct-GGUF) | 2/3 (66.7%) | 0/2 (0.0%) | 5/10 (50.0%) | 0/2 (0.0%) | 2/2 (100.0%) |
