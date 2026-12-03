# Phase 6.5 Neural Ablations (7B, s42): STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Ablation: No Coercion Graph (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 11/19 (57.9%, [36.3-76.9%]) | 17/19 (89.5%, [68.6-97.1%]) | 88.7% | 91.7% [64.6-98.5%] | 85.7% [48.7-97.4%] | 91.7% | 91.7% | 85.7% | 5.3% | 9.6s | 42,126 | 5535.1 | 5.4 GiB |
| STRATA Ablation: No Linear/Ambient Resources (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 11/19 (57.9%, [36.3-76.9%]) | 17/19 (89.5%, [68.6-97.1%]) | 88.7% | 91.7% [64.6-98.5%] | 85.7% [48.7-97.4%] | 91.7% | 91.7% | 85.7% | 5.3% | 9.7s | 42,126 | 5535.1 | 5.4 GiB |
| STRATA Ablation: No Qualified Typestates (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 11/19 (57.9%, [36.3-76.9%]) | 17/19 (89.5%, [68.6-97.1%]) | 88.7% | 91.7% [64.6-98.5%] | 85.7% [48.7-97.4%] | 91.7% | 91.7% | 85.7% | 5.3% | 9.7s | 42,313 | 5535.1 | 5.4 GiB |
| STRATA Ablation: No Refinement Algebra (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 11/19 (57.9%, [36.3-76.9%]) | 17/19 (89.5%, [68.6-97.1%]) | 88.7% | 91.7% [64.6-98.5%] | 85.7% [48.7-97.4%] | 91.7% | 91.7% | 85.7% | 5.3% | 9.5s | 40,357 | 5535.1 | 5.4 GiB |
| STRATA Full STRATA (All Axes ON) (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 11/19 (57.9%, [36.3-76.9%]) | 17/19 (89.5%, [68.6-97.1%]) | 88.7% | 91.7% [64.6-98.5%] | 85.7% [48.7-97.4%] | 91.7% | 91.7% | 85.7% | 5.3% | 9.6s | 42,126 | 5535.1 | 5.4 GiB |
| STRATA Ablation: No H0 OOD Gate (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 11/19 (57.9%, [36.3-76.9%]) | 16/19 (84.2%, [62.4-94.5%]) | 81.6% | 91.7% [64.6-98.5%] | 71.4% [35.9-91.8%] | 84.6% | 88.0% | 71.4% | 15.8% | 11.7s | 52,437 | 5535.1 | 5.4 GiB |
| STRATA Ablation: No Reranker (Profile D) (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 9/19 (47.4%, [27.3-68.3%]) | 15/19 (78.9%, [56.7-91.5%]) | 80.3% | 75.0% [46.8-91.1%] | 85.7% [48.7-97.4%] | 90.0% | 81.8% | 85.7% | 10.5% | 9.6s | 46,613 | 5535.1 | 5.4 GiB |
| STRATA Ablation: No Schema Grounding (Profile C) (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 19 | 3/19 (15.8%, [5.5-37.6%]) | 9/19 (47.4%, [27.3-68.3%]) | 55.4% | 25.0% [8.9-53.2%] | 85.7% [48.7-97.4%] | 75.0% | 37.5% | 85.7% | 10.5% | 6.0s | 27,547 | 5535.1 | 5.4 GiB |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | v2_domain_spec | v2_haystack | v2_nl_core | v2_unseen | v2_wrong_domain |
|---|---:|---:|---:|---:|---:|
| STRATA Ablation: No Coercion Graph (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Linear/Ambient Resources (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Qualified Typestates (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Refinement Algebra (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Full STRATA (All Axes ON) (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 8/10 (80.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No H0 OOD Gate (Qwen2.5-Coder-7B-Instruct-GGUF) | 3/3 (100.0%) | 2/2 (100.0%) | 9/10 (90.0%) | 2/2 (100.0%) | 0/2 (0.0%) |
| STRATA Ablation: No Reranker (Profile D) (Qwen2.5-Coder-7B-Instruct-GGUF) | 2/3 (66.7%) | 2/2 (100.0%) | 7/10 (70.0%) | 2/2 (100.0%) | 2/2 (100.0%) |
| STRATA Ablation: No Schema Grounding (Profile C) (Qwen2.5-Coder-7B-Instruct-GGUF) | 2/3 (66.7%) | 0/2 (0.0%) | 5/10 (50.0%) | 0/2 (0.0%) | 2/2 (100.0%) |
