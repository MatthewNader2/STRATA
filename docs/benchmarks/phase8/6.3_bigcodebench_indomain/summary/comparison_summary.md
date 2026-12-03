# Phase 8/9 BigCodeBench In-Domain — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 10.4s | 136,946 | 3149.6 | 3.0 GiB |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 9.0s | 77,965 | 6324.4 | 5.3 GiB |
| qwen3.5-0.8b-instruct [Pure] | 0.8 | 40 | 2/40 (5.0%, [1.4-16.5%]) | 2/40 (5.0%, [1.4-16.5%]) | 5.0% | 5.0% [1.4-16.5%] | — | 100.0% | 9.5% | — | 0.0% | 2.4s | 25,163 | 1199.2 | 1.2 GiB |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0.8 | 40 | 2/40 (5.0%, [1.4-16.5%]) | 2/40 (5.0%, [1.4-16.5%]) | 5.0% | 5.0% [1.4-16.5%] | — | 100.0% | 9.5% | — | 0.0% | 3.2s | 191,132 | 2392.5 | 1.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 7.6 | 40 | 16/40 (40.0%, [26.3-55.4%]) | 16/40 (40.0%, [26.3-55.4%]) | 40.0% | 40.0% [26.3-55.4%] | — | 100.0% | 57.1% | — | 0.0% | 4.4s | 20,033 | 5121.1 | 4.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 7.6 | 40 | 11/40 (27.5%, [16.1-42.8%]) | 11/40 (27.5%, [16.1-42.8%]) | 27.5% | 27.5% [16.1-42.8%] | — | 100.0% | 43.1% | — | 0.0% | 6.5s | 178,639 | 6322.1 | 5.4 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 16 | 0.0% | 40.0% | 3.1e-05 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 2 | 0.0% | 5.0% | 0.5 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 11 | 0.0% | 27.5% | 0.000977 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  | 2 | 0.0% | 5.0% | 0.5 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 16 | 0.0% | 40.0% | 3.1e-05 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 2 | 0.0% | 5.0% | 0.5 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 11 | 0.0% | 27.5% | 0.000977 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  | 2 | 0.0% | 5.0% | 0.5 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | bcb_matplotlib | bcb_numpy | bcb_pandas |
|---|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0/28 (0.0%) | 0/6 (0.0%) | 0/6 (0.0%) |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 0/28 (0.0%) | 0/6 (0.0%) | 0/6 (0.0%) |
| qwen3.5-0.8b-instruct [Pure] | 2/28 (7.1%) | 0/6 (0.0%) | 0/6 (0.0%) |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 1/28 (3.6%) | 0/6 (0.0%) | 1/6 (16.7%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 9/28 (32.1%) | 3/6 (50.0%) | 4/6 (66.7%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 5/28 (17.9%) | 3/6 (50.0%) | 3/6 (50.0%) |
