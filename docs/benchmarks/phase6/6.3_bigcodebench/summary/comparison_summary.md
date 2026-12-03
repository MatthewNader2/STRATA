# Phase 6.3 BigCodeBench-Instruct (N=40, 0.8B Primary + 7B Scale Ref): STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 6.5s | 96,169 | 2647.6 | 3.1 GiB |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 9.0s | 71,031 | 5726.9 | 6.5 GiB |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0.8 | 40 | 4/40 (10.0%, [4.0-23.1%]) | 4/40 (10.0%, [4.0-23.1%]) | 10.0% | 10.0% [4.0-23.1%] | — | 100.0% | 18.2% | — | 0.0% | 3.4s | 183,432 | 2539.9 | 1.9 GiB |
| qwen3.5-0.8b-instruct [Pure] | 0.8 | 40 | 3/40 (7.5%, [2.6-19.9%]) | 3/40 (7.5%, [2.6-19.9%]) | 7.5% | 7.5% [2.6-19.9%] | — | 100.0% | 14.0% | — | 0.0% | 2.3s | 25,482 | 1200.7 | 1.2 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 7.6 | 40 | 16/40 (40.0%, [26.3-55.4%]) | 16/40 (40.0%, [26.3-55.4%]) | 40.0% | 40.0% [26.3-55.4%] | — | 100.0% | 57.1% | — | 0.0% | 4.6s | 20,346 | 5113.2 | 4.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 7.6 | 40 | 14/40 (35.0%, [22.1-50.5%]) | 14/40 (35.0%, [22.1-50.5%]) | 35.0% | 35.0% [22.1-50.5%] | — | 100.0% | 51.9% | — | 0.0% | 6.8s | 168,858 | 5892.0 | 5.5 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 16 | 0.0% | 40.0% | 3.1e-05 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 3 | 0.0% | 7.5% | 0.25 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 14 | 0.0% | 35.0% | 0.000122 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  | 4 | 0.0% | 10.0% | 0.125 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 16 | 0.0% | 40.0% | 3.1e-05 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 3 | 0.0% | 7.5% | 0.25 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 14 | 0.0% | 35.0% | 0.000122 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  | 4 | 0.0% | 10.0% | 0.125 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | bcb_matplotlib | bcb_numpy | bcb_pandas | bcb_requests | bcb_sqlite3 |
|---|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0/6 (0.0%) | 0/9 (0.0%) | 0/23 (0.0%) | 0/1 (0.0%) | 0/1 (0.0%) |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 0/6 (0.0%) | 0/9 (0.0%) | 0/23 (0.0%) | 0/1 (0.0%) | 0/1 (0.0%) |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0/6 (0.0%) | 1/9 (11.1%) | 3/23 (13.0%) | 0/1 (0.0%) | 0/1 (0.0%) |
| qwen3.5-0.8b-instruct [Pure] | 1/6 (16.7%) | 1/9 (11.1%) | 1/23 (4.3%) | 0/1 (0.0%) | 0/1 (0.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 3/6 (50.0%) | 3/9 (33.3%) | 10/23 (43.5%) | 0/1 (0.0%) | 0/1 (0.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 2/6 (33.3%) | 4/9 (44.4%) | 8/23 (34.8%) | 0/1 (0.0%) | 0/1 (0.0%) |
