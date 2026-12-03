# Phase 8/9 DS-1000 In-Domain — STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 6.9s | 102,977 | 3167.4 | 3.0 GiB |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 6.7s | 80,927 | 6324.4 | 5.3 GiB |
| qwen3.5-0.8b-instruct [Pure] | 0.8 | 40 | 4/40 (10.0%, [4.0-23.1%]) | 4/40 (10.0%, [4.0-23.1%]) | 10.0% | 10.0% [4.0-23.1%] | — | 100.0% | 18.2% | — | 0.0% | 1.9s | 28,838 | 1212.0 | 1.2 GiB |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0.8 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 3.2s | 180,403 | 2403.6 | 1.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 7.6 | 40 | 11/40 (27.5%, [16.1-42.8%]) | 11/40 (27.5%, [16.1-42.8%]) | 27.5% | 27.5% [16.1-42.8%] | — | 100.0% | 43.1% | — | 0.0% | 2.9s | 21,888 | 5133.8 | 4.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 7.6 | 40 | 11/40 (27.5%, [16.1-42.8%]) | 11/40 (27.5%, [16.1-42.8%]) | 27.5% | 27.5% [16.1-42.8%] | — | 100.0% | 43.1% | — | 0.0% | 5.6s | 162,521 | 6325.3 | 5.4 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 11 | 0.0% | 27.5% | 0.000977 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 4 | 0.0% | 10.0% | 0.125 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 11 | 0.0% | 27.5% | 0.000977 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  |  | 0.0% | 0.0% | 1 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 11 | 0.0% | 27.5% | 0.000977 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 4 | 0.0% | 10.0% | 0.125 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 11 | 0.0% | 27.5% | 0.000977 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  |  | 0.0% | 0.0% | 1 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | ds1000_matplotlib | ds1000_numpy | ds1000_pandas | ds1000_sklearn |
|---|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| qwen3.5-0.8b-instruct [Pure] | 4/10 (40.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 7/10 (70.0%) | 0/10 (0.0%) | 3/10 (30.0%) | 1/10 (10.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 4/10 (40.0%) | 5/10 (50.0%) | 0/10 (0.0%) | 2/10 (20.0%) |
