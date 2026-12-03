# Phase 6.2 DS-1000 (N=40, 0.8B Primary + 7B Scale Ref): STRATA Cross-Model Comparison Summary

| Model / Architecture | Params (B) | Tasks | Strict Passed (95% CI) | Acceptable (95% CI) | Bal. Acc | Syn Recall (95% CI) | Refusal Spec (95% CI) | Precision | F1 | Exact Refusal | Soundness Viol. | Mean Wall (s) | Total Tokens | Peak HWM (MB) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0.8 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 7.5s | 123,293 | 2655.2 | 3.1 GiB |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 7.6 | 40 | 0/40 (0.0%, [0.0-8.8%]) | 0/40 (0.0%, [0.0-8.8%]) | 0.0% | 0.0% [0.0-8.8%] | — | 0.0% | 0.0% | — | 0.0% | 9.8s | 114,547 | 5881.3 | 5.4 GiB |
| qwen3.5-0.8b-instruct [Pure] | 0.8 | 40 | 6/40 (15.0%, [7.1-29.1%]) | 6/40 (15.0%, [7.1-29.1%]) | 15.0% | 15.0% [7.1-29.1%] | — | 100.0% | 26.1% | — | 0.0% | 2.3s | 32,221 | 1212.5 | 1.2 GiB |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0.8 | 40 | 1/40 (2.5%, [0.4-12.9%]) | 1/40 (2.5%, [0.4-12.9%]) | 2.5% | 2.5% [0.4-12.9%] | — | 100.0% | 4.9% | — | 0.0% | 2.9s | 180,976 | 2540.7 | 1.9 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 7.6 | 40 | 13/40 (32.5%, [20.1-48.0%]) | 13/40 (32.5%, [20.1-48.0%]) | 32.5% | 32.5% [20.1-48.0%] | — | 100.0% | 49.1% | — | 0.0% | 3.3s | 22,812 | 5129.7 | 4.8 GiB |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 7.6 | 40 | 10/40 (25.0%, [14.2-40.2%]) | 10/40 (25.0%, [14.2-40.2%]) | 25.0% | 25.0% [14.2-40.2%] | — | 100.0% | 40.0% | — | 0.0% | 5.7s | 163,934 | 5881.5 | 5.7 GiB |

## Pairwise McNemar Exact Tests (STRATA vs. Baselines on Shared Tasks)

| STRATA Arm | Baseline Arm | Shared N | STRATA Only (b) | Baseline Only (c) | STRATA Acc | Baseline Acc | Exact p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 13 | 0.0% | 32.5% | 0.000244 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 6 | 0.0% | 15.0% | 0.03125 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 10 | 0.0% | 25.0% | 0.001953 |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  | 1 | 0.0% | 2.5% | 1 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 40 |  | 13 | 0.0% | 32.5% | 0.000244 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [Pure] | 40 |  | 6 | 0.0% | 15.0% | 0.03125 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 40 |  | 10 | 0.0% | 25.0% | 0.001953 |
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | qwen3.5-0.8b-instruct [RAG-SKILL.md] | 40 |  | 1 | 0.0% | 2.5% | 1 |

## Per-Category Acceptable Rate Breakdown

| Model / Architecture | ds1000_matplotlib | ds1000_numpy | ds1000_pandas | ds1000_sklearn |
|---|---:|---:|---:|---:|
| STRATA Profile E [RR] (qwen3.5-0.8b-instruct) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| STRATA Profile E [RR] (Qwen2.5-Coder-7B-Instruct-GGUF) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| qwen3.5-0.8b-instruct [Pure] | 5/10 (50.0%) | 1/10 (10.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| qwen3.5-0.8b-instruct [RAG-SKILL.md] | 0/10 (0.0%) | 1/10 (10.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [Pure] | 5/10 (50.0%) | 3/10 (30.0%) | 4/10 (40.0%) | 1/10 (10.0%) |
| Qwen2.5-Coder-7B-Instruct-GGUF [RAG-SKILL.md] | 3/10 (30.0%) | 3/10 (30.0%) | 2/10 (20.0%) | 2/10 (20.0%) |
