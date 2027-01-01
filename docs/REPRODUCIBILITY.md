# STRATA (`0.1.0-alpha`) Artifact Evaluation & Reproducibility Guide

This guide provides exact, reproducible commands for verifying STRATA's static neutrality audits, formal soundness invariants, deterministic test suite, local single-GPU verification matrix, and all Phase 6 internal and neutral external evaluations on **\$0 local compute**.

---

## 1. Hardware & Environment Profiles

| Tier | Capabilities Verified | Hardware Requirements | Neural Weights Required |
| :--- | :--- | :--- | :--- |
| **CPU-Only Core (Profile `0`)** | Static neutrality/AST audits, manifest linter & 5-axis auditor, SQLite Schema v`8` compilation, full `pytest` suite (`260+` tests), Profile `0` theorem matrix, zero-LLM `certificate_v1` verification, Rust + HTML5 proof-of-theory | Linux/macOS Python `3.10+` CPU (`>= 4 GB` RAM) | **None** |
| **Local Single-GPU Primary (`0.8B`)** | Neural Profiles `A, B, E, O` + Phase 8/9 evaluations (`internal_full`, `BFCL v3`, `DS-1000`, `BigCodeBench`, `Ablations`) | Linux x86_64 GPU (`<= 4 GB` VRAM for `0.8B`; tested on RTX 3070 Ti `8 GB` VRAM, `14 GB` host RAM) | `jina-embeddings-v5-text-nano` + `jina-reranker-v3.5` + `qwen3.5-0.8b-instruct` (`scripts/download_model.py --tier default`) |
| **Local Single-GPU Scale Reference (`1.5B` / `7B`)** | Scale comparison runs (`qwen2.5-coder-1.5b-instruct`, `Qwen2.5-Coder-7B-Instruct-GGUF`) | Same single `8 GB` GPU + `14 GB` host RAM | `1.5B` / `7B` GGUF + cross-encoder reranker under [`models/`](../models/) |

Install package and verification dependencies:

```bash
python3 -m pip install -e ".[dev,domains]"
```

For neural evaluations, also install neural dependencies and fetch local weights under `models/`:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_model.py --tier default
```

---

## 2. Deterministic Codebase, Schema & Soundness Verification (CPU-Only)

Every command below runs deterministically with **zero network access** and **zero neural weights**:

```bash
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen

# 1. Static neutrality, zero-legacy leaks, and undefined-name AST gates
python3 scripts/check_static.py

# 2. Strict Pydantic v2 manifest linter (15 default modules + 3 blind SDK fixtures)
python3 scripts/lint_modules.py --include-fixtures

# 3. Strict 5-axis slot contract, collision & foreign-leak audit (18 modules, 1,072 morphisms, 3,663 slots)
python3 scripts/audit_modules.py --strict-five-axis --strict-neutral --include-fixtures

# 4. Canonical manifest idempotency dry-run
python3 scripts/neutralize_modules.py --check --include-fixtures

# 5. Live manifest signature & placeholder contract tests
python3 scripts/contract_test_manifests.py --include-fixtures --strict

# 6. Recompile SQLite Schema v8 universe DB, validate AST/templates, and audit coercion topology
python3 tools/compile_universe.py
python3 strata_cli.py validate
python3 strata_cli.py audit

# 7. Full deterministic unit/property/regression test suite (260+ tests)
python3 -m pytest tests/ -v

# 8. Pure-symbolic theory matrix (Profile 0 passable & expected-refusal proofs)
python3 test.py --profiles 0 --early-stop

# 9. Standalone zero-LLM replayable proof certificate verification
python3 -m strata run "NUMPY_LINSPACE(start=0.0, stop=1.0, num=5)" --profile 0 --no-exec --cert-out /tmp/strata_cert.json
python3 -m strata verify-cert /tmp/strata_cert.json --db modules/universe.db --require-certified

# Or execute all 9 gates in one command:
bash scripts/reproduce_paper.sh --cpu-only
```

---

## 3. Single-GPU Neural Verification Matrix (`0, A, B, E, O`)

With local embedder, cross-encoder reranker, and `qwen3.5-0.8b-instruct` installed under `models/`:

```bash
python3 test.py --profiles 0,A,B,E,O --reranker --early-stop
```

---

## 4. Reproducing Phase 8/9 Evaluations (`0.8B` Primary + `7B` Scale Reference)

### 4.1 Internal Full Suite + 3 Blind SDKs (`internal_full`, `N = 30`, Seeds `42, 43, 44`)

```bash
for S in 42 43 44; do
  # Primary 0.8B (STRATA Profile E [RR] vs. matched 0.8B baselines)
  python3 benchmarks/run_local.py --arm strata --profile E --reranker --llm qwen3.5-0.8b-instruct --suite internal_full --seed $S --out-dir test_logs/icml_phase8/6.4_internal_full
  python3 benchmarks/run_local.py --arm rag_skill_md_gguf --llm qwen3.5-0.8b-instruct --suite internal_full --n-ctx 8192 --seed $S --out-dir test_logs/icml_phase8/6.4_internal_full
  python3 benchmarks/run_local.py --arm skill_md_gguf --llm qwen3.5-0.8b-instruct --suite internal_full --n-ctx 8192 --seed $S --out-dir test_logs/icml_phase8/6.4_internal_full
  python3 benchmarks/run_local.py --arm react_skill_md_gguf --llm qwen3.5-0.8b-instruct --suite internal_full --n-ctx 8192 --max-turns 3 --seed $S --out-dir test_logs/icml_phase8/6.4_internal_full
  python3 benchmarks/run_local.py --arm pure_gguf --llm qwen3.5-0.8b-instruct --suite internal_full --seed $S --out-dir test_logs/icml_phase8/6.4_internal_full
done

# Optional 7B scale reference (pass --llm Qwen2.5-Coder-7B-Instruct-GGUF)
```

### 4.2 External Public Benchmark 1 — BFCL v3 (`N = 80`: `20 simple, 20 multiple, 20 parallel, 20 irrelevance`)

```bash
for S in 42 43 44; do
  python3 benchmarks/external_bfcl.py --arm strata --profile E --reranker --llm qwen3.5-0.8b-instruct --per-split 20 --splits simple multiple parallel irrelevance --seed $S --out-dir test_logs/icml_phase8/6.1_bfcl
  python3 benchmarks/external_bfcl.py --arm skill_md_gguf --llm qwen3.5-0.8b-instruct --per-split 20 --splits simple multiple parallel irrelevance --seed $S --out-dir test_logs/icml_phase8/6.1_bfcl
done
python3 benchmarks/external_bfcl.py --arm react_skill_md_gguf --llm qwen3.5-0.8b-instruct --per-split 20 --splits simple multiple parallel irrelevance --max-turns 3 --seed 42 --out-dir test_logs/icml_phase8/6.1_bfcl
```

### 4.3 External Public Benchmark 2 — Filtered In-Domain DS-1000 (`N = 40`: `10` per library, Seed `42`)

```bash
for ARM in strata pure_gguf rag_skill_md_gguf; do
  python3 benchmarks/external_ds1000.py --arm $ARM --profile E --reranker --llm qwen3.5-0.8b-instruct --filter-mode in_domain --per-lib 10 --libs Numpy Pandas Sklearn Matplotlib --seed 42 --out-dir test_logs/icml_phase8/6.2_ds1000_indomain
done
```

### 4.4 External Public Benchmark 3 — Filtered In-Domain BigCodeBench-Instruct (`N = 40`, Seed `42`)

```bash
for ARM in strata pure_gguf rag_skill_md_gguf; do
  python3 benchmarks/external_bigcodebench.py --arm $ARM --profile E --reranker --llm qwen3.5-0.8b-instruct --filter-mode in_domain --max-tasks 40 --seed 42 --out-dir test_logs/icml_phase8/6.3_bigcodebench_indomain
done
```

### 4.5 Axis-by-Axis Ablation Study

```bash
python3 benchmarks/run_ablations.py --mode symbolic --out-dir test_logs/icml_phase8/6.5_ablations/symbolic
python3 benchmarks/run_ablations.py --mode neural --suite v2_expanded --llm qwen3.5-0.8b-instruct --seed 42 --out-dir test_logs/icml_phase8/6.5_ablations/neural_08b
python3 benchmarks/run_ablations.py --mode neural --suite v2_expanded --llm Qwen2.5-Coder-7B-Instruct-GGUF --seed 42 --out-dir test_logs/icml_phase8/6.5_ablations/neural
```

### 4.6 Aggregation, Wilson Confidence Intervals & Paired McNemar Tables

```bash
python3 benchmarks/visualize_results.py test_logs/icml_phase8/6.4_internal_full --out-dir docs/benchmarks/phase8/6.4_internal_full/summary --title-prefix "Phase 8/9 Internal Full — "
```

---

## 5. Subprocess Safety & OOM Confinement

Generated test scripts in `DS-1000` and `BigCodeBench` execute untrusted array/tensor indexing that can trigger runaway host RAM allocations. Both benchmarks route child execution exclusively through [`run_confined_python_script`](../benchmarks/evaluators.py), which enforces:
- `RLIMIT_AS = 3072 MB` virtual address-space cap (`mem_limit_mb=3072`) so runaway allocations fail cleanly with `MemoryError`/`SIGKILL` inside the child instead of invoking the host kernel OOM killer;
- `RLIMIT_CPU` bound to `timeout`, `RLIMIT_FSIZE = 64 MB`, and `RLIMIT_CORE = 0`;
- Single-thread native BLAS/OpenMP execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`);
- `oom_score_adj = 900` inside `preexec_fn`, plus `start_new_session=True` and `os.killpg(..., SIGKILL)` process-group cleanup.
