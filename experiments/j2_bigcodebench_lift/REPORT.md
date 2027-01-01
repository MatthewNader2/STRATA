# BigCodeBench J2 Lift Experiment (`experiments/j2_bigcodebench_lift/`)

Controlled ablation testing whether domain-agnostic Tier-2 (J2) synthesis, self-testing, CEGIS repair, and spec-critic mechanisms can lift local `Qwen2.5-Coder-7B-Instruct-GGUF` (Q4, seed `42`, RTX 3070 Ti 8 GiB, \$0) past `Local 7.6B Pure` (`15/40 = 37.5%`) and `Current STRATA 7.6B` (`14/40 = 35.0%`) on the exact `40` frozen `BigCodeBench-Instruct` tasks.

**Experiment integrity:** Zero modifications to `src/`, `modules/`, `tests/`, or `README.md`. Zero oracle leakage (`test` and `canonical_solution` never seen during synthesis, testing, selection, or repair). STRATA's exact non-overridable `SecurityPolicy` AST floor enforced on every candidate (`BigCodeBench_6`, `12`, `283` safely blocked in all runs).

---

## 1. Stage 1 — 12-Task Diagnostic Pilot (`test_logs/j2_bcb_lift_v2/`)

Subset: `BigCodeBench_{110, 142, 39, 45, 55, 64, 150, 172, 201, 208, 229, 261}`.

| Arm | Mechanism | Passed (`n=12`) | Tokens | Key Flips vs. Current STRATA |
| :--- | :--- | :---: | ---: | :--- |
| Current STRATA `7.6B` | Existing Profile `E` + RR | `1/12 (8.3%)` | — | Only `261` |
| `Local 7.6B Pure` | Single greedy call | `2/12 (16.7%)` | — | `110`, `142` |
| **`E1` (winner)** | Dual-family pool (clean `T=0.0, 0.45, 0.70` + checklist-first `T=0.25, 0.55`) + deterministic spec anchors + self-tests + family-balanced ResNet consensus | **`3/12 (25.0%)`** | **`45,659`** | Gained `110` (`clean_t0.0`, `h=2/2, s=3/5, fams=2`), `142` (`clean_t0.0`, `h=1/1, s=2/2`), **`201`** (`chk_t0.55`, `s=3/5`); lost `261` |
| `E2` | `E1` + up to 2 traceback-driven CEGIS repair turns | `3/12 (25.0%)` | `66,810` | `+21.2k` tokens, **`0` additional passes** |
| `E3` | `E2` + line-by-line Spec Critic + repair + Differential Judge | `3/12 (25.0%)` | `85,873` | `+40.2k` tokens, **`0` additional passes** |

*(An earlier pilot pass before fixing fence stripping in `_synthesize_self_tests` and quote escaping in `anchor_exc_*` also scored `3/12 (25.0%)` on `E1` with `S=0`, confirming clean de-diluted prompting itself recovered `110`, `142`, and `201`, while `chk_t0.55` solved `201` via real `s=3/5` consensus in v2.)*

---

## 2. Stage 2 — Full 40-Task Frozen BigCodeBench (`test_logs/j2_bcb_lift_v2/`)

Winning arm **`E1`** evaluated across all `40` frozen tasks (exact same `SecurityPolicy` floor and official `unittest` grader):

| Model / Arm | Passed (`n=40`) | Security-Permitted (`n=37`) | Security Blocked | Total Tokens | vs. Frontier Range (`35%–60%`) |
| :--- | :---: | :---: | :---: | ---: | :--- |
| Current STRATA `7.6B` (Q4 local) | `14/40 (35.0%)` | **`14/37 (37.8%)`** | `3` | `184,309` | Matches `gemma-4-31b-it` (`35.0%`) |
| `Local 7.6B Pure` (Q4 local) | **`15/40 (37.5%)`** | — | `0` | `~18,984` | Below `gpt-oss-20b` (`40.0%`) |
| `Arm E1` (experiment, Q4 local) | `13/40 (32.5%)` | `13/37 (35.1%)` | `3` | `150,590` | `-1` vs STRATA, `-2` vs Pure |
| **Oracle `Union(STRATA, E1)`** | **`17/40 (42.5%)`** | **`17/37 (45.9%)`** | `3` | — | Exceeds `gemma-4-31b` (`35%`), `gpt-oss-20b` (`40%`), near `qwen4-35b` (`45%`) |
| Oracle `Union(STRATA, Pure, E1)` | `17/40 (42.5%)` | — | `3` | — | `23/40 (57.5%)` fail in **every** 7B arm |

### Per-Task Flips (`E1` vs. `Current STRATA`)
- **Gained by `E1` (`+3`):**
  - `BigCodeBench_110` (`clean_t0.0`, `h=2/2, s=3/5, fams=2`) — included explicit `df.empty` guard.
  - `BigCodeBench_142` (`clean_t0.0`, `h=1/1, s=2/2`) — included explicit `set_title(...)` calls.
  - `BigCodeBench_201` (`chk_t0.55`, `s=3/5`) — beat **both** `STRATA` and `Pure`.
- **Lost by `E1` (`-4`):**
  - `BigCodeBench_0`: invented unrequested `if not numbers: raise ValueError(...)` (official test expects `0`).
  - `BigCodeBench_22`: invented unrequested `if K > len(l1) + len(l2): raise ValueError(...)` (official test samples with replacement via `random.choices`).
  - `BigCodeBench_268`: invented unrequested `if n_keys <= 0 or n_values <= 0: raise ValueError(...)` (official test expects `{}`).
  - `BigCodeBench_261`: plotted Cartesian `(x, y)` instead of polar `(theta, r)` (where STRATA's API/type scaffolding had helped).

---

## 3. Root-Cause Verdict & Recommendation

1. **Why `E1` did not beat Pure (`13/40` vs `15/40`) — Over-defensive hallucinated `raise` guards:**
   Asking the 7B model to *"satisfy every single ... exception condition and edge case"* caused it to **hallucinate unrequested `raise ValueError/TypeError` guards** on `BigCodeBench_0`, `22`, and `268` — turning 3 passing functions into crashes! Meanwhile, the 3 tasks it *gained* (`110`, `142`, `201`) had genuine prompt-specified requirements (`df.empty`, `set_title`, checklist structure).
2. **Why `E2` (CEGIS) and `E3` (Spec Critic + Judge) added zero lift on the 12-task pilot:**
   With the **same** 7B Q4 model writing both code and self-tests, the model shares the same blind spots in both roles (`0` extra passes for `+21.2k` to `+40.2k` tokens).
3. **The honest BigCodeBench ceiling for `Qwen2.5-Coder-7B Q4`:**
   - The **oracle union** of `STRATA + Pure + E1` is **`17/40 (42.5%)`** (`17/37 = 45.9%` security-permitted).
   - **`23/40 (57.5%)` fail in every single 7B arm** — genuine local `7B` Q4 algorithmic/library-detail reasoning limits compared to `27B–35B+` frontier models (`40%–60%`), unlike `internal_full` (`90.0%` vs `83.3%` best frontier) and `DS-1000` (`60.0%` vs `45.0%` best frontier) where STRATA's formal type/verification engine dominates.
4. **Do NOT promote `E1`/`E2`/`E3` as-is into `src/`** — the only clean, principled change worth testing next (if desired) is:
   - Keep **strict "raise ONLY when explicitly stated in the spec"** phrasing in J2/identity prompts (never inventing defensive exceptions), AND
   - Prefer the **identity shortcut on ties** when deterministic spec-anchor checks pass (`BigCodeBench_110`, `142`) without disabling STRATA's API/type scaffolding on tasks where it helps (`BigCodeBench_261`).
   - Otherwise, closing the remaining gap to `50%–60%` frontier models on open-body `BigCodeBench` requires either a **stronger base coder model** (e.g., `14B`/`32B` or next-gen `7B–9B` Q4) or **external execution feedback / verified examples** rather than more 7B self-prompting.
