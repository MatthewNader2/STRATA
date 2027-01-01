# STRATA Phase-2 Roadmap (Deferred End-to-End Software & Production Tooling)

This document strictly separates **STRATA's Core Paper Engine (Option A)** from **Optional Software Tool Extensions (Option B)** and **Delayed End-to-End Software/Convenience Tooling** so reviewers can evaluate the paper's formal claims cleanly without conflating them with future product automation.

## Scope Boundary Overview

| Track | Status | Included Components |
| :--- | :--- | :--- |
| **Option A — Core Paper Engine** | **Active / Default (`enable_tool_extensions=False`)** | J1 SMC composition (`categorical_planner.py`), split-conformal & entailment refusal arbitration (`conformal_calibrator.py`, `refusal_policy.py`), closed-loop Layer-3.5 → Layer-0 repair (`entailment_repair.py`), live read-only `SchemaProbeSpec` refinement (`schema_probing.py`), evidence-backed Stage-2 canonicalization (`grounding_canon.py`), CCC `Callable` joins, Plotkin-Pretnar `handled_effects`, alias/region-aware `FractionalPermissionTable`, verified macro promotion (`macro_schemes.py`), honest J2 static boundary elaboration (`bidirectional_elaborator.py`), replayable certificates (`certificates.py`), and hardened sandbox (`gevr_sandbox.py`, `security_policy.py`). |
| **Option B — Optional Software Tool Extensions** | **Implemented, Opt-In (`--tool-extensions`)** | Outside core paper claims; stamped into certificate `tool_extensions_enabled`. Includes dynamic Hoare SMT contracts (`contract_ir.py`, `smt_refinement.py` via SymPy / optional Z3), metamorphic behavioral oracle (`behavioral_oracle.py`), session micro-universe probing (`micro_universe.py`), and multiplicity-tracked region effect calculus (`effect_calculus.py`). |
| **Phase 2 — Convenience / End-to-End Software** | **Deferred (Not in Paper Core)** | Listed below. These improve user convenience and ecosystem ingestion speed rather than STRATA's core theoretical accuracy or soundness. |

---

## 1. Automated Deterministic-First Universe Extractor (Deferred)
**Goal:** Eliminate manual authoring cost for large ecosystems (10,000+ APIs across Python, Rust, TypeScript, C++, OpenAPI, Protobuf, and MCP tools).

- **Phase 2a — Deterministic AST / Stub Extraction (~80% of Schema v8):**
  - Extract typed signatures, default values, enums, module imports, and docstrings directly from `.pyi` stubs / Python `inspect`/AST, TypeScript `.d.ts`, Rust `rustdoc` JSON, OpenAPI/JSON Schema, Protobuf descriptors, and MCP tool schemas.
- **Phase 2b — Offline LLM + Formal Audit Annotation (~20% semantic refinement):**
  - Annotate typestates, `resource_mode` (`value`, `acquire`, `borrow`, `borrow_mut`, `release`), refinement invariants, `handled_effects`, and algebraic property laws offline.
  - Automatically fuzz-verify every generated manifest via `scripts/lint_modules.py`, `scripts/audit_modules.py --strict-five-axis --strict-neutral`, and `scripts/contract_test_manifests.py --strict`.
- **Phase 2c — Dynamic Trace Mining:**
  - Infer undocumented side effects, state transitions, and implicit exception preconditions for legacy untyped libraries by observing sandboxed test traces.

---

## 2. Hierarchical 2-Stage Retrieval for Massive Universes ($|U| \ge 10{,}000$) (Deferred)
**Goal:** Keep Layer-1 retrieval latency and precision $O(\log |U|)$ at ecosystem scale.

- **Stage A:** Route prompt subgoals to top-$k$ modules / capability clusters via module summaries and Algebraic Scheme centroids.
- **Stage B:** Run dense + BM25 + cross-encoder reranking strictly inside the routed module slice with dynamic conformal $\tau_{H_0}$ calibration.

---

## 3. Universal Agent Kernel & End-User Production Tooling (Deferred)
Deferred until the core synthesis and verification engine is empirically locked down:

- **MCP / CLI / Multi-File Repo IR Adapter:** Expose MCP tools, CLI binaries, REST APIs, and local repo functions as first-class morphisms inside a live session universe so STRATA serves as a proof-carrying execution kernel for agentic workflows.
- **Persistent Session Memory & Feedback Loop:** Continuous multi-turn state, workspace memory, and user-approved macro promotion persistence across sessions.
- **Interactive UI / Visualizer:** Web/desktop UI rendering certified SMC derivation DAGs, linear-resource flow, algebraic effect discharge, and refusal proofs.
- **Versioned Package Registry & Supply-Chain Security:** Hot-swappable universe registry (`strata add <universe>`) with **cryptographically signed manifests** defending against poisoned `code_template` entries.
- **Fresh Post-Fix GPU Benchmark Matrix & README Figure Regeneration:** Run a clean GPU matrix (`--filter-mode all` and `--filter-mode in_domain`, zero `basis_complete` ground-truth selection bias, matched ReAct/Pure budgets, separate `CERTIFIED_SMC` vs. `BOUNDARY_VERIFIED` precision) once code changes freeze, replacing the pre-fix tables in `README.md`.

---

## 4. Documented Theoretical Boundaries (Out of Scope by Design)
Even with STRATA's upgraded theory (Closed SMC exponential objects $A \Rightarrow B$, Plotkin-Pretnar effect handlers, alias- and region-aware Boyland fractional permissions $q \in (0, 1]$, graded $N$-D `ShapeAlgebra`, and gradual dependent casts), the following remain fundamental limits:

1. **Non-compositional global invariants (Rice's theorem):** Subjective UI aesthetics, "fun gameplay feel", global asymptotic optimality, and arbitrary undecidable halting/convergence predicates cannot be certified purely compositionally.
2. **Arbitrary cyclic mutable pointer graphs:** Unsafe raw pointers and cyclic shared mutable graphs (`Rc<RefCell<Node>>`-style aliasing) fall outside decidable fractional permissions; STRATA fails closed rather than guessing soundness.
3. **Runtime-only external schemas:** Remote HTTP payloads whose schema is unknown until runtime can only be protected by fail-closed gradual boundary cast guards (`Dynamic -> Verified`), not proven statically beforehand.
