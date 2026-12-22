# STRATA Phase-2 Roadmap (Deferred Production Tooling)

This document records capabilities intentionally deferred from the research core so they are not lost while keeping the ICML/ICLR/NeurIPS research prototype clean and auditable.

---

## 1. Automated Deterministic-First Universe Extractor
**Goal:** Eliminate manual authoring cost for large ecosystems (10,000+ APIs across Python, Rust, TypeScript, C++, OpenAPI, Protobuf).

- **Phase 2a — Deterministic AST / Stub Extraction (~80% of Schema v7):**
  - Extract typed signatures, default values, enums, module imports, and docstrings directly from `.pyi` stubs / Python `inspect`/AST, TypeScript `.d.ts`, Rust `rustdoc` JSON, OpenAPI/JSON Schema, and Protobuf descriptors.
- **Phase 2b — Offline LLM + Formal Audit Annotation (~20% semantic refinement):**
  - Annotate typestates, `resource_mode` (`value`, `acquire`, `borrow`, `borrow_mut`, `release`), refinement invariants, and algebraic property laws offline.
  - Validate every generated manifest via `scripts/lint_modules.py` and `scripts/audit_modules.py --strict-five-axis --strict-neutral`.
- **Phase 2c — Dynamic Trace Mining:**
  - Infer undocumented side effects, state transitions, and implicit exception preconditions for legacy untyped libraries by observing sandboxed test traces.

---

## 2. Hierarchical 2-Stage Retrieval for Large Universes ($|U| \ge 10{,}000$)
**Goal:** Keep Layer-1 retrieval latency and precision $O(\log |U|)$ at ecosystem scale.

- **Stage A:** Route prompt subgoals to top-$k$ modules / capability clusters via module summaries and Algebraic Scheme centroids.
- **Stage B:** Run dense + BM25 + cross-encoder reranking strictly inside the routed module slice with dynamic conformal $\tau_{H_0}$ calibration.

---

## 3. End-User Production Tooling
Deferred until the core synthesis and verification engine is empirically locked down:

- Interactive web/desktop UI showing certified SMC derivation DAGs, linear-resource flow, and refusal proofs.
- Continuous multi-turn session state, persistent workspace memory, and user feedback incorporation.
- Hot-swappable versioned universe registry and package manager (`strata add <universe>`).
- **Cryptographically signed universe manifests** (supply-chain security against poisoned `code_template` manifests).

---

## 4. Documented Theoretical Boundaries (Out of Scope by Design)
Even with STRATA's upgraded theory (Closed SMC exponential objects $A \Rightarrow B$, Boyland fractional permissions $q \in (0, 1]$, graded $N$-D `ShapeAlgebra`, and gradual dependent casts), the following remain fundamental limits:

1. **Non-compositional global invariants (Rice's theorem):** Subjective UI aesthetics, "fun gameplay feel", global asymptotic optimality, and arbitrary undecidable halting/convergence predicates cannot be certified purely compositionally.
2. **Arbitrary cyclic mutable pointer graphs:** Unsafe raw pointers and cyclic shared mutable graphs (`Rc<RefCell<Node>>`-style aliasing) fall outside decidable fractional permissions; STRATA fails closed rather than guessing soundness.
3. **Runtime-only external schemas:** Remote HTTP payloads whose schema is unknown until runtime can only be protected by fail-closed gradual boundary cast guards (`Dynamic -> Verified`), not proven statically beforehand.
