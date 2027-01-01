#!/usr/bin/env python3
"""Generate 4-panel summary plot and REPORT.md for J2 / Open-Domain experiments (J2-E1..J2-E4)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def main() -> int:
    e1 = json.loads((HERE / "results_j2_e1.json").read_text(encoding="utf-8"))
    e2 = json.loads((HERE / "results_j2_e2_summary.json").read_text(encoding="utf-8"))
    e3 = json.loads((HERE / "results_j2_e3_7b.json").read_text(encoding="utf-8"))
    e4 = json.loads((HERE / "results_j2_e4.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    fig.suptitle("STRATA — J2 / Open-Domain Improvement Experiments (J2-E1 to J2-E4)", fontsize=13.5, fontweight="bold")

    # Panel 1: J2-E1 Auto-repair vs False-repair
    ax = axes[0, 0]
    e1_keys = ["baseline_1h", "khop_2h", "khop_2h_plus_local_sig"]
    e1_lbls = ["Baseline\n(1-hop)", "K-Hop\n(2-hop)", "2-Hop +\nLocal Sig"]
    x = np.arange(len(e1_keys))
    pos_r = [100.0 * e1[k]["pos_repair_rate"] for k in e1_keys]
    neg_r = [100.0 * e1[k]["neg_false_repair_rate"] for k in e1_keys]
    b1 = ax.bar(x - 0.18, pos_r, 0.34, label="Auto-Repair (24 broken)", color="#2563eb")
    b2 = ax.bar(x + 0.18, neg_r, 0.34, label="False-Repair (6 OOD)", color="#dc2626")
    for rect, v in zip(b1, pos_r):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect, v in zip(b2, neg_r):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(e1_lbls)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate (%)")
    ax.set_title("J2-E1: Zero-Token Deterministic AST Patching")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: J2-E2 Best-of-K Wall Time & LLM Calls (and Consensus)
    ax = axes[0, 1]
    e2_keys = ["arm_a_k1", "arm_b_k3", "arm_c_k6"]
    e2_lbls = ["Arm A\n(K=1, no EW/C)", "Arm B\n(K=3, EW+C)", "Arm C\n(K=6, EW+MM+C)"]
    x2 = np.arange(len(e2_keys))
    walls = [e2[k]["total_wall_s"] for k in e2_keys]
    calls = [e2[k]["total_llm_calls"] for k in e2_keys]
    bars = ax.bar(x2, walls, 0.5, color=["#64748b", "#0891b2", "#0f766e"], label="Total Wall (s)")
    for rect, w, c in zip(bars, walls, calls):
        ax.text(rect.get_x() + rect.get_width() / 2, w + 12, f"{w:.0f}s\n({c} calls)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x2)
    ax.set_xticklabels(e2_lbls)
    ax.set_ylim(0, max(walls) * 1.24)
    ax.set_ylabel("Total Wall Time (s) — 5 tasks")
    ax.set_title("J2-E2: BigCodeBench Best-of-K Scaling (All 0/5 Pass, 5/5 BV)")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: J2-E3 Pure J1 vs Hybrid vs Whole-J2
    ax = axes[1, 0]
    m_keys = ["pure_j1", "strata_hybrid", "whole_j2"]
    m_lbls = ["Pure J1\n(SMC only)", "STRATA Hybrid\n(J1 -> J2)", "Whole-J2\n(Direct)"]
    x3 = np.arange(len(m_keys))
    exec_ok = [e3["modes"][k]["n_exec_ok"] for k in m_keys]
    bal_ok = [e3["modes"][k]["n_balanced"] for k in m_keys]
    w3 = [e3["modes"][k]["total_wall_ms"] / 1000.0 for k in m_keys]
    b3a = ax.bar(x3 - 0.18, exec_ok, 0.34, label="Exec Pass (of 4)", color="#16a34a")
    b3b = ax.bar(x3 + 0.18, bal_ok, 0.34, label="Resource Balanced", color="#7c3aed")
    for rect, v, ws in zip(b3a, exec_ok, w3):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v}/4\n({ws:.0f}s)", ha="center", va="bottom", fontsize=8)
    for rect, v in zip(b3b, bal_ok):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v}/4", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x3)
    ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 5.1)
    ax.set_ylabel("Tasks (n = 4)")
    ax.set_title("J2-E3: Pure J1 vs Hybrid vs Whole-J2 (Qwen2.5-Coder-7B)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: J2-E4 Reverse-Lifting AUROC
    ax = axes[1, 1]
    a_keys = ["spec_anchor_coverage", "lifted_morphism_coverage", "composite_score", "neg_dead_intermediates"]
    a_lbls = ["Spec Anchor\nCoverage", "Lifted Morph\nCoverage", "Composite\nScore", "-Dead\nIntermediates"]
    a_vals = [float(e4["auroc"][k] or 0.0) for k in a_keys]
    colors4 = ["#059669" if v > 0.5 else "#d97706" for v in a_vals]
    b4 = ax.barh(np.arange(len(a_keys)), a_vals, height=0.55, color=colors4)
    ax.axvline(0.5, color="#dc2626", linestyle="--", linewidth=1.2, label="Random (0.50)")
    for rect, v in zip(b4, a_vals):
        ax.text(v + 0.015, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(len(a_keys)))
    ax.set_yticklabels(a_lbls, fontsize=8.5)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel(f"AUROC (n={e4['n_trajectories']} trajectories: {e4['n_passed']} pass / {e4['n_failed']} fail)")
    ax.set_title("J2-E4: Static Reverse-Lifting vs Real Pass/Fail")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = PLOTS / "j2_open_domain_summary.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Write REPORT.md
    md = [
        "# J2 / Open-Domain Improvement Experiments (`J2-E1`–`J2-E4`)",
        "",
        "Summary plot: [`plots/j2_open_domain_summary.png`](plots/j2_open_domain_summary.png)",
        "",
        "## Phase I Core Fixes Landed Before Experiments",
        "- **Primary Typestate Specificity (`src/categorical_planner.py`):** `_match_slot_var` now ranks unifying candidates by exact primary typestate match, exact carrier match, then recency (fixing `PD_TO_SQL.df` selecting `df4: aggregated` over `df2: cleaned`).",
        "- **`sklearn.json` Top-Carrier Hardening:** Tightened 11 estimator/transformer slots (`SK_SELECT_FROM_MODEL`, `SKLEARN_MS_CROSS_VAL_SCORE`, `SK_CROSS_VAL_PREDICT`, `SK_LINEAR_SVC`, `SK_CALIBRATED_CV`, `SK_MULTILABEL_BINARIZER`, `SK_COUNT_VECTORIZER`, `SK_DICT_VECTORIZER`, `SK_GET_FEATURE_NAMES_OUT`, `SK_GET_SUPPORT`) to `BaseEstimator` + exact `sklearn::unfit_estimator` / `sklearn::fit_estimator`.",
        "- **Bounded 2-Hop Lossless AST Coercion (`src/drivers/python/bidirectional_elaborator.py`):** `_find_tier1_coercion_ast(max_hops=2)` composes `e2(e1(arg))` deterministically with `allow_lossy=False`.",
        "- **Compound Edge Witnesses & Latent Crash Fix:** Extended `PythonLanguageDriver.synthesize_edge_witnesses` to handle compound containers + `function_defaults` + `env_sig.module`, wired `synthesize_minimax_adversarial_witness` fallback in `src/strata_pipeline.py`, and fixed a real latent crash in `src/witness_synthesizer.py` (`ct.args[0].lower()` on `CarrierType` objects).",
        "- **Gates:** `check_static.py` OK, `lint_modules.py` `34/34`, `audit_modules.py` `0` errors (`4,995/4,995` 5-axis slots), `contract_test_manifests.py` `487/487`, `pytest tests/` `499/499`.",
        "",
        "---",
        "",
        "## `J2-E1` — Bounded $k$-Hop Coercion & Local Deterministic AST Patching",
        "Script: [`exp_j2_e1_local_ast_patching.py`](exp_j2_e1_local_ast_patching.py) | Data: [`results_j2_e1.json`](results_j2_e1.json)",
        "",
        "| Config | Auto-Repair (24 broken) | False-Repair (6 OOD controls) | Mean Latency |",
        "| :--- | :---: | :---: | :---: |",
        f"| `baseline_1h` (`max_hops=1`) | **`{e1['baseline_1h']['pos_repaired']}/{e1['baseline_1h']['pos_total']}` ({100*e1['baseline_1h']['pos_repair_rate']:.1f}%)** | `{e1['baseline_1h']['neg_false_repairs']}/{e1['baseline_1h']['neg_total']}` (`0.0%`) | `{e1['baseline_1h']['mean_latency_ms']:.3f} ms` |",
        f"| `khop_2h` (`max_hops=2`) | **`{e1['khop_2h']['pos_repaired']}/{e1['khop_2h']['pos_total']}` ({100*e1['khop_2h']['pos_repair_rate']:.1f}%)** | `{e1['khop_2h']['neg_false_repairs']}/{e1['khop_2h']['neg_total']}` (`0.0%`) | `{e1['khop_2h']['mean_latency_ms']:.3f} ms` |",
        f"| `khop_2h_plus_local_sig` (`2h + unique ED<=2`) | **`{e1['khop_2h_plus_local_sig']['pos_repaired']}/{e1['khop_2h_plus_local_sig']['pos_total']}` ({100*e1['khop_2h_plus_local_sig']['pos_repair_rate']:.1f}%)** | `{e1['khop_2h_plus_local_sig']['neg_false_repairs']}/{e1['khop_2h_plus_local_sig']['neg_total']}` (`0.0%`) | `{e1['khop_2h_plus_local_sig']['mean_latency_ms']:.3f} ms` |",
        "",
        "*(Note: `baseline_1h` hit `7/24` rather than `6/24` because `CleanTable <: TableFrame` collapsed `2h_6` to a 1-hop `TableFrame -> SeriesVec` edge.)*",
        "",
        "---",
        "",
        "## `J2-E2` — Best-of-$K$ + Edge Witnesses + Dual-Execution Consensus (`BigCodeBench`, `7B`)",
        "Data: [`results_j2_e2_summary.json`](results_j2_e2_summary.json)",
        "",
        "| Arm | Real `Pass@1` | `BOUNDARY_VERIFIED` | LLM Calls | Total Wall | Notable Task Shift |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
        f"| **`arm_a_k1`** (`K=1`, no EW/cons) | `{e2['arm_a_k1']['n_pass']}/5` | **`{e2['arm_a_k1']['n_boundary_verified']}/5`** | `{e2['arm_a_k1']['total_llm_calls']}` | `{e2['arm_a_k1']['total_wall_s']:.1f}s` | `BigCodeBench_208`: `FAILED (errors=5)` |",
        f"| **`arm_b_k3`** (`K=3`, EW+cons) | `{e2['arm_b_k3']['n_pass']}/5` | **`{e2['arm_b_k3']['n_boundary_verified']}/5`** | `{e2['arm_b_k3']['total_llm_calls']}` | `{e2['arm_b_k3']['total_wall_s']:.1f}s` | `BigCodeBench_208`: **`errors=5 → failures=1`** (`best_of_k`) |",
        f"| **`arm_c_k6`** (`K=6`, EW+MM+cons) | `{e2['arm_c_k6']['n_pass']}/5` | **`{e2['arm_c_k6']['n_boundary_verified']}/5`** | `{e2['arm_c_k6']['total_llm_calls']}` | `{e2['arm_c_k6']['total_wall_s']:.1f}s` | `BigCodeBench_222`: self-test `3/5 → 3/3`, hidden test still `failures=5` |",
        "",
        "**Key empirical finding:** Scaling `K` (`1 → 3 → 6`) eliminates runtime crashes (`BigCodeBench_208`: `errors=5 → failures=1`), but **does not break the correlated-error ceiling of LLM-authored self-tests**: candidates pass `3/3`, `4/5`, and `5/6` self-tests while failing hidden semantic assertions. Moreover, `edge_witnesses_checked=0` persisted across all 5 tasks because `BigCodeBench` starter signatures lack type annotations and `extract_specification_anchors` missed `quoted_columns` (`\"col3\"`, `'Date'`, `'Sales'`) and `expects_dataframe` on `BigCodeBench_110`.",
        "",
        "---",
        "",
        "## `J2-E3` — Pure J1 vs. STRATA Hybrid vs. Whole-Function J2 (`7B`)",
        "Script: [`exp_j2_e3_j1_skeleton_vs_j2.py`](exp_j2_e3_j1_skeleton_vs_j2.py) | Data: [`results_j2_e3_7b.json`](results_j2_e3_7b.json)",
        "",
        "| Mode (`n=4` multi-step tasks) | Exec Pass | Resource Balanced | Total Wall | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| **`pure_j1`** (SMC only) | `{e3['modes']['pure_j1']['n_exec_ok']}/4` | **`{e3['modes']['pure_j1']['n_balanced']}/4`** | `{e3['modes']['pure_j1']['total_wall_ms']/1000:.1f}s` | Passed `v2_nl_sqlite_pandas` (`CERTIFIED_SMC`) |",
        f"| **`strata_hybrid`** (J1 → J2) | **`{e3['modes']['strata_hybrid']['n_exec_ok']}/4`** | **`{e3['modes']['strata_hybrid']['n_balanced']}/4`** | `{e3['modes']['strata_hybrid']['total_wall_ms']/1000:.1f}s` | Kept `CERTIFIED_SMC` on SQLite + rescued `control_flow` (`BOUNDARY_VERIFIED`) |",
        f"| **`whole_j2`** (Direct J2) | **`{e3['modes']['whole_j2']['n_exec_ok']}/4`** | **`{e3['modes']['whole_j2']['n_balanced']}/4`** | **`{e3['modes']['whole_j2']['total_wall_ms']/1000:.1f}s`** | `4.5×` faster; `user_etl_sqlite`/`canonical` hit `FileNotFoundError` (no fixture file) |",
        "",
        "---",
        "",
        "## `J2-E4` — Static Reverse-Lifting Audit (Free J2 Code → Morphism Graph)",
        "Script: [`exp_j2_e4_reverse_lifting.py`](exp_j2_e4_reverse_lifting.py) | Data: [`results_j2_e4.json`](results_j2_e4.json)",
        "",
        f"- **Trajectories audited:** `{e4['n_trajectories']}` (`{e4['n_passed']}` pass / `{e4['n_failed']}` fail across `J2-E2`, `J2-E3`, `spot_v22`, `spot_v23`)",
        f"- **AUROC:** `spec_anchor_coverage = {e4['auroc']['spec_anchor_coverage']}`, `lifted_morphism_coverage = {e4['auroc']['lifted_morphism_coverage']}`, `composite_score = {e4['auroc']['composite_score']}`, `neg_dead_intermediates = {e4['auroc']['neg_dead_intermediates']}`",
        f"- **`composite >= 0.65`:** precision = `{e4['composite_ge_065']['precision']}`, recall = `{e4['composite_ge_065']['recall']}` (`TP={e4['composite_ge_065']['tp']}, FP={e4['composite_ge_065']['fp']}, FN={e4['composite_ge_065']['fn']}, TN={e4['composite_ge_065']['tn']}`)",
        "",
        "**Takeaway:** Once trajectories clear `BOUNDARY_VERIFIED`, static reverse-lifting alone cannot separate hidden algorithmic passes from failures (`AUROC ≈ 0.41–0.57`). Only `spec_anchor_coverage` exceeded random (`0.566`). Closing the `BigCodeBench` gap therefore requires **executable semantic/behavioral oracles** and stronger spec extraction rather than deeper AST heuristics.",
        "",
        "---",
        "",
        "## Remaining Theory-Limit Gaps Identified by Audit",
        "1. **Manifest top-carrier holes:** `229` remaining `carrier: \"any\" / \"object\"` data slots across `modules/*.json` (mainly `numpy`: 81, `pandas`: 48, `cryptography`: 31, `matplotlib`: 23, `python_core`: 22, `sklearn`: 19 after tightening 11).",
        "2. **`extract_specification_anchors` recall gap:** Missed quoted columns (`\"col3\"`, `'Date'`, `'Sales'`) and prose carrier cues (`'df' is not a DataFrame`) on `BigCodeBench`.",
        "3. **`TypeConstraintOracle` gated off in open-world J2:** `CONSTR: False` on all `BigCodeBench` runs (`allow_external_open_world=True`).",
        "4. **`dual_exec_consensus` weak pass bar:** Accepted candidates passing only `1/4` self-tests (`BigCodeBench_110`).",
        "5. **LLM-authored self-test correlation:** Same 7B model makes aligned mistakes in code and self-tests; true gain needs independent spec-derived/property oracles or stronger verifier models.",
    ]
    (HERE / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote:", out_png)
    print("Wrote:", HERE / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
