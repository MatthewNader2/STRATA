#!/usr/bin/env python3
"""
experiments/math_foundations/run_all.py

Runs the complete Phase M5 CPU-only Mathematical Foundations Suite:
  1. Vector Calculus Field Audit (`exp_vector_calculus.py`)
  2. Complete-Universe Scaling 1.4K -> 30K + Real-Neural Riemannian Ablation (`exp_complete_universe_scaling.py`)
  3. SuperGlue Entropic OT vs. Greedy (`exp_optimal_transport.py`)
  4. Submodular Log-Det Compression & Lagrangian Pareto Frontier (`exp_submodular_pareto.py`)

Saves `results_math_foundations.json`, `REPORT.md`, and 2x2 publication figure
`plots/math_foundations_summary.png`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PLOTS_DIR = HERE / "plots"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from exp_complete_universe_scaling import run_complete_universe_scaling_experiment
from exp_optimal_transport import run_optimal_transport_experiment
from exp_submodular_pareto import run_submodular_pareto_experiment
from exp_vector_calculus import run_vector_calculus_experiment


def main() -> int:
    t0 = time.perf_counter()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    vec = run_vector_calculus_experiment()
    scale = run_complete_universe_scaling_experiment()
    ot = run_optimal_transport_experiment()
    sp = run_submodular_pareto_experiment()

    # 2x2 Publication Summary Plot
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # Panel 1: Complete-Universe 30K Scaling (4 Architectures)
    sc_rows = scale["scales"]
    ns = [r["N"] for r in sc_rows]
    axes[0, 0].plot(ns, [r["full_5pillar_top1"] for r in sc_rows], "o-", color="#198754", linewidth=2.2, label="Full 5-Pillar Stack")
    axes[0, 0].plot(ns, [r["subns_tree_top1"] for r in sc_rows], "^-", color="#0d6efd", linewidth=2, label="2-Level Sub-NS Tree")
    axes[0, 0].plot(ns, [r["module_routed_top1"] for r in sc_rows], "s--", color="#fd7e14", linewidth=1.8, label="1-Level Module Route")
    axes[0, 0].plot(ns, [r["flat_top1"] for r in sc_rows], "x-", color="#dc3545", linewidth=2, label="Flat RAG")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_title("Complete-Universe Scaling (1.4K -> 30K)")
    axes[0, 0].set_xlabel("Total Morphisms N [log]")
    axes[0, 0].set_ylabel("Top-1 Accuracy")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].grid(alpha=0.3, which="both")
    axes[0, 0].legend(fontsize=8)

    # Panel 2: Vector Calculus & OT Summary AUROC / Accuracy Bars
    bar_labels = [
        "Margin\nCliff AUROC",
        "Path Detour\nAUROC",
        "Turning Angle\nAUROC",
        "Greedy OT\nExact Match",
        "Sinkhorn OT\nExact Match",
    ]
    bar_vals = [
        vec["cliff_flip_auroc"],
        vec["path_detour_auroc"],
        vec["path_turning_angle_auroc"],
        ot["greedy_exact_match_rate"],
        ot["ot_exact_match_rate"],
    ]
    bar_cols = ["#6f42c1", "#0d6efd", "#20c997", "#dc3545", "#198754"]
    axes[0, 1].bar(bar_labels, bar_vals, color=bar_cols, alpha=0.88)
    axes[0, 1].set_ylim(0.0, 1.08)
    axes[0, 1].set_title("Vector Calculus Diagnostics & Entropic OT")
    axes[0, 1].set_ylabel("AUROC / Exact-Match Rate")
    axes[0, 1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(bar_vals):
        axes[0, 1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    # Panel 3: Submodular Log-Det Compression V_sem(B)
    sr = sp["submodular_compression"]
    bs = [r["budget_B"] for r in sr]
    axes[1, 0].plot(bs, [r["submodular_V_sem"] for r in sr], "o-", color="#198754", linewidth=2.2, label="Submodular Log-Det")
    axes[1, 0].plot(bs, [r["random_V_sem"] for r in sr], "s--", color="#6c757d", linewidth=1.8, label="Random Mean (5x)")
    axes[1, 0].plot(bs, [r["top_rel_V_sem"] for r in sr], "^-", color="#dc3545", linewidth=1.8, label="Top-Relevance Greedy")
    axes[1, 0].set_xscale("log", base=2)
    axes[1, 0].set_title("Submodular Compression: V_sem(B)")
    axes[1, 0].set_xlabel("Subset Budget B [log2]")
    axes[1, 0].set_ylabel("Vendi Semantic Volume V_sem")
    axes[1, 0].grid(alpha=0.3, which="both")
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Lagrangian Accuracy-Latency-Safety Pareto Frontier
    ps = sp["pareto"]["pareto_sample"]
    sc = axes[1, 1].scatter(
        [c["latency_s"] for c in ps],
        [c["accuracy"] for c in ps],
        c=[c["false_accept_risk"] for c in ps],
        cmap="RdYlGn_r",
        s=90,
        edgecolor="#212529",
        linewidth=0.6,
    )
    p_st = sp["pareto"]["paper_strict_safety_point"]
    s_bl = sp["pareto"]["software_balanced_point"]
    axes[1, 1].scatter([p_st["latency_s"]], [p_st["accuracy"]], marker="*", s=240, color="#198754", edgecolor="black", label="Paper Strict-Safety")
    axes[1, 1].scatter([s_bl["latency_s"]], [s_bl["accuracy"]], marker="D", s=110, color="#0d6efd", edgecolor="black", label="Software Balanced")
    cbar = fig.colorbar(sc, ax=axes[1, 1])
    cbar.set_label("False-Accept Risk")
    axes[1, 1].set_title("Lagrangian Pareto Frontier (Acc vs Latency vs Risk)")
    axes[1, 1].set_xlabel("Relative Latency (s)")
    axes[1, 1].set_ylabel("Projected Accuracy")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    plot_path = PLOTS_DIR / "math_foundations_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    elapsed = round(time.perf_counter() - t0, 2)
    full_report = {
        "elapsed_s": elapsed,
        "vector_calculus": vec,
        "complete_universe_scaling": scale,
        "optimal_transport": ot,
        "submodular_pareto": sp,
        "plot_path": str(plot_path),
    }
    (HERE / "results_math_foundations.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Write clean REPORT.md
    md = [
        "# Phase M5 — Mathematical Foundations Suite Report",
        "",
        f"- Total Runtime: `{elapsed}s` (CPU-only, deterministic seeds)",
        "",
        "## 1. Vector Calculus & Differential Geometry Audit",
        f"- Margin-gradient cliff AUROC (predicting Top-1 perturbation flip): `{vec['cliff_flip_auroc']:.4f}` (margin-only: `{vec['margin_only_flip_auroc']:.4f}`, flip rate: `{vec['flip_rate']:.3f}`)",
        f"- Subgoal decomposition radial contraction (sink rate): `{vec['decomposition_sink_rate']:.3f}` (mean Δr: `{vec['mean_radial_delta_rad']:+.4f} rad`)",
        f"- Compositional path detour ratio: clean `{vec['clean_detour_ratio_mean']:.2f}` vs. bloated `{vec['bloated_detour_ratio_mean']:.2f}` (**AUROC `{vec['path_detour_auroc']:.4f}`**, turning angle AUROC `{vec['path_turning_angle_auroc']:.4f}`)",
        "",
        "## 2. Complete-Universe Scaling (`1,401 -> 30,000` Morphisms)",
        "| $N$ | $V_{\\text{sem}}$ (Flat) | $\\rho$ (Flat) | Flat RAG | 1-Level Mod | 2-Level Sub-NS | **Full 5-Pillar** | $dA/d\\log N$ (Flat) | $dA/d\\log N$ (5-Pillar) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in scale["scales"]:
        md.append(
            f"| `{r['N']}` | `{r['V_sem_flat']:.1f}` | `{r['crowding_rho_flat']:.1f}` | "
            f"`{r['flat_top1']:.3f}` | `{r['module_routed_top1']:.3f}` | `{r['subns_tree_top1']:.3f}` | "
            f"**`{r['full_5pillar_top1']:.3f}`** | `{r['dA_dlogN_flat']:+.3f}` | `{r['dA_dlogN_5pillar']:+.3f}` |"
        )
    nr = scale.get("real_neural_riemannian_ablation")
    if nr:
        md.extend([
            "",
            f"### Real-Neural Riemannian Metric Ablation (`{nr['cache_file']}`)",
            f"- `dim_in={nr['dim_in']} -> rank={nr['rank']}` | converged: `{nr['converged']}`",
            f"- Semantic Volume $V_{{\\text{{sem}}}}$: `{nr['raw_V_sem']:.2f}` -> **`{nr['warped_V_sem']:.2f}`** (**`{nr['v_sem_gain_x']:.2f}x`** expansion!)",
            f"- Crowding Density $\\rho$: `{nr['raw_crowding_rho']:.2f}` -> **`{nr['warped_crowding_rho']:.2f}`**",
            f"- Type-Incompatible Margin: `{nr['raw_margin']:+.4f}` -> **`{nr['warped_margin']:+.4f}`**",
        ])
    md.extend([
        "",
        "## 3. SuperGlue Entropic Optimal Transport vs. Independent Greedy",
        f"- Programs tested: `{ot['n_programs']}` (half all-in-universe, half with OOD clauses)",
        f"- Exact-Match Assignment: Greedy `{ot['greedy_exact_match_rate']:.3f}` vs. **Sinkhorn OT `{ot['ot_exact_match_rate']:.3f}`**",
        f"- Duplicate-Call Collisions: Greedy `{ot['greedy_duplicate_collisions']}` vs. **Sinkhorn OT `{ot['ot_duplicate_collisions']}`**",
        f"- OOD Dustbin F1: Greedy `{ot['greedy_ood_f1']:.3f}` vs. **Sinkhorn OT `{ot['ot_ood_f1']:.3f}`** (mean solve `{ot['ot_mean_solve_ms']:.2f} ms`)",
        "",
        "## 4. Submodular Compression & Lagrangian Pareto Frontier",
        "| Budget $B$ | Submodular $V_{\\text{sem}}$ | Random $V_{\\text{sem}}$ | Top-Rel $V_{\\text{sem}}$ | Submod Mod Cov | Top-Rel Mod Cov |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in sp["submodular_compression"]:
        md.append(
            f"| `{r['budget_B']}` | **`{r['submodular_V_sem']:.1f}`** | `{r['random_V_sem']:.1f}` | `{r['top_rel_V_sem']:.1f}` | "
            f"`{r['submodular_mod_coverage']:.3f}` | `{r['top_rel_mod_coverage']:.3f}` |"
        )
    p_st = sp["pareto"]["paper_strict_safety_point"]
    s_bl = sp["pareto"]["software_balanced_point"]
    md.extend([
        "",
        f"- Pareto non-dominated points: `{sp['pareto']['n_pareto_points']}` / `{sp['pareto']['n_configs']}` configs",
        f"- **Paper Strict-Safety Point:** `V_eff={p_st['V_eff']}, K={p_st['K']}, CEGIS={p_st['cegis']}` (acc `{p_st['accuracy']:.3f}`, latency `{p_st['latency_s']:.2f}s`, risk `{p_st['false_accept_risk']:.4f}`)",
        f"- **Software Balanced Point:** `V_eff={s_bl['V_eff']}, K={s_bl['K']}, CEGIS={s_bl['cegis']}` (acc `{s_bl['accuracy']:.3f}`, latency `{s_bl['latency_s']:.2f}s`, risk `{s_bl['false_accept_risk']:.4f}`)",
        "",
        f"Plot saved to `{plot_path}`.",
    ])
    (HERE / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(full_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
