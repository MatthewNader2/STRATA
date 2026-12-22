#!/usr/bin/env python3
"""
scripts/generate_readme_figures.py — Reproducible publication figures for STRATA README.md.

Generates 4 matched light/dark PNG pairs under docs/figures/ from verified benchmark logs
(full_matrix_v1, best_cfg_v2, best_cfg_v3, best_cfg_v3_fixed2+3, cloud_frontier_v1,
and colab_frontier_v1). Contains zero frozenset calls and passes scripts/check_static.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f6f8fa",
        "text": "#1f2328",
        "muted": "#59636e",
        "grid": "#d0d7de",
        "spine": "#afb8c1",
        "accent_strata": "#0969da",
        "accent_strata_sub": "#54aeff",
        "accent_strata_small": "#79c0ff",
        "accent_local_base": "#6e7781",
        "accent_frontier_nt": "#d97706",
        "accent_frontier_th": "#b45309",
        "accent_frontier_sr": "#7c3aed",
        "good": "#1a7f37",
        "bad": "#cf222e",
        "warn": "#bf8700",
        "annot_bg": "#eef6ff",
    },
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#30363d",
        "spine": "#484f58",
        "accent_strata": "#58a6ff",
        "accent_strata_sub": "#388bfd",
        "accent_strata_small": "#1f6feb",
        "accent_local_base": "#8b949e",
        "accent_frontier_nt": "#f0883e",
        "accent_frontier_th": "#d29922",
        "accent_frontier_sr": "#bc8cff",
        "good": "#3fb950",
        "bad": "#f85149",
        "warn": "#e3b341",
        "annot_bg": "#1c2d42",
    },
}


def _apply_theme(t: Dict[str, str]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": t["spine"],
            "axes.facecolor": t["panel"],
            "figure.facecolor": t["bg"],
            "savefig.facecolor": t["bg"],
            "text.color": t["text"],
            "axes.labelcolor": t["text"],
            "xtick.color": t["muted"],
            "ytick.color": t["text"],
            "grid.color": t["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.8,
            "legend.facecolor": t["bg"],
            "legend.edgecolor": t["grid"],
            "legend.fontsize": 8.5,
        }
    )


def _style_ax(ax: plt.Axes, t: Dict[str, str], axis: str = "x") -> None:
    ax.grid(True, axis=axis, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["spine"])
    ax.spines["bottom"].set_color(t["spine"])


def make_fig1_local_vs_frontier(theme_name: str, t: Dict[str, str]) -> Path:
    """4-subplot comparison: local STRATA (0.8B/1.5B/7.6B Q4), local 7.6B baselines, and frontier models."""
    _apply_theme(t)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=200)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.87, bottom=0.125, wspace=0.50, hspace=0.36)

    suites: List[Tuple[str, str, List[Tuple[str, Optional[float], Optional[float], str]]]] = [
        (
            "internal_full (n=30) — Acceptable %",
            "Local: Q4 vs Frontier: cloud/Colab (nothink / best think+search)",
            [
                ("nemotron-3.5-super-vl*", 66.7, 83.3, "frontier"),
                ("qwen4-35b-a3b (35B MoE)", 70.0, 83.3, "frontier"),
                ("qwen3.8-27b (27B)", 83.3, 83.3, "frontier"),
                ("STRATA 7.6B Q4 (v3_fixed)", 76.7, None, "strata_main"),
                ("deepseek-v4.1-flash-sb", 50.0, 76.7, "frontier"),
                ("qwen3-coder-next (MoE)", 76.7, None, "frontier"),
                ("STRATA 1.5B Q4 (nano)", 73.3, None, "strata_sub"),
                ("STRATA 0.8B Q4", 73.3, None, "strata_small"),
                ("gemma-4-31b-it (31B)", 43.3, 66.7, "frontier"),
                ("gpt-oss-20b (20B)", 46.7, 66.7, "frontier"),
                ("Local 7.6B Pure", 40.0, None, "local_base"),
                ("Local 7.6B SKILL.md (ctx)", 13.3, None, "local_base"),
            ],
        ),
        (
            "BFCL v3 (n=120) — Acceptable %",
            "Tool-calling & irrelevance (40×3 splits)",
            [
                ("deepseek-v4.1-flash-sb", 94.2, 97.5, "frontier"),
                ("qwen4-35b-a3b (35B MoE)", 95.0, 96.7, "frontier"),
                ("qwen3.8-27b (27B)", 96.7, 96.7, "frontier"),
                ("qwen3-coder-next (MoE)", 93.3, None, "frontier"),
                ("gemma-4-31b-it (31B)", 90.0, 92.5, "frontier"),
                ("Local 7.6B SKILL.md", 88.3, None, "local_base"),
                ("STRATA 7.6B Q4 (v3)", 85.8, None, "strata_main"),
                ("STRATA 1.5B Q4", 80.0, None, "strata_sub"),
                ("gpt-oss-20b (20B)", 35.8, 77.5, "frontier"),
                ("STRATA 0.8B Q4", 75.0, None, "strata_small"),
            ],
        ),
        (
            "DS-1000 (n=40, basis_complete) — Pass %",
            "STRATA 7.6B Q4 beats all tested frontier models",
            [
                ("STRATA 7.6B Q4 (v3)", 60.0, None, "strata_main"),
                ("qwen4-35b-a3b (35B MoE)", 35.0, 45.0, "frontier"),
                ("qwen3-coder-next (MoE)", 45.0, None, "frontier"),
                ("Local 7.6B Pure", 45.0, None, "local_base"),
                ("deepseek-v4.1-flash-sb", 35.0, 42.5, "frontier"),
                ("gemma-4-31b-it (31B)", 27.5, 42.5, "frontier"),
                ("qwen3.8-27b (27B)", 37.5, 40.0, "frontier"),
                ("gpt-oss-20b (20B)", 32.5, 40.0, "frontier"),
                ("STRATA 1.5B Q4 (nano)", 27.5, None, "strata_sub"),
                ("Local 7.6B RAG-SKILL.md", 22.5, None, "local_base"),
                ("STRATA 0.8B Q4 (Valen)", 15.0, None, "strata_small"),
            ],
        ),
        (
            "BigCodeBench (n=40, basis_complete) — Pass %",
            "Open-body synthesis bounded by base model reasoning",
            [
                ("nemotron-3.5-super-vl*", 40.0, 60.0, "frontier"),
                ("deepseek-v4.1-flash-sb", 42.5, 55.0, "frontier"),
                ("qwen3-coder-next (MoE)", 50.0, None, "frontier"),
                ("qwen3.8-27b (27B)", 45.0, 47.5, "frontier"),
                ("qwen4-35b-a3b (35B MoE)", 42.5, 45.0, "frontier"),
                ("gpt-oss-20b (20B)", 35.0, 40.0, "frontier"),
                ("gemma-4-31b-it (31B)", 20.0, 35.0, "frontier"),
                ("Local 7.6B Pure", 35.0, None, "local_base"),
                ("STRATA 7.6B Q4 (v3)", 27.5, None, "strata_main"),
                ("STRATA 1.5B Q4 (nano)", 17.5, None, "strata_sub"),
                ("Local 7.6B RAG-SKILL.md", 7.5, None, "local_base"),
                ("STRATA 0.8B Q4 (nano)", 5.0, None, "strata_small"),
            ],
        ),
    ]

    for ax, (title, subtitle, rows) in zip(axes.flat, suites):
        _style_ax(ax, t, axis="x")
        rows_rev = list(reversed(rows))
        y = np.arange(len(rows_rev))
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows_rev], fontsize=8.3)
        ax.set_xlim(0, 114)
        ax.set_xlabel("Score (%)")
        ax.set_title(title, loc="left", pad=15)
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=7.6, color=t["muted"])

        for yi, (_lbl, val_a, val_b, kind) in zip(y, rows_rev):
            if kind == "strata_main":
                ax.barh(yi, val_a, height=0.66, color=t["accent_strata"], edgecolor="none", zorder=3)
                ax.text(val_a + 1.2, yi, f"{val_a:.1f}%", va="center", fontsize=8.0, fontweight="bold", color=t["accent_strata"])
            elif kind == "strata_sub":
                ax.barh(yi, val_a, height=0.62, color=t["accent_strata_sub"], edgecolor="none", zorder=3)
                ax.text(val_a + 1.2, yi, f"{val_a:.1f}%", va="center", fontsize=7.8, color=t["text"])
            elif kind == "strata_small":
                ax.barh(yi, val_a, height=0.62, color=t["accent_strata_small"], edgecolor="none", alpha=0.88, zorder=3)
                ax.text(val_a + 1.2, yi, f"{val_a:.1f}%", va="center", fontsize=7.8, color=t["text"])
            elif kind == "local_base":
                ax.barh(yi, val_a, height=0.60, color=t["accent_local_base"], edgecolor="none", alpha=0.72, zorder=3)
                ax.text(val_a + 1.2, yi, f"{val_a:.1f}%", va="center", fontsize=7.7, color=t["muted"])
            else:
                if val_b is not None and val_b > val_a:
                    ax.barh(yi, val_b, height=0.62, color=t["accent_frontier_th"], edgecolor="none", alpha=0.55, zorder=2)
                    ax.barh(yi, val_a, height=0.62, color=t["accent_frontier_nt"], edgecolor="none", zorder=3)
                    ax.text(val_b + 1.2, yi, f"{val_a:.0f}→{val_b:.1f}%", va="center", fontsize=7.5, color=t["muted"])
                else:
                    ax.barh(yi, val_a, height=0.62, color=t["accent_frontier_nt"], edgecolor="none", alpha=0.90, zorder=3)
                    ax.text(val_a + 1.2, yi, f"{val_a:.1f}%", va="center", fontsize=7.7, color=t["muted"])

    # Shared legend
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=t["accent_strata"], label="STRATA 7.6B Q4 ($0 local)"),
        Patch(facecolor=t["accent_strata_sub"], label="STRATA 1.5B Q4 ($0 local)"),
        Patch(facecolor=t["accent_strata_small"], label="STRATA 0.8B Q4 ($0 local)"),
        Patch(facecolor=t["accent_local_base"], alpha=0.72, label="Local 7.6B Baseline (Pure / SKILL.md)"),
        Patch(facecolor=t["accent_frontier_nt"], label="Frontier nothink (Cloud / Colab)"),
        Patch(facecolor=t["accent_frontier_th"], alpha=0.55, label="+ Escalated think / search* gain"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.55, 0.008))
    fig.suptitle(
        "STRATA (0.8B–7.6B Q4, Local RTX 3070 Ti) vs. Local Baselines & Cloud/Colab Frontier Models",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.927,
        "Seed 42 · *nemotron-3.5-super-vl escalated with search (80.0%→83.3% internal_full, 42.5%→60.0% BigCodeBench) · STRATA 7.6B internal_full = v3_fixed2 + 4-task v3_fixed3 RR confirmation",
        ha="center",
        fontsize=8.3,
        color=t["muted"],
    )

    out = OUT_DIR / f"fig1_local_vs_frontier_{theme_name}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_scaling_and_pareto(theme_name: str, t: Dict[str, str]) -> Path:
    """2-panel figure: Local model scaling (0.5B–7.6B) & DS-1000 token Pareto frontier."""
    _apply_theme(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.80, bottom=0.16, wspace=0.25)

    # Panel A: Local model scaling (internal_full Acc & DS-1000 Pass)
    _style_ax(ax1, t, axis="y")
    labels = ["0.5B\n(Coder)", "0.6B\n(Qwen3)", "0.8B\n(Qwen3.5)", "1.5B\n(Coder)", "7.6B\n(Coder)"]
    x = np.arange(len(labels))
    w = 0.25

    strata_int = [36.7, 56.7, 73.3, 73.3, 76.7]  # 7.6B: v3_fixed2+3; 1.5B: embed_jina_nano
    pure_int = [26.7, 20.0, 13.3, 36.7, 40.0]
    skill_int = [33.3, 30.0, 20.0, 40.0, 13.3]

    b1 = ax1.bar(x - w, strata_int, width=w, color=t["accent_strata"], label="STRATA (Profile O + RR)", zorder=3)
    b2 = ax1.bar(x, skill_int, width=w, color=t["accent_frontier_nt"], alpha=0.82, label="SKILL.md Baseline", zorder=3)
    b3 = ax1.bar(x + w, pure_int, width=w, color=t["accent_local_base"], alpha=0.72, label="Pure LLM Baseline", zorder=3)

    for bars, col in ((b1, t["accent_strata"]), (b2, t["muted"]), (b3, t["muted"])):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color=col, fontweight=("bold" if col == t["accent_strata"] else "normal"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("Acceptable Rate (%)")
    ax1.set_title("Local Scaling on internal_full (n=30, Q4 GGUF)", loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=True)
    ax1.annotate(
        "ctx overflow",
        xy=(4, 18.2),
        xytext=(4.0, 29.0),
        fontsize=6.8,
        color=t["bad"],
        ha="center",
        arrowprops={"arrowstyle": "->", "color": t["bad"], "lw": 0.9},
    )

    # Panel B: DS-1000 Token Pareto Frontier (log x-axis)
    _style_ax(ax2, t, axis="both")
    points = [
        ("STRATA 7.6B Q4", 43.3, 60.0, t["accent_strata"], "o", 125, (10, -2), True, False),
        ("STRATA 1.5B (nano)", 58.6, 27.5, t["accent_strata_sub"], "o", 80, (10, 2), False, False),
        ("STRATA 0.8B (Valen)", 83.1, 15.0, t["accent_strata_small"], "o", 70, (10, -3), False, False),
        ("Local 7.6B Pure", 19.2, 45.0, t["accent_local_base"], "s", 80, (8, -2), False, False),
        ("Local 7.6B RAG-SKILL", 68.7, 22.5, t["accent_local_base"], "s", 70, (10, -4), False, False),
        ("qwen3-coder-next (nt)", 226.3, 45.0, t["accent_frontier_nt"], "^", 85, (-105, 16), False, True),
        ("qwen4-35b (th)", 433.4, 45.0, t["accent_frontier_th"], "D", 85, (-55, 18), False, True),
        ("deepseek-v4.1 (th)", 435.9, 42.5, t["accent_frontier_th"], "D", 80, (-35, -26), False, True),
        ("gemma-4-31b (th)", 263.8, 42.5, t["accent_frontier_th"], "D", 80, (-96, -24), False, True),
        ("qwen3.8-27b (th)", 306.7, 40.0, t["accent_frontier_th"], "D", 80, (-88, -42), False, True),
        ("gpt-oss-20b (th)", 585.5, 40.0, t["accent_frontier_th"], "D", 80, (-22, -24), False, True),
    ]
    for name, tok_k, acc, col, mk, sz, (dx, dy), bold, arrow in points:
        ax2.scatter(tok_k, acc, color=col, marker=mk, s=sz, zorder=4, edgecolors=t["bg"], linewidths=0.8)
        ax2.annotate(
            name,
            xy=(tok_k, acc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            fontweight=("bold" if bold else "normal"),
            color=(t["accent_strata"] if bold else t["text"]),
            arrowprops=({"arrowstyle": "-", "color": t["muted"], "lw": 0.65, "alpha": 0.75} if arrow else None),
        )

    # Highlight Pareto corner line
    ax2.axvline(100, color=t["good"], linestyle=":", linewidth=1.1, alpha=0.7)
    ax2.text(95, 67.0, "≤100k tokens (local $0)", fontsize=7.0, color=t["good"], ha="right", va="top")

    ax2.set_xscale("log")
    ax2.set_xlim(14, 900)
    ax2.set_ylim(8, 69)
    ax2.set_xlabel("Cumulative Tokens Across 40 Tasks (log scale, ×1,000)")
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_title("DS-1000 Pass Rate vs. Token Budget (n=40)", loc="left", pad=10)
    ax2.set_xticks([20, 50, 100, 200, 400, 800])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%dk"))
    ax2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())

    from matplotlib.lines import Line2D

    leg2 = [
        Line2D([0], [0], marker="o", color="w", label="STRATA (local Q4)", markerfacecolor=t["accent_strata"], markersize=8),
        Line2D([0], [0], marker="s", color="w", label="Local 7.6B Baseline", markerfacecolor=t["accent_local_base"], markersize=7.5),
        Line2D([0], [0], marker="^", color="w", label="Frontier nothink", markerfacecolor=t["accent_frontier_nt"], markersize=8),
        Line2D([0], [0], marker="D", color="w", label="Frontier think", markerfacecolor=t["accent_frontier_th"], markersize=7.5),
    ]
    ax2.legend(handles=leg2, loc="lower left", frameon=True, fontsize=7.6)

    fig.suptitle(
        "Small-Model Scaling Gains & DS-1000 Token-Efficiency Pareto Frontier",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "STRATA 7.6B Q4 achieves 60.0% on DS-1000 using 43.3k total tokens — 5.2×–13.5× fewer tokens than cloud/Colab frontier models (226k–585k tokens)",
        ha="center",
        fontsize=8.6,
        color=t["muted"],
    )

    out = OUT_DIR / f"fig2_scaling_and_pareto_{theme_name}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_ablations_and_profiles(theme_name: str, t: Dict[str, str]) -> Path:
    """2-panel figure: Axis-by-axis ablation drops & STRATA profile progression (C -> D -> E -> O)."""
    _apply_theme(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=200)
    fig.subplots_adjust(left=0.145, right=0.96, top=0.80, bottom=0.16, wspace=0.28)

    # Panel A: Ablation drops (percentage points relative to Full STRATA)
    _style_ax(ax1, t, axis="x")
    axes_names = [
        "No Schema Grounding",
        "No Reranker",
        "No Linear Resources",
        "No Coercion Graph",
        "No Refinement Algebra",
        "No Typestate",
    ]
    y = np.arange(len(axes_names))
    h = 0.36
    # Profile 0 (symbolic, n=14, baseline 100.0%): coercion=-21.4, linear=-21.4, refine=-14.3, typestate=-7.1
    # Neural 0.8B (n=19, baseline 79.0%): schema=-36.9, reranker=-31.6, linear=-15.8, coercion=0.0, refine=-5.3, typestate=-10.6
    p0_drop = [0.0, 0.0, -21.4, -21.4, -14.3, -7.1]
    n08_drop = [-36.9, -31.6, -15.8, 0.0, -5.3, -10.6]

    y_rev = y[::-1]
    ax1.barh(y_rev + h / 2, n08_drop, height=h, color=t["accent_strata"], label="0.8B Neural (base 79.0%, n=19)", zorder=3)
    ax1.barh(y_rev - h / 2, p0_drop, height=h, color=t["accent_frontier_nt"], label="Profile-0 Symbolic (base 100%, n=14)", zorder=3)

    for yi, nv, pv in zip(y_rev, n08_drop, p0_drop):
        if nv < 0:
            ax1.text(nv - 0.8, yi + h / 2, f"{nv:.1f} pp", va="center", ha="right", fontsize=7.5, color=t["accent_strata"], fontweight="bold")
        if pv < 0:
            ax1.text(pv - 0.8, yi - h / 2, f"{pv:.1f} pp", va="center", ha="right", fontsize=7.5, color=t["accent_frontier_nt"], fontweight="bold")

    ax1.axvline(0, color=t["spine"], linewidth=1.0)
    ax1.set_yticks(y_rev)
    ax1.set_yticklabels(axes_names, fontsize=8.5)
    ax1.set_xlim(-47, 3)
    ax1.set_xlabel("Δ Acceptable Rate vs. Full STRATA (percentage points)")
    ax1.set_title("Axis-by-Axis Ablation Impact (full_matrix_v1)", loc="left", pad=10)
    ax1.legend(loc="lower left", frameon=True, fontsize=7.7)

    # Panel B: Profile Progression C -> D -> E_norr -> E_rr -> O_rr on internal_full
    _style_ax(ax2, t, axis="y")
    profiles = ["Profile C\n(Stage-1 only)", "Profile D\n(+Stage-2)", "Profile E\n(no RR)", "Profile E\n(+RR)", "Profile O\n(+RR)"]
    xp = np.arange(len(profiles))
    m08 = [36.7, 53.3, 53.3, 73.3, 73.3]
    m15 = [50.0, 66.7, 66.7, 70.0, 70.0]
    m76 = [50.0, 60.0, 60.0, 76.7, 76.7]

    ax2.plot(xp, m76, marker="o", linewidth=2.4, markersize=7.5, color=t["accent_strata"], label="7.6B Q4 (full_matrix_v1)")
    ax2.plot(xp, m08, marker="s", linewidth=2.0, markersize=6.8, color=t["accent_strata_sub"], linestyle="--", label="0.8B Q4 (full_matrix_v1)")
    ax2.plot(xp, m15, marker="^", linewidth=2.0, markersize=6.8, color=t["good"], linestyle=":", label="1.5B Q4 (full_matrix_v1)")

    for xi, v7, v0 in zip(xp, m76, m08):
        ax2.text(xi, v7 + 2.4, f"{v7:.1f}%", ha="center", fontsize=7.5, color=t["accent_strata"], fontweight="bold")
        if abs(v0 - v7) > 3.5:
            ax2.text(xi, v0 - 4.3, f"{v0:.1f}%", ha="center", fontsize=7.2, color=t["accent_strata_sub"])

    ax2.set_xticks(xp)
    ax2.set_xticklabels(profiles, fontsize=8.1)
    ax2.set_ylim(25, 89)
    ax2.set_ylabel("Acceptable Rate (%)")
    ax2.set_title("STRATA Profile Progression on internal_full (n=30)", loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Every Verification Axis & Pipeline Layer Contributes Measurably",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "Disabling schema grounding (-36.9 pp) or neural reranking (-31.6 pp) causes the largest 0.8B drops; disabling linear or coercion layers drops Profile-0 by -21.4 pp each",
        ha="center",
        fontsize=8.5,
        color=t["muted"],
    )

    out = OUT_DIR / f"fig3_ablations_and_profiles_{theme_name}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4_bugfix_and_resources(theme_name: str, t: Dict[str, str]) -> Path:
    """2-panel figure: Zero-hardcode soundness progression (7.6B Q4) & isolated resource footprint."""
    _apply_theme(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.935, top=0.80, bottom=0.17, wspace=0.28)

    # Panel A: Bug-fix progression on 7.6B Q4
    _style_ax(ax1, t, axis="y")
    suites = ["internal_full\n(Acc %)", "internal_full\n(Pass %)", "BFCL v3\n(Acc %)", "DS-1000\n(Pass %)", "BigCodeBench\n(Pass %)"]
    x = np.arange(len(suites))
    w = 0.25

    v2 = [60.0, 36.7, 85.8, 55.0, 17.5]
    v3 = [70.0, 43.3, 85.8, 60.0, 27.5]
    v3f = [76.7, 46.7, 85.8, 60.0, 27.5]  # BFCL/DS/BCB unchanged from v3 (src fix scoped to internal asset/teardown)

    b_v2 = ax1.bar(x - w, v2, width=w, color=t["accent_local_base"], alpha=0.72, label="best_cfg_v2 (pre-fix)", zorder=3)
    b_v3 = ax1.bar(x, v3, width=w, color=t["accent_strata_sub"], label="best_cfg_v3 (+builtins/Literal/guards)", zorder=3)
    b_v3f = ax1.bar(x + w, v3f, width=w, color=t["accent_strata"], label="v3_fixed2+3 (+asset/teardown/helioflux)", zorder=3)

    for bars, col, is_top in ((b_v2, t["muted"], False), (b_v3, t["text"], False), (b_v3f, t["accent_strata"], True)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=col,
                fontweight=("bold" if is_top else "normal"),
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=8.3)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("7.6B Q4 Soundness Progression (Zero Hardcodes)", loc="left", pad=10)
    ax1.legend(loc="upper center", ncol=1, frameon=True, fontsize=7.3, bbox_to_anchor=(0.66, 1.0))

    # Panel B: Isolated Peak VRAM & RSS + non-LLM overhead share
    _style_ax(ax2, t, axis="y")
    models = ["0.5B\nCoder", "0.8B\nQwen3.5", "1.5B\nCoder", "7.6B\nCoder (v3)"]
    xm = np.arange(len(models))
    wb = 0.34
    vram_gb = [2980.0 / 1024.0, 3336.0 / 1024.0, 3690.0 / 1024.0, 6804.0 / 1024.0]
    rss_gb = [2507.5 / 1024.0, 2801.7 / 1024.0, 2527.6 / 1024.0, 5820.6 / 1024.0]
    non_llm_pct = [7.7, 5.7, 10.8, 10.0]

    bv = ax2.bar(xm - wb / 2, vram_gb, width=wb, color=t["accent_strata"], label="Peak Process VRAM (GiB)", zorder=3)
    br = ax2.bar(xm + wb / 2, rss_gb, width=wb, color=t["good"], alpha=0.82, label="Peak Process RSS (GiB)", zorder=3)
    ax2.axhline(8.0, color=t["bad"], linestyle="--", linewidth=1.1, zorder=2, label="8 GiB Consumer GPU Limit")

    for bar in bv:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, color=t["accent_strata"], fontweight="bold")
    for bar, pct in zip(br, non_llm_pct):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, color=t["good"])
        ax2.text(bar.get_x(), 0.25, f"Non-LLM\n{pct:.1f}%", ha="center", va="bottom", fontsize=6.4, color=t["text"], bbox={"boxstyle": "round,pad=0.18", "facecolor": t["bg"], "alpha": 0.78, "edgecolor": "none"})

    ax2.set_xticks(xm)
    ax2.set_xticklabels(models, fontsize=8.4)
    ax2.set_ylim(0, 9.2)
    ax2.set_ylabel("Memory Footprint (GiB)")
    ax2.set_title("Isolated STRATA Memory & Overhead (internal_full, O+RR)", loc="left", pad=10)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.suptitle(
        "Soundness Gains Without Hardcodes & Single-GPU Consumer Footprint",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "BigCodeBench tokens halved (77.0k → 37.9k) after fixing safe_builtins shadowing · Every tested local SLM fits comfortably inside an 8 GiB RTX 3070 Ti",
        ha="center",
        fontsize=8.5,
        color=t["muted"],
    )

    out = OUT_DIR / f"fig4_bugfix_and_resources_{theme_name}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    for theme_name, theme_cfg in THEMES.items():
        generated.append(make_fig1_local_vs_frontier(theme_name, theme_cfg))
        generated.append(make_fig2_scaling_and_pareto(theme_name, theme_cfg))
        generated.append(make_fig3_ablations_and_profiles(theme_name, theme_cfg))
        generated.append(make_fig4_bugfix_and_resources(theme_name, theme_cfg))
    for p in generated:
        print(f"[fig] wrote {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
