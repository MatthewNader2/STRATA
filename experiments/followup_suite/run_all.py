#!/usr/bin/env python3
"""
experiments/followup_suite/run_all.py

Runs the complete verdict-driven Follow-Up Suite (F1-F6):
  - F1: Contrastive Residual Metric Adapter vs. PCA Whitening vs. Raw (all 5 embedders)
  - F2: Platt-Calibrated `jina-reranker-v3.5` Conformal Prediction Sets
  - F3: Asymmetric Dual-Encoder Channel (`embeddinggemma-300m` + `embeddinggemma-2`)
  - F4/F5: Small-Model Choice-vs-Open-Body Scaling Law & Semantic-Span Rate-Distortion Pass@K
  - F6: Real Complete-Library Sub-Namespace Partitioning on `pandas` & `numpy`

Writes `results_followup_f1_f6.json`, `REPORT.md`, and 2x3 plot
`plots/followup_f1_to_f6_summary.png`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PLOTS_DIR = HERE / "plots"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from exp_f1_contrastive_residual_metric import run_f1
from exp_f2_platt_conformal_reranker import run_f2
from exp_f3_dual_encoder_channel import run_f3
from exp_f4_f5_llm_scaling_and_semantic_passk import run_f4_f5
from exp_f6_real_library_subnamespaces import run_f6


def _short(name: str) -> str:
    return (
        name.replace("Qwen2.5-Coder-", "Q2.5C-")
        .replace("-Instruct-GGUF", "")
        .replace("qwen2.5-coder-", "q2.5c-")
        .replace("qwen3.5-", "q3.5-")
        .replace("qwen3-", "q3-")
        .replace("-instruct", "")
        .replace("jina-embeddings-v5-text-", "jina-")
        .replace("embeddinggemma-", "embg-")
        .replace("Qwen3-Embedding-", "Q3E-")
        .replace("-GGUF", "")
    )


def main() -> int:
    os.environ.setdefault("STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE", "1")
    t0 = time.perf_counter()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[followup] Running F1 (Contrastive Residual Metric)...", flush=True)
    f1 = run_f1()
    print("[followup] Running F2 (Platt Conformal Reranker)...", flush=True)
    f2 = run_f2()
    print("[followup] Running F3 (Asymmetric Dual-Encoder Channel)...", flush=True)
    f3 = run_f3()
    print("[followup] Running F4/F5 (LLM Scaling & Semantic-Span Pass@K)...", flush=True)
    f45 = run_f4_f5()
    print("[followup] Running F6 (Real Library Sub-Namespaces)...", flush=True)
    f6 = run_f6()

    # 2x3 Publication Figure
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6))

    # F1: Raw vs PCA Whitening vs Contrastive Residual
    m1 = f1["models"]
    x1 = np.arange(len(m1))
    w = 0.26
    axes[0, 0].bar(x1 - w, [r["raw_top1"] for r in m1], w, label="Raw Top-1", color="#6c757d")
    axes[0, 0].bar(x1, [r["pca_whiten_top1"] for r in m1], w, label="PCA Whitening", color="#dc3545")
    axes[0, 0].bar(x1 + w, [r["contrastive_top1"] for r in m1], w, label="Contrastive Residual", color="#198754")
    axes[0, 0].set_xticks(x1)
    axes[0, 0].set_xticklabels([_short(r["model"]) for r in m1], rotation=18, ha="right", fontsize=8)
    axes[0, 0].set_ylim(0.0, 0.85)
    axes[0, 0].set_title("F1: Raw vs Whitening vs Contrastive Residual")
    axes[0, 0].set_ylabel("Held-Out Top-1")
    axes[0, 0].grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=7)

    # F2: Platt Calibration ECE, Brier & Conformal Set Size
    f2_cats = ["ECE", "Brier", "NLL", "SetSize\n(a=0.05)/10"]
    f2_raw = [f2["test_ece_raw"], f2["test_brier_raw"], f2["test_nll_raw"], f2["conformal_sets"]["alpha_0.05"]["raw"]["mean_set_size"] / 10.0]
    f2_cal = [f2["test_ece_platt"], f2["test_brier_platt"], f2["test_nll_platt"], f2["conformal_sets"]["alpha_0.05"]["platt"]["mean_set_size"] / 10.0]
    x2 = np.arange(len(f2_cats))
    axes[0, 1].bar(x2 - 0.18, f2_raw, 0.36, label="Raw jina-v3.5", color="#dc3545")
    axes[0, 1].bar(x2 + 0.18, f2_cal, 0.36, label="Platt Calibrated", color="#198754")
    axes[0, 1].set_xticks(x2); axes[0, 1].set_xticklabels(f2_cats, fontsize=8)
    axes[0, 1].set_title("F2: Platt Calibration (lower = better)")
    axes[0, 1].grid(axis="y", alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    # F3: Dual-Encoder Top-1 vs OOD JS
    f3_all = list(f3["blend_sweep"]) + [f3["asymmetric_dual_channel"]]
    axes[0, 2].scatter([r["ood_js_bits"] for r in f3["blend_sweep"]], [r["top1"] for r in f3["blend_sweep"]], s=80, color="#0d6efd", label="Symmetric Blend")
    for r in f3["blend_sweep"]:
        axes[0, 2].annotate(r["config"].replace("blend_", ""), (r["ood_js_bits"], r["top1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ar = f3["asymmetric_dual_channel"]
    axes[0, 2].scatter([ar["ood_js_bits"]], [ar["top1"]], marker="*", s=260, color="#198754", edgecolor="black", label="Asymmetric Dual+BM25")
    axes[0, 2].set_title("F3: Dual-Encoder Pareto (Top-1 vs OOD JS)")
    axes[0, 2].set_xlabel("OOD JS Divergence (bits)")
    axes[0, 2].set_ylabel("Held-Out Top-1")
    axes[0, 2].grid(alpha=0.3)
    axes[0, 2].legend(fontsize=8)

    # F4: Choice Top-1 vs API Pass@8 (R2) vs Open-Body Pass@8
    m4 = [m for m in f45["models"] if m.get("status") == "ok"]
    if m4:
        x4 = np.arange(len(m4))
        axes[1, 0].bar(x4 - w, [m["choice_top1"] for m in m4], w, label="Choice Top-1", color="#0d6efd")
        axes[1, 0].bar(x4, [m["rate_distortion_api"]["r2"]["api_pass_at_k"]["8"] for m in m4], w, label="API-Span Pass@8 (R2)", color="#198754")
        axes[1, 0].bar(x4 + w, [m["open_expr_pass_at_k"]["8"] for m in m4], w, label="Open-Body Pass@8", color="#fd7e14")
        axes[1, 0].set_xticks(x4); axes[1, 0].set_xticklabels([_short(m["model"]) for m in m4], rotation=15, ha="right", fontsize=8)
        axes[1, 0].set_ylim(0.0, 1.08)
        axes[1, 0].set_title("F4: Choice vs API-Span vs Open-Body")
        axes[1, 0].grid(axis="y", alpha=0.3)
        axes[1, 0].legend(fontsize=7)

        # F5: Rate-Distortion Curve (API-Span Pass@8 vs Context Tokens)
        for m, col in zip(m4, ["#6f42c1", "#fd7e14", "#0d6efd", "#198754"]):
            xs = [m["rate_distortion_api"][k]["mean_prompt_tokens"] for k in ("r0", "r1", "r2")]
            ys = [m["rate_distortion_api"][k]["api_pass_at_k"]["8"] for k in ("r0", "r1", "r2")]
            axes[1, 1].plot(xs, ys, "o-", color=col, linewidth=2, label=_short(m["model"]))
        axes[1, 1].set_title("F5: Rate-Distortion (API Pass@8 vs Tokens)")
        axes[1, 1].set_xlabel("Prompt Context Rate (tokens)")
        axes[1, 1].set_ylabel("API-Span Pass@8")
        axes[1, 1].set_ylim(0.0, 1.05)
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].legend(fontsize=8)

    # F6: Real Library Sub-Namespaces (pandas & numpy)
    libs = ["pandas", "numpy"]
    x6 = np.arange(len(libs))
    axes[1, 2].bar(x6 - w, [f6["libraries"][l]["flat_top1"] for l in libs], w, label="Flat Library", color="#dc3545")
    axes[1, 2].bar(x6, [f6["libraries"][l]["top2_routed_top1"] for l in libs], w, label="Top-2 Routed Tree", color="#0d6efd")
    axes[1, 2].bar(x6 + w, [f6["libraries"][l]["oracle_subns_top1"] for l in libs], w, label="Oracle Sub-NS", color="#198754")
    axes[1, 2].set_xticks(x6); axes[1, 2].set_xticklabels([f"{l}\n(N={f6['libraries'][l]['N']})" for l in libs])
    axes[1, 2].set_ylim(0.0, 1.05)
    axes[1, 2].set_title("F6: Real Library Sub-Namespace Routing")
    axes[1, 2].set_ylabel("Hard-Query Top-1")
    axes[1, 2].grid(axis="y", alpha=0.3)
    axes[1, 2].legend(fontsize=8)

    fig.tight_layout()
    plot_path = PLOTS_DIR / "followup_f1_to_f6_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {"elapsed_s": elapsed, "F1": f1, "F2": f2, "F3": f3, "F4_F5": f45, "F6": f6, "plot_path": str(plot_path)}
    (HERE / "results_followup_f1_f6.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write clean REPORT.md
    md = [
        "# Follow-Up Experiments Suite (`F1`–`F6`) Report",
        "",
        f"- Total Runtime: `{elapsed}s` | Plot: `plots/followup_f1_to_f6_summary.png`",
        "",
        "## `F1` — Contrastive Residual Metric vs. Doc-Only PCA Whitening (Held-Out 150 Queries)",
        "| Embedder | Raw Top-1 | PCA Whiten Top-1 | **Contrastive Top-1** | $\\alpha^*$ | Raw→Contrastive MRR | Raw→Contrastive MI | $V_{\\text{sem}}$ (Raw→Contr) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in f1["models"]:
        md.append(
            f"| `{r['model']}` | `{r['raw_top1']:.3f}` | `{r['pca_whiten_top1']:.3f}` | **`{r['contrastive_top1']:.3f}`** (`{r['delta_top1_vs_raw']:+.3f}`) | "
            f"`{r['contrastive_alpha']:.2f}` | `{r['raw_mrr']:.3f}→{r['contrastive_mrr']:.3f}` | "
            f"`{r['raw_mi_bits']:.2f}→{r['contrastive_mi_bits']:.2f}` | `{r['raw_V_sem']:.1f}→{r['contrastive_V_sem']:.1f}` |"
        )
    c05 = f2["conformal_sets"]["alpha_0.05"]
    c10 = f2["conformal_sets"]["alpha_0.10"]
    md.extend([
        "",
        "## `F2` — Platt-Calibrated `jina-reranker-v3.5` Conformal Bands (`60` cal / `60` test)",
        f"- Scale `{f2['platt_scale']}`, bias `{f2['platt_bias']}`, Top-1 invariant: `{f2['top1_raw']:.3f}` → `{f2['top1_platt']:.3f}`",
        f"- Held-Out **ECE:** `{f2['test_ece_raw']:.4f}` → **`{f2['test_ece_platt']:.4f}`** (**`-{f2['ece_reduction_pct']:.1f}%`**)",
        f"- Held-Out **Brier:** `{f2['test_brier_raw']:.4f}` → **`{f2['test_brier_platt']:.4f}`** | **NLL:** `{f2['test_nll_raw']:.4f}` → **`{f2['test_nll_platt']:.4f}`**",
        f"- Conformal Set Size (`alpha=0.05`): raw `{c05['raw']['mean_set_size']:.2f}` (cov `{c05['raw']['coverage']:.3f}`) → Platt **`{c05['platt']['mean_set_size']:.2f}`** (cov `{c05['platt']['coverage']:.3f}`)",
        f"- Conformal Set Size (`alpha=0.10`): raw `{c10['raw']['mean_set_size']:.2f}` (cov `{c10['raw']['coverage']:.3f}`) → Platt **`{c10['platt']['mean_set_size']:.2f}`** (cov `{c10['platt']['coverage']:.3f}`)",
        "",
        "## `F3` — Asymmetric Dual-Encoder Channel (`embeddinggemma-300m` + `embeddinggemma-2`)",
        "| Config | Top-1 | Top-5 | MRR | MI (bits) | OOD AUROC | OOD JS (bits) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in list(f3["blend_sweep"]) + [f3["asymmetric_dual_channel"]]:
        md.append(
            f"| `{r['config']}` | `{r['top1']:.3f}` | `{r['top5']:.3f}` | `{r['mrr']:.3f}` | `{r['mi_bits']:.2f}` | `{r['ood_auroc']:.3f}` | `{r['ood_js_bits']:.3f}` |"
        )
    md.extend([
        "",
        "## `F4` & `F5` — LLM Scaling Law & Semantic-Span Rate–Distortion `Pass@K`",
        "| Model | Choice Top-1 | API Surp `R0→R1→R2` (bits) | API `Pass@1` (`R0→R2`) | API `Pass@8` (`R0→R2`) | Open-Body Surp (bits) | Open `Pass@8` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in f45["models"]:
        if m.get("status") != "ok":
            md.append(f"| `{m['model']}` | SKIP | `{m.get('error', '')[:40]}` | — | — | — | — |")
        else:
            rd = m["rate_distortion_api"]
            md.append(
                f"| `{m['model']}` | `{m['choice_top1']:.2f}` | "
                f"`{rd['r0']['mean_api_surprisal_bits']:.1f}→{rd['r1']['mean_api_surprisal_bits']:.1f}→{rd['r2']['mean_api_surprisal_bits']:.1f}` | "
                f"`{rd['r0']['api_pass_at_k']['1']:.3f}→{rd['r2']['api_pass_at_k']['1']:.3f}` | "
                f"`{rd['r0']['api_pass_at_k']['8']:.3f}→{rd['r2']['api_pass_at_k']['8']:.3f}` | "
                f"`{m['open_expr_surprisal_bits']:.1f}` | `{m['open_expr_pass_at_k']['8']:.3f}` |"
            )
    md.extend([
        "",
        "## `F6` — Real Library Sub-Namespace Partitioning (`pandas` & `numpy`, `embeddinggemma-300m`)",
        "| Library | $N$ | Slices | Flat $\\rho$ → Mean Slice $\\rho$ | Flat Top-1 | Top-2 Routed Top-1 (Recall) | Oracle Sub-NS Top-1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for lib_k, lv in f6["libraries"].items():
        md.append(
            f"| `{lib_k}` | `{lv['N']}` | `{lv['n_sub_namespaces']}` | `{lv['flat_crowding_rho']:.1f} → {lv['mean_slice_crowding_rho']:.1f}` (**`{lv['crowding_reduction_x']:.2f}×`**) | "
            f"`{lv['flat_top1']:.3f}` | **`{lv['top2_routed_top1']:.3f}`** (`{lv['top2_routed_recall']:.3f}`) | `{lv['oracle_subns_top1']:.3f}` |"
        )
    (HERE / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[followup] COMPLETE in {elapsed}s -> {HERE / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
