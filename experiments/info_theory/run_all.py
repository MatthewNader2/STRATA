#!/usr/bin/env python3
"""
experiments/info_theory/run_all.py

Runs the complete Phase M7 Information-Theory & Model-Ceiling Suite sequentially:
  - Exp 1: All local embedders — V_sem, crowding rho, InfoNCE MI, Fano ceiling, Riemannian gain
  - Exp 2: Reranker & decision models — Delta MI, rescues/regressions, OOD JS, Brier/ECE
  - Exp 3: All 6 local LLMs (0.5B -> 7B) — GBNF entropy cut, Pure vs STRATA surprisal, Pass@K ceilings
  - Exp 4: STRATA layer DPI bit-loss ledger, clarification EIG, MDL compression gain

Saves `REPORT.md`, `results_info_theory.json`, and 2x2 plot `plots/info_theory_model_ceilings.png`.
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

from exp1_embedders_fano_capacity import run_exp1
from exp2_reranker_and_decision_models import run_exp2
from exp3_llms_capacity_gbnf_and_passk import run_exp3
from exp4_strata_dpi_and_clarification import run_exp4


def _short(name: str) -> str:
    return (
        name.replace("Qwen2.5-Coder-", "Q2.5C-")
        .replace("-Instruct-GGUF", "")
        .replace("qwen2.5-coder-", "q2.5c-")
        .replace("qwen2.5-", "q2.5-")
        .replace("qwen3.5-", "q3.5-")
        .replace("qwen3-", "q3-")
        .replace("-instruct", "")
        .replace("jina-embeddings-v5-text-", "jina-v5-")
        .replace("embeddinggemma-", "embgemma-")
        .replace("Qwen3-Embedding-", "Q3-Emb-")
        .replace("-GGUF", "")
    )


def main() -> int:
    os.environ.setdefault("STRATA_ALLOW_LOCAL_CUSTOM_MODEL_CODE", "1")
    t0 = time.perf_counter()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    e1 = run_exp1()
    e2 = run_exp2(best_embedder=e1.get("best_embedder"))
    e3 = run_exp3()
    e4 = run_exp4()

    # 2x2 Publication Plot
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))

    # Panel 1: Embedders — Raw vs Riemannian Top-1 vs Fano Ceiling
    emb_ok = [m for m in e1["models"] if m.get("status") == "ok"]
    if emb_ok:
        x = np.arange(len(emb_ok))
        w = 0.26
        axes[0, 0].bar(x - w, [m["raw_top1"] for m in emb_ok], w, label="Raw Top-1", color="#0d6efd")
        axes[0, 0].bar(x, [m["warped_top1"] for m in emb_ok], w, label="Riemannian Top-1", color="#198754")
        axes[0, 0].bar(x + w, [m["raw_fano_ceiling"] for m in emb_ok], w, label="Fano Ceiling", color="#adb5bd")
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels([_short(m["model"]) for m in emb_ok], rotation=18, ha="right", fontsize=8)
        axes[0, 0].set_ylim(0.0, 1.05)
        axes[0, 0].set_title("Embedders: Top-1 (Raw vs Riemannian) vs Fano Ceiling")
        axes[0, 0].set_ylabel("Accuracy / Upper Bound")
        axes[0, 0].grid(axis="y", alpha=0.3)
        axes[0, 0].legend(fontsize=8)

    # Panel 2: Reranker & Decision Models — Top-1 vs Dense Top-8
    rr_ok = [m for m in e2["models"] if m.get("status") == "ok"]
    d_base = e2["dense_top8_baseline"]["top1"]
    if rr_ok:
        labels = ["Dense Top-8"] + [_short(m["model"]) for m in rr_ok]
        vals = [d_base] + [m["top1"] for m in rr_ok]
        cols = ["#6c757d"] + ["#198754" if m["net_top1_gain"] >= 0 else "#dc3545" for m in rr_ok]
        axes[0, 1].bar(labels, vals, color=cols, alpha=0.88)
        for i, v in enumerate(vals):
            axes[0, 1].text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
        axes[0, 1].set_ylim(0.0, 1.08)
        axes[0, 1].set_title("Reranker & Decision Models (Top-8 Pool)")
        axes[0, 1].set_ylabel("Top-1 Accuracy")
        axes[0, 1].grid(axis="y", alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, "No reranker/decision models loaded", ha="center", va="center")

    # Panel 3: LLMs — Pure vs STRATA-Guided Surprisal (bits)
    llm_ok = [m for m in e3["models"] if m.get("status") == "ok"]
    if llm_ok:
        x = np.arange(len(llm_ok))
        w = 0.34
        axes[1, 0].bar(x - w / 2, [m["mean_surprisal_pure_bits"] for m in llm_ok], w, label="Pure Prompt", color="#dc3545")
        axes[1, 0].bar(x + w / 2, [m["mean_surprisal_strata_bits"] for m in llm_ok], w, label="STRATA-Guided", color="#198754")
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels([_short(m["model"]) for m in llm_ok], rotation=18, ha="right", fontsize=8)
        axes[1, 0].set_title("LLMs: Ground-Truth Code Surprisal (bits, lower = better)")
        axes[1, 0].set_ylabel("Mean Surprisal -log2 p(y* | x) [bits]")
        axes[1, 0].grid(axis="y", alpha=0.3)
        axes[1, 0].legend(fontsize=8)

        # Panel 4: Pass@K Ceilings (K=1 vs K=8, Pure vs STRATA-Guided)
        axes[1, 1].plot(x, [m["pass_at_k_pure"]["1"] for m in llm_ok], "x--", color="#dc3545", label="Pure Pass@1")
        axes[1, 1].plot(x, [m["pass_at_k_pure"]["8"] for m in llm_ok], "s--", color="#fd7e14", label="Pure Pass@8")
        axes[1, 1].plot(x, [m["pass_at_k_strata"]["1"] for m in llm_ok], "o-", color="#0d6efd", linewidth=2, label="STRATA Pass@1")
        axes[1, 1].plot(x, [m["pass_at_k_strata"]["8"] for m in llm_ok], "^-", color="#198754", linewidth=2, label="STRATA Pass@8")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels([_short(m["model"]) for m in llm_ok], rotation=18, ha="right", fontsize=8)
        axes[1, 1].set_ylim(0.0, 1.05)
        axes[1, 1].set_title("Theoretical Pass@K Ceiling (Pure vs STRATA-Guided)")
        axes[1, 1].set_ylabel("Exact Pass@K Ceiling")
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    plot_path = PLOTS_DIR / "info_theory_model_ceilings.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_s": elapsed,
        "exp1_embedders": e1,
        "exp2_rerank_decision": e2,
        "exp3_llms": e3,
        "exp4_dpi_mdl": e4,
        "plot_path": str(plot_path),
    }
    (HERE / "results_info_theory.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write clean REPORT.md
    md = [
        "# Phase M7 — Information-Theory & Local-Model Theoretical Ceiling Suite",
        "",
        f"- Total Runtime: `{elapsed}s` | Universe: `{e1['universe_size']}` morphisms (`H(U) = {e1['universe_entropy_bits']:.2f} bits`)",
        f"- Best Embedder by InfoNCE MI: **`{e1['best_embedder']}`**",
        "",
        "## Experiment 1 — All Local Embedders: Capacity, Fano Ceiling & Riemannian Gain",
        "| Embedder | Dim | $V_{\\text{sem}}$ (Raw→Riem) | $\\rho$ (Raw→Riem) | MI (bits) | Top-1 (Raw→Riem) | Fano Ceiling | Gap | OOD JS (bits) | $V^*$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in e1["models"]:
        if m.get("status") != "ok":
            md.append(f"| `{m['model']}` | — | SKIP: `{m.get('error', '')[:60]}` | — | — | — | — | — | — | — |")
        else:
            md.append(
                f"| `{m['model']}` | `{m['dim']}` | `{m['raw_V_sem']:.1f}→{m['warped_V_sem']:.1f}` | "
                f"`{m['raw_crowding_rho']:.1f}→{m['warped_crowding_rho']:.1f}` | `{m['raw_infonce_mi_bits']:.2f}` | "
                f"`{m['raw_top1']:.3f}→{m['warped_top1']:.3f}` | `{m['raw_fano_ceiling']:.3f}` | `{m['gap_to_fano']:+.3f}` | "
                f"`{m['ood_js_bits']:.3f}` | `{m['V_star_alpha04']:.2f}` |"
            )

    db = e2["dense_top8_baseline"]
    md.extend([
        "",
        f"## Experiment 2 — Reranker & Decision Models (80-Query Top-8 Pool from `{e2['base_embedder']}`)",
        f"- Dense Top-8 Baseline: Top-1 `{db['top1']:.3f}`, MRR `{db['mrr']:.3f}`, InfoNCE MI `{db['infonce_mi_bits']:.2f} bits`, OOD JS `{db['ood_js_bits']:.3f} bits`",
        "",
        "| Model | Kind | Top-1 | MRR | MI (bits) | $\\Delta I$ vs Dense | Rescues/Reg | OOD JS | Brier | ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in e2["models"]:
        if m.get("status") != "ok":
            md.append(f"| `{m['model']}` | `{m['kind']}` | SKIP: `{m.get('error', '')[:60]}` | — | — | — | — | — | — | — |")
        else:
            md.append(
                f"| `{m['model']}` | `{m['kind']}` | `{m['top1']:.3f}` | `{m['mrr']:.3f}` | "
                f"`{m['infonce_mi_bits']:.2f}` | `{m['delta_mi_bits_vs_dense']:+.2f}` | "
                f"`+{m['rescues_over_dense']}/-{m['regressions_vs_dense']}` | `{m['ood_js_bits']:.3f}` | "
                f"`{m['brier']:.3f}` | `{m['ece']:.3f}` |"
            )

    md.extend([
        "",
        f"## Experiment 3 — All 6 Local LLMs (`0.5B -> 7B`): GBNF Entropy Cut, Surprisal & Pass@K Ceilings (`{e3['n_tasks']}` tasks)",
        "| Model | Choice Top-1 | $H_{\\text{free}}→H_{\\text{choice}}$ (bits) | GBNF Cut | Surprisal Pure→STRATA (bits) | Bit Gain | Pass@1 (P→S) | Pass@8 (P→S) | Pass@16 (P→S) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in e3["models"]:
        if m.get("status") != "ok":
            md.append(f"| `{m['model']}` | SKIP: `{m.get('error', '')[:60]}` | — | — | — | — | — | — | — |")
        else:
            md.append(
                f"| `{m['model']}` | `{m['choice_top1']:.2f}` | "
                f"`{m['mean_free_entropy_bits']:.2f}→{m['mean_choice_entropy_bits']:.2f}` | "
                f"`{m['gbnf_reduction_ratio']*100:.0f}%` | "
                f"`{m['mean_surprisal_pure_bits']:.1f}→{m['mean_surprisal_strata_bits']:.1f}` | "
                f"`{m['strata_context_bit_gain']:+.1f}` | "
                f"`{m['pass_at_k_pure']['1']:.3f}→{m['pass_at_k_strata']['1']:.3f}` | "
                f"`{m['pass_at_k_pure']['8']:.3f}→{m['pass_at_k_strata']['8']:.3f}` | "
                f"`{m['pass_at_k_pure']['16']:.3f}→{m['pass_at_k_strata']['16']:.3f}` |"
            )

    dl = e4["dpi_ledger"]
    md.extend([
        "",
        "## Experiment 4 — STRATA Layer DPI Bit-Loss Ledger, Clarification EIG & MDL Gain",
        f"- **Stage bits:** `{list(zip(dl['stage_names'], dl['stage_bits']))}`",
        f"- **Worst Bottleneck:** **`{dl['worst_bottleneck']}`** (DPI monotone: `{dl['dpi_monotone']}`)",
        f"- **Mean Best-Slot Active Clarification EIG:** `{e4['clarification_eig']['mean_best_slot_eig_bits']:.3f} bits/question`",
        f"- **MDL Factoring Compression:** `1,401 -> 70` schemes = **`{e4['mdl_compression']['current_1401_to_70_schemes']['compression_ratio']:.2f}x`**; `30,000 -> 350` schemes = **`{e4['mdl_compression']['projected_30k_to_350_schemes']['compression_ratio']:.2f}x`**",
        "",
        f"Plot saved to `{plot_path}`.",
    ])
    (HERE / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[info_theory] COMPLETE in {elapsed}s -> {HERE / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
