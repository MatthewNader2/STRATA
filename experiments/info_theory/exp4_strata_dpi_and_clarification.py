#!/usr/bin/env python3
"""
experiments/info_theory/exp4_strata_dpi_and_clarification.py

Phase M7 — Experiment 4 (CPU): Aggregates real empirical measurements from Exp 1–3
into STRATA's system-level Information-Theoretic Audit:
  1. Layer-by-Layer Data-Processing Inequality (DPI) bit-loss ledger
  2. Active Clarification Expected Information Gain (EIG) across ambiguous universe pairs
  3. MDL Algebraic Factoring compression gain (current 1,401 vs. projected 30,000)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optimization.info_theory import (
    compute_clarification_eig,
    compute_layer_dpi_ledger,
    compute_mdl_compression_gain,
)
from universe_db import load_compiled_universe

OUT_DIR = Path(__file__).resolve().parent


def run_exp4() -> Dict[str, Any]:
    exp1 = json.loads((OUT_DIR / "results_exp1_embedders.json").read_text(encoding="utf-8")) if (OUT_DIR / "results_exp1_embedders.json").exists() else {}
    exp2 = json.loads((OUT_DIR / "results_exp2_rerank_decision.json").read_text(encoding="utf-8")) if (OUT_DIR / "results_exp2_rerank_decision.json").exists() else {}
    exp3 = json.loads((OUT_DIR / "results_exp3_llms.json").read_text(encoding="utf-8")) if (OUT_DIR / "results_exp3_llms.json").exists() else {}

    h_u = float(exp1.get("universe_entropy_bits", math.log2(1401.0)))
    best_emb_nm = exp1.get("best_embedder", "")
    emb_ok = [m for m in (exp1.get("models") or []) if m.get("status") == "ok"]
    best_emb = next((m for m in emb_ok if m["model"] == best_emb_nm), emb_ok[0] if emb_ok else None)
    raw_mi = float(best_emb["raw_infonce_mi_bits"]) if best_emb else 0.0
    warped_mi = float(best_emb["warped_infonce_mi_bits"]) if best_emb else raw_mi

    # Rerank delta MI (relative to pool of 8 = 3 bits)
    rr_ok = [m for m in (exp2.get("models") or []) if m.get("status") == "ok"]
    best_rr = max(rr_ok, key=lambda x: x["delta_mi_bits_vs_dense"]) if rr_ok else None
    delta_rr = float(best_rr["delta_mi_bits_vs_dense"]) if best_rr else 0.0
    after_rr_mi = max(0.0, min(h_u, max(raw_mi, warped_mi) + delta_rr))

    # Best LLM constrained choice accuracy projected into bits over universe
    llm_ok = [m for m in (exp3.get("models") or []) if m.get("status") == "ok"]
    best_llm = max(llm_ok, key=lambda x: x["choice_top1"]) if llm_ok else None
    ch_retain_ratio = float(best_llm["choice_infonce_mi_bits"]) / 3.0 if best_llm else 0.0
    after_llm_mi = max(0.0, min(after_rr_mi, after_rr_mi * min(1.0, ch_retain_ratio)))

    dpi = compute_layer_dpi_ledger(
        ["Universe_H(U)", "L1_Dense_Raw", "L1_Riemannian+Rerank", "L1.5_LLM_Choice"],
        [h_u, raw_mi, after_rr_mi, after_llm_mi],
        universe_entropy_bits=h_u,
    )

    # Active Clarification EIG across real same-module ambiguous morphism pairs
    compiled = load_compiled_universe(ROOT / "modules" / "universe.db")
    by_mod: Dict[str, list] = {}
    for m in compiled.morphisms:
        by_mod.setdefault(str(m.module_name).lower(), []).append(m)
    eigs = []
    for mod, mlist in sorted(by_mod.items()):
        if len(mlist) < 2:
            continue
        m1, m2 = mlist[0], mlist[1]
        d1 = {k: str(getattr(v, "carrier", "any")) for k, v in (getattr(m1, "domain", None) or {}).items()}
        d2 = {k: str(getattr(v, "carrier", "any")) for k, v in (getattr(m2, "domain", None) or {}).items()}
        d1["__morphism_id__"] = m1.morphism_id
        d2["__morphism_id__"] = m2.morphism_id
        r_eig = compute_clarification_eig([0.5, 0.5], [d1, d2])
        if r_eig.best_slot:
            eigs.append(r_eig.best_eig_bits)

    # MDL Algebraic Factoring compression gain (current vs 30k complete universe)
    mdl_cur = compute_mdl_compression_gain(1401, 70, mean_slots_flat=3.32, mean_slots_factored=3.32)
    mdl_30k = compute_mdl_compression_gain(30000, 350, mean_slots_flat=3.5, mean_slots_factored=3.5)

    payload = {
        "dpi_ledger": {
            "stage_names": list(dpi.stage_names),
            "stage_bits": [round(b, 4) for b in dpi.stage_bits],
            "bit_loss_by_transition": [[k, round(v, 4)] for k, v in dpi.bit_loss_by_transition],
            "worst_bottleneck": dpi.worst_bottleneck,
            "dpi_monotone": bool(dpi.dpi_monotone),
        },
        "clarification_eig": {
            "n_modules_sampled": len(eigs),
            "mean_best_slot_eig_bits": round(sum(eigs) / max(1, len(eigs)), 4),
        },
        "mdl_compression": {
            "current_1401_to_70_schemes": {
                "flat_bits": round(mdl_cur.flat_description_bits, 1),
                "factored_bits": round(mdl_cur.factored_description_bits, 1),
                "compression_ratio": round(mdl_cur.compression_ratio, 2),
            },
            "projected_30k_to_350_schemes": {
                "flat_bits": round(mdl_30k.flat_description_bits, 1),
                "factored_bits": round(mdl_30k.factored_description_bits, 1),
                "compression_ratio": round(mdl_30k.compression_ratio, 2),
            },
        },
    }
    (OUT_DIR / "results_exp4_dpi_mdl.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_exp4(), indent=2))
