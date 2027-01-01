"""Evaluation and ablation suite for STRATA BipartiteAStarGNN."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.dataset import HELD_OUT, perturb_prompt_text, resolve_held_out
from experiments.gnn.features import FeatureEncoder, build_feature_encoder
from experiments.gnn.graph_builder import BipartiteGraph, load_lattice, build_bipartite
from experiments.gnn.model import (
    BipartiteAStarGNN,
    GraphTensors,
    advance_clause_idx,
    build_graph_tensors,
    compute_clause_thresholds,
    encode_prompt_clauses,
    resolve_device,
)
from experiments.gnn.search import (
    cosine_beam_search,
    gnn_beam_search,
    greedy_cosine_rollout,
    random_beam_search,
)
from experiments.gnn.train import PreparedTraj, _run_trajectory_batch, load_jsonl, prepare_trajectories


def _load_checkpoint(ckpt_path: str, dev: torch.device) -> Tuple[BipartiteAStarGNN, dict]:
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = payload["config"]
    model = BipartiteAStarGNN(
        feat_dim=cfg["feat_dim"],
        d_model=cfg["d_model"],
        n_enc_layers=cfg["n_enc_layers"],
        n_prop_hops=cfg["n_prop_hops"],
        top_k=cfg["top_k"],
        use_poset=bool(cfg.get("use_poset", True)),
    ).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, cfg


def _is_plan_valid(rec: dict, pred_path: List[str], bip: BipartiteGraph) -> bool:
    """Checks valid fn_adj transitions, endpoint match, and ordered required visits."""
    if not pred_path or pred_path[0] != rec["start"] or pred_path[-1] != rec["end"]:
        return False
    for u, v in zip(pred_path[:-1], pred_path[1:]):
        if v not in bip.fn_adj.get(u, ()):
            return False
    pos = -1
    for req in rec["required"]:
        try:
            idx = pred_path.index(req, pos + 1)
        except ValueError:
            return False
        pos = idx
    return True


def _eval_cosine_teacher_forced(
    records: Sequence[dict],
    bip: BipartiteGraph,
    encoder: Optional[FeatureEncoder] = None,
) -> float:
    correct = 0
    total = 0
    for rec in records:
        c_vecs = encode_prompt_clauses(
            rec.get("prompt_text", ""), feat_dim=bip.fn_features.shape[1], encoder=encoder
        ).numpy()
        clause_thresholds = compute_clause_thresholds(bip.fn_features, c_vecs)
        n_clauses = len(c_vecs)
        end_vec = bip.fn_features[bip.fn_to_idx[rec["end"]]]
        c_idx = 0
        for st in rec["steps"]:
            total += 1
            focus = c_vecs[c_idx] if c_idx < n_clauses else end_vec
            best_u = max(
                st["candidates"],
                key=lambda u: float(np.dot(bip.fn_features[bip.fn_to_idx[u]], focus))
                + (0.5 if (u == rec["end"] and c_idx >= n_clauses) else 0.0),
            )
            if best_u in st["optimal_next"]:
                correct += 1
            tgt_vec = bip.fn_features[bip.fn_to_idx[st["target"]]]
            c_idx = advance_clause_idx(
                c_idx,
                tgt_vec,
                c_vecs,
                clause_thresholds=clause_thresholds,
            )
    return (correct / total) if total else 0.0


@torch.no_grad()
def _eval_model_teacher_forced(
    model: BipartiteAStarGNN,
    gt: GraphTensors,
    trajs: Sequence[PreparedTraj],
    top_k_override: Optional[int] = -1,
    batch_size: int = 40,
) -> Tuple[float, float]:
    """Evaluates teacher-forced step accuracy and distance MAE (supports top_k_override)."""
    model.eval()
    orig_top_k = model.top_k
    if top_k_override != -1:
        model.top_k = top_k_override
    try:
        h_fn, h_ts = model.encode_graph(gt)
        total_corr = 0
        total_steps = 0
        total_mae = 0.0
        for i in range(0, len(trajs), batch_size):
            batch = trajs[i : i + batch_size]
            _, _, loss_dist, corr, n_st = _run_trajectory_batch(model, gt, batch, h_fn=h_fn, h_ts=h_ts)
            total_corr += corr
            total_steps += n_st
            total_mae += float(loss_dist.item()) * n_st
        return (total_corr / total_steps) if total_steps else 0.0, (total_mae / total_steps) if total_steps else 0.0
    finally:
        model.top_k = orig_top_k


def _eval_random_teacher_forced(records: Sequence[dict]) -> float:
    hits = 0.0
    total = 0
    for rec in records:
        for st in rec.get("steps", ()):
            cands = st.get("candidates") or ()
            if not cands:
                continue
            total += 1
            hits += float(len(st.get("optimal_next") or ())) / float(len(cands))
    return (hits / total) if total else 0.0


def evaluate_split(
    split_name: str,
    records: Sequence[dict],
    bip: BipartiteGraph,
    gt: GraphTensors,
    full_model: BipartiteAStarGNN,
    no_gnn_model: Optional[BipartiteAStarGNN],
    no_poset_model: Optional[BipartiteAStarGNN] = None,
    encoder: Optional[FeatureEncoder] = None,
) -> Dict[str, dict]:
    """Evaluates all methods on both Overall and multi_hop_bridge slices."""
    bridge_mask = [len(r["path"]) - 2 > len(r["required"]) for r in records]
    bridge_recs = [r for r, m in zip(records, bridge_mask) if m]

    eff_dim = int(full_model.feat_dim)
    all_trajs = prepare_trajectories(records, bip, gt, feat_dim=eff_dim, encoder=encoder)
    bridge_trajs = prepare_trajectories(bridge_recs, bip, gt, feat_dim=eff_dim, encoder=encoder)

    methods: List[Tuple[str, str, int, float, Optional[int]]] = [
        ("greedy_cosine", "cosine", 1, 0.0, -1),
        ("random_beam (B=6)", "random_beam", 6, 0.0, -1),
        ("cosine_beam (B=6)", "cosine_beam", 6, 0.0, -1),
        ("ablation_no_gnn (B=6)", "no_gnn", 6, 0.25, -1),
        ("ablation_no_poset (B=6)", "no_poset", 6, 0.25, -1),
        ("bipartite_gnn_greedy (B=1)", "full", 1, 0.25, -1),
        ("bipartite_gnn_no_h (B=6, a=0)", "full", 6, 0.0, -1),
        ("bipartite_gnn_no_topk (B=6)", "full", 6, 0.25, None),
        ("bipartite_gnn_full (B=6)", "full", 6, 0.25, -1),
    ]

    out: Dict[str, dict] = {}
    h_full = full_model.encode_graph(gt)
    h_nognn = no_gnn_model.encode_graph(gt) if no_gnn_model is not None else None
    h_noposet = no_poset_model.encode_graph(gt) if no_poset_model is not None else None

    for name, kind, beam_w, alpha_h, tk_ovr in methods:
        if kind == "no_gnn" and no_gnn_model is None:
            continue
        if kind == "no_poset" and no_poset_model is None:
            continue

        if kind in ("cosine", "cosine_beam"):
            tf_acc_all = _eval_cosine_teacher_forced(records, bip, encoder=encoder)
            tf_acc_br = _eval_cosine_teacher_forced(bridge_recs, bip, encoder=encoder)
            mae_all, mae_br = None, None
        elif kind == "random_beam":
            tf_acc_all = _eval_random_teacher_forced(records)
            tf_acc_br = _eval_random_teacher_forced(bridge_recs)
            mae_all, mae_br = None, None
        else:
            mdl = (
                no_gnn_model
                if kind == "no_gnn"
                else (no_poset_model if kind == "no_poset" else full_model)
            )
            tf_acc_all, mae_all = _eval_model_teacher_forced(mdl, gt, all_trajs, top_k_override=tk_ovr)
            tf_acc_br, mae_br = _eval_model_teacher_forced(mdl, gt, bridge_trajs, top_k_override=tk_ovr)

        # Run rollouts on all records and aggregate both Overall & multi_hop_bridge
        succ_flags: List[bool] = []
        exact_flags: List[bool] = []
        exp_counts: List[int] = []
        t0 = time.perf_counter()

        for rec_idx, rec in enumerate(records):
            if kind == "cosine":
                pred_path, exp = greedy_cosine_rollout(
                    bip, rec["start"], rec["end"], rec.get("prompt_text", ""), encoder=encoder
                )
            elif kind == "random_beam":
                pred_path, exp = random_beam_search(
                    bip,
                    rec["start"],
                    rec["end"],
                    rec.get("prompt_text", ""),
                    beam_width=beam_w,
                    seed=rec_idx,
                    encoder=encoder,
                )
            elif kind == "cosine_beam":
                pred_path, exp = cosine_beam_search(
                    bip,
                    rec["start"],
                    rec["end"],
                    rec.get("prompt_text", ""),
                    beam_width=beam_w,
                    encoder=encoder,
                )
            else:
                mdl = (
                    no_gnn_model
                    if kind == "no_gnn"
                    else (no_poset_model if kind == "no_poset" else full_model)
                )
                hc = (
                    h_nognn
                    if kind == "no_gnn"
                    else (h_noposet if kind == "no_poset" else h_full)
                )
                pred_path, exp = gnn_beam_search(
                    mdl,
                    gt,
                    bip,
                    rec["start"],
                    rec["end"],
                    rec.get("prompt_text", ""),
                    beam_width=beam_w,
                    alpha_h=alpha_h,
                    h_cache=hc,
                    top_k_override=tk_ovr,
                    encoder=encoder,
                )
            ok = _is_plan_valid(rec, pred_path, bip)
            succ_flags.append(ok)
            exact_flags.append(ok and len(pred_path) == len(rec["path"]))
            exp_counts.append(exp)

        ms_per_q = 1000.0 * (time.perf_counter() - t0) / max(len(records), 1)
        br_indices = [i for i, m in enumerate(bridge_mask) if m]
        n_br = len(br_indices)

        out[name] = {
            "overall": {
                "n": len(records),
                "step_opt_acc": tf_acc_all,
                "dist_mae": mae_all,
                "plan_success": sum(succ_flags) / max(len(records), 1),
                "exact_opt": sum(exact_flags) / max(len(records), 1),
                "avg_expanded": sum(exp_counts) / max(len(records), 1),
                "ms_per_query": ms_per_q,
            },
            "multi_hop_bridge": {
                "n": n_br,
                "step_opt_acc": tf_acc_br if n_br else 0.0,
                "dist_mae": mae_br if n_br else None,
                "plan_success": (sum(succ_flags[i] for i in br_indices) / n_br) if n_br else 0.0,
                "exact_opt": (sum(exact_flags[i] for i in br_indices) / n_br) if n_br else 0.0,
                "avg_expanded": (sum(exp_counts[i] for i in br_indices) / n_br) if n_br else 0.0,
                "ms_per_query": ms_per_q,
            },
        }
    return out


def _print_table(split_label: str, slice_key: str, res: Dict[str, dict]) -> None:
    print(f"\n=== {split_label} [{slice_key}] ===")
    print(
        f"{'Method':<30} {'N':>4} {'StepAcc':>8} {'MAE':>6} "
        f"{'PlanSucc':>9} {'ExactOpt':>9} {'Exp':>6} {'ms/q':>7}"
    )
    print("-" * 85)
    for m_name, slices in res.items():
        s = slices[slice_key]
        mae_str = f"{s['dist_mae']:.3f}" if s["dist_mae"] is not None else "  n/a"
        print(
            f"{m_name:<30} {s['n']:>4d} {100 * s['step_opt_acc']:>7.1f}% {mae_str:>6} "
            f"{100 * s['plan_success']:>8.1f}% {100 * s['exact_opt']:>8.1f}% "
            f"{s['avg_expanded']:>6.2f} {s['ms_per_query']:>7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate STRATA BipartiteAStarGNN ablations.")
    parser.add_argument("--data-dir", type=str, default="data/gnn")
    parser.add_argument("--db", type=str, default="modules/universe.db")
    parser.add_argument("--modules-dir", type=str, default="modules")
    parser.add_argument("--trees-dir", type=str, default=None, help="Deprecated alias for --modules-dir")
    parser.add_argument("--ckpt", type=str, default="models/gnn/bipartite_astar_gnn.pt")
    parser.add_argument("--no-gnn-ckpt", type=str, default="models/gnn/ablation_no_gnn.pt")
    parser.add_argument("--no-poset-ckpt", type=str, default="models/gnn/ablation_no_poset.pt")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--encoder", type=str, default=None, choices=[None, "hash", "dense", "hybrid"])
    parser.add_argument("--embedder-model", type=str, default=None)
    parser.add_argument("--cache-db", type=str, default=None)
    parser.add_argument("--held-out-preset", type=str, default=None, choices=[None, "standard", "hard"])
    parser.add_argument("--held-out", type=str, default=None)
    parser.add_argument("--skip-deep-bridge", action="store_true")
    parser.add_argument("--skip-perturbed", action="store_true")
    parser.add_argument("--out", type=str, default="reports/gnn_eval.json")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    full_model, full_cfg = _load_checkpoint(args.ckpt, dev)
    no_gnn_model = _load_checkpoint(args.no_gnn_ckpt, dev)[0] if os.path.exists(args.no_gnn_ckpt) else None
    no_poset_model = _load_checkpoint(args.no_poset_ckpt, dev)[0] if os.path.exists(args.no_poset_ckpt) else None

    enc_type = args.encoder or full_cfg.get("encoder_type", "hash")
    emb_model = args.embedder_model or full_cfg.get("embedder_model")
    enc = build_feature_encoder(
        encoder_type=enc_type,
        feat_dim=int(full_cfg["feat_dim"]),
        embedder_model=emb_model,
        device=args.device,
        cache_db_path=args.cache_db,
        hash_dim=int(full_cfg.get("hash_dim", 256)),
        dense_weight=float(full_cfg.get("dense_weight", 0.75)),
    )

    if args.held_out_preset is not None or args.held_out is not None:
        held_out_domains = resolve_held_out(args.held_out_preset, args.held_out)
    elif full_cfg.get("held_out_domains"):
        held_out_domains = set(full_cfg["held_out_domains"])
    else:
        meta_path = os.path.join(args.data_dir, "dataset_meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as fp:
                held_out_domains = set(json.load(fp).get("held_out_domains") or HELD_OUT)
        else:
            held_out_domains = set(HELD_OUT)

    mod_dir = args.trees_dir if args.trees_dir is not None else args.modules_dir
    data = load_lattice(db_path=args.db, modules_dir=mod_dir)
    train_domains = set(data.fn_domain.values()) - held_out_domains
    ood_label = "/".join(sorted(held_out_domains))

    val_bip = build_bipartite(data, domains=train_domains, feat_dim=enc.dim, encoder=enc)
    val_gt = build_graph_tensors(val_bip, top_k=16, device=dev)
    val_recs = load_jsonl(os.path.join(args.data_dir, "val.jsonl"))

    test_bip = build_bipartite(data, domains=None, feat_dim=enc.dim, encoder=enc)
    test_gt = build_graph_tensors(test_bip, top_k=16, device=dev)
    test_recs = load_jsonl(os.path.join(args.data_dir, "test_heldout.jsonl"))

    val_res = evaluate_split(
        "val", val_recs, val_bip, val_gt, full_model, no_gnn_model, no_poset_model=no_poset_model, encoder=enc
    )
    test_res = evaluate_split(
        "test_heldout", test_recs, test_bip, test_gt, full_model, no_gnn_model, no_poset_model=no_poset_model, encoder=enc
    )

    _print_table(f"VAL (In-Domain, {len(train_domains)} domains)", "overall", val_res)
    _print_table(f"VAL (In-Domain, {len(train_domains)} domains)", "multi_hop_bridge", val_res)
    _print_table(f"TEST_HELDOUT (Zero-Shot OOD: {ood_label})", "overall", test_res)
    _print_table(f"TEST_HELDOUT (Zero-Shot OOD: {ood_label})", "multi_hop_bridge", test_res)

    payload_out: Dict[str, dict] = {
        "val": val_res,
        "test_heldout": test_res,
    }

    deep_path = os.path.join(args.data_dir, "test_deep_bridge.jsonl")
    if not args.skip_deep_bridge and os.path.exists(deep_path):
        deep_recs = load_jsonl(deep_path)
        if deep_recs:
            deep_res = evaluate_split(
                "test_deep_bridge",
                deep_recs,
                test_bip,
                test_gt,
                full_model,
                no_gnn_model,
                no_poset_model=no_poset_model,
                encoder=enc,
            )
            _print_table("TEST_DEEP_BRIDGE (2-3 Silent Hops, Zero Prompt Hints)", "overall", deep_res)
            payload_out["test_deep_bridge"] = deep_res

    if not args.skip_perturbed:
        pert_recs = [
            {**r, "prompt_text": perturb_prompt_text(r, data, drop_rate=0.40)}
            for r in test_recs
            if r.get("required")
        ]
        if pert_recs:
            pert_res = evaluate_split(
                "test_heldout_perturbed",
                pert_recs,
                test_bip,
                test_gt,
                full_model,
                no_gnn_model,
                no_poset_model=no_poset_model,
                encoder=enc,
            )
            _print_table("TEST_PERTURBED (Non-Verbatim, 40% Drop + ID Strip)", "overall", pert_res)
            _print_table("TEST_PERTURBED (Non-Verbatim, 40% Drop + ID Strip)", "multi_hop_bridge", pert_res)
            payload_out["test_heldout_perturbed"] = pert_res

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(payload_out, fp, indent=2)
    print(f"\nSaved evaluation report to {args.out}")


if __name__ == "__main__":
    main()

