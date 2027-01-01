"""Supervised + DAgger training pipeline for BipartiteAStarGNN."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .dataset import HELD_OUT, SplitOracle
from .features import FeatureEncoder, build_feature_encoder
from .graph_builder import BipartiteGraph, LatticeData, build_bipartite, load_lattice
from .model import (
    BipartiteAStarGNN,
    GraphTensors,
    advance_clause_idx,
    build_graph_tensors,
    compute_clause_thresholds,
    encode_prompt_clauses,
    resolve_device,
    segmented_multitarget_ce,
)
from .search import gnn_beam_search


@dataclass
class PreparedTraj:
    rec_id: str
    end_idx: int
    clause_vecs: torch.Tensor
    n_clauses: int
    step_cur: List[int]
    step_focus: List[torch.Tensor]
    step_has_clause: List[float]
    step_rem_norm: List[float]
    step_cands: List[List[int]]
    step_opt_mask: List[List[bool]]
    step_dist: List[float]


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def prepare_trajectories(
    records: Sequence[dict],
    bip: BipartiteGraph,
    gt: GraphTensors,
    feat_dim: int = 256,
    encoder: Optional[FeatureEncoder] = None,
) -> List[PreparedTraj]:
    """Converts JSONL records into inductive trajectory tensors using advance_clause_idx only."""
    trajs: List[PreparedTraj] = []
    for rec in records:
        c_vecs = encode_prompt_clauses(
            rec.get("prompt_text", ""), feat_dim=feat_dim, device=gt.device, encoder=encoder
        )
        clause_thresholds = compute_clause_thresholds(gt.fn_x, c_vecs)
        n_clauses = int(c_vecs.shape[0])
        end_idx = bip.fn_to_idx[rec["end"]]
        end_x = gt.fn_x[end_idx]

        c_idx = 0
        s_cur: List[int] = []
        s_focus: List[torch.Tensor] = []
        s_hc: List[float] = []
        s_rem: List[float] = []
        s_cands: List[List[int]] = []
        s_opt: List[List[bool]] = []
        s_dist: List[float] = []

        for st in rec["steps"]:
            node_idx = bip.fn_to_idx[st["node"]]
            cands = st["candidates"]
            if not cands:
                continue
            opt_set = set(st["optimal_next"])
            cand_idxs = [bip.fn_to_idx[u] for u in cands]
            opt_mask = [u in opt_set for u in cands]
            if not any(opt_mask):
                continue

            s_cur.append(node_idx)
            s_focus.append(c_vecs[c_idx] if c_idx < n_clauses else end_x)
            s_hc.append(1.0 if c_idx < n_clauses else 0.0)
            s_rem.append(float(max(n_clauses - c_idx, 0)) / max(float(n_clauses), 1.0))
            s_cands.append(cand_idxs)
            s_opt.append(opt_mask)
            s_dist.append(float(st["dist"]))

            tgt_idx = bip.fn_to_idx[st["target"]]
            c_idx = advance_clause_idx(
                c_idx,
                gt.fn_x[tgt_idx],
                c_vecs,
                clause_thresholds=clause_thresholds,
            )

        if s_cur:
            trajs.append(
                PreparedTraj(
                    rec_id=rec["id"],
                    end_idx=end_idx,
                    clause_vecs=c_vecs,
                    n_clauses=n_clauses,
                    step_cur=s_cur,
                    step_focus=s_focus,
                    step_has_clause=s_hc,
                    step_rem_norm=s_rem,
                    step_cands=s_cands,
                    step_opt_mask=s_opt,
                    step_dist=s_dist,
                )
            )
    return trajs


def _run_trajectory_batch(
    model: BipartiteAStarGNN,
    gt: GraphTensors,
    batch: Sequence[PreparedTraj],
    h_fn: Optional[torch.Tensor] = None,
    h_ts: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Runs one batch of trajectories, returning (loss_policy, loss_dist, correct_steps, total_steps)."""
    if h_fn is None or h_ts is None:
        h_fn, h_ts = model.encode_graph(gt)

    device = gt.device
    bsz_traj = len(batch)
    max_t = max(len(tr.step_cur) for tr in batch)

    # 1. Step GRU sequentially along t=0..max_t-1 for the batch of trajectories
    s_states: Dict[Tuple[int, int], torch.Tensor] = {}
    s_prev = torch.zeros((bsz_traj, model.d_model), dtype=torch.float32, device=device)
    for t in range(max_t):
        active_i = [i for i, tr in enumerate(batch) if t < len(tr.step_cur)]
        if not active_i:
            break
        idx_t = torch.tensor(active_i, dtype=torch.long, device=device)
        cur_nodes_t = torch.tensor([batch[i].step_cur[t] for i in active_i], dtype=torch.long, device=device)
        s_next_active = model.gru(h_fn[cur_nodes_t], s_prev[idx_t])
        s_new = s_prev.clone()
        s_new[idx_t] = s_next_active
        for pos, i in enumerate(active_i):
            s_states[(i, t)] = s_next_active[pos]
        s_prev = s_new

    # 2. Flatten all steps across the trajectory batch into one vectorized forward pass
    flat_cur: List[int] = []
    flat_end: List[int] = []
    flat_focus: List[torch.Tensor] = []
    flat_hc: List[float] = []
    flat_rem: List[float] = []
    flat_s: List[torch.Tensor] = []
    flat_dist: List[float] = []
    cand_step: List[int] = []
    cand_node: List[int] = []
    cand_opt: List[bool] = []
    step_opt_sets: List[List[bool]] = []

    step_counter = 0
    for i, tr in enumerate(batch):
        for t in range(len(tr.step_cur)):
            flat_cur.append(tr.step_cur[t])
            flat_end.append(tr.end_idx)
            flat_focus.append(tr.step_focus[t])
            flat_hc.append(tr.step_has_clause[t])
            flat_rem.append(tr.step_rem_norm[t])
            flat_s.append(s_states[(i, t)])
            flat_dist.append(tr.step_dist[t])
            cands = tr.step_cands[t]
            opts = tr.step_opt_mask[t]
            step_opt_sets.append(opts)
            for c_n, is_o in zip(cands, opts):
                cand_step.append(step_counter)
                cand_node.append(c_n)
                cand_opt.append(is_o)
            step_counter += 1

    n_steps = step_counter
    cur_t = torch.tensor(flat_cur, dtype=torch.long, device=device)
    end_t = torch.tensor(flat_end, dtype=torch.long, device=device)
    focus_t = torch.stack(flat_focus, dim=0)
    hc_t = torch.tensor(flat_hc, dtype=torch.float32, device=device)
    rem_t = torch.tensor(flat_rem, dtype=torch.float32, device=device)
    s_t = torch.stack(flat_s, dim=0)
    dist_tgt_t = torch.tensor(flat_dist, dtype=torch.float32, device=device)
    c_step_t = torch.tensor(cand_step, dtype=torch.long, device=device)
    c_node_t = torch.tensor(cand_node, dtype=torch.long, device=device)
    c_opt_t = torch.tensor(cand_opt, dtype=torch.bool, device=device)

    psi, phi, q_ctx = model.propagate_potentials(gt, h_fn, h_ts, cur_t, end_t, focus_t, hc_t)
    logits, pred_dist = model.score_and_predict_batch(
        gt, h_fn, cur_t, end_t, s_t, q_ctx, psi, phi, focus_t, hc_t, rem_t, c_step_t, c_node_t
    )

    loss_policy = segmented_multitarget_ce(logits, c_step_t, c_opt_t, n_steps)
    loss_dist = F.smooth_l1_loss(pred_dist, dist_tgt_t)
    loss = loss_policy + 0.25 * loss_dist

    # Fast step_opt_acc check
    with torch.no_grad():
        correct = 0
        offset = 0
        logits_cpu = logits.detach().cpu()
        for opts in step_opt_sets:
            c_len = len(opts)
            best_pos = int(torch.argmax(logits_cpu[offset : offset + c_len]).item())
            if opts[best_pos]:
                correct += 1
            offset += c_len

    return loss, loss_policy, loss_dist, correct, n_steps


@torch.no_grad()
def evaluate_teacher_forced(
    model: BipartiteAStarGNN,
    gt: GraphTensors,
    trajs: Sequence[PreparedTraj],
    batch_size: int = 40,
) -> Tuple[float, float]:
    model.eval()
    h_fn, h_ts = model.encode_graph(gt)
    total_correct = 0
    total_steps = 0
    total_mae = 0.0
    for i in range(0, len(trajs), batch_size):
        batch = trajs[i : i + batch_size]
        _, _, loss_dist, corr, n_steps = _run_trajectory_batch(model, gt, batch, h_fn=h_fn, h_ts=h_ts)
        total_correct += corr
        total_steps += n_steps
        total_mae += float(loss_dist.item()) * n_steps
    acc = (total_correct / total_steps) if total_steps else 0.0
    mae = (total_mae / total_steps) if total_steps else 0.0
    return acc, mae


def _collect_dagger_trajectories(
    model: BipartiteAStarGNN,
    gt: GraphTensors,
    bip: BipartiteGraph,
    oracle: SplitOracle,
    train_records: Sequence[dict],
    seed: int,
    max_rollouts: int = 600,
    max_recovery_steps: int = 1500,
    encoder: Optional[FeatureEncoder] = None,
) -> List[PreparedTraj]:
    """Rolls out greedy GNN on train queries and labels off-path recovery states with SplitOracle."""
    model.eval()
    rng = random.Random(seed + 1337)
    sample_recs = list(train_records)
    rng.shuffle(sample_recs)
    sample_recs = sample_recs[:max_rollouts]

    h_fn, h_ts = model.encode_graph(gt)
    dagger_recs: List[dict] = []
    collected_steps = 0

    for rec in sample_recs:
        if collected_steps >= max_recovery_steps:
            break
        pred_path, _ = gnn_beam_search(
            model,
            gt,
            bip,
            rec["start"],
            rec["end"],
            rec.get("prompt_text", ""),
            beam_width=1,
            alpha_h=0.25,
            max_steps=8,
            h_cache=(h_fn, h_ts),
            encoder=encoder,
        )
        if pred_path == rec["path"]:
            continue

        required = rec["required"]
        end = rec["end"]
        m = len(required)

        tail_cost = [0] * (m + 1)
        tail_ok = True
        for j in range(m - 1, -1, -1):
            nxt_n = required[j + 1] if (j + 1) < m else end
            d_seg = oracle.dist(required[j], nxt_n)
            if d_seg is None:
                tail_ok = False
                break
            tail_cost[j] = d_seg + tail_cost[j + 1]
        if not tail_ok:
            continue

        def rem_cost(node: str, r_i: int) -> Optional[int]:
            if r_i < m:
                d_r = oracle.dist(node, required[r_i])
                return (d_r + tail_cost[r_i]) if d_r is not None else None
            return oracle.dist(node, end)

        # Trace predicted prefix and query oracle for all steps on the off-path rollout
        r_idx = 0
        rec_steps: List[dict] = []
        has_novel = False
        gt_set = {(st["node"], tuple(st["optimal_next"])) for st in rec["steps"]}
        for t, cur in enumerate(pred_path[:-1]):
            cur_dist = rem_cost(cur, r_idx)
            if cur_dist is None or cur_dist <= 0:
                break
            cands = list(bip.fn_adj.get(cur, ()))
            if not cands:
                break
            opt_next: List[str] = []
            for cand in cands:
                cand_ri = r_idx + 1 if (r_idx < m and cand == required[r_idx]) else r_idx
                cd = rem_cost(cand, cand_ri)
                if cd is not None and cd == cur_dist - 1:
                    opt_next.append(cand)
            if not opt_next:
                break
            if (cur, tuple(opt_next)) not in gt_set:
                has_novel = True
            rec_steps.append(
                {
                    "t": t,
                    "node": cur,
                    "candidates": cands,
                    "target": pred_path[t + 1],
                    "optimal_next": opt_next,
                    "dist": cur_dist,
                    "req_idx": r_idx,
                }
            )
            nxt = pred_path[t + 1]
            if r_idx < m and nxt == required[r_idx]:
                r_idx += 1

        if rec_steps and has_novel:
            dagger_recs.append(
                {
                    "id": f"dagger_{rec['id']}",
                    "start": rec["start"],
                    "end": rec["end"],
                    "required": required,
                    "prompt_text": rec.get("prompt_text", ""),
                    "path": pred_path[: len(rec_steps) + 1],
                    "steps": rec_steps,
                }
            )
            collected_steps += len(rec_steps)

    return prepare_trajectories(
        dagger_recs, bip, gt, feat_dim=model.feat_dim, encoder=encoder
    )


def train_model(
    data_dir: str = "data/gnn",
    db_path: str = "modules/universe.db",
    modules_dir: Optional[str] = "modules",
    trees_dir: Optional[str] = None,
    out_path: str = "models/gnn/bipartite_astar_gnn.pt",
    epochs: int = 12,
    dagger_epochs: int = 4,
    lr: float = 2e-3,
    batch_trajs: int = 40,
    seed: int = 0,
    ablation: Optional[str] = None,
    device: str = "auto",
    encoder: Optional[FeatureEncoder] = None,
    encoder_type: str = "hash",
    embedder_model: Optional[str] = None,
    cache_db_path: Optional[str] = None,
    hash_dim: int = 256,
    dense_weight: float = 0.75,
    held_out: Optional[Set[str]] = None,
) -> dict:
    """Trains BipartiteAStarGNN (or no_gnn/no_poset ablation) and saves the best validation checkpoint."""
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = resolve_device(device)

    enc: FeatureEncoder = encoder if encoder is not None else build_feature_encoder(
        encoder_type=encoder_type,
        feat_dim=256,
        embedder_model=embedder_model,
        device=device,
        cache_db_path=cache_db_path,
        hash_dim=hash_dim,
        dense_weight=dense_weight,
    )
    feat_dim = int(enc.dim)

    if held_out is not None:
        held_out_domains = set(held_out)
    else:
        meta_path = os.path.join(data_dir, "dataset_meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            held_out_domains = set(meta.get("held_out_domains") or HELD_OUT)
        else:
            held_out_domains = set(HELD_OUT)

    data: LatticeData = load_lattice(db_path=db_path, modules_dir=modules_dir, trees_dir=trees_dir)
    train_domains = set(data.fn_domain.values()) - held_out_domains
    train_bip = build_bipartite(data, domains=train_domains, feat_dim=feat_dim, encoder=enc)
    gt = build_graph_tensors(train_bip, top_k=16, device=dev)

    train_records = load_jsonl(os.path.join(data_dir, "train.jsonl"))
    val_records = load_jsonl(os.path.join(data_dir, "val.jsonl"))

    n_enc = 0 if ablation == "no_gnn" else 2
    n_prop = 0 if ablation == "no_gnn" else 3
    top_k = None if ablation == "no_gnn" else 16
    use_poset = ablation != "no_poset"

    model = BipartiteAStarGNN(
        feat_dim=feat_dim,
        d_model=128,
        n_enc_layers=n_enc,
        n_prop_hops=n_prop,
        top_k=top_k,
        use_poset=use_poset,
    ).to(dev)

    train_trajs = prepare_trajectories(train_records, train_bip, gt, feat_dim=feat_dim, encoder=enc)
    val_trajs = prepare_trajectories(val_records, train_bip, gt, feat_dim=feat_dim, encoder=enc)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_acc = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    history: List[dict] = []

    print(
        f"Training BipartiteAStarGNN (ablation={ablation or 'none'}, encoder={enc.encoder_type}, "
        f"feat_dim={feat_dim}, enc={n_enc}, prop={n_prop}, use_poset={use_poset}, "
        f"held_out={sorted(held_out_domains)}, "
        f"train_trajs={len(train_trajs)}, val_trajs={len(val_trajs)}, device={dev})"
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        order = list(range(len(train_trajs)))
        rng.shuffle(order)

        tot_loss = 0.0
        tot_corr = 0
        tot_steps = 0

        for i in range(0, len(order), batch_trajs):
            batch = [train_trajs[idx] for idx in order[i : i + batch_trajs]]
            optimizer.zero_grad()
            loss, _, _, corr, n_st = _run_trajectory_batch(model, gt, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item()) * n_st
            tot_corr += corr
            tot_steps += n_st

        val_acc, val_mae = evaluate_teacher_forced(model, gt, val_trajs)
        tr_acc = tot_corr / max(tot_steps, 1)
        ep_sec = time.perf_counter() - ep_t0
        history.append(
            {
                "stage": "supervised",
                "epoch": epoch,
                "train_loss": tot_loss / max(tot_steps, 1),
                "train_step_acc": tr_acc,
                "val_step_acc": val_acc,
                "val_dist_mae": val_mae,
                "sec": ep_sec,
            }
        )
        print(
            f"  [Sup {epoch:02d}/{epochs:02d}] loss={tot_loss / max(tot_steps, 1):.4f} "
            f"tr_acc={tr_acc:.3f} val_acc={val_acc:.3f} val_mae={val_mae:.3f} ({ep_sec:.1f}s)"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    if dagger_epochs > 0 and ablation != "no_gnn":
        train_oracle = SplitOracle(train_bip.fn_adj)
        dagger_trajs = _collect_dagger_trajectories(
            model, gt, train_bip, train_oracle, train_records, seed=seed, encoder=enc
        )
        print(f"  [DAgger] collected {len(dagger_trajs)} recovery trajectories")
        if dagger_trajs:
            combined_trajs = train_trajs + dagger_trajs
            optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)

            def _val_rollout_exact() -> float:
                model.eval()
                h_fn, h_ts = model.encode_graph(gt)
                hits = 0
                sub = val_records[:200]
                for rec in sub:
                    p, _ = gnn_beam_search(
                        model, gt, train_bip, rec["start"], rec["end"],
                        rec.get("prompt_text", ""), beam_width=4, alpha_h=0.25,
                        h_cache=(h_fn, h_ts), encoder=enc,
                    )
                    if p[-1] == rec["end"] and len(p) == len(rec["path"]):
                        pos = -1
                        ok = True
                        for req in rec["required"]:
                            if req not in p:
                                ok = False
                                break
                            idx = p.index(req)
                            if idx <= pos:
                                ok = False
                                break
                            pos = idx
                        if ok:
                            hits += 1
                return hits / max(len(sub), 1)

            best_roll = _val_rollout_exact()
            best_dagger_acc = best_val_acc
            for d_ep in range(1, dagger_epochs + 1):
                ep_t0 = time.perf_counter()
                model.train()
                order = list(range(len(combined_trajs)))
                rng.shuffle(order)
                tot_loss = 0.0
                tot_steps = 0
                for i in range(0, len(order), batch_trajs):
                    batch = [combined_trajs[idx] for idx in order[i : i + batch_trajs]]
                    optimizer.zero_grad()
                    loss, _, _, _, n_st = _run_trajectory_batch(model, gt, batch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    tot_loss += float(loss.item()) * n_st
                    tot_steps += n_st
                val_acc, val_mae = evaluate_teacher_forced(model, gt, val_trajs)
                val_roll = _val_rollout_exact()
                ep_sec = time.perf_counter() - ep_t0
                print(
                    f"  [DAgger {d_ep:02d}/{dagger_epochs:02d}] loss={tot_loss / max(tot_steps, 1):.4f} "
                    f"val_acc={val_acc:.3f} val_rollout={val_roll:.3f} ({ep_sec:.1f}s)"
                )
                history.append(
                    {
                        "stage": "dagger",
                        "epoch": d_ep,
                        "train_loss": tot_loss / max(tot_steps, 1),
                        "val_step_acc": val_acc,
                        "val_dist_mae": val_mae,
                        "val_rollout_exact": val_roll,
                        "sec": ep_sec,
                    }
                )
                if (val_roll, val_acc) > (best_roll, best_dagger_acc):
                    best_roll = val_roll
                    best_dagger_acc = val_acc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)

    total_sec = time.perf_counter() - t_start
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cfg_meta = {
        "feat_dim": feat_dim,
        "d_model": 128,
        "n_enc_layers": n_enc,
        "n_prop_hops": n_prop,
        "top_k": top_k,
        "use_poset": use_poset,
        "ablation": ablation or "none",
        "held_out_domains": sorted(held_out_domains),
    }
    cfg_meta.update(enc.metadata())
    payload = {
        "model_state_dict": best_state,
        "config": cfg_meta,
        "summary": {
            "best_val_step_acc": best_val_acc,
            "total_sec": total_sec,
            "history": history,
        },
    }
    torch.save(payload, out_path)
    print(f"Saved checkpoint to {out_path} in {total_sec:.1f}s")
    return payload["summary"]
