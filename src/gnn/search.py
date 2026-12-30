"""Constrained Beam / A* search and local cosine baseline for STRATA GNN pathfinding."""

from __future__ import annotations

import random
from typing import List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .features import FeatureEncoder
from .graph_builder import BipartiteGraph
from .model import (
    BipartiteAStarGNN,
    GraphTensors,
    advance_clause_idx,
    compute_clause_thresholds,
    encode_prompt_clauses,
)


def greedy_cosine_rollout(
    bip: BipartiteGraph,
    start: str,
    end: str,
    prompt_text: str,
    max_steps: int = 10,
    encoder: Optional[FeatureEncoder] = None,
) -> Tuple[List[str], int]:
    """Parameter-free local cosine baseline over valid fn_adj edges."""
    clause_vecs = encode_prompt_clauses(
        prompt_text, feat_dim=bip.fn_features.shape[1], encoder=encoder
    ).numpy()
    clause_thresholds = compute_clause_thresholds(bip.fn_features, clause_vecs)
    n_clauses = len(clause_vecs)
    end_vec = bip.fn_features[bip.fn_to_idx[end]]

    cur = start
    visited: Set[str] = {cur}
    path = [cur]
    c_idx = 0
    expanded = 0

    for _ in range(max_steps):
        if cur == end and c_idx >= n_clauses:
            break
        cands = [u for u in bip.fn_adj.get(cur, ()) if u not in visited]
        if not cands:
            break
        expanded += 1
        focus = clause_vecs[c_idx] if c_idx < n_clauses else end_vec
        nxt = max(
            cands,
            key=lambda u: float(np.dot(bip.fn_features[bip.fn_to_idx[u]], focus))
            + (2.0 if (u == end and c_idx >= n_clauses) else 0.0),
        )
        path.append(nxt)
        visited.add(nxt)
        cur = nxt
        c_idx = advance_clause_idx(
            c_idx,
            bip.fn_features[bip.fn_to_idx[cur]],
            clause_vecs,
            clause_thresholds=clause_thresholds,
        )

    return path, expanded


def random_beam_search(
    bip: BipartiteGraph,
    start: str,
    end: str,
    prompt_text: str,
    beam_width: int = 6,
    max_steps: int = 10,
    seed: int = 0,
    encoder: Optional[FeatureEncoder] = None,
) -> Tuple[List[str], int]:
    """Random beam search baseline over the exact same symbolic fn_adj gate and clause cursor."""
    rng = random.Random(seed)
    clause_vecs = encode_prompt_clauses(
        prompt_text, feat_dim=bip.fn_features.shape[1], encoder=encoder
    ).numpy()
    clause_thresholds = compute_clause_thresholds(bip.fn_features, clause_vecs)
    n_clauses = len(clause_vecs)

    beam: List[Tuple[int, str, List[str], Set[str], int]] = [
        (0, start, [start], {start}, 0)
    ]
    completed: List[Tuple[int, List[str]]] = []
    expanded = 0

    for _ in range(max_steps):
        if not beam or len(completed) >= beam_width:
            break
        nxt_beam: List[Tuple[int, str, List[str], Set[str], int]] = []
        for g_steps, cur_cid, path_list, visited, c_idx in beam:
            if cur_cid == end and c_idx >= n_clauses:
                completed.append((len(path_list), path_list))
                continue
            cands = [u for u in bip.fn_adj.get(cur_cid, ()) if u not in visited]
            if not cands:
                continue
            expanded += 1
            rng.shuffle(cands)
            for u in cands[:beam_width]:
                next_c_idx = advance_clause_idx(
                    c_idx,
                    bip.fn_features[bip.fn_to_idx[u]],
                    clause_vecs,
                    clause_thresholds=clause_thresholds,
                )
                new_path = path_list + [u]
                if u == end and next_c_idx >= n_clauses:
                    completed.append((len(new_path), new_path))
                else:
                    nxt_beam.append((g_steps + 1, u, new_path, visited | {u}, next_c_idx))
        if len(completed) >= beam_width:
            break
        rng.shuffle(nxt_beam)
        beam = nxt_beam[:beam_width]

    if completed:
        completed.sort(key=lambda x: x[0])
        return completed[0][1], expanded
    if beam:
        return beam[0][2], expanded
    return [start], expanded


def cosine_beam_search(
    bip: BipartiteGraph,
    start: str,
    end: str,
    prompt_text: str,
    beam_width: int = 6,
    max_steps: int = 10,
    encoder: Optional[FeatureEncoder] = None,
) -> Tuple[List[str], int]:
    """Parameter-free B=6 local cosine beam search baseline over valid fn_adj edges."""
    clause_vecs = encode_prompt_clauses(
        prompt_text, feat_dim=bip.fn_features.shape[1], encoder=encoder
    ).numpy()
    clause_thresholds = compute_clause_thresholds(bip.fn_features, clause_vecs)
    n_clauses = len(clause_vecs)
    end_vec = bip.fn_features[bip.fn_to_idx[end]]

    beam: List[Tuple[float, str, List[str], Set[str], int]] = [
        (0.0, start, [start], {start}, 0)
    ]
    completed: List[Tuple[int, float, List[str]]] = []
    expanded = 0

    for _ in range(max_steps):
        if not beam or len(completed) >= beam_width:
            break
        nxt_beam: List[Tuple[float, str, List[str], Set[str], int]] = []
        for score, cur_cid, path_list, visited, c_idx in beam:
            if cur_cid == end and c_idx >= n_clauses:
                completed.append((len(path_list), score, path_list))
                continue
            cands = [u for u in bip.fn_adj.get(cur_cid, ()) if u not in visited]
            if not cands:
                continue
            expanded += 1
            focus = clause_vecs[c_idx] if c_idx < n_clauses else end_vec
            scored = [
                (
                    float(np.dot(bip.fn_features[bip.fn_to_idx[u]], focus))
                    + (2.0 if (u == end and c_idx >= n_clauses) else 0.0),
                    u,
                )
                for u in cands
            ]
            scored.sort(key=lambda x: -x[0])
            for sim, u in scored[:beam_width]:
                next_c_idx = advance_clause_idx(
                    c_idx,
                    bip.fn_features[bip.fn_to_idx[u]],
                    clause_vecs,
                    clause_thresholds=clause_thresholds,
                )
                new_path = path_list + [u]
                if u == end and next_c_idx >= n_clauses:
                    completed.append((len(new_path), score - sim, new_path))
                else:
                    nxt_beam.append((score - sim, u, new_path, visited | {u}, next_c_idx))
        if len(completed) >= beam_width:
            break
        nxt_beam.sort(key=lambda x: x[0])
        beam = nxt_beam[:beam_width]

    if completed:
        completed.sort(key=lambda x: (x[0], x[1]))
        return completed[0][2], expanded
    if beam:
        beam.sort(key=lambda x: x[0])
        return beam[0][2], expanded
    return [start], expanded


@torch.no_grad()
def gnn_beam_search(
    model: BipartiteAStarGNN,
    gt: GraphTensors,
    bip: BipartiteGraph,
    start: str,
    end: str,
    prompt_text: str,
    beam_width: int = 6,
    alpha_h: float = 0.25,
    max_steps: int = 10,
    h_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    top_k_override: Optional[int] = -1,
    encoder: Optional[FeatureEncoder] = None,
) -> Tuple[List[str], int]:
    """
    Beam / A* search guided by BipartiteAStarGNN over STRATA's symbolic fn_adj gate.
    Operates strictly on `(bip, start, end, prompt_text)`.
    """
    model.eval()
    device = gt.device
    h_fn, h_ts = h_cache if h_cache is not None else model.encode_graph(gt)

    clause_vecs = encode_prompt_clauses(
        prompt_text, feat_dim=model.feat_dim, device=device, encoder=encoder
    )
    clause_thresholds = compute_clause_thresholds(gt.fn_x, clause_vecs)
    n_clauses = int(clause_vecs.shape[0])
    end_idx = bip.fn_to_idx[end]
    start_idx = bip.fn_to_idx[start]
    end_fn_x = gt.fn_x[end_idx]

    s_0 = model.gru(
        h_fn[start_idx].unsqueeze(0),
        torch.zeros((1, model.d_model), dtype=torch.float32, device=device),
    ).squeeze(0)

    # Beam item: (f_score, g_steps, neg_log_prob, cur_cid, path, visited, gru_state, c_idx)
    beam: List[Tuple[float, int, float, str, List[str], Set[str], torch.Tensor, int]] = [
        (0.0, 0, 0.0, start, [start], {start}, s_0, 0)
    ]
    completed: List[Tuple[int, float, List[str]]] = []
    expanded = 0

    for _ in range(max_steps):
        if not beam:
            break

        # Batched potential propagation for all active beam states at this depth
        active_states = []
        for item in beam:
            _, g_steps, neg_lp, cur_cid, path_list, visited, s_t, c_idx = item
            if cur_cid == end and c_idx >= n_clauses:
                completed.append((len(path_list), neg_lp, path_list))
                continue
            valid_cands = [u for u in bip.fn_adj.get(cur_cid, ()) if u not in visited]
            if valid_cands:
                active_states.append((g_steps, neg_lp, cur_cid, path_list, visited, s_t, c_idx, valid_cands))

        if len(completed) >= beam_width:
            break
        if not active_states:
            break

        expanded += len(active_states)
        bsz = len(active_states)
        cur_idxs = torch.tensor(
            [bip.fn_to_idx[st[2]] for st in active_states], dtype=torch.long, device=device
        )
        end_idxs = torch.full((bsz,), end_idx, dtype=torch.long, device=device)
        focus_vecs = torch.stack(
            [clause_vecs[st[6]] if st[6] < n_clauses else end_fn_x for st in active_states], dim=0
        )
        has_clauses = torch.tensor(
            [1.0 if st[6] < n_clauses else 0.0 for st in active_states], dtype=torch.float32, device=device
        )

        psi_b, phi_b, q_ctx_b = model.propagate_potentials(
            gt, h_fn, h_ts, cur_idxs, end_idxs, focus_vecs, has_clauses, top_k_override=top_k_override
        )

        # Score candidates per active state, then batch-predict distance for top expanded children
        next_candidates: List[Tuple[float, int, float, str, List[str], Set[str], torch.Tensor, int]] = []
        pending_dist_children: List[
            Tuple[int, float, int, float, str, List[str], Set[str], int, torch.Tensor]
        ] = []

        for b_i, st in enumerate(active_states):
            g_steps, neg_lp, cur_cid, path_list, visited, s_t, c_idx, valid_cands = st
            cand_indices = torch.tensor(
                [bip.fn_to_idx[u] for u in valid_cands], dtype=torch.long, device=device
            )
            rem_norm = float(max(n_clauses - c_idx, 0)) / max(float(n_clauses), 1.0)
            logits, pred_h_cur = model.score_and_predict_one(
                gt=gt,
                h_fn=h_fn,
                cur_idx=int(cur_idxs[b_i].item()),
                end_idx=end_idx,
                cand_idx=cand_indices,
                s_t=s_t,
                q_ctx=q_ctx_b[b_i],
                psi_b=psi_b[b_i],
                phi_b=phi_b[b_i],
                focus_vec=focus_vecs[b_i],
                has_clause_val=float(has_clauses[b_i].item()),
                rem_clauses_norm=rem_norm,
            )
            log_probs = F.log_softmax(logits, dim=-1)
            k_keep = min(beam_width, len(valid_cands))
            top_lps, top_pos = torch.topk(log_probs, k=k_keep)

            for lp_t, pos_t in zip(top_lps.tolist(), top_pos.tolist()):
                u = valid_cands[pos_t]
                u_idx = int(cand_indices[pos_t].item())
                next_c_idx = advance_clause_idx(
                    c_idx,
                    gt.fn_x[u_idx],
                    clause_vecs,
                    clause_thresholds=clause_thresholds,
                )
                new_neg_lp = neg_lp - float(lp_t)
                new_path = path_list + [u]
                new_visited = visited | {u}
                if u == end and next_c_idx >= n_clauses:
                    completed.append((len(new_path), new_neg_lp, new_path))
                else:
                    pending_dist_children.append(
                        (
                            u_idx,
                            float(pred_h_cur.item()),
                            g_steps + 1,
                            new_neg_lp,
                            u,
                            new_path,
                            new_visited,
                            next_c_idx,
                            s_t,
                        )
                    )

        if len(completed) >= beam_width:
            break

        if pending_dist_children:
            # Update GRU and compute child heuristic h_theta(u) in one batch
            ch_u_idxs = torch.tensor([c[0] for c in pending_dist_children], dtype=torch.long, device=device)
            prev_s = torch.stack([c[8] for c in pending_dist_children], dim=0)
            next_s_all = model.gru(h_fn[ch_u_idxs], prev_s)

            if alpha_h > 0.0:
                ch_end = torch.full((len(pending_dist_children),), end_idx, dtype=torch.long, device=device)
                ch_focus = torch.stack(
                    [clause_vecs[c[7]] if c[7] < n_clauses else end_fn_x for c in pending_dist_children],
                    dim=0,
                )
                ch_hc = torch.tensor(
                    [1.0 if c[7] < n_clauses else 0.0 for c in pending_dist_children],
                    dtype=torch.float32,
                    device=device,
                )
                ch_psi, ch_phi, _ = model.propagate_potentials(
                    gt, h_fn, h_ts, ch_u_idxs, ch_end, ch_focus, ch_hc, top_k_override=top_k_override
                )
                # Vectorized distance prediction (using zero max_cand when evaluating child u's node state or actual adj)
                ch_c_steps: List[int] = []
                ch_c_nodes: List[int] = []
                for idx_c, c_item in enumerate(pending_dist_children):
                    u_cid = c_item[4]
                    u_vis = c_item[6]
                    for w in bip.fn_adj.get(u_cid, ()):
                        if w not in u_vis:
                            ch_c_steps.append(idx_c)
                            ch_c_nodes.append(bip.fn_to_idx[w])
                c_step_t = torch.tensor(ch_c_steps, dtype=torch.long, device=device)
                c_node_t = torch.tensor(ch_c_nodes, dtype=torch.long, device=device)
                ch_rem = torch.tensor(
                    [float(max(n_clauses - c[7], 0)) / max(float(n_clauses), 1.0) for c in pending_dist_children],
                    dtype=torch.float32,
                    device=device,
                )
                ch_q_ctx = model.compute_query_ctx(h_fn, ch_u_idxs, ch_end, ch_focus)
                _, ch_h_preds = model.score_and_predict_batch(
                    gt,
                    h_fn,
                    ch_u_idxs,
                    ch_end,
                    next_s_all,
                    ch_q_ctx,
                    ch_psi,
                    ch_phi,
                    ch_focus,
                    ch_hc,
                    ch_rem,
                    c_step_t,
                    c_node_t,
                )
                ch_h_list = ch_h_preds.tolist()
            else:
                ch_h_list = [0.0] * len(pending_dist_children)

            for idx_c, c_item in enumerate(pending_dist_children):
                _, _, new_g, new_neg_lp, u, new_path, new_visited, next_c_idx, _ = c_item
                f_score = float(new_g) + new_neg_lp + alpha_h * float(ch_h_list[idx_c])
                next_candidates.append(
                    (f_score, new_g, new_neg_lp, u, new_path, new_visited, next_s_all[idx_c], next_c_idx)
                )

        next_candidates.sort(key=lambda x: x[0])
        beam = next_candidates[:beam_width]

    if completed:
        completed.sort(key=lambda x: (x[0], x[1]))
        return completed[0][2], expanded
    if beam:
        beam.sort(key=lambda x: x[0])
        return beam[0][4], expanded
    return [start], expanded

