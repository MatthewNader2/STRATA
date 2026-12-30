"""Pure-PyTorch Heterogeneous Bipartite A*Net GNN for inductive STRATA pathfinding."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FeatureEncoder, HashFeatureEncoder
from .graph_builder import BipartiteGraph


def resolve_device(device: str = "auto") -> torch.device:
    """Resolves 'auto' to CUDA -> MPS -> CPU cleanly, or honors explicit device string."""
    req = str(device or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


@dataclass
class GraphTensors:
    fn_x: torch.Tensor
    ts_x: torch.Tensor
    fn_deg_feat: torch.Tensor
    e_prod: torch.Tensor
    e_cons: torch.Tensor
    e_poset: torch.Tensor
    n_fn: int
    n_ts: int
    device: torch.device
    _topk_cache: Dict[Optional[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )

    def get_prod_hub_groups(
        self, top_k: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (low_mask [E_prod], high_edges [N_high, max_deg], high_valid [N_high, max_deg])."""
        if top_k in self._topk_cache:
            return self._topk_cache[top_k]

        n_edges = int(self.e_prod.shape[1])
        if top_k is None or top_k <= 0 or n_edges == 0:
            low_mask = torch.ones(n_edges, dtype=torch.bool, device=self.device)
            empty_e = torch.zeros((0, 0), dtype=torch.long, device=self.device)
            empty_v = torch.zeros((0, 0), dtype=torch.bool, device=self.device)
            res = (low_mask, empty_e, empty_v)
            self._topk_cache[top_k] = res
            return res

        ts_dst = self.e_prod[1].tolist()
        groups: Dict[int, List[int]] = {}
        for e_idx, ts_id in enumerate(ts_dst):
            groups.setdefault(ts_id, []).append(e_idx)

        low_mask = torch.zeros(n_edges, dtype=torch.bool, device=self.device)
        high_groups: List[List[int]] = []
        for edge_ids in groups.values():
            if len(edge_ids) <= top_k:
                for eid in edge_ids:
                    low_mask[eid] = True
            else:
                high_groups.append(edge_ids)

        if not high_groups:
            empty_e = torch.zeros((0, 0), dtype=torch.long, device=self.device)
            empty_v = torch.zeros((0, 0), dtype=torch.bool, device=self.device)
            res = (low_mask, empty_e, empty_v)
            self._topk_cache[top_k] = res
            return res

        max_deg = max(len(g) for g in high_groups)
        high_edges = torch.zeros((len(high_groups), max_deg), dtype=torch.long, device=self.device)
        high_valid = torch.zeros((len(high_groups), max_deg), dtype=torch.bool, device=self.device)
        for row_idx, g in enumerate(high_groups):
            high_edges[row_idx, : len(g)] = torch.tensor(g, dtype=torch.long, device=self.device)
            high_valid[row_idx, : len(g)] = True

        res = (low_mask, high_edges, high_valid)
        self._topk_cache[top_k] = res
        return res


def build_graph_tensors(
    bip: BipartiteGraph,
    top_k: Optional[int] = 16,
    device: str | torch.device = "cpu",
) -> GraphTensors:
    """Converts a numpy BipartiteGraph into cached PyTorch tensors."""
    dev = torch.device(device)
    fn_x = torch.from_numpy(bip.fn_features).to(device=dev, dtype=torch.float32)
    ts_x = torch.from_numpy(bip.ts_features).to(device=dev, dtype=torch.float32)
    deg_rows = [
        [math.log1p(len(bip.fn_adj.get(cid, ()))) / 5.0, 1.0 if not bip.fn_adj.get(cid) else 0.0]
        for cid in bip.fn_nodes
    ]
    fn_deg_feat = (
        torch.tensor(deg_rows, dtype=torch.float32, device=dev)
        if deg_rows
        else torch.zeros((0, 2), dtype=torch.float32, device=dev)
    )
    e_prod = torch.from_numpy(bip.e_prod).to(device=dev, dtype=torch.long)
    e_cons = torch.from_numpy(bip.e_cons).to(device=dev, dtype=torch.long)
    e_poset = torch.from_numpy(bip.e_poset).to(device=dev, dtype=torch.long)

    gt = GraphTensors(
        fn_x=fn_x,
        ts_x=ts_x,
        fn_deg_feat=fn_deg_feat,
        e_prod=e_prod,
        e_cons=e_cons,
        e_poset=e_poset,
        n_fn=len(bip.fn_nodes),
        n_ts=len(bip.ts_nodes),
        device=dev,
    )
    gt.get_prod_hub_groups(top_k)
    return gt


def encode_prompt_clauses(
    prompt_text: str,
    feat_dim: int = 256,
    device: str | torch.device = "cpu",
    encoder: Optional[FeatureEncoder] = None,
) -> torch.Tensor:
    """Splits prompt_text on ', then ' and encodes each clause with the active FeatureEncoder."""
    dev = torch.device(device)
    enc: FeatureEncoder = encoder if encoder is not None else HashFeatureEncoder(dim=feat_dim)
    eff_dim = int(enc.dim)
    stripped = (prompt_text or "").strip()
    if not stripped:
        return torch.zeros((0, eff_dim), dtype=torch.float32, device=dev)
    clauses = [c.strip() for c in stripped.split(", then ") if c.strip()]
    if not clauses:
        return torch.zeros((0, eff_dim), dtype=torch.float32, device=dev)
    arr = enc.encode_batch(clauses, mode="query").astype(np.float32)
    return torch.from_numpy(arr).to(device=dev, dtype=torch.float32)


def compute_clause_thresholds(
    fn_x: torch.Tensor | np.ndarray,
    clause_vecs: torch.Tensor | np.ndarray,
    rel_thresh: float = 0.92,
    min_gap: float = 0.05,
    default_thresh: float = 0.50,
) -> List[float]:
    """Computes graph-relative, anisotropy-invariant cosine thresholds for clause completion."""
    if isinstance(clause_vecs, torch.Tensor):
        cv = clause_vecs.detach().cpu().numpy()
    else:
        cv = np.asarray(clause_vecs, dtype=np.float32)

    if cv.ndim != 2 or cv.shape[0] == 0:
        return []
    n_clauses = int(cv.shape[0])

    if isinstance(fn_x, torch.Tensor):
        fx = fn_x.detach().cpu().numpy()
    else:
        fx = np.asarray(fn_x, dtype=np.float32)

    if fx.ndim != 2 or fx.shape[0] == 0:
        return [float(default_thresh)] * n_clauses

    sims = cv @ fx.T  # [n_clauses, n_fn]
    n_fn = int(fx.shape[0])
    thresholds: List[float] = []
    for j in range(n_clauses):
        row = sims[j]
        max_j = float(np.max(row))
        med_j = float(np.median(row))
        gap_j = max_j - med_j
        if max_j <= 1e-6:
            thresholds.append(2.0)
        elif n_fn <= 1 or gap_j < min_gap:
            thresholds.append(max(float(default_thresh), max_j - 1e-4))
        else:
            thresholds.append(med_j + float(rel_thresh) * gap_j)
    return thresholds


def advance_clause_idx(
    c_idx: int,
    node_feat: torch.Tensor | np.ndarray,
    clause_vecs: torch.Tensor | np.ndarray,
    thresh: float = 0.50,
    clause_thresholds: Optional[Sequence[float]] = None,
) -> int:
    """Inductively advances the clause cursor when the visited node matches the active clause."""
    n_clauses = len(clause_vecs)
    if c_idx >= n_clauses:
        return c_idx
    if isinstance(node_feat, torch.Tensor) and isinstance(clause_vecs, torch.Tensor):
        sim = float(torch.dot(node_feat, clause_vecs[c_idx]).item())
    else:
        nf = node_feat.detach().cpu().numpy() if isinstance(node_feat, torch.Tensor) else node_feat
        cv = clause_vecs.detach().cpu().numpy() if isinstance(clause_vecs, torch.Tensor) else clause_vecs
        sim = float(np.dot(nf, cv[c_idx]))
    eff_thresh = (
        float(clause_thresholds[c_idx])
        if (clause_thresholds is not None and c_idx < len(clause_thresholds))
        else float(thresh)
    )
    return c_idx + 1 if sim >= eff_thresh else c_idx


class BipartiteEncoderLayer(nn.Module):
    """One heterogeneous message-passing block over fn <-> ts and ts -> ts poset."""

    def __init__(self, d_model: int):
        super().__init__()
        self.fn_to_ts = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.poset_msg = nn.Linear(d_model, d_model)
        self.ts_norm = nn.LayerNorm(d_model)
        self.ts_to_fn = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fn_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        h_fn: torch.Tensor,
        h_ts: torch.Tensor,
        e_prod: torch.Tensor,
        e_cons: torch.Tensor,
        e_poset: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_fn = h_fn.shape[0]
        n_ts = h_ts.shape[0]
        device = h_fn.device

        # 1. fn -> ts (mean + max over producers and consumers)
        ts_sum = torch.zeros((n_ts, h_ts.shape[1]), dtype=h_ts.dtype, device=device)
        ts_cnt = torch.zeros((n_ts, 1), dtype=h_ts.dtype, device=device)
        ts_max_prod = torch.zeros((n_ts, h_ts.shape[1]), dtype=h_ts.dtype, device=device)
        ts_max_cons = torch.zeros((n_ts, h_ts.shape[1]), dtype=h_ts.dtype, device=device)
        if e_prod.shape[1] > 0:
            src_fn, dst_ts = e_prod[0], e_prod[1]
            ts_sum = ts_sum.index_add(0, dst_ts, h_fn[src_fn])
            ts_cnt = ts_cnt.index_add(0, dst_ts, torch.ones((src_fn.shape[0], 1), dtype=h_ts.dtype, device=device))
            ts_max_prod = torch.scatter_reduce(
                ts_max_prod, 0, dst_ts.unsqueeze(-1).expand(-1, h_ts.shape[1]), h_fn[src_fn], reduce="amax", include_self=False
            )
        if e_cons.shape[1] > 0:
            src_ts, dst_fn = e_cons[0], e_cons[1]
            ts_sum = ts_sum.index_add(0, src_ts, h_fn[dst_fn])
            ts_cnt = ts_cnt.index_add(0, src_ts, torch.ones((src_ts.shape[0], 1), dtype=h_ts.dtype, device=device))
            ts_max_cons = torch.scatter_reduce(
                ts_max_cons, 0, src_ts.unsqueeze(-1).expand(-1, h_ts.shape[1]), h_fn[dst_fn], reduce="amax", include_self=False
            )
        ts_max = torch.maximum(ts_max_prod, ts_max_cons)

        ts_mean = ts_sum / ts_cnt.clamp(min=1.0)
        h_ts_next = self.ts_norm(h_ts + self.fn_to_ts(torch.cat([ts_mean, ts_max], dim=-1)))

        # 2. Bidirectional poset propagation (1 hop)
        if e_poset.shape[1] > 0:
            p_sub, p_sup = e_poset[0], e_poset[1]
            poset_agg = torch.zeros_like(h_ts_next)
            poset_cnt = torch.zeros((n_ts, 1), dtype=h_ts.dtype, device=device)
            msg_ts = F.gelu(self.poset_msg(h_ts_next))
            poset_agg.index_add_(0, p_sup, msg_ts[p_sub])
            poset_cnt.index_add_(0, p_sup, torch.ones((p_sub.shape[0], 1), dtype=h_ts.dtype, device=device))
            poset_agg.index_add_(0, p_sub, msg_ts[p_sup])
            poset_cnt.index_add_(0, p_sub, torch.ones((p_sup.shape[0], 1), dtype=h_ts.dtype, device=device))
            h_ts_next = self.ts_norm(h_ts_next + poset_agg / poset_cnt.clamp(min=1.0))

        # 3. ts -> fn (separate forward cons_in and backward prod_out pools)
        cons_sum = torch.zeros_like(h_fn)
        cons_cnt = torch.zeros((n_fn, 1), dtype=h_fn.dtype, device=device)
        if e_cons.shape[1] > 0:
            src_ts, dst_fn = e_cons[0], e_cons[1]
            cons_sum.index_add_(0, dst_fn, h_ts_next[src_ts])
            cons_cnt.index_add_(0, dst_fn, torch.ones((dst_fn.shape[0], 1), dtype=h_fn.dtype, device=device))
        cons_mean = cons_sum / cons_cnt.clamp(min=1.0)

        prod_sum = torch.zeros_like(h_fn)
        prod_cnt = torch.zeros((n_fn, 1), dtype=h_fn.dtype, device=device)
        if e_prod.shape[1] > 0:
            src_fn, dst_ts = e_prod[0], e_prod[1]
            prod_sum.index_add_(0, src_fn, h_ts_next[dst_ts])
            prod_cnt.index_add_(0, src_fn, torch.ones((src_fn.shape[0], 1), dtype=h_fn.dtype, device=device))
        prod_mean = prod_sum / prod_cnt.clamp(min=1.0)

        h_fn_next = self.fn_norm(h_fn + self.ts_to_fn(torch.cat([h_fn, cons_mean, prod_mean], dim=-1)))
        return h_fn_next, h_ts_next


class BipartiteAStarGNN(nn.Module):
    """Inductive Heterogeneous Bipartite A*Net GNN with history GRU and dual heads."""

    def __init__(
        self,
        feat_dim: int = 256,
        d_model: int = 128,
        n_enc_layers: int = 2,
        n_prop_hops: int = 3,
        top_k: Optional[int] = 16,
        use_poset: bool = True,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.n_enc_layers = n_enc_layers
        self.n_prop_hops = n_prop_hops
        self.top_k = top_k
        self.use_poset = bool(use_poset)

        self.fn_proj = nn.Sequential(
            nn.Linear(feat_dim + 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.ts_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.enc_layers = nn.ModuleList(
            [BipartiteEncoderLayer(d_model) for _ in range(n_enc_layers)]
        )

        # Query context & A*Net priority gate
        self.w_q = nn.Linear(feat_dim + 2 * d_model, d_model)
        self.u_q = nn.Linear(d_model, d_model)
        self.u_ts = nn.Linear(d_model, d_model)
        self.u_fn = nn.Linear(d_model, d_model)

        # History GRU over visited fn embeddings
        self.gru = nn.GRUCell(d_model, d_model)

        # Candidate pointer scorer + pairwise structural features
        self.mlp_ptr = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.w_cand = nn.Linear(d_model, d_model)
        pair_dim = 2 * (1 + n_prop_hops) + 5
        self.mlp_pair = nn.Sequential(
            nn.Linear(pair_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Cost-to-go heuristic head
        dist_in_dim = d_model * 3 + 4 * (1 + n_prop_hops) + 2
        self.mlp_dist = nn.Sequential(
            nn.Linear(dist_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def encode_graph(self, gt: GraphTensors) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes static graph structure inductively into H_fn [N_fn, d] and H_ts [N_ts, d]."""
        h_fn = self.fn_proj(torch.cat([gt.fn_x, gt.fn_deg_feat], dim=-1))
        h_ts = self.ts_proj(gt.ts_x)
        e_poset = (
            gt.e_poset
            if self.use_poset
            else torch.zeros((2, 0), dtype=torch.long, device=gt.device)
        )
        for layer in self.enc_layers:
            h_fn, h_ts = layer(h_fn, h_ts, gt.e_prod, gt.e_cons, e_poset)
        return h_fn, h_ts

    def compute_query_ctx(
        self,
        h_fn: torch.Tensor,
        cur_idx: torch.Tensor,
        end_idx: torch.Tensor,
        focus_vec: torch.Tensor,
    ) -> torch.Tensor:
        return F.gelu(self.w_q(torch.cat([focus_vec, h_fn[cur_idx], h_fn[end_idx]], dim=-1)))

    def propagate_potentials(
        self,
        gt: GraphTensors,
        h_fn: torch.Tensor,
        h_ts: torch.Tensor,
        cur_idx: torch.Tensor,
        end_idx: torch.Tensor,
        focus_vec: torch.Tensor,
        has_clause: torch.Tensor,
        top_k_override: Optional[int] = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs batched A*Net priority-gated backward potential propagation through the bipartite graph.
        Returns (psi_feats [B, N_fn, 1+L], phi_feats [B, N_fn, 1+L], q_ctx [B, d]).
        """
        bsz = cur_idx.shape[0]
        device = h_fn.device
        q_ctx = self.compute_query_ctx(h_fn, cur_idx, end_idx, focus_vec)

        # Seed potentials [B, N_fn]
        phi_0 = torch.zeros((bsz, gt.n_fn), dtype=torch.float32, device=device)
        phi_0.scatter_(1, end_idx.unsqueeze(1), 1.0)

        raw_sim = torch.matmul(focus_vec, gt.fn_x.t())  # [B, N_fn]
        if gt.n_fn > 1:
            bg_sim = raw_sim.mean(dim=-1, keepdim=True)
            max_sim = raw_sim.amax(dim=-1, keepdim=True)
            gap = (max_sim - bg_sim).clamp(min=1e-4)
            excess = F.relu(raw_sim - (bg_sim + 0.25 * gap))
            norm_sim = (excess / (0.75 * gap)).clamp(0.0, 1.0)
            sim_focus = torch.where(max_sim > 1e-4, norm_sim, torch.zeros_like(norm_sim))
        else:
            sim_focus = F.relu(raw_sim)
        hc = has_clause.view(bsz, 1)
        psi_0 = hc * sim_focus + (1.0 - hc) * phi_0

        psi_list = [psi_0]
        phi_list = [phi_0]

        if self.n_prop_hops <= 0:
            return torch.stack(psi_list, dim=-1), torch.stack(phi_list, dim=-1), q_ctx

        # Compute priority gate s_edge on e_prod reversed (ts_out -> fn_prod)
        e_prod = gt.e_prod
        n_prod = int(e_prod.shape[1])
        eff_top_k = self.top_k if top_k_override == -1 else top_k_override

        if n_prod > 0:
            prod_fn, prod_ts = e_prod[0], e_prod[1]
            edge_key = self.u_ts(h_ts[prod_ts]) + self.u_fn(h_fn[prod_fn])  # [E_prod, d]
            s_edge = torch.sigmoid(torch.matmul(self.u_q(q_ctx), edge_key.t()) / math.sqrt(self.d_model))

            if eff_top_k is not None and eff_top_k > 0:
                low_mask, high_edges, high_valid = gt.get_prod_hub_groups(eff_top_k)
                keep_mask = low_mask.unsqueeze(0).expand(bsz, -1).clone().to(s_edge.dtype)
                if high_edges.numel() > 0:
                    hub_scores = s_edge[:, high_edges]
                    hub_scores = hub_scores.masked_fill(~high_valid.unsqueeze(0), -1e9)
                    k_eff = min(eff_top_k, high_edges.shape[1])
                    _, topk_pos = torch.topk(hub_scores, k=k_eff, dim=-1)
                    chosen_edges = high_edges.unsqueeze(0).expand(bsz, -1, -1).gather(-1, topk_pos)
                    keep_mask.scatter_(1, chosen_edges.reshape(bsz, -1), 1.0)
                eff_w = keep_mask.detach() * s_edge
            else:
                eff_w = s_edge
        else:
            eff_w = torch.zeros((bsz, 0), dtype=torch.float32, device=device)

        # Pack psi and phi together as [2*B, N_fn] for a single vectorized backward pass per hop
        pot = torch.cat([psi_0, phi_0], dim=0)  # [2B, N_fn]
        double_b = 2 * bsz
        eff_w_2b = torch.cat([eff_w, eff_w], dim=0) if n_prod > 0 else eff_w

        cons_ts = gt.e_cons[0].unsqueeze(0).expand(double_b, -1) if gt.e_cons.shape[1] > 0 else None
        cons_fn = gt.e_cons[1] if gt.e_cons.shape[1] > 0 else None
        pos_sub = (
            gt.e_poset[0].unsqueeze(0).expand(double_b, -1)
            if (self.use_poset and gt.e_poset.shape[1] > 0)
            else None
        )
        pos_sup = (
            gt.e_poset[1]
            if (self.use_poset and gt.e_poset.shape[1] > 0)
            else None
        )
        prod_fn_2b = gt.e_prod[0].unsqueeze(0).expand(double_b, -1) if n_prod > 0 else None
        prod_ts = gt.e_prod[1] if n_prod > 0 else None

        for _ in range(self.n_prop_hops):
            # 1. fn_cons -> ts_in (backward across e_cons: ts_in -> fn_cons)
            ts_pot = torch.zeros((double_b, gt.n_ts), dtype=pot.dtype, device=device)
            if cons_ts is not None and cons_fn is not None:
                ts_pot = torch.scatter_reduce(
                    ts_pot, 1, cons_ts, pot[:, cons_fn], reduce="amax", include_self=False
                )

            # 2. ts_super -> ts_sub (backward across e_poset, 2 micro-steps)
            if pos_sub is not None and pos_sup is not None:
                for _ in range(2):
                    ts_from_sup = torch.scatter_reduce(
                        torch.zeros_like(ts_pot), 1, pos_sub, 0.95 * ts_pot[:, pos_sup], reduce="amax", include_self=False
                    )
                    ts_pot = torch.maximum(ts_pot, ts_from_sup)

            # 3. ts_out -> fn_prod (backward across e_prod weighted by eff_w = keep_mask * s_edge)
            next_pot = torch.zeros_like(pot)
            if prod_fn_2b is not None and prod_ts is not None:
                edge_msg = ts_pot[:, prod_ts] * eff_w_2b
                next_pot = torch.scatter_reduce(
                    next_pot, 1, prod_fn_2b, edge_msg, reduce="amax", include_self=False
                )

            pot = next_pot
            psi_list.append(pot[:bsz])
            phi_list.append(pot[bsz:])

        return torch.stack(psi_list, dim=-1), torch.stack(phi_list, dim=-1), q_ctx

    def score_and_predict_one(
        self,
        gt: GraphTensors,
        h_fn: torch.Tensor,
        cur_idx: int,
        end_idx: int,
        cand_idx: torch.Tensor,
        s_t: torch.Tensor,
        q_ctx: torch.Tensor,
        psi_b: torch.Tensor,
        phi_b: torch.Tensor,
        focus_vec: torch.Tensor,
        has_clause_val: float,
        rem_clauses_norm: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scores candidate next nodes [C] and predicts scalar distance-to-go >= 0 for one state."""
        device = h_fn.device
        h_cur = h_fn[cur_idx]
        h_end = h_fn[end_idx]

        if cand_idx.numel() == 0:
            empty_logits = torch.zeros((0,), dtype=torch.float32, device=device)
            max_cand_psi = torch.zeros_like(psi_b[cur_idx])
            max_cand_phi = torch.zeros_like(phi_b[cur_idx])
        else:
            q_ptr = self.mlp_ptr(torch.cat([h_cur, s_t, h_end, q_ctx], dim=-1))  # [d]
            cand_keys = self.w_cand(h_fn[cand_idx])  # [C, d]
            ptr_logits = torch.matmul(cand_keys, q_ptr) / math.sqrt(self.d_model)  # [C]

            psi_c = psi_b[cand_idx]  # [C, 1+L]
            phi_c = phi_b[cand_idx]  # [C, 1+L]
            c_fn_x = gt.fn_x[cand_idx]  # [C, F]
            sim_focus = torch.matmul(c_fn_x, focus_vec).unsqueeze(-1)  # [C, 1]
            sim_end = torch.matmul(c_fn_x, gt.fn_x[end_idx]).unsqueeze(-1)  # [C, 1]
            is_end = (cand_idx == end_idx).to(torch.float32).unsqueeze(-1)  # [C, 1]
            hc_col = torch.full((cand_idx.shape[0], 1), has_clause_val, dtype=torch.float32, device=device)
            rc_col = torch.full((cand_idx.shape[0], 1), rem_clauses_norm, dtype=torch.float32, device=device)

            pair_feats = torch.cat(
                [psi_c, phi_c, sim_focus, sim_end, is_end, hc_col, rc_col], dim=-1
            )
            pair_logits = self.mlp_pair(pair_feats).squeeze(-1)  # [C]
            empty_logits = ptr_logits + pair_logits

            max_cand_psi = psi_c.amax(dim=0)
            max_cand_phi = phi_c.amax(dim=0)

        dist_in = torch.cat(
            [
                h_cur,
                s_t,
                h_end,
                psi_b[cur_idx],
                phi_b[cur_idx],
                max_cand_psi,
                max_cand_phi,
                torch.tensor([has_clause_val, rem_clauses_norm], dtype=torch.float32, device=device),
            ],
            dim=-1,
        )
        pred_dist = F.softplus(self.mlp_dist(dist_in)).squeeze(-1)
        return empty_logits, pred_dist

    def score_and_predict_batch(
        self,
        gt: GraphTensors,
        h_fn: torch.Tensor,
        cur_idx: torch.Tensor,
        end_idx: torch.Tensor,
        s_t: torch.Tensor,
        q_ctx: torch.Tensor,
        psi: torch.Tensor,
        phi: torch.Tensor,
        focus_vec: torch.Tensor,
        has_clause: torch.Tensor,
        rem_clauses_norm: torch.Tensor,
        cand_step: torch.Tensor,
        cand_node: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized scoring over flattened [M] candidates across [B] steps."""
        bsz = cur_idx.shape[0]
        device = h_fn.device
        prop_dim = psi.shape[-1]

        if cand_node.numel() > 0:
            q_ptr = self.mlp_ptr(torch.cat([h_fn[cur_idx], s_t, h_fn[end_idx], q_ctx], dim=-1))
            cand_keys = self.w_cand(h_fn[cand_node])
            ptr_logits = (cand_keys * q_ptr[cand_step]).sum(dim=-1) / math.sqrt(self.d_model)

            psi_c = psi[cand_step, cand_node]
            phi_c = phi[cand_step, cand_node]
            c_fn_x = gt.fn_x[cand_node]
            sim_focus = (c_fn_x * focus_vec[cand_step]).sum(dim=-1, keepdim=True)
            sim_end = (c_fn_x * gt.fn_x[end_idx[cand_step]]).sum(dim=-1, keepdim=True)
            is_end = (cand_node == end_idx[cand_step]).to(torch.float32).unsqueeze(-1)
            pair_feats = torch.cat(
                [
                    psi_c,
                    phi_c,
                    sim_focus,
                    sim_end,
                    is_end,
                    has_clause[cand_step].unsqueeze(-1),
                    rem_clauses_norm[cand_step].unsqueeze(-1),
                ],
                dim=-1,
            )
            logits = ptr_logits + self.mlp_pair(pair_feats).squeeze(-1)

            max_cand_psi = torch.scatter_reduce(
                torch.zeros((bsz, prop_dim), dtype=torch.float32, device=device),
                0,
                cand_step.unsqueeze(-1).expand(-1, prop_dim),
                psi_c,
                reduce="amax",
                include_self=False,
            )
            max_cand_phi = torch.scatter_reduce(
                torch.zeros((bsz, prop_dim), dtype=torch.float32, device=device),
                0,
                cand_step.unsqueeze(-1).expand(-1, prop_dim),
                phi_c,
                reduce="amax",
                include_self=False,
            )
        else:
            logits = torch.zeros((0,), dtype=torch.float32, device=device)
            max_cand_psi = torch.zeros((bsz, prop_dim), dtype=torch.float32, device=device)
            max_cand_phi = torch.zeros((bsz, prop_dim), dtype=torch.float32, device=device)

        b_range = torch.arange(bsz, device=device)
        dist_in = torch.cat(
            [
                h_fn[cur_idx],
                s_t,
                h_fn[end_idx],
                psi[b_range, cur_idx],
                phi[b_range, cur_idx],
                max_cand_psi,
                max_cand_phi,
                has_clause.unsqueeze(-1),
                rem_clauses_norm.unsqueeze(-1),
            ],
            dim=-1,
        )
        pred_dist = F.softplus(self.mlp_dist(dist_in)).squeeze(-1)
        return logits, pred_dist


def segmented_multitarget_ce(
    logits: torch.Tensor,
    cand_step: torch.Tensor,
    cand_is_opt: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Computes mean over steps of -log sum_{u in optimal_next} softmax(logits)[u]."""
    device = logits.device
    max_l = torch.scatter_reduce(
        torch.full((batch_size,), -1e9, dtype=logits.dtype, device=device),
        0,
        cand_step,
        logits,
        reduce="amax",
        include_self=True,
    )
    exp_all = torch.exp(logits - max_l[cand_step])
    sum_all = torch.zeros((batch_size,), dtype=logits.dtype, device=device).index_add(0, cand_step, exp_all)
    exp_opt = torch.where(cand_is_opt, exp_all, torch.zeros_like(exp_all))
    sum_opt = torch.zeros((batch_size,), dtype=logits.dtype, device=device).index_add(0, cand_step, exp_opt)
    loss_per_step = torch.log(sum_all.clamp(min=1e-9)) - torch.log(sum_opt.clamp(min=1e-9))
    return loss_per_step.mean()
