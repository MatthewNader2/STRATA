"""STRATA v2.0 Option E choice_scorer_fn adapter powered by BipartiteAStarGNN."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .graph_builder import (
    BipartiteGraph,
    LatticeData,
    build_bipartite,
    build_lattice_from_morphisms,
    build_lattice_from_universe,
    hash_features,
    load_lattice,
)
from .model import BipartiteAStarGNN, GraphTensors, build_graph_tensors, resolve_device
from .search import gnn_beam_search


class GNNChoiceScorer:
    """
    Inductive Option E candidate ranker compatible with STRATA v2.0
    `CategoricalPlanner(..., choice_scorer_fn=...)` and `StrataPipeline(..., choice_scorer_fn=...)`.
    """

    def __init__(
        self,
        model: BipartiteAStarGNN,
        bip: BipartiteGraph,
        gt: GraphTensors,
        temperature: float = 1.0,
    ) -> None:
        self.model = model
        self.bip = bip
        self.gt = gt
        self.temperature = max(float(temperature), 1e-3)
        self.model.eval()
        with torch.no_grad():
            self.h_fn, self.h_ts = self.model.encode_graph(self.gt)
            self._s0 = torch.zeros((self.model.d_model,), dtype=torch.float32, device=self.gt.device)

    @classmethod
    def _load_model(cls, ckpt_path: str, dev: torch.device) -> BipartiteAStarGNN:
        payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = payload["config"]
        model = BipartiteAStarGNN(
            feat_dim=int(cfg["feat_dim"]),
            d_model=int(cfg["d_model"]),
            n_enc_layers=int(cfg["n_enc_layers"]),
            n_prop_hops=int(cfg["n_prop_hops"]),
            top_k=cfg.get("top_k", 16),
        ).to(dev)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        return model

    @classmethod
    def from_lattice_data(
        cls,
        data: LatticeData,
        ckpt_path: str,
        device: str = "auto",
        temperature: float = 1.0,
    ) -> "GNNChoiceScorer":
        dev = resolve_device(device)
        model = cls._load_model(ckpt_path, dev)
        bip = build_bipartite(data, domains=None, feat_dim=model.feat_dim)
        gt = build_graph_tensors(bip, top_k=model.top_k, device=dev)
        return cls(model=model, bip=bip, gt=gt, temperature=temperature)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
        db_path: str = "modules/universe.db",
        modules_dir: Optional[str] = "modules",
        device: str = "auto",
        temperature: float = 1.0,
    ) -> "GNNChoiceScorer":
        data = load_lattice(db_path=db_path, modules_dir=modules_dir)
        return cls.from_lattice_data(data, ckpt_path, device=device, temperature=temperature)

    @classmethod
    def from_compiled_universe(
        cls,
        compiled: Any,
        ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
        device: str = "auto",
        temperature: float = 1.0,
    ) -> "GNNChoiceScorer":
        data = build_lattice_from_universe(compiled)
        return cls.from_lattice_data(data, ckpt_path, device=device, temperature=temperature)

    @classmethod
    def from_morphisms(
        cls,
        morphisms: Sequence[Any],
        lattice: Any,
        ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
        device: str = "auto",
        temperature: float = 1.0,
    ) -> "GNNChoiceScorer":
        data = build_lattice_from_morphisms(morphisms, lattice)
        return cls.from_lattice_data(data, ckpt_path, device=device, temperature=temperature)

    @torch.no_grad()
    def __call__(
        self,
        intent: str,
        cand_ids: List[str],
        *,
        prev_morphism_id: Optional[str] = None,
        goal_hint: Optional[str] = None,
    ) -> List[float]:
        """Scores candidate morphism_ids for `intent`, returning probabilities in (0, 1]."""
        if not cand_ids:
            return []
        known_positions: List[int] = []
        known_indices: List[int] = []
        for pos, cid in enumerate(cand_ids):
            idx = self.bip.fn_to_idx.get(cid)
            if idx is not None:
                known_positions.append(pos)
                known_indices.append(idx)

        n_total = len(cand_ids)
        if not known_indices:
            u_prob = 1.0 / float(n_total)
            return [u_prob] * n_total

        dev = self.gt.device
        focus_np = hash_features(intent or "", dim=self.model.feat_dim)
        focus_vec = torch.from_numpy(focus_np).to(device=dev, dtype=torch.float32)

        cand_tensor = torch.tensor(known_indices, dtype=torch.long, device=dev)
        sims = torch.matmul(self.gt.fn_x[cand_tensor], focus_vec)
        best_cand_idx = known_indices[int(torch.argmax(sims).item())]

        prev_idx = self.bip.fn_to_idx.get(prev_morphism_id) if prev_morphism_id else None
        if prev_idx is not None:
            anchor_idx = prev_idx
            if goal_hint:
                goal_np = hash_features(goal_hint, dim=self.model.feat_dim)
                goal_vec = torch.from_numpy(goal_np).to(device=dev, dtype=torch.float32)
                g_sims = torch.matmul(self.gt.fn_x[cand_tensor], goal_vec)
                end_idx = known_indices[int(torch.argmax(g_sims).item())]
            else:
                end_idx = best_cand_idx
        else:
            anchor_idx = best_cand_idx
            end_idx = best_cand_idx

        cur_t = torch.tensor([anchor_idx], dtype=torch.long, device=dev)
        end_t = torch.tensor([end_idx], dtype=torch.long, device=dev)
        hc_t = torch.tensor([1.0], dtype=torch.float32, device=dev)
        psi_b, phi_b, q_ctx_b = self.model.propagate_potentials(
            self.gt,
            self.h_fn,
            self.h_ts,
            cur_t,
            end_t,
            focus_vec.unsqueeze(0),
            hc_t,
        )
        s_t = self.model.gru(self.h_fn[cur_t], self._s0.unsqueeze(0)).squeeze(0)
        logits, _ = self.model.score_and_predict_one(
            gt=self.gt,
            h_fn=self.h_fn,
            cur_idx=anchor_idx,
            end_idx=end_idx,
            cand_idx=cand_tensor,
            s_t=s_t,
            q_ctx=q_ctx_b[0],
            psi_b=psi_b[0],
            phi_b=phi_b[0],
            focus_vec=focus_vec,
            has_clause_val=1.0,
            rem_clauses_norm=1.0,
        )
        probs_known = F.softmax(logits / self.temperature, dim=-1).clamp(min=1e-6, max=1.0).cpu().tolist()

        out: List[float] = [1e-4] * n_total
        for pos, p in zip(known_positions, probs_known):
            out[pos] = float(p)
        total = sum(out)
        if total > 0.0:
            out = [max(1e-6, min(1.0, x / total)) for x in out]
        return out

    @torch.no_grad()
    def complete_path(
        self,
        start_morphism_id: str,
        end_morphism_id: str,
        prompt_text: str,
        *,
        beam_width: int = 6,
        max_steps: int = 6,
    ) -> List[str]:
        """Run graph-native BipartiteAStarGNN beam search between endpoints and return intermediate morphism IDs."""
        path, _ = gnn_beam_search(
            self.model,
            self.gt,
            self.bip,
            start=start_morphism_id,
            end=end_morphism_id,
            prompt_text=prompt_text,
            beam_width=beam_width,
            max_steps=max_steps,
            h_cache=(self.h_fn, self.h_ts),
        )
        if len(path) >= 3 and path[0] == start_morphism_id and path[-1] == end_morphism_id:
            return list(path[1:-1])
        return []


def build_gnn_pipeline(
    ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
    db_path: str = "modules/universe.db",
    modules_dir: Optional[str] = "modules",
    device: str = "auto",
    temperature: float = 1.0,
    **pipeline_kwargs: Any,
) -> Any:
    """Constructs a live StrataPipeline wired with GNNChoiceScorer on Schema v7."""
    from strata_pipeline import StrataPipeline
    from universe_db import ensure_universe_compiled, load_compiled_universe

    if modules_dir:
        ensure_universe_compiled(modules_dir=modules_dir, db_path=db_path)
    compiled = load_compiled_universe(db_path)
    scorer = GNNChoiceScorer.from_compiled_universe(
        compiled, ckpt_path=ckpt_path, device=device, temperature=temperature
    )
    return StrataPipeline.from_compiled_universe(
        compiled, choice_scorer_fn=scorer, **pipeline_kwargs
    )

