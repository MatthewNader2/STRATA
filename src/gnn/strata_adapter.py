"""STRATA v2.0 Option E choice_scorer_fn adapter powered by BipartiteAStarGNN."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .features import FeatureEncoder, HashFeatureEncoder, build_feature_encoder
from .graph_builder import (
    BipartiteGraph,
    LatticeData,
    build_bipartite,
    build_lattice_from_morphisms,
    build_lattice_from_universe,
    load_lattice,
)
from .model import BipartiteAStarGNN, GraphTensors, build_graph_tensors, resolve_device
from .search import gnn_beam_search

_VALID_MODES = {"fast", "full"}


class GNNChoiceScorer:
    """
    Inductive Option E candidate ranker compatible with STRATA v2.0
    `CategoricalPlanner(..., choice_scorer_fn=...)` and `StrataPipeline(..., choice_scorer_fn=...)`.

    Supports:
    - `mode="fast"`: reuses precomputed static bipartite encoder embeddings (sub-ms scoring).
    - `mode="full"`: additionally runs query-conditioned A*Net potential propagation per call.
    - Trajectory-aware `score_step(...)` / `observe_selection(...)` / `reset()`.
    """

    def __init__(
        self,
        model: BipartiteAStarGNN,
        bip: BipartiteGraph,
        gt: GraphTensors,
        temperature: float = 1.0,
        mode: str = "fast",
        encoder: Optional[FeatureEncoder] = None,
    ) -> None:
        eff_mode = str(mode or "fast").strip().lower()
        if eff_mode not in _VALID_MODES:
            raise ValueError(f"Unknown GNNChoiceScorer mode={mode!r}; expected 'fast' or 'full'.")

        self.model = model
        self.bip = bip
        self.gt = gt
        self.temperature = max(float(temperature), 1e-3)
        self.mode = eff_mode
        self.encoder: FeatureEncoder = (
            encoder if encoder is not None else HashFeatureEncoder(dim=int(model.feat_dim))
        )
        self.model.eval()
        with torch.no_grad():
            self.h_fn, self.h_ts = self.model.encode_graph(self.gt)
            self._s0 = torch.zeros((self.model.d_model,), dtype=torch.float32, device=self.gt.device)
            self._zero_psi = torch.zeros(
                (self.gt.n_fn, 1 + self.model.n_prop_hops),
                dtype=torch.float32,
                device=self.gt.device,
            )
            self._zero_phi = torch.zeros_like(self._zero_psi)
        self._last_morphism_id: Optional[str] = None
        self._state: torch.Tensor = self._s0.clone()

    def reset(self) -> None:
        """Resets tracked trajectory history to the initial zero state."""
        self._last_morphism_id = None
        self._state = self._s0.clone()

    @torch.no_grad()
    def observe_selection(self, morphism_id: str) -> None:
        """Advances trajectory GRU state after a morphism has been chosen."""
        idx = self.bip.fn_to_idx.get(morphism_id)
        if idx is None:
            return
        self._last_morphism_id = morphism_id
        self._state = self.model.gru(
            self.h_fn[idx].unsqueeze(0), self._state.unsqueeze(0)
        ).squeeze(0)

    @classmethod
    def _load_model(cls, ckpt_path: str, dev: torch.device) -> Tuple[BipartiteAStarGNN, Dict[str, Any]]:
        payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = dict(payload["config"])
        model = BipartiteAStarGNN(
            feat_dim=int(cfg["feat_dim"]),
            d_model=int(cfg["d_model"]),
            n_enc_layers=int(cfg["n_enc_layers"]),
            n_prop_hops=int(cfg["n_prop_hops"]),
            top_k=cfg.get("top_k", 16),
            use_poset=bool(cfg.get("use_poset", True)),
        ).to(dev)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        return model, cfg

    @classmethod
    def from_lattice_data(
        cls,
        data: LatticeData,
        ckpt_path: str,
        device: str = "auto",
        temperature: float = 1.0,
        mode: str = "fast",
        encoder: Optional[FeatureEncoder] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        cache_db_path: Optional[str] = None,
    ) -> "GNNChoiceScorer":
        dev = resolve_device(device)
        model, cfg = cls._load_model(ckpt_path, dev)
        eff_encoder = (
            encoder
            if encoder is not None
            else build_feature_encoder(
                encoder_type=str(cfg.get("encoder_type", "hash")),
                feat_dim=int(cfg["feat_dim"]),
                embedder_model=cfg.get("embedder_model"),
                embed_fn=embed_fn,
                device=device,
                cache_db_path=cache_db_path,
                hash_dim=int(cfg.get("hash_dim", 256)),
                dense_weight=float(cfg.get("dense_weight", 0.75)),
            )
        )
        bip = build_bipartite(data, domains=None, feat_dim=model.feat_dim, encoder=eff_encoder)
        gt = build_graph_tensors(bip, top_k=model.top_k, device=dev)
        return cls(
            model=model,
            bip=bip,
            gt=gt,
            temperature=temperature,
            mode=mode,
            encoder=eff_encoder,
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
        db_path: str = "modules/universe.db",
        modules_dir: Optional[str] = "modules",
        device: str = "auto",
        temperature: float = 1.0,
        mode: str = "fast",
        encoder: Optional[FeatureEncoder] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        cache_db_path: Optional[str] = None,
    ) -> "GNNChoiceScorer":
        data = load_lattice(db_path=db_path, modules_dir=modules_dir)
        return cls.from_lattice_data(
            data,
            ckpt_path,
            device=device,
            temperature=temperature,
            mode=mode,
            encoder=encoder,
            embed_fn=embed_fn,
            cache_db_path=cache_db_path,
        )

    @classmethod
    def from_compiled_universe(
        cls,
        compiled: Any,
        ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
        device: str = "auto",
        temperature: float = 1.0,
        mode: str = "fast",
        encoder: Optional[FeatureEncoder] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        cache_db_path: Optional[str] = None,
    ) -> "GNNChoiceScorer":
        data = build_lattice_from_universe(compiled)
        return cls.from_lattice_data(
            data,
            ckpt_path,
            device=device,
            temperature=temperature,
            mode=mode,
            encoder=encoder,
            embed_fn=embed_fn,
            cache_db_path=cache_db_path,
        )

    @classmethod
    def from_morphisms(
        cls,
        morphisms: Sequence[Any],
        lattice: Any,
        ckpt_path: str = "models/gnn/bipartite_astar_gnn.pt",
        device: str = "auto",
        temperature: float = 1.0,
        mode: str = "fast",
        encoder: Optional[FeatureEncoder] = None,
        embed_fn: Optional[Callable[..., List[List[float]]]] = None,
        cache_db_path: Optional[str] = None,
    ) -> "GNNChoiceScorer":
        data = build_lattice_from_morphisms(morphisms, lattice)
        return cls.from_lattice_data(
            data,
            ckpt_path,
            device=device,
            temperature=temperature,
            mode=mode,
            encoder=encoder,
            embed_fn=embed_fn,
            cache_db_path=cache_db_path,
        )

    @torch.no_grad()
    def score_step(
        self,
        intent: str,
        cand_ids: List[str],
        *,
        prev_morphism_id: Optional[str] = None,
        goal_hint: Optional[str] = None,
        reset_history: bool = False,
    ) -> List[float]:
        """Scores candidate morphism_ids conditioned on optional trajectory history and goal hint."""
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
        focus_np = self.encoder.encode_one(intent or "", mode="query")
        focus_vec = torch.from_numpy(focus_np).to(device=dev, dtype=torch.float32)
        cand_tensor = torch.tensor(known_indices, dtype=torch.long, device=dev)

        prev_idx = self.bip.fn_to_idx.get(prev_morphism_id) if prev_morphism_id else None
        last_idx = self.bip.fn_to_idx.get(self._last_morphism_id) if self._last_morphism_id else None

        if prev_idx is not None:
            cur_idx = prev_idx
            base_s = self._s0 if reset_history else self._state
            s_t = self.model.gru(
                self.h_fn[cur_idx].unsqueeze(0), base_s.unsqueeze(0)
            ).squeeze(0)
        elif not reset_history and last_idx is not None:
            cur_idx = last_idx
            s_t = self._state
        else:
            sims = torch.matmul(self.gt.fn_x[cand_tensor], focus_vec)
            anchor_local = int(torch.argmax(sims).item())
            cur_idx = known_indices[anchor_local]
            s_t = self.model.gru(
                self.h_fn[cur_idx].unsqueeze(0), self._s0.unsqueeze(0)
            ).squeeze(0)

        if goal_hint:
            exact_goal = self.bip.fn_to_idx.get(goal_hint)
            if exact_goal is not None:
                end_idx = exact_goal
            else:
                goal_np = self.encoder.encode_one(goal_hint, mode="query")
                goal_vec = torch.from_numpy(goal_np).to(device=dev, dtype=torch.float32)
                goal_sims = torch.matmul(self.gt.fn_x, goal_vec)
                end_idx = int(torch.argmax(goal_sims).item())
        else:
            end_idx = cur_idx

        cur_t = torch.tensor([cur_idx], dtype=torch.long, device=dev)
        end_t = torch.tensor([end_idx], dtype=torch.long, device=dev)

        if self.mode == "fast":
            q_ctx = self.model.compute_query_ctx(
                self.h_fn, cur_t, end_t, focus_vec.unsqueeze(0)
            )[0]
            psi_b = self._zero_psi
            phi_b = self._zero_phi
        else:
            hc_t = torch.tensor([1.0], dtype=torch.float32, device=dev)
            psi_all, phi_all, q_ctx_all = self.model.propagate_potentials(
                self.gt,
                self.h_fn,
                self.h_ts,
                cur_t,
                end_t,
                focus_vec.unsqueeze(0),
                hc_t,
            )
            psi_b = psi_all[0]
            phi_b = phi_all[0]
            q_ctx = q_ctx_all[0]

        logits, _ = self.model.score_and_predict_one(
            gt=self.gt,
            h_fn=self.h_fn,
            cur_idx=cur_idx,
            end_idx=end_idx,
            cand_idx=cand_tensor,
            s_t=s_t,
            q_ctx=q_ctx,
            psi_b=psi_b,
            phi_b=phi_b,
            focus_vec=focus_vec,
            has_clause_val=1.0,
            rem_clauses_norm=1.0,
        )
        probs_known = (
            F.softmax(logits / self.temperature, dim=-1)
            .clamp(min=1e-6, max=1.0)
            .cpu()
            .tolist()
        )

        out: List[float] = [1e-4] * n_total
        for pos, p in zip(known_positions, probs_known):
            out[pos] = float(p)
        total = sum(out)
        if total > 0.0:
            out = [max(1e-6, min(1.0, x / total)) for x in out]
        return out

    @torch.no_grad()
    def __call__(
        self,
        intent: str,
        cand_ids: List[str],
        *,
        prev_morphism_id: Optional[str] = None,
        goal_hint: Optional[str] = None,
    ) -> List[float]:
        """Stateless Option E callback compatible with CategoricalPlanner choice_cache."""
        return self.score_step(
            intent,
            cand_ids,
            prev_morphism_id=prev_morphism_id,
            goal_hint=goal_hint,
            reset_history=True,
        )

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
            encoder=self.encoder,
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
    mode: str = "fast",
    encoder: Optional[FeatureEncoder] = None,
    embed_fn: Optional[Callable[..., List[List[float]]]] = None,
    cache_db_path: Optional[str] = None,
    **pipeline_kwargs: Any,
) -> Any:
    """Constructs a live StrataPipeline wired with GNNChoiceScorer on Schema v7."""
    from strata_pipeline import StrataPipeline
    from universe_db import ensure_universe_compiled, load_compiled_universe

    if modules_dir:
        ensure_universe_compiled(modules_dir=modules_dir, db_path=db_path)
    compiled = load_compiled_universe(db_path)
    scorer = GNNChoiceScorer.from_compiled_universe(
        compiled,
        ckpt_path=ckpt_path,
        device=device,
        temperature=temperature,
        mode=mode,
        encoder=encoder,
        embed_fn=embed_fn,
        cache_db_path=cache_db_path,
    )
    return StrataPipeline.from_compiled_universe(
        compiled, choice_scorer_fn=scorer, **pipeline_kwargs
    )
