"""Unit and overfit tests for the pure-PyTorch BipartiteAStarGNN model on Schema v7."""

from __future__ import annotations

import sys
import unittest
from collections import deque
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.dataset import HELD_OUT, generate_dataset
from experiments.gnn.graph_builder import build_bipartite, load_lattice
from experiments.gnn.model import BipartiteAStarGNN, build_graph_tensors
from experiments.gnn.search import gnn_beam_search
from experiments.gnn.train import _run_trajectory_batch, prepare_trajectories


class TestGnnModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_lattice(
            db_path=str(PROJECT_ROOT / "modules" / "universe.db"),
            modules_dir=str(PROJECT_ROOT / "modules"),
        )
        cls.full_bip = build_bipartite(cls.data, domains=None)
        train_domains = set(cls.data.fn_domain.values()) - HELD_OUT
        cls.train_bip = build_bipartite(cls.data, domains=train_domains)

    def test_poset_cross_domain_bridge(self) -> None:
        bip = self.full_bip
        src_key = ("audio_waveform", "audio::clipped")
        dst_key = ("ndarray", "any")
        self.assertIn(src_key, bip.ts_to_idx)
        self.assertIn(dst_key, bip.ts_to_idx)
        src_idx = bip.ts_to_idx[src_key]
        dst_idx = bip.ts_to_idx[dst_key]

        adj = {}
        for u, v in zip(bip.e_poset[0].tolist(), bip.e_poset[1].tolist()):
            adj.setdefault(u, []).append(v)

        q = deque([(src_idx, 0)])
        seen = {src_idx}
        found_hops = None
        while q:
            cur, d = q.popleft()
            if cur == dst_idx:
                found_hops = d
                break
            if d < 2:
                for nxt in adj.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, d + 1))

        self.assertIsNotNone(found_hops)
        self.assertLessEqual(found_hops, 2)

    def test_topk_priority_gate_gradients(self) -> None:
        torch.manual_seed(0)
        gt = build_graph_tensors(self.full_bip, top_k=8)
        model = BipartiteAStarGNN(feat_dim=256, d_model=64, n_enc_layers=2, n_prop_hops=2, top_k=8)
        h_fn, h_ts = model.encode_graph(gt)

        bsz = 4
        cur_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        end_idx = torch.tensor([10, 20, 30, 40], dtype=torch.long)
        focus_vec = gt.fn_x[end_idx]
        has_clause = torch.ones(bsz, dtype=torch.float32)

        psi, phi, _ = model.propagate_potentials(
            gt, h_fn, h_ts, cur_idx, end_idx, focus_vec, has_clause
        )
        loss = psi.sum() + phi.sum()
        loss.backward()

        for layer_name, param in (
            ("u_q", model.u_q.weight),
            ("u_ts", model.u_ts.weight),
            ("u_fn", model.u_fn.weight),
        ):
            self.assertIsNotNone(param.grad, f"{layer_name} grad is None")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, f"{layer_name} grad is zero")

    def test_zero_shot_graph_size_invariance(self) -> None:
        torch.manual_seed(0)
        model = BipartiteAStarGNN(feat_dim=256, d_model=64, n_enc_layers=2, n_prop_hops=2, top_k=16)
        model.eval()

        train_gt = build_graph_tensors(self.train_bip, top_k=16)
        full_gt = build_graph_tensors(self.full_bip, top_k=16)

        with torch.no_grad():
            h_tr_fn, h_tr_ts = model.encode_graph(train_gt)
            self.assertEqual(h_tr_fn.shape, (len(self.train_bip.fn_nodes), 64))
            self.assertEqual(h_tr_ts.shape, (len(self.train_bip.ts_nodes), 64))
            psi_tr, phi_tr, _ = model.propagate_potentials(
                train_gt, h_tr_fn, h_tr_ts,
                torch.tensor([0]), torch.tensor([1]), train_gt.fn_x[[1]], torch.tensor([0.0])
            )
            self.assertEqual(psi_tr.shape, (1, len(self.train_bip.fn_nodes), 3))
            self.assertEqual(phi_tr.shape, (1, len(self.train_bip.fn_nodes), 3))

            h_fu_fn, h_fu_ts = model.encode_graph(full_gt)
            self.assertEqual(h_fu_fn.shape, (len(self.full_bip.fn_nodes), 64))
            self.assertEqual(h_fu_ts.shape, (len(self.full_bip.ts_nodes), 64))
            psi_fu, phi_fu, _ = model.propagate_potentials(
                full_gt, h_fu_fn, h_fu_ts,
                torch.tensor([0]), torch.tensor([1]), full_gt.fn_x[[1]], torch.tensor([0.0])
            )
            self.assertEqual(psi_fu.shape, (1, len(self.full_bip.fn_nodes), 3))
            self.assertEqual(phi_fu.shape, (1, len(self.full_bip.fn_nodes), 3))

    def test_overfit_tiny_silent_bridge_batch(self) -> None:
        torch.manual_seed(0)
        splits, _ = generate_dataset(self.data, n_train=120, n_val=0, n_test=0, seed=42)
        all_recs = splits["train"]
        non_shortcut = [
            r for r in all_recs if r["end"] not in self.train_bip.fn_adj.get(r["start"], ())
        ]
        bridge_recs = [r for r in non_shortcut if len(r["path"]) - 2 > len(r["required"])]
        if len(bridge_recs) < 3:
            bridge_recs = [r for r in all_recs if len(r["path"]) - 2 > len(r["required"])]
        non_bridge_recs = [r for r in non_shortcut if len(r["path"]) - 2 <= len(r["required"])]
        if len(non_bridge_recs) < 3:
            non_bridge_recs = [r for r in all_recs if len(r["path"]) - 2 <= len(r["required"])]
        self.assertGreaterEqual(len(bridge_recs), 2)
        tiny_recs = bridge_recs[:3] + non_bridge_recs[:3]

        gt = build_graph_tensors(self.train_bip, top_k=16)
        trajs = prepare_trajectories(tiny_recs, self.train_bip, gt, feat_dim=256)
        model = BipartiteAStarGNN(feat_dim=256, d_model=64, n_enc_layers=2, n_prop_hops=3, top_k=16)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)

        init_loss = None
        final_loss = None
        for _ in range(30):
            model.train()
            opt.zero_grad()
            loss, _, _, _, _ = _run_trajectory_batch(model, gt, trajs)
            if init_loss is None:
                init_loss = float(loss.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            final_loss = float(loss.item())

        self.assertIsNotNone(init_loss)
        self.assertIsNotNone(final_loss)
        self.assertLess(final_loss, 0.5 * init_loss)

        model.eval()
        h_cache = model.encode_graph(gt)
        solved = 0
        for rec in tiny_recs:
            pred_path, _ = gnn_beam_search(
                model, gt, self.train_bip, rec["start"], rec["end"],
                rec.get("prompt_text", ""), beam_width=6, alpha_h=0.25, h_cache=h_cache
            )
            if pred_path[0] == rec["start"] and pred_path[-1] == rec["end"]:
                pos = -1
                ok = True
                for req in rec["required"]:
                    if req not in pred_path[pos + 1 :]:
                        ok = False
                        break
                    pos = pred_path.index(req, pos + 1)
                if ok and all(v in self.train_bip.fn_adj[u] for u, v in zip(pred_path[:-1], pred_path[1:])):
                    solved += 1
        self.assertGreaterEqual(solved, 5)


if __name__ == "__main__":
    unittest.main()
