"""Unit and integration tests for Milestone 4 pluggable encoders, fast/trajectory-aware GNNChoiceScorer, and blind SDKs."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np
import pytest

torch = pytest.importorskip("torch")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coercion_graph import CarrierLattice
from experiments.gnn.features import (
    DenseFeatureEncoder,
    HashFeatureEncoder,
    HybridFeatureEncoder,
    build_feature_encoder,
)
from experiments.gnn.graph_builder import build_bipartite, build_lattice_from_morphisms
from experiments.gnn.model import (
    BipartiteAStarGNN,
    GraphTensors,
    advance_clause_idx,
    build_graph_tensors,
    compute_clause_thresholds,
)
from experiments.gnn.search import cosine_beam_search, gnn_beam_search, random_beam_search
from experiments.gnn.strata_adapter import GNNChoiceScorer
from schema import ModuleManifest
from universe_db import ensure_universe_compiled, load_compiled_universe


def _make_mock_embedder(dim: int = 32):
    calls = {"count": 0}

    def _embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
        calls["count"] += 1
        out: List[List[float]] = []
        for t in texts:
            digest = hashlib.sha256(f"{mode}:{t}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:4], "little")
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(dim).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            out.append(vec.tolist())
        return out

    return _embed, calls


class TestGnnFeaturesAndAdapter(unittest.TestCase):
    def test_hash_dense_hybrid_encoders_and_sqlite_cache(self) -> None:
        h_enc = HashFeatureEncoder(dim=64)
        hv = h_enc.encode_batch(["blur image", "", "read csv"])
        self.assertEqual(hv.shape, (3, 64))
        self.assertAlmostEqual(float(np.linalg.norm(hv[0])), 1.0, places=4)
        self.assertAlmostEqual(float(np.linalg.norm(hv[1])), 0.0, places=4)

        mock_fn, calls = _make_mock_embedder(dim=32)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_db = str(Path(tmpdir) / "embed_cache.db")
            d_enc = DenseFeatureEncoder(
                embed_fn=mock_fn,
                dim=32,
                model_name="mock_test_embed",
                cache_db_path=cache_db,
            )
            dv1 = d_enc.encode_batch(["gaussian blur", "canny edge"], mode="document")
            self.assertEqual(dv1.shape, (2, 32))
            self.assertEqual(calls["count"], 1)
            self.assertAlmostEqual(float(np.linalg.norm(dv1[0])), 1.0, places=4)

            # Second identical document lookup must hit SQLite cache with zero new embed_fn calls
            dv2 = d_enc.encode_batch(["gaussian blur", "canny edge"], mode="document")
            self.assertEqual(calls["count"], 1)
            np.testing.assert_allclose(dv1, dv2, atol=1e-2)

            hyb = HybridFeatureEncoder(dense=d_enc, hash_dim=64, dense_weight=0.75)
            self.assertEqual(hyb.dim, 96)
            mv = hyb.encode_batch(["gaussian blur", ""], mode="query")
            self.assertEqual(mv.shape, (2, 96))
            self.assertAlmostEqual(float(np.linalg.norm(mv[0])), 1.0, places=4)
            self.assertAlmostEqual(float(np.linalg.norm(mv[1])), 0.0, places=4)

            via_factory = build_feature_encoder(
                encoder_type="hybrid",
                embed_fn=mock_fn,
                cache_db_path=cache_db,
                hash_dim=48,
            )
            self.assertEqual(via_factory.dim, 80)

    def test_bipartite_and_model_accept_custom_encoder(self) -> None:
        mock_fn, _ = _make_mock_embedder(dim=32)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_db = str(Path(tmpdir) / "hyb_cache.db")
            enc = build_feature_encoder(
                encoder_type="hybrid",
                embed_fn=mock_fn,
                cache_db_path=cache_db,
                hash_dim=64,
            )
            self.assertEqual(enc.dim, 96)
            raw = json.loads(
                (PROJECT_ROOT / "benchmarks/fixtures/aetheris/aetheris.json").read_text(encoding="utf-8")
            )
            manifest = ModuleManifest.model_validate(raw)
            lat = CarrierLattice(type_parents={}, state_parents={}, top_types=())
            data = build_lattice_from_morphisms(manifest.morphisms, lat)
            bip = build_bipartite(data, feat_dim=enc.dim, encoder=enc)
            self.assertEqual(bip.fn_features.shape[1], 96)
            self.assertEqual(bip.ts_features.shape[1], 96)

            gt = build_graph_tensors(bip, top_k=16, device="cpu")
            model = BipartiteAStarGNN(feat_dim=96, d_model=48, n_enc_layers=2, n_prop_hops=2, top_k=16)
            h_fn, h_ts = model.encode_graph(gt)
            self.assertTrue(torch.isfinite(h_fn).all().item())
            self.assertTrue(torch.isfinite(h_ts).all().item())

            start = next((u for u, nbrs in bip.fn_adj.items() if nbrs), bip.fn_nodes[0])
            end = bip.fn_adj[start][0] if bip.fn_adj[start] else start
            path, _ = gnn_beam_search(model, gt, bip, start, end, "mount bench", beam_width=3, encoder=enc)
            self.assertTrue(len(path) >= 1)

    def test_choice_scorer_fast_vs_full_and_trajectory_state(self) -> None:
        db_path = str(PROJECT_ROOT / "modules" / "universe.db")
        ensure_universe_compiled(modules_dir=str(PROJECT_ROOT / "modules"), db_path=db_path)
        compiled = load_compiled_universe(db_path)
        ckpt_file = PROJECT_ROOT / "models" / "gnn" / "bipartite_astar_gnn.pt"
        if not ckpt_file.is_file():
            self.skipTest("Trained checkpoint models/gnn/bipartite_astar_gnn.pt not present.")

        fast_sc = GNNChoiceScorer.from_compiled_universe(compiled, ckpt_path=str(ckpt_file), device="cpu", mode="fast")
        full_sc = GNNChoiceScorer.from_compiled_universe(compiled, ckpt_path=str(ckpt_file), device="cpu", mode="full")
        cands = ["CV2_GAUSSIAN_BLUR", "CV2_CANNY", "CV2_CVT_COLOR_BGR2GRAY"]

        p_fast = fast_sc("apply gaussian blur", cands)
        p_full = full_sc("apply gaussian blur", cands)
        self.assertEqual(len(p_fast), 3)
        self.assertEqual(len(p_full), 3)
        self.assertAlmostEqual(sum(p_fast), 1.0, places=4)
        self.assertAlmostEqual(sum(p_full), 1.0, places=4)
        self.assertTrue(all(0.0 < x <= 1.0 for x in p_fast))
        self.assertTrue(all(0.0 < x <= 1.0 for x in p_full))

        # Trajectory state updates via observe_selection and restores via reset
        s0 = fast_sc._state.clone()
        fast_sc.observe_selection("CV2_IMREAD")
        self.assertEqual(fast_sc._last_morphism_id, "CV2_IMREAD")
        self.assertFalse(torch.allclose(s0, fast_sc._state))

        p_traj = fast_sc.score_step(
            "detect edges", cands, prev_morphism_id="CV2_CVT_COLOR_BGR2GRAY", goal_hint="CV2_IMWRITE"
        )
        self.assertEqual(len(p_traj), 3)
        self.assertAlmostEqual(sum(p_traj), 1.0, places=4)

        fast_sc.reset()
        self.assertIsNone(fast_sc._last_morphism_id)
        self.assertTrue(torch.allclose(s0, fast_sc._state))

    def test_zero_shot_blind_sdk_graph_building(self) -> None:
        ckpt_file = PROJECT_ROOT / "models" / "gnn" / "bipartite_astar_gnn.pt"
        if not ckpt_file.is_file():
            self.skipTest("Trained checkpoint models/gnn/bipartite_astar_gnn.pt not present.")

        for rel in (
            "benchmarks/fixtures/aetheris/aetheris.json",
            "benchmarks/fixtures/cryopulse/cryopulse.json",
            "benchmarks/fixtures/helioflux/helioflux.json",
        ):
            raw = json.loads((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
            manifest = ModuleManifest.model_validate(raw)
            lat = CarrierLattice(type_parents={}, state_parents={}, top_types=())
            scorer = GNNChoiceScorer.from_morphisms(
                manifest.morphisms, lat, ckpt_path=str(ckpt_file), device="cpu", mode="fast"
            )
            cands = [m.morphism_id for m in manifest.morphisms[:4]]
            probs = scorer("initialize system", cands)
            self.assertEqual(len(probs), len(cands))
            self.assertAlmostEqual(sum(probs), 1.0, places=4)

    def test_anisotropic_dense_clause_thresholds_and_psi0_sharpening(self) -> None:
        rng = np.random.default_rng(42)
        for n_nodes, target_idx in ((30, 7), (9, 3)):
            dim = 64
            base = np.zeros(dim, dtype=np.float32)
            base[0] = 1.0
            noise = rng.standard_normal((n_nodes, dim)).astype(np.float32)
            noise[:, 0] = 0.0
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            # Strong shared component mimics anisotropic dense embeddings (pairwise cosine ~0.70-0.85)
            fn_np = (0.85 * base[None, :] + float(np.sqrt(1.0 - 0.85**2)) * noise).astype(np.float32)
            fn_np /= np.linalg.norm(fn_np, axis=1, keepdims=True)

            # Query closely matches target_idx (~0.97 cosine) while staying ~0.72+ from distractors
            q_noise = rng.standard_normal(dim).astype(np.float32)
            q_noise[0] = 0.0
            q_noise /= np.linalg.norm(q_noise)
            clause_np = (0.97 * fn_np[target_idx] + float(np.sqrt(1.0 - 0.97**2)) * q_noise).astype(np.float32)
            clause_np = (clause_np / np.linalg.norm(clause_np))[None, :]

            sims = (clause_np @ fn_np.T)[0]
            # Confirm setup really exhibits dense anisotropy (> 0.50 on distractors)
            distractor_sims = np.delete(sims, target_idx)
            self.assertGreater(float(np.min(distractor_sims)), 0.55)
            self.assertGreater(float(sims[target_idx]), 0.94)

            thresholds = compute_clause_thresholds(fn_np, clause_np)
            self.assertEqual(len(thresholds), 1)
            self.assertGreater(thresholds[0], float(np.max(distractor_sims)))
            self.assertLessEqual(thresholds[0], float(sims[target_idx]))

            for idx in range(n_nodes):
                nxt = advance_clause_idx(0, fn_np[idx], clause_np, clause_thresholds=thresholds)
                expected = 1 if idx == target_idx else 0
                self.assertEqual(nxt, expected)

            # Check contrastive psi_0 sharpening eliminates background flooding
            fn_x = torch.from_numpy(fn_np)
            ts_x = torch.zeros((2, dim), dtype=torch.float32)
            deg_f = torch.zeros((n_nodes, 2), dtype=torch.float32)
            e_empty = torch.zeros((2, 0), dtype=torch.long)
            gt = GraphTensors(
                fn_x=fn_x,
                ts_x=ts_x,
                fn_deg_feat=deg_f,
                e_prod=e_empty,
                e_cons=e_empty,
                e_poset=e_empty,
                n_fn=n_nodes,
                n_ts=2,
                device=torch.device("cpu"),
            )
            model = BipartiteAStarGNN(feat_dim=dim, d_model=32, n_enc_layers=1, n_prop_hops=1, top_k=None)
            model.eval()
            with torch.no_grad():
                h_fn, h_ts = model.encode_graph(gt)
                psi_b, _, _ = model.propagate_potentials(
                    gt,
                    h_fn,
                    h_ts,
                    torch.tensor([0], dtype=torch.long),
                    torch.tensor([target_idx], dtype=torch.long),
                    torch.from_numpy(clause_np),
                    torch.tensor([1.0], dtype=torch.float32),
                )
            psi_0 = psi_b[0, :, 0]
            self.assertAlmostEqual(float(psi_0[target_idx].item()), 1.0, places=4)
            bg_mask = torch.ones(n_nodes, dtype=torch.bool)
            bg_mask[target_idx] = False
            self.assertLess(float((psi_0[bg_mask] > 0.0).float().mean().item()), 0.25)
            self.assertEqual(float(psi_0[bg_mask].median().item()), 0.0)

    def test_no_poset_ablation_disables_e_poset(self) -> None:
        torch.manual_seed(0)
        n_fn, n_ts, dim = 4, 4, 16
        fn_x = torch.nn.functional.normalize(torch.randn(n_fn, dim), dim=-1)
        ts_x = torch.nn.functional.normalize(torch.randn(n_ts, dim), dim=-1)
        deg_f = torch.zeros((n_fn, 2), dtype=torch.float32)
        e_prod = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
        e_cons = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        e_poset = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        e_empty = torch.zeros((2, 0), dtype=torch.long)

        gt_with = GraphTensors(
            fn_x=fn_x, ts_x=ts_x, fn_deg_feat=deg_f,
            e_prod=e_prod, e_cons=e_cons, e_poset=e_poset,
            n_fn=n_fn, n_ts=n_ts, device=torch.device("cpu"),
        )
        gt_without = GraphTensors(
            fn_x=fn_x, ts_x=ts_x, fn_deg_feat=deg_f,
            e_prod=e_prod, e_cons=e_cons, e_poset=e_empty,
            n_fn=n_fn, n_ts=n_ts, device=torch.device("cpu"),
        )

        m_noposet = BipartiteAStarGNN(
            feat_dim=dim, d_model=32, n_enc_layers=2, n_prop_hops=2, top_k=None, use_poset=False
        )
        m_poset = BipartiteAStarGNN(
            feat_dim=dim, d_model=32, n_enc_layers=2, n_prop_hops=2, top_k=None, use_poset=True
        )
        m_poset.load_state_dict(m_noposet.state_dict())
        m_noposet.eval()
        m_poset.eval()

        cur_t = torch.tensor([0], dtype=torch.long)
        end_t = torch.tensor([3], dtype=torch.long)
        focus_t = fn_x[2:3]
        hc_t = torch.tensor([1.0], dtype=torch.float32)

        with torch.no_grad():
            h_fn_a, h_ts_a = m_noposet.encode_graph(gt_with)
            h_fn_b, h_ts_b = m_noposet.encode_graph(gt_without)
            self.assertTrue(torch.allclose(h_fn_a, h_fn_b, atol=1e-6))
            self.assertTrue(torch.allclose(h_ts_a, h_ts_b, atol=1e-6))

            psi_a, phi_a, q_a = m_noposet.propagate_potentials(gt_with, h_fn_a, h_ts_a, cur_t, end_t, focus_t, hc_t)
            psi_b, phi_b, q_b = m_noposet.propagate_potentials(gt_without, h_fn_b, h_ts_b, cur_t, end_t, focus_t, hc_t)
            self.assertTrue(torch.allclose(psi_a, psi_b, atol=1e-6))
            self.assertTrue(torch.allclose(phi_a, phi_b, atol=1e-6))
            self.assertTrue(torch.allclose(q_a, q_b, atol=1e-6))

            h_fn_p, h_ts_p = m_poset.encode_graph(gt_with)
            self.assertFalse(torch.allclose(h_fn_p, h_fn_b, atol=1e-6))
            self.assertFalse(torch.allclose(h_ts_p, h_ts_b, atol=1e-6))

    def test_random_and_cosine_beam_baselines_respect_legality(self) -> None:
        raw = json.loads(
            (PROJECT_ROOT / "benchmarks/fixtures/aetheris/aetheris.json").read_text(encoding="utf-8")
        )
        manifest = ModuleManifest.model_validate(raw)
        lat = CarrierLattice(type_parents={}, state_parents={}, top_types=())
        data = build_lattice_from_morphisms(manifest.morphisms, lat)
        bip = build_bipartite(data, feat_dim=64)

        start = next(u for u, nbrs in bip.fn_adj.items() if nbrs)
        end = bip.fn_adj[start][0]
        for prompt in ("mount bench", ""):
            p_rand, exp_rand = random_beam_search(bip, start, end, prompt, beam_width=6, seed=0)
            p_cos, exp_cos = cosine_beam_search(bip, start, end, prompt, beam_width=6)
            for path, exp in ((p_rand, exp_rand), (p_cos, exp_cos)):
                self.assertEqual(path[0], start)
                self.assertGreaterEqual(len(path), 1)
                self.assertGreaterEqual(exp, 0)
                for u, v in zip(path[:-1], path[1:]):
                    self.assertIn(v, bip.fn_adj.get(u, ()))


if __name__ == "__main__":
    unittest.main()

