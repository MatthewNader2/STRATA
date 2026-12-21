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
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coercion_graph import CarrierLattice
from src.gnn.features import (
    DenseFeatureEncoder,
    HashFeatureEncoder,
    HybridFeatureEncoder,
    build_feature_encoder,
)
from src.gnn.graph_builder import build_bipartite, build_lattice_from_morphisms
from src.gnn.model import BipartiteAStarGNN, build_graph_tensors
from src.gnn.search import gnn_beam_search
from src.gnn.strata_adapter import GNNChoiceScorer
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


if __name__ == "__main__":
    unittest.main()

