"""Integration tests wiring BipartiteAStarGNN into STRATA v2.0 StrataPipeline via choice_scorer_fn."""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.gnn.model import BipartiteAStarGNN
from experiments.gnn.strata_adapter import GNNChoiceScorer, build_gnn_pipeline
from universe_db import ensure_universe_compiled, load_compiled_universe


class TestGnnStrataIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db_path = str(PROJECT_ROOT / "modules" / "universe.db")
        cls.modules_dir = str(PROJECT_ROOT / "modules")
        ensure_universe_compiled(modules_dir=cls.modules_dir, db_path=cls.db_path)
        cls.compiled = load_compiled_universe(cls.db_path)
        cls.ckpt_file = PROJECT_ROOT / "models" / "gnn" / "bipartite_astar_gnn.pt"

    def _ensure_temp_or_real_ckpt(self, tmpdir: str) -> str:
        if self.ckpt_file.is_file():
            return str(self.ckpt_file)
        model = BipartiteAStarGNN(feat_dim=256, d_model=64, n_enc_layers=2, n_prop_hops=2, top_k=16)
        path = str(Path(tmpdir) / "tmp_gnn.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "feat_dim": 256,
                    "d_model": 64,
                    "n_enc_layers": 2,
                    "n_prop_hops": 2,
                    "top_k": 16,
                },
            },
            path,
        )
        return path

    def test_choice_scorer_returns_valid_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = self._ensure_temp_or_real_ckpt(tmpdir)
            scorer = GNNChoiceScorer.from_compiled_universe(self.compiled, ckpt_path=ckpt, device="cpu")
            cands = ["CV2_GAUSSIAN_BLUR", "CV2_CANNY", "CV2_CVT_COLOR_BGR2GRAY", "UNKNOWN_MORPHISM_ID"]
            probs = scorer("apply gaussian blur to image", cands)
            self.assertEqual(len(probs), len(cands))
            self.assertTrue(all(0.0 < p <= 1.0 for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=4)

            fallback_probs = scorer("anything", ["UNSEEN_A", "UNSEEN_B"])
            self.assertEqual(len(fallback_probs), 2)
            self.assertAlmostEqual(sum(fallback_probs), 1.0, places=4)

    def test_build_gnn_pipeline_runs_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = self._ensure_temp_or_real_ckpt(tmpdir)
            pipeline = build_gnn_pipeline(
                ckpt_path=ckpt,
                db_path=self.db_path,
                modules_dir=self.modules_dir,
                device="cpu",
            )
            self.assertIsNotNone(pipeline.planner.choice_scorer_fn)

            calls = []
            orig_scorer = pipeline.planner.choice_scorer_fn

            def wrapped_scorer(intent: str, cands: list) -> list:
                res_p = orig_scorer(intent, cands)
                calls.append((intent, list(cands), res_p))
                return res_p

            pipeline.planner.choice_scorer_fn = wrapped_scorer

            res1 = pipeline.run(
                'img = cv2::CV2_IMREAD(image_path=@"input.png", flags=1)\n'
                "gray = cv2::CV2_CVT_COLOR_BGR2GRAY(src=$img)\n"
                "blur = cv2::CV2_GAUSSIAN_BLUR(src=$gray, ksize=(5, 5), sigma_x=1.5)\n"
                'out = cv2::CV2_IMWRITE(output_path=@"out.png", image=$blur)'
            )
            self.assertTrue(res1.ok, res1.error)
            self.assertTrue(res1.code.strip())
            ast.parse(res1.code)

            res2 = pipeline.run(
                "arr = numpy::NUMPY_LINSPACE(start=0.0, stop=10.0, num=20)\n"
                "fig, ax = matplotlib::matplotlib_plt_subplots_single()\n"
                "matplotlib::matplotlib_ax_plot(ax=$ax, y=$arr)\n"
                "matplotlib::matplotlib_plt_close(fig=$fig)"
            )
            self.assertTrue(res2.ok, res2.error)
            self.assertTrue(res2.code.strip())
            ast.parse(res2.code)


if __name__ == "__main__":
    unittest.main()
