"""Unit and invariant tests for the STRATA v2.0 GNN bipartite graph and exact-oracle dataset."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.dataset import (
    HARD_HELD_OUT,
    HELD_OUT,
    generate_dataset,
    generate_deep_bridge_split,
    perturb_prompt_text,
    resolve_held_out,
    write_jsonl,
)
from experiments.gnn.graph_builder import build_bipartite, graph_stats, load_lattice


class TestGnnDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_lattice(
            db_path=str(PROJECT_ROOT / "modules" / "universe.db"),
            modules_dir=str(PROJECT_ROOT / "modules"),
        )
        con = sqlite3.connect(str(PROJECT_ROOT / "modules" / "universe.db"))
        try:
            cls.db_fn_count, cls.db_domain_count = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT module_name) FROM morphisms"
            ).fetchone()
        finally:
            con.close()

    def test_load_lattice_and_bipartite_integrity(self) -> None:
        data = self.data
        self.assertEqual(len(data.fn_ids), self.db_fn_count)
        self.assertGreaterEqual(self.db_domain_count, 15)
        self.assertEqual(len(set(data.fn_domain.values())), self.db_domain_count)

        valid_ids = set(data.fn_ids)
        for u, targets in data.adjacency.items():
            self.assertIn(u, valid_ids)
            for v in targets:
                self.assertIn(v, valid_ids)

        self.assertIn("int", data.type_parents)
        self.assertIn("scalar", data.type_parents["int"])
        self.assertIn("numeric", data.type_parents["int"])

        bip = build_bipartite(data)
        n_fn = len(bip.fn_nodes)
        n_ts = len(bip.ts_nodes)

        self.assertEqual(bip.e_prod.shape[0], 2)
        self.assertEqual(bip.e_cons.shape[0], 2)
        self.assertEqual(bip.e_poset.shape[0], 2)
        self.assertEqual(len(bip.e_cons_required), bip.e_cons.shape[1])

        if bip.e_prod.shape[1] > 0:
            self.assertTrue((bip.e_prod[0] >= 0).all() and (bip.e_prod[0] < n_fn).all())
            self.assertTrue((bip.e_prod[1] >= 0).all() and (bip.e_prod[1] < n_ts).all())
        if bip.e_cons.shape[1] > 0:
            self.assertTrue((bip.e_cons[0] >= 0).all() and (bip.e_cons[0] < n_ts).all())
            self.assertTrue((bip.e_cons[1] >= 0).all() and (bip.e_cons[1] < n_fn).all())
        if bip.e_poset.shape[1] > 0:
            self.assertTrue((bip.e_poset[0] >= 0).all() and (bip.e_poset[0] < n_ts).all())
            self.assertTrue((bip.e_poset[1] >= 0).all() and (bip.e_poset[1] < n_ts).all())
            self.assertTrue((bip.e_poset[0] != bip.e_poset[1]).all())
            poset_pairs = list(zip(bip.e_poset[0].tolist(), bip.e_poset[1].tolist()))
            self.assertEqual(len(poset_pairs), len(set(poset_pairs)))

        stats = graph_stats(data)
        self.assertEqual(stats["n_fn"], self.db_fn_count)
        self.assertGreaterEqual(stats["n_types_with_multiple_parents"], 1)

    def test_train_bipartite_excludes_held_out(self) -> None:
        data = self.data
        train_domains = set(data.fn_domain.values()) - HELD_OUT
        train_bip = build_bipartite(data, domains=train_domains)
        for cid in train_bip.fn_nodes:
            self.assertNotIn(data.fn_domain[cid], HELD_OUT)
        for u, targets in train_bip.fn_adj.items():
            self.assertNotIn(data.fn_domain[u], HELD_OUT)
            for v in targets:
                self.assertNotIn(data.fn_domain[v], HELD_OUT)

    def test_dataset_invariants_and_determinism(self) -> None:
        data = self.data
        splits1, _ = generate_dataset(data, n_train=300, n_val=50, n_test=100, seed=0)
        splits2, _ = generate_dataset(data, n_train=300, n_val=50, n_test=100, seed=0)

        self.assertEqual(len(splits1["train"]), 300)
        self.assertEqual(len(splits1["val"]), 50)
        self.assertEqual(len(splits1["test_heldout"]), 100)
        self.assertEqual(splits1["train"][:5], splits2["train"][:5])
        self.assertEqual(splits1["val"][:5], splits2["val"][:5])
        self.assertEqual(splits1["test_heldout"][:5], splits2["test_heldout"][:5])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for split_name, recs in splits1.items():
                out_file = tmp_root / f"{split_name}.jsonl"
                write_jsonl(recs, str(out_file))
                lines = out_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), len(recs))
                self.assertEqual(json.loads(lines[0]), recs[0])

                for rec in recs:
                    path = rec["path"]
                    required = rec["required"]
                    steps = rec["steps"]

                    self.assertEqual(path[0], rec["start"])
                    self.assertEqual(path[-1], rec["end"])
                    self.assertEqual(len(path), len(set(path)))
                    self.assertEqual(len(steps), len(path) - 1)
                    self.assertEqual(steps[0]["dist"], len(path) - 1)

                    for u, v in zip(path[:-1], path[1:]):
                        self.assertIn(v, data.adjacency[u])

                    pos = -1
                    for req in required:
                        idx = path.index(req)
                        self.assertGreater(idx, pos)
                        pos = idx

                    for t, st in enumerate(steps):
                        self.assertEqual(st["t"], t)
                        self.assertEqual(st["node"], path[t])
                        self.assertEqual(st["target"], path[t + 1])
                        self.assertIn(st["target"], st["candidates"])
                        self.assertIn(st["target"], st["optimal_next"])
                        self.assertEqual(st["dist"], (len(path) - 1) - t)

                    if split_name in ("train", "val"):
                        self.assertTrue(all(data.fn_domain[cid] not in HELD_OUT for cid in path))
                    else:
                        self.assertTrue(any(data.fn_domain[cid] in HELD_OUT for cid in path))

    def test_hard_held_out_deep_bridge_and_perturbation(self) -> None:
        data = self.data
        self.assertEqual(resolve_held_out("hard"), HARD_HELD_OUT)
        self.assertEqual(resolve_held_out("standard"), HELD_OUT)
        self.assertEqual(resolve_held_out(None, "cv2, sklearn"), {"cv2", "sklearn"})

        splits, summary = generate_dataset(
            data, n_train=80, n_val=20, n_test=40, seed=7, held_out=HARD_HELD_OUT
        )
        self.assertEqual(sorted(summary["held_out_domains"]), sorted(HARD_HELD_OUT))
        for rec in splits["train"] + splits["val"]:
            self.assertTrue(all(data.fn_domain[cid] not in HARD_HELD_OUT for cid in rec["path"]))
        for rec in splits["test_heldout"]:
            self.assertTrue(any(data.fn_domain[cid] in HARD_HELD_OUT for cid in rec["path"]))

        deep = generate_deep_bridge_split(
            data, count=50, min_dist=3, max_dist=4, target_domains=HARD_HELD_OUT, seed=11
        )
        self.assertGreaterEqual(len(deep), 40)
        for rec in deep:
            self.assertEqual(rec["required"], [])
            self.assertEqual(rec["prompt_text"], "")
            self.assertIn(len(rec["path"]), (4, 5))
            self.assertEqual(rec["silent"], rec["path"][1:-1])
            self.assertEqual(rec["steps"][0]["dist"], len(rec["path"]) - 1)
            for u, v in zip(rec["path"][:-1], rec["path"][1:]):
                self.assertIn(v, data.adjacency[u])

        # Perturbation determinism, domain/ID stripping, non-empty clauses
        req_rec = next(r for r in splits["test_heldout"] if r["required"])
        p1 = perturb_prompt_text(req_rec, data, drop_rate=0.40)
        p2 = perturb_prompt_text(req_rec, data, drop_rate=0.40)
        self.assertEqual(p1, p2)
        orig_clauses = [c.strip() for c in req_rec["prompt_text"].split(", then ") if c.strip()]
        pert_clauses = [c.strip() for c in p1.split(", then ") if c.strip()]
        self.assertEqual(len(orig_clauses), len(pert_clauses))
        for clause in pert_clauses:
            self.assertGreaterEqual(len(clause.split()), 1)


if __name__ == "__main__":
    unittest.main()
