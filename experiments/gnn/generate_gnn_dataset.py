"""CLI to generate exact-oracle GNN pathfinding splits (train, val, test_heldout)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.dataset import generate_dataset, write_jsonl
from experiments.gnn.graph_builder import load_lattice


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate STRATA GNN pathfinding dataset.")
    parser.add_argument("--db", type=str, default="modules/universe.db", help="Path to Schema v7 universe SQLite DB")
    parser.add_argument("--modules-dir", type=str, default="modules", help="Path to module manifest JSONs")
    parser.add_argument("--trees-dir", type=str, default=None, help="Deprecated alias for --modules-dir")
    parser.add_argument("--out", type=str, default="data/gnn", help="Output directory for JSONL splits")
    parser.add_argument("--n-train", type=int, default=12000)
    parser.add_argument("--n-val", type=int, default=1500)
    parser.add_argument("--n-test", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    mod_dir = args.trees_dir if args.trees_dir is not None else args.modules_dir
    data = load_lattice(db_path=args.db, modules_dir=mod_dir)
    splits, summary = generate_dataset(
        data=data,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )

    for name, recs in splits.items():
        write_jsonl(recs, os.path.join(args.out, f"{name}.jsonl"))

    print("Generated STRATA GNN dataset:")
    for name in ("train", "val", "test_heldout"):
        c = summary["counts"][name]
        a = summary["attempts"][name]
        r = summary["rejections"][name]
        rate = (100.0 * r / a) if a else 0.0
        print(f"  {name:12s}: {c:6d} records (attempts={a}, rejected={r}, rej_rate={rate:.2f}%)")
    print(f"  Overall rejection rate : {100.0 * summary['rejection_rate']:.2f}%")
    print(
        f"  Steps with >1 optimal  : {summary['multi_optimal_steps']}/{summary['total_steps']} "
        f"({summary['multi_optimal_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()

