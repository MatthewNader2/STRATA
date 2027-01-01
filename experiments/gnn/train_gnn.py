"""CLI to train STRATA BipartiteAStarGNN or its no_gnn ablation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.dataset import resolve_held_out
from experiments.gnn.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train STRATA BipartiteAStarGNN.")
    parser.add_argument("--data-dir", type=str, default="data/gnn")
    parser.add_argument("--db", type=str, default="modules/universe.db")
    parser.add_argument("--modules-dir", type=str, default="modules")
    parser.add_argument("--trees-dir", type=str, default=None, help="Deprecated alias for --modules-dir")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dagger-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-trajs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--encoder", type=str, default="hash", choices=["hash", "dense", "hybrid"])
    parser.add_argument("--embedder-model", type=str, default=None)
    parser.add_argument("--cache-db", type=str, default=None)
    parser.add_argument("--hash-dim", type=int, default=256)
    parser.add_argument("--dense-weight", type=float, default=0.75)
    parser.add_argument("--ablation", type=str, default=None, choices=[None, "no_gnn", "no_poset"])
    parser.add_argument("--held-out-preset", type=str, default=None, choices=[None, "standard", "hard"])
    parser.add_argument("--held-out", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    mod_dir = args.trees_dir if args.trees_dir is not None else args.modules_dir
    out_path = args.out or (
        "models/gnn/ablation_no_gnn.pt"
        if args.ablation == "no_gnn"
        else (
            "models/gnn/ablation_no_poset.pt"
            if args.ablation == "no_poset"
            else "models/gnn/bipartite_astar_gnn.pt"
        )
    )
    held_out = (
        resolve_held_out(args.held_out_preset, args.held_out)
        if (args.held_out_preset is not None or args.held_out is not None)
        else None
    )
    train_model(
        data_dir=args.data_dir,
        db_path=args.db,
        modules_dir=mod_dir,
        out_path=out_path,
        epochs=args.epochs,
        dagger_epochs=args.dagger_epochs,
        lr=args.lr,
        batch_trajs=args.batch_trajs,
        seed=args.seed,
        ablation=args.ablation,
        device=args.device,
        encoder_type=args.encoder,
        embedder_model=args.embedder_model,
        cache_db_path=args.cache_db,
        hash_dim=args.hash_dim,
        dense_weight=args.dense_weight,
        held_out=held_out,
    )


if __name__ == "__main__":
    main()

