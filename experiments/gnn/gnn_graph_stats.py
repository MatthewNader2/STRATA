"""Prints bipartite vs. clique edge statistics and top carrier hubs from lattice.db."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.graph_builder import graph_stats, load_lattice


def main() -> None:
    parser = argparse.ArgumentParser(description="Print STRATA bipartite vs. clique graph statistics.")
    parser.add_argument("--db", type=str, default="modules/universe.db")
    parser.add_argument("--modules-dir", type=str, default="modules")
    parser.add_argument("--trees-dir", type=str, default=None, help="Deprecated alias for --modules-dir")
    args = parser.parse_args()

    mod_dir = args.trees_dir if args.trees_dir is not None else args.modules_dir
    stats = graph_stats(load_lattice(db_path=args.db, modules_dir=mod_dir))
    bipartite_total = stats["n_prod"] + stats["n_cons"] + stats["n_poset"]

    print("=== STRATA Bipartite vs. Clique Graph Statistics ===")
    print(f"{'Metric':<34} {'Count':>10}")
    print("-" * 46)
    print(f"{'Function nodes (n_fn)':<34} {stats['n_fn']:>10,}")
    print(f"{'Typestate nodes (n_ts)':<34} {stats['n_ts']:>10,}")
    print(f"{'Production edges (n_prod)':<34} {stats['n_prod']:>10,}")
    print(f"{'Consumption edges (n_cons)':<34} {stats['n_cons']:>10,}")
    print(f"{'Poset edges (n_poset)':<34} {stats['n_poset']:>10,}")
    print(f"{'Bipartite total edges':<34} {bipartite_total:>10,}")
    print(f"{'Stored fn->fn edges':<34} {stats['n_fn_edges_stored']:>10,}")
    print(f"{'Primary-ts clique edges':<34} {stats['clique_edges']:>10,}")
    print(f"{'Types with multiple parents':<34} {stats['n_types_with_multiple_parents']:>10,}")
    print()
    print("=== Top-10 Carrier Hubs (producers x consumers) ===")
    print(f"{'Type':<24} {'State':<20} {'Prod':>6} {'Cons':>6} {'Clique':>10}")
    print("-" * 70)
    for hub in stats["top_10_hubs"]:
        st = hub["state"] or "<any>"
        print(
            f"{hub['type_name']:<24} {st:<20} {hub['producers']:>6} "
            f"{hub['consumers']:>6} {hub['clique_edges']:>10,}"
        )


if __name__ == "__main__":
    main()

