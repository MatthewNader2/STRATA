"""Inductive bipartite graph builder, BipartiteAStarGNN, and STRATA v2.0 Option E adapter."""

from .dataset import (
    HELD_OUT,
    SplitOracle,
    generate_dataset,
    write_jsonl,
)
from .features import (
    DenseFeatureEncoder,
    FeatureEncoder,
    HashFeatureEncoder,
    HybridFeatureEncoder,
    build_feature_encoder,
)
from .graph_builder import (
    BipartiteGraph,
    LatticeData,
    build_bipartite,
    build_lattice_from_morphisms,
    build_lattice_from_universe,
    graph_stats,
    hash_features,
    load_lattice,
)
from importlib import import_module
from typing import Any

_TORCH_EXPORTS = {
    "BipartiteAStarGNN": ".model",
    "GraphTensors": ".model",
    "build_graph_tensors": ".model",
    "compute_clause_thresholds": ".model",
    "resolve_device": ".model",
    "GNNChoiceScorer": ".strata_adapter",
    "build_gnn_pipeline": ".strata_adapter",
}


def __getattr__(name: str) -> Any:
    mod_rel = _TORCH_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(mod_rel, __name__)
    return getattr(mod, name)

__all__ = [
    "BipartiteAStarGNN",
    "BipartiteGraph",
    "DenseFeatureEncoder",
    "FeatureEncoder",
    "GNNChoiceScorer",
    "GraphTensors",
    "HELD_OUT",
    "HashFeatureEncoder",
    "HybridFeatureEncoder",
    "LatticeData",
    "SplitOracle",
    "build_bipartite",
    "build_feature_encoder",
    "build_gnn_pipeline",
    "build_graph_tensors",
    "build_lattice_from_morphisms",
    "build_lattice_from_universe",
    "compute_clause_thresholds",
    "generate_dataset",
    "graph_stats",
    "hash_features",
    "load_lattice",
    "resolve_device",
    "write_jsonl",
]
