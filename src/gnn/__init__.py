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
from .model import (
    BipartiteAStarGNN,
    GraphTensors,
    build_graph_tensors,
    resolve_device,
)
from .strata_adapter import (
    GNNChoiceScorer,
    build_gnn_pipeline,
)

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
    "generate_dataset",
    "graph_stats",
    "hash_features",
    "load_lattice",
    "resolve_device",
    "write_jsonl",
]
