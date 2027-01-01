"""
src/optimization — Domain-agnostic numerical, convex, integer-linear, optimal transport,
submodular, Riemannian metric, minimax, calculus, and information-theoretic primitives.

Encapsulates all `scipy.optimize` and linear-algebra solvers behind clean pure-math
APIs so core symbolic modules stay lightweight and free of external solver coupling.
"""
from .retrieval_opt import (
    ActiveVolumeResult,
    ConvexFusionWeights,
    PlattCalibrationResult,
    build_tfidf_projection_embeddings,
    calibrate_beta_from_margin_target,
    compute_adaptive_volume_cutoff,
    compute_categorical_homset_volume,
    compute_margin_cliff_score,
    compute_module_volume_diagnostics,
    compute_path_detour_ratio,
    compute_vendi_semantic_volume,
    fit_convex_retrieval_fusion,
    fit_pairwise_convex_fusion,
    fit_temperature_platt_calibration,
    rank_normalize_channel,
    solve_optimal_active_volume,
)
from .milp_planner import (
    MILPCandidateOption,
    MILPPlanResult,
    solve_milp_derivation,
)
from .witness_opt import (
    CoupledConstraint,
    MinimaxWitnessResult,
    solve_feasible_numeric_witness,
    solve_minimax_adversarial_witness,
)
from .voc_stopping import (
    VoCStoppingDecision,
    evaluate_marginal_voc,
)
from .optimal_transport import (
    OTAssignmentResult,
    solve_entropic_ot_clause_assignment,
)
from .submodular_opt import (
    SubmodularSelectionResult,
    select_submodular_vendi_subset,
)
from .metric_opt import (
    RiemannianMetricResult,
    fit_type_aware_riemannian_metric,
)
from .info_theory import (
    ClarificationEIGResult,
    DPILedgerResult,
    FanoBoundResult,
    FisherBoundaryResult,
    GBNFInfoGainResult,
    InfoNCEResult,
    MDLCompressionResult,
    PassAtKCeilingResult,
    compute_clarification_eig,
    compute_fisher_info_boundary,
    compute_gbnf_entropy_reduction,
    compute_layer_dpi_ledger,
    compute_mdl_compression_gain,
    compute_pass_at_k_ceiling,
    estimate_fano_error_bound,
    estimate_infonce_mutual_info,
)

__all__ = [
    "ActiveVolumeResult",
    "ClarificationEIGResult",
    "ConvexFusionWeights",
    "CoupledConstraint",
    "DPILedgerResult",
    "FanoBoundResult",
    "FisherBoundaryResult",
    "GBNFInfoGainResult",
    "InfoNCEResult",
    "MDLCompressionResult",
    "MILPCandidateOption",
    "MILPPlanResult",
    "MinimaxWitnessResult",
    "OTAssignmentResult",
    "PassAtKCeilingResult",
    "PlattCalibrationResult",
    "RiemannianMetricResult",
    "SubmodularSelectionResult",
    "VoCStoppingDecision",
    "build_tfidf_projection_embeddings",
    "calibrate_beta_from_margin_target",
    "compute_adaptive_volume_cutoff",
    "compute_categorical_homset_volume",
    "compute_clarification_eig",
    "compute_fisher_info_boundary",
    "compute_gbnf_entropy_reduction",
    "compute_layer_dpi_ledger",
    "compute_margin_cliff_score",
    "compute_mdl_compression_gain",
    "compute_module_volume_diagnostics",
    "compute_pass_at_k_ceiling",
    "compute_path_detour_ratio",
    "compute_vendi_semantic_volume",
    "estimate_fano_error_bound",
    "estimate_infonce_mutual_info",
    "evaluate_marginal_voc",
    "fit_convex_retrieval_fusion",
    "fit_pairwise_convex_fusion",
    "fit_temperature_platt_calibration",
    "fit_type_aware_riemannian_metric",
    "rank_normalize_channel",
    "select_submodular_vendi_subset",
    "solve_entropic_ot_clause_assignment",
    "solve_feasible_numeric_witness",
    "solve_milp_derivation",
    "solve_minimax_adversarial_witness",
    "solve_optimal_active_volume",
]
