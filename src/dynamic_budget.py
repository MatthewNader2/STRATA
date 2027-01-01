"""
src/dynamic_budget.py — Complexity-Driven Dynamic N-Budgeting & Monotone CEGIS Guard.

Derives search, retrieval, decomposition, and repair budgets mathematically from:
  - Universe graph topology (coercion graph diameter, prerequisite acyclic depth)
  - Conformal prediction set size & Shannon entropy / perplexity (adaptive top-k & beam width)
  - Prompt structural clause complexity (recursive decomposition depth D* & CEGIS ceiling)
  - Monotone error-energy descent (halts immediately on oscillation or severity regression)

Purely domain-agnostic and language-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
import statistics
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .conformal_calibrator import analytical_conformal_band, empirical_mad_scale
    from .proof_obligations import ProofObligationGraph
    from .token_budget import allocate_context_budget
except (ImportError, ValueError):
    from conformal_calibrator import analytical_conformal_band, empirical_mad_scale
    from proof_obligations import ProofObligationGraph
    from token_budget import allocate_context_budget


def _softmax_perplexity(
    scores: Sequence[float],
    temperature: Optional[float] = None,
    alpha: float = 0.05,
) -> float:
    """Compute effective branching factor exp(H(softmax(scores / T))) with scale-invariant default T."""
    vals = [float(s) for s in scores]
    n = len(vals)
    if n <= 1:
        return float(n)
    if temperature is None:
        if all(0.0 <= v <= 1.0 for v in vals):
            eff_temp = analytical_conformal_band(min(vals), alpha).temperature
        else:
            mad_s = empirical_mad_scale(vals)
            a = max(1e-6, min(0.5 - 1e-6, float(alpha)))
            z = statistics.NormalDist().inv_cdf(1.0 - a / 2.0)
            eff_temp = (mad_s / (2.0 * z)) if mad_s > 0.0 else (1.0 / (2.0 * z))
    else:
        eff_temp = float(temperature)
    t = max(1e-6, eff_temp)
    m = max(vals)
    exps = [math.exp(max(-60.0, min(0.0, (v - m) / t))) for v in vals]
    z = sum(exps)
    if z <= 0.0 or not math.isfinite(z):
        return float(n)
    h = 0.0
    for e in exps:
        p = e / z
        if p > 1e-12:
            h -= p * math.log(p)
    return max(1.0, min(float(n), math.exp(h)))


def adaptive_retrieval_top_k(
    scores: Sequence[float],
    tau_h0: float,
    *,
    universe_size: int,
    temperature: Optional[float] = None,
    alpha: float = 0.05,
    min_k: int = 2,
    max_cap: Optional[int] = None,
) -> int:
    """
    Adaptive per-term retrieval width K_ret* from conformal set size and Shannon perplexity.
    Narrow when scores peak sharply; widens smoothly under genuine ambiguity.
    """
    passing = [float(s) for s in scores if float(s) >= float(tau_h0)]
    n_conf = len(passing)
    if n_conf <= 1:
        return n_conf
    eff_temp = (
        analytical_conformal_band(tau_h0, alpha).temperature
        if temperature is None
        else float(temperature)
    )
    n_eff = _softmax_perplexity(passing, temperature=eff_temp, alpha=alpha)
    u_cap = max(4, int(math.ceil(2.0 * math.log2(max(4, int(universe_size))))))
    eff_cap = min(u_cap, int(max_cap)) if max_cap is not None else u_cap
    k_raw = int(math.ceil(n_eff))
    return max(min(int(min_k), n_conf), min(eff_cap, n_conf, k_raw))


def compute_beam_budget(
    candidates_by_term: Dict[str, Sequence[Any]],
    *,
    universe_size: int,
    has_verifier: bool = False,
    temperature: Optional[float] = None,
    alpha: float = 0.05,
    max_expansions_cap: Optional[int] = None,
) -> Tuple[int, int]:
    """Compute (beam_width, max_expansions) dynamically from hom-set branching entropy."""
    term_lists = [list(cs) for cs in (candidates_by_term or {}).values() if cs]
    n_terms = max(1, len(term_lists))
    eff_temp = (
        analytical_conformal_band(0.5, alpha).temperature
        if temperature is None
        else float(temperature)
    )
    branch_entropy = 0.0
    for cs in term_lists:
        if len(cs) <= 1:
            continue
        sc_vals: List[float] = []
        for c in cs:
            raw_s = getattr(c, "score", None)
            if raw_s is None and isinstance(c, dict):
                raw_s = c.get("score")
            try:
                sc_vals.append(float(raw_s) if raw_s is not None else 1.0)
            except (TypeError, ValueError):
                sc_vals.append(1.0)
        b_eff = _softmax_perplexity(sc_vals, temperature=eff_temp, alpha=alpha)
        branch_entropy += math.log(max(1.0, b_eff))
    log2_u = max(2, int(math.ceil(math.log2(max(4, int(universe_size))))))
    beam_cap = max(12, 2 * log2_u)
    eff_branch = int(math.ceil(2.0 * math.exp(min(branch_entropy, math.log(float(beam_cap))))))
    beam_width = max(4, min(beam_cap, eff_branch + (4 if has_verifier else 0)))
    max_expansions = beam_width * n_terms * (log2_u * log2_u)
    if max_expansions_cap is not None:
        max_expansions = min(max(1, int(max_expansions_cap)), max_expansions)
    return beam_width, max_expansions


def compute_decomposition_depth(
    clause_count: int,
    *,
    char_count: int = 0,
    min_chars: int = 420,
    min_clauses: int = 7,
    leaf_clause_budget: int = 4,
    branching_factor: int = 2,
    n_ctx: Optional[int] = None,
    prompt_tokens: Optional[int] = None,
) -> int:
    """Compute recursive hierarchical decomposition depth D* = ceil(log_b(clauses / leaf_budget))."""
    ctx_triggers = False
    if n_ctx is not None and prompt_tokens is not None:
        cb = allocate_context_budget(
            "x " * max(1, int(prompt_tokens)),
            n_ctx=int(n_ctx),
            clause_count=max(1, int(clause_count)),
        )
        ctx_triggers = cb.should_decompose_hierarchically
    if not ctx_triggers and clause_count < min_clauses and char_count < min_chars:
        return 0
    leaf = max(2, int(leaf_clause_budget))
    b = max(2, int(branching_factor))
    eff_clauses = max(int(clause_count), leaf + 1)
    raw_depth = int(math.ceil(math.log(eff_clauses / float(leaf), b)))
    depth_cap = max(1, int(math.ceil(math.log(max(2, eff_clauses), b))))
    return max(1, min(min(depth_cap, 8), raw_depth))


def compute_cegis_ceiling(
    clause_count: int,
    *,
    base_repairs: int,
    hard_cap: int = 6,
) -> int:
    """Scale CEGIS repair ceiling logarithmically with prompt structural complexity."""
    if base_repairs <= 0:
        return 0
    bonus = max(0, int(math.floor(math.log2(max(2, int(clause_count))))) - 1)
    return min(int(hard_cap), int(base_repairs) + min(3, bonus))


def classify_error_severity(refusal_kind: Optional[str]) -> int:
    """Derive monotone priority rank from the ProofObligationGraph topological DAG height."""
    return ProofObligationGraph.default_priority_for_refusal(refusal_kind)


@dataclass(frozen=True)
class ErrorEnergy:
    severity_rank: int
    error_count: int
    refusal_kind: str
    fingerprint: str


class MonotoneProgressGuard:
    """
    Guards CEGIS repair loops by enforcing monotone descent in (severity_rank, error_count)
    and halting immediately on exact oscillation or severity regression.
    """

    def __init__(
        self,
        max_repairs: int,
        *,
        allow_non_strict_same_tier: int = 0,
        allow_cross_tier_bounces: int = 0,
    ) -> None:
        self.max_repairs = max(0, int(max_repairs))
        self.allow_non_strict_same_tier = max(0, int(allow_non_strict_same_tier))
        self.allow_cross_tier_bounces = max(0, int(allow_cross_tier_bounces))
        self.history: List[ErrorEnergy] = []
        self._seen_fingerprints: Set[str] = set()
        self._stall_count: int = 0
        self._bounce_count: int = 0
        self.stop_reason: str = ""

    @staticmethod
    def canonical_fingerprint(refusal_kind: Optional[str], diagnostics: Sequence[str]) -> str:
        rk = str(refusal_kind or "").strip().upper()
        norm_diags = sorted(
            re.sub(r"\s+", " ", str(d or "").strip().lower())
            for d in (diagnostics or ())
            if str(d or "").strip()
        )
        payload = rk + "\n" + "\n".join(norm_diags)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def should_continue(
        self,
        *,
        refusal_kind: Optional[str],
        error_count: int,
        diagnostics: Sequence[str] = (),
        pog: Optional[Any] = None,
    ) -> Tuple[bool, str]:
        if pog is not None and hasattr(pog, "failed_cutset"):
            cutset = pog.failed_cutset()
            if cutset:
                eff_rank = max(pog.priority_rank(ob.obligation_id) for ob in cutset)
                eff_count = len(cutset)
                cut_diags = [ob.diagnostic or ob.obligation_id for ob in cutset]
                fp = self.canonical_fingerprint(refusal_kind or cutset[0].refusal_kind, cut_diags or diagnostics)
            else:
                eff_rank = classify_error_severity(refusal_kind)
                eff_count = max(1, int(error_count))
                fp = self.canonical_fingerprint(refusal_kind, diagnostics)
        else:
            eff_rank = classify_error_severity(refusal_kind)
            eff_count = max(1, int(error_count))
            fp = self.canonical_fingerprint(refusal_kind, diagnostics)
        energy = ErrorEnergy(
            severity_rank=eff_rank,
            error_count=eff_count,
            refusal_kind=str(refusal_kind or ""),
            fingerprint=fp,
        )
        if self.max_repairs <= 0:
            self.stop_reason = "repairs_disabled"
            self.history.append(energy)
            self._seen_fingerprints.add(fp)
            return False, self.stop_reason
        if len(self.history) >= self.max_repairs:
            self.stop_reason = "ceiling_reached"
            self.history.append(energy)
            self._seen_fingerprints.add(fp)
            return False, self.stop_reason
        if fp in self._seen_fingerprints:
            self.stop_reason = "oscillation_detected"
            self.history.append(energy)
            return False, self.stop_reason
        if self.history:
            prev = self.history[-1]
            if energy.severity_rank < prev.severity_rank or (
                energy.severity_rank == prev.severity_rank and energy.error_count < prev.error_count
            ):
                self._stall_count = 0
                self.history.append(energy)
                self._seen_fingerprints.add(fp)
                return True, "strict_progress"
            if energy.severity_rank > prev.severity_rank:
                if self._bounce_count < self.allow_cross_tier_bounces:
                    self._bounce_count += 1
                    self.history.append(energy)
                    self._seen_fingerprints.add(fp)
                    return True, "bounded_cross_tier_repair"
                self.stop_reason = "regressed"
                self.history.append(energy)
                self._seen_fingerprints.add(fp)
                return False, self.stop_reason
            self._stall_count += 1
            if self._stall_count > self.allow_non_strict_same_tier:
                self.stop_reason = "stalled"
                self.history.append(energy)
                self._seen_fingerprints.add(fp)
                return False, self.stop_reason
            self.history.append(energy)
            self._seen_fingerprints.add(fp)
            return True, "bounded_rephrase"
        self.history.append(energy)
        self._seen_fingerprints.add(fp)
        return True, "initial_repair"


@dataclass
class DynamicSearchBudget:
    mode: str
    coercion_hops: int
    prerequisite_hops: int
    beam_width: int
    max_expansions: int
    decomposition_depth_budget: int
    decomposition_depth_used: int = 0
    cegis_repair_ceiling: int = 0
    cegis_stop_reason: str = ""
    retrieval_top_k_by_term: Dict[str, int] = field(default_factory=dict)
    universe_size: int = 0
    prompt_clause_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "coercion_hops": int(self.coercion_hops),
            "prerequisite_hops": int(self.prerequisite_hops),
            "beam_width": int(self.beam_width),
            "max_expansions": int(self.max_expansions),
            "decomposition_depth_budget": int(self.decomposition_depth_budget),
            "decomposition_depth_used": int(self.decomposition_depth_used),
            "cegis_repair_ceiling": int(self.cegis_repair_ceiling),
            "cegis_stop_reason": self.cegis_stop_reason,
            "retrieval_top_k_by_term": {str(k): int(v) for k, v in self.retrieval_top_k_by_term.items()},
            "universe_size": int(self.universe_size),
            "prompt_clause_count": int(self.prompt_clause_count),
        }


def compute_dynamic_budget(
    *,
    coercion_graph: Any = None,
    prerequisite_graph: Any = None,
    universe_size: int = 0,
    prompt_clause_count: int = 0,
    prompt_char_count: int = 0,
    mode: str = "auto",
    explicit_coercion_hops: Optional[int] = None,
    explicit_prerequisite_hops: Optional[int] = None,
    base_coercion_hops: int = 4,
    base_prerequisite_hops: int = 3,
    base_repair_turns: int = 1,
    min_chars: int = 420,
    min_clauses: int = 7,
    leaf_clause_budget: int = 4,
    has_verifier: bool = False,
) -> DynamicSearchBudget:
    """Compute a DynamicSearchBudget from universe topology and prompt complexity."""
    eff_mode = "fixed" if str(mode or "auto").strip().lower() == "fixed" else "auto"
    if explicit_coercion_hops is not None:
        c_hops = max(0, int(explicit_coercion_hops))
    elif eff_mode == "auto" and coercion_graph is not None and hasattr(coercion_graph, "graph_diameter"):
        c_hops = int(coercion_graph.graph_diameter())
    else:
        c_hops = max(0, int(base_coercion_hops))

    if explicit_prerequisite_hops is not None:
        p_hops = max(0, int(explicit_prerequisite_hops))
    elif eff_mode == "auto" and prerequisite_graph is not None and hasattr(prerequisite_graph, "max_acyclic_depth"):
        p_hops = int(prerequisite_graph.max_acyclic_depth())
    else:
        p_hops = max(0, int(base_prerequisite_hops))

    if eff_mode == "auto":
        d_budget = compute_decomposition_depth(
            prompt_clause_count,
            char_count=prompt_char_count,
            min_chars=min_chars,
            min_clauses=min_clauses,
            leaf_clause_budget=leaf_clause_budget,
        )
        r_ceil = compute_cegis_ceiling(prompt_clause_count, base_repairs=base_repair_turns)
        beam_w, max_exp = compute_beam_budget({}, universe_size=max(2, universe_size), has_verifier=has_verifier)
    else:
        d_budget = 1 if (prompt_clause_count >= min_clauses or prompt_char_count >= min_chars) else 0
        r_ceil = max(0, int(base_repair_turns))
        beam_w = 12 if has_verifier else 8
        max_exp = 400

    return DynamicSearchBudget(
        mode=eff_mode,
        coercion_hops=c_hops,
        prerequisite_hops=p_hops,
        beam_width=beam_w,
        max_expansions=max_exp,
        decomposition_depth_budget=d_budget,
        cegis_repair_ceiling=r_ceil,
        universe_size=max(0, int(universe_size)),
        prompt_clause_count=max(0, int(prompt_clause_count)),
    )
