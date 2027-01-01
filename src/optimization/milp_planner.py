"""
src/optimization/milp_planner.py — Exact 0-1 Integer Linear Program global derivation optimizer.

Formulates multi-step morphism selection across T IntentTerms as a global 0-1 ILP
solved via `scipy.optimize.milp` (HiGHS), jointly enforcing:
  1. Single candidate selection per term:            sum_c x_{t,c} == 1
  2. Non-degenerate self-alias exclusion:            x_{t,c} == 0 when flagged
  3. Global prompt external-asset conservation:      sum_{(t,c) covers a} x_{t,c} >= 1
  4. Linear resource balance (acquire - release):    sum_{t,c} (acq - rel) x_{t,c} == 0
  5. Sequential dataflow/coercion edge coupling:     McCormick linearization of y_{e} = x_{t1,c1} * x_{t2,c2}
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class MILPCandidateOption:
    """Single morphism candidate option at term index `term_idx`."""

    term_idx: int
    cand_idx: int
    morphism_id: str
    cost: float
    module_name: str = ""
    consumed_assets: Tuple[str, ...] = ()
    acquires_resources: Tuple[str, ...] = ()
    releases_resources: Tuple[str, ...] = ()
    is_degenerate_self_alias: bool = False


@dataclass(frozen=True)
class MILPPlanResult:
    """Outcome of solving the global derivation 0-1 ILP."""

    ok: bool
    selected_indices: Tuple[int, ...] = ()
    selected_morphism_ids: Tuple[str, ...] = ()
    total_objective: float = float("inf")
    status: str = ""
    solve_ms: float = 0.0
    diagnostics: Tuple[str, ...] = field(default_factory=tuple)


def solve_milp_derivation(
    candidates_by_term: Sequence[Sequence[MILPCandidateOption]],
    *,
    compatible_edges: Optional[Dict[Tuple[int, int, int, int], float]] = None,
    required_edges: Sequence[Tuple[int, int]] = (),
    required_assets: Sequence[str] = (),
    enforce_resource_balance: bool = True,
    time_limit_s: float = 0.25,
) -> MILPPlanResult:
    """
    Globally optimize multi-step morphism selection across `T = len(candidates_by_term)`
    ordered IntentTerms using HiGHS 0-1 MILP.
    """
    t0 = time.perf_counter()
    num_terms = len(candidates_by_term)
    if num_terms == 0:
        return MILPPlanResult(ok=True, selected_indices=(), selected_morphism_ids=(), total_objective=0.0, status="empty")
    for t_idx, opts in enumerate(candidates_by_term):
        if not opts:
            return MILPPlanResult(
                ok=False,
                status="empty_term_candidates",
                solve_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                diagnostics=(f"Term {t_idx} has zero candidate options.",),
            )

    # Index x_{t, c} decision variables
    x_idx: Dict[Tuple[int, int], int] = {}
    all_opts: List[MILPCandidateOption] = []
    for t_idx, opts in enumerate(candidates_by_term):
        for c_idx, opt in enumerate(opts):
            var_i = len(all_opts)
            x_idx[(t_idx, c_idx)] = var_i
            all_opts.append(opt)
    n_x = len(all_opts)

    # Index y_{(t1, c1, t2, c2)} edge flow variables for declared required_edges
    edge_map = dict(compatible_edges or {})
    req_edge_pairs: List[Tuple[int, int]] = list(dict.fromkeys((int(a), int(b)) for a, b in required_edges if a != b))
    edges_by_pair: Dict[Tuple[int, int], List[Tuple[int, int, int, int, float]]] = {}
    y_idx: Dict[Tuple[int, int, int, int], int] = {}
    edge_costs: List[float] = []
    for t1, t2 in req_edge_pairs:
        elist: List[Tuple[int, int, int, int, float]] = []
        for c1 in range(len(candidates_by_term[t1])):
            for c2 in range(len(candidates_by_term[t2])):
                ek = (t1, c1, t2, c2)
                if ek in edge_map:
                    yi = n_x + len(edge_costs)
                    y_idx[ek] = yi
                    c_val = float(edge_map[ek])
                    edge_costs.append(c_val)
                    elist.append((t1, c1, t2, c2, c_val))
        edges_by_pair[(t1, t2)] = elist
        if not elist:
            return MILPPlanResult(
                ok=False,
                status="disconnected_required_edge",
                solve_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                diagnostics=(f"No compatible candidate edge between term {t1} and term {t2}.",),
            )

    n_vars = n_x + len(edge_costs)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    lb_var = np.zeros(n_vars, dtype=np.float64)
    ub_var = np.ones(n_vars, dtype=np.float64)
    for var_i, opt in enumerate(all_opts):
        c_obj[var_i] = float(opt.cost)
        if opt.is_degenerate_self_alias:
            ub_var[var_i] = 0.0
    for j, ec in enumerate(edge_costs):
        c_obj[n_x + j] = ec

    rows: List[List[Tuple[int, float]]] = []
    lb_con: List[float] = []
    ub_con: List[float] = []

    # 1. Single selection per term: sum_c x_{t, c} == 1
    for t_idx, opts in enumerate(candidates_by_term):
        rows.append([(x_idx[(t_idx, c_idx)], 1.0) for c_idx in range(len(opts))])
        lb_con.append(1.0)
        ub_con.append(1.0)

    # 2. Global prompt external-asset conservation: sum_{(t,c) covers a} x_{t,c} >= 1
    for asset in dict.fromkeys(str(a).strip() for a in required_assets if str(a).strip()):
        coverers = [
            (var_i, 1.0)
            for var_i, opt in enumerate(all_opts)
            if asset in opt.consumed_assets and not opt.is_degenerate_self_alias
        ]
        if coverers:
            rows.append(coverers)
            lb_con.append(1.0)
            ub_con.append(np.inf)

    # 3. Linear resource balance: sum (acq - rel) x_{t,c} == 0 (when both acquirer & releaser exist)
    if enforce_resource_balance:
        all_acq: Set[str] = {r for opt in all_opts for r in opt.acquires_resources if r}
        all_rel: Set[str] = {r for opt in all_opts for r in opt.releases_resources if r}
        for res_nm in sorted(all_acq & all_rel):
            entries: List[Tuple[int, float]] = []
            for var_i, opt in enumerate(all_opts):
                delta = float(opt.acquires_resources.count(res_nm) - opt.releases_resources.count(res_nm))
                if delta != 0.0:
                    entries.append((var_i, delta))
            if entries:
                rows.append(entries)
                lb_con.append(0.0)
                ub_con.append(0.0)

    # 4. Dataflow/coercion edge coupling for each required edge (t1 -> t2):
    #    Exactly one compatible edge selected: sum_{(c1, c2)} y_{t1,c1,t2,c2} == 1
    #    and y binds endpoints: y_{e} <= x_{t1,c1} and y_{e} <= x_{t2,c2}
    for (t1, t2), elist in edges_by_pair.items():
        rows.append([(y_idx[(a, b, c, d)], 1.0) for a, b, c, d, _ in elist])
        lb_con.append(1.0)
        ub_con.append(1.0)
        for a, b, c, d, _ in elist:
            yi = y_idx[(a, b, c, d)]
            rows.append([(yi, 1.0), (x_idx[(a, b)], -1.0)])
            lb_con.append(-np.inf)
            ub_con.append(0.0)
            rows.append([(yi, 1.0), (x_idx[(c, d)], -1.0)])
            lb_con.append(-np.inf)
            ub_con.append(0.0)

    A = lil_matrix((len(rows), n_vars), dtype=np.float64)
    for r_i, ents in enumerate(rows):
        for c_i, v_i in ents:
            A[r_i, c_i] += v_i

    constraints = LinearConstraint(A.tocsc(), np.asarray(lb_con, dtype=np.float64), np.asarray(ub_con, dtype=np.float64))
    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = Bounds(lb_var, ub_var)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": max(0.01, float(time_limit_s))},
    )
    solve_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if not res.success or res.x is None:
        return MILPPlanResult(
            ok=False,
            status=f"infeasible_or_failed:{getattr(res, 'status', '')}",
            solve_ms=solve_ms,
            diagnostics=(str(getattr(res, "message", "MILP did not find an optimal solution.")),),
        )

    sel_idx: List[int] = []
    sel_mids: List[str] = []
    for t_idx, opts in enumerate(candidates_by_term):
        chosen_c = max(range(len(opts)), key=lambda ci: float(res.x[x_idx[(t_idx, ci)]]))
        sel_idx.append(chosen_c)
        sel_mids.append(opts[chosen_c].morphism_id)
    return MILPPlanResult(
        ok=True,
        selected_indices=tuple(sel_idx),
        selected_morphism_ids=tuple(sel_mids),
        total_objective=float(res.fun),
        status="optimal",
        solve_ms=solve_ms,
    )


__all__ = ["MILPCandidateOption", "MILPPlanResult", "solve_milp_derivation"]
