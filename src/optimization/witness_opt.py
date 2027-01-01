"""
src/optimization/witness_opt.py — Coupled continuous numeric witness feasibility solver.

Projects an interior target point onto coupled linear/nonlinear parameter refinements
(box bounds, simplex/sum equalities, strict ordering inequalities, L2-norm constraints)
using SLSQP so witness synthesis respects coupled invariants instead of sampling blindly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class CoupledConstraint:
    """
    Declarative coupled constraint over named numeric variables:
      - kind="sum_eq":     sum(vars) == target
      - kind="lt":         vars[0] + eps <= vars[1]
      - kind="le":         vars[0] <= vars[1]
      - kind="l2_norm_eq": sqrt(sum(x_i^2)) == target
    """

    kind: str
    vars: Tuple[str, ...]
    target: float = 0.0
    eps: float = 1e-3


def solve_feasible_numeric_witness(
    var_names: Sequence[str],
    linear_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    coupled_constraints: Sequence[CoupledConstraint] = (),
    *,
    target_point: Optional[Dict[str, float]] = None,
    tol: float = 1e-4,
) -> Optional[Dict[str, float]]:
    """
    Return a guaranteed-feasible interior witness dictionary satisfying all box bounds
    and coupled constraints, or `None` if provably infeasible.
    """
    names = [str(v).strip() for v in var_names if str(v).strip()]
    if not names:
        return {}
    idx_map = {nm: i for i, nm in enumerate(names)}
    n = len(names)
    bmap = dict(linear_bounds or {})

    bounds: List[Tuple[Optional[float], Optional[float]]] = []
    x0 = np.zeros(n, dtype=np.float64)
    for i, nm in enumerate(names):
        lo, hi = bmap.get(nm, (None, None))
        if lo is not None and hi is not None and float(lo) > float(hi) + tol:
            return None
        bounds.append((float(lo) if lo is not None else None, float(hi) if hi is not None else None))
        if target_point and nm in target_point:
            x0[i] = float(target_point[nm])
        elif lo is not None and hi is not None:
            x0[i] = 0.5 * (float(lo) + float(hi))
        elif lo is not None:
            x0[i] = float(lo) + 1.0
        elif hi is not None:
            x0[i] = float(hi) - 1.0
        else:
            x0[i] = 1.0

    scipy_cons: List[Dict[str, object]] = []
    for cc in coupled_constraints:
        if any(v not in idx_map for v in cc.vars):
            continue
        idxs = [idx_map[v] for v in cc.vars]
        if cc.kind == "sum_eq":
            tgt = float(cc.target)
            scipy_cons.append({
                "type": "eq",
                "fun": lambda x, ii=idxs, t=tgt: float(np.sum(x[ii]) - t),
            })
        elif cc.kind == "l2_norm_eq":
            tgt = float(cc.target)
            scipy_cons.append({
                "type": "eq",
                "fun": lambda x, ii=idxs, t=tgt: float(np.sqrt(np.sum(x[ii] ** 2) + 1e-18) - t),
            })
        elif cc.kind in ("lt", "le") and len(idxs) == 2:
            i0, i1 = idxs
            margin = float(cc.eps) if cc.kind == "lt" else 0.0
            scipy_cons.append({
                "type": "ineq",
                "fun": lambda x, a=i0, b=i1, m=margin: float(x[b] - x[a] - m),
            })

    x_ref = x0.copy()

    def _obj(x: np.ndarray) -> float:
        diff = x - x_ref
        return float(0.5 * np.dot(diff, diff))

    def _grad(x: np.ndarray) -> np.ndarray:
        return x - x_ref

    res = minimize(
        _obj,
        x0,
        method="SLSQP",
        jac=_grad,
        bounds=bounds,
        constraints=scipy_cons,
        options={"ftol": 1e-9, "maxiter": 200},
    )
    if not res.success or res.x is None or not np.all(np.isfinite(res.x)):
        return None

    x_sol = res.x
    # Verify feasibility strictly within tolerance
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None and x_sol[i] < lo - tol:
            return None
        if hi is not None and x_sol[i] > hi + tol:
            return None
    for cc in coupled_constraints:
        if any(v not in idx_map for v in cc.vars):
            continue
        idxs = [idx_map[v] for v in cc.vars]
        if cc.kind == "sum_eq" and abs(float(np.sum(x_sol[idxs]) - cc.target)) > tol * 10.0:
            return None
        if cc.kind == "l2_norm_eq" and abs(float(np.linalg.norm(x_sol[idxs]) - cc.target)) > tol * 10.0:
            return None
        if cc.kind == "lt" and (x_sol[idxs[1]] - x_sol[idxs[0]]) < float(cc.eps) - tol * 10.0:
            return None
        if cc.kind == "le" and (x_sol[idxs[1]] - x_sol[idxs[0]]) < -tol * 10.0:
            return None
    return {nm: float(x_sol[i]) for i, nm in enumerate(names)}


@dataclass(frozen=True)
class MinimaxWitnessResult:
    """Result of adversarial worst-case input search over valid witness domains."""

    best_point: Dict[str, float]
    max_violation: float
    found_failure: bool
    evaluations: int
    method: str


def solve_minimax_adversarial_witness(
    eval_violation_fn,
    var_names: Sequence[str],
    linear_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    *,
    coupled_constraints: Sequence[CoupledConstraint] = (),
    n_restarts: int = 6,
    failure_threshold: float = 1e-6,
    seed: int = 42,
) -> MinimaxWitnessResult:
    """
    Search the valid domain for an input x* maximizing `eval_violation_fn(point_dict)`
    (e.g., residual error, contract violation, or `+inf` / huge sentinel on exception):

        x* = argmax_{x in X_valid} Violation(f, x)

    Combines boundary/corner probes, feasible interior seeding from
    `solve_feasible_numeric_witness`, and multi-start bounded Nelder-Mead refinement.
    """
    names = [str(v).strip() for v in var_names if str(v).strip()]
    if not names:
        try:
            v0 = float(eval_violation_fn({}))
        except Exception:
            v0 = float("inf")
        return MinimaxWitnessResult({}, v0, v0 > failure_threshold, 1, "direct")

    bmap = dict(linear_bounds or {})
    lo_vec = np.array(
        [float(bmap.get(nm, (-10.0, 10.0))[0] if bmap.get(nm, (None, None))[0] is not None else -10.0) for nm in names],
        dtype=np.float64,
    )
    hi_vec = np.array(
        [float(bmap.get(nm, (-10.0, 10.0))[1] if bmap.get(nm, (None, None))[1] is not None else 10.0) for nm in names],
        dtype=np.float64,
    )
    # Guard inverted bounds cleanly
    hi_vec = np.maximum(lo_vec + 1e-9, hi_vec)

    def _constraints_ok(pt: Dict[str, float]) -> bool:
        for cc in coupled_constraints:
            if any(v not in pt for v in cc.vars):
                continue
            vals = [float(pt[v]) for v in cc.vars]
            if cc.kind == "sum_eq" and abs(sum(vals) - float(cc.target)) > 1e-2:
                return False
            if cc.kind == "l2_norm_eq" and abs(float(np.linalg.norm(vals)) - float(cc.target)) > 1e-2:
                return False
            if cc.kind == "lt" and len(vals) == 2 and (vals[1] - vals[0]) < float(cc.eps) - 1e-3:
                return False
            if cc.kind == "le" and len(vals) == 2 and (vals[1] - vals[0]) < -1e-3:
                return False
        return True

    eval_count = 0
    best_x = 0.5 * (lo_vec + hi_vec)
    best_v = -float("inf")

    def _eval_vec(x_raw: np.ndarray) -> float:
        nonlocal eval_count, best_x, best_v
        x_c = np.clip(np.asarray(x_raw, dtype=np.float64), lo_vec, hi_vec)
        pt = {nm: float(x_c[i]) for i, nm in enumerate(names)}
        if coupled_constraints and not _constraints_ok(pt):
            return -1e9
        eval_count += 1
        try:
            val = float(eval_violation_fn(pt))
            if not np.isfinite(val):
                val = 1e12 if val > 0 or np.isnan(val) else -1e12
        except Exception:
            val = 1e12
        if val > best_v:
            best_v = val
            best_x = x_c.copy()
        return val

    # Build deterministic multi-start seeds: interior feasible point + extremes + random
    seeds: List[np.ndarray] = []
    feas = solve_feasible_numeric_witness(names, linear_bounds=bmap, coupled_constraints=coupled_constraints)
    if feas is not None:
        seeds.append(np.array([feas[nm] for nm in names], dtype=np.float64))
    else:
        seeds.append(0.5 * (lo_vec + hi_vec))
    if not coupled_constraints:
        seeds.append(lo_vec.copy())
        seeds.append(hi_vec.copy())
        if len(names) >= 1:
            alt = lo_vec.copy()
            alt[0] = hi_vec[0]
            seeds.append(alt)

    rng = np.random.default_rng(int(seed))
    while len(seeds) < max(2, int(n_restarts)):
        s_pt = rng.uniform(lo_vec, hi_vec)
        if coupled_constraints:
            t_dict = {nm: float(s_pt[i]) for i, nm in enumerate(names)}
            proj = solve_feasible_numeric_witness(
                names, linear_bounds=bmap, coupled_constraints=coupled_constraints, target_point=t_dict
            )
            if proj is not None:
                s_pt = np.array([proj[nm] for nm in names], dtype=np.float64)
        seeds.append(s_pt)

    for s_vec in seeds[: max(1, int(n_restarts))]:
        _eval_vec(s_vec)
        if best_v >= 1e11:
            break
        try:
            minimize(
                lambda x: -_eval_vec(x),
                s_vec,
                method="Nelder-Mead",
                options={"maxiter": 60, "xatol": 1e-3, "fatol": 1e-4},
            )
        except Exception:
            continue
        if best_v >= 1e11:
            break

    best_pt = {nm: float(best_x[i]) for i, nm in enumerate(names)}
    if not np.isfinite(best_v):
        best_v = 0.0
    return MinimaxWitnessResult(
        best_point=best_pt,
        max_violation=float(best_v),
        found_failure=bool(best_v > float(failure_threshold)),
        evaluations=eval_count,
        method="multistart_nelder_mead",
    )


__all__ = [
    "CoupledConstraint",
    "MinimaxWitnessResult",
    "solve_feasible_numeric_witness",
    "solve_minimax_adversarial_witness",
]
