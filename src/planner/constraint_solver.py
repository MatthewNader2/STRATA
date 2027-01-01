"""
src/planner/constraint_solver.py — Whole-DAG Bidirectional HM + Row-Polymorphic Solver.

Uniformly models structured schemas across domains (DataFrame columns, JSON/YAML object
keys, SQL table schemas, React/Flutter widget props) as open or closed Row Types
`Row{field_i: carrier_i | row_var}` and propagates declarative row deltas (`add`, `drop`,
`rename`, `union`) alongside bidirectional Hindley-Milner carrier subtyping constraints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from ..type_system import CarrierLattice, UnificationEnv, format_carrier, parse_carrier
except (ImportError, ValueError):
    from type_system import CarrierLattice, UnificationEnv, format_carrier, parse_carrier


@dataclass(frozen=True)
class RowType:
    """Open or closed structural row type `Row{k_i: tau_i | row_var}`."""

    fields: Dict[str, str] = field(default_factory=dict)
    row_var: Optional[str] = None

    def copy(self) -> "RowType":
        return RowType(fields=dict(self.fields), row_var=self.row_var)

    def apply_delta(
        self,
        *,
        add: Optional[Dict[str, str]] = None,
        drop: Optional[Iterable[str]] = None,
        rename: Optional[Dict[str, str]] = None,
        union: Optional["RowType"] = None,
    ) -> "RowType":
        out = dict(self.fields)
        for dk in (drop or ()):
            out.pop(str(dk), None)
        for old_k, new_k in (rename or {}).items():
            ok = str(old_k)
            nk = str(new_k)
            if ok in out:
                out[nk] = out.pop(ok)
        if union is not None:
            for uk, ut in union.fields.items():
                out.setdefault(str(uk), str(ut))
        for ak, at in (add or {}).items():
            out[str(ak)] = str(at)
        eff_rv = self.row_var if union is None else (self.row_var or union.row_var)
        return RowType(fields=out, row_var=eff_rv)

    def entails_fields(
        self,
        required: Iterable[str],
        *,
        expected_types: Optional[Dict[str, str]] = None,
        lattice: Optional[CarrierLattice] = None,
    ) -> Tuple[bool, List[str]]:
        missing_or_bad: List[str] = []
        exp_t = expected_types or {}
        for rk in required:
            rk_s = str(rk)
            if rk_s not in self.fields:
                if self.row_var is None:
                    missing_or_bad.append(f"missing_field:{rk_s}")
                continue
            want_c = exp_t.get(rk_s)
            if want_c and lattice is not None and not lattice.is_subtype(self.fields[rk_s], want_c):
                missing_or_bad.append(f"field_type_mismatch:{rk_s}({self.fields[rk_s]} !<: {want_c})")
        return (len(missing_or_bad) == 0), missing_or_bad


@dataclass(frozen=True)
class _SubtypeConstraint:
    sub: str
    sup: str


@dataclass(frozen=True)
class _RowDeltaConstraint:
    src_var: str
    dst_var: str
    add: Dict[str, str] = field(default_factory=dict)
    drop: Tuple[str, ...] = ()
    rename: Dict[str, str] = field(default_factory=dict)
    union_var: Optional[str] = None


@dataclass(frozen=True)
class _RowRequirement:
    var_name: str
    required_fields: Tuple[str, ...]
    expected_types: Dict[str, str] = field(default_factory=dict)


class ConstraintSolver:
    """Bounded fixed-point bidirectional HM carrier + row-polymorphic constraint solver."""

    def __init__(self, *, max_iterations: int = 16) -> None:
        self.max_iterations = max(1, int(max_iterations))
        self._carrier_constraints: List[_SubtypeConstraint] = []
        self._row_constraints: List[_RowDeltaConstraint] = []
        self._row_requirements: List[_RowRequirement] = []
        self._initial_rows: Dict[str, RowType] = {}

    def seed_row(self, var_name: str, row: RowType) -> None:
        self._initial_rows[str(var_name)] = row.copy()

    def add_row_requirement(
        self,
        var_name: str,
        required_fields: Sequence[str],
        *,
        expected_types: Optional[Dict[str, str]] = None,
    ) -> None:
        req_f = tuple(str(x) for x in (required_fields or ()) if str(x).strip())
        if not req_f:
            return
        self._row_requirements.append(
            _RowRequirement(
                var_name=str(var_name),
                required_fields=req_f,
                expected_types={str(k): str(v) for k, v in (expected_types or {}).items()},
            )
        )

    def add_subtype(self, sub: str, sup: str) -> None:
        self._carrier_constraints.append(_SubtypeConstraint(sub=str(sub), sup=str(sup)))

    def add_equal(self, t1: str, t2: str) -> None:
        self.add_subtype(t1, t2)
        self.add_subtype(t2, t1)

    def add_row_delta(
        self,
        src_var: str,
        dst_var: str,
        *,
        add: Optional[Dict[str, str]] = None,
        drop: Optional[Sequence[str]] = None,
        rename: Optional[Dict[str, str]] = None,
        union_var: Optional[str] = None,
    ) -> None:
        self._row_constraints.append(
            _RowDeltaConstraint(
                src_var=str(src_var),
                dst_var=str(dst_var),
                add={str(k): str(v) for k, v in (add or {}).items()},
                drop=tuple(str(x) for x in (drop or ())),
                rename={str(k): str(v) for k, v in (rename or {}).items()},
                union_var=str(union_var) if union_var else None,
            )
        )

    def solve(
        self,
        lattice: Optional[CarrierLattice] = None,
    ) -> Tuple[bool, UnificationEnv, Dict[str, RowType], List[str]]:
        lat = lattice if lattice is not None else CarrierLattice()
        uenv = UnificationEnv()
        rows: Dict[str, RowType] = {k: v.copy() for k, v in self._initial_rows.items()}
        errors: List[str] = []

        for _ in range(self.max_iterations):
            changed = False
            errors.clear()

            for c in self._carrier_constraints:
                sub_ct, _ = uenv.substitute_carrier(parse_carrier(c.sub))
                sup_ct, _ = uenv.substitute_carrier(parse_carrier(c.sup))
                before_lo = dict(uenv.carrier_lo)
                before_hi = dict(uenv.carrier_hi)
                ok = lat.is_subtype_with_env(format_carrier(sub_ct), format_carrier(sup_ct), uenv)
                if not ok:
                    errors.append(f"unsat_subtype:{format_carrier(sub_ct)} !<: {format_carrier(sup_ct)}")
                elif uenv.carrier_lo != before_lo or uenv.carrier_hi != before_hi:
                    changed = True

            for rc in self._row_constraints:
                src_row = rows.get(rc.src_var)
                if src_row is None:
                    src_row = RowType(fields={}, row_var=f"rho_{rc.src_var}")
                    rows[rc.src_var] = src_row
                u_row = rows.get(rc.union_var) if rc.union_var else None
                nxt = src_row.apply_delta(add=rc.add, drop=rc.drop, rename=rc.rename, union=u_row)
                prev = rows.get(rc.dst_var)
                if prev is None or prev.fields != nxt.fields or prev.row_var != nxt.row_var:
                    rows[rc.dst_var] = nxt
                    changed = True

            if not changed:
                break

        for req in self._row_requirements:
            row = rows.get(req.var_name)
            if row is None:
                continue
            ok_req, bad_fields = row.entails_fields(
                req.required_fields,
                expected_types=req.expected_types,
                lattice=lat,
            )
            if not ok_req:
                for bf in bad_fields:
                    errors.append(f"row_req:{req.var_name}:{bf}")

        return (len(errors) == 0), uenv, rows, errors


__all__ = ["ConstraintSolver", "RowType"]
