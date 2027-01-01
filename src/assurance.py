"""
src/assurance.py — Generalized Compositional Verification Tier Lattice over M Obligations.

Models STRATA's verification guarantees as a bounded lattice (P(O) u {bot}, <=, join, meet)
where O is an open, extensible set of formal obligations (types, typestate, linear resources,
effects, refinements, extra axes, external compiler type-checking, boundary elaboration,
behavioral witness, sandbox execution, custom domain proofs).

Projects monotonically onto canonical tier labels (`CERTIFIED_SMC`, `COMPILER_VERIFIED`,
`BOUNDARY_VERIFIED`, `OPEN_WORLD_UNVERIFIED`, `SYNTAX_ONLY`, `REFUSED`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Sequence, Tuple

SYNTAX_VALID = "SYNTAX_VALID"
SECURITY_CLEAN = "SECURITY_CLEAN"
UNIVERSE_CLOSED = "UNIVERSE_CLOSED"
TYPES_VERIFIED = "TYPES_VERIFIED"
TYPESTATE_VERIFIED = "TYPESTATE_VERIFIED"
LINEAR_RESOURCES_VERIFIED = "LINEAR_RESOURCES_VERIFIED"
EFFECTS_VERIFIED = "EFFECTS_VERIFIED"
REFINEMENTS_VERIFIED = "REFINEMENTS_VERIFIED"
EXTRA_AXES_VERIFIED = "EXTRA_AXES_VERIFIED"
COMPILER_TYPECHECKED = "COMPILER_TYPECHECKED"
BOUNDARY_VERIFIED = "BOUNDARY_VERIFIED"
WITNESS_PASSED = "WITNESS_PASSED"
SANDBOX_EXECUTED = "SANDBOX_EXECUTED"
OPEN_WORLD = "OPEN_WORLD"
CONTRACTS_VERIFIED = "CONTRACTS_VERIFIED"
ORACLE_PASSED = "ORACLE_PASSED"
EFFECT_ROW_VERIFIED = "EFFECT_ROW_VERIFIED"
MICRO_UNIVERSE_PROBED = "MICRO_UNIVERSE_PROBED"

CORE_OBLIGATIONS: Tuple[str, ...] = (
    SYNTAX_VALID,
    SECURITY_CLEAN,
    UNIVERSE_CLOSED,
    TYPES_VERIFIED,
    TYPESTATE_VERIFIED,
    LINEAR_RESOURCES_VERIFIED,
    EFFECTS_VERIFIED,
    EFFECT_ROW_VERIFIED,
    REFINEMENTS_VERIFIED,
    EXTRA_AXES_VERIFIED,
    COMPILER_TYPECHECKED,
    BOUNDARY_VERIFIED,
    CONTRACTS_VERIFIED,
    WITNESS_PASSED,
    ORACLE_PASSED,
    SANDBOX_EXECUTED,
    MICRO_UNIVERSE_PROBED,
    OPEN_WORLD,
)

_SMC_REQUIRED: Tuple[str, ...] = tuple(sorted({
    UNIVERSE_CLOSED,
    TYPES_VERIFIED,
    TYPESTATE_VERIFIED,
    LINEAR_RESOURCES_VERIFIED,
}))

_STRICT_TIERS: Tuple[str, ...] = tuple(sorted({
    "CERTIFIED_SMC",
    "COMPILER_VERIFIED",
    "BOUNDARY_VERIFIED",
}))


def _norm_obligations(items: Iterable[str]) -> Tuple[str, ...]:
    return tuple(sorted({str(x).strip().upper() for x in (items or ()) if str(x).strip()}))


def _norm_axes(items: Iterable[str]) -> Tuple[str, ...]:
    return tuple(sorted({str(x).strip().lower() for x in (items or ()) if str(x).strip()}))


@dataclass(frozen=True)
class AssuranceVector:
    """Element of the bounded compositional assurance lattice (P(O) u {bot}, <=, join, meet)."""

    obligations: Tuple[str, ...] = ()
    refused: bool = False
    active_axes: Tuple[str, ...] = ()
    max_order: int = 0

    def __post_init__(self) -> None:
        ref = bool(self.refused)
        obs = () if ref else _norm_obligations(self.obligations)
        axes = _norm_axes(self.active_axes)
        order = max(0, int(self.max_order or 0))
        object.__setattr__(self, "refused", ref)
        object.__setattr__(self, "obligations", obs)
        object.__setattr__(self, "active_axes", axes)
        object.__setattr__(self, "max_order", order)

    def leq(self, other: "AssuranceVector") -> bool:
        """Partial order self <= other (bot <= everything; otherwise subset of obligations, axes, and order)."""
        if self.refused:
            return True
        if other.refused:
            return False
        return (
            set(self.obligations).issubset(other.obligations)
            and set(self.active_axes).issubset(other.active_axes)
            and self.max_order <= other.max_order
        )

    def join(self, other: "AssuranceVector") -> "AssuranceVector":
        """Least upper bound (union of obligations established by independent checks on one artifact)."""
        if self.refused and other.refused:
            return AssuranceLattice.bottom()
        if self.refused:
            return other
        if other.refused:
            return self
        return AssuranceVector(
            obligations=tuple(sorted(set(self.obligations) | set(other.obligations))),
            refused=False,
            active_axes=self.active_axes + other.active_axes,
            max_order=max(self.max_order, other.max_order),
        )

    def meet(self, other: "AssuranceVector") -> "AssuranceVector":
        """Greatest lower bound (compositional guarantee preserved across composed sub-components)."""
        if self.refused or other.refused:
            return AssuranceLattice.bottom()
        shared_axes = tuple(sorted(set(self.active_axes) & set(other.active_axes)))
        return AssuranceVector(
            obligations=tuple(sorted(set(self.obligations) & set(other.obligations))),
            refused=False,
            active_axes=shared_axes,
            max_order=min(self.max_order, other.max_order),
        )

    def with_obligations(self, *obs: str) -> "AssuranceVector":
        """Return a new vector with additional verified obligations (no-op on bottom/refused)."""
        if self.refused:
            return self
        return AssuranceVector(
            obligations=tuple(sorted(set(self.obligations) | set(_norm_obligations(obs)))),
            refused=False,
            active_axes=self.active_axes,
            max_order=self.max_order,
        )

    def canonical_tier(self) -> str:
        """Monotone projection from the assurance lattice to canonical STRATA tier names."""
        if self.refused:
            return "REFUSED"
        if set(_SMC_REQUIRED).issubset(self.obligations):
            return "CERTIFIED_SMC"
        if COMPILER_TYPECHECKED in self.obligations and SECURITY_CLEAN in self.obligations:
            return "COMPILER_VERIFIED"
        if BOUNDARY_VERIFIED in self.obligations:
            return "BOUNDARY_VERIFIED"
        if SYNTAX_VALID in self.obligations and OPEN_WORLD in self.obligations:
            return "OPEN_WORLD_UNVERIFIED"
        if SYNTAX_VALID in self.obligations:
            return "SYNTAX_ONLY"
        return "REFUSED"

    def is_strictly_certified(self) -> bool:
        return self.canonical_tier() in _STRICT_TIERS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "refused": self.refused,
            "obligations": sorted(self.obligations),
            "active_axes": list(self.active_axes),
            "max_order": self.max_order,
            "canonical_tier": self.canonical_tier(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AssuranceVector":
        if not isinstance(data, dict):
            return AssuranceLattice.bottom()
        ref = bool(data.get("refused", False))
        raw_obs = data.get("obligations") or ()
        raw_axes = data.get("active_axes") or ()
        raw_order = data.get("max_order", 0)
        try:
            order = max(0, int(raw_order or 0))
        except (TypeError, ValueError):
            order = 0
        return cls(
            obligations=() if ref else _norm_obligations(raw_obs),
            refused=ref,
            active_axes=tuple(str(a) for a in raw_axes),
            max_order=order,
        )


class AssuranceLattice:
    """Constructors and compositional combinators for `AssuranceVector`."""

    @staticmethod
    def bottom() -> AssuranceVector:
        return AssuranceVector(obligations=(), refused=True)

    @staticmethod
    def for_smc_derivation(
        *,
        active_axes: Iterable[str] = (),
        max_order: int = 0,
        has_refinements: bool = False,
        has_effects: bool = False,
        compiler_checked: bool = False,
        witness_passed: bool = False,
        sandbox_executed: bool = False,
        extra_obligations: Iterable[str] = (),
    ) -> AssuranceVector:
        axes_t = _norm_axes(active_axes)
        obs = {
            SYNTAX_VALID,
            SECURITY_CLEAN,
            UNIVERSE_CLOSED,
            TYPES_VERIFIED,
            TYPESTATE_VERIFIED,
            LINEAR_RESOURCES_VERIFIED,
        }
        if has_refinements:
            obs.add(REFINEMENTS_VERIFIED)
        if has_effects:
            obs.add(EFFECTS_VERIFIED)
        if len(axes_t) > 5:
            obs.add(EXTRA_AXES_VERIFIED)
        if compiler_checked:
            obs.add(COMPILER_TYPECHECKED)
        if witness_passed:
            obs.add(WITNESS_PASSED)
        if sandbox_executed:
            obs.add(SANDBOX_EXECUTED)
        obs.update(_norm_obligations(extra_obligations))
        return AssuranceVector(
            obligations=tuple(sorted(obs)),
            refused=False,
            active_axes=axes_t,
            max_order=max_order,
        )

    @staticmethod
    def for_compiler_verified(
        *,
        syntax_valid: bool = True,
        security_clean: bool = True,
        compiler_checked: bool = True,
        universe_closed: bool = False,
        witness_passed: bool = False,
        sandbox_executed: bool = False,
        active_axes: Iterable[str] = (),
        max_order: int = 0,
        extra_obligations: Iterable[str] = (),
    ) -> AssuranceVector:
        obs = set(_norm_obligations(extra_obligations))
        if syntax_valid:
            obs.add(SYNTAX_VALID)
        if security_clean:
            obs.add(SECURITY_CLEAN)
        if compiler_checked:
            obs.add(COMPILER_TYPECHECKED)
        if universe_closed:
            obs.add(UNIVERSE_CLOSED)
        if witness_passed:
            obs.add(WITNESS_PASSED)
        if sandbox_executed:
            obs.add(SANDBOX_EXECUTED)
        return AssuranceVector(
            obligations=tuple(sorted(obs)),
            refused=False,
            active_axes=_norm_axes(active_axes),
            max_order=max_order,
        )

    @staticmethod
    def for_boundary_verified(
        *,
        syntax_valid: bool = True,
        security_clean: bool = True,
        witness_passed: bool = False,
        sandbox_executed: bool = False,
        active_axes: Iterable[str] = (),
        max_order: int = 0,
        extra_obligations: Iterable[str] = (),
    ) -> AssuranceVector:
        obs = {BOUNDARY_VERIFIED}
        obs.update(_norm_obligations(extra_obligations))
        if syntax_valid:
            obs.add(SYNTAX_VALID)
        if security_clean:
            obs.add(SECURITY_CLEAN)
        if witness_passed:
            obs.add(WITNESS_PASSED)
        if sandbox_executed:
            obs.add(SANDBOX_EXECUTED)
        return AssuranceVector(
            obligations=tuple(sorted(obs)),
            refused=False,
            active_axes=_norm_axes(active_axes),
            max_order=max_order,
        )

    @staticmethod
    def from_tier(
        tier: str,
        *,
        active_axes: Iterable[str] = (),
        max_order: int = 0,
        sandbox_executed: bool = False,
        extra_obligations: Iterable[str] = (),
    ) -> AssuranceVector:
        t = str(tier or "REFUSED").strip().upper()
        if t == "CERTIFIED_SMC":
            return AssuranceLattice.for_smc_derivation(
                active_axes=active_axes,
                max_order=max_order,
                sandbox_executed=sandbox_executed,
                extra_obligations=extra_obligations,
            )
        if t == "COMPILER_VERIFIED":
            return AssuranceLattice.for_compiler_verified(
                active_axes=active_axes,
                max_order=max_order,
                sandbox_executed=sandbox_executed,
                extra_obligations=extra_obligations,
            )
        if t == "BOUNDARY_VERIFIED":
            return AssuranceLattice.for_boundary_verified(
                active_axes=active_axes,
                max_order=max_order,
                sandbox_executed=sandbox_executed,
                extra_obligations=extra_obligations,
            )
        if t == "OPEN_WORLD_UNVERIFIED":
            obs = {SYNTAX_VALID, OPEN_WORLD} | set(_norm_obligations(extra_obligations))
            if sandbox_executed:
                obs.add(SANDBOX_EXECUTED)
            return AssuranceVector(
                obligations=tuple(sorted(obs)),
                refused=False,
                active_axes=_norm_axes(active_axes),
                max_order=max_order,
            )
        if t == "SYNTAX_ONLY":
            obs = {SYNTAX_VALID} | set(_norm_obligations(extra_obligations))
            if sandbox_executed:
                obs.add(SANDBOX_EXECUTED)
            return AssuranceVector(
                obligations=tuple(sorted(obs)),
                refused=False,
                active_axes=_norm_axes(active_axes),
                max_order=max_order,
            )
        return AssuranceLattice.bottom()

    @staticmethod
    def from_pog(
        pog: Any,
        *,
        active_axes: Iterable[str] = (),
        max_order: int = 0,
    ) -> AssuranceVector:
        """Project a live `ProofObligationGraph` honestly into an `AssuranceVector`."""
        if pog is None or not hasattr(pog, "to_assurance_vector"):
            return AssuranceLattice.bottom()
        return pog.to_assurance_vector(
            active_axes=_norm_axes(active_axes),
            max_order=max_order,
        )

    @staticmethod
    def compose_sequential(vectors: Sequence[AssuranceVector]) -> AssuranceVector:
        """Compositional meet across sequentially composed sub-components."""
        if not vectors:
            return AssuranceLattice.bottom()
        acc = vectors[0]
        for v in vectors[1:]:
            acc = acc.meet(v)
            if acc.refused:
                return acc
        return acc


__all__ = [
    "BOUNDARY_VERIFIED",
    "COMPILER_TYPECHECKED",
    "CONTRACTS_VERIFIED",
    "CORE_OBLIGATIONS",
    "EFFECTS_VERIFIED",
    "EFFECT_ROW_VERIFIED",
    "EXTRA_AXES_VERIFIED",
    "LINEAR_RESOURCES_VERIFIED",
    "MICRO_UNIVERSE_PROBED",
    "OPEN_WORLD",
    "ORACLE_PASSED",
    "REFINEMENTS_VERIFIED",
    "SANDBOX_EXECUTED",
    "SECURITY_CLEAN",
    "SYNTAX_VALID",
    "TYPESTATE_VERIFIED",
    "TYPES_VERIFIED",
    "UNIVERSE_CLOSED",
    "WITNESS_PASSED",
    "AssuranceLattice",
    "AssuranceVector",
]
