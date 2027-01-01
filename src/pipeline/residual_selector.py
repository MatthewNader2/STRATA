"""
src/pipeline/residual_selector.py — Verified Residual Synthesis selector (ResNet guarantee).

Enforces the strict monotone dominance invariant for open-world synthesis:
  Given candidate pool `[c_0 (clean identity shortcut), c_1..c_{K-1} (STRATA residual branches)]`,
  rank every candidate lexicographically on objective verification checks:
    (syntax_ok, security_ok, imports_ok, examples_pass, witness_pass, static_clean, -mdl_cost, is_identity)
  A passing identity shortcut `c_0` is never replaced by a worse or equally-scored residual branch;
  a failing `c_0` is upgraded whenever a residual branch achieves a strictly higher objective rank.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class ResidualCandidate:
    """Single open-world synthesis candidate paired with objective verification outcomes."""

    code: str
    source: str = "strata_residual"  # "identity_shortcut" | "strata_residual"
    syntax_ok: bool = False
    security_ok: bool = False
    imports_ok: bool = False
    has_executable_body: bool = True
    examples_pass: bool = False
    spec_anchors_pass: bool = True
    witness_pass: bool = False
    edge_witness_pass: bool = True
    static_clean: bool = False
    is_greedy: bool = True
    mdl_cost: float = 0.0
    diagnostics: Tuple[str, ...] = ()

    @property
    def is_identity(self) -> bool:
        return self.source == "identity_shortcut"

    @property
    def passes_objective_checks(self) -> bool:
        return bool(
            self.syntax_ok
            and self.security_ok
            and self.imports_ok
            and self.has_executable_body
            and self.examples_pass
            and self.spec_anchors_pass
            and self.witness_pass
            and self.edge_witness_pass
        )

    def objective_tuple(self) -> Tuple[int, int, int, int, int, int, int, int, int]:
        """Pure objective verification tuple (higher is strictly better)."""
        return (
            int(bool(self.syntax_ok)),
            int(bool(self.security_ok)),
            int(bool(self.imports_ok)),
            int(bool(self.has_executable_body)),
            int(bool(self.examples_pass)),
            int(bool(self.spec_anchors_pass)),
            int(bool(self.witness_pass)),
            int(bool(self.edge_witness_pass)),
            int(bool(self.static_clean)),
        )


class VerifiedResidualSelector:
    """Monotone lexicographic candidate selector preserving the ResNet identity shortcut."""

    @staticmethod
    def rank_key(
        cand: ResidualCandidate,
        *,
        prefer_identity_on_tie: bool = True,
    ) -> Tuple[int, int, int, int, int, int, int, int, int, int, int, float, int]:
        source_pref = 0 if prefer_identity_on_tie else (0 if cand.is_identity else 1)
        id_tie = 1 if (prefer_identity_on_tie and cand.is_identity) else 0
        return (
            int(bool(cand.syntax_ok)),
            int(bool(cand.security_ok)),
            int(bool(cand.imports_ok)),
            int(bool(cand.has_executable_body)),
            int(bool(cand.examples_pass)),
            int(bool(cand.spec_anchors_pass)),
            int(bool(cand.witness_pass)),
            int(bool(cand.edge_witness_pass)),
            int(bool(cand.static_clean)),
            int(bool(cand.is_greedy)),
            source_pref,
            -float(cand.mdl_cost),
            id_tie,
        )

    @classmethod
    def select_best(
        cls,
        candidates: Sequence[ResidualCandidate],
        *,
        prefer_identity_on_tie: bool = True,
    ) -> Optional[ResidualCandidate]:
        """
        Return the highest-ranked candidate under the ResNet Dominance Invariant.
        When `prefer_identity_on_tie=True` and an `identity_shortcut` candidate passes all
        objective checks, a residual candidate can only supersede it with a strictly higher
        objective verification tuple. When `prefer_identity_on_tie=False`, `identity_shortcut`
        only wins when it strictly beats every residual candidate on objective checks.
        """
        valid = [c for c in candidates if str(c.code or "").strip()]
        if not valid:
            return None

        best_id: Optional[ResidualCandidate] = None
        if prefer_identity_on_tie:
            for c in valid:
                if c.is_identity and c.passes_objective_checks:
                    if best_id is None or cls.rank_key(c, prefer_identity_on_tie=True) > cls.rank_key(
                        best_id, prefer_identity_on_tie=True
                    ):
                        best_id = c

        best_all = max(valid, key=lambda c: cls.rank_key(c, prefer_identity_on_tie=prefer_identity_on_tie))
        if prefer_identity_on_tie and best_id is not None:
            if best_all.objective_tuple() > best_id.objective_tuple():
                return best_all
            return best_id
        return best_all


__all__ = ["ResidualCandidate", "VerifiedResidualSelector"]
