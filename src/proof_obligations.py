"""
src/proof_obligations.py — Unified Proof-Obligation Graph & Topological CEGIS (Layer P).

Models all verification obligations as an explicit DAG over `AssuranceVector` nodes.
Repair priority ranks and minimal root-cause cutsets are derived strictly from DAG
topological depth — eliminating hardcoded integer severity lookup tables.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .assurance import (
        BOUNDARY_VERIFIED,
        COMPILER_TYPECHECKED,
        CONTRACTS_VERIFIED,
        EFFECT_ROW_VERIFIED,
        LINEAR_RESOURCES_VERIFIED,
        ORACLE_PASSED,
        REFINEMENTS_VERIFIED,
        SANDBOX_EXECUTED,
        SECURITY_CLEAN,
        SYNTAX_VALID,
        TYPES_VERIFIED,
        TYPESTATE_VERIFIED,
        UNIVERSE_CLOSED,
        WITNESS_PASSED,
        AssuranceLattice,
        AssuranceVector,
    )
except (ImportError, ValueError):
    from assurance import (
        BOUNDARY_VERIFIED,
        COMPILER_TYPECHECKED,
        CONTRACTS_VERIFIED,
        EFFECT_ROW_VERIFIED,
        LINEAR_RESOURCES_VERIFIED,
        ORACLE_PASSED,
        REFINEMENTS_VERIFIED,
        SANDBOX_EXECUTED,
        SECURITY_CLEAN,
        SYNTAX_VALID,
        TYPES_VERIFIED,
        TYPESTATE_VERIFIED,
        UNIVERSE_CLOSED,
        WITNESS_PASSED,
        AssuranceLattice,
        AssuranceVector,
    )

SEMANTIC_ENTAILMENT = "SEMANTIC_ENTAILMENT"
OBLIGATION_STATUSES: Tuple[str, ...] = ("PENDING", "DISCHARGED", "FAILED", "SKIPPED")

# Canonical 5-layer DAG: node_id -> (dependency_ids, repair_operator)
# Depths derived by longest path from roots:
#   depth 0 (rank 5): SYNTAX_VALID, SECURITY_CLEAN
#   depth 1 (rank 4): UNIVERSE_CLOSED, COMPILER_TYPECHECKED, BOUNDARY_VERIFIED
#   depth 2 (rank 3): TYPES_VERIFIED, TYPESTATE_VERIFIED, LINEAR_RESOURCES_VERIFIED,
#                     EFFECT_ROW_VERIFIED, REFINEMENTS_VERIFIED
#   depth 3 (rank 2): SEMANTIC_ENTAILMENT, CONTRACTS_VERIFIED
#   depth 4 (rank 1): WITNESS_PASSED, ORACLE_PASSED, SANDBOX_EXECUTED
_CANONICAL_POG_SPEC: Dict[str, Tuple[Tuple[str, ...], str]] = {
    SYNTAX_VALID: ((), "syntax_repair"),
    SECURITY_CLEAN: ((), "security_refusal"),
    UNIVERSE_CLOSED: ((SYNTAX_VALID, SECURITY_CLEAN), "symbol_retrieval_repair"),
    COMPILER_TYPECHECKED: ((SYNTAX_VALID, SECURITY_CLEAN), "compiler_diag_repair"),
    BOUNDARY_VERIFIED: ((SYNTAX_VALID, SECURITY_CLEAN), "elaboration_repair"),
    TYPES_VERIFIED: ((UNIVERSE_CLOSED,), "type_coercion_repair"),
    TYPESTATE_VERIFIED: ((UNIVERSE_CLOSED,), "typestate_transition_repair"),
    LINEAR_RESOURCES_VERIFIED: ((UNIVERSE_CLOSED,), "resource_release_repair"),
    EFFECT_ROW_VERIFIED: ((UNIVERSE_CLOSED,), "effect_confinement_repair"),
    REFINEMENTS_VERIFIED: ((UNIVERSE_CLOSED,), "refinement_smt_repair"),
    SEMANTIC_ENTAILMENT: (
        (
            TYPES_VERIFIED,
            TYPESTATE_VERIFIED,
            LINEAR_RESOURCES_VERIFIED,
            EFFECT_ROW_VERIFIED,
            REFINEMENTS_VERIFIED,
        ),
        "cegis_entailment_repair",
    ),
    CONTRACTS_VERIFIED: (
        (
            TYPES_VERIFIED,
            TYPESTATE_VERIFIED,
            LINEAR_RESOURCES_VERIFIED,
            EFFECT_ROW_VERIFIED,
            REFINEMENTS_VERIFIED,
        ),
        "contract_frame_repair",
    ),
    WITNESS_PASSED: ((SEMANTIC_ENTAILMENT,), "witness_counterexample_repair"),
    ORACLE_PASSED: ((SEMANTIC_ENTAILMENT,), "metamorphic_counterexample_repair"),
    SANDBOX_EXECUTED: ((SEMANTIC_ENTAILMENT,), "runtime_exception_repair"),
}

_REFUSAL_TO_OBLIGATION: Dict[str, str] = {
    # Depth 0 (rank 5)
    "SYNTAX_ERROR": SYNTAX_VALID,
    "STRUCTURAL_DAG_INVALID": SYNTAX_VALID,
    "SLM_COMPILE_ERROR": SYNTAX_VALID,
    "FORMAL_SYNTAX_ERROR": SYNTAX_VALID,
    "INVALID_IR": SYNTAX_VALID,
    "SECURITY_VIOLATION": SECURITY_CLEAN,
    # Depth 1 (rank 4)
    "OUT_OF_UNIVERSE": UNIVERSE_CLOSED,
    "OUT_OF_UNIVERSE_SYMBOL": UNIVERSE_CLOSED,
    "NO_MATCHING_OPERATION": UNIVERSE_CLOSED,
    "UNAVAILABLE_DOMAIN": UNIVERSE_CLOSED,
    "MISSING_EXTERNAL_ASSET": UNIVERSE_CLOSED,
    # Depth 2 (rank 3)
    "TYPE_MISMATCH": TYPES_VERIFIED,
    "UNCOMPOSABLE_TYPES": TYPES_VERIFIED,
    "TYPESTATE_MISMATCH": TYPESTATE_VERIFIED,
    "UNCLOSED_RESOURCE": LINEAR_RESOURCES_VERIFIED,
    "UNBALANCED_LOOP_RESOURCES": LINEAR_RESOURCES_VERIFIED,
    "UNBALANCED_BRANCH_RESOURCES": LINEAR_RESOURCES_VERIFIED,
    "UNCLOSED_LAMBDA_RESOURCE": LINEAR_RESOURCES_VERIFIED,
    "LINEAR_CLOSURE_CAPTURE_VIOLATION": LINEAR_RESOURCES_VERIFIED,
    "EFFECT_ROW_VIOLATION": EFFECT_ROW_VERIFIED,
    "INPUT_VAR_CLOBBERED": EFFECT_ROW_VERIFIED,
    "REFINEMENT_VIOLATION": REFINEMENTS_VERIFIED,
    "UNIT_MISMATCH": REFINEMENTS_VERIFIED,
    "FORMAT_MISMATCH": REFINEMENTS_VERIFIED,
    "UNDER_SPECIFIED": TYPES_VERIFIED,
    "COMPILER_ERROR": TYPES_VERIFIED,
    # Depth 3 (rank 2)
    "ENTAILMENT_MISMATCH": SEMANTIC_ENTAILMENT,
    "AMBIGUOUS_DERIVATION": SEMANTIC_ENTAILMENT,
    "CONTRACT_VIOLATION": CONTRACTS_VERIFIED,
    # Depth 4 (rank 1)
    "WITNESS_FAILED": WITNESS_PASSED,
    "VERIFIER_FAILED": WITNESS_PASSED,
    "ORACLE_FAILED": ORACLE_PASSED,
}


@dataclass(frozen=True)
class ProofObligation:
    """Single typed node in a `ProofObligationGraph`."""

    obligation_id: str
    kind: str
    status: str = "PENDING"
    witness_payload: Optional[Dict[str, Any]] = None
    repair_operator: str = ""
    dependency_ids: Tuple[str, ...] = ()
    refusal_kind: Optional[str] = None
    diagnostic: str = ""

    def __post_init__(self) -> None:
        st = str(self.status or "PENDING").strip().upper()
        if st not in OBLIGATION_STATUSES:
            st = "PENDING"
        object.__setattr__(self, "status", st)
        deps = tuple(sorted({str(d).strip() for d in (self.dependency_ids or ()) if str(d).strip()}))
        object.__setattr__(self, "dependency_ids", deps)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "kind": self.kind,
            "status": self.status,
            "witness_payload": self.witness_payload,
            "repair_operator": self.repair_operator,
            "dependency_ids": list(self.dependency_ids),
            "refusal_kind": self.refusal_kind,
            "diagnostic": self.diagnostic,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProofObligation":
        return cls(
            obligation_id=str(data.get("obligation_id") or ""),
            kind=str(data.get("kind") or ""),
            status=str(data.get("status") or "PENDING"),
            witness_payload=data.get("witness_payload") if isinstance(data.get("witness_payload"), dict) else None,
            repair_operator=str(data.get("repair_operator") or ""),
            dependency_ids=tuple(str(d) for d in (data.get("dependency_ids") or ())),
            refusal_kind=str(data["refusal_kind"]) if data.get("refusal_kind") else None,
            diagnostic=str(data.get("diagnostic") or ""),
        )


class ProofObligationGraph:
    """DAG of typed proof obligations with topological priority ranking and cutset extraction."""

    def __init__(self, obligations: Optional[Sequence[ProofObligation]] = None) -> None:
        self._nodes: Dict[str, ProofObligation] = {}
        self._cached_topo_order: Optional[Tuple[str, ...]] = None
        self._cached_topo_depths: Optional[Dict[str, int]] = None
        for ob in obligations or ():
            if ob.obligation_id:
                self._nodes[ob.obligation_id] = ob

    def _invalidate_topo_cache(self) -> None:
        self._cached_topo_order = None
        self._cached_topo_depths = None

    @classmethod
    def from_canonical_template(cls) -> "ProofObligationGraph":
        nodes = [
            ProofObligation(
                obligation_id=oid,
                kind=oid,
                status="PENDING",
                repair_operator=op,
                dependency_ids=deps,
            )
            for oid, (deps, op) in _CANONICAL_POG_SPEC.items()
        ]
        return cls(nodes)

    @classmethod
    def from_assurance_vector(
        cls,
        av: AssuranceVector,
        *,
        refusal_kind: Optional[str] = None,
        diagnostic: str = "",
    ) -> "ProofObligationGraph":
        graph = cls.from_canonical_template()
        obs_set = set(av.obligations) if not av.refused else set()
        failed_id = cls.obligation_for_refusal(refusal_kind) if (av.refused and refusal_kind) else None
        for oid, node in list(graph._nodes.items()):
            if oid in obs_set:
                graph._nodes[oid] = replace(node, status="DISCHARGED")
            elif failed_id is not None and oid == failed_id:
                graph._nodes[oid] = replace(
                    node,
                    status="FAILED",
                    refusal_kind=refusal_kind,
                    diagnostic=diagnostic,
                )
            elif av.refused and failed_id is None and oid == SYNTAX_VALID:
                graph._nodes[oid] = replace(
                    node,
                    status="FAILED",
                    refusal_kind=refusal_kind or "REFUSED",
                    diagnostic=diagnostic,
                )
            else:
                graph._nodes[oid] = replace(node, status="SKIPPED")
        return graph

    @staticmethod
    def obligation_for_refusal(refusal_kind: Optional[str]) -> Optional[str]:
        key = str(refusal_kind or "").strip().upper()
        if not key:
            return None
        return _REFUSAL_TO_OBLIGATION.get(key)

    @classmethod
    def default_priority_for_refusal(cls, refusal_kind: Optional[str]) -> int:
        """Return DAG-derived topological priority rank for `refusal_kind`."""
        oid = cls.obligation_for_refusal(refusal_kind)
        if oid is None:
            oid = TYPES_VERIFIED
        return _CANONICAL_TEMPLATE.priority_rank(oid)

    def add_obligation(self, ob: ProofObligation) -> None:
        self._nodes[ob.obligation_id] = ob
        self._invalidate_topo_cache()

    def get(self, obligation_id: str) -> Optional[ProofObligation]:
        return self._nodes.get(obligation_id)

    def obligations(self) -> Tuple[ProofObligation, ...]:
        return tuple(self._nodes[k] for k in sorted(self._nodes.keys()))

    def set_status(
        self,
        obligation_id: str,
        status: str,
        *,
        refusal_kind: Optional[str] = None,
        diagnostic: str = "",
        witness_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        node = self._nodes.get(obligation_id)
        if node is None:
            return
        self._nodes[obligation_id] = replace(
            node,
            status=status,
            refusal_kind=refusal_kind if refusal_kind is not None else node.refusal_kind,
            diagnostic=diagnostic if diagnostic else node.diagnostic,
            witness_payload=witness_payload if witness_payload is not None else node.witness_payload,
        )

    def validate_acyclic(self) -> Tuple[bool, Optional[str]]:
        """Validate DAG acyclicity via Kahn's algorithm."""
        in_deg: Dict[str, int] = {oid: 0 for oid in self._nodes}
        children: Dict[str, List[str]] = {oid: [] for oid in self._nodes}
        for oid, node in self._nodes.items():
            for dep in node.dependency_ids:
                if dep in self._nodes:
                    in_deg[oid] += 1
                    children[dep].append(oid)
        queue = sorted(oid for oid, d in in_deg.items() if d == 0)
        visited = 0
        while queue:
            cur = queue.pop(0)
            visited += 1
            for ch in sorted(children[cur]):
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    queue.append(ch)
        if visited != len(self._nodes):
            return False, "cycle_detected_in_pog"
        return True, None

    def topological_order(self) -> Tuple[str, ...]:
        if self._cached_topo_order is not None:
            return self._cached_topo_order
        in_deg: Dict[str, int] = {oid: 0 for oid in self._nodes}
        children: Dict[str, List[str]] = {oid: [] for oid in self._nodes}
        for oid, node in self._nodes.items():
            for dep in node.dependency_ids:
                if dep in self._nodes:
                    in_deg[oid] += 1
                    children[dep].append(oid)
        queue = sorted(oid for oid, d in in_deg.items() if d == 0)
        order: List[str] = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for ch in sorted(children[cur]):
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    queue.append(ch)
            queue.sort()
        self._cached_topo_order = tuple(order)
        return self._cached_topo_order

    def topological_depths(self) -> Dict[str, int]:
        """Compute longest directed path length from any root node (cached per topology)."""
        if self._cached_topo_depths is not None:
            return self._cached_topo_depths
        order = self.topological_order()
        depths: Dict[str, int] = {}
        for oid in order:
            node = self._nodes[oid]
            dep_depths = [depths[d] for d in node.dependency_ids if d in depths]
            depths[oid] = (max(dep_depths) + 1) if dep_depths else 0
        self._cached_topo_depths = depths
        return depths

    def priority_rank(self, obligation_id: str) -> int:
        """
        Derive repair priority strictly from DAG topological depth:
        `max_depth - depth[obligation_id] + 1` (roots highest priority).
        """
        depths = self.topological_depths()
        if not depths:
            return 1
        max_d = max(depths.values())
        d = depths.get(obligation_id, max_d // 2)
        return max(1, (max_d - d) + 1)

    def _ancestors(self, obligation_id: str) -> Set[str]:
        seen: Set[str] = set()
        stack: List[str] = list(self._nodes[obligation_id].dependency_ids) if obligation_id in self._nodes else []
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in self._nodes:
                continue
            seen.add(cur)
            stack.extend(self._nodes[cur].dependency_ids)
        return seen

    def failed_cutset(self) -> Tuple[ProofObligation, ...]:
        """Return minimal root-cause frontier: failed nodes with no failed ancestor."""
        failed_ids = {oid for oid, nd in self._nodes.items() if nd.status == "FAILED"}
        if not failed_ids:
            return ()
        roots: List[ProofObligation] = []
        for oid in failed_ids:
            if not (self._ancestors(oid) & failed_ids):
                roots.append(self._nodes[oid])
        roots.sort(key=lambda ob: (-self.priority_rank(ob.obligation_id), ob.obligation_id))
        return tuple(roots)

    def has_failures(self) -> bool:
        return any(nd.status == "FAILED" for nd in self._nodes.values())

    def to_assurance_vector(
        self,
        *,
        active_axes: Sequence[str] = (),
        max_order: int = 0,
    ) -> AssuranceVector:
        if self.has_failures():
            return AssuranceLattice.bottom()
        discharged: List[str] = []
        for oid, nd in self._nodes.items():
            if nd.status != "DISCHARGED":
                continue
            ancs = self._ancestors(oid)
            if any(
                anc_id in self._nodes and self._nodes[anc_id].status == "FAILED"
                for anc_id in ancs
            ):
                continue
            discharged.append(nd.kind)
        discharged_tup = tuple(sorted(set(discharged)))
        if not discharged_tup:
            return AssuranceLattice.bottom()
        return AssuranceVector(
            obligations=discharged_tup,
            refused=False,
            active_axes=tuple(active_axes),
            max_order=max_order,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obligations": [self._nodes[k].to_dict() for k in sorted(self._nodes.keys())],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProofObligationGraph":
        if not isinstance(data, dict):
            return cls()
        raw_obs = data.get("obligations") or ()
        if not isinstance(raw_obs, list):
            return cls()
        return cls([ProofObligation.from_dict(x) for x in raw_obs if isinstance(x, dict)])

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


_CANONICAL_TEMPLATE = ProofObligationGraph.from_canonical_template()


__all__ = [
    "OBLIGATION_STATUSES",
    "ProofObligation",
    "ProofObligationGraph",
    "SEMANTIC_ENTAILMENT",
]
