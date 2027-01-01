"""
tests/test_track2_effect_calculus.py — Micro-tests for Layer E (Row-Polymorphic Effect Calculus).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from categorical_planner import check_derivation_effects
from contract_ir import FormalContractSpec, FrameClause
from effect_calculus import (
    EffectAtom,
    EffectRow,
    compile_task_effect_policy,
    project_morphism_effect_row,
)
from schema import MorphismSpec, SlotSpec
from type_system import morphism_effect_row


def test_effect_row_algebra_laws() -> None:
    r_read = EffectRow.from_tokens(["Read(x)"])
    r_write = EffectRow.from_tokens(["Write(y)"])
    r_pure = EffectRow.pure()

    # Pure is identity; union is commutative & idempotent
    assert r_read.union(r_pure) == r_read
    assert r_read.union(r_write) == r_write.union(r_read)
    assert r_read.union(r_read) == r_read

    # Sub-effecting
    ok1, v1 = r_read.sub_effect(EffectRow.from_tokens(["Read(x)", "Write(y)"]))
    assert ok1 and not v1
    ok2, v2 = r_write.sub_effect(r_read)
    assert not ok2 and v2 == (EffectAtom("Write", "y"),)

    # Algebraic handler masking
    r_exn = EffectRow.from_tokens(["Read(x)", "Exn(ValueError)", "Exn(KeyError)"])
    masked = r_exn.mask(["Exn(ValueError)"])
    assert EffectAtom("Exn", "ValueError") not in masked.atoms
    assert EffectAtom("Exn", "KeyError") in masked.atoms

    # Row polymorphism instantiation
    poly = EffectRow.open_row("rho", ["Write(buf)"])
    assert poly.is_open
    inst = poly.instantiate_row_var("rho", r_read)
    assert not inst.is_open
    assert EffectAtom("Read", "x") in inst.atoms
    assert EffectAtom("Write", "buf") in inst.atoms

    # Unbalanced region allocation detection
    r_alloc = EffectRow.from_tokens(["Alloc(conn)"])
    assert r_alloc.unbalanced_allocations() == ("conn",)
    r_bal = r_alloc.union(EffectRow.from_tokens(["Release(conn)"]))
    assert r_bal.unbalanced_allocations() == ()


def test_morphism_projection_and_task_policy_confinement() -> None:
    mut_morph = MorphismSpec(
        morphism_id="LIST_SORT_INPLACE",
        module_name="core",
        code_template="{arr}.sort()",
        domain={"arr": SlotSpec(carrier="list", resource_mode="borrow_mut")},
        codomain={},
        mutation_type="mutating",
    )
    row_unbound = morphism_effect_row(mut_morph)
    assert EffectAtom("Write", "arr") in row_unbound.atoms

    # Bound through derivation step domain_wiring: slot `arr` -> variable `xs`
    row_bound = project_morphism_effect_row(mut_morph, bound_regions={"arr": "xs"})
    assert EffectAtom("Write", "xs") in row_bound.atoms

    contract = FormalContractSpec(frames=(FrameClause("xs", mode="unmodified"),))
    policy = compile_task_effect_policy(contract=contract, allow_net=False)
    step = SimpleNamespace(
        morphism_id="LIST_SORT_INPLACE",
        domain_wiring={"arr": "xs"},
        body_steps=(),
        else_steps=(),
    )
    ok, _composed, reasons = check_derivation_effects(
        [step],
        {"LIST_SORT_INPLACE": mut_morph},
        effect_policy=policy,
    )
    assert not ok
    assert any("forbidden_effect:Write(xs)" in r for r in reasons)
