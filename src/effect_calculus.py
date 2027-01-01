"""
src/effect_calculus.py — Row-Polymorphic Algebraic Effect & Capability Calculus (Layer E).

Models side effects as normalized sets of typed `EffectAtom` entries paired with open
row variables `rho`, supporting:
  - Lattice join (`union`), algebraic handler discharge (`mask`), and row instantiation
  - Sub-effecting (`sub_effect`) and region balance checks (`unbalanced_allocations`)
  - Backward-compatible projection from existing manifest fields (`mutation_type`,
    `resource_mode`, `ambient_effects`, `effect_rows`, `effects`)
  - Task confinement compilation (`compile_task_effect_policy`) generalizing frame checks
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from .schema import EffectGrade, get_attr, morphism_effect_grade, parse_effect_grade
except (ImportError, ValueError):
    from schema import EffectGrade, get_attr, morphism_effect_grade, parse_effect_grade

CANONICAL_EFFECT_KINDS: Tuple[str, ...] = (
    "Pure",
    "Read",
    "Write",
    "Alloc",
    "Release",
    "FSRead",
    "FSWrite",
    "Net",
    "NonDet",
    "Exn",
)

_GRADE_TO_EFFECT_KIND: Dict[EffectGrade, str] = {
    EffectGrade.PURE: "Pure",
    EffectGrade.ALLOC: "Alloc",
    EffectGrade.MUTATING: "Write",
    EffectGrade.EXTERNAL_IO: "FSWrite",
}

_RESOURCE_MODE_TO_KIND: Dict[str, str] = {
    "borrow": "Read",
    "borrow_mut": "Write",
    "acquire": "Alloc",
    "release": "Release",
}

_CANON_BY_LOWER: Dict[str, str] = {k.lower(): k for k in CANONICAL_EFFECT_KINDS}


@dataclass(frozen=True)
class EffectAtom:
    """Single typed effect capability atom `Kind(region)`."""

    kind: str
    region: str = "*"

    def __post_init__(self) -> None:
        raw_k = str(self.kind or "Pure").strip()
        low_k = raw_k.lower()
        if low_k in _CANON_BY_LOWER:
            k_norm = _CANON_BY_LOWER[low_k]
        elif low_k in _RESOURCE_MODE_TO_KIND:
            k_norm = _RESOURCE_MODE_TO_KIND[low_k]
        else:
            grade = parse_effect_grade(low_k)
            k_norm = _GRADE_TO_EFFECT_KIND[grade] if grade is not None else raw_k
        reg = "*" if k_norm == "Pure" else (str(self.region or "*").strip() or "*")
        object.__setattr__(self, "kind", k_norm)
        object.__setattr__(self, "region", reg)

    @classmethod
    def parse(cls, raw: Union[str, "EffectAtom"]) -> "EffectAtom":
        if isinstance(raw, EffectAtom):
            return raw
        text = str(raw or "").strip()
        if not text:
            return cls("Pure", "*")
        lp = text.find("(")
        rp = text.rfind(")")
        if lp > 0 and rp > lp:
            head = text[:lp].strip()
            reg = text[lp + 1 : rp].strip() or "*"
            return cls(head, reg)
        return cls(text, "*")

    def subsumes(self, other: "EffectAtom") -> bool:
        """Return True when `self` covers `other` (wildcard region `*` subsumes any region)."""
        if self.kind == "Pure":
            return other.kind == "Pure"
        if self.kind != other.kind:
            return False
        return self.region == "*" or self.region == other.region

    def format(self) -> str:
        if self.kind == "Pure":
            return "Pure"
        if self.region == "*":
            return self.kind
        return f"{self.kind}({self.region})"

    def to_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "region": self.region}


@dataclass(frozen=True)
class EffectRow:
    """Row-polymorphic effect set `atoms | row_vars`."""

    atoms: Tuple[EffectAtom, ...] = ()
    row_vars: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        parsed_atoms: List[EffectAtom] = [
            a if isinstance(a, EffectAtom) else EffectAtom.parse(a)
            for a in (self.atoms or ())
        ]
        # Preserve multiplicity of Alloc/Release atoms for sound linear region accounting;
        # deduplicate idempotent non-resource atoms.
        non_pure_multi: List[EffectAtom] = []
        seen_idemp: Set[Tuple[str, str]] = set()
        for a in parsed_atoms:
            if a.kind == "Pure":
                continue
            if a.kind in ("Alloc", "Release"):
                non_pure_multi.append(a)
            else:
                key = (a.kind, a.region)
                if key not in seen_idemp:
                    seen_idemp.add(key)
                    non_pure_multi.append(a)
        norm_atoms = tuple(sorted(non_pure_multi, key=lambda a: (a.kind, a.region)))
        norm_vars = tuple(sorted({str(v).strip() for v in (self.row_vars or ()) if str(v).strip()}))
        object.__setattr__(self, "atoms", norm_atoms)
        object.__setattr__(self, "row_vars", norm_vars)

    @classmethod
    def pure(cls) -> "EffectRow":
        return cls(atoms=(), row_vars=())

    @classmethod
    def open_row(cls, var_name: str = "rho", atoms: Iterable[Union[str, EffectAtom]] = ()) -> "EffectRow":
        return cls.from_tokens(atoms, row_vars=(var_name,))

    @classmethod
    def from_tokens(
        cls,
        tokens: Iterable[Union[str, EffectAtom]],
        row_vars: Iterable[str] = (),
    ) -> "EffectRow":
        atoms_out: List[EffectAtom] = []
        vars_out: List[str] = list(row_vars or ())
        for tok in (tokens or ()):
            if isinstance(tok, EffectAtom):
                atoms_out.append(tok)
                continue
            s = str(tok or "").strip()
            if not s:
                continue
            if s.startswith("?"):
                vars_out.append(s[1:].strip())
            else:
                atoms_out.append(EffectAtom.parse(s))
        return cls(atoms=tuple(atoms_out), row_vars=tuple(vars_out))

    @property
    def is_pure(self) -> bool:
        return not self.atoms and not self.row_vars

    @property
    def is_open(self) -> bool:
        return bool(self.row_vars)

    def union(self, other: "EffectRow") -> "EffectRow":
        """Least upper bound `self | other`."""
        return EffectRow(
            atoms=self.atoms + other.atoms,
            row_vars=self.row_vars + other.row_vars,
        )

    def mask(self, handled: Iterable[Union[str, EffectAtom]]) -> "EffectRow":
        """Algebraic effect handler: remove every atom subsumed by any entry in `handled`."""
        h_atoms = [h if isinstance(h, EffectAtom) else EffectAtom.parse(h) for h in (handled or ())]
        if not h_atoms:
            return self
        kept = tuple(
            a for a in self.atoms
            if not any(h.subsumes(a) for h in h_atoms)
        )
        return EffectRow(atoms=kept, row_vars=self.row_vars)

    def instantiate_row_var(self, var_name: str, concrete: "EffectRow") -> "EffectRow":
        """Substitute row variable `var_name` with `concrete` effect row."""
        vn = str(var_name or "").strip()
        if vn not in self.row_vars:
            return self
        rem_vars = tuple(v for v in self.row_vars if v != vn)
        return EffectRow(
            atoms=self.atoms + concrete.atoms,
            row_vars=rem_vars + concrete.row_vars,
        )

    def sub_effect(self, allowed: "EffectRow") -> Tuple[bool, Tuple[EffectAtom, ...]]:
        """Check `self <= allowed`, returning `(ok, violating_atoms)`."""
        if allowed.is_open:
            return True, ()
        violations = tuple(
            a for a in self.atoms
            if not any(al.subsumes(a) for al in allowed.atoms)
        )
        return len(violations) == 0, violations

    def unbalanced_allocations(self) -> Tuple[str, ...]:
        """Return regions where Alloc(r) count exceeds Release(r) count (strict multiplicity check)."""
        from collections import Counter
        alloc_cnt: Counter = Counter()
        rel_cnt: Counter = Counter()
        for a in self.atoms:
            if a.kind == "Alloc":
                alloc_cnt[a.region] += 1
            elif a.kind == "Release":
                rel_cnt[a.region] += 1
        unbal: List[str] = []
        for reg in sorted(alloc_cnt.keys()):
            if alloc_cnt[reg] > rel_cnt.get(reg, 0):
                unbal.append(reg)
        return tuple(unbal)

    def format(self) -> str:
        parts = [a.format() for a in self.atoms] + [f"?{v}" for v in self.row_vars]
        return "{" + ", ".join(parts) + "}" if parts else "{Pure}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "atoms": [a.to_dict() for a in self.atoms],
            "row_vars": list(self.row_vars),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EffectRow":
        if not isinstance(data, dict):
            return cls.pure()
        atoms: List[EffectAtom] = []
        for item in (data.get("atoms") or ()):
            if isinstance(item, dict):
                atoms.append(EffectAtom(item.get("kind", "Pure"), item.get("region", "*")))
            else:
                atoms.append(EffectAtom.parse(str(item)))
        rv = tuple(str(v) for v in (data.get("row_vars") or ()))
        return cls(atoms=tuple(atoms), row_vars=rv)


@dataclass(frozen=True)
class EffectPolicy:
    """Task-level capability confinement & region balance policy."""

    allowed: EffectRow
    forbidden: Tuple[EffectAtom, ...] = ()
    require_balanced_regions: bool = True

    def check(self, row: EffectRow) -> Tuple[bool, Tuple[str, ...]]:
        reasons: List[str] = []
        for atom in row.atoms:
            for forb in self.forbidden:
                if forb.subsumes(atom):
                    reasons.append(f"forbidden_effect:{atom.format()}")
                    break
        sub_ok, violations = row.sub_effect(self.allowed)
        if not sub_ok:
            for v in violations:
                reasons.append(f"disallowed_effect:{v.format()}")
        if self.require_balanced_regions:
            for reg in row.unbalanced_allocations():
                reasons.append(f"unbalanced_allocation:{reg}")
        return len(reasons) == 0, tuple(reasons)


def project_morphism_effect_row(
    morphism: Any,
    *,
    bound_regions: Optional[Dict[str, str]] = None,
) -> EffectRow:
    """
    Backward-compatible projection from manifest fields (`mutation_type`, `resource_mode`,
    `effect_rows`, `ambient_effects`, `effects`) into a canonical `EffectRow`.
    """
    if morphism is None:
        return EffectRow.pure()
    reg_map = {str(k): str(v) for k, v in (bound_regions or {}).items() if str(k) and str(v)}
    atoms: List[EffectAtom] = []
    row_vars: List[str] = []

    # 1. Explicit row-polymorphic annotations if declared.
    has_explicit_rows = False
    for raw_r in (get_attr(morphism, "effect_rows", None) or ()):
        s = str(raw_r or "").strip()
        if not s:
            continue
        has_explicit_rows = True
        if s.startswith("?"):
            row_vars.append(s[1:].strip())
        else:
            atoms.append(EffectAtom.parse(s))

    # 2. Canonical `EffectGrade` fallback only when explicit `effect_rows` are absent.
    if not has_explicit_rows:
        grade = morphism_effect_grade(morphism)
        if grade > EffectGrade.PURE:
            atoms.append(EffectAtom(_GRADE_TO_EFFECT_KIND[grade], "*"))

    # 3. Domain & codomain linear resource modes.
    dom = get_attr(morphism, "domain", None) or {}
    if isinstance(dom, dict):
        for sname, slot in dom.items():
            rm = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
            region = reg_map.get(str(sname), str(sname))
            if rm in _RESOURCE_MODE_TO_KIND:
                atoms.append(EffectAtom(_RESOURCE_MODE_TO_KIND[rm], region))

    cod = get_attr(morphism, "codomain", None) or {}
    if isinstance(cod, dict):
        for sname, slot in cod.items():
            rm = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
            region = reg_map.get(str(sname), str(sname))
            if rm in ("acquire", "release"):
                atoms.append(EffectAtom(_RESOURCE_MODE_TO_KIND[rm], region))

    # 4. Structured ambient effects declared on the morphism (`capability` + `mode`).
    for amb in (get_attr(morphism, "ambient_effects", None) or ()):
        if isinstance(amb, str):
            atoms.append(EffectAtom.parse(amb))
            continue
        amode = str(get_attr(amb, "mode", "") or get_attr(amb, "kind", "") or get_attr(amb, "effect", "") or "").strip()
        acap = str(get_attr(amb, "capability", "") or get_attr(amb, "target", "") or get_attr(amb, "region", "*") or "*").strip()
        if amode:
            atoms.append(EffectAtom(amode, acap))

    # 5. Structured predicate objects inside `effects` (never scan English prose strings).
    for eff in (get_attr(morphism, "effects", None) or ()):
        if isinstance(eff, str):
            continue
        op = str(get_attr(eff, "effect_kind", "") or get_attr(eff, "effect", "") or get_attr(eff, "kind", "") or "").strip()
        tgt = str(get_attr(eff, "slot", "") or get_attr(eff, "target", "*") or "*").strip()
        if op:
            mapped_reg = reg_map.get(tgt, tgt)
            if op.lower() in _CANON_BY_LOWER or op.lower() in _RESOURCE_MODE_TO_KIND:
                atoms.append(EffectAtom(op, mapped_reg))

    return EffectRow(atoms=tuple(atoms), row_vars=tuple(row_vars))


def compose_effect_rows(rows: Sequence[EffectRow]) -> EffectRow:
    """Fold effect row `union` across sequential or parallel derivation steps."""
    acc = EffectRow.pure()
    for r in rows or ():
        if isinstance(r, EffectRow):
            acc = acc.union(r)
    return acc


def compile_task_effect_policy(
    *,
    contract: Any = None,
    forbidden_writes: Sequence[str] = (),
    allow_io: bool = True,
    allow_net: bool = False,
    open_allowed: bool = True,
    require_balanced_regions: bool = True,
) -> EffectPolicy:
    """Compile contract frame clauses and confinement flags into an `EffectPolicy`."""
    forbidden: List[EffectAtom] = []
    if contract is not None and hasattr(contract, "unmodified_vars"):
        for vn in contract.unmodified_vars():
            if str(vn).strip():
                forbidden.append(EffectAtom("Write", str(vn).strip()))
    for vn in forbidden_writes or ():
        if str(vn).strip():
            atom = EffectAtom("Write", str(vn).strip())
            if atom not in forbidden:
                forbidden.append(atom)
    if not allow_io:
        forbidden.append(EffectAtom("FSWrite", "*"))
    if not allow_net:
        forbidden.append(EffectAtom("Net", "*"))

    if open_allowed:
        allowed = EffectRow.open_row("rho")
    else:
        base_allowed = [EffectAtom("Read", "*")]
        if allow_io:
            base_allowed.extend([EffectAtom("FSRead", "*"), EffectAtom("FSWrite", "*")])
        if allow_net:
            base_allowed.append(EffectAtom("Net", "*"))
        allowed = EffectRow(atoms=tuple(base_allowed))

    return EffectPolicy(
        allowed=allowed,
        forbidden=tuple(forbidden),
        require_balanced_regions=require_balanced_regions,
    )


__all__ = [
    "CANONICAL_EFFECT_KINDS",
    "EffectAtom",
    "EffectPolicy",
    "EffectRow",
    "compile_task_effect_policy",
    "compose_effect_rows",
    "project_morphism_effect_row",
]
