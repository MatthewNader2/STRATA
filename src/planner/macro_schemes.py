"""
src/planner/macro_schemes.py — Verified multi-step derivation -> macro-morphism promotion.

Promotes any verified J1 `Derivation` into a reusable first-class `MorphismSpec` with
automatically inferred 5-axis domain (free inputs), codomain (terminal output), merged
dependencies, and Plotkin-Pretnar effect rows (discharging any `handled_effects`).

Supports closed-loop Wake-Sleep deduplication via canonical step-sequence signatures,
occurrence-thresholded promotion (`min_occurrences`), usage tracking, and JSON persistence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

try:
    from ..schema import MorphismSpec, SlotSpec, get_attr
    from ..type_system import EffectRowAlgebra
except (ImportError, ValueError):
    from schema import MorphismSpec, SlotSpec, get_attr
    from type_system import EffectRowAlgebra


def canonical_derivation_signature(derivation: Any) -> str:
    """Return a canonical deterministic signature over non-coercion derivation steps."""
    steps = list(getattr(derivation, "steps", None) or ())
    mids: List[str] = []
    for st in steps:
        if bool(getattr(st, "is_coercion", False)):
            continue
        mid = str(getattr(st, "morphism_id", "") or getattr(st, "kind", "") or "").strip()
        if mid:
            mids.append(mid)
    return "->".join(mids)


def promote_derivation_to_macro(
    derivation: Any,
    macro_id: str,
    *,
    lowered_steps: Optional[Sequence[Any]] = None,
    module_name: str = "algebraic_schemes",
    docstring: str = "",
) -> MorphismSpec:
    """
    Promote a verified multi-step `Derivation` into a reusable `MorphismSpec`.
    Free variables referenced before any step produces them become `domain` slots;
    the final non-coercion step's primary output becomes the `codomain` slot.
    """
    steps = list(getattr(derivation, "steps", None) or ())
    if not steps:
        raise ValueError("Cannot promote empty derivation to macro morphism.")

    produced_vars: Set[str] = set()
    domain: Dict[str, SlotSpec] = {}
    deps: List[str] = []
    seen_deps: Set[str] = set()
    effect_acc: List[str] = []
    code_lines: List[str] = []
    last_out_var: Optional[str] = None
    last_out_sig: Optional[Any] = None

    ls_by_idx: List[Any] = list(lowered_steps) if lowered_steps is not None else []
    for idx, st in enumerate(steps):
        m_obj = getattr(st, "morphism", None)
        if m_obj is not None:
            for d in (get_attr(m_obj, "dependencies", ()) or ()):
                ds = str(d or "").strip()
                if ds and ds not in seen_deps:
                    seen_deps.add(ds)
                    deps.append(ds)
            er_raw = get_attr(m_obj, "effect_rows", ()) or ()
            if er_raw:
                effect_acc.extend(EffectRowAlgebra.normalize(er_raw))
            handled_raw = get_attr(m_obj, "handled_effects", ()) or ()
            if handled_raw:
                effect_acc = list(EffectRowAlgebra.handle(effect_acc, handled_raw))

        wiring = dict(getattr(st, "domain_wiring", None) or {})
        m_dom = get_attr(m_obj, "domain", {}) or {}
        for slot_name, src_var in wiring.items():
            sv_name = str(src_var or "").strip()
            if not sv_name or sv_name in produced_vars or sv_name in domain:
                continue
            slot_spec = m_dom.get(slot_name) if isinstance(m_dom, dict) else None
            carrier = str(get_attr(slot_spec, "carrier", "any") or "any").strip() or "any"
            domain[sv_name] = SlotSpec(
                carrier=carrier,
                value_class="data",
                required=True,
                description=f"Macro input wired to {slot_name}",
            )

        out_var = str(getattr(st, "output_var", "") or "").strip()
        if out_var:
            produced_vars.add(out_var)
            if not bool(getattr(st, "is_coercion", False)):
                last_out_var = out_var
                last_out_sig = getattr(st, "codomain_sig", None)
            elif last_out_var is None:
                last_out_var = out_var
                last_out_sig = getattr(st, "codomain_sig", None)

        if idx < len(ls_by_idx):
            c_txt = str(getattr(ls_by_idx[idx], "code", "") or "").strip()
            if c_txt:
                code_lines.append(c_txt)
        elif m_obj is not None:
            tpl = str(get_attr(m_obj, "code_template", "") or "").strip()
            if tpl:
                fmt_map = {str(k): f"{{{v}}}" for k, v in wiring.items()}
                prim_cod = get_attr(m_obj, "primary_codomain_slot", None)
                if prim_cod and out_var:
                    fmt_map[str(prim_cod)] = out_var
                try:
                    code_lines.append(tpl.format(**fmt_map))
                except (KeyError, IndexError, ValueError):
                    code_lines.append(tpl)

    out_carrier = str(getattr(last_out_sig, "carrier", "any") or "any").strip() or "any"
    out_slot_name = last_out_var or "result"
    codomain = {
        out_slot_name: SlotSpec(
            carrier=out_carrier,
            value_class="data",
            required=True,
            description="Macro terminal output",
        )
    }

    eff_rows = list(EffectRowAlgebra.compose(effect_acc))
    if not eff_rows:
        mut_type = "pure"
    elif "external_io" in eff_rows:
        mut_type = "external_io"
    elif "mutating" in eff_rows:
        mut_type = "mutating"
    else:
        mut_type = "alloc"

    # Re-parameterize output variable as `{out_slot_name}` only via already-unique placeholder names.
    code_tmpl = "\n".join(code_lines).strip()
    if last_out_var and code_tmpl:
        code_tmpl = code_tmpl.replace(f"{last_out_var} =", f"{{{out_slot_name}}} =")

    return MorphismSpec(
        morphism_id=str(macro_id).strip(),
        module_name=str(module_name or "algebraic_schemes").strip().lower(),
        docstring=docstring or f"Verified macro promoted from {len(steps)} derivation step(s).",
        code_template=code_tmpl,
        dependencies=deps,
        domain=domain,
        codomain=codomain,
        primary_domain_slot=next(iter(domain.keys()), None),
        primary_codomain_slot=out_slot_name,
        effect_rows=eff_rows,
        mutation_type=mut_type,
        provenance="promoted_macro",
    )


class MacroSchemeBank:
    """In-memory and JSON-persistable registry of verified macro-morphisms with deduplication."""

    def __init__(self, macros: Optional[Iterable[MorphismSpec]] = None) -> None:
        self._by_id: Dict[str, MorphismSpec] = {}
        self._sig_to_id: Dict[str, str] = {}
        self._sig_counts: Dict[str, int] = {}
        self.usage_counts: Dict[str, int] = {}
        if macros:
            for m in macros:
                self.register(m)

    def register(self, macro: MorphismSpec, *, signature: Optional[str] = None) -> str:
        mid = str(getattr(macro, "morphism_id", "") or "").strip()
        if not mid:
            raise ValueError("Macro morphism must have a non-empty morphism_id.")
        sig = str(signature or "").strip()
        if sig and sig in self._sig_to_id:
            existing_id = self._sig_to_id[sig]
            self.usage_counts[existing_id] = self.usage_counts.get(existing_id, 0) + 1
            return existing_id
        self._by_id[mid] = macro
        self.usage_counts[mid] = self.usage_counts.get(mid, 0) + 1
        if sig:
            self._sig_to_id[sig] = mid
            self._sig_counts[sig] = max(self._sig_counts.get(sig, 0), 1)
        return mid

    def promote_derivation(
        self,
        derivation: Any,
        *,
        lowered_steps: Optional[Sequence[Any]] = None,
        module_name: str = "algebraic_schemes",
        docstring: str = "",
        min_occurrences: int = 1,
    ) -> Optional[MorphismSpec]:
        """
        Observe a certified derivation, increment its canonical signature count, and
        promote/register a reusable macro once `count >= min_occurrences`.
        Deduplicates identical step sequences instead of creating duplicate entries.
        """
        sig = canonical_derivation_signature(derivation)
        if not sig:
            return None
        self._sig_counts[sig] = self._sig_counts.get(sig, 0) + 1
        if sig in self._sig_to_id:
            existing_id = self._sig_to_id[sig]
            self.usage_counts[existing_id] = self.usage_counts.get(existing_id, 0) + 1
            return self._by_id[existing_id]
        if self._sig_counts[sig] < max(1, int(min_occurrences)):
            return None
        safe_sig = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in sig)[:48]
        macro_id = f"MACRO_{len(self._by_id) + 1}_{safe_sig}"
        spec = promote_derivation_to_macro(
            derivation,
            macro_id,
            lowered_steps=lowered_steps,
            module_name=module_name,
            docstring=docstring or f"Promoted macro for canonical sequence {sig}.",
        )
        self.register(spec, signature=sig)
        return spec

    def get(self, macro_id: str) -> Optional[MorphismSpec]:
        return self._by_id.get(str(macro_id or "").strip())

    def as_morphisms(self) -> List[MorphismSpec]:
        return list(self._by_id.values())

    def save_json(self, path: Union[str, Path]) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "macros": [
                {
                    "spec": m.model_dump() if hasattr(m, "model_dump") else dict(m),
                    "usage_count": int(self.usage_counts.get(m.morphism_id, 1)),
                    "signature": next((s for s, mid in self._sig_to_id.items() if mid == m.morphism_id), ""),
                }
                for m in self._by_id.values()
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "MacroSchemeBank":
        in_path = Path(path)
        bank = cls()
        if not in_path.exists():
            return bank
        data = json.loads(in_path.read_text(encoding="utf-8"))
        for entry in data.get("macros", ()):
            raw_spec = entry.get("spec") if isinstance(entry, dict) else None
            if not isinstance(raw_spec, dict):
                continue
            spec = MorphismSpec.model_validate(raw_spec)
            sig = str(entry.get("signature") or "").strip()
            mid = bank.register(spec, signature=sig or None)
            uc = int(entry.get("usage_count", 1) or 1)
            bank.usage_counts[mid] = max(1, uc)
            if sig:
                bank._sig_counts[sig] = max(bank._sig_counts.get(sig, 0), uc)
        return bank

    def __len__(self) -> int:
        return len(self._by_id)


__all__ = ["MacroSchemeBank", "canonical_derivation_signature", "promote_derivation_to_macro"]
