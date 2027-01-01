"""
src/behavioral_oracle.py — Language-agnostic dynamic metamorphic & boundary oracle (Layer M).

Proposes metamorphic relations and boundary witnesses via a strict JSON schema,
filters out hallucinated laws contradicting explicit doctests or formal contracts
(anti-hallucination self-consistency gate), and ranks Best-of-K candidates without
causing false refusals on uncorroborated soft laws.
"""
from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .drivers.base import strip_reasoning_spans
    from .smt_refinement import SMTRefinementEngine, parse_comparison, validate_executable_clause_syntax
except (ImportError, ValueError):
    from drivers.base import strip_reasoning_spans
    from smt_refinement import SMTRefinementEngine, parse_comparison, validate_executable_clause_syntax

METAMORPHIC_KINDS: Tuple[str, ...] = (
    "scaling_invariance",
    "homogeneity",
    "permutation_invariance",
    "monotonicity",
    "idempotence",
    "round_trip",
    "shift_invariance",
)

ORACLE_MARKER = "__STRATA_ORACLE_JSON__:"
_NUMERIC_TOL = 1e-6


@dataclass(frozen=True)
class MetamorphicRelation:
    """Declarative metamorphic property over a target callable parameter."""

    kind: str
    param_name: str = ""
    scale_factor: float = 2.0
    shift_delta: float = 1.0
    degree: float = 1.0
    hard: bool = False
    source: str = "slm_proposed"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "param_name": self.param_name,
            "scale_factor": self.scale_factor,
            "shift_delta": self.shift_delta,
            "degree": self.degree,
            "hard": self.hard,
            "source": self.source,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["MetamorphicRelation"]:
        if not isinstance(data, dict):
            return None
        kind = str(data.get("kind") or "").strip().lower()
        if not kind:
            return None
        try:
            scale_factor = float(data.get("scale_factor", 2.0))
        except Exception:
            scale_factor = 2.0
        try:
            shift_delta = float(data.get("shift_delta", 1.0))
        except Exception:
            shift_delta = 1.0
        try:
            degree = float(data.get("degree", 1.0))
        except Exception:
            degree = 1.0
        return cls(
            kind=kind,
            param_name=str(data.get("param_name") or "").strip(),
            scale_factor=scale_factor,
            shift_delta=shift_delta,
            degree=degree,
            hard=bool(data.get("hard", False)),
            source=str(data.get("source") or "slm_proposed").strip(),
            description=str(data.get("description") or "").strip(),
        )


@dataclass(frozen=True)
class BoundaryWitnessCase:
    """Boundary input specification checked for crash freedom or basic invariants."""

    inputs: Tuple[Tuple[str, Any], ...] = ()
    expected_property: str = "no_crash"
    description: str = ""

    def input_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.inputs}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inputs": {k: v for k, v in self.inputs},
            "expected_property": self.expected_property,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["BoundaryWitnessCase"]:
        if not isinstance(data, dict):
            return None
        raw_in = data.get("inputs")
        pairs: List[Tuple[str, Any]] = []
        if isinstance(raw_in, dict):
            for k, v in raw_in.items():
                kn = str(k or "").strip()
                if kn and kn.isidentifier():
                    pairs.append((kn, v))
        if not pairs:
            return None
        exp_prop = str(data.get("expected_property") or "no_crash").strip()
        return cls(
            inputs=tuple(pairs),
            expected_property=exp_prop,
            description=str(data.get("description") or "").strip(),
        )


@dataclass(frozen=True)
class BehavioralOracleSpec:
    """Collection of metamorphic relations and boundary witness cases."""

    relations: Tuple[MetamorphicRelation, ...] = ()
    boundaries: Tuple[BoundaryWitnessCase, ...] = ()
    provenance: str = "none"
    rejected: Tuple[Tuple[str, str], ...] = ()

    def is_empty(self) -> bool:
        return not (self.relations or self.boundaries)

    def has_hard_laws(self) -> bool:
        return any(r.hard for r in self.relations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relations": [r.to_dict() for r in self.relations],
            "boundaries": [b.to_dict() for b in self.boundaries],
            "provenance": self.provenance,
            "rejected": [[k, v] for k, v in self.rejected],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BehavioralOracleSpec":
        if not isinstance(data, dict):
            return cls()
        rels = tuple(
            r for r in (MetamorphicRelation.from_dict(x) for x in (data.get("relations") or ()))
            if r is not None
        )
        bnds = tuple(
            b for b in (BoundaryWitnessCase.from_dict(x) for x in (data.get("boundaries") or ()))
            if b is not None
        )
        rej: List[Tuple[str, str]] = []
        for item in (data.get("rejected") or ()):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                rej.append((str(item[0]), str(item[1])))
        prov = str(data.get("provenance") or ("dict" if (rels or bnds) else "none"))
        return cls(relations=rels, boundaries=bnds, provenance=prov, rejected=tuple(rej))


@dataclass(frozen=True)
class OracleEvaluationResult:
    """Outcome of executing a compiled metamorphic/boundary oracle probe."""

    passed_hard: bool = True
    hard_failures: Tuple[str, ...] = ()
    soft_passed: int = 0
    soft_total: int = 0
    boundary_failures: Tuple[str, ...] = ()
    counterexample: Optional[str] = None
    score: float = 1.0


BEHAVIORAL_ORACLE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": list(METAMORPHIC_KINDS),
                    },
                    "param_name": {"type": "string"},
                    "scale_factor": {"type": "number"},
                    "shift_delta": {"type": "number"},
                    "degree": {"type": "number"},
                    "description": {"type": "string"},
                },
                "required": ["kind", "param_name"],
            },
        },
        "boundaries": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "inputs": {"type": "object"},
                    "expected_property": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["inputs", "expected_property"],
            },
        },
    },
    "required": ["relations", "boundaries"],
}


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = strip_reasoning_spans(str(raw_text or "").strip())
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        nl = cleaned.find("\n")
        body = cleaned[nl + 1 :] if nl != -1 else cleaned[3:]
        end = body.rfind("```")
        cleaned = (body[:end] if end != -1 else body).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _invoke_oracle_generator(
    generate_fn: Callable[..., str],
    user_msg: str,
    schema: Dict[str, Any],
    sys_prompt: str,
    *,
    max_tokens: int,
) -> str:
    try:
        sig = inspect.signature(generate_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        extra: Dict[str, Any] = {}
        if "disable_thinking" in sig.parameters or has_varkw:
            extra["disable_thinking"] = True
        if "max_tokens" in sig.parameters or has_varkw:
            extra["max_tokens"] = int(max_tokens)
        if "temperature" in sig.parameters or has_varkw:
            extra["temperature"] = 0.0
        if "schema_decode_mode" in sig.parameters or has_varkw:
            extra["schema_decode_mode"] = "gbnf_only"
        if extra:
            return generate_fn(user_msg, schema, sys_prompt, **extra)
    except (TypeError, ValueError):
        pass
    return generate_fn(user_msg, schema, sys_prompt)


def synthesize_behavioral_oracle(
    prompt: str,
    *,
    generate_fn: Optional[Callable[..., str]],
    function_name: Optional[str] = None,
    function_params: Sequence[str] = (),
    contract: Optional[Any] = None,
    max_tokens: int = 256,
) -> BehavioralOracleSpec:
    """
    Propose metamorphic relations and boundary witness cases from `prompt`.
    All SLM-proposed laws start with `hard=False` until corroborated by concrete
    doctests or formal contract proofs inside `filter_behavioral_oracle`.
    """
    prompt_s = str(prompt or "").strip()
    if generate_fn is None or not prompt_s:
        return BehavioralOracleSpec()

    params_clean = [str(p).strip() for p in function_params if str(p or "").strip().isidentifier()]
    sys_prompt = (
        "Propose strictly valid metamorphic relations and boundary witness cases as JSON.\n"
        f"Allowed relation kinds: {', '.join(METAMORPHIC_KINDS)}.\n"
        "Only propose a relation when it is mathematically true for the requested task; "
        "leave arrays empty if unsure."
    )
    meta_lines: List[str] = []
    if function_name:
        meta_lines.append(f"Target callable: {function_name}({', '.join(params_clean)})")
    if contract is not None and hasattr(contract, "postconditions") and contract.postconditions:
        pcs = ", ".join(str(c.expr) for c in contract.postconditions)
        meta_lines.append(f"Known postconditions: {pcs}")
    user_msg = ("\n".join(meta_lines) + "\n\n" if meta_lines else "") + prompt_s

    try:
        raw_out = _invoke_oracle_generator(
            generate_fn,
            user_msg,
            BEHAVIORAL_ORACLE_JSON_SCHEMA,
            sys_prompt,
            max_tokens=max_tokens,
        )
    except Exception:
        return BehavioralOracleSpec()

    parsed = _extract_json_object(raw_out)
    if parsed is None:
        return BehavioralOracleSpec()
    if "relations" not in parsed and "boundaries" not in parsed:
        return BehavioralOracleSpec()

    rels: List[MetamorphicRelation] = []
    if isinstance(parsed.get("relations"), list):
        for item in parsed["relations"]:
            mr = MetamorphicRelation.from_dict(item)
            if mr is not None:
                # Always demote raw SLM proposals to soft until corroborated.
                rels.append(replace(mr, hard=False, source="slm_proposed"))

    bnds: List[BoundaryWitnessCase] = []
    if isinstance(parsed.get("boundaries"), list):
        for item in parsed["boundaries"]:
            bw = BoundaryWitnessCase.from_dict(item)
            if bw is not None:
                bnds.append(bw)

    if not rels and not bnds:
        return BehavioralOracleSpec()
    return BehavioralOracleSpec(
        relations=tuple(rels),
        boundaries=tuple(bnds),
        provenance="slm_proposed",
    )


# ---------------------------------------------------------------------------
# Consistency Helpers for Anti-Hallucination Gate
# ---------------------------------------------------------------------------

def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _approx_equal(a: Any, b: Any, tol: float = _NUMERIC_TOL) -> Optional[bool]:
    if _is_num(a) and _is_num(b):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            eq = _approx_equal(x, y, tol=tol)
            if eq is not True:
                return eq
        return True
    if type(a) is type(b):
        return bool(a == b)
    return None


def _scale_value(val: Any, factor: float) -> Optional[Any]:
    if _is_num(val):
        return float(val) * factor
    if isinstance(val, (list, tuple)):
        out = []
        for item in val:
            if not _is_num(item):
                return None
            out.append(float(item) * factor)
        return out
    return None


def _is_scaled_ratio(v1: Any, v2: Any) -> Optional[float]:
    if _is_num(v1) and _is_num(v2):
        f1, f2 = float(v1), float(v2)
        if abs(f1) <= _NUMERIC_TOL:
            return None
        k = f2 / f1
        if k > 0.0 and not math.isclose(k, 1.0, rel_tol=_NUMERIC_TOL, abs_tol=_NUMERIC_TOL):
            return k
        return None
    if isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple)) and len(v1) == len(v2) and len(v1) > 0:
        ratio: Optional[float] = None
        for a, b in zip(v1, v2):
            if not (_is_num(a) and _is_num(b)):
                return None
            fa, fb = float(a), float(b)
            if abs(fa) <= _NUMERIC_TOL:
                if abs(fb) > _NUMERIC_TOL:
                    return None
                continue
            k = fb / fa
            if k <= 0.0:
                return None
            if ratio is None:
                ratio = k
            elif not math.isclose(ratio, k, rel_tol=_NUMERIC_TOL, abs_tol=_NUMERIC_TOL):
                return None
        if ratio is not None and not math.isclose(ratio, 1.0, rel_tol=_NUMERIC_TOL, abs_tol=_NUMERIC_TOL):
            return ratio
    return None


def _shift_delta_pair(v1: Any, v2: Any) -> Optional[float]:
    if _is_num(v1) and _is_num(v2):
        d = float(v2) - float(v1)
        return d if abs(d) > _NUMERIC_TOL else None
    if isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple)) and len(v1) == len(v2) and len(v1) > 0:
        delta: Optional[float] = None
        for a, b in zip(v1, v2):
            if not (_is_num(a) and _is_num(b)):
                return None
            d = float(b) - float(a)
            if delta is None:
                delta = d
            elif not math.isclose(delta, d, rel_tol=_NUMERIC_TOL, abs_tol=_NUMERIC_TOL):
                return None
        if delta is not None and abs(delta) > _NUMERIC_TOL:
            return delta
    return None


def _is_permutation(v1: Any, v2: Any) -> bool:
    if not (isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple))):
        return False
    if len(v1) != len(v2) or len(v1) < 2:
        return False
    if list(v1) == list(v2):
        return False
    try:
        return sorted(v1) == sorted(v2)
    except Exception:
        return False


def _other_params_equal(env1: Dict[str, Any], env2: Dict[str, Any], target_param: str) -> bool:
    keys = set(env1.keys()) | set(env2.keys())
    for k in keys:
        if k == target_param:
            continue
        if k not in env1 or k not in env2:
            return False
        if _approx_equal(env1[k], env2[k]) is not True:
            return False
    return True


def _check_relation_against_contract(
    rel: MetamorphicRelation,
    contract: Any,
    smt_engine: SMTRefinementEngine,
) -> Optional[bool]:
    """
    Symbolically verify or refute a relation against explicit `result == E(x)`
    postconditions in `contract`. Returns True (corroborated), False (falsified),
    or None (undecided).
    """
    if contract is None or not getattr(contract, "postconditions", None):
        return None
    p = rel.param_name
    if not p:
        return None
    for clause in contract.postconditions:
        expr_s = str(getattr(clause, "expr", "") or "").strip()
        atoms = parse_comparison(expr_s)
        if not atoms or len(atoms) != 1:
            continue
        eq_parts = expr_s.split("==")
        if len(eq_parts) != 2:
            continue
        lhs_s, rhs_s = eq_parts[0].strip(), eq_parts[1].strip()
        if lhs_s == "result":
            rhs_expr = rhs_s
        elif rhs_s == "result":
            rhs_expr = lhs_s
        else:
            continue
        # Only rewrite when `p` is referenced as a clean identifier token.
        toks = set()
        i = 0
        while i < len(rhs_expr):
            ch = rhs_expr[i]
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < len(rhs_expr) and (rhs_expr[j].isalnum() or rhs_expr[j] == "_"):
                    j += 1
                toks.add(rhs_expr[i:j])
                i = j
            else:
                i += 1
        if p not in toks:
            continue

        def _subst_param(text: str, repl: str) -> str:
            out: List[str] = []
            idx = 0
            while idx < len(text):
                c = text[idx]
                if c.isalpha() or c == "_":
                    j = idx + 1
                    while j < len(text) and (text[j].isalnum() or text[j] == "_"):
                        j += 1
                    word = text[idx:j]
                    out.append(f"({repl})" if word == p else word)
                    idx = j
                else:
                    out.append(c)
                    idx += 1
            return "".join(out)

        if rel.kind == "scaling_invariance":
            transformed = _subst_param(rhs_expr, f"{rel.scale_factor} * {p}")
            return smt_engine.check_symbolic_equivalence(transformed, rhs_expr)
        if rel.kind == "shift_invariance":
            transformed = _subst_param(rhs_expr, f"{p} + {rel.shift_delta}")
            return smt_engine.check_symbolic_equivalence(transformed, rhs_expr)
        if rel.kind == "homogeneity":
            transformed = _subst_param(rhs_expr, f"{rel.scale_factor} * {p}")
            expected = f"({rel.scale_factor ** rel.degree}) * ({rhs_expr})"
            return smt_engine.check_symbolic_equivalence(transformed, expected)
    return None


def filter_behavioral_oracle(
    oracle: BehavioralOracleSpec,
    *,
    function_params: Sequence[str] = (),
    witness_io_samples: Sequence[Tuple[Dict[str, Any], Any]] = (),
    contract: Optional[Any] = None,
    smt_engine: Optional[SMTRefinementEngine] = None,
) -> BehavioralOracleSpec:
    """
    Anti-Hallucination Consistency Gate:
      - Rejects invalid kinds, unknown parameter names, and degenerate scales.
      - Rejects any law contradicted by explicit doctest witnesses or formal contracts.
      - Promotes a law to `hard=True` ONLY when corroborated by witnesses or formal
        contract proofs; uncorroborated SLM laws remain soft (`hard=False`).
    """
    if oracle is None or oracle.is_empty():
        return BehavioralOracleSpec()

    allowed_params = {str(p).strip() for p in function_params if str(p or "").strip()}
    engine = smt_engine if smt_engine is not None else SMTRefinementEngine()
    kept_rels: List[MetamorphicRelation] = []
    rejected: List[Tuple[str, str]] = list(oracle.rejected)

    for rel in oracle.relations:
        tag = f"{rel.kind}({rel.param_name})"
        if rel.kind not in METAMORPHIC_KINDS:
            rejected.append((tag, "unknown_relation_kind"))
            continue
        p_name = rel.param_name
        if not p_name and len(allowed_params) == 1:
            p_name = next(iter(allowed_params))
            rel = replace(rel, param_name=p_name)
        if allowed_params and p_name not in allowed_params:
            rejected.append((tag, "unknown_param_name"))
            continue
        if rel.kind in ("scaling_invariance", "homogeneity"):
            if (
                not math.isfinite(rel.scale_factor)
                or rel.scale_factor <= 0.0
                or math.isclose(rel.scale_factor, 1.0, rel_tol=_NUMERIC_TOL, abs_tol=_NUMERIC_TOL)
            ):
                rejected.append((tag, "degenerate_scale_factor"))
                continue
        if rel.kind == "shift_invariance":
            if not math.isfinite(rel.shift_delta) or math.isclose(rel.shift_delta, 0.0, abs_tol=_NUMERIC_TOL):
                rejected.append((tag, "degenerate_shift_delta"))
                continue

        # 1. Formal contract cross-check.
        sym_chk = _check_relation_against_contract(rel, contract, engine)
        if sym_chk is False:
            rejected.append((tag, "contradicts_formal_contract"))
            continue
        corroborated = bool(sym_chk is True)

        # 2. Explicit doctest witness pair cross-check.
        corroborated_pairs = 0
        contradicted = False
        for i in range(len(witness_io_samples)):
            env1, y1 = witness_io_samples[i]
            if p_name not in env1:
                continue
            if rel.kind == "idempotence":
                for j in range(len(witness_io_samples)):
                    env2, y2 = witness_io_samples[j]
                    if p_name not in env2 or not _other_params_equal(env1, env2, p_name):
                        continue
                    if _approx_equal(env2[p_name], y1) is True:
                        eq_y = _approx_equal(y2, y1)
                        if eq_y is False:
                            contradicted = True
                            break
                        if eq_y is True:
                            corroborated_pairs += 1
                if contradicted:
                    break
                continue
            for j in range(i + 1, len(witness_io_samples)):
                env2, y2 = witness_io_samples[j]
                if p_name not in env2 or not _other_params_equal(env1, env2, p_name):
                    continue
                x1, x2 = env1[p_name], env2[p_name]
                if rel.kind == "permutation_invariance" and _is_permutation(x1, x2):
                    eq_y = _approx_equal(y1, y2)
                    if eq_y is False:
                        contradicted = True
                        break
                    if eq_y is True:
                        corroborated_pairs += 1
                elif rel.kind == "scaling_invariance":
                    k = _is_scaled_ratio(x1, x2)
                    if k is not None:
                        eq_y = _approx_equal(y1, y2)
                        if eq_y is False:
                            contradicted = True
                            break
                        if eq_y is True:
                            corroborated_pairs += 1
                elif rel.kind == "homogeneity":
                    k = _is_scaled_ratio(x1, x2)
                    if k is not None:
                        scaled_y1 = _scale_value(y1, k ** rel.degree)
                        if scaled_y1 is not None:
                            eq_y = _approx_equal(y2, scaled_y1)
                            if eq_y is False:
                                contradicted = True
                                break
                            if eq_y is True:
                                corroborated_pairs += 1
                elif rel.kind == "shift_invariance":
                    d = _shift_delta_pair(x1, x2)
                    if d is not None:
                        eq_y = _approx_equal(y1, y2)
                        if eq_y is False:
                            contradicted = True
                            break
                        if eq_y is True:
                            corroborated_pairs += 1
                elif rel.kind == "monotonicity":
                    if _is_num(x1) and _is_num(x2) and _is_num(y1) and _is_num(y2):
                        if float(x2) > float(x1) + _NUMERIC_TOL:
                            if float(y2) < float(y1) - _NUMERIC_TOL:
                                contradicted = True
                                break
                            corroborated_pairs += 1
                        elif float(x1) > float(x2) + _NUMERIC_TOL:
                            if float(y1) < float(y2) - _NUMERIC_TOL:
                                contradicted = True
                                break
                            corroborated_pairs += 1
            if contradicted:
                break
        if contradicted:
            rejected.append((tag, "contradicts_doctest_witness"))
            continue

        # Require formal contract proof OR >= 2 corroborated pairs before promoting
        # an SLM-proposed relation to hard=True (prevents false promotion from 1 lucky pair).
        corroborated_strong = bool(corroborated or corroborated_pairs >= 2)
        eff_hard = bool(rel.hard or corroborated_strong) if rel.source != "slm_proposed" else bool(corroborated_strong)
        kept_rels.append(replace(rel, hard=eff_hard))

    kept_bnds: List[BoundaryWitnessCase] = []
    for bw in oracle.boundaries:
        if allowed_params and any(k not in allowed_params for k, _ in bw.inputs):
            rejected.append((f"boundary({bw.expected_property})", "unknown_param_name"))
            continue
        exp_p = str(bw.expected_property or "").strip()
        if exp_p not in ("no_crash", "exception"):
            syn_err = validate_executable_clause_syntax(exp_p)
            if syn_err is not None:
                rejected.append((f"boundary({exp_p})", syn_err))
                continue
            # Reject bare string literals like "'Invalid input'" (prose) without any comparison/call
            if (
                len(exp_p) >= 2
                and exp_p[0] in ("'", '"')
                and exp_p[-1] == exp_p[0]
                and exp_p[0] not in exp_p[1:-1]
            ):
                rejected.append((f"boundary({exp_p})", "bare_string_expected_property"))
                continue
        kept_bnds.append(bw)

    return replace(
        oracle,
        relations=tuple(kept_rels),
        boundaries=tuple(kept_bnds),
        rejected=tuple(rejected),
    )


def rank_candidates_with_oracle(
    candidates: Sequence[Tuple[Any, OracleEvaluationResult]],
) -> List[Tuple[Any, OracleEvaluationResult]]:
    """
    Stable lexicographic rank descending by:
    `(passed_hard, -boundary_failures, soft_passed, -complexity, score)`.
    """
    def _rank_key(item: Tuple[Any, OracleEvaluationResult]) -> Tuple[int, int, int, int, float]:
        cand_obj, o_res = item
        cand_code = str(getattr(cand_obj, "code", "") or "")
        code_len = len(cand_code) if cand_code else 0
        return (
            1 if o_res.passed_hard else 0,
            -len(o_res.boundary_failures),
            int(o_res.soft_passed),
            -code_len,
            float(o_res.score),
        )

    return sorted(list(candidates), key=_rank_key, reverse=True)


def parse_oracle_marker_text(text: str) -> Optional[OracleEvaluationResult]:
    """Parse `__STRATA_ORACLE_JSON__:{...}` emitted by a confined metamorphic probe."""
    raw = str(text or "")
    idx = raw.rfind(ORACLE_MARKER)
    if idx == -1:
        return None
    tail = raw[idx + len(ORACLE_MARKER) :].strip().splitlines()[0].strip()
    try:
        data = json.loads(tail)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    hard_fails = tuple(str(x) for x in (data.get("hard_failures") or ()))
    bnd_fails = tuple(str(x) for x in (data.get("boundary_failures") or ()))
    soft_p = int(data.get("soft_passed", 0) or 0)
    soft_t = int(data.get("soft_total", 0) or 0)
    passed_hard = bool(data.get("passed_hard", not hard_fails))
    ce = data.get("counterexample")
    ce_s = str(ce) if ce is not None and str(ce).strip() else None
    denom = max(1, soft_t)
    score = (float(soft_p) / float(denom)) if soft_t > 0 else (1.0 if passed_hard else 0.0)
    return OracleEvaluationResult(
        passed_hard=passed_hard,
        hard_failures=hard_fails,
        soft_passed=soft_p,
        soft_total=soft_t,
        boundary_failures=bnd_fails,
        counterexample=ce_s,
        score=score,
    )


__all__ = [
    "BEHAVIORAL_ORACLE_JSON_SCHEMA",
    "BehavioralOracleSpec",
    "BoundaryWitnessCase",
    "METAMORPHIC_KINDS",
    "MetamorphicRelation",
    "ORACLE_MARKER",
    "OracleEvaluationResult",
    "filter_behavioral_oracle",
    "parse_oracle_marker_text",
    "rank_candidates_with_oracle",
    "synthesize_behavioral_oracle",
]
