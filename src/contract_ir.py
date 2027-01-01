"""
src/contract_ir.py — Language-agnostic dynamic Hoare contract IR for STRATA (Layer S).

Defines immutable formal contract representations (preconditions, postconditions,
read/write frame clauses, and symbolic shape equations), a strict JSON schema for
SLM contract synthesis, and a stub-safe extractor that never raises on malformed
or non-contract model outputs.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .drivers.base import strip_reasoning_spans
except (ImportError, ValueError):
    from drivers.base import strip_reasoning_spans

VALID_CLAUSE_KINDS: Tuple[str, ...] = (
    "relational",
    "shape",
    "bounds",
    "ordering",
    "non_null",
    "conservation",
)

VALID_FRAME_MODES: Tuple[str, ...] = ("unmodified", "may_mutate", "consumed")

VALID_SHAPE_OP_KINDS: Tuple[str, ...] = ("reshape", "matmul", "broadcast", "elementwise")


@dataclass(frozen=True)
class ShapeContract:
    """Symbolic shape relation over named inputs and an output dimension tuple."""

    input_shapes: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    output_shape: Tuple[str, ...] = ()
    op_kind: str = "reshape"

    def input_shape_map(self) -> Dict[str, Tuple[str, ...]]:
        """Return input shapes as a plain mapping `{name: dim_tuple}`."""
        return {name: dims for name, dims in self.input_shapes}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_kind": self.op_kind,
            "input_shapes": {name: list(dims) for name, dims in self.input_shapes},
            "output_shape": list(self.output_shape),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["ShapeContract"]:
        if not isinstance(data, dict):
            return None
        op_kind = str(data.get("op_kind") or "reshape").strip().lower()
        if op_kind not in VALID_SHAPE_OP_KINDS:
            op_kind = "reshape"
        raw_in = data.get("input_shapes")
        in_pairs: List[Tuple[str, Tuple[str, ...]]] = []
        if isinstance(raw_in, dict):
            for k, v in raw_in.items():
                kn = str(k or "").strip()
                if not kn or not isinstance(v, (list, tuple)):
                    continue
                dims = tuple(str(d).strip() for d in v if str(d).strip())
                if dims:
                    in_pairs.append((kn, dims))
        raw_out = data.get("output_shape")
        if not isinstance(raw_out, (list, tuple)):
            return None
        out_dims = tuple(str(d).strip() for d in raw_out if str(d).strip())
        if not in_pairs or not out_dims:
            return None
        return cls(
            input_shapes=tuple(in_pairs),
            output_shape=out_dims,
            op_kind=op_kind,
        )


@dataclass(frozen=True)
class FrameClause:
    """Frame specification declaring whether an input binding may be mutated."""

    var_name: str
    mode: str = "unmodified"

    def to_dict(self) -> Dict[str, Any]:
        return {"var_name": self.var_name, "mode": self.mode}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["FrameClause"]:
        if not isinstance(data, dict):
            return None
        vn = str(data.get("var_name") or "").strip()
        if not vn or not vn.isidentifier():
            return None
        mode = str(data.get("mode") or "unmodified").strip().lower()
        if mode not in VALID_FRAME_MODES:
            mode = "unmodified"
        return cls(var_name=vn, mode=mode)


@dataclass(frozen=True)
class PostconditionClause:
    """Pure algebraic or relational contract clause (used for both pre and post)."""

    expr: str
    kind: str = "relational"
    source: str = "slm_contract"

    def to_dict(self) -> Dict[str, Any]:
        return {"expr": self.expr, "kind": self.kind, "source": self.source}

    @classmethod
    def from_dict(cls, data: Any) -> Optional["PostconditionClause"]:
        if isinstance(data, str):
            ex = data.strip()
            return cls(expr=ex) if ex else None
        if isinstance(data, dict):
            ex = str(data.get("expr") or "").strip()
            if not ex:
                return None
            kind = str(data.get("kind") or "relational").strip().lower()
            if kind not in VALID_CLAUSE_KINDS:
                kind = "relational"
            source = str(data.get("source") or "slm_contract").strip()
            return cls(expr=ex, kind=kind, source=source)
        return None


@dataclass(frozen=True)
class FormalContractSpec:
    """Immutable Hoare-triple contract attached to a synthesis goal."""

    preconditions: Tuple[PostconditionClause, ...] = ()
    postconditions: Tuple[PostconditionClause, ...] = ()
    frames: Tuple[FrameClause, ...] = ()
    shape_contracts: Tuple[ShapeContract, ...] = ()
    provenance: str = "none"
    rejected_clauses: Tuple[Tuple[str, str], ...] = ()

    def is_empty(self) -> bool:
        return not (
            self.preconditions
            or self.postconditions
            or self.frames
            or self.shape_contracts
        )

    def unmodified_vars(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for fc in self.frames:
            if fc.mode == "unmodified" and fc.var_name not in seen:
                seen.append(fc.var_name)
        return tuple(seen)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preconditions": [c.to_dict() for c in self.preconditions],
            "postconditions": [c.to_dict() for c in self.postconditions],
            "frames": [f.to_dict() for f in self.frames],
            "shape_contracts": [s.to_dict() for s in self.shape_contracts],
            "provenance": self.provenance,
            "rejected_clauses": [[k, v] for k, v in self.rejected_clauses],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FormalContractSpec":
        if not isinstance(data, dict):
            return cls()
        pres = tuple(
            c for c in (PostconditionClause.from_dict(x) for x in (data.get("preconditions") or ()))
            if c is not None
        )
        posts = tuple(
            c for c in (PostconditionClause.from_dict(x) for x in (data.get("postconditions") or ()))
            if c is not None
        )
        frames = tuple(
            f for f in (FrameClause.from_dict(x) for x in (data.get("frames") or ()))
            if f is not None
        )
        shapes = tuple(
            s for s in (ShapeContract.from_dict(x) for x in (data.get("shape_contracts") or ()))
            if s is not None
        )
        rej: List[Tuple[str, str]] = []
        for item in (data.get("rejected_clauses") or ()):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                rej.append((str(item[0]), str(item[1])))
        prov = str(data.get("provenance") or ("dict" if (pres or posts or frames or shapes) else "none"))
        return cls(
            preconditions=pres,
            postconditions=posts,
            frames=frames,
            shape_contracts=shapes,
            provenance=prov,
            rejected_clauses=tuple(rej),
        )


CONTRACT_SYNTHESIS_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "preconditions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "postconditions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "unmodified_inputs": {
            "type": "array",
            "items": {"type": "string"},
        },
        "shape_equations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "op_kind": {
                        "type": "string",
                        "enum": list(VALID_SHAPE_OP_KINDS),
                    },
                    "input_shapes": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "output_shape": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["op_kind", "input_shapes", "output_shape"],
            },
        },
    },
    "required": [
        "preconditions",
        "postconditions",
        "unmodified_inputs",
        "shape_equations",
    ],
}

_REQUIRED_CONTRACT_KEYS = ("preconditions", "postconditions", "unmodified_inputs", "shape_equations")


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strip reasoning tags and optional markdown fences, then parse a JSON dict."""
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
    snippet = cleaned[start : end + 1]
    try:
        obj = json.loads(snippet)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _invoke_structured_generator(
    generate_fn: Callable[..., str],
    user_msg: str,
    schema: Dict[str, Any],
    sys_prompt: str,
    *,
    max_tokens: int,
) -> str:
    """Invoke `generate_fn` passing optional kwargs only when accepted by its signature."""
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


def synthesize_formal_contract(
    prompt: str,
    *,
    generate_fn: Optional[Callable[..., str]],
    function_name: Optional[str] = None,
    function_params: Sequence[str] = (),
    target_var: Optional[str] = None,
    initial_env: Optional[Dict[str, str]] = None,
    max_tokens: int = 256,
) -> FormalContractSpec:
    """
    Ask the SLM to propose a pure algebraic/relational Hoare contract matching
    `CONTRACT_SYNTHESIS_JSON_SCHEMA`. Returns an empty `FormalContractSpec()` on
    missing generator, empty prompt, or non-contract JSON output.
    """
    prompt_s = str(prompt or "").strip()
    if generate_fn is None or not prompt_s:
        return FormalContractSpec()

    params_clean = [str(p).strip() for p in function_params if str(p or "").strip().isidentifier()]
    env_keys = [str(k).strip() for k in (initial_env or {}).keys() if str(k or "").strip().isidentifier()]
    allowed_inputs = set(params_clean) | set(env_keys)

    sys_prompt = (
        "Extract minimal, strictly certain formal contracts as JSON matching the schema.\n"
        "Use pure algebraic/relational comparisons over `result` and parameter names "
        "(e.g. `result >= 0`, `len(result) == len(xs)`, `sum(result) == 1`).\n"
        "List inputs in `unmodified_inputs` only when they must not be mutated in place.\n"
        "Leave arrays empty if uncertain; never invent speculative constraints."
    )
    meta_lines: List[str] = []
    if function_name:
        meta_lines.append(f"Target callable: {function_name}({', '.join(params_clean)})")
    if target_var:
        meta_lines.append(f"Target binding: {target_var}")
    if env_keys:
        meta_lines.append(f"Environment inputs: {', '.join(sorted(set(env_keys)))}")
    user_msg = ("\n".join(meta_lines) + "\n\n" if meta_lines else "") + prompt_s

    try:
        raw_out = _invoke_structured_generator(
            generate_fn,
            user_msg,
            CONTRACT_SYNTHESIS_JSON_SCHEMA,
            sys_prompt,
            max_tokens=max_tokens,
        )
    except Exception:
        return FormalContractSpec()

    parsed = _extract_json_object(raw_out)
    if parsed is None:
        return FormalContractSpec()
    # Ignore unrelated stub JSON (e.g. ProgramTerm or entailment dicts).
    if not any(k in parsed for k in _REQUIRED_CONTRACT_KEYS):
        return FormalContractSpec()

    raw_pres = parsed.get("preconditions")
    raw_posts = parsed.get("postconditions")
    raw_unmod = parsed.get("unmodified_inputs")
    raw_shapes = parsed.get("shape_equations")

    pres: List[PostconditionClause] = []
    if isinstance(raw_pres, list):
        for item in raw_pres:
            cl = PostconditionClause.from_dict(item)
            if cl is not None:
                pres.append(cl)

    posts: List[PostconditionClause] = []
    if isinstance(raw_posts, list):
        for item in raw_posts:
            cl = PostconditionClause.from_dict(item)
            if cl is not None:
                posts.append(cl)

    frames: List[FrameClause] = []
    seen_frames: Set[str] = set()
    if isinstance(raw_unmod, list):
        for item in raw_unmod:
            vn = str(item or "").strip()
            if not vn or not vn.isidentifier() or vn in seen_frames:
                continue
            if allowed_inputs and vn not in allowed_inputs:
                continue
            seen_frames.add(vn)
            frames.append(FrameClause(var_name=vn, mode="unmodified"))

    shapes: List[ShapeContract] = []
    if isinstance(raw_shapes, list):
        for item in raw_shapes:
            sc = ShapeContract.from_dict(item)
            if sc is not None:
                shapes.append(sc)

    if not (pres or posts or frames or shapes):
        return FormalContractSpec()

    return FormalContractSpec(
        preconditions=tuple(pres),
        postconditions=tuple(posts),
        frames=tuple(frames),
        shape_contracts=tuple(shapes),
        provenance="slm_contract",
    )


__all__ = [
    "CONTRACT_SYNTHESIS_JSON_SCHEMA",
    "FormalContractSpec",
    "FrameClause",
    "PostconditionClause",
    "ShapeContract",
    "VALID_CLAUSE_KINDS",
    "VALID_FRAME_MODES",
    "VALID_SHAPE_OP_KINDS",
    "synthesize_formal_contract",
]
