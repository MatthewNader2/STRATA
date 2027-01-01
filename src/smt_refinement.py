"""
src/smt_refinement.py — Symbolic & SMT-backed multi-variable refinement solver (Layer S).

Provides:
  - Pure tokenizer + recursive-descent algebraic/comparison parser (zero target-AST usage)
  - Exact rational Fourier-Motzkin linear arithmetic satisfiability & model synthesis
  - SymPy fallback for nonlinear polynomial equalities and symbolic tensor shape equations
  - Optional Z3 acceleration when `z3` is installed in the runtime environment
  - Unsound-Spec Guard (`filter_sound_contract`) rejecting UNSAT or witness-falsified clauses
"""
from __future__ import annotations
import logging as _strata_logging
try:
    from .telemetry_hooks import log_swallowed_exception as _log_swallowed
except (ImportError, ValueError):
    from telemetry_hooks import log_swallowed_exception as _log_swallowed
_strata_mod_logger = _strata_logging.getLogger("strata.smt_refinement")

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    import z3 as _z3  # type: ignore[import-not-found]

    _HAS_Z3 = True
except Exception:
    _z3 = None
    _HAS_Z3 = False

try:
    import sympy as _sp  # type: ignore[import-not-found]

    _HAS_SYMPY = True
except Exception:
    _sp = None
    _HAS_SYMPY = False

try:
    from .contract_ir import FormalContractSpec, PostconditionClause, ShapeContract
except (ImportError, ValueError):
    from contract_ir import FormalContractSpec, PostconditionClause, ShapeContract

_DEFAULT_AGG_EVALUATORS: Dict[str, Callable[[Any], Any]] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
}
_CMP_OPS: Tuple[str, ...] = ("<=", ">=", "==", "!=", "<", ">")
_MAX_BRANCHES = 32
_MAX_FM_CONSTRAINTS = 256
_FLOAT_TOL = 1e-7


@dataclass(frozen=True)
class SolverVerdict:
    """Result of a satisfiability or shape-compatibility query."""

    status: str  # "SAT" | "UNSAT" | "UNKNOWN"
    model: Optional[Dict[str, float]] = None
    reason: str = ""
    backend: str = "exact_lra"


@dataclass(frozen=True)
class EntailmentVerdict:
    """Result of an entailment check `assumptions |= goal`."""

    entailed: Optional[bool]  # True | False | None (unknown)
    counterexample: Optional[Dict[str, float]] = None
    reason: str = ""
    backend: str = "exact_lra"


# ---------------------------------------------------------------------------
# Pure Algebraic Tokenizer & Recursive-Descent Parser
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ExprNode:
    kind: str  # "num" | "var" | "call" | "neg" | "bin"
    value: Any = None
    args: Tuple["_ExprNode", ...] = ()


@dataclass(frozen=True)
class _AtomCmp:
    op: str  # "==" | "!=" | "<" | "<=" | ">" | ">="
    lhs: _ExprNode
    rhs: _ExprNode


def _tokenize_expr(text: str) -> Optional[List[Tuple[str, str]]]:
    s = str(text or "")
    out: List[Tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        two = s[i : i + 2]
        if two in ("<=", ">=", "==", "!=", "**"):
            out.append(("OP", two))
            i += 2
            continue
        if ch in ("<", ">", "+", "-", "*", "/", "(", ")", ","):
            out.append(("OP", ch))
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            j = i + 1
            seen_dot = ch == "."
            while j < n and (s[j].isdigit() or (s[j] == "." and not seen_dot)):
                if s[j] == ".":
                    seen_dot = True
                j += 1
            if j < n and s[j] in ("e", "E"):
                k = j + 1
                if k < n and s[k] in ("+", "-"):
                    k += 1
                if k < n and s[k].isdigit():
                    j = k + 1
                    while j < n and s[j].isdigit():
                        j += 1
            out.append(("NUM", s[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            out.append(("ID", s[i:j]))
            i = j
            continue
        return None
    return out


class _ExprParser:
    def __init__(self, tokens: List[Tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> Optional[Tuple[str, str]]:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self) -> Tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_expr(self) -> Optional[_ExprNode]:
        return self._parse_add()

    def _parse_add(self) -> Optional[_ExprNode]:
        left = self._parse_mul()
        if left is None:
            return None
        while True:
            tk = self._peek()
            if tk is not None and tk[0] == "OP" and tk[1] in ("+", "-"):
                op = self._consume()[1]
                right = self._parse_mul()
                if right is None:
                    return None
                left = _ExprNode("bin", op, (left, right))
            else:
                break
        return left

    def _parse_mul(self) -> Optional[_ExprNode]:
        left = self._parse_unary()
        if left is None:
            return None
        while True:
            tk = self._peek()
            if tk is not None and tk[0] == "OP" and tk[1] in ("*", "/"):
                op = self._consume()[1]
                right = self._parse_unary()
                if right is None:
                    return None
                left = _ExprNode("bin", op, (left, right))
            else:
                break
        return left

    def _parse_unary(self) -> Optional[_ExprNode]:
        tk = self._peek()
        if tk is not None and tk[0] == "OP" and tk[1] in ("+", "-"):
            op = self._consume()[1]
            operand = self._parse_unary()
            if operand is None:
                return None
            return operand if op == "+" else _ExprNode("neg", None, (operand,))
        return self._parse_pow()

    def _parse_pow(self) -> Optional[_ExprNode]:
        base = self._parse_atom()
        if base is None:
            return None
        tk = self._peek()
        if tk is not None and tk[0] == "OP" and tk[1] == "**":
            self._consume()
            exp = self._parse_unary()
            if exp is None:
                return None
            return _ExprNode("bin", "**", (base, exp))
        return base

    def _parse_atom(self) -> Optional[_ExprNode]:
        tk = self._peek()
        if tk is None:
            return None
        kind, val = tk
        if kind == "NUM":
            self._consume()
            try:
                return _ExprNode("num", Fraction(val))
            except Exception:
                try:
                    return _ExprNode("num", Fraction(float(val)).limit_denominator(10**9))
                except Exception:
                    return None
        if kind == "ID":
            self._consume()
            nxt = self._peek()
            if nxt is not None and nxt[0] == "OP" and nxt[1] == "(":
                if not val.isidentifier():
                    return None
                self._consume()  # "("
                arg = self.parse_expr()
                if arg is None:
                    return None
                close = self._peek()
                if close is None or close != ("OP", ")"):
                    return None
                self._consume()  # ")"
                return _ExprNode("call", val, (arg,))
            return _ExprNode("var", val)
        if kind == "OP" and val == "(":
            self._consume()
            inner = self.parse_expr()
            if inner is None:
                return None
            close = self._peek()
            if close is None or close != ("OP", ")"):
                return None
            self._consume()
            return inner
        return None


def parse_expression(expr_str: str) -> Optional[_ExprNode]:
    """Parse a pure algebraic expression string into an internal `_ExprNode`."""
    toks = _tokenize_expr(expr_str)
    if not toks:
        return None
    parser = _ExprParser(toks)
    node = parser.parse_expr()
    if node is None or parser.pos != len(toks):
        return None
    return node


def parse_comparison(expr_str: str) -> Optional[List[_AtomCmp]]:
    """Parse a binary or chained comparison (e.g. `0 <= x <= 1`) into atomic comparisons."""
    s = str(expr_str or "").strip()
    if not s:
        return None
    toks = _tokenize_expr(s)
    if not toks:
        return None
    # Split on top-level comparison operators.
    segments: List[List[Tuple[str, str]]] = []
    ops: List[str] = []
    cur: List[Tuple[str, str]] = []
    depth = 0
    for tk in toks:
        if tk == ("OP", "("):
            depth += 1
            cur.append(tk)
        elif tk == ("OP", ")"):
            depth -= 1
            if depth < 0:
                return None
            cur.append(tk)
        elif depth == 0 and tk[0] == "OP" and tk[1] in _CMP_OPS:
            if not cur:
                return None
            segments.append(cur)
            ops.append(tk[1])
            cur = []
        else:
            cur.append(tk)
    if depth != 0 or not cur or not ops:
        return None
    segments.append(cur)

    expr_nodes: List[_ExprNode] = []
    for seg in segments:
        p = _ExprParser(seg)
        nd = p.parse_expr()
        if nd is None or p.pos != len(seg):
            return None
        expr_nodes.append(nd)
    return [_AtomCmp(op=ops[i], lhs=expr_nodes[i], rhs=expr_nodes[i + 1]) for i in range(len(ops))]


def _canonical_node_symbol(node: _ExprNode) -> Optional[str]:
    if node.kind == "var":
        return str(node.value)
    if node.kind == "call" and len(node.args) == 1:
        inner = _canonical_node_symbol(node.args[0])
        if inner is not None:
            return f"{node.value}__{inner}"
    return None


def _to_linear(node: _ExprNode) -> Optional[Tuple[Dict[str, Fraction], Fraction]]:
    """Extract `(coeffs, const)` representing `sum(c*v) + const` if affine, else None."""
    if node.kind == "num":
        return {}, node.value
    sym = _canonical_node_symbol(node)
    if sym is not None:
        return {sym: Fraction(1)}, Fraction(0)
    if node.kind == "neg":
        sub = _to_linear(node.args[0])
        if sub is None:
            return None
        c, b = sub
        return ({k: -v for k, v in c.items()}, -b)
    if node.kind == "bin":
        op = node.value
        l_lin = _to_linear(node.args[0])
        r_lin = _to_linear(node.args[1])
        if l_lin is None or r_lin is None:
            return None
        lc, lb = l_lin
        rc, rb = r_lin
        if op in ("+", "-"):
            sign = Fraction(1) if op == "+" else Fraction(-1)
            out: Dict[str, Fraction] = dict(lc)
            for k, v in rc.items():
                nv = out.get(k, Fraction(0)) + sign * v
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
            return out, lb + sign * rb
        if op == "*":
            if not lc:
                out = {k: lb * v for k, v in rc.items() if lb * v != 0}
                return out, lb * rb
            if not rc:
                out = {k: rb * v for k, v in lc.items() if rb * v != 0}
                return out, lb * rb
            return None
        if op == "/":
            if not rc and rb != 0:
                out = {k: v / rb for k, v in lc.items() if v != 0}
                return out, lb / rb
            return None
    return None


def _linear_sub(
    lhs: Tuple[Dict[str, Fraction], Fraction],
    rhs: Tuple[Dict[str, Fraction], Fraction],
) -> Tuple[Dict[str, Fraction], Fraction]:
    out: Dict[str, Fraction] = dict(lhs[0])
    for k, v in rhs[0].items():
        nv = out.get(k, Fraction(0)) - v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out, lhs[1] - rhs[1]


# ---------------------------------------------------------------------------
# Exact Rational Fourier-Motzkin Linear Arithmetic Solver
# ---------------------------------------------------------------------------

# Inequality representation: sum(coeffs[v] * v) + const (<= 0 if not strict else < 0)
_LinIneq = Tuple[Dict[str, Fraction], Fraction, bool]


def _substitute_ineq(ineq: _LinIneq, var: str, repl: Tuple[Dict[str, Fraction], Fraction]) -> _LinIneq:
    coeffs, const, strict = ineq
    a = coeffs.get(var)
    if a is None or a == 0:
        return ineq
    new_c: Dict[str, Fraction] = {k: v for k, v in coeffs.items() if k != var}
    for rk, rv in repl[0].items():
        nv = new_c.get(rk, Fraction(0)) + a * rv
        if nv == 0:
            new_c.pop(rk, None)
        else:
            new_c[rk] = nv
    return new_c, const + a * repl[1], strict


def _is_trivially_unsat(ineq: _LinIneq) -> bool:
    coeffs, const, strict = ineq
    return (not coeffs) and (const > 0 or (const == 0 and strict))


def _is_trivially_sat(ineq: _LinIneq) -> bool:
    coeffs, const, strict = ineq
    return (not coeffs) and (const < 0 or (const == 0 and not strict))


def _solve_lra_conjunction(
    equalities: List[Tuple[Dict[str, Fraction], Fraction]],
    inequalities: List[_LinIneq],
) -> Tuple[str, Optional[Dict[str, float]]]:
    """
    Decide satisfiability of a conjunction of exact rational linear equalities
    and (strict or non-strict) inequalities via Gaussian substitution +
    Fourier-Motzkin elimination, reconstructing a witness model when SAT.
    """
    eqs: List[Tuple[Dict[str, Fraction], Fraction]] = list(equalities)
    ineqs: List[_LinIneq] = list(inequalities)
    subst_stack: List[Tuple[str, Tuple[Dict[str, Fraction], Fraction]]] = []

    # 1. Eliminate equalities by exact rational Gaussian substitution.
    while eqs:
        coeffs, const = eqs.pop(0)
        coeffs = {k: v for k, v in coeffs.items() if v != 0}
        if not coeffs:
            if const != 0:
                return "UNSAT", None
            continue
        pivot = sorted(coeffs.keys())[0]
        a = coeffs[pivot]
        repl_c = {k: -v / a for k, v in coeffs.items() if k != pivot}
        repl_b = -const / a
        repl = (repl_c, repl_b)
        subst_stack.append((pivot, repl))
        new_eqs: List[Tuple[Dict[str, Fraction], Fraction]] = []
        for ec, eb in eqs:
            ea = ec.get(pivot)
            if ea is None or ea == 0:
                new_eqs.append((ec, eb))
                continue
            nc = {k: v for k, v in ec.items() if k != pivot}
            for rk, rv in repl_c.items():
                nv = nc.get(rk, Fraction(0)) + ea * rv
                if nv == 0:
                    nc.pop(rk, None)
                else:
                    nc[rk] = nv
            new_eqs.append((nc, eb + ea * repl_b))
        eqs = new_eqs
        ineqs = [_substitute_ineq(iq, pivot, repl) for iq in ineqs]

    # Prune trivial inequalities.
    active: List[_LinIneq] = []
    for iq in ineqs:
        if _is_trivially_unsat(iq):
            return "UNSAT", None
        if not _is_trivially_sat(iq):
            active.append(iq)

    # 2. Fourier-Motzkin elimination preserving original tiers for witness synthesis.
    history: List[Tuple[str, List[_LinIneq]]] = []
    cur = active
    while cur:
        vars_set: Set[str] = set()
        for coeffs, _, _ in cur:
            vars_set.update(coeffs.keys())
        if not vars_set:
            for iq in cur:
                if _is_trivially_unsat(iq):
                    return "UNSAT", None
            break
        # Choose variable minimizing product |pos| * |neg|.
        best_var = ""
        best_cost = None
        for v in sorted(vars_set):
            pos_n = sum(1 for c, _, _ in cur if c.get(v, 0) > 0)
            neg_n = sum(1 for c, _, _ in cur if c.get(v, 0) < 0)
            cost = pos_n * neg_n
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_var = v
        pos_list: List[_LinIneq] = []
        neg_list: List[_LinIneq] = []
        zero_list: List[_LinIneq] = []
        for iq in cur:
            av = iq[0].get(best_var, Fraction(0))
            if av > 0:
                pos_list.append(iq)
            elif av < 0:
                neg_list.append(iq)
            else:
                zero_list.append(iq)
        history.append((best_var, pos_list + neg_list))

        next_cur: List[_LinIneq] = list(zero_list)
        if len(next_cur) + len(pos_list) * len(neg_list) > _MAX_FM_CONSTRAINTS:
            return "UNKNOWN", None
        for pc, pb, ps in pos_list:
            pa = pc[best_var]
            for nc, nb, ns in neg_list:
                na = nc[best_var]  # < 0
                scale_p = Fraction(1) / pa
                scale_n = Fraction(1) / (-na)
                comb_c: Dict[str, Fraction] = {}
                for k, v in pc.items():
                    if k != best_var:
                        comb_c[k] = comb_c.get(k, Fraction(0)) + v * scale_p
                for k, v in nc.items():
                    if k != best_var:
                        nv = comb_c.get(k, Fraction(0)) + v * scale_n
                        if nv == 0:
                            comb_c.pop(k, None)
                        else:
                            comb_c[k] = nv
                comb_c = {k: v for k, v in comb_c.items() if v != 0}
                comb_b = pb * scale_p + nb * scale_n
                comb_s = ps or ns
                comb_iq = (comb_c, comb_b, comb_s)
                if _is_trivially_unsat(comb_iq):
                    return "UNSAT", None
                if not _is_trivially_sat(comb_iq):
                    next_cur.append(comb_iq)
        cur = next_cur

    # 3. Back-substitution to synthesize an exact rational witness model.
    assign: Dict[str, Fraction] = {}
    for var, bounds in reversed(history):
        lo_val: Optional[Fraction] = None
        lo_strict = False
        hi_val: Optional[Fraction] = None
        hi_strict = False
        for coeffs, const, strict in bounds:
            av = coeffs[var]
            rest = const
            for k, v in coeffs.items():
                if k != var:
                    rest += v * assign.get(k, Fraction(0))
            bound = -rest / av
            if av > 0:
                if hi_val is None or bound < hi_val:
                    hi_val = bound
                    hi_strict = strict
                elif bound == hi_val:
                    hi_strict = hi_strict or strict
            else:
                if lo_val is None or bound > lo_val:
                    lo_val = bound
                    lo_strict = strict
                elif bound == lo_val:
                    lo_strict = lo_strict or strict
        if lo_val is not None and hi_val is not None:
            if lo_val < hi_val:
                assign[var] = (lo_val + hi_val) / 2
            elif lo_val == hi_val and not lo_strict and not hi_strict:
                assign[var] = lo_val
            else:
                return "UNSAT", None
        elif lo_val is not None:
            assign[var] = lo_val + (Fraction(1) if lo_strict else Fraction(0))
        elif hi_val is not None:
            assign[var] = hi_val - (Fraction(1) if hi_strict else Fraction(0))
        else:
            assign[var] = Fraction(0)

    for pivot, (repl_c, repl_b) in reversed(subst_stack):
        val = repl_b
        for k, v in repl_c.items():
            val += v * assign.get(k, Fraction(0))
        assign[pivot] = val

    return "SAT", {k: float(v) for k, v in assign.items()}


def _negate_atom(atom: _AtomCmp) -> List[_AtomCmp]:
    if atom.op == "<=":
        return [_AtomCmp(">", atom.lhs, atom.rhs)]
    if atom.op == "<":
        return [_AtomCmp(">=", atom.lhs, atom.rhs)]
    if atom.op == ">=":
        return [_AtomCmp("<", atom.lhs, atom.rhs)]
    if atom.op == ">":
        return [_AtomCmp("<=", atom.lhs, atom.rhs)]
    if atom.op == "!=":
        return [_AtomCmp("==", atom.lhs, atom.rhs)]
    if atom.op == "==":
        return [_AtomCmp("<", atom.lhs, atom.rhs), _AtomCmp(">", atom.lhs, atom.rhs)]
    return []


def _to_sympy(node: _ExprNode, sym_map: Dict[str, Any]) -> Any:
    if not _HAS_SYMPY:
        return None
    if node.kind == "num":
        f: Fraction = node.value
        return _sp.Rational(f.numerator, f.denominator)
    sym = _canonical_node_symbol(node)
    if sym is not None:
        if sym not in sym_map:
            sym_map[sym] = _sp.Symbol(sym, real=True)
        return sym_map[sym]
    if node.kind == "neg":
        sub = _to_sympy(node.args[0], sym_map)
        return -sub if sub is not None else None
    if node.kind == "bin":
        l_sp = _to_sympy(node.args[0], sym_map)
        r_sp = _to_sympy(node.args[1], sym_map)
        if l_sp is None or r_sp is None:
            return None
        op = node.value
        if op == "+":
            return l_sp + r_sp
        if op == "-":
            return l_sp - r_sp
        if op == "*":
            return l_sp * r_sp
        if op == "/":
            return l_sp / r_sp
        if op == "**":
            return l_sp ** r_sp
    return None


def _eval_node_concrete(
    node: _ExprNode,
    env: Dict[str, Any],
    *,
    agg_evaluators: Optional[Dict[str, Callable[[Any], Any]]] = None,
) -> Tuple[bool, Any]:
    if node.kind == "num":
        return True, float(node.value)
    if node.kind == "var":
        nm = str(node.value)
        if nm not in env:
            return False, None
        v = env[nm]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return True, v
        return True, float(v)
    if node.kind == "call" and len(node.args) == 1:
        ok, arg_v = _eval_node_concrete(node.args[0], env, agg_evaluators=agg_evaluators)
        if not ok:
            return False, None
        fn = str(node.value)
        eval_map = agg_evaluators if agg_evaluators is not None else _DEFAULT_AGG_EVALUATORS
        op_fn = eval_map.get(fn)
        if op_fn is None:
            return False, None
        try:
            return True, float(op_fn(arg_v))
        except Exception:
            return False, None
    if node.kind == "neg":
        ok, v = _eval_node_concrete(node.args[0], env, agg_evaluators=agg_evaluators)
        if not ok or not isinstance(v, (int, float)) or isinstance(v, bool):
            return False, None
        return True, -float(v)
    if node.kind == "bin":
        ok_l, lv = _eval_node_concrete(node.args[0], env, agg_evaluators=agg_evaluators)
        ok_r, rv = _eval_node_concrete(node.args[1], env, agg_evaluators=agg_evaluators)
        if not ok_l or not ok_r:
            return False, None
        if isinstance(lv, bool) or isinstance(rv, bool):
            return False, None
        if not isinstance(lv, (int, float)) or not isinstance(rv, (int, float)):
            return False, None
        op = node.value
        try:
            if op == "+":
                return True, float(lv) + float(rv)
            if op == "-":
                return True, float(lv) - float(rv)
            if op == "*":
                return True, float(lv) * float(rv)
            if op == "/":
                if float(rv) == 0.0:
                    return False, None
                return True, float(lv) / float(rv)
            if op == "**":
                return True, float(lv) ** float(rv)
        except Exception:
            return False, None
    return False, None


def _eval_comparison_concrete(expr_str: str, env: Dict[str, Any]) -> Optional[bool]:
    atoms = parse_comparison(expr_str)
    if not atoms:
        return None
    for atom in atoms:
        ok_l, lv = _eval_node_concrete(atom.lhs, env)
        ok_r, rv = _eval_node_concrete(atom.rhs, env)
        if not ok_l or not ok_r:
            return None
        try:
            if isinstance(lv, (int, float)) and not isinstance(lv, bool) and isinstance(rv, (int, float)) and not isinstance(rv, bool):
                if not (math.isfinite(float(lv)) and math.isfinite(float(rv))):
                    return None
                if atom.op == "==":
                    res = math.isclose(float(lv), float(rv), rel_tol=_FLOAT_TOL, abs_tol=_FLOAT_TOL)
                elif atom.op == "!=":
                    res = not math.isclose(float(lv), float(rv), rel_tol=_FLOAT_TOL, abs_tol=_FLOAT_TOL)
                elif atom.op == "<":
                    res = float(lv) < float(rv) - _FLOAT_TOL
                elif atom.op == "<=":
                    res = float(lv) <= float(rv) + _FLOAT_TOL
                elif atom.op == ">":
                    res = float(lv) > float(rv) + _FLOAT_TOL
                elif atom.op == ">=":
                    res = float(lv) >= float(rv) - _FLOAT_TOL
                else:
                    return None
            else:
                if atom.op == "==":
                    res = bool(lv == rv)
                elif atom.op == "!=":
                    res = bool(lv != rv)
                else:
                    return None
        except Exception:
            return None
        if not res:
            return False
    return True


def _parse_dim_sympy(dim_token: str, sym_map: Dict[str, Any]) -> Any:
    if not _HAS_SYMPY:
        return None
    nd = parse_expression(str(dim_token or "").strip())
    if nd is None:
        return None

    def _conv(n: _ExprNode) -> Any:
        if n.kind == "num":
            f: Fraction = n.value
            return _sp.Rational(f.numerator, f.denominator)
        if n.kind == "var":
            nm = str(n.value)
            if nm not in sym_map:
                sym_map[nm] = _sp.Symbol(nm, positive=True, integer=True)
            return sym_map[nm]
        if n.kind == "neg":
            s = _conv(n.args[0])
            return -s if s is not None else None
        if n.kind == "bin":
            l_s = _conv(n.args[0])
            r_s = _conv(n.args[1])
            if l_s is None or r_s is None:
                return None
            if n.value == "+":
                return l_s + r_s
            if n.value == "-":
                return l_s - r_s
            if n.value == "*":
                return l_s * r_s
            if n.value == "/":
                return l_s / r_s
            if n.value == "**":
                return l_s ** r_s
        return None

    return _conv(nd)


def validate_executable_clause_syntax(expr_str: str) -> Optional[str]:
    """
    Target-language-agnostic lexical/structural validator for contract & oracle expressions.
    Rejects empty strings, unbalanced quotes/brackets, bare multi-word prose clauses,
    and type-unsound `.shape == [...]` list comparisons without importing Python `ast`.
    """
    ex = str(expr_str or "").strip()
    if not ex:
        return "empty_expression"
    # Scan tokens outside string literals, checking balanced delimiters & bare word runs.
    in_q: Optional[str] = None
    esc = False
    stack: List[str] = []
    match_open = {")": "(", "]": "[", "}": "{"}
    prev_tok_kind = ""
    prev_word = ""
    ops_kw = {"and", "or", "not", "in", "is", "if", "else"}
    i = 0
    n = len(ex)
    while i < n:
        ch = ex[i]
        if in_q is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = None
                prev_tok_kind = "lit"
                prev_word = ""
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if ch in ("'", '"'):
            in_q = ch
            i += 1
            continue
        if ch in ("(", "[", "{"):
            stack.append(ch)
            prev_tok_kind = "open"
            prev_word = ""
            i += 1
            continue
        if ch in (")", "]", "}"):
            if not stack or stack[-1] != match_open[ch]:
                return "unbalanced_delimiters"
            stack.pop()
            prev_tok_kind = "close"
            prev_word = ""
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (ex[j].isalnum() or ex[j] == "_"):
                j += 1
            word = ex[i:j]
            if prev_tok_kind == "word" and prev_word not in ops_kw and word not in ops_kw:
                return "non_executable_prose"
            prev_tok_kind = "word"
            prev_word = word
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (ex[j].isalnum() or ex[j] == "."):
                j += 1
            prev_tok_kind = "lit"
            prev_word = ""
            i = j
            continue
        prev_tok_kind = "op"
        prev_word = ""
        i += 1
    if in_q is not None or stack:
        return "unbalanced_delimiters"
    # Reject `.shape == [...]` or `.shape != [...]` (tuple vs list comparison)
    ex_compact = "".join(ex.split())
    if ".shape==[" in ex_compact or ".shape!=[" in ex_compact or "]==[" in ex_compact:
        return "type_unsound_shape_list_cmp"
    return None


class SMTRefinementEngine:
    """
    Multi-variable relational refinement & symbolic shape solver.

    Uses optional Z3 when installed, defaulting to an exact rational
    Fourier-Motzkin linear arithmetic solver plus SymPy symbolic checks.
    """

    def __init__(self, *, prefer_z3: bool = True) -> None:
        self.use_z3 = bool(prefer_z3 and _HAS_Z3)

    @property
    def backend_name(self) -> str:
        if self.use_z3:
            return "z3"
        return "exact_lra+sympy" if _HAS_SYMPY else "exact_lra"

    def _solve_atoms_z3(self, atoms: Sequence[_AtomCmp]) -> Optional[SolverVerdict]:
        if not self.use_z3:
            return None
        solver = _z3.Solver()
        vars_z3: Dict[str, Any] = {}

        def _conv(n: _ExprNode) -> Any:
            if n.kind == "num":
                f: Fraction = n.value
                return _z3.Q(f.numerator, f.denominator)
            sym = _canonical_node_symbol(n)
            if sym is not None:
                if sym not in vars_z3:
                    vars_z3[sym] = _z3.Real(sym)
                return vars_z3[sym]
            if n.kind == "neg":
                s = _conv(n.args[0])
                return -s if s is not None else None
            if n.kind == "bin":
                l_z = _conv(n.args[0])
                r_z = _conv(n.args[1])
                if l_z is None or r_z is None:
                    return None
                if n.value == "+":
                    return l_z + r_z
                if n.value == "-":
                    return l_z - r_z
                if n.value == "*":
                    return l_z * r_z
                if n.value == "/":
                    return l_z / r_z
                if n.value == "**":
                    return l_z ** r_z
            return None

        for atom in atoms:
            lz = _conv(atom.lhs)
            rz = _conv(atom.rhs)
            if lz is None or rz is None:
                return SolverVerdict(status="UNKNOWN", reason="untranslatable_expr", backend="z3")
            if atom.op == "==":
                solver.add(lz == rz)
            elif atom.op == "!=":
                solver.add(lz != rz)
            elif atom.op == "<":
                solver.add(lz < rz)
            elif atom.op == "<=":
                solver.add(lz <= rz)
            elif atom.op == ">":
                solver.add(lz > rz)
            elif atom.op == ">=":
                solver.add(lz >= rz)
        chk = solver.check()
        if chk == _z3.sat:
            mdl = solver.model()
            out: Dict[str, float] = {}
            for nm, zv in vars_z3.items():
                val = mdl.eval(zv, model_completion=True)
                try:
                    out[nm] = float(val.as_fraction())
                except Exception:
                    try:
                        out[nm] = float(str(val))
                    except Exception:
                        out[nm] = 0.0
            return SolverVerdict(status="SAT", model=out, backend="z3")
        if chk == _z3.unsat:
            return SolverVerdict(status="UNSAT", reason="z3_unsat", backend="z3")
        return SolverVerdict(status="UNKNOWN", reason="z3_unknown", backend="z3")

    def _solve_atoms_exact(self, atoms: Sequence[_AtomCmp]) -> SolverVerdict:
        if not atoms:
            return SolverVerdict(status="SAT", model={}, backend=self.backend_name)
        eqs: List[Tuple[Dict[str, Fraction], Fraction]] = []
        ineqs: List[_LinIneq] = []
        diseqs: List[Tuple[Dict[str, Fraction], Fraction]] = []
        nonlinear: List[_AtomCmp] = []

        for atom in atoms:
            l_lin = _to_linear(atom.lhs)
            r_lin = _to_linear(atom.rhs)
            if l_lin is None or r_lin is None:
                nonlinear.append(atom)
                continue
            dc, db = _linear_sub(l_lin, r_lin)
            if atom.op == "==":
                eqs.append((dc, db))
            elif atom.op == "<=":
                ineqs.append((dc, db, False))
            elif atom.op == "<":
                ineqs.append((dc, db, True))
            elif atom.op == ">=":
                ineqs.append(({k: -v for k, v in dc.items()}, -db, False))
            elif atom.op == ">":
                ineqs.append(({k: -v for k, v in dc.items()}, -db, True))
            elif atom.op == "!=":
                diseqs.append((dc, db))

        # Inject sound non-negativity axioms for uninterpreted `len(...)` and `abs(...)` symbols.
        all_lin_syms: Set[str] = set()
        for c_map, _ in eqs:
            all_lin_syms.update(c_map.keys())
        for c_map, _, _ in ineqs:
            all_lin_syms.update(c_map.keys())
        for c_map, _ in diseqs:
            all_lin_syms.update(c_map.keys())
        for _sym in sorted(all_lin_syms):
            if _sym.startswith("len__") or _sym.startswith("abs__"):
                ineqs.append(({_sym: Fraction(-1)}, Fraction(0), False))  # -sym <= 0 <=> sym >= 0

        # Handle nonlinear atoms via SymPy when all atoms are univariate or simple equalities.
        if nonlinear:
            return self._solve_nonlinear_sympy(atoms)

        if not diseqs:
            st, mdl = _solve_lra_conjunction(eqs, ineqs)
            return SolverVerdict(status=st, model=mdl, reason=st.lower(), backend=self.backend_name)

        # Branch over disequalities: (E != 0) <=> (E < 0) or (E > 0).
        branches: List[List[_LinIneq]] = [list(ineqs)]
        for dc, db in diseqs:
            next_br: List[List[_LinIneq]] = []
            for br in branches:
                next_br.append(br + [(dc, db, True)])
                next_br.append(br + [({k: -v for k, v in dc.items()}, -db, True)])
            if len(next_br) > _MAX_BRANCHES:
                return SolverVerdict(status="UNKNOWN", reason="diseq_branch_cap", backend=self.backend_name)
            branches = next_br

        saw_unknown = False
        for br in branches:
            st, mdl = _solve_lra_conjunction(eqs, br)
            if st == "SAT":
                return SolverVerdict(status="SAT", model=mdl, reason="sat", backend=self.backend_name)
            if st == "UNKNOWN":
                saw_unknown = True
        if saw_unknown:
            return SolverVerdict(status="UNKNOWN", reason="fm_cap", backend=self.backend_name)
        return SolverVerdict(status="UNSAT", reason="unsat", backend=self.backend_name)

    def _solve_nonlinear_sympy(self, atoms: Sequence[_AtomCmp]) -> SolverVerdict:
        if not _HAS_SYMPY:
            return SolverVerdict(status="UNKNOWN", reason="nonlinear_no_sympy", backend="exact_lra")
        sym_map: Dict[str, Any] = {}
        eq_exprs: List[Any] = []
        rel_exprs: List[Any] = []
        for atom in atoms:
            ls = _to_sympy(atom.lhs, sym_map)
            rs = _to_sympy(atom.rhs, sym_map)
            if ls is None or rs is None:
                return SolverVerdict(status="UNKNOWN", reason="sympy_parse_fail", backend=self.backend_name)
            diff = _sp.simplify(ls - rs)
            if atom.op == "==":
                if diff == 0:
                    continue
                if diff.is_number:
                    return SolverVerdict(status="UNSAT", reason="constant_contradiction", backend=self.backend_name)
                eq_exprs.append(diff)
            elif atom.op == "!=":
                if diff == 0:
                    return SolverVerdict(status="UNSAT", reason="constant_contradiction", backend=self.backend_name)
                rel_exprs.append(_sp.Ne(ls, rs))
            elif atom.op == "<=":
                rel_exprs.append(_sp.Le(ls, rs))
            elif atom.op == "<":
                rel_exprs.append(_sp.Lt(ls, rs))
            elif atom.op == ">=":
                rel_exprs.append(_sp.Ge(ls, rs))
            elif atom.op == ">":
                rel_exprs.append(_sp.Gt(ls, rs))
        if len(sym_map) == 1 and not eq_exprs:
            sym = next(iter(sym_map.values()))
            try:
                sol = _sp.reduce_inequalities(rel_exprs, sym)
                if sol == _sp.false or sol is False:
                    return SolverVerdict(status="UNSAT", reason="sympy_unsat", backend=self.backend_name)
                if sol == _sp.true or sol is True:
                    return SolverVerdict(status="SAT", model={str(sym): 0.0}, backend=self.backend_name)
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "smt_refinement:L955", _sw_exc)
        if eq_exprs:
            try:
                sols = _sp.solve(eq_exprs, list(sym_map.values()), dict=True)
                if not sols:
                    return SolverVerdict(status="UNSAT", reason="sympy_no_root", backend=self.backend_name)
                for sol in sols:
                    if all(
                        rel.subs(sol) == _sp.true or rel.subs(sol) is True
                        for rel in rel_exprs
                    ):
                        mdl: Dict[str, float] = {}
                        for k, v in sol.items():
                            try:
                                mdl[str(k)] = float(v.evalf())
                            except Exception as _sw_exc:
                                _log_swallowed(_strata_mod_logger, "smt_refinement:L971", _sw_exc)
                        return SolverVerdict(status="SAT", model=mdl, backend=self.backend_name)
                if rel_exprs:
                    return SolverVerdict(status="UNSAT", reason="sympy_rel_unsat", backend=self.backend_name)
            except Exception as _sw_exc:
                _log_swallowed(_strata_mod_logger, "smt_refinement:L976", _sw_exc)
        return SolverVerdict(status="UNKNOWN", reason="nonlinear_undecided", backend=self.backend_name)

    def _collect_atoms(
        self,
        constraints: Sequence[str],
        domain_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    ) -> Tuple[List[_AtomCmp], bool]:
        atoms: List[_AtomCmp] = []
        had_unknown = False
        for raw in constraints:
            s = str(raw or "").strip()
            if not s:
                continue
            parsed = parse_comparison(s)
            if not parsed:
                had_unknown = True
                continue
            atoms.extend(parsed)
        if domain_bounds:
            for vn, (lo, hi) in domain_bounds.items():
                if not vn:
                    continue
                if lo is not None:
                    atoms.append(_AtomCmp(">=", _ExprNode("var", vn), _ExprNode("num", Fraction(lo).limit_denominator(10**9))))
                if hi is not None:
                    atoms.append(_AtomCmp("<=", _ExprNode("var", vn), _ExprNode("num", Fraction(hi).limit_denominator(10**9))))
        return atoms, had_unknown

    def check_satisfiable(
        self,
        constraints: Sequence[str],
        domain_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    ) -> SolverVerdict:
        atoms, had_unknown = self._collect_atoms(constraints, domain_bounds)
        if not atoms:
            if had_unknown:
                return SolverVerdict(status="UNKNOWN", reason="unparsed_constraints", backend=self.backend_name)
            return SolverVerdict(status="SAT", model={}, backend=self.backend_name)
        z3_v = self._solve_atoms_z3(atoms)
        verdict = z3_v if z3_v is not None else self._solve_atoms_exact(atoms)
        if verdict.status == "SAT" and had_unknown:
            return SolverVerdict(status="UNKNOWN", model=verdict.model, reason="partial_parse", backend=verdict.backend)
        return verdict

    def entails(self, assumptions: Sequence[str], goal: str) -> EntailmentVerdict:
        """Prove `assumptions |= goal` by checking unsatisfiability of `assumptions & ~goal`."""
        goal_atoms = parse_comparison(str(goal or "").strip())
        if not goal_atoms:
            return EntailmentVerdict(entailed=None, reason="unparsed_goal", backend=self.backend_name)
        assump_atoms, _ = self._collect_atoms(assumptions)
        saw_unknown = False
        for g_atom in goal_atoms:
            for neg_atom in _negate_atom(g_atom):
                branch = assump_atoms + [neg_atom]
                z3_v = self._solve_atoms_z3(branch)
                verdict = z3_v if z3_v is not None else self._solve_atoms_exact(branch)
                if verdict.status == "SAT":
                    return EntailmentVerdict(
                        entailed=False,
                        counterexample=verdict.model,
                        reason=f"counterexample_refutes_{g_atom.op}",
                        backend=verdict.backend,
                    )
                if verdict.status == "UNKNOWN":
                    saw_unknown = True
        if saw_unknown:
            return EntailmentVerdict(entailed=None, reason="solver_unknown", backend=self.backend_name)
        return EntailmentVerdict(entailed=True, reason="proved_unsat_negation", backend=self.backend_name)

    def check_symbolic_equivalence(self, lhs_expr: str, rhs_expr: str) -> Optional[bool]:
        """Return True iff `lhs_expr == rhs_expr` identically, False if demonstrably unequal, else None."""
        if not _HAS_SYMPY:
            return None
        l_nd = parse_expression(lhs_expr)
        r_nd = parse_expression(rhs_expr)
        if l_nd is None or r_nd is None:
            return None
        sym_map: Dict[str, Any] = {}
        l_sp = _to_sympy(l_nd, sym_map)
        r_sp = _to_sympy(r_nd, sym_map)
        if l_sp is None or r_sp is None:
            return None
        try:
            diff = _sp.simplify(l_sp - r_sp)
            if diff == 0:
                return True
            return False
        except Exception:
            return None

    def check_shape_compatibility(
        self,
        in_shapes: Sequence[Tuple[str, ...]],
        out_shape: Tuple[str, ...],
        *,
        op_kind: str = "reshape",
    ) -> SolverVerdict:
        """Symbolically validate reshape, N-D batched matmul, and N-D broadcast shape contracts."""
        if not _HAS_SYMPY:
            # Pure-Python concrete integer shape check when SymPy is unavailable.
            op_fb = str(op_kind or "reshape").strip().lower()
            if op_fb == "reshape" and in_shapes and out_shape:
                try:
                    in_prod = 1
                    for d_s in in_shapes[0]:
                        in_prod *= int(str(d_s).strip())
                    out_prod = 1
                    for d_s in out_shape:
                        out_prod *= int(str(d_s).strip())
                    if in_prod == out_prod:
                        return SolverVerdict(status="SAT", reason="reshape_element_count_preserved", backend=self.backend_name)
                    return SolverVerdict(
                        status="UNSAT",
                        reason=f"reshape_mismatch: {in_prod} != {out_prod}",
                        backend=self.backend_name,
                    )
                except (ValueError, TypeError):
                    pass
            return SolverVerdict(status="UNKNOWN", reason="sympy_unavailable", backend=self.backend_name)
        if not in_shapes or not out_shape:
            return SolverVerdict(status="UNKNOWN", reason="missing_shape", backend=self.backend_name)
        sym_map: Dict[str, Any] = {}
        op = str(op_kind or "reshape").strip().lower()

        parsed_ins: List[List[Any]] = []
        for shp in in_shapes:
            dims = [_parse_dim_sympy(d, sym_map) for d in shp]
            if not dims or any(d is None for d in dims):
                return SolverVerdict(status="UNKNOWN", reason="unparsed_input_shape", backend=self.backend_name)
            parsed_ins.append(dims)
        parsed_out = [_parse_dim_sympy(d, sym_map) for d in out_shape]
        if not parsed_out or any(d is None for d in parsed_out):
            return SolverVerdict(status="UNKNOWN", reason="unparsed_output_shape", backend=self.backend_name)

        def _dim_eq(a: Any, b: Any) -> bool:
            return _sp.simplify(a - b) == 0

        def _broadcast_pair(a: Sequence[Any], b: Sequence[Any]) -> Optional[List[Any]]:
            ra = list(reversed(a))
            rb = list(reversed(b))
            n_max = max(len(ra), len(rb))
            res: List[Any] = []
            for i in range(n_max):
                da = ra[i] if i < len(ra) else _sp.Integer(1)
                db = rb[i] if i < len(rb) else _sp.Integer(1)
                if _dim_eq(da, db):
                    res.append(da)
                elif _dim_eq(da, _sp.Integer(1)):
                    res.append(db)
                elif _dim_eq(db, _sp.Integer(1)):
                    res.append(da)
                else:
                    return None
            return list(reversed(res))

        if op == "reshape":
            prod_in = _sp.Integer(1)
            for d in parsed_ins[0]:
                prod_in *= d
            prod_out = _sp.Integer(1)
            for d in parsed_out:
                prod_out *= d
            if _sp.simplify(prod_in - prod_out) == 0:
                return SolverVerdict(status="SAT", reason="reshape_element_count_preserved", backend=self.backend_name)
            return SolverVerdict(
                status="UNSAT",
                reason=f"reshape_mismatch: {_sp.simplify(prod_in)} != {_sp.simplify(prod_out)}",
                backend=self.backend_name,
            )

        if op == "matmul":
            if len(parsed_ins) < 2:
                return SolverVerdict(status="UNKNOWN", reason="matmul_needs_two_inputs", backend=self.backend_name)
            a, b = parsed_ins[0], parsed_ins[1]
            if len(a) == 1 and len(b) == 1:
                if not _dim_eq(a[0], b[0]):
                    return SolverVerdict(status="UNSAT", reason="dot_inner_mismatch", backend=self.backend_name)
                return SolverVerdict(status="SAT", reason="dot_compatible", backend=self.backend_name)
            if len(a) >= 2 and len(b) >= 2:
                if not _dim_eq(a[-1], b[-2]):
                    return SolverVerdict(
                        status="UNSAT",
                        reason=f"matmul_inner_mismatch: {a[-1]} != {b[-2]}",
                        backend=self.backend_name,
                    )
                batch = _broadcast_pair(a[:-2], b[:-2])
                if batch is None:
                    return SolverVerdict(status="UNSAT", reason="matmul_batch_mismatch", backend=self.backend_name)
                expected = batch + [a[-2], b[-1]]
                if len(expected) != len(parsed_out) or any(not _dim_eq(e, o) for e, o in zip(expected, parsed_out)):
                    return SolverVerdict(
                        status="UNSAT",
                        reason=f"matmul_output_mismatch: expected {expected} != {parsed_out}",
                        backend=self.backend_name,
                    )
                return SolverVerdict(status="SAT", reason="matmul_compatible", backend=self.backend_name)
            return SolverVerdict(status="UNKNOWN", reason="matmul_rank_case", backend=self.backend_name)

        if op in ("broadcast", "elementwise"):
            acc = parsed_ins[0]
            for nxt in parsed_ins[1:]:
                merged = _broadcast_pair(acc, nxt)
                if merged is None:
                    return SolverVerdict(status="UNSAT", reason="broadcast_input_incompatible", backend=self.backend_name)
                acc = merged
            if len(acc) != len(parsed_out) or any(not _dim_eq(e, o) for e, o in zip(acc, parsed_out)):
                return SolverVerdict(
                    status="UNSAT",
                    reason=f"broadcast_output_mismatch: expected {acc} != {parsed_out}",
                    backend=self.backend_name,
                )
            return SolverVerdict(status="SAT", reason="broadcast_compatible", backend=self.backend_name)

        return SolverVerdict(status="UNKNOWN", reason=f"unknown_op_kind:{op}", backend=self.backend_name)

    def filter_sound_contract(
        self,
        contract: FormalContractSpec,
        *,
        witness_io_samples: Sequence[Tuple[Dict[str, Any], Any]] = (),
        result_var: str = "result",
        fail_closed_on_unknown: bool = False,
    ) -> FormalContractSpec:
        """
        Unsound-Spec Guard: discard any UNSAT, mutually contradictory, or
        explicit-witness-falsified clause before compiling Hoare assertions.
        When `fail_closed_on_unknown=True`, also reject `UNKNOWN` verdicts.
        """
        if contract is None or contract.is_empty():
            return FormalContractSpec()

        rejected: List[Tuple[str, str]] = list(contract.rejected_clauses)

        # 1. Preconditions: keep incrementally satisfiable executable clauses.
        accepted_pre: List[PostconditionClause] = []
        accepted_pre_exprs: List[str] = []
        for pre in contract.preconditions:
            ex_err = validate_executable_clause_syntax(pre.expr)
            if ex_err is not None:
                rejected.append((pre.expr, ex_err))
                continue
            cand = accepted_pre_exprs + [pre.expr]
            v = self.check_satisfiable(cand)
            if v.status == "UNSAT" or (fail_closed_on_unknown and v.status == "UNKNOWN"):
                rejected.append((pre.expr, "unsat_precondition" if v.status == "UNSAT" else "unknown_precondition"))
                continue
            accepted_pre.append(pre)
            accepted_pre_exprs.append(pre.expr)

        # 2. Postconditions: check executability, satisfiability w.r.t. preconditions + accepted posts,
        #    and reject any clause falsified by an explicit prompt doctest witness.
        accepted_post: List[PostconditionClause] = []
        accepted_post_exprs: List[str] = []
        for post in contract.postconditions:
            ex_err_p = validate_executable_clause_syntax(post.expr)
            if ex_err_p is not None:
                rejected.append((post.expr, ex_err_p))
                continue
            # First check standalone satisfiability against preconditions.
            v_single = self.check_satisfiable(accepted_pre_exprs + [post.expr])
            if v_single.status == "UNSAT" or (fail_closed_on_unknown and v_single.status == "UNKNOWN"):
                rejected.append((post.expr, "unsat_postcondition" if v_single.status == "UNSAT" else "unknown_postcondition"))
                continue
            # Check consistency against explicit concrete witness samples.
            falsified = False
            for inp_env, exp_out in witness_io_samples:
                eval_env = dict(inp_env)
                eval_env[result_var] = exp_out
                ev = _eval_comparison_concrete(post.expr, eval_env)
                if ev is False:
                    rejected.append((post.expr, "falsified_by_explicit_witness"))
                    falsified = True
                    break
            if falsified:
                continue
            # Check mutual consistency with already-accepted postconditions.
            v_mut = self.check_satisfiable(accepted_pre_exprs + accepted_post_exprs + [post.expr])
            if v_mut.status == "UNSAT" or (fail_closed_on_unknown and v_mut.status == "UNKNOWN"):
                rejected.append((post.expr, "contradicts_prior_postcondition" if v_mut.status == "UNSAT" else "unknown_mutual_postcondition"))
                continue
            accepted_post.append(post)
            accepted_post_exprs.append(post.expr)

        # 3. Shape contracts: drop any symbolically UNSAT shape equation.
        accepted_shapes: List[ShapeContract] = []
        for sc in contract.shape_contracts:
            in_list = [dims for _, dims in sc.input_shapes]
            sv = self.check_shape_compatibility(in_list, sc.output_shape, op_kind=sc.op_kind)
            if sv.status == "UNSAT" or (fail_closed_on_unknown and sv.status == "UNKNOWN"):
                rejected.append((str(sc.to_dict()), f"unsat_shape:{sv.reason}"))
                continue
            accepted_shapes.append(sc)

        return replace(
            contract,
            preconditions=tuple(accepted_pre),
            postconditions=tuple(accepted_post),
            shape_contracts=tuple(accepted_shapes),
            rejected_clauses=tuple(rejected),
        )


__all__ = [
    "EntailmentVerdict",
    "SMTRefinementEngine",
    "SolverVerdict",
    "parse_comparison",
    "parse_expression",
]
