"""
src/drivers/base.py — Abstract Target-Language Driver Protocol for STRATA.

Decouples syntax validation, fenced block extraction, literal/dependency rendering,
witness harness synthesis, Tier-2 static elaboration, and confined execution from
STRATA's core planning and verification engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from ..language_backend import LexicalLanguageBackend, get_language_backend
    from ..schema import TOP_CARRIERS
    from ..type_system import parse_carrier
except (ImportError, ValueError):
    from language_backend import LexicalLanguageBackend, get_language_backend
    from schema import TOP_CARRIERS
    from type_system import parse_carrier


@dataclass
class ElaborationOutcome:
    """Language-agnostic Tier-2 verification and repair outcome."""

    ok: bool
    code: str = ""
    refusal_kind: Optional[str] = None
    diagnostics: List[str] = field(default_factory=list)
    holes_filled: int = 0
    coercions_inserted: int = 0
    imports_elaborated: List[str] = field(default_factory=list)
    suggested_morphisms: List[Any] = field(default_factory=list)
    stripped_fixture_vars: List[str] = field(default_factory=list)
    certificate_tier: str = "BOUNDARY_VERIFIED"
    used_open_world_external: bool = False
    unknown_symbols: Tuple[str, ...] = ()


def strip_reasoning_spans(text: str) -> str:
    """Strip `<think>...</think>` reasoning spans cleanly."""
    cur = text
    while True:
        low = cur.lower()
        t_start = low.find("<think>")
        if t_start == -1:
            break
        t_end = low.find("</think>", t_start + 7)
        if t_end != -1:
            cur = (cur[:t_start] + "\n" + cur[t_end + 8 :]).strip()
        else:
            fence_pos = low.find("```", t_start + 7)
            before = cur[:t_start].strip()
            if fence_pos != -1:
                cur = cur[fence_pos:].strip() if not before else (before + "\n" + cur[fence_pos:]).strip()
            else:
                cur = before
            break
    return cur


class LanguageDriver:
    """Target-language-agnostic driver interface configured solely by `LanguageSpec`."""

    def __init__(self, spec: Optional[Any] = None) -> None:
        self.spec = spec
        self.backend = get_language_backend(spec) if spec is not None else LexicalLanguageBackend(None)

    @property
    def name(self) -> str:
        if self.spec is not None and getattr(self.spec, "name", None):
            return str(self.spec.name).strip().lower()
        return "target"

    @property
    def is_python(self) -> bool:
        return False

    @property
    def fence_aliases(self) -> Tuple[str, ...]:
        raw: List[str] = []
        if self.spec is not None:
            for al in (getattr(self.spec, "fence_aliases", None) or ()):
                s = str(al or "").strip().lower()
                if s and s not in raw:
                    raw.append(s)
            nm = str(getattr(self.spec, "name", None) or "").strip().lower()
            if nm and nm not in raw:
                raw.append(nm)
        return tuple(raw)

    @property
    def primary_fence(self) -> str:
        aliases = self.fence_aliases
        return f"```{aliases[0]}" if aliases else "```"

    @property
    def line_comment(self) -> str:
        if self.spec is not None and getattr(self.spec, "line_comment", None):
            return str(self.spec.line_comment)
        return "#"

    @property
    def artifact_kind(self) -> str:
        if self.spec is not None and getattr(self.spec, "artifact_kind", None):
            return str(self.spec.artifact_kind).strip().lower()
        return "imperative"

    @property
    def function_keyword(self) -> str:
        if self.spec is not None and getattr(self.spec, "function_keyword", None):
            return str(self.spec.function_keyword).strip()
        return "fn"

    @property
    def null_literal(self) -> str:
        if self.spec is not None and getattr(self.spec, "null_literal", None) is not None:
            return str(self.spec.null_literal)
        return "null"

    @property
    def bool_literals(self) -> Tuple[str, str]:
        if self.spec is not None:
            bl = list(getattr(self.spec, "bool_literals", None) or ())
            if len(bl) >= 2:
                return str(bl[0]), str(bl[1])
        return ("true", "false")

    def is_lambda_expression(self, expr: str) -> bool:
        """Return True when `expr` uses the active backend's declared `lambda_template` syntax."""
        s = str(expr or "").strip()
        if not s:
            return False
        tmpl = str(getattr(self.backend, "lambda_template", "") or "").strip()
        if "{params}" in tmpl:
            prefix, rest = tmpl.split("{params}", 1)
            prefix_s = prefix.strip()
            if prefix_s and prefix_s != "(" and s.startswith(prefix_s):
                return True
            if "{body}" in rest:
                arrow = rest.split("{body}", 1)[0].strip().lstrip(")").strip()
                if arrow and arrow in s:
                    return True
        return False

    def classify_witness_failure(
        self,
        w_res: Any,
        *,
        is_synthetic_witness: bool = False,
    ) -> Tuple[bool, str]:
        """Classify a failed witness execution as `(inapplicable, diagnostic)` without language-specific names."""
        del is_synthetic_witness
        err_m = (
            str(w_res.get("error") or w_res.get("stderr") or "Public witness execution failed")
            if isinstance(w_res, dict)
            else "Public witness execution returned invalid payload"
        )
        is_extrinsic = isinstance(w_res, dict) and bool(w_res.get("extrinsic", False))
        is_confinement = isinstance(w_res, dict) and bool(w_res.get("confinement", False))
        if is_extrinsic or is_confinement:
            return True, "WITNESS_INAPPLICABLE"
        return False, err_m[:320]

    def validate_core_expression(
        self,
        expr: str,
        live_vars: Set[str],
        *,
        extra_pure_methods: Optional[Set[str]] = None,
    ) -> Tuple[bool, Tuple[str, ...], str, Optional[str]]:
        """Lexically validate a target-agnostic pure expression against `live_vars`."""
        expr_s = str(expr or "").strip()
        if not expr_s:
            return False, (), "any", "Empty core expression."
        if ";" in expr_s or "\n" in expr_s or "\r" in expr_s or "__" in expr_s:
            return False, (), "any", "Disallowed statement separator or construct in core expression."
        if self.spec is not None:
            for bad in (getattr(self.spec, "forbidden_constructs", None) or ()):
                if bad and bad in expr_s:
                    return False, (), "any", f"Disallowed construct '{bad}' in core expression."

        in_q: Optional[str] = None
        esc = False
        bal: List[str] = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        for idx, ch in enumerate(expr_s):
            if in_q is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
                continue
            if ch in ('"', "'"):
                in_q = ch
                continue
            if ch in pairs:
                bal.append(pairs[ch])
            elif ch in pairs.values():
                if not bal or bal.pop() != ch:
                    return False, (), "any", "Unbalanced delimiters in core expression."
            elif ch == "=":
                prev_ch = expr_s[idx - 1] if idx > 0 else ""
                next_ch = expr_s[idx + 1] if idx + 1 < len(expr_s) else ""
                if prev_ch not in ("=", "!", "<", ">") and next_ch not in ("=", ">"):
                    return False, (), "any", "Assignment operator is disallowed in pure core expression."
        if in_q is not None or bal:
            return False, (), "any", "Unterminated literal or delimiter in core expression."

        tokens: Set[str] = set()
        allowed_syms: Set[str] = set()
        for bl in self.bool_literals:
            allowed_syms.add(str(bl).strip().lower())
        if self.null_literal:
            allowed_syms.add(str(self.null_literal).strip().lower())
        log_ops = getattr(self.backend, "logical_operators", None) or set()
        if log_ops:
            allowed_syms.update(str(op).strip().lower() for op in log_ops if str(op).strip())
        elif self.spec is None:
            allowed_syms.update(("and", "or", "not"))
        if self.spec is not None:
            for b_field in ("permitted_builtins", "builtin_symbols"):
                allowed_syms.update(
                    str(b).strip().lower()
                    for b in (getattr(self.spec, b_field, ()) or ())
                    if str(b).strip()
                )
        allowed_methods: Set[str] = {
            str(m).strip().lower()
            for m in (getattr(self.backend, "core_value_methods", None) or ())
            if str(m).strip()
        }
        if extra_pure_methods:
            allowed_methods.update(str(m).strip().lower() for m in extra_pure_methods if str(m).strip())

        i = 0
        n_e = len(expr_s)
        in_str: Optional[str] = None
        esc_s = False
        while i < n_e:
            ch = expr_s[i]
            if in_str is not None:
                if esc_s:
                    esc_s = False
                elif ch == "\\":
                    esc_s = True
                elif ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch in ('"', "'"):
                in_str = ch
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n_e and (expr_s[j].isalnum() or expr_s[j] == "_"):
                    j += 1
                ident = expr_s[i:j]
                is_attr = i > 0 and expr_s[i - 1] == "."
                k = j
                while k < n_e and expr_s[k].isspace():
                    k += 1
                is_call = k < n_e and expr_s[k] == "("
                if is_attr:
                    if is_call and (ident.startswith("_") or ident.lower() not in allowed_methods):
                        return False, (), "any", f"Disallowed method call '.{ident}'"
                elif ident in live_vars:
                    tokens.add(ident)
                elif ident.lower() not in allowed_syms:
                    return False, (), "any", f"Unbound or disallowed symbol '{ident}' in core expression"
                i = j
                continue
            i += 1
        return True, tuple(sorted(tokens)), "any", None

    def enumerate_hole_candidates(
        self,
        *,
        primary_vars: Sequence[str],
        env_keys: Sequence[str],
        int_vars: Sequence[str],
        scalar_terms: Sequence[str],
        is_bool: bool,
    ) -> List[str]:
        """Generate universal typed-hole expression candidates agnostic of target language."""
        del env_keys, int_vars
        cands: List[str] = []
        if is_bool:
            for v in primary_vars:
                for st in scalar_terms[:4]:
                    if st != v:
                        cands.extend((f"{v} > {st}", f"{v} >= {st}", f"{v} < {st}", f"{v} == {st}", f"{v} != {st}"))
                for rhs in primary_vars:
                    if rhs != v:
                        cands.append(f"{v} == {rhs}")
        else:
            for v in primary_vars:
                cands.append(v)
            for v in primary_vars[:4]:
                cands.append(f"-{v}")
                for st in scalar_terms[:3]:
                    if st != v and not st.startswith("-"):
                        cands.extend((f"{v} + {st}", f"{v} - {st}", f"{v} * {st}"))
            for i_idx, v1 in enumerate(primary_vars[:3]):
                for v2 in primary_vars[i_idx + 1 : 4]:
                    cands.extend((f"{v1} + {v2}", f"{v1} - {v2}", f"{v1} * {v2}"))
        return cands

    def extract_code_block(self, raw_text: str) -> str:
        """Extract code cleanly from manifest-declared markdown fences or `<code>` tags."""
        text = strip_reasoning_spans(str(raw_text or "").strip())
        if not text:
            return ""
        low = text.lower()
        fences = [f"```{al}" for al in self.fence_aliases] + ["```"]
        for fence in fences:
            start = low.find(fence)
            if start == -1:
                continue
            after = text[start + len(fence) :]
            nl = after.find("\n")
            body_start = after[nl + 1 :] if nl != -1 else after
            end = body_start.find("```")
            cand = body_start[:end] if end != -1 else body_start
            cleaned = cand.strip("\r\n")
            if end == -1 and cleaned.strip():
                ok_full, _ = self.check_syntax(cleaned)
                if not ok_full:
                    cand_lines = cleaned.splitlines()
                    for k in range(len(cand_lines) - 1, 0, -1):
                        prefix = "\n".join(cand_lines[:k]).strip("\r\n")
                        if prefix.strip():
                            ok_pref, _ = self.check_syntax(prefix)
                            if ok_pref:
                                return prefix
            if cleaned.strip():
                return cleaned
        if "<code>" in low:
            pos = 0
            best_code = ""
            while True:
                s_i = low.find("<code>", pos)
                if s_i == -1:
                    break
                e_i = low.find("</code>", s_i + 6)
                chunk = text[s_i + 6 : e_i] if e_i != -1 else text[s_i + 6 :]
                chunk = chunk.strip("\r\n")
                if chunk.strip():
                    best_code = chunk
                if e_i == -1:
                    break
                pos = e_i + 7
            if best_code:
                return best_code
        return text

    def check_syntax(self, code: str) -> Tuple[bool, Optional[str]]:
        return self.backend.validate_syntax(code, allow_placeholders=False)

    def validate_security(
        self,
        code: str,
        *,
        allowed_modules: Optional[Set[str]] = None,
        allowed_capabilities: Optional[Set[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Target-language static security policy check. Default allows syntax-clean non-executable code."""
        if not str(code or "").strip():
            return False, "Empty code"
        return True, None

    def validate_witness_setup(self, setup_code: str) -> Tuple[bool, str]:
        """
        Validate that a synthesized witness setup snippet is syntactically sound and has
        no unresolved global symbol references before sandbox execution.
        """
        src = str(setup_code or "").strip()
        if not src:
            return True, ""
        ok, err = self.check_syntax(src)
        return (bool(ok), str(err or ""))

    def extract_script_setup_witness(
        self,
        prompt: str,
        target_var: Optional[str],
    ) -> Optional[Tuple[str, str]]:
        """Extract safe setup-only script witness blocks when no callable signature exists."""
        del prompt, target_var
        return None

    def synthesize_edge_witnesses(
        self,
        *,
        function_name: str,
        function_params: Sequence[str] = (),
        initial_env: Optional[Dict[str, Any]] = None,
        lattice: Any = None,
        max_witnesses: int = 3,
    ) -> List[Tuple[str, str]]:
        """Synthesize boundary/adversarial `(setup_code, post_assert)` witness pairs."""
        del function_name, function_params, initial_env, lattice, max_witnesses
        return []

    def validate_schema_artifact(
        self,
        content: str,
        schema_spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Validate a declarative or protocol artifact against an optional schema contract."""
        del schema_spec
        return self.check_syntax(content)

    def link_artifact_bundle(
        self,
        bundle: Any,
        lattice: Optional[Any] = None,
    ) -> Tuple[bool, List[str]]:
        """Verify syntax and cross-file export/import type compatibility across an `ArtifactBundle`."""
        errors: List[str] = []
        ok_if, if_errs = bundle.validate_cross_file_interfaces(lattice=lattice)
        if not ok_if:
            errors.extend(if_errs)
        for path, f_obj in sorted((getattr(bundle, "files", None) or {}).items()):
            ok_f, err_f = self.check_syntax(getattr(f_obj, "content", ""))
            if not ok_f and err_f:
                errors.append(f"{path}: {err_f}")
        return (len(errors) == 0), errors

    def verify_code_matches_derivation(
        self,
        code: str,
        derivation_steps: Sequence[Any],
        morphism_by_id: Dict[str, Any],
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Verify emitted `code` contains no uncertified imports/calls outside `derivation_steps`."""
        if not str(code or "").strip() or not derivation_steps:
            return False, "Empty code or derivation"
        return True, None

    def check_return_contract(
        self,
        code: str,
        *,
        function_name: str,
        expected_return_arity: Optional[int],
        expected_return_carriers: Sequence[str],
    ) -> Optional[str]:
        return None

    def format_dependency(self, dep: str) -> str:
        d = str(dep or "").strip()
        if not d:
            return ""
        imp_tpl = str(getattr(self.spec, "import_template", "") or "") if self.spec is not None else ""
        if imp_tpl and "{dep}" in imp_tpl:
            if not any(d.startswith(pref) for pref in (getattr(self.spec, "dependency_prefixes", ()) or ())):
                return imp_tpl.format(dep=d)
            return d
        return self.backend.format_dependency_statement(d)

    def format_literal(self, raw_val: Any, carrier: str = "", *, is_enum: bool = False) -> str:
        if raw_val is None:
            return self.null_literal
        t_lit, f_lit = self.bool_literals
        if isinstance(raw_val, bool):
            return t_lit if raw_val else f_lit
        if isinstance(raw_val, (int, float)):
            return str(raw_val)
        s = str(raw_val).strip()
        if is_enum or parse_carrier(carrier).head.lower() in ("str", "string"):
            if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
                return s
            escaped = s.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'
        return s

    def sample_literal_for_carrier(
        self,
        carrier: str,
        *,
        lattice: Any = None,
        depth: int = 0,
    ) -> Optional[str]:
        c_clean = str(carrier or "").strip()
        if not c_clean:
            return None
        lits = dict(getattr(self.spec, "sample_literals", None) or {}) if self.spec is not None else {}
        ct = parse_carrier(c_clean)
        head = ct.head.lower()
        if head in TOP_CARRIERS:
            return lits.get("top")
        if head in lits:
            return lits[head]
        if lattice is not None:
            for base_k, expr_v in lits.items():
                if base_k != "top" and lattice.is_subtype(c_clean, base_k):
                    return expr_v
        return None

    def build_witness_assertions(
        self,
        *,
        fn: str,
        call_args: Sequence[str],
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Optional[Sequence[str]] = None,
    ) -> List[str]:
        return []

    def extract_public_smoke_witness(
        self,
        prompt: str,
        function_name: Optional[str],
        function_params: Sequence[str],
        target_var: Optional[str],
        *,
        function_defaults: Optional[Dict[str, Any]] = None,
        is_function_body: bool = False,
    ) -> Optional[Tuple[str, str]]:
        return None

    def build_identity_system_prompt(self) -> str:
        """Neutral identity-shortcut prompt preserving exact signature/contract compliance."""
        lang_title = self.name.upper() if self.name else "Target"
        return (
            f"You are a precise {lang_title} coding assistant. Write clean, complete, directly runnable "
            f"{lang_title} code matching the exact function signature, inputs, and return contract requested. "
            f"Do not add trailing example/demo calls outside the requested function. "
            f"Raise exceptions ONLY for error conditions explicitly specified in the prompt; do not invent extra defensive raises. "
            f"Emit ONLY one {self.primary_fence} ... ``` block."
        )

    def has_executable_body(
        self,
        code: str,
        *,
        function_name: Optional[str] = None,
        target_var: Optional[str] = None,
        is_function_body: bool = False,
    ) -> bool:
        """Return False for empty or import-only/comment-only stubs."""
        del function_name, target_var, is_function_body
        return bool(str(code or "").strip())

    def build_elaboration_system_prompt(
        self,
        *,
        loaded_modules_str: str,
        goal_lines: Sequence[str],
        api_card: str,
        api_header: str,
        allow_external_open_world: bool = False,
    ) -> str:
        lang_title = self.name.upper() if self.name else "Target"
        if allow_external_open_world:
            return (
                f"Write clean, complete, executable {lang_title} code solving the user's request.\n"
                + ("\n".join(goal_lines) + "\n" if goal_lines else "")
                + (f"\n{api_header}{api_card}\n" if api_card else "")
                + "\nRules:\n"
                + f"1. Emit ONLY one {self.primary_fence} ... ``` block containing valid, complete executable {lang_title} code.\n"
                + "2. Do not overwrite pre-bound inputs or function parameters before reading them.\n"
                + "3. Keep imports clean and well-scoped at top level.\n"
                + "4. Raise exceptions ONLY for error conditions explicitly specified in the prompt; do not invent extra defensive raises."
            )
        return (
            f"Synthesize clean, verified {lang_title} code using STRATA's closed module universe.\n"
            f"Loaded modules: {loaded_modules_str}\n"
            + ("\n".join(goal_lines) + "\n" if goal_lines else "")
            + (f"\n{api_header}{api_card}\n" if api_card else "")
            + "\nRules:\n"
            + f"1. Emit ONLY one {self.primary_fence} ... ``` block containing valid, complete executable {lang_title} code.\n"
            + "2. Use ONLY loaded/core modules and valid signatures; never invent APIs or overwrite pre-bound inputs/params.\n"
            + "3. Keep dependencies clean and well-scoped at top level."
        )

    def is_repairable_boilerplate_security_violation(
        self,
        diagnostics: Sequence[str],
    ) -> Tuple[bool, str]:
        """Return (True, repair_guidance) only for strictly benign, repairable boilerplate imports."""
        return (False, "")

    def compile_spec_anchor_assertions(
        self,
        anchors: Any,
        *,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        sample_call_exprs: Sequence[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, str]]:
        """Compile language-agnostic `SpecAnchors` into deterministic caller `(setup, check)` assertions."""
        del anchors, function_name, function_params, sample_call_exprs, function_defaults
        return []

    def synthesize_interior_sample_call(
        self,
        *,
        function_name: str,
        function_params: Sequence[str] = (),
        initial_env: Optional[Dict[str, Any]] = None,
        prompt: str = "",
        spec_anchors: Any = None,
        function_defaults: Optional[Dict[str, Any]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Synthesize a valid non-degenerate interior `(setup, call_expr)` for spec anchors & determinism checks."""
        del function_name, function_params, initial_env, prompt, spec_anchors, function_defaults
        return None

    def build_signature_index(
        self,
        morphisms: Sequence[Any],
        loaded_modules: Sequence[str],
        *,
        module_aliases: Optional[Dict[str, Sequence[str]]] = None,
        carrier_prototypes: Optional[Dict[str, Any]] = None,
        core_stdlib_modules: Optional[Sequence[str]] = None,
        trait_instances: Optional[Sequence[Any]] = None,
    ) -> Any:
        raise NotImplementedError

    def elaborate_code(
        self,
        raw_text: str,
        *,
        universe_index: Any,
        coercion_graph: Any,
        lattice: Any,
        unit_algebra: Any = None,
        retriever: Any = None,
        hole_solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        initial_env: Optional[Dict[str, Any]] = None,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        function_defaults: Optional[Dict[str, Any]] = None,
        target_var: Optional[str] = None,
        expected_return_arity: Optional[int] = None,
        expected_return_carriers: Sequence[str] = (),
        is_function_body: bool = False,
        strip_pure_fixture_clobbers: bool = False,
        allow_external_open_world: bool = False,
        preserve_raw_if_unmodified: bool = False,
        function_body_locals: Sequence[str] = (),
    ) -> ElaborationOutcome:
        raise NotImplementedError

    def execute_confined(
        self,
        code: str,
        *,
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        timeout: float = 4.0,
        input_assets: Sequence[str] = (),
        egress_paths: Sequence[str] = (),
        runtime_setups: Sequence[Any] = (),
    ) -> Dict[str, Any]:
        if sandbox_exec_fn is not None:
            return sandbox_exec_fn(
                code,
                runtime_setups=list(runtime_setups),
                input_assets=list(input_assets),
                egress_paths=list(egress_paths),
            )
        ok, err = self.check_syntax(code)
        return {
            "success": ok,
            "error": err or ("" if ok else "Syntax/validation error"),
            "extrinsic": False,
        }

    def inspect_decoding_prefix(
        self,
        prefix_text: str,
        initial_env: Dict[str, Any],
        sig_index: Any,
        lattice: Any,
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, Tuple[str, ...], str]]:
        """
        Inspect an incremental generation prefix and return
        `(state_tag, allowed_symbols, partial_prefix)` when positioned at a statically
        constrained import or concrete typed-attribute site, else `None` (gradual typing).
        """
        del prefix_text, initial_env, sig_index, lattice, allowed_modules
        return None

    def is_intrinsic_runtime_error(self, err_msg: str) -> bool:
        """Return True if `err_msg` indicates an intrinsic code crash (fail-closed default)."""
        del err_msg
        return True

    def detect_requested_function_signature(self, prompt: str) -> Optional[Tuple[str, Tuple[str, ...]]]:
        """Detect an explicit target-language function signature requested in `prompt`, if any."""
        del prompt
        return None

    def synthesize_minimax_adversarial_witness(
        self,
        *,
        eval_violation_fn: Any,
        var_names: Sequence[str],
        linear_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
        coupled_constraints: Sequence[Any] = (),
        n_restarts: int = 6,
    ) -> Optional[Any]:
        """Optional minimax worst-case adversarial witness search over valid numeric domains."""
        del eval_violation_fn, var_names, linear_bounds, coupled_constraints, n_restarts
        return None

    def extract_doctest_io_samples(
        self,
        prompt: str,
        function_name: Optional[str],
        function_params: Sequence[str],
    ) -> List[Tuple[Dict[str, Any], Any]]:
        """Extract concrete `(input_env, expected_output)` pairs from explicit prompt doctests."""
        del prompt, function_name, function_params
        return []

    def compile_contract_assertions(
        self,
        contract: Any,
        *,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        result_var: str = "_strata_res",
        target_var: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Compile a `FormalContractSpec` into `(pre_snippet, post_snippet)` assertions."""
        del contract, function_name, function_params, result_var, target_var
        return "", ""

    def wrap_witness_with_contract(
        self,
        witness_spec: Optional[Tuple[str, str]],
        contract: Any,
        *,
        function_name: Optional[str] = None,
        function_params: Sequence[str] = (),
        target_var: Optional[str] = None,
        doctest_io_samples: Sequence[Tuple[Dict[str, Any], Any]] = (),
    ) -> Optional[Tuple[str, str]]:
        """Attach compiled contract frame/postcondition checks to a witness harness."""
        del contract, function_name, function_params, target_var, doctest_io_samples
        return witness_spec

    def compile_metamorphic_probe(
        self,
        oracle: Any,
        *,
        function_name: str,
        function_params: Sequence[str],
        seed_inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Compile a `BehavioralOracleSpec` into an isolated target-language probe script."""
        del oracle, function_name, function_params, seed_inputs
        return None

    def parse_metamorphic_probe_output(self, exec_result: Any) -> Optional[Any]:
        """Parse `__STRATA_ORACLE_JSON__:` marker output from a confined probe execution."""
        if not isinstance(exec_result, dict):
            return None
        raw_parts = [
            str(exec_result.get("stdout") or ""),
            str(exec_result.get("stderr") or ""),
            str(exec_result.get("error") or ""),
        ]
        blob = "\n".join(p for p in raw_parts if p)
        if not blob:
            return None
        try:
            try:
                from ..behavioral_oracle import parse_oracle_marker_text
            except (ImportError, ValueError):
                from behavioral_oracle import parse_oracle_marker_text
            return parse_oracle_marker_text(blob)
        except Exception:
            return None

    def introspect_symbols(
        self,
        targets: Sequence[Any] = (),
        *,
        context_code: str = "",
    ) -> List[Any]:
        """Introspect live target-language callables or source snippets into `IntrospectedSymbol`s."""
        del targets, context_code
        return []

    def run_contract_probe(
        self,
        symbol: Any,
        proposed: Any,
        *,
        lattice: Any = None,
        context_code: str = "",
        sandbox_exec_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        morphisms: Sequence[Any] = (),
    ) -> Any:
        """Run a bounded confined contract probe against an introspected symbol."""
        del symbol, proposed, lattice, context_code, sandbox_exec_fn, morphisms
        try:
            from ..micro_universe import ContractProbeResult
        except (ImportError, ValueError):
            from micro_universe import ContractProbeResult
        return ContractProbeResult(verified=False, raised_error="probe_unsupported")

    def extract_contract_hints(
        self,
        formal_contract: Any,
        *,
        property_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
        """Extract `(var_type_names, var_properties)` from a FormalContractSpec using target-language AST/parser."""
        del formal_contract, property_schema
        return {}, {}

    def extract_referenced_identifiers(self, expr: str) -> Set[str]:
        """Extract identifier names referenced outside string literals."""
        s = str(expr or "")
        if not s:
            return set()
        out: Set[str] = set()
        i = 0
        n = len(s)
        in_q: Optional[str] = None
        esc = False
        while i < n:
            ch = s[i]
            if in_q is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
                i += 1
                continue
            if ch in ('"', "'"):
                in_q = ch
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (s[j].isalnum() or s[j] == "_"):
                    j += 1
                if i == 0 or s[i - 1] != ".":
                    tok = s[i:j]
                    if tok.isidentifier():
                        out.add(tok)
                i = j
                continue
            i += 1
        return out

    def rename_identifiers(self, expr: str, mapping: Dict[str, str]) -> str:
        """Rewrite free identifier tokens outside string literals and member accesses."""
        s = str(expr or "")
        if not s or not mapping:
            return s
        out: List[str] = []
        i = 0
        n = len(s)
        in_q: Optional[str] = None
        esc = False
        while i < n:
            ch = s[i]
            if in_q is not None:
                out.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
                i += 1
                continue
            if ch in ('"', "'"):
                in_q = ch
                out.append(ch)
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (s[j].isalnum() or s[j] == "_"):
                    j += 1
                tok = s[i:j]
                is_attr = i > 0 and s[i - 1] == "."
                out.append(tok if is_attr else mapping.get(tok, tok))
                i = j
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    def build_property_edge_probes(
        self,
        *,
        function_name: str,
        function_params: Sequence[str] = (),
        param_carriers: Optional[Dict[str, str]] = None,
        is_pure: bool = True,
        max_tests: int = 3,
    ) -> List[Tuple[str, str]]:
        """Language-driver hook returning syntax-checked `(setup, assertion)` behavioral probes."""
        return []


ArtifactDriver = LanguageDriver

__all__ = ["ArtifactDriver", "ElaborationOutcome", "LanguageDriver", "strip_reasoning_spans"]
