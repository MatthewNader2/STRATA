"""
src/drivers/external_driver.py — Manifest-Driven LanguageDriver for Any Target Language.

Enables Tier-1 SMC lowering, syntax checking, and diagnostic-driven Tier-2 compiler/LSP
type-checking CEGIS (`COMPILER_VERIFIED`) for arbitrary compiled or markup languages
(Rust, C/C++, TypeScript, Dart, Wasm, Go, HTML, etc.) purely from the loaded core
manifest's `LanguageSpec` — zero edits to `src/` required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from ..config import settings
    from ..schema import get_attr
    from ..token_budget import fit_text_to_token_budget
    from .base import ElaborationOutcome, LanguageDriver
except (ImportError, ValueError):
    from config import settings
    from schema import get_attr
    from token_budget import fit_text_to_token_budget
    from drivers.base import ElaborationOutcome, LanguageDriver


DEFAULT_ALLOWED_SYNTAX_CHECKERS: Tuple[str, ...] = tuple(sorted({
    "rustc", "gcc", "g++", "clang", "clang++",
    "node", "tsc", "deno", "go", "gofmt",
    "dart", "javac", "tidy", "xmllint", "yamllint",
    "jq", "python3",
    "wat2wasm", "wasm-validate", "wasm-tools",
    "swiftc", "kotlinc", "zig", "dotnet",
    "mypy", "pyright",
}))
_SAFE_EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,12}$")
_TEXT_DIAG_COLON_RE = re.compile(
    r"^(?P<file>[^:\n]+):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<level>fatal error|error|warning|note)\s*(?:\[(?P<code>[^\]]+)\])?:\s*(?P<msg>.+)$",
    re.IGNORECASE,
)
_TEXT_DIAG_PAREN_RE = re.compile(
    r"^(?P<file>[^(\n]+)\((?P<line>\d+),(?P<col>\d+)\):\s*(?P<level>error|warning)\s*(?P<code>[A-Za-z0-9_-]+)?:\s*(?P<msg>.+)$",
    re.IGNORECASE,
)
_RUST_SYNTAX_CODES: Set[str] = {"E0001", "E0583", "E0601", "E0760", "E0761", "E0762", "E0763", "E0764", "E0765", "E0766"}
_RUST_TYPE_CODES: Set[str] = {
    "E0271", "E0277", "E0282", "E0283", "E0284", "E0308", "E0369", "E0382",
    "E0384", "E0412", "E0425", "E0432", "E0433", "E0495", "E0499", "E0502",
    "E0505", "E0506", "E0507", "E0596", "E0597", "E0599", "E0600", "E0605",
    "E0606", "E0609", "E0614", "E0615", "E0616", "E0618", "E0621", "E0631",
}
_STRUCTURAL_DELIM_RE = re.compile(r"expected\s+['\"`][^'\"`]{1,4}['\"`]", re.IGNORECASE)


@dataclass(frozen=True)
class CompilerDiagnostic:
    """Structured diagnostic normalized from JSON (rustc/LSP) or text compiler output."""

    level: str
    code: Optional[str]
    message: str
    line: Optional[int]
    column: Optional[int]
    rendered: str

    def format_short(self) -> str:
        loc = ""
        if self.line is not None:
            loc = f"L{self.line}:{self.column}" if self.column is not None else f"L{self.line}"
        code_part = f"[{self.code}]" if self.code else ""
        prefix = " ".join(p for p in (loc, code_part) if p)
        if prefix:
            return f"{prefix} {self.message}".strip()
        return self.message.strip()


def _normalize_lsp_severity(raw_sev: Any) -> str:
    if isinstance(raw_sev, int):
        return {1: "error", 2: "warning", 3: "note", 4: "hint"}.get(raw_sev, "note")
    s = str(raw_sev or "").strip().lower()
    if s in ("fatal", "fatal error", "error"):
        return "error"
    if s in ("warn", "warning"):
        return "warning"
    return s or "note"


def _parse_json_diagnostic_line(line: str) -> Optional[CompilerDiagnostic]:
    s = line.strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None

    # Handle rustc-style JSON & generic LSP/SARIF-style JSON.
    raw_msg = obj.get("message")
    if isinstance(raw_msg, dict):
        msg_text = str(raw_msg.get("text") or "").strip()
    else:
        msg_text = str(raw_msg or "").strip()
    if not msg_text:
        return None
    level = _normalize_lsp_severity(obj.get("level") or obj.get("severity"))

    code_val: Optional[str] = None
    raw_code = obj.get("code")
    if isinstance(raw_code, dict):
        c_str = str(raw_code.get("code") or "").strip()
        code_val = c_str or None
    elif raw_code is not None and str(raw_code).strip():
        code_val = str(raw_code).strip()

    line_no: Optional[int] = None
    col_no: Optional[int] = None
    spans = obj.get("spans")
    if isinstance(spans, list) and spans:
        chosen = next(
            (sp for sp in spans if isinstance(sp, dict) and sp.get("is_primary")),
            spans[0] if isinstance(spans[0], dict) else None,
        )
        if isinstance(chosen, dict):
            if chosen.get("line_start") is not None:
                try:
                    line_no = int(chosen["line_start"])
                except (TypeError, ValueError):
                    pass
            if chosen.get("column_start") is not None:
                try:
                    col_no = int(chosen["column_start"])
                except (TypeError, ValueError):
                    pass
    if line_no is None and isinstance(obj.get("range"), dict):
        start = obj["range"].get("start")
        if isinstance(start, dict):
            if start.get("line") is not None:
                try:
                    line_no = int(start["line"]) + 1
                except (TypeError, ValueError):
                    pass
            if start.get("character") is not None:
                try:
                    col_no = int(start["character"]) + 1
                except (TypeError, ValueError):
                    pass

    rendered = str(obj.get("rendered") or msg_text).strip()
    return CompilerDiagnostic(
        level=level,
        code=code_val,
        message=msg_text,
        line=line_no,
        column=col_no,
        rendered=rendered,
    )


def parse_compiler_diagnostics(
    stdout: str,
    stderr: str,
    *,
    fmt: str = "text",
) -> List[CompilerDiagnostic]:
    """Parse structured JSON (rustc/LSP) or text compiler diagnostics from subprocess output."""
    eff_fmt = str(fmt or "text").strip().lower()
    raw_lines = (str(stderr or "") + "\n" + str(stdout or "")).splitlines()

    parsed_json: List[CompilerDiagnostic] = []
    if eff_fmt == "json" or any(ln.lstrip().startswith("{") for ln in raw_lines):
        for ln in raw_lines:
            d = _parse_json_diagnostic_line(ln)
            if d is not None:
                parsed_json.append(d)
    if parsed_json:
        concrete_errs = [
            d
            for d in parsed_json
            if d.level == "error" and (d.code is not None or d.line is not None)
        ]
        if concrete_errs:
            return concrete_errs
        errs = [d for d in parsed_json if d.level == "error"]
        if errs:
            return errs
        non_summary = [d for d in parsed_json if (d.code is not None or d.line is not None)]
        return non_summary or parsed_json

    text_diags: List[CompilerDiagnostic] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        m = _TEXT_DIAG_COLON_RE.match(s) or _TEXT_DIAG_PAREN_RE.match(s)
        if m:
            gd = m.groupdict()
            lvl = _normalize_lsp_severity(gd.get("level"))
            ln_v = int(gd["line"]) if gd.get("line") else None
            col_v = int(gd["col"]) if gd.get("col") else None
            code_v = str(gd["code"]).strip() if gd.get("code") else None
            msg_v = str(gd["msg"] or "").strip()
            text_diags.append(
                CompilerDiagnostic(
                    level=lvl,
                    code=code_v,
                    message=msg_v,
                    line=ln_v,
                    column=col_v,
                    rendered=s,
                )
            )
    if text_diags:
        errs = [d for d in text_diags if d.level == "error"]
        return errs or text_diags

    fallback = fit_text_to_token_budget(" ".join(ln.strip() for ln in raw_lines if ln.strip()), 128)
    if not fallback:
        return []
    return [
        CompilerDiagnostic(
            level="error",
            code=None,
            message=fallback,
            line=None,
            column=None,
            rendered=fallback,
        )
    ]


def classify_compiler_refusal_kind(
    diags: Sequence[CompilerDiagnostic],
    *,
    spec: Optional[Any] = None,
) -> str:
    """Classify structured compiler diagnostics via manifest-declared code taxonomy first."""
    syn_codes = {str(c).strip().upper() for c in (getattr(spec, "syntax_error_codes", None) or ())}
    typ_codes = {str(c).strip().upper() for c in (getattr(spec, "type_error_codes", None) or ())}
    syn_prefs = tuple(str(p).strip().upper() for p in (getattr(spec, "syntax_code_prefixes", None) or ()) if str(p).strip())
    typ_prefs = tuple(str(p).strip().upper() for p in (getattr(spec, "type_code_prefixes", None) or ()) if str(p).strip())
    has_spec_codes = bool(syn_codes or typ_codes or syn_prefs or typ_prefs)

    for d in diags:
        code = str(d.code or "").strip().upper()
        if not code:
            continue
        if code in syn_codes or (syn_prefs and code.startswith(syn_prefs)):
            return "SYNTAX_ERROR"
        if code in typ_codes or (typ_prefs and code.startswith(typ_prefs)):
            return "TYPE_MISMATCH"
        if not has_spec_codes:
            if code in _RUST_SYNTAX_CODES or (code.startswith("TS1") and len(code) == 6):
                return "SYNTAX_ERROR"
            if code in _RUST_TYPE_CODES or (code.startswith(("TS2", "TS7")) and len(code) == 6):
                return "TYPE_MISMATCH"
            if code.startswith("CS1") or code.startswith("PY_SYN"):
                return "SYNTAX_ERROR"
            if code.startswith("CS0") or code.startswith("PY_TYP"):
                return "TYPE_MISMATCH"
    blob = " ".join(d.message for d in diags).lower()
    if _STRUCTURAL_DELIM_RE.search(blob):
        return "SYNTAX_ERROR"
    return "COMPILER_ERROR"


@dataclass
class GenericSignatureIndex:
    """Language-agnostic API signature formatter built strictly from loaded manifests."""

    morphisms: List[Any] = field(default_factory=list)
    known_symbols: Set[str] = field(default_factory=set)
    loaded_modules: Set[str] = field(default_factory=set)

    @classmethod
    def build(
        cls,
        morphisms: Sequence[Any],
        loaded_modules: Sequence[str],
    ) -> "GenericSignatureIndex":
        known: Set[str] = set()
        mlist: List[Any] = []
        for m in morphisms:
            mlist.append(m)
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            if mid:
                known.add(mid.lower())
            tpl = str(get_attr(m, "code_template", "") or "").strip()
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", tpl):
                known.add(tok)
        return cls(
            morphisms=mlist,
            known_symbols=known,
            loaded_modules={str(x).strip().lower() for x in loaded_modules if str(x).strip()},
        )

    def format_api_card(self, morphisms: Sequence[Any], *, max_doc_tokens: Optional[int] = None) -> str:
        lines: List[str] = []
        for m in morphisms:
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            raw_doc = str(get_attr(m, "docstring", "") or "").strip()
            doc = fit_text_to_token_budget(raw_doc, max_doc_tokens) if (max_doc_tokens is not None and raw_doc) else raw_doc
            tpl = str(get_attr(m, "code_template", "") or "").strip()
            if mid and tpl:
                lines.append(f"- {mid}: `{tpl}` — {doc}")
        return "\n".join(lines)


class ExternalCommandDriver(LanguageDriver):
    """Manifest-driven driver executing syntax/type checks without language hardcodes in `src/`."""

    def _run_allowlisted_cmd(
        self,
        cmd_tpl: Sequence[str],
        src_text: str,
        *,
        timeout: float = 10.0,
    ) -> Tuple[Optional[int], str, str, Optional[str]]:
        """
        Execute an allowlisted external compiler/checker command inside a temp directory.
        Returns `(returncode, stdout, stderr, error_msg)`:
          - `(None, "", "", None)` when the bare binary is not installed on PATH.
          - `(-1, "", "", reason)` when allowlist validation or subprocess setup rejects it.
          - `(rc, stdout, stderr, None)` on completed execution.
        """
        if not cmd_tpl:
            return None, "", "", None
        exe = str(cmd_tpl[0] or "").strip()
        if not exe or "/" in exe or "\\" in exe or os.sep in exe:
            return -1, "", "", f"External checker '{exe}' must be a bare allowlisted binary name."
        configured_allow = list(getattr(settings, "allowed_external_syntax_checkers", None) or ())
        allowed_bins = (
            tuple(str(x).strip() for x in configured_allow if str(x).strip())
            if configured_allow
            else DEFAULT_ALLOWED_SYNTAX_CHECKERS
        )
        if exe not in allowed_bins:
            return -1, "", "", f"External checker '{exe}' is not in the allowed binary allowlist."
        resolved_exe = shutil.which(exe)
        if resolved_exe is None:
            return None, "", "", None

        raw_ext = str(getattr(self.spec, "file_extension", "") or ".txt").strip() if self.spec is not None else ".txt"
        ext = raw_ext if _SAFE_EXT_RE.fullmatch(raw_ext) else ".txt"
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                src_file = os.path.join(tmpd, f"candidate{ext}")
                out_file = os.path.join(tmpd, "candidate.out")
                with open(src_file, "w", encoding="utf-8") as fh:
                    fh.write(src_text + "\n")
                for tok in cmd_tpl[1:]:
                    tok_s = str(tok).strip()
                    if tok_s in ("-c", "-e", "--eval", "--command", "-m"):
                        return -1, "", "", f"Forbidden interpreter execution flag '{tok_s}' in external checker command."
                cmd = [resolved_exe] + [
                    str(tok).replace("{src}", src_file).replace("{out}", out_file)
                    for tok in cmd_tpl[1:]
                ]
                def _ext_preexec() -> None:
                    try:
                        import resource as _res
                        mem_b = 2048 * 1024 * 1024
                        if hasattr(_res, "RLIMIT_AS"):
                            _, h_as = _res.getrlimit(_res.RLIMIT_AS)
                            _res.setrlimit(_res.RLIMIT_AS, (mem_b if h_as == _res.RLIM_INFINITY else min(mem_b, h_as),) * 2)
                        if hasattr(_res, "RLIMIT_CPU"):
                            cpu_s = max(2, int(timeout))
                            _, h_cpu = _res.getrlimit(_res.RLIMIT_CPU)
                            _res.setrlimit(_res.RLIMIT_CPU, (cpu_s if h_cpu == _res.RLIM_INFINITY else min(cpu_s, h_cpu),) * 2)
                        if hasattr(_res, "RLIMIT_FSIZE"):
                            fs_b = 64 * 1024 * 1024
                            _, h_fs = _res.getrlimit(_res.RLIMIT_FSIZE)
                            _res.setrlimit(_res.RLIMIT_FSIZE, (fs_b if h_fs == _res.RLIM_INFINITY else min(fs_b, h_fs),) * 2)
                    except (ImportError, OSError, ValueError):
                        pass
                clean_env: Dict[str, str] = {
                    "PATH": os.environ.get("PATH", ""),
                    "LANG": "C.UTF-8",
                    "TMPDIR": tmpd,
                }
                for env_k in ("RUSTUP_HOME", "CARGO_HOME"):
                    val = os.environ.get(env_k)
                    if val:
                        clean_env[env_k] = val
                proc = subprocess.run(
                    cmd,
                    cwd=tmpd,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout),
                    check=False,
                    env=clean_env,
                    preexec_fn=_ext_preexec if os.name == "posix" else None,
                )
                return proc.returncode, proc.stdout or "", proc.stderr or "", None
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            return -1, "", "", f"External checker execution error: {exc}"

    def check_syntax(self, code: str) -> Tuple[bool, Optional[str]]:
        src_text = str(code or "").strip()
        if not src_text:
            return False, "Empty generated code"
        cmd_tpl = list(getattr(self.spec, "syntax_check_cmd", None) or ()) if self.spec is not None else []
        if cmd_tpl:
            rc, stdout, stderr, err_msg = self._run_allowlisted_cmd(cmd_tpl, src_text, timeout=10.0)
            if rc is not None:
                if rc == 0:
                    return True, None
                if rc == -1 and err_msg:
                    return False, err_msg
                msg = (stderr or stdout or f"{cmd_tpl[0]} exited with {rc}").strip()
                return False, msg[:400]
        return self.backend.validate_syntax(src_text, allow_placeholders=False)

    def type_check(self, code: str) -> Tuple[bool, List[CompilerDiagnostic], bool]:
        """
        Execute the manifest-declared `type_check_cmd` and return `(ok, diagnostics, ran_compiler)`.
        Distinguishes missing binary (`ran_compiler=False`) from allowlist rejections and compiler failures.
        """
        src_text = str(code or "").strip()
        if not src_text:
            return False, [CompilerDiagnostic("error", None, "Empty generated code", None, None, "Empty generated code")], True
        cmd_tpl = list(getattr(self.spec, "type_check_cmd", None) or ()) if self.spec is not None else []
        if not cmd_tpl:
            return False, [], False
        rc, stdout, stderr, err_msg = self._run_allowlisted_cmd(cmd_tpl, src_text, timeout=15.0)
        if rc is None:
            return False, [], False
        if rc == -1 and err_msg:
            return (
                False,
                [CompilerDiagnostic("error", "ALLOWLIST", err_msg, None, None, err_msg)],
                True,
            )
        if rc == 0:
            return True, [], True
        diag_fmt = str(getattr(self.spec, "diagnostic_format", "text") or "text").strip().lower()
        diags = parse_compiler_diagnostics(stdout, stderr, fmt=diag_fmt)
        return False, diags, True

    def build_signature_index(
        self,
        morphisms: Sequence[Any],
        loaded_modules: Sequence[str],
        *,
        module_aliases: Optional[Dict[str, Sequence[str]]] = None,
        carrier_prototypes: Optional[Dict[str, Any]] = None,
        core_stdlib_modules: Optional[Sequence[str]] = None,
        trait_instances: Optional[Sequence[Any]] = None,
    ) -> GenericSignatureIndex:
        del trait_instances
        del module_aliases, carrier_prototypes, core_stdlib_modules
        return GenericSignatureIndex.build(morphisms, loaded_modules)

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
        del (
            universe_index,
            coercion_graph,
            lattice,
            unit_algebra,
            retriever,
            hole_solver_fn,
            initial_env,
            function_name,
            function_params,
            function_defaults,
            target_var,
            expected_return_arity,
            expected_return_carriers,
            is_function_body,
            strip_pure_fixture_clobbers,
            allow_external_open_world,
            preserve_raw_if_unmodified,
            function_body_locals,
        )
        code = self.extract_code_block(raw_text)
        if not code.strip():
            return ElaborationOutcome(
                ok=False,
                code="",
                refusal_kind="SYNTAX_ERROR",
                diagnostics=["No code block could be extracted from model output."],
            )
        if self.spec is not None:
            for bad in (getattr(self.spec, "forbidden_constructs", None) or ()):
                if bad and bad in code:
                    return ElaborationOutcome(
                        ok=False,
                        code="",
                        refusal_kind="SECURITY_VIOLATION",
                        diagnostics=[f"Forbidden construct '{bad}' found in generated code."],
                    )
            for bad_id in (getattr(self.spec, "forbidden_identifiers", None) or ()):
                if bad_id and re.search(rf"\b{re.escape(bad_id)}\b", code):
                    return ElaborationOutcome(
                        ok=False,
                        code="",
                        refusal_kind="SECURITY_VIOLATION",
                        diagnostics=[f"Forbidden identifier '{bad_id}' found in generated code."],
                    )
        if self.spec is not None and getattr(self.spec, "type_check_cmd", None):
            ok_tc, diags, ran_tc = self.type_check(code)
            if ran_tc:
                if ok_tc:
                    return ElaborationOutcome(ok=True, code=code, certificate_tier="COMPILER_VERIFIED")
                return ElaborationOutcome(
                    ok=False,
                    code="",
                    refusal_kind=classify_compiler_refusal_kind(diags, spec=self.spec),
                    diagnostics=[d.format_short() for d in diags[:6]] or ["External compiler type-check failed."],
                )
        ok_syn, syn_err = self.check_syntax(code)
        if not ok_syn:
            return ElaborationOutcome(
                ok=False,
                code="",
                refusal_kind="SYNTAX_ERROR",
                diagnostics=[syn_err or "Target language syntax validation failed."],
            )
        return ElaborationOutcome(ok=True, code=code, certificate_tier="SYNTAX_ONLY")


__all__ = [
    "CompilerDiagnostic",
    "DEFAULT_ALLOWED_SYNTAX_CHECKERS",
    "ExternalCommandDriver",
    "GenericSignatureIndex",
    "classify_compiler_refusal_kind",
    "parse_compiler_diagnostics",
]
