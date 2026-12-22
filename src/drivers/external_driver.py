"""
src/drivers/external_driver.py — Manifest-Driven LanguageDriver for Any Target Language.

Enables both Tier-1 SMC lowering and Tier-2 boundary syntax/static verification for
arbitrary compiled or markup languages (Rust, HTML, C++, TypeScript, Dart, etc.) purely
from the loaded core manifest's `LanguageSpec` — zero edits to `src/` required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from ..schema import get_attr
    from .base import ElaborationOutcome, LanguageDriver
except (ImportError, ValueError):
    from schema import get_attr
    from drivers.base import ElaborationOutcome, LanguageDriver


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

    def format_api_card(self, morphisms: Sequence[Any]) -> str:
        lines: List[str] = []
        for m in morphisms:
            mid = str(get_attr(m, "morphism_id", "") or "").strip()
            doc = str(get_attr(m, "docstring", "") or "").strip()
            tpl = str(get_attr(m, "code_template", "") or "").strip()
            if mid and tpl:
                lines.append(f"- {mid}: `{tpl}` — {doc[:120]}")
        return "\n".join(lines)


class ExternalCommandDriver(LanguageDriver):
    """Manifest-driven driver executing syntax/boundary checks without language hardcodes in `src/`."""

    def check_syntax(self, code: str) -> Tuple[bool, Optional[str]]:
        src_text = str(code or "").strip()
        if not src_text:
            return False, "Empty generated code"
        cmd_tpl = list(getattr(self.spec, "syntax_check_cmd", None) or ()) if self.spec is not None else []
        if cmd_tpl:
            exe = str(cmd_tpl[0] or "").strip()
            if exe and shutil.which(exe) is not None:
                ext = str(getattr(self.spec, "file_extension", "") or ".txt")
                try:
                    with tempfile.TemporaryDirectory() as tmpd:
                        src_file = os.path.join(tmpd, f"candidate{ext}")
                        out_file = os.path.join(tmpd, "candidate.out")
                        with open(src_file, "w", encoding="utf-8") as fh:
                            fh.write(src_text + "\n")
                        cmd = [
                            tok.replace("{src}", src_file).replace("{out}", out_file)
                            for tok in cmd_tpl
                        ]
                        proc = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=6.0,
                            check=False,
                        )
                        if proc.returncode == 0:
                            return True, None
                        err_msg = (proc.stderr or proc.stdout or f"{exe} exited with {proc.returncode}").strip()
                        return False, err_msg[:400]
                except Exception as exc:
                    return False, f"External syntax check error: {exc}"
        return self.backend.validate_syntax(src_text, allow_placeholders=False)

    def build_signature_index(
        self,
        morphisms: Sequence[Any],
        loaded_modules: Sequence[str],
        *,
        module_aliases: Optional[Dict[str, Sequence[str]]] = None,
        carrier_prototypes: Optional[Dict[str, Any]] = None,
        core_stdlib_modules: Optional[Sequence[str]] = None,
    ) -> GenericSignatureIndex:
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
        ok_syn, syn_err = self.check_syntax(code)
        if not ok_syn:
            return ElaborationOutcome(
                ok=False,
                code="",
                refusal_kind="SYNTAX_ERROR",
                diagnostics=[syn_err or "Target language syntax validation failed."],
            )
        return ElaborationOutcome(ok=True, code=code)


__all__ = ["ExternalCommandDriver", "GenericSignatureIndex"]
