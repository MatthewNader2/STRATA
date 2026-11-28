"""Frontends converting user specifications into ProgramTerm."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional

from .formal_parser import FormalParseResult, parse_formal_term
from .neural_frontend import (
    FrontendCompileResult,
    IntentDecomposer,
    SchemaBindResult,
    SchemaGroundedBinder,
    bind_program_to_schemas,
    compile_neural_program_term,
    parse_slm_json_to_program_term,
)


def compile_prompt_to_term(
    prompt: str,
    *,
    has_llm: bool,
    generate_fn: Optional[Callable[[str, Dict[str, Any], str], str]] = None,
    loaded_modules: Iterable[str] = (),
) -> FrontendCompileResult:
    """
    Single frontend entrypoint routing non-LLM profiles strictly through
    the formal parser and neural profiles through structured ProgramTerm compilation.
    """
    if not has_llm:
        f_res = parse_formal_term(prompt)
        return FrontendCompileResult(ok=f_res.ok, term=f_res.term, error=f_res.error, warnings=[])
    if generate_fn is None:
        return FrontendCompileResult(
            ok=False,
            term=None,
            error="LLM generate_fn is required when has_llm=True.",
        )
    return compile_neural_program_term(prompt, generate_fn, loaded_modules=loaded_modules)


__all__ = [
    "FormalParseResult",
    "parse_formal_term",
    "FrontendCompileResult",
    "SchemaBindResult",
    "IntentDecomposer",
    "SchemaGroundedBinder",
    "bind_program_to_schemas",
    "compile_neural_program_term",
    "parse_slm_json_to_program_term",
    "compile_prompt_to_term",
]
