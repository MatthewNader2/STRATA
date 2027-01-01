"""Frontends converting user specifications into ProgramTerm."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

from .formal_parser import FormalParseResult, parse_formal_term
from .neural_frontend import (
    FrontendCompileResult,
    IntentDecomposer,
    SchemaBindResult,
    SchemaGroundedBinder,
    bind_program_to_schemas,
    compile_hierarchical_program_term,
    compile_neural_program_term,
    parse_slm_json_to_program_term,
)


def compile_prompt_to_term(
    prompt: str,
    *,
    has_llm: bool,
    generate_fn: Optional[Callable[[str, Dict[str, Any], str], str]] = None,
    loaded_modules: Iterable[str] = (),
    candidate_signatures: Iterable[str] = (),
    initial_context: Optional[Dict[str, str]] = None,
    function_name: Optional[str] = None,
    function_params: Iterable[str] = (),
    function_defaults: Optional[Dict[str, Any]] = None,
    target_var: Optional[str] = None,
    return_vars: Iterable[str] = (),
    repair_feedback: Optional[str] = None,
    dynamic_few_shot: Optional[List[Dict[str, str]]] = None,
) -> FrontendCompileResult:
    """
    Single frontend entrypoint routing non-LLM profiles strictly through
    the formal parser and neural profiles through structured ProgramTerm compilation.
    """
    if not has_llm:
        f_res = parse_formal_term(
            prompt,
            initial_context=initial_context,
            function_name=function_name,
            function_params=function_params,
            function_defaults=function_defaults,
        )
        return FrontendCompileResult(ok=f_res.ok, term=f_res.term, error=f_res.error, warnings=[])
    if generate_fn is None:
        return FrontendCompileResult(
            ok=False,
            term=None,
            error="LLM generate_fn is required when has_llm=True.",
        )
    return compile_neural_program_term(
        prompt,
        generate_fn,
        loaded_modules=loaded_modules,
        candidate_signatures=candidate_signatures,
        initial_context=initial_context,
        function_name=function_name,
        function_params=function_params,
        function_defaults=function_defaults,
        target_var=target_var,
        return_vars=return_vars,
        repair_feedback=repair_feedback,
        dynamic_few_shot=dynamic_few_shot,
    )


__all__ = [
    "FormalParseResult",
    "parse_formal_term",
    "FrontendCompileResult",
    "SchemaBindResult",
    "IntentDecomposer",
    "SchemaGroundedBinder",
    "bind_program_to_schemas",
    "compile_hierarchical_program_term",
    "compile_neural_program_term",
    "parse_slm_json_to_program_term",
    "compile_prompt_to_term",
]
