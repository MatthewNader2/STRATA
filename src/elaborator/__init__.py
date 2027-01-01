"""
src/elaborator — Compatibility shim re-exporting Python elaborator helpers
from their canonical location under `src/drivers/python/`.
"""
try:
    from ..drivers.python.clobber_check import check_input_var_clobber
    from ..drivers.python.unicode_sanitize import (
        extract_python_code_block,
        has_real_ast_stmt,
        sanitize_python_unicode_punctuation,
        strip_reasoning_blocks,
    )
except (ImportError, ValueError):
    from drivers.python.clobber_check import check_input_var_clobber
    from drivers.python.unicode_sanitize import (
        extract_python_code_block,
        has_real_ast_stmt,
        sanitize_python_unicode_punctuation,
        strip_reasoning_blocks,
    )

__all__ = [
    "check_input_var_clobber",
    "extract_python_code_block",
    "has_real_ast_stmt",
    "sanitize_python_unicode_punctuation",
    "strip_reasoning_blocks",
]
