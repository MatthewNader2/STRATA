"""
src/elaborator/clobber_check.py — Single-source input-variable clobber detector.

Allows derived cross-variable rebinding (e.g. `NA = np.asarray(A, dtype=float)`) while
strictly rejecting pure example-fixture re-initializations of pre-bound inputs.
"""
from __future__ import annotations

import ast
from typing import Callable, Iterable, List, Optional, Set


def check_input_var_clobber(
    target_names: Iterable[str],
    rhs_node: ast.AST,
    *,
    protected_inputs: Set[str],
    shadowed_set: Set[str],
    read_inputs: Set[str],
    in_place_target: Optional[str],
    all_protected_for_clobber: Set[str],
    collect_load_names: Callable[[ast.AST], Set[str]],
    is_pure_fixture_rhs: Callable[[ast.AST, Set[str]], bool],
) -> List[str]:
    """Return all target variable names that improperly clobber pre-bound inputs."""
    rhs_loads = collect_load_names(rhs_node)
    clobbered: List[str] = []
    for t_nm in target_names:
        is_prot_clob = (
            t_nm in protected_inputs
            and t_nm not in shadowed_set
            and t_nm not in read_inputs
            and t_nm not in rhs_loads
            and not (rhs_loads & all_protected_for_clobber)
        )
        is_inplace_clob = (
            t_nm == in_place_target
            and t_nm not in shadowed_set
            and t_nm not in read_inputs
            and not (rhs_loads & all_protected_for_clobber)
            and is_pure_fixture_rhs(rhs_node, all_protected_for_clobber)
        )
        if is_prot_clob or is_inplace_clob:
            clobbered.append(t_nm)
    return clobbered


__all__ = ["check_input_var_clobber"]
