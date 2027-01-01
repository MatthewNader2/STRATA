"""
tests/test_track1_mdl_and_budget.py — Micro-tests for Track 1 Phase 1.2:
Exact Lexicographic Tuple Hungarian Assignment, Pure Shannon-MDL Unit Weights,
and Dynamic Context-Window Token Budget Allocation.
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from categorical_planner import CategoricalPlanner, _hungarian_min_assignment_lex
from coercion_graph import CarrierLattice, CoercionSubcategory
from config import settings
from dynamic_budget import compute_decomposition_depth
from token_budget import (
    allocate_context_budget,
    estimate_tokens,
    fit_items_to_token_budget,
    fit_text_to_token_budget,
    resolve_context_window,
    resolve_reranker_max_length,
)


def _tuple_add(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b))


def test_hungarian_lex_matches_bruteforce_optimum() -> None:
    rng = random.Random(42)
    for _ in range(15):
        n_rows, n_cols = 4, 5
        mat: List[List[Tuple[int, int, int, int, int, int, int]]] = []
        for r in range(n_rows):
            row: List[Tuple[int, int, int, int, int, int, int]] = []
            for c in range(n_cols):
                row.append(
                    (
                        0,
                        rng.randint(0, 1),
                        rng.randint(0, 5_000_000),
                        rng.randint(0, 100),
                        rng.randint(0, 1),
                        rng.randint(0, 1),
                        c,
                    )
                )
            mat.append(row)

        assign = _hungarian_min_assignment_lex(mat)
        assert len(assign) == n_rows
        assert len(set(assign)) == n_rows

        got_sum = (0, 0, 0, 0, 0, 0, 0)
        for r, c in enumerate(assign):
            got_sum = _tuple_add(got_sum, mat[r][c])

        best_sum = None
        for perm in itertools.permutations(range(n_cols), n_rows):
            cand_sum = (0, 0, 0, 0, 0, 0, 0)
            for r, c in enumerate(perm):
                cand_sum = _tuple_add(cand_sum, mat[r][c])
            if best_sum is None or cand_sum < best_sum:
                best_sum = cand_sum
        assert got_sum == best_sum


def test_hungarian_lex_no_radix_collision_extreme_lattice_depth() -> None:
    for depth in (500, 50_000):
        # Row 0 prefers col 0 (cost=1_000_000, lat=depth) over col 1 (t2=1, lat=0)
        # Row 1 prefers col 1 (t2=0, cost=0, lat=0) over col 0 (t2=0, cost=2_000_000, lat=0)
        # Even at depth=50_000, zero radix bleed into cost_micro_nats or t2_pen!
        mat = [
            [
                (0, 0, 1_000_000, depth, 1, 1, 0),
                (0, 1, 0, 0, 0, 0, 1),
                (0, 0, 1_000_000, depth - 1, 1, 1, 2),
            ],
            [
                (0, 0, 2_000_000, 0, 0, 0, 0),
                (0, 0, 0, depth, 0, 0, 1),
                (0, 0, 0, depth, 1, 1, 2),
            ],
        ]
        assign = _hungarian_min_assignment_lex(mat)
        # Unique optimal: row 0 -> col 2 (lat=depth-1, cost=1M), row 1 -> col 1 (lat=depth, cost=0)
        assert assign == [2, 1]

    # Forbidden edge (is_inf=1) strictly avoided whenever feasible assignment exists
    inf_mat = [
        [(1, 0, 0, 0, 0, 0, 0), (0, 0, 999, 50, 1, 1, 1)],
        [(0, 0, 999, 50, 1, 1, 0), (1, 0, 0, 0, 0, 0, 0)],
    ]
    inf_assign = _hungarian_min_assignment_lex(inf_mat)
    assert inf_assign == [1, 0]
    assert inf_mat[0][inf_assign[0]][0] == 0
    assert inf_mat[1][inf_assign[1]][0] == 0


def test_pure_shannon_mdl_unit_weights_and_overrides() -> None:
    assert settings.mdl_coercion_weight == 1.0
    assert settings.gnn_scorer_weight == 1.0

    lat = CarrierLattice({"int": set()})
    cg = CoercionSubcategory.build([], lat)
    p_default = CategoricalPlanner(cg, lat)
    assert p_default.mdl_coercion_weight == 1.0
    assert p_default.choice_scorer_weight == 1.0

    p_override = CategoricalPlanner(cg, lat, mdl_coercion_weight=0.25, choice_scorer_weight=0.5)
    assert p_override.mdl_coercion_weight == 0.25
    assert p_override.choice_scorer_weight == 0.5


def test_context_budget_scaling_and_introspection() -> None:
    prompt = "Transform matrix values and compute aggregate summary metrics."
    b_2k = allocate_context_budget(prompt, n_ctx=2048, n_items=8)
    b_8k = allocate_context_budget(prompt, n_ctx=8192, n_items=8)
    b_32k = allocate_context_budget(prompt, n_ctx=32768, n_items=8)

    assert b_2k.completion_tokens < b_8k.completion_tokens < b_32k.completion_tokens
    assert b_2k.api_card_tokens < b_8k.api_card_tokens < b_32k.api_card_tokens
    assert b_2k.per_item_tokens < b_8k.per_item_tokens < b_32k.per_item_tokens

    short_doc = "Compute arithmetic mean along axis without mutating input array."
    assert fit_text_to_token_budget(short_doc, b_32k.per_item_tokens) == short_doc

    long_doc = " ".join(f"token{i}" for i in range(400))
    compacted = fit_text_to_token_budget(long_doc, 40)
    assert compacted.endswith("...")
    assert estimate_tokens(compacted) <= 45

    items = [f"item {i} description words" for i in range(30)]
    packed_2k = fit_items_to_token_budget(items, str, b_2k.api_card_tokens)
    packed_32k = fit_items_to_token_budget(items, str, b_32k.api_card_tokens)
    assert len(packed_32k) == len(items)
    assert 1 <= len(packed_2k) <= len(packed_32k)

    # Context-window introspection
    class _FakeLLM:
        def n_ctx(self) -> int:
            return 16384

        def generate(self, *_a: object, **_k: object) -> str:
            return ""

    assert resolve_context_window(_FakeLLM().generate) == 16384
    assert resolve_context_window(SimpleNamespace(_n_ctx=4096)) == 4096

    # Reranker max_length ignores HF sentinel 10**30
    tok_sentinel = SimpleNamespace(model_max_length=10**30)
    model_cfg = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048))
    assert resolve_reranker_max_length(model_cfg, tok_sentinel) == 2048
    assert resolve_reranker_max_length(None, tok_sentinel, fallback=512) == 512

    # Decomposition depth triggers dynamically on tight n_ctx
    assert compute_decomposition_depth(2, n_ctx=512, prompt_tokens=300) >= 1
    assert compute_decomposition_depth(2, n_ctx=32768, prompt_tokens=20) == 0
