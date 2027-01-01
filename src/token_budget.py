"""
src/token_budget.py — Dynamic Context-Window & Token Budget Allocator.

Replaces arbitrary fixed character/item truncation slices and hardcoded completion caps
with proportional allocations derived from the active model's live context window (`n_ctx`)
and reranker/tokenizer `max_length`.

Purely domain-agnostic and language-agnostic. Zero external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

try:
    from .config import settings
except (ImportError, ValueError):
    from config import settings


_HF_SENTINEL_MAX_LEN = 1_000_000


def estimate_tokens(
    text: str,
    *,
    tokenizer_fn: Optional[Callable[[str], int]] = None,
) -> int:
    """
    Estimate token count via an optional live tokenizer callable, falling back to a
    structural Unicode word/punctuation transition counter (zero chars/4 magic constants).
    """
    s = str(text or "")
    if not s:
        return 0
    if tokenizer_fn is not None and callable(tokenizer_fn):
        try:
            cnt = int(tokenizer_fn(s))
            if cnt >= 0:
                return cnt
        except Exception:
            pass
    toks = 0
    in_word = False
    for ch in s:
        cp = ord(ch)
        is_cjk = (
            (0x4E00 <= cp <= 0x9FFF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0x3040 <= cp <= 0x30FF)
            or (0xAC00 <= cp <= 0xD7AF)
            or (0x0E00 <= cp <= 0x0E7F)
        )
        if is_cjk:
            in_word = False
            toks += 1
        elif ch.isalnum() or ch == "_":
            if not in_word:
                toks += 1
                in_word = True
        elif ch.isspace():
            in_word = False
        else:
            in_word = False
            toks += 1
    return max(1, toks)


def _extract_positive_ctx(obj: Any) -> Optional[int]:
    if obj is None:
        return None
    for attr in ("_strata_n_ctx", "n_ctx", "_n_ctx", "context_window", "max_context_tokens"):
        val = getattr(obj, attr, None)
        if callable(val):
            try:
                val = val()
            except Exception:
                continue
        if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
            return int(val)
    return None


def resolve_context_window(
    generate_fn: Any = None,
    *,
    default_n_ctx: Optional[int] = None,
) -> int:
    """Resolve the active LLM's live `n_ctx` window by inspecting the callable or bound backend."""
    targets: List[Any] = [generate_fn]
    bound_self = getattr(generate_fn, "__self__", None) if generate_fn is not None else None
    if bound_self is not None:
        targets.append(bound_self)
        targets.append(getattr(bound_self, "llm", None))
        targets.append(getattr(bound_self, "_llm", None))
    for tgt in targets:
        found = _extract_positive_ctx(tgt)
        if found is not None:
            return max(512, found)
    if default_n_ctx is not None and int(default_n_ctx) > 0:
        return max(512, int(default_n_ctx))
    cfg_ctx = getattr(settings, "llm_context_length", None)
    if isinstance(cfg_ctx, (int, float)) and int(cfg_ctx) > 0:
        return max(512, int(cfg_ctx))
    return 8192


def resolve_reranker_max_length(
    model_obj: Any = None,
    tokenizer_obj: Any = None,
    *,
    fallback: int = 512,
) -> int:
    """Resolve the smallest valid positive sequence length limit from live model/tokenizer metadata."""
    candidates: List[int] = []
    for raw in (
        getattr(tokenizer_obj, "model_max_length", None) if tokenizer_obj is not None else None,
        getattr(getattr(model_obj, "config", None), "max_position_embeddings", None) if model_obj is not None else None,
        getattr(model_obj, "max_length", None) if model_obj is not None else None,
    ):
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            ival = int(raw)
            if 0 < ival < _HF_SENTINEL_MAX_LEN:
                candidates.append(ival)
    if candidates:
        return min(candidates)
    return max(1, int(fallback))


@dataclass(frozen=True)
class ContextBudget:
    """Proportional token budget derived from the live model context window `n_ctx`."""

    n_ctx: int
    prompt_tokens: int
    system_tokens: int
    completion_tokens: int
    api_card_tokens: int
    diagnostic_tokens: int
    per_item_tokens: int
    should_decompose_hierarchically: bool


def allocate_context_budget(
    prompt: str,
    *,
    n_ctx: int,
    system_prompt: str = "",
    n_items: int = 1,
    clause_count: int = 1,
    tokenizer_fn: Optional[Callable[[str], int]] = None,
) -> ContextBudget:
    """Allocate proportional completion, API-card, diagnostic, and per-item budgets from `n_ctx`."""
    eff_ctx = max(512, int(n_ctx))
    p_toks = estimate_tokens(prompt, tokenizer_fn=tokenizer_fn)
    s_toks = estimate_tokens(system_prompt, tokenizer_fn=tokenizer_fn)
    remaining = max(0, eff_ctx - p_toks - s_toks)
    if remaining >= 256:
        completion_tokens = max(256, remaining // 2)
    else:
        completion_tokens = max(128, remaining)
    aux_tokens = max(0, remaining - completion_tokens)
    api_card_tokens = max(64, (aux_tokens * 2) // 3) if aux_tokens > 0 else 64
    diagnostic_tokens = max(64, aux_tokens - api_card_tokens) if aux_tokens > 0 else 64
    per_item_tokens = max(16, api_card_tokens // max(1, int(n_items)))
    est_stage1_out_tokens = p_toks * 2 + max(1, int(clause_count)) * 32
    should_decompose = est_stage1_out_tokens > (completion_tokens // 2)
    return ContextBudget(
        n_ctx=eff_ctx,
        prompt_tokens=p_toks,
        system_tokens=s_toks,
        completion_tokens=completion_tokens,
        api_card_tokens=api_card_tokens,
        diagnostic_tokens=diagnostic_tokens,
        per_item_tokens=per_item_tokens,
        should_decompose_hierarchically=should_decompose,
    )


def fit_text_to_token_budget(
    text: str,
    max_tokens: int,
    *,
    tokenizer_fn: Optional[Callable[[str], int]] = None,
) -> str:
    """
    Preserve `text` verbatim when it fits within `max_tokens`; otherwise binary-search
    the largest word-boundary prefix within budget and append '...'.
    """
    s = str(text or "")
    if not s:
        return ""
    budget = max(1, int(max_tokens))
    if estimate_tokens(s, tokenizer_fn=tokenizer_fn) <= budget:
        return s
    words = s.split()
    if not words:
        return s[:budget]
    lo = 1
    hi = len(words)
    best = words[0]
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid])
        if estimate_tokens(cand, tokenizer_fn=tokenizer_fn) <= budget:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best + "..."


def fit_items_to_token_budget(
    items: Sequence[Any],
    render_fn: Callable[[Any], str],
    max_tokens: int,
    *,
    tokenizer_fn: Optional[Callable[[str], int]] = None,
    min_items: int = 1,
) -> List[Any]:
    """Pack rendered items strictly within `max_tokens`, retaining at least `min_items` when non-empty."""
    seq = list(items or ())
    if not seq:
        return []
    budget = max(1, int(max_tokens))
    floor_n = max(0, min(len(seq), int(min_items)))
    chosen: List[Any] = []
    used = 0
    for idx, item in enumerate(seq):
        rendered = render_fn(item)
        cost = estimate_tokens(rendered, tokenizer_fn=tokenizer_fn)
        if idx < floor_n or used + cost <= budget:
            chosen.append(item)
            used += cost
        else:
            break
    return chosen


__all__ = [
    "ContextBudget",
    "allocate_context_budget",
    "estimate_tokens",
    "fit_items_to_token_budget",
    "fit_text_to_token_budget",
    "resolve_context_window",
    "resolve_reranker_max_length",
]
