"""Exact-oracle constrained path dataset generator for STRATA GNN pathfinding."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .graph_builder import BipartiteGraph, LatticeData, build_bipartite

HELD_OUT: Set[str] = {"seaborn", "cryptography", "audio"}
HARD_HELD_OUT: Set[str] = {"cv2", "sklearn", "pillow"}
HELD_OUT_PRESETS: Dict[str, Set[str]] = {
    "standard": set(HELD_OUT),
    "hard": set(HARD_HELD_OUT),
}


def resolve_held_out(
    preset: Optional[str] = None,
    held_out_csv: Optional[str] = None,
) -> Set[str]:
    """Resolves held-out domain set from explicit CSV override or named preset."""
    if held_out_csv:
        domains = {tok.strip() for tok in held_out_csv.split(",") if tok.strip()}
        if not domains:
            raise ValueError(f"Empty --held-out override: {held_out_csv!r}")
        return domains
    if preset:
        key = preset.strip().lower()
        if key not in HELD_OUT_PRESETS:
            raise ValueError(
                f"Unknown held-out preset {preset!r}; expected one of {sorted(HELD_OUT_PRESETS)}"
            )
        return set(HELD_OUT_PRESETS[key])
    return set(HELD_OUT)


def _first_sentence(doc: str, fallback: str) -> str:
    """Extracts the first sentence of a docstring, or falls back to cell_id."""
    text = " ".join((doc or "").strip().split())
    if not text:
        return fallback
    for idx, ch in enumerate(text):
        if ch in ".!?" and (idx + 1 == len(text) or text[idx + 1].isspace()):
            return text[: idx + 1].strip()
    return text


class SplitOracle:
    """Caches exact shortest-path distances via reverse BFS within a split's adjacency."""

    def __init__(self, fn_adj: Dict[str, List[str]]):
        self.fn_adj = fn_adj
        self.rev_adj: Dict[str, List[str]] = {u: [] for u in fn_adj}
        for u, nbrs in fn_adj.items():
            for v in nbrs:
                if v in self.rev_adj:
                    self.rev_adj[v].append(u)
        self._rev_dist_cache: Dict[str, Dict[str, int]] = {}

    def dist_to_map(self, target: str) -> Dict[str, int]:
        cached = self._rev_dist_cache.get(target)
        if cached is not None:
            return cached
        dists: Dict[str, int] = {target: 0}
        q: deque[str] = deque([target])
        rev_adj = self.rev_adj
        while q:
            cur = q.popleft()
            next_d = dists[cur] + 1
            for prev in rev_adj.get(cur, ()):
                if prev not in dists:
                    dists[prev] = next_d
                    q.append(prev)
        self._rev_dist_cache[target] = dists
        return dists

    def dist(self, src: str, dst: str) -> Optional[int]:
        return self.dist_to_map(dst).get(src)

    def shortest_path_segment(self, src: str, dst: str) -> Optional[List[str]]:
        """Finds deterministic lexicographically smallest shortest path from src to dst."""
        d_map = self.dist_to_map(dst)
        if src not in d_map:
            return None
        path = [src]
        cur = src
        while cur != dst:
            cur_d = d_map[cur]
            picked: Optional[str] = None
            for nxt in self.fn_adj.get(cur, ()):
                if d_map.get(nxt) == cur_d - 1:
                    picked = nxt
                    break
            if picked is None:
                return None
            path.append(picked)
            cur = picked
        return path


def _build_record(
    sample_id: str,
    split_name: str,
    start: str,
    end: str,
    required: List[str],
    silent: List[str],
    oracle: SplitOracle,
    data: LatticeData,
) -> Optional[dict]:
    """Computes exact oracle path and per-step optimal targets; returns None if invalid."""
    waypoints = [start] + required + [end]
    full_path: List[str] = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        seg = oracle.shortest_path_segment(a, b)
        if seg is None:
            return None
        if not full_path:
            full_path.extend(seg)
        else:
            full_path.extend(seg[1:])

    if len(full_path) < 2 or len(set(full_path)) != len(full_path):
        return None

    m = len(required)
    tail_cost = [0] * (m + 1)
    for j in range(m - 1, -1, -1):
        nxt_node = required[j + 1] if (j + 1) < m else end
        d_seg = oracle.dist(required[j], nxt_node)
        if d_seg is None:
            return None
        tail_cost[j] = d_seg + tail_cost[j + 1]

    def remaining_cost(node: str, r_idx: int) -> Optional[int]:
        if r_idx < m:
            d_to_req = oracle.dist(node, required[r_idx])
            if d_to_req is None:
                return None
            return d_to_req + tail_cost[r_idx]
        return oracle.dist(node, end)

    steps: List[dict] = []
    req_idx = 0
    for t in range(len(full_path) - 1):
        cur_node = full_path[t]
        target = full_path[t + 1]
        cur_dist = remaining_cost(cur_node, req_idx)
        if cur_dist is None:
            return None

        candidates = list(oracle.fn_adj.get(cur_node, ()))
        optimal_next: List[str] = []
        for cand in candidates:
            cand_req_idx = req_idx + 1 if (req_idx < m and cand == required[req_idx]) else req_idx
            cand_dist = remaining_cost(cand, cand_req_idx)
            if cand_dist is not None and cand_dist == cur_dist - 1:
                optimal_next.append(cand)

        if target not in optimal_next:
            return None

        steps.append({
            "t": t,
            "node": cur_node,
            "candidates": candidates,
            "target": target,
            "optimal_next": optimal_next,
            "dist": cur_dist,
            "req_idx": req_idx,
        })

        if req_idx < m and target == required[req_idx]:
            req_idx += 1

    if req_idx != m:
        return None

    prompt_parts = [_first_sentence(data.fn_doc.get(cid, ""), cid) for cid in required]
    prompt_text = ", then ".join(prompt_parts)

    return {
        "id": sample_id,
        "split": split_name,
        "start": start,
        "end": end,
        "required": required,
        "silent": silent,
        "prompt_text": prompt_text,
        "path": full_path,
        "steps": steps,
    }


_SplitOracle = SplitOracle


def _sample_split(
    split_name: str,
    count: int,
    rng: random.Random,
    oracle: SplitOracle,
    data: LatticeData,
    seen_keys: Set[Tuple[str, str, Tuple[str, ...]]],
    require_heldout: bool,
    held_out_domains: Set[str],
    silent_prob: float = 0.3,
) -> Tuple[List[dict], int, int]:
    """Samples up to `count` deduplicated records; returns (records, attempts, rejections)."""
    non_empty_starts = sorted(cid for cid, nbrs in oracle.fn_adj.items() if nbrs)
    if not non_empty_starts or count <= 0:
        return [], 0, 0

    records: List[dict] = []
    attempts = 0
    rejections = 0
    max_attempts = max(count * 60, 10000)

    while len(records) < count and attempts < max_attempts:
        attempts += 1
        start = rng.choice(non_empty_starts)
        k = rng.randint(2, 6)

        walk = [start]
        visited = {start}
        cur = start
        walk_ok = True
        for _ in range(k):
            nbrs = [u for u in oracle.fn_adj.get(cur, ()) if u not in visited]
            if not nbrs:
                walk_ok = False
                break
            nxt = rng.choice(nbrs)
            walk.append(nxt)
            visited.add(nxt)
            cur = nxt

        if not walk_ok:
            rejections += 1
            continue

        end = walk[-1]
        intermediates = walk[1:-1]
        required: List[str] = []
        silent: List[str] = []
        for node in intermediates:
            if rng.random() < silent_prob:
                silent.append(node)
            else:
                required.append(node)

        key = (start, end, tuple(required))
        if key in seen_keys:
            rejections += 1
            continue

        sample_id = f"{split_name}_{len(records):06d}"
        rec = _build_record(
            sample_id=sample_id,
            split_name=split_name,
            start=start,
            end=end,
            required=required,
            silent=silent,
            oracle=oracle,
            data=data,
        )
        if rec is None:
            rejections += 1
            continue

        if require_heldout and not any(
            data.fn_domain.get(cid) in held_out_domains for cid in rec["path"]
        ):
            rejections += 1
            continue

        seen_keys.add(key)
        records.append(rec)

    return records, attempts, rejections


def generate_dataset(
    data: LatticeData,
    n_train: int = 12000,
    n_val: int = 1500,
    n_test: int = 1500,
    seed: int = 0,
    held_out: Optional[Set[str]] = None,
) -> Tuple[Dict[str, List[dict]], dict]:
    """Generates disjoint train, val, and held-out test splits with exact oracle labels."""
    held_out_domains = set(held_out if held_out is not None else HELD_OUT)
    all_domains = set(data.fn_domain.values())
    train_domains = all_domains - held_out_domains

    train_bip = build_bipartite(data, domains=train_domains)
    test_bip = build_bipartite(data, domains=None)

    train_oracle = SplitOracle(train_bip.fn_adj)
    test_oracle = SplitOracle(test_bip.fn_adj)

    rng = random.Random(seed)
    seen_keys: Set[Tuple[str, str, Tuple[str, ...]]] = set()

    train_recs, tr_att, tr_rej = _sample_split(
        "train", n_train, rng, train_oracle, data, seen_keys, False, held_out_domains
    )
    val_recs, va_att, va_rej = _sample_split(
        "val", n_val, rng, train_oracle, data, seen_keys, False, held_out_domains
    )
    test_recs, te_att, te_rej = _sample_split(
        "test", n_test, rng, test_oracle, data, seen_keys, True, held_out_domains
    )

    all_steps = [st for rec in (train_recs + val_recs + test_recs) for st in rec["steps"]]
    multi_opt = sum(1 for st in all_steps if len(st["optimal_next"]) > 1)
    total_att = tr_att + va_att + te_att
    total_rej = tr_rej + va_rej + te_rej

    summary = {
        "train_domains": sorted(train_domains),
        "held_out_domains": sorted(held_out_domains),
        "counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test_heldout": len(test_recs),
        },
        "attempts": {"train": tr_att, "val": va_att, "test_heldout": te_att, "total": total_att},
        "rejections": {"train": tr_rej, "val": va_rej, "test_heldout": te_rej, "total": total_rej},
        "rejection_rate": (total_rej / total_att) if total_att else 0.0,
        "total_steps": len(all_steps),
        "multi_optimal_steps": multi_opt,
        "multi_optimal_pct": (100.0 * multi_opt / len(all_steps)) if all_steps else 0.0,
    }
    return {"train": train_recs, "val": val_recs, "test_heldout": test_recs}, summary


def generate_deep_bridge_split(
    data: LatticeData,
    bip: Optional[BipartiteGraph] = None,
    count: int = 200,
    min_dist: int = 3,
    max_dist: int = 4,
    target_domains: Optional[Set[str]] = None,
    seed: int = 0,
) -> List[dict]:
    """Samples exact-oracle deep silent-bridge tasks (required=[], 2-3 silent intermediate hops)."""
    eff_bip = bip if bip is not None else build_bipartite(data, domains=None)
    oracle = SplitOracle(eff_bip.fn_adj)
    starts = sorted(
        u
        for u in eff_bip.fn_nodes
        if eff_bip.fn_adj.get(u)
        and (not target_domains or data.fn_domain.get(u) in target_domains)
    )
    if not starts or count <= 0:
        return []

    rng = random.Random(seed)
    records: List[dict] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(count * 80, 15000)

    while len(records) < count and attempts < max_attempts:
        attempts += 1
        s = rng.choice(starts)
        q: deque[Tuple[str, int]] = deque([(s, 0)])
        vis: Dict[str, int] = {s: 0}
        while q:
            cur, d = q.popleft()
            if d >= max_dist:
                continue
            for nxt in eff_bip.fn_adj.get(cur, ()):
                if nxt not in vis:
                    vis[nxt] = d + 1
                    q.append((nxt, d + 1))

        cands = [v for v, d in vis.items() if min_dist <= d <= max_dist]
        if not cands:
            continue
        e = rng.choice(cands)
        if (s, e) in seen_pairs:
            continue

        rec = _build_record(
            sample_id=f"deep_bridge_{len(records):06d}",
            split_name="test_deep_bridge",
            start=s,
            end=e,
            required=[],
            silent=[],
            oracle=oracle,
            data=data,
        )
        if rec is None:
            continue
        if not (min_dist + 1 <= len(rec["path"]) <= max_dist + 1):
            continue
        if rec["required"]:
            continue

        rec["silent"] = list(rec["path"][1:-1])
        seen_pairs.add((s, e))
        records.append(rec)

    return records


def perturb_prompt_text(
    rec: dict,
    data: LatticeData,
    drop_rate: float = 0.40,
) -> str:
    """Deterministically strips domain/morphism-ID tokens and drops tokens (language-agnostic)."""
    prompt_text = str(rec.get("prompt_text", "") or "")
    clauses = [c.strip() for c in prompt_text.split(", then ") if c.strip()]
    if not clauses:
        return ""
    required = list(rec.get("required") or ())
    strip_chars = ".,;:()[]{}'\"`"
    perturbed: List[str] = []
    for i, clause in enumerate(clauses):
        req = str(required[i]) if i < len(required) else ""
        raw_toks = clause.split()
        if not raw_toks:
            continue
        if req:
            dom = str(data.fn_domain.get(req, "") or "").lower()
            banned = {p.lower() for p in req.split("_") if len(p) >= 2}
            if dom:
                banned.add(dom)
            toks = [t for t in raw_toks if t.strip(strip_chars).lower() not in banned]
            if not toks:
                toks = raw_toks
        else:
            toks = raw_toks

        kept = [
            t
            for pos, t in enumerate(toks)
            if (int(hashlib.md5(f"{req}:{pos}:{t}".encode("utf-8")).hexdigest()[:4], 16) / 65535.0)
            >= drop_rate
        ]
        if len(kept) < 2 and len(toks) >= 2:
            kept = toks[:2]
        elif not kept:
            kept = toks[:1]
        perturbed.append(" ".join(kept))
    return ", then ".join(perturbed)


def write_jsonl(records: Sequence[dict], out_path: str) -> None:
    """Writes dataset records to a JSONL file."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec) + "\n")

