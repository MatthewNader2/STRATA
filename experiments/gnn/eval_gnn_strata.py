"""End-to-end STRATA v2.0 evaluation for BipartiteAStarGNN:
Part A: Zero-shot unseen blind-SDK pathfinding (aetheris, cryopulse, helioflux) — exhaustive paths len 3..6.
Part B: Live STRATA v2.0 CategoricalPlanner Option E candidate disambiguation (BM25 vs +GNN fast vs +GNN full).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coercion_graph import CoercionSubcategory, ObjectSignature
from derivation_lowerer import lower_and_emit
from intent_ir import IntentTerm, ProgramTerm
from schema import ModuleManifest, derive_value_class, get_attr
from experiments.gnn.dataset import HELD_OUT, SplitOracle, _build_record, _first_sentence
from experiments.gnn.features import FeatureEncoder, build_feature_encoder
from experiments.gnn.graph_builder import (
    BipartiteGraph,
    LatticeData,
    build_bipartite,
    build_lattice_from_morphisms,
    build_lattice_from_universe,
)
from experiments.gnn.model import BipartiteAStarGNN, build_graph_tensors, resolve_device
from experiments.gnn.search import gnn_beam_search, greedy_cosine_rollout
from experiments.gnn.strata_adapter import GNNChoiceScorer
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice
from universe_db import ensure_universe_compiled, load_compiled_universe

BLIND_SDK_PATHS: Tuple[str, ...] = (
    "benchmarks/fixtures/aetheris/aetheris.json",
    "benchmarks/fixtures/cryopulse/cryopulse.json",
    "benchmarks/fixtures/helioflux/helioflux.json",
)


def _load_ckpt(ckpt_path: str, dev: torch.device) -> Tuple[BipartiteAStarGNN, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = dict(payload["config"])
    model = BipartiteAStarGNN(
        feat_dim=int(cfg["feat_dim"]),
        d_model=int(cfg["d_model"]),
        n_enc_layers=int(cfg["n_enc_layers"]),
        n_prop_hops=int(cfg["n_prop_hops"]),
        top_k=cfg.get("top_k", 16),
        use_poset=bool(cfg.get("use_poset", True)),
    ).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, cfg


def build_lattice_from_manifest_file(json_path: Path) -> Tuple[ModuleManifest, LatticeData]:
    """Parses a standalone ModuleManifest JSON and constructs its CarrierLattice + LatticeData."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    manifest = ModuleManifest.model_validate(raw)
    tp: Dict[str, Set[str]] = {}
    for tname, tdef in (raw.get("types") or {}).items():
        if not isinstance(tdef, dict):
            continue
        par = tdef.get("parent")
        if par:
            tp.setdefault(str(tname).strip().lower(), set()).add(str(par).strip().lower())
        for p2 in (tdef.get("parents") or ()):
            if p2:
                tp.setdefault(str(tname).strip().lower(), set()).add(str(p2).strip().lower())
    sp: Dict[str, Set[str]] = {}
    raw_ts = raw.get("typestates") or {}
    states = raw_ts.get("states") if isinstance(raw_ts, dict) else raw_ts
    for sdef in (states or ()):
        if isinstance(sdef, dict) and sdef.get("name") and sdef.get("parent_state"):
            sp.setdefault(str(sdef["name"]).strip().lower(), set()).add(
                str(sdef["parent_state"]).strip().lower()
            )
    lattice = CarrierLattice(
        type_parents=tp,
        state_parents=sp,
        top_types=tuple(raw.get("top_types") or ()),
    )
    data = build_lattice_from_morphisms(manifest.morphisms, lattice)
    return manifest, data


def _enumerate_blind_sdk_records(
    sdk_name: str,
    data: LatticeData,
    bip: BipartiteGraph,
    max_len: int = 6,
    max_records: int = 120,
    seed: int = 0,
) -> List[dict]:
    """Enumerates all simple paths of length 3..max_len and builds direct + silent-bridge tasks."""
    oracle = SplitOracle(bip.fn_adj)
    simple_paths: List[List[str]] = []

    def _dfs(path: List[str], visited: Set[str]) -> None:
        if len(path) >= 3:
            simple_paths.append(list(path))
        if len(path) >= max_len:
            return
        cur = path[-1]
        for nxt in bip.fn_adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                path.append(nxt)
                _dfs(path, visited)
                path.pop()
                visited.remove(nxt)

    for start in bip.fn_nodes:
        _dfs([start], {start})

    rng = random.Random(seed)
    seen_keys: Set[Tuple[str, str, Tuple[str, ...]]] = set()
    records: List[dict] = []

    # Generate both direct (all intermediates required) and silent-bridge (omit 1 intermediate) variants
    for p in simple_paths:
        start, end = p[0], p[-1]
        mids = p[1:-1]
        variants: List[Tuple[List[str], List[str]]] = [(list(mids), [])]
        if len(mids) >= 2:
            omit_idx = rng.randrange(len(mids))
            req_br = [x for i, x in enumerate(mids) if i != omit_idx]
            sil_br = [mids[omit_idx]]
            variants.append((req_br, sil_br))
        elif len(mids) == 1:
            variants.append(([], [mids[0]]))

        for req, sil in variants:
            key = (start, end, tuple(req))
            if key in seen_keys:
                continue
            rec = _build_record(
                sample_id=f"{sdk_name}_{len(records):04d}",
                split_name=f"blind_{sdk_name}",
                start=start,
                end=end,
                required=req,
                silent=sil,
                oracle=oracle,
                data=data,
            )
            if rec is not None:
                seen_keys.add(key)
                records.append(rec)

    if len(records) > max_records:
        rng.shuffle(records)
        records = records[:max_records]
    return records


def _is_plan_valid(rec: dict, pred_path: List[str], bip: BipartiteGraph) -> bool:
    if not pred_path or pred_path[0] != rec["start"] or pred_path[-1] != rec["end"]:
        return False
    for u, v in zip(pred_path[:-1], pred_path[1:]):
        if v not in bip.fn_adj.get(u, ()):
            return False
    pos = -1
    for req in rec["required"]:
        try:
            idx = pred_path.index(req, pos + 1)
        except ValueError:
            return False
        pos = idx
    return True


def evaluate_blind_sdks(
    full_model: BipartiteAStarGNN,
    no_gnn_model: Optional[BipartiteAStarGNN],
    encoder: FeatureEncoder,
    device: torch.device,
) -> Dict[str, Any]:
    """Part A: Zero-shot evaluation on standalone unseen blind SDKs."""
    methods: List[Tuple[str, str, int, float]] = [
        ("greedy_cosine", "cosine", 1, 0.0),
        ("ablation_no_gnn (B=6)", "no_gnn", 6, 0.25),
        ("bipartite_gnn_no_h (B=6, a=0)", "full", 6, 0.0),
        ("bipartite_gnn_full (B=6)", "full", 6, 0.25),
    ]
    per_sdk: Dict[str, Any] = {}
    agg_counts: Dict[str, Dict[str, float]] = {
        m[0]: {"n": 0.0, "succ": 0.0, "exact": 0.0, "ms_sum": 0.0}
        for m in methods
        if not (m[1] == "no_gnn" and no_gnn_model is None)
    }

    for rel_path in BLIND_SDK_PATHS:
        sdk_path = PROJECT_ROOT / rel_path
        sdk_name = sdk_path.stem
        _, data = build_lattice_from_manifest_file(sdk_path)
        bip = build_bipartite(data, domains=None, feat_dim=encoder.dim, encoder=encoder)
        gt = build_graph_tensors(bip, top_k=full_model.top_k, device=device)
        records = _enumerate_blind_sdk_records(sdk_name, data, bip)
        n_bridge = sum(1 for r in records if len(r["path"]) - 2 > len(r["required"]))

        h_full = full_model.encode_graph(gt)
        h_nognn = no_gnn_model.encode_graph(gt) if no_gnn_model is not None else None

        sdk_metrics: Dict[str, Any] = {}
        for m_name, kind, beam_w, alpha_h in methods:
            if kind == "no_gnn" and no_gnn_model is None:
                continue
            succ = 0
            exact = 0
            t0 = time.perf_counter()
            for rec in records:
                if kind == "cosine":
                    pred_path, _ = greedy_cosine_rollout(
                        bip, rec["start"], rec["end"], rec.get("prompt_text", ""), encoder=encoder
                    )
                else:
                    mdl = no_gnn_model if kind == "no_gnn" else full_model
                    hc = h_nognn if kind == "no_gnn" else h_full
                    pred_path, _ = gnn_beam_search(
                        mdl,
                        gt,
                        bip,
                        rec["start"],
                        rec["end"],
                        rec.get("prompt_text", ""),
                        beam_width=beam_w,
                        alpha_h=alpha_h,
                        h_cache=hc,
                        encoder=encoder,
                    )
                ok = _is_plan_valid(rec, pred_path, bip)
                if ok:
                    succ += 1
                    if len(pred_path) == len(rec["path"]):
                        exact += 1
            elapsed_ms = 1000.0 * (time.perf_counter() - t0)
            n = len(records)
            sdk_metrics[m_name] = {
                "n": n,
                "plan_success": (succ / n) if n else 0.0,
                "exact_opt": (exact / n) if n else 0.0,
                "ms_per_query": (elapsed_ms / n) if n else 0.0,
            }
            agg_counts[m_name]["n"] += float(n)
            agg_counts[m_name]["succ"] += float(succ)
            agg_counts[m_name]["exact"] += float(exact)
            agg_counts[m_name]["ms_sum"] += elapsed_ms

        per_sdk[sdk_name] = {
            "n_morphisms": len(bip.fn_nodes),
            "n_bipartite_edges": int(bip.e_prod.shape[1] + bip.e_cons.shape[1] + bip.e_poset.shape[1]),
            "n_fn_edges": sum(len(v) for v in bip.fn_adj.values()),
            "n_tasks": len(records),
            "n_bridge_tasks": n_bridge,
            "methods": sdk_metrics,
        }

    aggregate: Dict[str, Any] = {}
    for m_name, d in agg_counts.items():
        n = d["n"]
        aggregate[m_name] = {
            "n": int(n),
            "plan_success": (d["succ"] / n) if n else 0.0,
            "exact_opt": (d["exact"] / n) if n else 0.0,
            "ms_per_query": (d["ms_sum"] / n) if n else 0.0,
        }
    return {"per_sdk": per_sdk, "aggregate": aggregate}


def _build_option_e_workflows(
    compiled: Any,
    data: LatticeData,
    n_workflows: int = 30,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """
    Samples deterministic 2-to-3 step reachable chains from real Schema v7 morphisms
    whose intents use natural-language docstrings (never raw morphism_ids).
    """
    morph_map = {str(m.morphism_id): m for m in compiled.morphisms}
    rng = random.Random(seed)

    # Filter to pure/data morphisms with non-empty docstrings and zero external_asset required slots
    eligible_ids: Set[str] = set()
    for mid, m in morph_map.items():
        doc = str(get_attr(m, "docstring", "") or "").strip()
        if len(doc) < 12:
            continue
        dom = get_attr(m, "domain", None) or {}
        if not isinstance(dom, dict):
            continue
        has_req_asset = any(
            derive_value_class(sl) == "external_asset" and bool(get_attr(sl, "required", True))
            for sl in dom.values()
        )
        if has_req_asset:
            continue
        eligible_ids.add(mid)

    # Split starts into in-domain and held-out to test both
    in_dom_starts = sorted(
        mid for mid in eligible_ids
        if data.fn_domain.get(mid) not in HELD_OUT and data.adjacency.get(mid)
    )
    ood_starts = sorted(
        mid for mid in eligible_ids
        if data.fn_domain.get(mid) in HELD_OUT and data.adjacency.get(mid)
    )

    def _sample_chains(starts: Sequence[str], target_count: int) -> List[List[str]]:
        chains: List[List[str]] = []
        seen: Set[Tuple[str, ...]] = set()
        attempts = 0
        while len(chains) < target_count and attempts < target_count * 60 and starts:
            attempts += 1
            s = rng.choice(starts)
            length = rng.choice([2, 3])
            path = [s]
            vis = {s}
            ok = True
            for _ in range(length - 1):
                cands = [u for u in data.adjacency.get(path[-1], ()) if u in eligible_ids and u not in vis]
                if not cands:
                    ok = False
                    break
                nxt = rng.choice(cands)
                path.append(nxt)
                vis.add(nxt)
            if ok and tuple(path) not in seen:
                seen.add(tuple(path))
                chains.append(path)
        return chains

    n_ood = max(1, n_workflows // 3)
    n_in = max(1, n_workflows - n_ood)
    all_chains = _sample_chains(in_dom_starts, n_in) + _sample_chains(ood_starts, n_ood)

    workflows: List[Dict[str, Any]] = []
    for wf_idx, chain in enumerate(all_chains):
        is_ood = any(data.fn_domain.get(mid) in HELD_OUT for mid in chain)
        first_m = morph_map[chain[0]]
        init_ctx: Dict[str, str] = {}
        first_dom = get_attr(first_m, "domain", None) or {}
        if isinstance(first_dom, dict):
            # Supply symbolic entry carrier in initial_context for first morphism's primary data slot
            for sname, sl in first_dom.items():
                if derive_value_class(sl) == "data" and bool(get_attr(sl, "required", True)):
                    c = str(get_attr(sl, "carrier", "any") or "any").strip()
                    ts = str(get_attr(sl, "typestate", "any") or "any").strip()
                    init_ctx["x0"] = f"{c}[{ts}]" if ts and ts.lower() != "any" else c
                    break

        terms: List[IntentTerm] = []
        for s_i, mid in enumerate(chain):
            doc_sent = _first_sentence(data.fn_doc.get(mid, ""), data.fn_text.get(mid, ""))
            # Ensure morphism_id itself is stripped if present inside docstring
            intent_str = doc_sent.replace(mid, "").strip() or data.fn_text.get(mid, "")
            inp_vars = ["x0"] if (s_i == 0 and "x0" in init_ctx) else ([f"v{s_i - 1}"] if s_i > 0 else [])
            terms.append(
                IntentTerm(
                    id=f"t{s_i}",
                    kind="call",
                    intent=intent_str,
                    inputs=inp_vars,
                    outputs=[f"v{s_i}"],
                )
            )
        prog = ProgramTerm(
            source_mode="slm_compiled",
            raw_prompt="; then ".join(t.intent for t in terms),
            terms=terms,
            initial_context=init_ctx,
            target_var=f"v{len(chain) - 1}",
        )
        workflows.append(
            {
                "id": f"wf_{wf_idx:03d}",
                "expected_chain": chain,
                "is_ood": is_ood,
                "program": prog,
                "initial_env": {
                    k: ObjectSignature(carrier=v.split("[", 1)[0].strip(), typestate=(v.split("[", 1)[1].rstrip("]").strip() if "[" in v else "any"))
                    for k, v in init_ctx.items()
                },
            }
        )
    return workflows


def evaluate_option_e_planner(
    compiled: Any,
    data: LatticeData,
    ckpt_path: str,
    encoder: FeatureEncoder,
    device: str,
    n_workflows: int = 30,
    seed: int = 0,
) -> Dict[str, Any]:
    """Part B: Live CategoricalPlanner Option E disambiguation (BM25 vs +GNN fast vs +GNN full)."""
    workflows = _build_option_e_workflows(compiled, data, n_workflows=n_workflows, seed=seed)

    # Build hybrid vector + BM25 retrieval once per workflow using the active FeatureEncoder
    def _ret_embed_fn(texts: Sequence[str], *, mode: str = "document") -> List[List[float]]:
        return encoder.encode_batch(texts, mode=mode).tolist()

    base_pipe = StrataPipeline.from_compiled_universe(compiled, embed_fn=_ret_embed_fn)
    retrieved_list: List[Dict[str, list]] = [
        base_pipe.retriever.retrieve_for_program(wf["program"], top_k=8)
        for wf in workflows
    ]

    scorer_fast = GNNChoiceScorer.from_compiled_universe(
        compiled, ckpt_path=ckpt_path, device=device, mode="fast", encoder=encoder
    )
    scorer_full = GNNChoiceScorer.from_compiled_universe(
        compiled, ckpt_path=ckpt_path, device=device, mode="full", encoder=encoder
    )

    arms: List[Tuple[str, Optional[GNNChoiceScorer]]] = [
        ("retriever_only", None),
        ("retriever_gnn_fast", scorer_fast),
        ("retriever_gnn_full", scorer_full),
    ]

    arm_results: Dict[str, Any] = {}
    for arm_name, scorer in arms:
        call_count = 0
        scorer_ms_total = 0.0

        def _make_wrapped(sc: GNNChoiceScorer):
            def _wrapped(intent: str, cand_ids: List[str]) -> List[float]:
                nonlocal call_count, scorer_ms_total
                t_s = time.perf_counter()
                res = sc(intent, cand_ids)
                scorer_ms_total += 1000.0 * (time.perf_counter() - t_s)
                call_count += 1
                return res
            return _wrapped

        cb = _make_wrapped(scorer) if scorer is not None else None
        pipe = StrataPipeline.from_compiled_universe(compiled, embed_fn=_ret_embed_fn, choice_scorer_fn=cb)

        ok_count = 0
        ambig_count = 0
        ast_ok_count = 0
        step_matches = 0
        top1_step_matches = 0
        step_total = 0
        pipe_ms_total = 0.0
        ood_ok = 0
        ood_total = 0
        refusal_counts: Dict[str, int] = {}

        for wf, cands_by_term in zip(workflows, retrieved_list):
            if wf["is_ood"]:
                ood_total += 1
            t0 = time.perf_counter()
            dres = pipe.planner.derive(
                wf["program"],
                cands_by_term,
                max_derivations=8,
                max_expansions=400,
                initial_env=wf["initial_env"],
            )
            pipe_ms_total += 1000.0 * (time.perf_counter() - t0)

            exp_chain = wf["expected_chain"]
            step_total += len(exp_chain)
            best = dres.chosen_derivation or (dres.candidates[0] if dres.candidates else None)
            if not dres.ok:
                rk = str(dres.refusal_kind or "UNKNOWN")
                refusal_counts[rk] = refusal_counts.get(rk, 0) + 1
                if "AMBIG" in rk.upper():
                    ambig_count += 1

            if best is not None:
                chosen_by_term = {
                    st.intent_term_id: st.morphism_id
                    for st in best.steps
                    if not st.is_coercion and st.kind == "call"
                }
                for s_i, exp_mid in enumerate(exp_chain):
                    if chosen_by_term.get(f"t{s_i}") == exp_mid:
                        top1_step_matches += 1
                        if dres.ok:
                            step_matches += 1

            if dres.ok and best is not None:
                ok_count += 1
                if wf["is_ood"]:
                    ood_ok += 1
                try:
                    lres = lower_and_emit(best, wf["program"])
                    if lres.ok and lres.code.strip():
                        ast.parse(lres.code)
                        ast_ok_count += 1
                except Exception:
                    pass

        n_wf = len(workflows)
        arm_results[arm_name] = {
            "n_workflows": n_wf,
            "derivation_ok_rate": (ok_count / n_wf) if n_wf else 0.0,
            "ambiguous_count": ambig_count,
            "refusal_counts": refusal_counts,
            "ast_valid_rate": (ast_ok_count / n_wf) if n_wf else 0.0,
            "declared_type_valid_rate": (ok_count / n_wf) if n_wf else 0.0,
            "morphism_exact_match_rate": (step_matches / step_total) if step_total else 0.0,
            "top1_morphism_exact_match_rate": (top1_step_matches / step_total) if step_total else 0.0,
            "ood_derivation_ok_rate": (ood_ok / ood_total) if ood_total else 0.0,
            "choice_scorer_calls": call_count,
            "mean_scorer_ms_per_call": (scorer_ms_total / call_count) if call_count else 0.0,
            "mean_planner_ms_per_query": (pipe_ms_total / n_wf) if n_wf else 0.0,
        }

    return {"n_workflows": len(workflows), "arms": arm_results}


def _print_report(report: Dict[str, Any]) -> None:
    print("\n=== Part A: Zero-Shot Unseen Blind-SDK Pathfinding ===")
    print(f"{'SDK':<12} {'Morphs':>6} {'Tasks':>5} {'Br':>3} | {'Method':<29} {'PlanSucc':>8} {'ExactOpt':>8} {'ms/q':>6}")
    print("-" * 88)
    for sdk, info in report["blind_sdks"]["per_sdk"].items():
        for m_name, s in info["methods"].items():
            print(
                f"{sdk:<12} {info['n_morphisms']:>6d} {info['n_tasks']:>5d} {info['n_bridge_tasks']:>3d} | "
                f"{m_name:<29} {100 * s['plan_success']:>7.1f}% {100 * s['exact_opt']:>7.1f}% {s['ms_per_query']:>6.2f}"
            )
    print("-" * 88)
    for m_name, s in report["blind_sdks"]["aggregate"].items():
        print(
            f"{'AGGREGATE':<12} {'-':>6} {s['n']:>5d} {'-':>3} | "
            f"{m_name:<29} {100 * s['plan_success']:>7.1f}% {100 * s['exact_opt']:>7.1f}% {s['ms_per_query']:>6.2f}"
        )

    print("\n=== Part B: Live STRATA v2.0 CategoricalPlanner Option E Disambiguation ===")
    print(
        f"{'Arm':<22} {'N':>3} {'DerivOK':>8} {'Ambig':>5} {'Top1Mid':>8} {'AST_OK':>7} "
        f"{'Calls':>6} {'ScorerMs':>9} {'PlanMs':>8}"
    )
    print("-" * 86)
    for arm, s in report["option_e_planner"]["arms"].items():
        print(
            f"{arm:<22} {s['n_workflows']:>3d} {100 * s['derivation_ok_rate']:>7.1f}% "
            f"{s['ambiguous_count']:>5d} {100 * s['top1_morphism_exact_match_rate']:>7.1f}% "
            f"{100 * s['ast_valid_rate']:>6.1f}% {s['choice_scorer_calls']:>6d} "
            f"{s['mean_scorer_ms_per_call']:>9.2f} {s['mean_planner_ms_per_query']:>8.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BipartiteAStarGNN on blind SDKs and STRATA Option E.")
    parser.add_argument("--db", type=str, default="modules/universe.db")
    parser.add_argument("--modules-dir", type=str, default="modules")
    parser.add_argument("--ckpt", type=str, default="models/gnn/bipartite_astar_gnn.pt")
    parser.add_argument("--no-gnn-ckpt", type=str, default="models/gnn/ablation_no_gnn.pt")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--encoder", type=str, default=None, choices=[None, "hash", "dense", "hybrid"])
    parser.add_argument("--embedder-model", type=str, default=None)
    parser.add_argument("--cache-db", type=str, default=None)
    parser.add_argument("--n-workflows", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="reports/gnn_strata_eval.json")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    full_model, full_cfg = _load_ckpt(args.ckpt, dev)
    no_gnn_model = _load_ckpt(args.no_gnn_ckpt, dev)[0] if os.path.exists(args.no_gnn_ckpt) else None

    enc_type = args.encoder or str(full_cfg.get("encoder_type", "hash"))
    emb_model = args.embedder_model or full_cfg.get("embedder_model")
    encoder = build_feature_encoder(
        encoder_type=enc_type,
        feat_dim=int(full_cfg["feat_dim"]),
        embedder_model=emb_model,
        device=args.device,
        cache_db_path=args.cache_db,
        hash_dim=int(full_cfg.get("hash_dim", 256)),
        dense_weight=float(full_cfg.get("dense_weight", 0.75)),
    )

    if args.modules_dir and os.path.isdir(args.modules_dir):
        ensure_universe_compiled(modules_dir=args.modules_dir, db_path=args.db)
    compiled = load_compiled_universe(args.db)
    data = build_lattice_from_universe(compiled)

    blind_res = evaluate_blind_sdks(full_model, no_gnn_model, encoder, dev)
    option_e_res = evaluate_option_e_planner(
        compiled=compiled,
        data=data,
        ckpt_path=args.ckpt,
        encoder=encoder,
        device=args.device,
        n_workflows=args.n_workflows,
        seed=args.seed,
    )

    report = {
        "checkpoint": args.ckpt,
        "encoder": encoder.metadata(),
        "device": str(dev),
        "blind_sdks": blind_res,
        "option_e_planner": option_e_res,
    }
    _print_report(report)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nSaved STRATA evaluation report to {args.out}")


if __name__ == "__main__":
    main()
