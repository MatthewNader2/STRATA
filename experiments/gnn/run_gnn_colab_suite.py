"""Single-command Colab GPU benchmark suite: encoder comparison + 10k-node Top-K scaling stress test."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.gnn.model import BipartiteAStarGNN, GraphTensors, resolve_device


def run_scaling_stress_test(
    n_fn: int = 10000,
    n_ts: int = 1500,
    feat_dim: int = 256,
    d_model: int = 128,
    n_queries: int = 20,
    top_k: int = 16,
    device_str: str = "auto",
    seed: int = 0,
) -> Dict[str, Any]:
    """Benchmarks Top-K hub gating vs full propagation on a synthetic large bipartite graph."""
    dev = resolve_device(device_str)
    rng = torch.Generator(device="cpu").manual_seed(seed)

    # Power-law-like hub distribution on typestate consumers/producers
    fn_x = torch.randn((n_fn, feat_dim), generator=rng, dtype=torch.float32)
    fn_x = torch.nn.functional.normalize(fn_x, dim=-1).to(dev)
    ts_x = torch.randn((n_ts, feat_dim), generator=rng, dtype=torch.float32)
    ts_x = torch.nn.functional.normalize(ts_x, dim=-1).to(dev)
    fn_deg_feat = torch.zeros((n_fn, 2), dtype=torch.float32, device=dev)

    # Assign 2 output ports and 3 input ports per function, skewed toward 20 carrier hubs
    n_hubs = min(20, n_ts)
    np_rng = np.random.default_rng(seed)
    probs = np.ones(n_ts, dtype=np.float64)
    probs[:n_hubs] = 40.0
    probs /= probs.sum()

    prod_fn = np.repeat(np.arange(n_fn, dtype=np.int64), 2)
    prod_ts = np_rng.choice(n_ts, size=prod_fn.shape[0], replace=True, p=probs).astype(np.int64)
    cons_fn = np.repeat(np.arange(n_fn, dtype=np.int64), 3)
    cons_ts = np_rng.choice(n_ts, size=cons_fn.shape[0], replace=True, p=probs).astype(np.int64)
    pos_sub = np.arange(0, max(n_ts - 1, 0), dtype=np.int64)
    pos_sup = np.clip(pos_sub + 1, 0, n_ts - 1)

    gt = GraphTensors(
        fn_x=fn_x,
        ts_x=ts_x,
        fn_deg_feat=fn_deg_feat,
        e_prod=torch.tensor(np.stack([prod_fn, prod_ts]), dtype=torch.long, device=dev),
        e_cons=torch.tensor(np.stack([cons_ts, cons_fn]), dtype=torch.long, device=dev),
        e_poset=torch.tensor(np.stack([pos_sub, pos_sup]), dtype=torch.long, device=dev),
        n_fn=n_fn,
        n_ts=n_ts,
        device=dev,
    )
    gt.get_prod_hub_groups(top_k)

    model = BipartiteAStarGNN(
        feat_dim=feat_dim, d_model=d_model, n_enc_layers=2, n_prop_hops=3, top_k=top_k
    ).to(dev)
    model.eval()

    cur_idxs = torch.arange(min(n_queries, n_fn), dtype=torch.long, device=dev)
    end_idxs = torch.flip(cur_idxs, dims=[0])
    focus_vecs = fn_x[end_idxs]
    has_clause = torch.ones((cur_idxs.shape[0],), dtype=torch.float32, device=dev)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elif dev.type == "mps":
            torch.mps.synchronize()

    res: Dict[str, Any] = {
        "n_fn": n_fn,
        "n_ts": n_ts,
        "n_prod": int(gt.e_prod.shape[1]),
        "n_cons": int(gt.e_cons.shape[1]),
        "n_poset": int(gt.e_poset.shape[1]),
        "batch_queries": int(cur_idxs.shape[0]),
        "top_k": top_k,
        "device": str(dev),
    }

    with torch.no_grad():
        h_fn, h_ts = model.encode_graph(gt)
        _sync()

        for label, tk_ovr in (("topk", top_k), ("no_topk", None)):
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            # Warmup
            model.propagate_potentials(
                gt, h_fn, h_ts, cur_idxs[:2], end_idxs[:2], focus_vecs[:2], has_clause[:2], top_k_override=tk_ovr
            )
            _sync()
            t0 = time.perf_counter()
            model.propagate_potentials(
                gt, h_fn, h_ts, cur_idxs, end_idxs, focus_vecs, has_clause, top_k_override=tk_ovr
            )
            _sync()
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            peak_mb = (
                float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
                if dev.type == "cuda"
                else None
            )
            res[label] = {
                "batch_ms": dt_ms,
                "ms_per_query": dt_ms / max(int(cur_idxs.shape[0]), 1),
                "peak_cuda_mb": peak_mb,
            }
    return res


def _run_cmd(cmd: List[str]) -> float:
    t0 = time.perf_counter()
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    return time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="STRATA GNN Colab GPU benchmark suite.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--data-dir", type=str, default="data/gnn")
    parser.add_argument("--encoders", nargs="+", default=["hash"], choices=["hash", "dense", "hybrid"])
    parser.add_argument("--embedder-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--cache-db", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dagger-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--run-no-poset", action="store_true", default=True)
    parser.add_argument("--no-no-poset", dest="run_no_poset", action="store_false")
    parser.add_argument("--run-strata-eval", action="store_true", default=True)
    parser.add_argument("--no-strata-eval", dest="run_strata_eval", action="store_false")
    parser.add_argument("--scale-test", action="store_true")
    parser.add_argument("--scale-nodes", type=int, default=10000)
    parser.add_argument("--scale-ts", type=int, default=1500)
    parser.add_argument("--scale-queries", type=int, default=20)
    parser.add_argument("--out", type=str, default="reports/gnn_colab_suite.json")
    args = parser.parse_args()

    py = sys.executable
    suite_report: Dict[str, Any] = {
        "device": str(resolve_device(args.device)),
        "embedder_model": args.embedder_model,
        "encoders": {},
        "scaling": None,
    }

    for enc_kind in args.encoders:
        ckpt_path = (
            "models/gnn/bipartite_astar_gnn.pt"
            if enc_kind == "hash"
            else f"models/gnn/bipartite_astar_gnn_{enc_kind}.pt"
        )
        ablation_ckpt = (
            "models/gnn/ablation_no_gnn.pt"
            if enc_kind == "hash"
            else f"models/gnn/ablation_no_gnn_{enc_kind}.pt"
        )
        no_poset_ckpt = (
            "models/gnn/ablation_no_poset.pt"
            if enc_kind == "hash"
            else f"models/gnn/ablation_no_poset_{enc_kind}.pt"
        )
        eval_out = f"reports/gnn_eval_{enc_kind}.json"
        strata_out = f"reports/gnn_strata_eval_{enc_kind}.json"
        enc_entry: Dict[str, Any] = {"ckpt": ckpt_path, "eval_path": eval_out}

        if not args.skip_train:
            common = [
                "--device", args.device,
                "--data-dir", args.data_dir,
                "--encoder", enc_kind,
                "--epochs", str(args.epochs),
                "--seed", str(args.seed),
            ]
            if enc_kind in ("dense", "hybrid"):
                common.extend(["--embedder-model", args.embedder_model])
            if args.cache_db:
                common.extend(["--cache-db", args.cache_db])

            enc_entry["train_sec"] = _run_cmd(
                [py, "experiments/gnn/train_gnn.py", *common, "--dagger-epochs", str(args.dagger_epochs), "--out", ckpt_path]
            )
            enc_entry["ablation_train_sec"] = _run_cmd(
                [py, "experiments/gnn/train_gnn.py", *common, "--ablation", "no_gnn", "--dagger-epochs", "0", "--out", ablation_ckpt]
            )
            if args.run_no_poset:
                enc_entry["no_poset_train_sec"] = _run_cmd(
                    [py, "experiments/gnn/train_gnn.py", *common, "--ablation", "no_poset", "--dagger-epochs", str(args.dagger_epochs), "--out", no_poset_ckpt]
                )

        if os.path.exists(ckpt_path):
            eval_cmd = [
                py, "experiments/gnn/eval_gnn.py",
                "--device", args.device,
                "--data-dir", args.data_dir,
                "--ckpt", ckpt_path,
                "--no-gnn-ckpt", ablation_ckpt,
                "--no-poset-ckpt", no_poset_ckpt,
                "--out", eval_out,
            ]
            if args.cache_db:
                eval_cmd.extend(["--cache-db", args.cache_db])
            _run_cmd(eval_cmd)
            enc_entry["eval"] = json.loads(Path(eval_out).read_text(encoding="utf-8"))

            if args.run_strata_eval:
                s_cmd = [
                    py, "experiments/gnn/eval_gnn_strata.py",
                    "--device", args.device,
                    "--ckpt", ckpt_path,
                    "--no-gnn-ckpt", ablation_ckpt,
                    "--out", strata_out,
                ]
                if args.cache_db:
                    s_cmd.extend(["--cache-db", args.cache_db])
                _run_cmd(s_cmd)
                enc_entry["strata_eval_path"] = strata_out
                enc_entry["strata_eval"] = json.loads(Path(strata_out).read_text(encoding="utf-8"))

        suite_report["encoders"][enc_kind] = enc_entry

    if args.scale_test:
        print(f"\n[SCALE] Running {args.scale_nodes}-node bipartite Top-K vs no_topk stress test...")
        scale_res = run_scaling_stress_test(
            n_fn=args.scale_nodes,
            n_ts=args.scale_ts,
            n_queries=args.scale_queries,
            device_str=args.device,
            seed=args.seed,
        )
        suite_report["scaling"] = scale_res
        print(json.dumps(scale_res, indent=2))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(suite_report, fp, indent=2)
    print(f"\nSaved Colab benchmark suite report to {args.out}")


if __name__ == "__main__":
    main()

