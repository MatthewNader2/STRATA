#!/usr/bin/env python3
"""
benchmarks/colab_eval.py - Google Colab T4 (15-16 GB VRAM) evaluation harness.

Runs requested frontier GGUF models via `llama-server` (latest prebuilt CUDA binary
from ggml-org/llama.cpp, avoiding Python wheel lag on Qwen3.8 / Qwen3.5 / GPT-OSS)
with live unbuffered logging, server stderr diagnostics, and automatic `-ngl` fallback
if a large checkpoint overflows T4 VRAM.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.cloud_eval import (  # noqa: E402
    VALID_SUITES,
    _build_react_repair_prompt,
    _compute_escalation_summary,
    _merge_attempt_metrics,
    aggregate_cloud_results,
    build_messages_for_suite,
    evaluate_suite_reply,
    load_suite_tasks,
)
from benchmarks.evaluators import (  # noqa: E402
    build_react_feedback,
    evaluate_task_response,
    extract_code_clean,
    read_cpu_times,
    read_gpu_vram_mb,
    read_proc_mem_mb,
    strip_reasoning_traces,
)
from benchmarks.process_telemetry import (  # noqa: E402
    ProcessResourceMonitor,
    compute_run_summary,
    sanitize_run_tag,
)
from benchmarks.skill_docs import (  # noqa: E402
    VALID_CONTEXT_MODES,
    build_messages_for_arm,
)
from benchmarks.suites import get_suite_tasks  # noqa: E402

# NOTE on Quantization Parity with Local SLMs:
# Local STRATA SLMs run at Q4_K_M (~0.5B-7B). On a 15 GB Colab T4 GPU, we use Q4 / IQ4
# whenever model + 16K q8_0 KV cache fits in 15 GB VRAM, and document any lower quant required.
COLAB_MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "gpt-oss-20b": {
        "display": "GPT-OSS-20B (Q4_K_M, 10.83GB)",
        "family": "GPT-OSS",
        "params_b": 20.0,
        "active_params_b": 3.6,
        "quant": "Q4_K_M",
        "quant_note": "Exact Q4_K_M match to local SLMs; fits 100% in T4 15 GB VRAM with q8_0 KV cache.",
        "repo_id": "unsloth/gpt-oss-20b-GGUF",
        "filename": "gpt-oss-20b-Q4_K_M.gguf",
        "extra_filenames": [],
        "extra_server_args": [],
        "requires_high_mem": False,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "harmony_effort",
    },
    "qwen3.8-27b": {
        "display": "Qwen3.8-27B (UD-IQ4_XS, 13.37GB)",
        "family": "Qwen3.8",
        "params_b": 27.0,
        "active_params_b": 27.0,
        "quant": "UD-IQ4_XS",
        "quant_note": "Closest 4-bit quant (13.37 GB) fitting T4 15 GB VRAM with q8_0 KV cache; Q4_K_M is 15.43 GB (> T4 VRAM).",
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "filename": "Qwen3.8-27B-UD-IQ4_XS.gguf",
        "extra_filenames": [],
        "extra_server_args": [],
        "requires_high_mem": False,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "qwen_toggle",
    },
    "qwen3-coder-30b-a3b": {
        "display": "Qwen3-Coder-30B-A3B-Instruct (Q3_K_S, 12.38GB)",
        "family": "Qwen3-Coder",
        "params_b": 30.5,
        "active_params_b": 3.3,
        "quant": "Q3_K_S",
        "quant_note": "Lowered to Q3_K_S (12.38 GB) to fit 100% in T4 15 GB VRAM with 16K KV cache; IQ4_XS (15.25 GB) and Q4_K_M (17.28 GB) exceed T4 VRAM.",
        "repo_id": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        "filename": "Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf",
        "extra_filenames": [],
        "extra_server_args": [],
        "requires_high_mem": False,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "none",
    },
    "qwen4-35b-a3b": {
        "display": "Qwen4-35B-A3B MoE (UD-IQ2_XS, 12.06GB+10.73GB Engram)",
        "family": "Qwen4-MoE",
        "params_b": 35.0,
        "active_params_b": 3.0,
        "quant": "UD-IQ2_XS",
        "quant_note": "Lowered to UD-IQ2_XS (12.06 GB weights + 10.73 GB Engram shard offloaded to CPU via -ot per_layer_token_embd=CPU); UD-Q4_K_M shard 1 (22.04 GB) and UD-IQ3_XXS shard 1 (16.03 GB) exceed 15 GB T4 VRAM.",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "filename": "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        "extra_filenames": ["UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"],
        "extra_server_args": ["-ot", "per_layer_token_embd=CPU"],
        "requires_high_mem": False,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "qwen_toggle",
    },
    "qwen3-coder-next": {
        "display": "Qwen3-Coder-Next 80B-A3B (UD-IQ4_XS, 35.79GB)",
        "family": "Qwen3-Coder-Next",
        "params_b": 80.0,
        "active_params_b": 3.0,
        "quant": "UD-IQ4_XS",
        "quant_note": "80B-A3B MoE at 4-bit UD-IQ4_XS (35.79 GB); requires Colab High-RAM (~51 GB system RAM + 15 GB T4 VRAM) via CPU MoE expert offload (-ot .ffn_.*_exps.=CPU); infeasible on standard 12.7 GB RAM T4.",
        "repo_id": "unsloth/Qwen3-Coder-Next-GGUF",
        "filename": "Qwen3-Coder-Next-UD-IQ4_XS.gguf",
        "extra_filenames": [],
        "extra_server_args": ["-ot", ".ffn_.*_exps.=CPU"],
        "requires_high_mem": True,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "none",
    },
    "qwen3.5-35b-a3b": {
        "display": "Qwen3.5-35B-A3B MoE (UD-IQ3_XXS, 12.18GB)",
        "family": "Qwen3.5-MoE",
        "params_b": 35.0,
        "active_params_b": 3.0,
        "quant": "UD-IQ3_XXS",
        "quant_note": "Lowered to UD-IQ3_XXS (12.18 GB) to fit T4 15 GB VRAM (UD-IQ4_XS is 16.29 GB).",
        "repo_id": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "filename": "Qwen3.5-35B-A3B-UD-IQ3_XXS.gguf",
        "extra_filenames": [],
        "extra_server_args": [],
        "requires_high_mem": False,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "qwen_toggle",
    },
    "qwen3.5-27b": {
        "display": "Qwen3.5-27B Dense (Q3_K_S, 12.3GB)",
        "family": "Qwen3.5-Dense",
        "params_b": 27.0,
        "active_params_b": 27.0,
        "quant": "Q3_K_S",
        "quant_note": "Lowered to Q3_K_S (12.3 GB) to fit T4 15 GB VRAM.",
        "repo_id": "unsloth/Qwen3.5-27B-GGUF",
        "filename": "Qwen3.5-27B-Q3_K_S.gguf",
        "extra_filenames": [],
        "extra_server_args": [],
        "requires_high_mem": False,
        "n_gpu_layers": -1,
        "n_ctx": 16384,
        "max_tokens": None,
        "thinking_mode": "qwen_toggle",
    },
}

def _log(msg: str) -> None:
    print(msg, flush=True)


def _tail_text(path: Path, n_lines: int = 45) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:])
    except Exception:
        return ""


def _build_server_env(llama_server_bin: str) -> Dict[str, str]:
    env = os.environ.copy()
    bin_path = Path(llama_server_bin).resolve()
    search_roots = [bin_path.parent, bin_path.parent.parent]
    so_dirs: List[str] = [str(bin_path.parent)]
    for root in search_roots:
        if root.exists():
            for so in root.rglob("*.so*"):
                p_str = str(so.parent)
                if p_str not in so_dirs:
                    so_dirs.append(p_str)
    for cuda_dir in ("/usr/local/cuda/lib64", "/usr/local/cuda-12.8/lib64", "/usr/lib64-nvidia"):
        if os.path.isdir(cuda_dir) and cuda_dir not in so_dirs:
            so_dirs.append(cuda_dir)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(so_dirs + ([existing] if existing else []))
    return env


def verify_llama_server(llama_server_bin: str) -> Dict[str, str]:
    env = _build_server_env(llama_server_bin)
    proc = subprocess.run([str(llama_server_bin), "--version"], env=env, capture_output=True, text=True, timeout=15)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-server --version failed (exit {proc.returncode}) at '{llama_server_bin}'.\n"
            f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}\nSTDOUT: {out}\nSTDERR: {err}"
        )
    _log(f"[COLAB] llama-server verified: {out or err}")
    return env


def build_task_messages(
    task: Dict[str, Any],
    *,
    context_mode: str = "skill_md",
    max_distractor_chars: int = 18000,
    full_haystack: bool = False,
) -> List[Dict[str, str]]:
    messages, _ = build_messages_for_arm(
        task,
        context_mode=context_mode,
        max_distractor_chars=max_distractor_chars,
        full_haystack=full_haystack,
    )
    return messages


def download_gguf(
    repo_id: str,
    filename: str,
    cache_dir: Path,
    extra_filenames: Optional[List[str]] = None,
) -> Path:
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(cache_dir),
    )
    for extra in extra_filenames or ():
        if str(extra).strip():
            hf_hub_download(
                repo_id=repo_id,
                filename=str(extra),
                local_dir=str(cache_dir),
            )
    return Path(local_path)


def wait_for_server(base_url: str, proc: subprocess.Popen, server_log: Path, timeout_s: float = 240.0) -> None:
    deadline = time.time() + timeout_s
    last_dot = time.time()
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_text(server_log, 50)
            raise RuntimeError(f"llama-server exited with code {rc}.\n--- server log tail ---\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        if time.time() - last_dot >= 15.0:
            _log("[COLAB] Still loading weights into VRAM...")
            last_dot = time.time()
        time.sleep(1.5)
    tail = _tail_text(server_log, 50)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s}s.\n--- server log tail ---\n{tail}")


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {raw!r}") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive integer, got {val}")
    return val


def _format_temp_tag(temp: float) -> Tuple[str, str]:
    val = float(temp)
    if val.is_integer():
        iv = str(int(val))
        return iv, iv
    s = f"{val:g}"
    return s.replace(".", "p"), s


def _thinking_tags(thinking_mode: str, disable_thinking: bool) -> Tuple[str, str]:
    if thinking_mode == "harmony_effort":
        return ("effort_low", "EffortLow") if disable_thinking else ("effort_high", "EffortHigh")
    if thinking_mode == "none":
        return ("instruct", "Instruct")
    return ("nothink", "NoThink") if disable_thinking else ("think", "Think")


def _parse_token_limits(raw_limits: List[str]) -> List[Optional[int]]:
    parsed: List[Optional[int]] = []
    for item in raw_limits:
        norm = str(item).strip().lower()
        if norm in ("unlimited", "none", "nolimit", "inf", "-1", "0"):
            if None not in parsed:
                parsed.append(None)
        else:
            val = _positive_int(norm)
            if val not in parsed:
                parsed.append(val)
    return parsed


def _build_cell_naming(
    *,
    model_key: str,
    spec: Dict[str, Any],
    context_mode: str,
    react_turns: int,
    temperature: float,
    disable_thinking: bool,
    max_tokens: Optional[int],
    use_detailed_tags: bool,
) -> Dict[str, Any]:
    turns_limit = max(1, int(react_turns or 1))
    mode_tag = {
        "pure": "Pure",
        "skill_md": "SKILL.md",
        "full_skill_md": "Full SKILL.md",
        "rag_skill_md": "RAG SKILL.md",
        "skill_md_haystack": "SKILL.md+Haystack",
    }[context_mode]
    if turns_limit > 1:
        mode_tag = f"{mode_tag}+ReAct-{turns_limit}T"

    thinking_mode = str(spec.get("thinking_mode") or "qwen_toggle")
    if not use_detailed_tags:
        arm_tag = context_mode if turns_limit == 1 else f"{context_mode}_react{turns_limit}t"
        return {
            "arm_tag": arm_tag,
            "model_id": f"{model_key}_{arm_tag}",
            "display": f"{spec['display']} [{mode_tag}]",
            "filename": f"results_{model_key}_{arm_tag}.json",
        }

    t_file, t_disp = _format_temp_tag(temperature)
    th_file, th_disp = _thinking_tags(thinking_mode, disable_thinking)
    lim_file = "unlim" if max_tokens is None else f"lim{int(max_tokens)}"
    lim_disp = "NoLimit" if max_tokens is None else f"Max{int(max_tokens)}"
    react_suffix = "" if turns_limit == 1 else f"_react{turns_limit}t"
    arm_tag = f"{context_mode}_t{t_file}_{th_file}_{lim_file}{react_suffix}"
    return {
        "arm_tag": arm_tag,
        "model_id": f"{model_key}_{arm_tag}",
        "display": f"{spec['display']} [{mode_tag} | T={t_disp} | {th_disp} | {lim_disp}]",
        "filename": f"results_{model_key}_{arm_tag}.json",
    }


def _dedupe_model_sweep_cells(
    *,
    thinking_mode: str,
    temperatures: List[float],
    thinking_modes: List[str],
    token_limits: List[Optional[int]],
) -> List[Tuple[float, bool, Optional[int]]]:
    priority = [
        (0.0, False, 4096),
        (0.0, True, 4096),
        (1.0, False, 4096),
        (0.0, False, None),
        (1.0, False, None),
        (1.0, True, 4096),
        (0.0, True, None),
        (1.0, True, None),
    ]
    requested: List[Tuple[float, bool, Optional[int]]] = []
    th_bools = [False] if thinking_mode == "none" else [m.lower() == "off" for m in thinking_modes]
    for temp in [float(t) for t in temperatures]:
        for dis_th in th_bools:
            for lim in token_limits:
                cell = (temp, dis_th, lim)
                if cell not in requested:
                    requested.append(cell)
    req_set = set(requested)
    ordered = [c for c in priority if c in req_set]
    for c in requested:
        if c not in ordered:
            ordered.append(c)
    return ordered


def build_chat_completion_payload(
    messages: List[Dict[str, str]],
    max_tokens: Optional[int] = 4096,
    temperature: float = 0.0,
    disable_thinking: bool = False,
    thinking_mode: str = "qwen_toggle",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": float(temperature),
        "top_p": 0.95,
    }
    if max_tokens is not None and int(max_tokens) > 0:
        payload["max_tokens"] = int(max_tokens)
    if thinking_mode == "harmony_effort":
        payload["chat_template_kwargs"] = {"reasoning_effort": "low" if disable_thinking else "high"}
    elif thinking_mode == "qwen_toggle" and disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def query_llama_server(
    base_url: str,
    messages: List[Dict[str, str]],
    max_tokens: Optional[int] = 4096,
    temperature: float = 0.0,
    disable_thinking: bool = False,
    thinking_mode: str = "qwen_toggle",
) -> Dict[str, Any]:
    payload_dict = build_chat_completion_payload(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        disable_thinking=disable_thinking,
        thinking_mode=thinking_mode,
    )
    payload = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    ch0 = (data.get("choices") or [{}])[0] or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    raw_combined = (
        f"<think>{reasoning}</think>\n{content}"
        if (reasoning and not content.strip().startswith("<think>"))
        else (content or reasoning)
    )
    raw_s = raw_combined.strip()
    answer_text = strip_reasoning_traces(raw_s)
    thought_text = reasoning.strip()
    if not thought_text and "<think>" in raw_s.lower():
        m_th = re.search(r"<think>(.*?)</think>", raw_s, flags=re.DOTALL | re.IGNORECASE)
        if m_th:
            thought_text = m_th.group(1).strip()

    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    tt = int(usage.get("total_tokens") or (pt + ct))
    comp_details = usage.get("completion_tokens_details") or {}
    raw_r_tok = comp_details.get("reasoning_tokens")
    if raw_r_tok is None:
        raw_r_tok = usage.get("reasoning_tokens")
    if raw_r_tok is not None:
        tht = int(raw_r_tok)
        ant = max(0, ct - tht) if ct >= tht else 0
    elif thought_text and ct > 0:
        t_chars = len(thought_text)
        a_chars = len(answer_text)
        tot_chars = max(1, t_chars + a_chars)
        tht = int(round(ct * (t_chars / tot_chars)))
        ant = max(0, ct - tht)
    else:
        tht = 0
        ant = ct
    tps = round(ct / (dt_ms / 1000.0), 2) if (dt_ms > 0 and ct > 0) else 0.0
    return {
        "raw_reply": raw_s,
        "answer_text": answer_text,
        "thought_text": thought_text,
        "finish_reason": str(ch0.get("finish_reason") or ""),
        "wall_ms": dt_ms,
        "api_wall_ms": dt_ms,
        "prompt_tokens": pt,
        "thoughts_tokens": tht,
        "answer_tokens": ant,
        "completion_tokens": ct,
        "total_tokens": tt,
        "tokens_per_sec": tps,
    }


def _launch_server_with_fallback(
    llama_server_bin: str,
    model_path: Path,
    spec: Dict[str, Any],
    env: Dict[str, str],
    server_log: Path,
    port: int,
    kv_quant: bool = False,
) -> tuple[subprocess.Popen, Any, int, int, float]:
    base_ngl = int(spec["n_gpu_layers"])
    req_ctx = int(spec["n_ctx"])
    base_url = f"http://127.0.0.1:{port}"
    last_err: Exception | None = None

    extra_args = [str(a) for a in (spec.get("extra_server_args") or ()) if str(a).strip()]
    use_extra_variants: List[Tuple[str, ...]] = [tuple(extra_args), ()] if extra_args else [()]

    attempts: List[Tuple[int, bool, int, Tuple[str, ...]]] = []
    for ext in use_extra_variants:
        attempts.append((req_ctx, bool(kv_quant), base_ngl, ext))
        if req_ctx > 8192:
            for ctx_cand in (12288, 8192):
                if ctx_cand < req_ctx:
                    cand = (ctx_cand, bool(kv_quant), base_ngl, ext)
                    if cand not in attempts:
                        attempts.append(cand)
            cand_no_q = (8192, False, base_ngl, ext)
            if cand_no_q not in attempts:
                attempts.append(cand_no_q)
        elif kv_quant:
            attempts.append((req_ctx, False, base_ngl, ext))

        for ngl_val in (42, 32, 24, 0):
            if ngl_val != base_ngl:
                cand = (min(req_ctx, 8192), False, ngl_val, ext)
                if cand not in attempts:
                    attempts.append(cand)

    for ctx_val, use_kvq, ngl, ext in attempts:
        cmd = [
            str(llama_server_bin),
            "-m", str(model_path),
            "-ngl", str(ngl),
            "-c", str(ctx_val),
            "--jinja",
            "--port", str(port),
            "--host", "127.0.0.1",
            "--no-webui",
        ]
        if use_kvq:
            cmd.extend(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
        if str(spec.get("thinking_mode") or "") == "harmony_effort":
            cmd.append("--skip-chat-parsing")
        if ext:
            cmd.extend(list(ext))
        _log(f"[COLAB] Starting llama-server (ngl={ngl}, n_ctx={ctx_val}, kv_quant={use_kvq}, extra={list(ext)}): {' '.join(cmd)}")
        log_fh = open(server_log, "w", encoding="utf-8")
        t_init0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        try:
            wait_for_server(base_url, proc, server_log=server_log, timeout_s=240.0)
            init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
            _log(f"[COLAB] Server ready in {init_ms/1000.0:.1f}s (ngl={ngl}, n_ctx={ctx_val})")
            return proc, log_fh, ngl, ctx_val, init_ms
        except Exception as exc:
            last_err = exc
            _log(f"[COLAB] Startup failed (ngl={ngl}, n_ctx={ctx_val}, kv_quant={use_kvq}):\n{exc}")
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            log_fh.close()
    raise RuntimeError(f"All launch attempts failed for {model_path.name}: {last_err}")


def _load_existing_completed(out_path: Path) -> Dict[str, Dict[str, Any]]:
    if not out_path.is_file():
        return {}
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        existing: Dict[str, Dict[str, Any]] = {}
        for rec in data.get("records") or []:
            if not isinstance(rec, dict):
                continue
            tid = str(rec.get("task_id") or "")
            if tid and str(rec.get("status") or "") != "TIMEOUT":
                existing[tid] = rec
        return existing
    except Exception:
        return {}


def _run_cell_against_server(
    *,
    model_key: str,
    eff_spec: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    base_url: str,
    out_dir: Path,
    dl_ms: float,
    init_ms: float,
    used_ngl: int,
    used_n_ctx: int,
    kv_quant: bool,
    mem_before: Dict[str, Any],
    gpu_before: Dict[str, Any],
    gpu_after_init: Dict[str, Any],
    context_mode: str,
    temperature: float,
    disable_thinking: bool,
    max_tokens: Optional[int],
    haystack_chars: int,
    full_haystack: bool,
    react_turns: int,
    use_detailed_tags: bool,
    resume: bool,
) -> Path:
    turns_limit = max(1, int(react_turns or 1))
    thinking_mode = str(eff_spec.get("thinking_mode") or "qwen_toggle")
    naming = _build_cell_naming(
        model_key=model_key,
        spec=eff_spec,
        context_mode=context_mode,
        react_turns=turns_limit,
        temperature=temperature,
        disable_thinking=disable_thinking,
        max_tokens=max_tokens,
        use_detailed_tags=use_detailed_tags,
    )
    out_path = out_dir / naming["filename"]
    records_by_id: Dict[str, Dict[str, Any]] = _load_existing_completed(out_path) if resume else {}
    if resume and len(records_by_id) >= len(tasks):
        _log(f"[COLAB] Skipping completed cell (--resume): {out_path.name} ({len(records_by_id)}/{len(tasks)})")
        return out_path

    def _serialize_results() -> str:
        ordered = [records_by_id[t["id"]] for t in tasks if t["id"] in records_by_id]
        return json.dumps(
            {
                "schema_version": "strata_bench_v2",
                "arm": naming["arm_tag"],
                "model_id": naming["model_id"],
                "model_display": naming["display"],
                "family": eff_spec["family"],
                "params_b": eff_spec["params_b"],
                "active_params_b": eff_spec["active_params_b"],
                "quant": eff_spec["quant"],
                "init": {
                    "context_mode": context_mode,
                    "react_turns": turns_limit,
                    "temperature": float(temperature),
                    "disable_thinking": bool(disable_thinking),
                    "thinking_mode": thinking_mode,
                    "max_tokens": max_tokens,
                    "haystack_chars": int(haystack_chars),
                    "full_haystack": bool(full_haystack),
                    "download_ms": dl_ms,
                    "init_ms": init_ms,
                    "used_ngl": used_ngl,
                    "n_ctx": used_n_ctx,
                    "kv_quant": bool(kv_quant),
                    "mem_before": mem_before,
                    "gpu_before": gpu_before,
                    "gpu_after_init": gpu_after_init,
                },
                "records": ordered,
            },
            indent=2,
        )

    _log(f"\n-------------------- {naming['display']} ({len(records_by_id)}/{len(tasks)} cached) --------------------")
    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        if tid in records_by_id:
            continue

        messages, ctx_meta = build_messages_for_arm(
            task,
            context_mode=context_mode,
            max_distractor_chars=haystack_chars,
            full_haystack=full_haystack,
        )
        cpu0 = read_cpu_times()
        t0 = time.perf_counter()
        conv_messages = [dict(m) for m in messages]
        turns_used = 0
        sum_pt = 0
        sum_ct = 0
        sum_tt = 0
        sum_llm_ms = 0.0
        raw_reply = ""
        code = ""
        ev: Dict[str, Any] = {}
        try:
            for turn in range(1, turns_limit + 1):
                turns_used = turn
                res_llm = query_llama_server(
                    base_url,
                    messages=conv_messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    disable_thinking=disable_thinking,
                    thinking_mode=thinking_mode,
                )
                sum_pt += res_llm["prompt_tokens"]
                sum_ct += res_llm["completion_tokens"]
                sum_tt += res_llm["total_tokens"]
                sum_llm_ms += res_llm["wall_ms"]
                raw_reply = res_llm["raw_reply"]
                code = extract_code_clean(raw_reply)
                ev = evaluate_task_response(raw_reply, code, task, timeout=45.0)
                if turn >= turns_limit:
                    break
                fb = build_react_feedback(code, ev, task)
                if fb is None:
                    break
                clean_prev = strip_reasoning_traces(raw_reply)
                assistant_turn = clean_prev or (f"```python\n{code}\n```" if code else "(empty)")
                conv_messages.append({"role": "assistant", "content": assistant_turn})
                conv_messages.append({"role": "user", "content": fb})
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            rec = {
                "arm": naming["arm_tag"],
                "model_id": naming["model_id"],
                "model_display": naming["display"],
                "family": eff_spec["family"],
                "params_b": eff_spec["params_b"],
                "active_params_b": eff_spec["active_params_b"],
                "quant": eff_spec["quant"],
                "task_id": tid,
                "group": task["group"],
                "kind": task["kind"],
                "domain_set": ctx_meta["domain_set"],
                "context_mode": context_mode,
                "context_meta": ctx_meta,
                "temperature": float(temperature),
                "disable_thinking": bool(disable_thinking),
                "max_tokens": max_tokens,
                "expected": task.get("expected", "synthesize"),
                "react_turns": turns_used,
                "max_turns": turns_limit,
                "prompt": task["prompt"],
                "status": ev["status"],
                "passed": ev["passed"],
                "acceptable": ev["acceptable"],
                "detail": ev["detail"],
                "wall_ms": wall_ms,
                "llm_calls": turns_used,
                "prompt_tokens": sum_pt,
                "completion_tokens": sum_ct,
                "total_tokens": sum_tt,
                "llm_wall_ms": round(sum_llm_ms, 2),
                "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                "mem_mb": read_proc_mem_mb(),
                "gpu_mb": read_gpu_vram_mb(),
                "audit": ev.get("audit"),
                "code": code,
                "raw_reply_preview": raw_reply[:1200],
            }
        except Exception as task_exc:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cpu1 = read_cpu_times()
            rec = {
                "arm": naming["arm_tag"],
                "model_id": naming["model_id"],
                "model_display": naming["display"],
                "family": eff_spec["family"],
                "params_b": eff_spec["params_b"],
                "active_params_b": eff_spec["active_params_b"],
                "quant": eff_spec["quant"],
                "task_id": tid,
                "group": task["group"],
                "kind": task["kind"],
                "domain_set": ctx_meta["domain_set"],
                "context_mode": context_mode,
                "context_meta": ctx_meta,
                "temperature": float(temperature),
                "disable_thinking": bool(disable_thinking),
                "max_tokens": max_tokens,
                "expected": task.get("expected", "synthesize"),
                "react_turns": turns_used,
                "max_turns": turns_limit,
                "prompt": task["prompt"],
                "status": "TIMEOUT",
                "passed": False,
                "acceptable": False,
                "detail": f"Request failed: {task_exc}",
                "wall_ms": wall_ms,
                "llm_calls": max(1, turns_used),
                "prompt_tokens": sum_pt,
                "completion_tokens": sum_ct,
                "total_tokens": sum_tt,
                "llm_wall_ms": round(sum_llm_ms, 2),
                "cpu_delta": {k: round(cpu1[k] - cpu0[k], 4) for k in cpu0},
                "mem_mb": read_proc_mem_mb(),
                "gpu_mb": read_gpu_vram_mb(),
                "audit": None,
                "code": "",
                "raw_reply_preview": "",
            }
        records_by_id[tid] = rec
        out_path.write_text(_serialize_results(), encoding="utf-8")
        _log(
            f"  [{idx:02d}/{len(tasks):02d}] {tid:<30} | {rec['status']:<18} "
            f"| acc={str(rec['acceptable']):<5} | {wall_ms/1000.0:5.1f}s "
            f"| tok={rec['prompt_tokens']}+{rec['completion_tokens']}"
        )

    out_path.write_text(_serialize_results(), encoding="utf-8")
    _log(f"[COLAB] Saved {out_path}")
    return out_path


def run_model_sweep_via_server(
    model_key: str,
    spec: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    llama_server_bin: str,
    env: Dict[str, str],
    cache_dir: Path,
    out_dir: Path,
    *,
    context_modes: List[str],
    temperatures: List[float],
    thinking_modes: List[str],
    token_limits: List[Optional[int]],
    port: int = 8091,
    cleanup_cache: bool = False,
    n_ctx_override: int | None = None,
    kv_quant: bool = False,
    haystack_chars: int = 18000,
    full_haystack: bool = False,
    react_turns: int = 1,
    resume: bool = False,
    use_detailed_tags: bool = True,
) -> List[Path]:
    eff_spec = dict(spec)
    if n_ctx_override is not None:
        eff_spec["n_ctx"] = int(n_ctx_override)

    thinking_mode = str(eff_spec.get("thinking_mode") or "qwen_toggle")
    decoding_cells = _dedupe_model_sweep_cells(
        thinking_mode=thinking_mode,
        temperatures=temperatures,
        thinking_modes=thinking_modes,
        token_limits=token_limits,
    )

    pending_plan: List[Tuple[str, float, bool, Optional[int], Path]] = []
    out_paths: List[Path] = []
    for ctx_mode in context_modes:
        for temp, dis_th, max_tok in decoding_cells:
            naming = _build_cell_naming(
                model_key=model_key,
                spec=eff_spec,
                context_mode=ctx_mode,
                react_turns=react_turns,
                temperature=temp,
                disable_thinking=dis_th,
                max_tokens=max_tok,
                use_detailed_tags=use_detailed_tags,
            )
            p = out_dir / naming["filename"]
            out_paths.append(p)
            cached = _load_existing_completed(p) if resume else {}
            if resume and len(cached) >= len(tasks):
                _log(f"[COLAB] Pre-skip completed cell (--resume): {p.name}")
                continue
            pending_plan.append((ctx_mode, temp, dis_th, max_tok, p))

    if not pending_plan:
        _log(f"[COLAB] All {len(out_paths)} cells already completed for {model_key}; skipping server launch.")
        return out_paths

    model_cache = cache_dir / model_key
    t_dl0 = time.perf_counter()
    _log(f"\n==================== {eff_spec['display']} ({len(pending_plan)} cell(s)) ====================")
    _log(f"[COLAB] Downloading {eff_spec['repo_id']} :: {eff_spec['filename']} ...")
    model_path = download_gguf(
        eff_spec["repo_id"],
        eff_spec["filename"],
        model_cache,
        extra_filenames=list(eff_spec.get("extra_filenames") or ()),
    )
    dl_ms = round((time.perf_counter() - t_dl0) * 1000.0, 2)
    _log(f"[COLAB] Model ready at {model_path} ({dl_ms/1000.0:.1f}s)")

    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    server_log = out_dir / f"{model_key}_server.log"
    base_url = f"http://127.0.0.1:{port}"

    proc = None
    log_fh = None
    try:
        proc, log_fh, used_ngl, used_n_ctx, init_ms = _launch_server_with_fallback(
            llama_server_bin=llama_server_bin,
            model_path=model_path,
            spec=eff_spec,
            env=env,
            server_log=server_log,
            port=port,
            kv_quant=kv_quant,
        )
        gpu_after_init = read_gpu_vram_mb()

        for ctx_mode, temp, dis_th, max_tok, _ in pending_plan:
            _run_cell_against_server(
                model_key=model_key,
                eff_spec=eff_spec,
                tasks=tasks,
                base_url=base_url,
                out_dir=out_dir,
                dl_ms=dl_ms,
                init_ms=init_ms,
                used_ngl=used_ngl,
                used_n_ctx=used_n_ctx,
                kv_quant=kv_quant,
                mem_before=mem_before,
                gpu_before=gpu_before,
                gpu_after_init=gpu_after_init,
                context_mode=ctx_mode,
                temperature=temp,
                disable_thinking=dis_th,
                max_tokens=max_tok,
                haystack_chars=haystack_chars,
                full_haystack=full_haystack,
                react_turns=react_turns,
                use_detailed_tags=use_detailed_tags,
                resume=resume,
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        if log_fh is not None:
            log_fh.close()
        if cleanup_cache and model_cache.exists():
            shutil.rmtree(model_cache, ignore_errors=True)
            _log(f"[COLAB] Freed disk cache: {model_cache}")

    return out_paths


def run_model_via_server(
    model_key: str,
    spec: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    llama_server_bin: str,
    env: Dict[str, str],
    cache_dir: Path,
    out_dir: Path,
    port: int = 8091,
    cleanup_cache: bool = False,
    disable_thinking: bool = False,
    max_tokens_override: int | None = None,
    n_ctx_override: int | None = None,
    context_mode: str = "skill_md",
    haystack_chars: int = 18000,
    full_haystack: bool = False,
    react_turns: int = 1,
    temperature: float = 0.0,
    no_token_limit: bool = False,
    kv_quant: bool = False,
    resume: bool = False,
) -> Path:
    max_tok: Optional[int] = None if no_token_limit else int(
        max_tokens_override if max_tokens_override is not None else spec.get("max_tokens", 4096)
    )
    use_detailed = bool(
        float(temperature) != 0.0
        or disable_thinking
        or no_token_limit
        or max_tokens_override is not None
    )
    paths = run_model_sweep_via_server(
        model_key=model_key,
        spec=spec,
        tasks=tasks,
        llama_server_bin=llama_server_bin,
        env=env,
        cache_dir=cache_dir,
        out_dir=out_dir,
        context_modes=[context_mode],
        temperatures=[float(temperature)],
        thinking_modes=["off" if disable_thinking else "on"],
        token_limits=[max_tok],
        port=port,
        cleanup_cache=cleanup_cache,
        n_ctx_override=n_ctx_override,
        kv_quant=kv_quant,
        haystack_chars=haystack_chars,
        full_haystack=full_haystack,
        react_turns=react_turns,
        resume=resume,
        use_detailed_tags=use_detailed,
    )
    return paths[0]


def _adaptive_ckpt_load(ckpt_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        tid = str(rec.get("task_id") or "")
        if tid and str(rec.get("status") or "") not in ("TIMEOUT", "API_ERROR", "RATE_LIMITED"):
            done[tid] = rec
    return done


def _adaptive_ckpt_append(ckpt_path: Path, record: Dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _execute_colab_adaptive_task(
    *,
    suite: str,
    task: Dict[str, Any],
    context_mode: str,
    model_key: str,
    spec: Dict[str, Any],
    base_url: str,
    stage: str,
    temperature: float,
    max_tokens: Optional[int],
    query_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:
    thinking_mode = str(spec.get("thinking_mode") or "qwen_toggle")
    disable_thinking = (stage == "nothink")
    use_thinking = (not disable_thinking) and (thinking_mode != "none")
    use_react = (stage == "react")

    messages, ctx_meta = build_messages_for_suite(suite, task, context_mode=context_mode)
    t0 = time.perf_counter()

    tot_pt = 0
    tot_tht = 0
    tot_ans = 0
    tot_ct = 0
    tot_all = 0
    tot_llm_ms = 0.0
    llm_calls = 0
    raw_reply = ""
    answer_text = ""
    thought_text = ""
    code = ""
    ev: Dict[str, Any] = {}
    finish_reason = "unknown"

    with ProcessResourceMonitor() as task_mon:
        try:
            resp = query_fn(
                base_url,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                disable_thinking=disable_thinking,
                thinking_mode=thinking_mode,
            )
            llm_calls += 1
            tot_pt += int(resp.get("prompt_tokens") or 0)
            tot_tht += int(resp.get("thoughts_tokens") or 0)
            tot_ans += int(resp.get("answer_tokens") or 0)
            tot_ct += int(resp.get("completion_tokens") or 0)
            tot_all += int(resp.get("total_tokens") or (tot_pt + tot_ct))
            tot_llm_ms += float(resp.get("wall_ms") or 0.0)
            raw_reply = str(resp.get("raw_reply") or "")
            answer_text = str(resp.get("answer_text") or strip_reasoning_traces(raw_reply))
            thought_text = str(resp.get("thought_text") or "")
            finish_reason = str(resp.get("finish_reason") or "stop")
            code, ev = evaluate_suite_reply(
                suite,
                task,
                raw_reply=raw_reply,
                answer_text=answer_text,
                timeout=45.0,
            )

            if use_react and not ev.get("acceptable"):
                fb = _build_react_repair_prompt(suite, code, ev, task)
                if fb:
                    react_msgs = list(messages) + [
                        {"role": "assistant", "content": answer_text or raw_reply},
                        {"role": "user", "content": fb},
                    ]
                    resp2 = query_fn(
                        base_url,
                        messages=react_msgs,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        disable_thinking=False,
                        thinking_mode=thinking_mode,
                    )
                    llm_calls += 1
                    tot_pt += int(resp2.get("prompt_tokens") or 0)
                    tot_tht += int(resp2.get("thoughts_tokens") or 0)
                    tot_ans += int(resp2.get("answer_tokens") or 0)
                    tot_ct += int(resp2.get("completion_tokens") or 0)
                    tot_all += int(resp2.get("total_tokens") or 0)
                    tot_llm_ms += float(resp2.get("wall_ms") or 0.0)
                    raw_reply = str(resp2.get("raw_reply") or "")
                    answer_text = str(resp2.get("answer_text") or strip_reasoning_traces(raw_reply))
                    thought_text = str(resp2.get("thought_text") or "")
                    finish_reason = str(resp2.get("finish_reason") or finish_reason)
                    code, ev = evaluate_suite_reply(
                        suite,
                        task,
                        raw_reply=raw_reply,
                        answer_text=answer_text,
                        timeout=45.0,
                    )
        except Exception as exc:
            ev = {"status": "TIMEOUT", "passed": False, "acceptable": False, "detail": f"Request failed: {exc}"}

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    llm_ms_r = round(tot_llm_ms, 2)
    tps = round(tot_ct / (llm_ms_r / 1000.0), 2) if (llm_ms_r > 0 and tot_ct > 0) else 0.0
    task_id = str(task.get("id") or task.get("task_id") or "")

    return {
        "suite": suite,
        "arm": f"colab_{context_mode}_{stage}",
        "model_key": model_key,
        "model_id": f"{model_key}_{context_mode}_{stage}",
        "model_display": f"{spec['display']} [{context_mode} | <= {stage}]",
        "provider": "colab_t4_llama_server",
        "family": str(spec.get("family") or "Colab-GGUF"),
        "params_b": spec.get("params_b"),
        "active_params_b": spec.get("active_params_b"),
        "quant": spec.get("quant"),
        "quant_note": str(spec.get("quant_note") or ""),
        "context_mode": context_mode,
        "stage": stage,
        "thinking": use_thinking,
        "search": False,
        "task_id": task_id,
        "group": str(task.get("group") or task.get("split") or ""),
        "kind": str(task.get("kind") or suite),
        "expected": str(task.get("expected") or ("refuse" if task.get("missed_flag") else "synthesize")),
        "temperature": float(temperature),
        "max_tokens": max_tokens,
        "context_meta": ctx_meta,
        "status": str(ev.get("status") or "UNKNOWN"),
        "passed": bool(ev.get("passed", False)),
        "acceptable": bool(ev.get("acceptable", False)),
        "detail": str(ev.get("detail") or ""),
        "finish_reason": finish_reason,
        "llm_calls": llm_calls,
        "prompt_tokens": tot_pt,
        "thoughts_tokens": tot_tht,
        "answer_tokens": tot_ans,
        "completion_tokens": tot_ct,
        "total_tokens": tot_all,
        "api_wall_ms": llm_ms_r,
        "llm_wall_ms": llm_ms_r,
        "wall_ms": wall_ms,
        "non_llm_wall_ms": round(max(0.0, wall_ms - llm_ms_r), 2),
        "tokens_per_sec": tps,
        "telemetry": task_mon.summary,
        "code": code,
        "answer_text": answer_text,
        "thought_text": thought_text,
        "raw_reply": raw_reply[:2400],
        "evaluation": ev,
    }


def run_colab_adaptive_model(
    *,
    model_key: str,
    spec: Dict[str, Any],
    suites: Sequence[str],
    context_modes: Sequence[str],
    adaptive_stages: Sequence[str],
    llama_server_bin: str,
    env: Dict[str, str],
    cache_dir: Path,
    out_dir: Path,
    port: int = 8091,
    cleanup_cache: bool = False,
    n_ctx_override: Optional[int] = None,
    kv_quant: bool = True,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    resume: bool = True,
    run_tag: str = "",
    bfcl_per_split: int = 40,
    bcb_max_tasks: int = 40,
    ds1000_per_lib: int = 10,
    limit: Optional[int] = None,
    query_fn: Callable[..., Dict[str, Any]] = query_llama_server,
    launch_server_fn: Optional[Callable[..., Any]] = None,
) -> List[Path]:
    """Run all requested suites with adaptive `nothink -> think [-> react]` escalation on one Colab GGUF server."""
    eff_spec = dict(spec)
    if n_ctx_override is not None:
        eff_spec["n_ctx"] = int(n_ctx_override)
    thinking_mode = str(eff_spec.get("thinking_mode") or "qwen_toggle")
    safe_tag = sanitize_run_tag(run_tag)
    tag_suffix = f"_{safe_tag}" if safe_tag else ""

    loaded_suites: Dict[str, List[Dict[str, Any]]] = {}
    for suite in suites:
        loaded_suites[suite] = load_suite_tasks(
            suite,
            bfcl_per_split=bfcl_per_split,
            bcb_max_tasks=bcb_max_tasks,
            ds1000_per_lib=ds1000_per_lib,
            limit=limit,
        )

    out_paths: List[Path] = []
    # Check if every final stage output already exists cleanly under --resume before downloading/launching
    all_cached = bool(resume)
    planned_final_paths: List[Path] = []
    for suite in suites:
        eff_modes = ["full_skill_md"] if suite == "bfcl" else list(context_modes)
        for cm in eff_modes:
            eff_stages = [s for s in adaptive_stages if not (s == "think" and thinking_mode == "none")]
            if not eff_stages:
                eff_stages = ["nothink"]
            last_idx = len(eff_stages) - 1
            last_stage = eff_stages[last_idx]
            final_p = out_dir / suite / f"results_{suite}_{model_key}_{cm}_s{last_idx}_{last_stage}{tag_suffix}.json"
            planned_final_paths.append(final_p)
            if not final_p.is_file():
                all_cached = False
    if all_cached and planned_final_paths:
        _log(f"[COLAB] All adaptive outputs already cached (--resume) for {model_key}; skipping server launch.")
        return planned_final_paths

    model_cache = cache_dir / model_key
    dl_ms = 0.0
    init_ms = 0.0
    used_ngl = int(eff_spec.get("n_gpu_layers", -1))
    used_n_ctx = int(eff_spec.get("n_ctx", 16384))
    mem_before = read_proc_mem_mb()
    gpu_before = read_gpu_vram_mb()
    gpu_after_init = gpu_before
    base_url = f"http://127.0.0.1:{port}"

    proc = None
    log_fh = None
    server_log = out_dir / f"{model_key}_server.log"

    try:
        if launch_server_fn is not None:
            init_ms = float(launch_server_fn(model_key, eff_spec, base_url))
        else:
            t_dl0 = time.perf_counter()
            _log(f"\n==================== {eff_spec['display']} ====================")
            _log(f"[COLAB] Quant note: {eff_spec.get('quant_note', 'n/a')}")
            _log(f"[COLAB] Downloading {eff_spec['repo_id']} :: {eff_spec['filename']} ...")
            model_path = download_gguf(
                eff_spec["repo_id"],
                eff_spec["filename"],
                model_cache,
                extra_filenames=list(eff_spec.get("extra_filenames") or ()),
            )
            dl_ms = round((time.perf_counter() - t_dl0) * 1000.0, 2)
            _log(f"[COLAB] Model ready at {model_path} ({dl_ms/1000.0:.1f}s)")
            proc, log_fh, used_ngl, used_n_ctx, init_ms = _launch_server_with_fallback(
                llama_server_bin=llama_server_bin,
                model_path=model_path,
                spec=eff_spec,
                env=env,
                server_log=server_log,
                port=port,
                kv_quant=kv_quant,
            )
            gpu_after_init = read_gpu_vram_mb()

        for suite in suites:
            tasks = loaded_suites[suite]
            eff_modes = ["full_skill_md"] if suite == "bfcl" else list(context_modes)
            for cm in eff_modes:
                current_by_id: Dict[str, Dict[str, Any]] = {}
                stage_new_attempts: Dict[str, int] = {}
                stage_recoveries: Dict[str, int] = {}
                stage_skipped: Dict[str, int] = {}
                stages_completed: List[str] = []
                t_cell0 = time.perf_counter()

                for st_idx, stage in enumerate(adaptive_stages):
                    if stage == "think" and thinking_mode == "none":
                        prev_fail = sum(1 for r in current_by_id.values() if not r.get("acceptable"))
                        stage_new_attempts[stage] = 0
                        stage_recoveries[stage] = 0
                        stage_skipped[stage] = prev_fail
                        _log(f"[COLAB:{suite}:{model_key}:{cm}:{stage}] SKIPPED (thinking_mode=none; {prev_fail} unresolved)")
                        continue

                    stages_completed.append(stage)
                    ckpt_path = out_dir / "checkpoints" / f"{suite}__{model_key}__{cm}__{stage}{tag_suffix}.jsonl"
                    ckpt_done = _adaptive_ckpt_load(ckpt_path) if resume else {}

                    new_attempts = 0
                    recoveries = 0
                    next_by_id: Dict[str, Dict[str, Any]] = {}
                    t_stage0 = time.perf_counter()

                    for idx, task in enumerate(tasks, 1):
                        tid = str(task.get("id") or task.get("task_id") or f"task_{idx}")
                        prev_rec = current_by_id.get(tid)
                        if st_idx > 0 and prev_rec is not None and bool(prev_rec.get("acceptable")):
                            carried = dict(prev_rec)
                            carried["carried_from_stage"] = prev_rec.get("resolved_at_stage") or prev_rec.get("stage")
                            next_by_id[tid] = carried
                            continue

                        new_attempts += 1
                        cached = ckpt_done.get(tid)
                        if cached is not None:
                            rec_stage = cached
                        else:
                            rec_stage = _execute_colab_adaptive_task(
                                suite=suite,
                                task=task,
                                context_mode=cm,
                                model_key=model_key,
                                spec=eff_spec,
                                base_url=base_url,
                                stage=stage,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                query_fn=query_fn,
                            )
                            _adaptive_ckpt_append(ckpt_path, rec_stage)

                        merged = _merge_attempt_metrics(prev_rec, rec_stage, stage)
                        if merged.get("acceptable") and (prev_rec is None or not prev_rec.get("acceptable")):
                            recoveries += 1
                        next_by_id[tid] = merged

                        if new_attempts <= 3 or new_attempts % 10 == 0 or not merged["acceptable"] or (st_idx > 0 and merged["acceptable"]):
                            _log(
                                f"[COLAB:{suite}:{model_key}:{cm}:{stage}] [{idx:03d}/{len(tasks):03d}] "
                                f"{tid:<24} -> {merged['status']:<18} | acc={merged['acceptable']} "
                                f"| tok={merged['prompt_tokens']}+{merged['answer_tokens']}(th={merged['thoughts_tokens']}) "
                                f"| {merged['api_wall_ms']:.0f}ms"
                            )

                    current_by_id = next_by_id
                    stage_new_attempts[stage] = new_attempts
                    stage_recoveries[stage] = recoveries
                    stage_skipped[stage] = 0

                    ordered = [current_by_id[str(t.get("id") or t.get("task_id") or f"task_{i}")] for i, t in enumerate(tasks, 1)]
                    run_summary = compute_run_summary(ordered, {"init_ms": init_ms}, time.perf_counter() - t_stage0)
                    esc_summary = _compute_escalation_summary(
                        ordered,
                        stages_run=stages_completed,
                        stage_new_attempts=stage_new_attempts,
                        stage_recoveries=stage_recoveries,
                        stage_skipped_tasks=stage_skipped,
                    )

                    suite_dir = out_dir / suite
                    suite_dir.mkdir(parents=True, exist_ok=True)
                    out_p = suite_dir / f"results_{suite}_{model_key}_{cm}_s{st_idx}_{stage}{tag_suffix}.json"
                    payload = {
                        "schema_version": "strata_cloud_bench_0.2",
                        "suite": suite,
                        "model_key": model_key,
                        "model_id": f"{model_key}_{cm}_{stage}",
                        "model_display": f"{eff_spec['display']} [{cm} | <= {stage}]",
                        "provider": "colab_t4_llama_server",
                        "family": str(eff_spec.get("family") or "Colab-GGUF"),
                        "params_b": eff_spec.get("params_b"),
                        "active_params_b": eff_spec.get("active_params_b"),
                        "quant": eff_spec.get("quant"),
                        "quant_note": str(eff_spec.get("quant_note") or ""),
                        "context_mode": cm,
                        "stage_index": st_idx,
                        "stage": stage,
                        "stages_completed": list(stages_completed),
                        "temperature": float(temperature),
                        "max_tokens": max_tokens,
                        "init": {
                            "download_ms": dl_ms,
                            "init_ms": init_ms,
                            "used_ngl": used_ngl,
                            "n_ctx": used_n_ctx,
                            "kv_quant": bool(kv_quant),
                            "mem_before": mem_before,
                            "gpu_before": gpu_before,
                            "gpu_after_init": gpu_after_init,
                        },
                        "cell_elapsed_s": round(time.perf_counter() - t_cell0, 3),
                        "run_summary": run_summary,
                        "escalation_summary": esc_summary,
                        "records": ordered,
                    }
                    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                    out_paths.append(out_p)
                    _log(
                        f"[COLAB][Saved] {out_p} -> acc={esc_summary['cumulative_acceptable']}/{esc_summary['n_tasks']} "
                        f"({100.0 * esc_summary['cumulative_acceptable_rate']:.1f}%) | new={new_attempts} | recovered={recoveries}"
                    )
                    if esc_summary["cumulative_acceptable"] == esc_summary["n_tasks"]:
                        _log(f"[COLAB:{suite}:{model_key}:{cm}] 100% acceptable at stage '{stage}'; stopping escalation.")
                        break
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        if log_fh is not None:
            log_fh.close()
        if cleanup_cache and model_cache.exists():
            shutil.rmtree(model_cache, ignore_errors=True)
            _log(f"[COLAB] Freed disk cache: {model_cache}")

    return out_paths


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="STRATA Colab T4 Multi-Model Benchmark Runner")
    ap.add_argument(
        "--models",
        nargs="+",
        default=list(COLAB_MODEL_REGISTRY.keys()),
        choices=list(COLAB_MODEL_REGISTRY.keys()),
        help="Model keys to evaluate sequentially",
    )
    ap.add_argument(
        "--suite",
        default="v2_expanded",
        help=(
            "Suite group from benchmarks/suites.py "
            "(v2_expanded, v2_full, v2_nl_core, v2_unseen, v2_haystack, v2_wrong_domain, v2_domain_spec, "
            "core8, cryopulse, core9, aetheris, stress, all)"
        ),
    )
    ap.add_argument(
        "--context-mode",
        choices=list(VALID_CONTEXT_MODES),
        default="skill_md",
        help="Prompt baseline arm: pure (no .md docs), skill_md (loaded domain_set docs), skill_md_haystack (15-domain noise)",
    )
    ap.add_argument(
        "--context-modes",
        nargs="+",
        choices=list(VALID_CONTEXT_MODES),
        default=None,
        help="Multiple context arms for --sweep-grid (defaults to --context-mode)",
    )
    ap.add_argument(
        "--haystack-chars",
        type=_positive_int,
        default=18000,
        help="Character budget for multi-domain SKILL.md catalog (positive int)",
    )
    ap.add_argument(
        "--full-haystack",
        action="store_true",
        help="Include every cell in all loaded domain trees without truncation",
    )
    ap.add_argument("--llama-server", default="llama-server", help="Path to llama-server CUDA binary")
    ap.add_argument("--cache-dir", default="/content/hf_gguf_cache", help="Directory for GGUF downloads")
    ap.add_argument("--out-dir", default="test_logs/colab_bench", help="Output directory for result JSONs")
    ap.add_argument("--port", type=_positive_int, default=8091)
    ap.add_argument("--cleanup-cache", action="store_true", help="Delete GGUF file after each model finishes")
    ap.add_argument("--resume", action="store_true", help="Skip completed tasks/cells whose output JSON already exists")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for single-arm runs")
    ap.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable thinking/set low reasoning effort for single-arm runs",
    )
    ap.add_argument(
        "--no-token-limit",
        action="store_true",
        help="Omit max_tokens from llama-server requests (generate up to n_ctx)",
    )
    ap.add_argument(
        "--kv-quant",
        action="store_true",
        help="Enable -fa on -ctk q8_0 -ctv q8_0 when launching llama-server",
    )
    ap.add_argument(
        "--sweep-grid",
        action="store_true",
        help="Evaluate a decoding factorial grid per loaded model before unloading",
    )
    ap.add_argument("--temperatures", nargs="+", type=float, default=[0.0, 1.0], help="Temperatures for --sweep-grid")
    ap.add_argument(
        "--thinking-modes",
        nargs="+",
        choices=["on", "off"],
        default=["on", "off"],
        help="Thinking toggles for --sweep-grid",
    )
    ap.add_argument(
        "--token-limits",
        nargs="+",
        default=["4096", "unlimited"],
        help="Token limits for --sweep-grid (int or 'unlimited')",
    )
    ap.add_argument(
        "--n-ctx",
        type=_positive_int,
        default=None,
        help="Override model context size (-c) for all launched servers (positive int)",
    )
    ap.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=None,
        help="Override per-request max completion tokens (positive int)",
    )
    ap.add_argument(
        "--react-turns",
        type=_positive_int,
        default=1,
        help="Max execution/compiler feedback turns per synthesis task (1 = single-shot)",
    )
    ap.add_argument(
        "--adaptive-stages",
        nargs="+",
        choices=["nothink", "think", "react"],
        default=None,
        help="Run adaptive failure-triggered cascade across --suites (e.g. --adaptive-stages nothink think).",
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        choices=list(VALID_SUITES),
        default=None,
        help="Benchmark suites for --adaptive-stages mode (defaults to all 4 suites).",
    )
    ap.add_argument("--bfcl-per-split", type=int, default=40)
    ap.add_argument("--bcb-max-tasks", type=int, default=40)
    ap.add_argument("--ds1000-per-lib", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on tasks per suite.")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--list-models", action="store_true", help="Print Colab model registry + quant parity notes.")
    ap.add_argument("--aggregate-only", action="store_true", help="Aggregate existing outputs in --out-dir.")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.list_models:
        print("Colab T4 Model Registry (local SLM parity reference: Q4_K_M):")
        for k, s in COLAB_MODEL_REGISTRY.items():
            print(
                f"  - {k:<20} | quant={s['quant']:<10} | active={s['active_params_b']}/{s['params_b']}B "
                f"| high_mem={str(bool(s.get('requires_high_mem'))):<5} | {s['quant_note']}"
            )
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        sj, sm = aggregate_cloud_results(out_dir)
        _log(f"[COLAB] Aggregated summary -> {sj} and {sm}")
        return

    cache_dir = Path(args.cache_dir)
    ctx_modes = list(args.context_modes) if args.context_modes else [args.context_mode]
    env = verify_llama_server(args.llama_server)
    failures: List[str] = []

    if args.adaptive_stages:
        suites = list(args.suites) if args.suites else list(VALID_SUITES)
        eff_max_tok = None if args.no_token_limit else args.max_tokens
        _log(
            f"[COLAB][ADAPTIVE] Suites={suites} | Contexts={ctx_modes} | Stages={args.adaptive_stages} "
            f"| max_tokens={eff_max_tok} | Models={args.models}"
        )
        for mkey in args.models:
            try:
                run_colab_adaptive_model(
                    model_key=mkey,
                    spec=COLAB_MODEL_REGISTRY[mkey],
                    suites=suites,
                    context_modes=ctx_modes,
                    adaptive_stages=list(args.adaptive_stages),
                    llama_server_bin=args.llama_server,
                    env=env,
                    cache_dir=cache_dir,
                    out_dir=out_dir,
                    port=args.port,
                    cleanup_cache=args.cleanup_cache,
                    n_ctx_override=args.n_ctx,
                    kv_quant=bool(args.kv_quant),
                    temperature=float(args.temperature),
                    max_tokens=eff_max_tok,
                    resume=bool(args.resume),
                    run_tag=str(args.run_tag or ""),
                    bfcl_per_split=int(args.bfcl_per_split),
                    bcb_max_tasks=int(args.bcb_max_tasks),
                    ds1000_per_lib=int(args.ds1000_per_lib),
                    limit=args.limit,
                )
            except Exception as exc:
                _log(f"[COLAB][ERROR] Adaptive run '{mkey}' failed: {exc}")
                traceback.print_exc()
                failures.append(mkey)
        sj, sm = aggregate_cloud_results(out_dir)
        _log(f"[COLAB] Aggregated summary -> {sj} and {sm}")
        if failures:
            _log(f"\n[COLAB] Completed with failures on: {failures}")
            sys.exit(1)
        _log("\n[COLAB] All requested adaptive Colab models finished cleanly!")
        return

    tasks = get_suite_tasks(args.suite)
    _log(
        f"[COLAB] Suite='{args.suite}' ({len(tasks)} tasks) | Contexts={ctx_modes} "
        f"| Turns={args.react_turns} | Sweep={args.sweep_grid} | Models={args.models}"
    )

    if args.sweep_grid:
        parsed_limits = _parse_token_limits(args.token_limits)
        for mkey in args.models:
            try:
                run_model_sweep_via_server(
                    model_key=mkey,
                    spec=COLAB_MODEL_REGISTRY[mkey],
                    tasks=tasks,
                    llama_server_bin=args.llama_server,
                    env=env,
                    cache_dir=cache_dir,
                    out_dir=out_dir,
                    context_modes=ctx_modes,
                    temperatures=list(args.temperatures),
                    thinking_modes=list(args.thinking_modes),
                    token_limits=parsed_limits,
                    port=args.port,
                    cleanup_cache=args.cleanup_cache,
                    n_ctx_override=args.n_ctx,
                    kv_quant=args.kv_quant,
                    haystack_chars=args.haystack_chars,
                    full_haystack=args.full_haystack,
                    react_turns=args.react_turns,
                    resume=args.resume,
                    use_detailed_tags=True,
                )
            except Exception as exc:
                _log(f"[COLAB][ERROR] Model '{mkey}' sweep failed: {exc}")
                traceback.print_exc()
                failures.append(mkey)
    else:
        for mkey in args.models:
            try:
                run_model_via_server(
                    model_key=mkey,
                    spec=COLAB_MODEL_REGISTRY[mkey],
                    tasks=tasks,
                    llama_server_bin=args.llama_server,
                    env=env,
                    cache_dir=cache_dir,
                    out_dir=out_dir,
                    port=args.port,
                    cleanup_cache=args.cleanup_cache,
                    disable_thinking=args.disable_thinking,
                    max_tokens_override=args.max_tokens,
                    n_ctx_override=args.n_ctx,
                    context_mode=ctx_modes[0],
                    haystack_chars=args.haystack_chars,
                    full_haystack=args.full_haystack,
                    react_turns=args.react_turns,
                    temperature=args.temperature,
                    no_token_limit=args.no_token_limit,
                    kv_quant=args.kv_quant,
                    resume=args.resume,
                )
            except Exception as exc:
                _log(f"[COLAB][ERROR] Model '{mkey}' failed: {exc}")
                traceback.print_exc()
                failures.append(mkey)

    if failures:
        _log(f"\n[COLAB] Completed with failures on: {failures}")
        sys.exit(1)
    _log("\n[COLAB] All requested models finished cleanly!")


if __name__ == "__main__":
    main()
