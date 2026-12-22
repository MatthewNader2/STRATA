"""
Unified Fair Cloud Frontier Benchmark Runner & Adaptive Escalation Harness for STRATA.

Addresses fairness, observability, and experimental methodology across all 4 suites
(`internal_full`, `bfcl`, `bigcodebench`, `ds1000`):
  1. Unlimited output tokens by default (`maxOutputTokens` / `max_tokens` omitted when
     unlimited) while recording exact prompt, reasoning/thought, answer, completion,
     and total token counts plus API latency and tokens/sec.
  2. Rich, non-truncated SKILL.md & nested BFCL tool schemas (matching STRATA's domain/
     codomain/enum/invariant/unit/state visibility, without refusal-baiting open coding suites).
  3. Automatic `.env` credential loading without ever printing or logging secret values.
  4. Family-aware thinking controls (`thinkingBudget` for Gemini 2.5 vs `thinkingLevel` for
     Gemma 4 / Gemini 3, `reasoning` / `thinking` / `reasoning_effort` for OpenRouter gateways)
     and native web search grounding (`google_search` / OpenRouter `web` plugin).
  5. Adaptive failure-triggered escalation (`nothink -> think -> search [-> react]`):
     starts without thinking on every task and escalates only failed tasks so we can
     quantify exact pass/recovery curves and token/latency cost vs STRATA.
  6. Per-task JSONL checkpointing, clean quota handling, and cross-model aggregation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from benchmarks.evaluators import (  # noqa: E402
    MEDIA_FIXTURES_DIR,
    build_react_feedback,
    evaluate_task_response,
    extract_code_clean,
    provision_sandbox_fixtures,
    strip_reasoning_traces,
)
from benchmarks.external_bfcl import (  # noqa: E402
    _build_bfcl_react_feedback,
    build_bfcl_messages,
    evaluate_bfcl_response,
    load_bfcl_v3_tasks,
)
from benchmarks.external_bigcodebench import (  # noqa: E402
    evaluate_bigcodebench_code,
    load_bigcodebench_tasks,
)
from benchmarks.external_ds1000 import (  # noqa: E402
    DEFAULT_LIBS as DS1000_DEFAULT_LIBS,
    evaluate_ds1000_code,
    format_ds1000_solution_for_context,
    load_ds1000_tasks,
)
from benchmarks.openrouter_eval import (  # noqa: E402
    GATEWAY_ENDPOINTS,
    OPENROUTER_MODEL_REGISTRY,
    is_openrouter_daily_quota_error,
)
from benchmarks.process_telemetry import compute_run_summary, sanitize_run_tag  # noqa: E402
from benchmarks.skill_docs import VALID_CONTEXT_MODES, build_messages_for_arm  # noqa: E402
from benchmarks.suites import get_suite_tasks  # noqa: E402

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

VALID_SUITES: Tuple[str, ...] = ("internal_full", "bfcl", "bigcodebench", "ds1000")
VALID_STAGES: Tuple[str, ...] = ("nothink", "think", "search", "react")
TRANSIENT_FAILURE_STATUSES = {"API_ERROR", "RATE_LIMITED", "TIMEOUT"}


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when a remote provider signals daily quota exhaustion or zero balance."""


class RateLimitedRetryExhaustedError(RuntimeError):
    """Raised when transient per-minute throttling persists past retry budget."""


def load_dotenv_if_needed(env_path: Optional[Path] = None) -> Dict[str, bool]:
    """Load `KEY=VALUE` pairs from `.env` into `os.environ` without overwriting existing vars.

    Returns a dictionary mapping `.env` variable names to boolean presence (`True`/`False`).
    Secret values are NEVER returned, printed, or logged.
    """
    target = Path(env_path or (ROOT_DIR / ".env"))
    presence: Dict[str, bool] = {}
    if not target.is_file():
        return presence
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            if val and key not in os.environ:
                os.environ[key] = val
            presence[key] = bool(os.environ.get(key, "").strip())
    return presence


def sanitize_secret(text: str, secret: str) -> str:
    """Redact API keys from error messages and diagnostics."""
    clean = str(text or "")
    if secret:
        clean = clean.replace(secret, "***")
    clean = re.sub(r"(?i)(key|token|authorization)=([^&\s\"']+)", r"\1=***", clean)
    return clean


def _build_cloud_registry() -> Dict[str, Dict[str, Any]]:
    reg: Dict[str, Dict[str, Any]] = {
        "gemini-2.5-flash": {
            "provider": "gemini",
            "model_id": "gemini-2.5-flash",
            "display": "Gemini 2.5 Flash",
            "family": "Gemini-2.5",
            "params_b": None,
            "active_params_b": None,
            "thinking_api": "budget",
            "budget_off": 0,
            "supports_thinking": True,
            "supports_search": True,
            "api_key_env": "GEMINI_API_KEY",
        },
        "gemini-2.5-flash-lite": {
            "provider": "gemini",
            "model_id": "gemini-2.5-flash-lite",
            "display": "Gemini 2.5 Flash-Lite",
            "family": "Gemini-2.5",
            "params_b": None,
            "active_params_b": None,
            "thinking_api": "budget",
            "budget_off": 0,
            "supports_thinking": True,
            "supports_search": True,
            "api_key_env": "GEMINI_API_KEY",
        },
        "gemini-2.5-pro": {
            "provider": "gemini",
            "model_id": "gemini-2.5-pro",
            "display": "Gemini 2.5 Pro",
            "family": "Gemini-2.5",
            "params_b": None,
            "active_params_b": None,
            "thinking_api": "budget",
            "budget_off": 128,
            "supports_thinking": True,
            "supports_search": True,
            "api_key_env": "GEMINI_API_KEY",
        },
        "gemma-4-31b-it": {
            "provider": "gemini",
            "model_id": "gemma-4-31b-it",
            "display": "Gemma 4 31B IT (Gemini API)",
            "family": "Gemma-4",
            "params_b": 30.7,
            "active_params_b": 30.7,
            "thinking_api": "level",
            "supports_thinking": True,
            "supports_search": False,
            "api_key_env": "GEMINI_API_KEY",
        },
    }
    for key, spec in OPENROUTER_MODEL_REGISTRY.items():
        prov = str(spec.get("provider") or "openrouter")
        gw = GATEWAY_ENDPOINTS.get(prov, GATEWAY_ENDPOINTS["openrouter"])
        reg[key] = {
            "provider": prov,
            "model_id": str(spec["model_id"]),
            "display": str(spec.get("display") or key),
            "family": str(spec.get("family") or prov),
            "params_b": spec.get("params_b"),
            "active_params_b": spec.get("active_params_b"),
            "thinking_style": str(spec.get("thinking_style") or "openrouter_reasoning"),
            "supports_thinking": True,
            "supports_search": (prov == "openrouter"),
            "api_key_env": str(gw.get("default_api_key_env") or "OPENROUTER_API_KEY"),
        }
    return reg


CLOUD_MODEL_REGISTRY: Dict[str, Dict[str, Any]] = _build_cloud_registry()


def resolve_model_spec(model_key: str) -> Tuple[str, Dict[str, Any]]:
    """Resolve either a registry key or custom `<provider>:<model_id>` string."""
    raw = str(model_key or "").strip()
    if raw in CLOUD_MODEL_REGISTRY:
        return raw, dict(CLOUD_MODEL_REGISTRY[raw])
    if ":" in raw and raw.split(":", 1)[0].strip().lower() in ("gemini", "openrouter", "sandbase", "orcarouter", "teamorouter"):
        prov, mid = raw.split(":", 1)
        prov = prov.strip().lower()
        mid = mid.strip()
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{prov}_{mid}").strip("_")
        if prov == "gemini":
            is_gemma_or_g3 = ("gemma-" in mid.lower()) or ("gemini-3" in mid.lower())
            is_pro_25 = "gemini-2.5-pro" in mid.lower()
            return slug, {
                "provider": "gemini",
                "model_id": mid,
                "display": f"{mid} (Gemini API)",
                "family": "Gemini",
                "params_b": None,
                "active_params_b": None,
                "thinking_api": "level" if is_gemma_or_g3 else "budget",
                "budget_off": 128 if is_pro_25 else 0,
                "supports_thinking": True,
                "supports_search": ("gemma-" not in mid.lower()),
                "api_key_env": "GEMINI_API_KEY",
            }
        gw = GATEWAY_ENDPOINTS[prov]
        t_style = "deepseek_thinking" if "deepseek" in mid.lower() else "openrouter_reasoning"
        return slug, {
            "provider": prov,
            "model_id": mid,
            "display": f"{mid} ({prov})",
            "family": prov,
            "params_b": None,
            "active_params_b": None,
            "thinking_style": t_style,
            "supports_thinking": True,
            "supports_search": (prov == "openrouter"),
            "api_key_env": str(gw.get("default_api_key_env") or "OPENROUTER_API_KEY"),
        }
    known = ", ".join(sorted(CLOUD_MODEL_REGISTRY))
    raise KeyError(f"Unknown model {model_key!r}. Choose from [{known}] or use <provider>:<model_id>.")


def _infer_gemini_thinking_api(model_id: str, spec: Optional[Dict[str, Any]] = None) -> str:
    if spec and spec.get("thinking_api") in ("budget", "level"):
        return str(spec["thinking_api"])
    low = str(model_id or "").lower()
    if "gemini-2.5" in low:
        return "budget"
    return "level"


def build_gemini_cloud_payload(
    messages: Sequence[Dict[str, str]],
    *,
    model_id: str = "gemini-2.5-flash",
    spec: Optional[Dict[str, Any]] = None,
    temperature: float = 0.0,
    thinking: bool = False,
    max_tokens: Optional[int] = None,
    search: bool = False,
) -> Dict[str, Any]:
    """Build Gemini API `generateContent` JSON payload with unlimited-token support."""
    sys_parts: List[str] = []
    contents: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role") or "user").strip().lower()
        txt = str(m.get("content") or "")
        if role == "system":
            if txt.strip():
                sys_parts.append(txt)
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": txt}]})
        else:
            contents.append({"role": "user", "parts": [{"text": txt}]})

    t_api = _infer_gemini_thinking_api(model_id, spec)
    if t_api == "budget":
        budget_off = int((spec or {}).get("budget_off", 128 if "2.5-pro" in model_id.lower() else 0))
        thinking_cfg: Dict[str, Any] = {
            "thinkingBudget": -1 if thinking else budget_off,
        }
        if thinking:
            thinking_cfg["includeThoughts"] = True
    else:
        thinking_cfg = {
            "thinkingLevel": "HIGH" if thinking else "MINIMAL",
        }

    gen_cfg: Dict[str, Any] = {
        "temperature": float(temperature),
        "topP": 0.95,
        "thinkingConfig": thinking_cfg,
    }
    if max_tokens is not None and int(max_tokens) > 0:
        gen_cfg["maxOutputTokens"] = int(max_tokens)

    payload: Dict[str, Any] = {
        "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
        "generationConfig": gen_cfg,
    }
    if sys_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
    if search:
        payload["tools"] = [{"google_search": {}}]
    return payload


def parse_gemini_cloud_response(resp_json: Dict[str, Any]) -> Dict[str, Any]:
    """Parse Gemini API `generateContent` JSON into answer, thoughts, tokens, and search metadata."""
    cands = resp_json.get("candidates") or []
    cand0 = cands[0] if cands and isinstance(cands[0], dict) else {}
    parts = ((cand0.get("content") or {}).get("parts")) or []
    thought_chunks: List[str] = []
    answer_chunks: List[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        txt = str(part.get("text") or "")
        if not txt:
            continue
        if part.get("thought") is True:
            thought_chunks.append(txt)
        else:
            answer_chunks.append(txt)

    thought_text = "\n".join(thought_chunks).strip()
    answer_text = "\n".join(answer_chunks).strip()
    if thought_text:
        raw_reply = f"<think>{thought_text}</think>\n{answer_text}" if answer_text else f"<think>{thought_text}</think>"
    else:
        raw_reply = answer_text

    usage = resp_json.get("usageMetadata") or {}
    pt = int(usage.get("promptTokenCount") or 0)
    tht = int(usage.get("thoughtsTokenCount") or 0)
    cand_tok = int(usage.get("candidatesTokenCount") or 0)
    tt = int(usage.get("totalTokenCount") or (pt + tht + cand_tok))
    # Gemini API `candidatesTokenCount` excludes `thoughtsTokenCount`; total completion = answer + thoughts
    ct = cand_tok + tht
    if tt > pt and ct == 0:
        ct = tt - pt
        cand_tok = max(0, ct - tht)

    gm = cand0.get("groundingMetadata") or {}
    web_queries = list(gm.get("webSearchQueries") or ()) if isinstance(gm, dict) else []
    grounding_chunks = list(gm.get("groundingChunks") or ()) if isinstance(gm, dict) else []

    return {
        "raw_reply": raw_reply,
        "answer_text": answer_text,
        "thought_text": thought_text,
        "prompt_tokens": pt,
        "thoughts_tokens": tht,
        "answer_tokens": cand_tok,
        "completion_tokens": ct,
        "total_tokens": tt,
        "finish_reason": str(cand0.get("finishReason") or "UNKNOWN"),
        "web_search_queries": web_queries,
        "grounding_chunks_count": len(grounding_chunks),
    }


def build_openai_cloud_payload(
    messages: Sequence[Dict[str, str]],
    *,
    model_id: str,
    provider: str = "openrouter",
    thinking_style: str = "openrouter_reasoning",
    temperature: float = 0.0,
    thinking: bool = False,
    max_tokens: Optional[int] = None,
    search: bool = False,
) -> Dict[str, Any]:
    """Build OpenRouter / OpenAI-compatible payload with thinking + optional web search."""
    payload: Dict[str, Any] = {
        "model": str(model_id),
        "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
        "temperature": float(temperature),
        "top_p": 0.95,
    }
    if thinking_style == "deepseek_thinking":
        payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
    elif thinking_style == "reasoning_effort":
        payload["reasoning_effort"] = "high" if thinking else "none"
    else:
        payload["reasoning"] = {"enabled": bool(thinking)}
    if max_tokens is not None and int(max_tokens) > 0:
        payload["max_tokens"] = int(max_tokens)
    if search and provider == "openrouter":
        payload["plugins"] = [{"id": "web"}]
    return payload


def parse_openai_cloud_response(resp_json: Dict[str, Any]) -> Dict[str, Any]:
    """Parse OpenAI-compatible gateway response into answer, thoughts, and exact token split."""
    choices = resp_json.get("choices") or []
    ch0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = ch0.get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning_txt = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()

    if not reasoning_txt:
        # Handle inline <think>...</think> if upstream gateway did not separate reasoning field
        m_th = re.search(r"<think>(.*?)</think>", content, flags=re.DOTALL | re.IGNORECASE)
        if m_th:
            reasoning_txt = m_th.group(1).strip()
            content_clean = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        else:
            content_clean = content
    else:
        content_clean = strip_reasoning_traces(content) or content

    if reasoning_txt:
        raw_reply = f"<think>{reasoning_txt}</think>\n{content_clean}" if content_clean else f"<think>{reasoning_txt}</think>"
    else:
        raw_reply = content_clean

    usage = resp_json.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    tht = int(details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
    ant = max(0, ct - tht) if ct >= tht else 0
    tt = int(usage.get("total_tokens") or (pt + ct))

    annotations = msg.get("annotations") or []
    url_cits = [a for a in annotations if isinstance(a, dict) and a.get("type") == "url_citation"]

    return {
        "raw_reply": raw_reply,
        "answer_text": content_clean,
        "thought_text": reasoning_txt,
        "prompt_tokens": pt,
        "thoughts_tokens": tht,
        "answer_tokens": ant,
        "completion_tokens": ct,
        "total_tokens": tt,
        "finish_reason": str(ch0.get("finish_reason") or "unknown"),
        "web_search_queries": [],
        "grounding_chunks_count": len(url_cits),
    }


def _is_gemini_daily_quota_error(http_code: int, body: str) -> bool:
    low = str(body or "").lower()
    if http_code == 402:
        return True
    if any(k in low for k in ("perminute", "per_minute", "per minute", "requestsperminute", "tokensperminute")):
        return False
    if http_code == 429 and any(k in low for k in ("perday", "per_day", "per day", "daily", "requestsperday", "tokensperday")):
        return True
    return "resource_exhausted" in low and ("day" in low or "daily" in low)


def _call_gemini_api(
    messages: Sequence[Dict[str, str]],
    *,
    model_id: str,
    spec: Dict[str, Any],
    api_key: str,
    temperature: float,
    thinking: bool,
    max_tokens: Optional[int],
    search: bool,
    timeout_s: float,
    min_interval_s: float,
    last_req_ts: List[float],
    max_retries: int = 5,
) -> Dict[str, Any]:
    url = f"{GEMINI_API_BASE}/{urllib.parse.quote(model_id, safe='.-_')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
    use_search = bool(search and spec.get("supports_search", True))
    strip_thinking_cfg = False
    adapt_notes: List[str] = []

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        payload = build_gemini_cloud_payload(
            messages,
            model_id=model_id,
            spec=spec,
            temperature=temperature,
            thinking=thinking,
            max_tokens=max_tokens,
            search=use_search,
        )
        if strip_thinking_cfg:
            payload["generationConfig"].pop("thinkingConfig", None)

        wait_gap = float(min_interval_s) - (time.monotonic() - last_req_ts[0])
        if wait_gap > 0:
            time.sleep(wait_gap)

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            last_req_ts[0] = time.monotonic()
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            api_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            parsed = parse_gemini_cloud_response(raw)
            parsed["api_wall_ms"] = api_ms
            parsed["adapt_notes"] = adapt_notes
            parsed["search_active"] = use_search
            return parsed
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = str(exc)
            clean_body = sanitize_secret(body, api_key)
            low = clean_body.lower()
            if _is_gemini_daily_quota_error(exc.code, clean_body):
                raise DailyQuotaExhaustedError(f"Gemini HTTP {exc.code}: {clean_body[:240]}") from exc
            if exc.code == 400:
                if use_search and ("google_search" in low or "tools" in low or "search" in low):
                    use_search = False
                    adapt_notes.append("search_disabled_400")
                    continue
                if not strip_thinking_cfg and ("thinking" in low):
                    strip_thinking_cfg = True
                    adapt_notes.append("thinking_cfg_stripped_400")
                    continue
                raise RuntimeError(f"Gemini HTTP 400: {clean_body[:300]}") from exc
            if exc.code in (429, 500, 502, 503, 504):
                if attempt > max_retries:
                    raise RateLimitedRetryExhaustedError(f"Gemini HTTP {exc.code}: {clean_body[:240]}") from exc
                backoff = min(45.0, float(2 ** attempt))
                time.sleep(backoff)
                continue
            raise RuntimeError(f"Gemini HTTP {exc.code}: {clean_body[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt > max_retries:
                raise RateLimitedRetryExhaustedError(f"Gemini network error: {sanitize_secret(str(exc), api_key)}") from exc
            time.sleep(min(20.0, float(2 ** attempt)))

    raise RateLimitedRetryExhaustedError("Gemini retry budget exhausted")


def _call_openai_gateway_api(
    messages: Sequence[Dict[str, str]],
    *,
    provider: str,
    model_id: str,
    thinking_style: str,
    api_key: str,
    temperature: float,
    thinking: bool,
    max_tokens: Optional[int],
    search: bool,
    supports_search: bool,
    timeout_s: float,
    min_interval_s: float,
    last_req_ts: List[float],
    max_retries: int = 5,
) -> Dict[str, Any]:
    gw = GATEWAY_ENDPOINTS.get(provider, GATEWAY_ENDPOINTS["openrouter"])
    url = str(gw["chat_url"])
    use_search = bool(search and supports_search)
    strip_reasoning_field = False
    adapt_notes: List[str] = []

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        payload = build_openai_cloud_payload(
            messages,
            model_id=model_id,
            provider=provider,
            thinking_style=thinking_style,
            temperature=temperature,
            thinking=thinking,
            max_tokens=max_tokens,
            search=use_search,
        )
        if strip_reasoning_field:
            for k in ("reasoning", "thinking", "reasoning_effort"):
                payload.pop(k, None)

        wait_gap = float(min_interval_s) - (time.monotonic() - last_req_ts[0])
        if wait_gap > 0:
            time.sleep(wait_gap)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/strata-eval",
            "X-Title": "STRATA-Cloud-Eval",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            last_req_ts[0] = time.monotonic()
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            api_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            parsed = parse_openai_cloud_response(raw)
            parsed["api_wall_ms"] = api_ms
            parsed["adapt_notes"] = adapt_notes
            parsed["search_active"] = use_search
            return parsed
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = str(exc)
            clean_body = sanitize_secret(body, api_key)
            low = clean_body.lower()
            if is_openrouter_daily_quota_error(exc.code, clean_body):
                raise DailyQuotaExhaustedError(f"{provider} HTTP {exc.code}: {clean_body[:240]}") from exc
            if exc.code == 400:
                if use_search and ("plugin" in low or "web" in low):
                    use_search = False
                    adapt_notes.append("search_disabled_400")
                    continue
                if not strip_reasoning_field and any(k in low for k in ("reasoning", "thinking", "unsupported")):
                    strip_reasoning_field = True
                    adapt_notes.append("thinking_cfg_stripped_400")
                    continue
                raise RuntimeError(f"{provider} HTTP 400: {clean_body[:300]}") from exc
            if exc.code in (429, 500, 502, 503, 504):
                if attempt > max_retries:
                    raise RateLimitedRetryExhaustedError(f"{provider} HTTP {exc.code}: {clean_body[:240]}") from exc
                backoff = min(45.0, float(2 ** attempt))
                time.sleep(backoff)
                continue
            raise RuntimeError(f"{provider} HTTP {exc.code}: {clean_body[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt > max_retries:
                raise RateLimitedRetryExhaustedError(f"{provider} network error: {sanitize_secret(str(exc), api_key)}") from exc
            time.sleep(min(20.0, float(2 ** attempt)))

    raise RateLimitedRetryExhaustedError(f"{provider} retry budget exhausted")


def call_cloud_model(
    messages: Sequence[Dict[str, str]],
    *,
    spec: Dict[str, Any],
    api_key: str,
    temperature: float,
    thinking: bool,
    max_tokens: Optional[int],
    search: bool,
    timeout_s: float,
    min_interval_s: float,
    last_req_ts: List[float],
) -> Dict[str, Any]:
    """Unified dispatcher for Gemini direct API and OpenAI-compatible gateways."""
    provider = str(spec["provider"])
    if provider == "gemini":
        return _call_gemini_api(
            messages,
            model_id=str(spec["model_id"]),
            spec=spec,
            api_key=api_key,
            temperature=temperature,
            thinking=thinking,
            max_tokens=max_tokens,
            search=search,
            timeout_s=timeout_s,
            min_interval_s=min_interval_s,
            last_req_ts=last_req_ts,
        )
    return _call_openai_gateway_api(
        messages,
        provider=provider,
        model_id=str(spec["model_id"]),
        thinking_style=str(spec.get("thinking_style") or "openrouter_reasoning"),
        api_key=api_key,
        temperature=temperature,
        thinking=thinking,
        max_tokens=max_tokens,
        search=search,
        supports_search=bool(spec.get("supports_search", provider == "openrouter")),
        timeout_s=timeout_s,
        min_interval_s=min_interval_s,
        last_req_ts=last_req_ts,
    )


def load_suite_tasks(
    suite: str,
    *,
    bfcl_per_split: int = 40,
    bcb_max_tasks: int = 40,
    bcb_filter: str = "basis_complete",
    ds1000_per_lib: int = 10,
    ds1000_filter: str = "basis_complete",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load standardized benchmark tasks for one of the 4 STRATA suites."""
    if suite == "internal_full":
        tasks = list(get_suite_tasks("internal_full"))
    elif suite == "bfcl":
        tasks = list(load_bfcl_v3_tasks(per_split=int(bfcl_per_split), splits=("simple", "multiple", "irrelevance")))
    elif suite == "bigcodebench":
        tasks = list(load_bigcodebench_tasks(max_tasks=int(bcb_max_tasks), filter_mode=str(bcb_filter)))
    elif suite == "ds1000":
        tasks = list(load_ds1000_tasks(per_lib=int(ds1000_per_lib), libs=DS1000_DEFAULT_LIBS, filter_mode=str(ds1000_filter)))
    else:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {VALID_SUITES}")
    if limit is not None and int(limit) > 0:
        return tasks[: int(limit)]
    return tasks


def build_messages_for_suite(
    suite: str,
    task: Dict[str, Any],
    *,
    context_mode: str,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Build suite-appropriate chat messages without truncation or cross-suite refusal bias."""
    if suite == "bfcl":
        msgs = build_bfcl_messages(task)
        meta = {
            "context_mode": "bfcl_tools",
            "domain_set": str(task.get("split") or "bfcl"),
            "modules": [],
            "ops_documented": len(task.get("functions") or ()),
            "total_universe_morphisms": len(task.get("functions") or ()),
            "chars": sum(len(m["content"]) for m in msgs),
            "haystack": False,
            "truncated": False,
        }
        return msgs, meta

    return build_messages_for_arm(
        task,
        context_mode=context_mode,
        max_distractor_chars=None if context_mode == "full_skill_md" else 18000,
        full_haystack=(context_mode == "full_skill_md"),
        suite=suite,
    )


def evaluate_suite_reply(
    suite: str,
    task: Dict[str, Any],
    *,
    raw_reply: str,
    answer_text: str,
    timeout: float = 45.0,
) -> Tuple[str, Dict[str, Any]]:
    """Extract code from the final answer and run the official suite evaluator."""
    src_for_code = answer_text.strip() or strip_reasoning_traces(raw_reply)
    code = extract_code_clean(src_for_code)

    if suite == "internal_full":
        provision_sandbox_fixtures(MEDIA_FIXTURES_DIR)
        ev = evaluate_task_response(raw_reply, code, task, timeout=float(timeout))
        return code, ev
    if suite == "bfcl":
        ev = evaluate_bfcl_response(raw_reply, code, task)
        return code, ev
    if suite == "bigcodebench":
        ev = evaluate_bigcodebench_code(code, task, timeout=min(30.0, float(timeout)))
        return code, ev
    if suite == "ds1000":
        formatted = format_ds1000_solution_for_context(code, str(task.get("prompt") or "")) if code else ""
        ev = evaluate_ds1000_code(formatted, task, timeout=min(30.0, float(timeout)))
        return formatted, ev
    raise ValueError(f"Unknown suite {suite!r}")


def _build_react_repair_prompt(
    suite: str,
    code: str,
    ev: Dict[str, Any],
    task: Dict[str, Any],
) -> Optional[str]:
    if suite == "internal_full":
        return build_react_feedback(code, ev, task)
    if suite == "bfcl":
        return _build_bfcl_react_feedback(code, ev, task)
    if ev.get("acceptable"):
        return None
    status = str(ev.get("status") or "FAILED")
    detail = str(ev.get("detail") or "Execution or test assertion failed.")[:1200]
    if status == "NO_CODE" or not str(code or "").strip():
        return (
            "No valid ```python ... ``` block was found in your previous response. "
            "Emit ONLY a complete Python solution inside a single ```python code block."
        )
    return (
        f"Your previous Python solution failed verification ({status}):\n"
        f"{detail}\n"
        "Fix the root cause and reply with a single corrected ```python ... ``` block."
    )


def _checkpoint_load(ckpt_path: Path) -> Dict[str, Dict[str, Any]]:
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
        if tid:
            done[tid] = rec
    return done


def _checkpoint_append(ckpt_path: Path, record: Dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _stage_params(stage: str) -> Dict[str, Any]:
    if stage == "nothink":
        return {"thinking": False, "search": False, "react": False}
    if stage == "think":
        return {"thinking": True, "search": False, "react": False}
    if stage == "search":
        return {"thinking": True, "search": True, "react": False}
    if stage == "react":
        return {"thinking": True, "search": False, "react": True}
    raise ValueError(f"Unknown stage {stage!r}; expected one of {VALID_STAGES}")


def _task_needs_retry_from_ckpt(rec: Optional[Dict[str, Any]]) -> bool:
    if rec is None:
        return True
    return str(rec.get("status") or "") in TRANSIENT_FAILURE_STATUSES


def _merge_attempt_metrics(prev_record: Optional[Dict[str, Any]], new_record: Dict[str, Any], stage: str) -> Dict[str, Any]:
    """Attach attempt history and cumulative escalation totals without losing single-stage tokens."""
    history: List[Dict[str, Any]] = []
    if prev_record:
        history.extend(list(prev_record.get("attempt_history") or ()))
    this_attempt = {
        "stage": stage,
        "status": new_record.get("status"),
        "passed": bool(new_record.get("passed")),
        "acceptable": bool(new_record.get("acceptable")),
        "thinking": bool(new_record.get("thinking")),
        "search": bool(new_record.get("search")),
        "prompt_tokens": int(new_record.get("prompt_tokens") or 0),
        "thoughts_tokens": int(new_record.get("thoughts_tokens") or 0),
        "answer_tokens": int(new_record.get("answer_tokens") or 0),
        "completion_tokens": int(new_record.get("completion_tokens") or 0),
        "total_tokens": int(new_record.get("total_tokens") or 0),
        "wall_ms": float(new_record.get("wall_ms") or 0.0),
    }
    history.append(this_attempt)
    out = dict(new_record)
    out["attempt_history"] = history
    out["escalation_attempts"] = len(history)
    out["resolved_at_stage"] = stage if out.get("acceptable") else None
    out["cumulative_prompt_tokens"] = sum(int(h["prompt_tokens"]) for h in history)
    out["cumulative_thoughts_tokens"] = sum(int(h["thoughts_tokens"]) for h in history)
    out["cumulative_answer_tokens"] = sum(int(h["answer_tokens"]) for h in history)
    out["cumulative_completion_tokens"] = sum(int(h["completion_tokens"]) for h in history)
    out["cumulative_total_tokens"] = sum(int(h["total_tokens"]) for h in history)
    out["cumulative_wall_ms"] = round(sum(float(h["wall_ms"]) for h in history), 2)
    return out


def _execute_single_task(
    *,
    suite: str,
    task: Dict[str, Any],
    context_mode: str,
    model_key: str,
    spec: Dict[str, Any],
    api_key: str,
    stage: str,
    temperature: float,
    max_tokens: Optional[int],
    timeout_s: float,
    min_interval_s: float,
    last_req_ts: List[float],
    call_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:
    sparams = _stage_params(stage)
    thinking = bool(sparams["thinking"])
    search = bool(sparams["search"])
    use_react = bool(sparams["react"])

    messages, ctx_meta = build_messages_for_suite(suite, task, context_mode=context_mode)
    t0 = time.perf_counter()

    tot_pt = 0
    tot_tht = 0
    tot_ans = 0
    tot_ct = 0
    tot_all = 0
    tot_api_ms = 0.0
    llm_calls = 0
    raw_reply = ""
    answer_text = ""
    thought_text = ""
    code = ""
    ev: Dict[str, Any] = {}
    adapt_notes: List[str] = []
    search_active = False
    web_queries: List[str] = []
    grounding_chunks = 0
    finish_reason = "unknown"

    try:
        resp = call_fn(
            messages,
            spec=spec,
            api_key=api_key,
            temperature=temperature,
            thinking=thinking,
            max_tokens=max_tokens,
            search=search,
            timeout_s=timeout_s,
            min_interval_s=min_interval_s,
            last_req_ts=last_req_ts,
        )
        llm_calls += 1
        tot_pt += int(resp.get("prompt_tokens") or 0)
        tot_tht += int(resp.get("thoughts_tokens") or 0)
        tot_ans += int(resp.get("answer_tokens") or 0)
        tot_ct += int(resp.get("completion_tokens") or 0)
        tot_all += int(resp.get("total_tokens") or 0)
        tot_api_ms += float(resp.get("api_wall_ms") or 0.0)
        raw_reply = str(resp.get("raw_reply") or "")
        answer_text = str(resp.get("answer_text") or "")
        thought_text = str(resp.get("thought_text") or "")
        finish_reason = str(resp.get("finish_reason") or "unknown")
        adapt_notes.extend(list(resp.get("adapt_notes") or ()))
        search_active = bool(resp.get("search_active", False))
        web_queries = list(resp.get("web_search_queries") or ())
        grounding_chunks = int(resp.get("grounding_chunks_count") or 0)

        code, ev = evaluate_suite_reply(
            suite,
            task,
            raw_reply=raw_reply,
            answer_text=answer_text,
            timeout=min(45.0, float(timeout_s)),
        )

        if use_react and not ev.get("acceptable"):
            fb = _build_react_repair_prompt(suite, code, ev, task)
            if fb:
                react_msgs = list(messages) + [
                    {"role": "assistant", "content": answer_text or raw_reply},
                    {"role": "user", "content": fb},
                ]
                resp2 = call_fn(
                    react_msgs,
                    spec=spec,
                    api_key=api_key,
                    temperature=temperature,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    search=False,
                    timeout_s=timeout_s,
                    min_interval_s=min_interval_s,
                    last_req_ts=last_req_ts,
                )
                llm_calls += 1
                tot_pt += int(resp2.get("prompt_tokens") or 0)
                tot_tht += int(resp2.get("thoughts_tokens") or 0)
                tot_ans += int(resp2.get("answer_tokens") or 0)
                tot_ct += int(resp2.get("completion_tokens") or 0)
                tot_all += int(resp2.get("total_tokens") or 0)
                tot_api_ms += float(resp2.get("api_wall_ms") or 0.0)
                raw_reply = str(resp2.get("raw_reply") or "")
                answer_text = str(resp2.get("answer_text") or "")
                thought_text = str(resp2.get("thought_text") or "")
                finish_reason = str(resp2.get("finish_reason") or finish_reason)
                code, ev = evaluate_suite_reply(
                    suite,
                    task,
                    raw_reply=raw_reply,
                    answer_text=answer_text,
                    timeout=min(45.0, float(timeout_s)),
                )
    except DailyQuotaExhaustedError:
        raise
    except RateLimitedRetryExhaustedError as exc:
        ev = {"status": "RATE_LIMITED", "passed": False, "acceptable": False, "detail": sanitize_secret(str(exc), api_key)}
    except Exception as exc:
        ev = {"status": "API_ERROR", "passed": False, "acceptable": False, "detail": sanitize_secret(str(exc), api_key)}

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    api_ms_r = round(tot_api_ms, 2)
    tps = round(tot_ct / (api_ms_r / 1000.0), 2) if (api_ms_r > 0 and tot_ct > 0) else 0.0
    task_id = str(task.get("task_id") or task.get("id") or "")

    return {
        "suite": suite,
        "arm": f"cloud_{context_mode}_{stage}",
        "model_key": model_key,
        "model_id": str(spec["model_id"]),
        "model_display": str(spec["display"]),
        "provider": str(spec["provider"]),
        "family": str(spec.get("family") or spec["provider"]),
        "params_b": spec.get("params_b"),
        "active_params_b": spec.get("active_params_b"),
        "context_mode": context_mode,
        "stage": stage,
        "thinking": thinking,
        "search": search,
        "search_active": search_active,
        "adapt_notes": adapt_notes,
        "web_search_queries": web_queries,
        "grounding_chunks_count": grounding_chunks,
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
        "api_wall_ms": api_ms_r,
        "llm_wall_ms": api_ms_r,
        "wall_ms": wall_ms,
        "non_llm_wall_ms": round(max(0.0, wall_ms - api_ms_r), 2),
        "tokens_per_sec": tps,
        "code": code,
        "answer_text": answer_text,
        "thought_text": thought_text,
        "raw_reply": raw_reply,
        "evaluation": ev,
    }


def _compute_escalation_summary(
    cumulative_records: Sequence[Dict[str, Any]],
    *,
    stages_run: Sequence[str],
    stage_new_attempts: Dict[str, int],
    stage_recoveries: Dict[str, int],
    stage_skipped_tasks: Dict[str, int],
) -> Dict[str, Any]:
    n = len(cumulative_records)
    denom = max(1, n)
    acc = sum(1 for r in cumulative_records if r.get("acceptable"))
    pas = sum(1 for r in cumulative_records if r.get("passed"))

    resolved_by_stage: Dict[str, int] = {st: 0 for st in stages_run}
    cum_pt = 0
    cum_tht = 0
    cum_ans = 0
    cum_ct = 0
    cum_all = 0
    cum_wall = 0.0
    for rec in cumulative_records:
        rst = rec.get("resolved_at_stage")
        if rst and rst in resolved_by_stage:
            resolved_by_stage[str(rst)] += 1
        cum_pt += int(rec.get("cumulative_prompt_tokens") or rec.get("prompt_tokens") or 0)
        cum_tht += int(rec.get("cumulative_thoughts_tokens") or rec.get("thoughts_tokens") or 0)
        cum_ans += int(rec.get("cumulative_answer_tokens") or rec.get("answer_tokens") or 0)
        cum_ct += int(rec.get("cumulative_completion_tokens") or rec.get("completion_tokens") or 0)
        cum_all += int(rec.get("cumulative_total_tokens") or rec.get("total_tokens") or 0)
        cum_wall += float(rec.get("cumulative_wall_ms") or rec.get("wall_ms") or 0.0)

    return {
        "n_tasks": n,
        "stages_run": list(stages_run),
        "cumulative_acceptable": acc,
        "cumulative_acceptable_rate": round(acc / denom, 4) if n else 0.0,
        "cumulative_passed": pas,
        "cumulative_pass_rate": round(pas / denom, 4) if n else 0.0,
        "resolved_by_stage": resolved_by_stage,
        "stage_new_attempts": dict(stage_new_attempts),
        "stage_recoveries": dict(stage_recoveries),
        "stage_skipped_tasks": dict(stage_skipped_tasks),
        "cumulative_tokens": {
            "prompt": cum_pt,
            "thoughts": cum_tht,
            "answer": cum_ans,
            "completion": cum_ct,
            "total": cum_all,
            "mean_per_task": round(cum_all / denom, 2) if n else 0.0,
        },
        "cumulative_wall_s": round(cum_wall / 1000.0, 3),
    }


def run_adaptive_escalation_cell(
    *,
    suite: str,
    model_key: str,
    context_mode: str,
    stages: Sequence[str],
    temperature: float,
    max_tokens: Optional[int],
    timeout_s: float,
    min_interval_s: float,
    out_dir: Path,
    run_tag: str = "",
    bfcl_per_split: int = 40,
    bcb_max_tasks: int = 40,
    ds1000_per_lib: int = 10,
    limit: Optional[int] = None,
    resume: bool = True,
    call_fn: Callable[..., Dict[str, Any]] = call_cloud_model,
) -> List[Path]:
    """Run failure-triggered adaptive escalation for one `(suite, model_key, context_mode)` cell."""
    resolved_key, spec = resolve_model_spec(model_key)
    api_key_env = str(spec.get("api_key_env") or "OPENROUTER_API_KEY")
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing environment variable {api_key_env} for model {resolved_key!r}.")

    tasks = load_suite_tasks(
        suite,
        bfcl_per_split=bfcl_per_split,
        bcb_max_tasks=bcb_max_tasks,
        ds1000_per_lib=ds1000_per_lib,
        limit=limit,
    )
    last_req_ts = [0.0]
    out_paths: List[Path] = []

    current_by_id: Dict[str, Dict[str, Any]] = {}
    stage_new_attempts: Dict[str, int] = {}
    stage_recoveries: Dict[str, int] = {}
    stage_skipped_tasks: Dict[str, int] = {}
    stages_completed: List[str] = []

    safe_tag = sanitize_run_tag(run_tag)
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    t_cell0 = time.perf_counter()

    for stage_idx, stage in enumerate(stages):
        sparams = _stage_params(stage)
        # Skip redundant search stage when provider/model does not support web grounding
        if sparams["search"] and not spec.get("supports_search", False):
            prev_failed = sum(1 for r in current_by_id.values() if not r.get("acceptable"))
            stage_new_attempts[stage] = 0
            stage_recoveries[stage] = 0
            stage_skipped_tasks[stage] = prev_failed
            print(
                f"[CLOUD:{suite}:{resolved_key}:{context_mode}:{stage}] "
                f"SKIPPED ({spec['model_id']} does not support web search grounding; {prev_failed} unresolved)"
            )
            continue

        stages_completed.append(stage)
        ckpt_path = out_dir / "checkpoints" / f"{suite}__{resolved_key}__{context_mode}__{stage}{tag_suffix}.jsonl"
        ckpt_records = _checkpoint_load(ckpt_path) if resume else {}

        new_attempts = 0
        recoveries = 0
        next_by_id: Dict[str, Dict[str, Any]] = {}
        t_stage0 = time.perf_counter()

        for idx, task in enumerate(tasks, 1):
            tid = str(task.get("task_id") or task.get("id") or f"task_{idx}")
            prev_rec = current_by_id.get(tid)

            # In stage > 0, already-acceptable tasks are carried forward cleanly without re-calling API
            if stage_idx > 0 and prev_rec is not None and bool(prev_rec.get("acceptable")):
                carried = dict(prev_rec)
                carried["carried_from_stage"] = prev_rec.get("resolved_at_stage") or prev_rec.get("stage")
                next_by_id[tid] = carried
                continue

            new_attempts += 1
            cached = ckpt_records.get(tid)
            if cached is not None and not _task_needs_retry_from_ckpt(cached):
                rec_stage = cached
            else:
                rec_stage = _execute_single_task(
                    suite=suite,
                    task=task,
                    context_mode=context_mode,
                    model_key=resolved_key,
                    spec=spec,
                    api_key=api_key,
                    stage=stage,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                    min_interval_s=min_interval_s,
                    last_req_ts=last_req_ts,
                    call_fn=call_fn,
                )
                _checkpoint_append(ckpt_path, rec_stage)

            merged = _merge_attempt_metrics(prev_rec, rec_stage, stage)
            if merged.get("acceptable") and (prev_rec is None or not prev_rec.get("acceptable")):
                recoveries += 1
            next_by_id[tid] = merged

            if new_attempts <= 3 or new_attempts % 10 == 0 or not merged["acceptable"] or (stage_idx > 0 and merged["acceptable"]):
                print(
                    f"[CLOUD:{suite}:{resolved_key}:{context_mode}:{stage}] "
                    f"[{idx:03d}/{len(tasks):03d}] {tid:<22} -> {merged['status']:<18} "
                    f"| acc={merged['acceptable']} | tok={merged['prompt_tokens']}+{merged['answer_tokens']}(th={merged['thoughts_tokens']}) "
                    f"| {merged['api_wall_ms']:.0f}ms"
                )

        current_by_id = next_by_id
        stage_new_attempts[stage] = new_attempts
        stage_recoveries[stage] = recoveries
        stage_skipped_tasks[stage] = 0

        ordered_records = [current_by_id[str(t.get("task_id") or t.get("id") or f"task_{i}")] for i, t in enumerate(tasks, 1)]
        stage_wall_s = time.perf_counter() - t_stage0
        run_summary = compute_run_summary(ordered_records, {"init_ms": 0.0}, stage_wall_s)
        esc_summary = _compute_escalation_summary(
            ordered_records,
            stages_run=stages_completed,
            stage_new_attempts=stage_new_attempts,
            stage_recoveries=stage_recoveries,
            stage_skipped_tasks=stage_skipped_tasks,
        )

        suite_dir = out_dir / suite
        suite_dir.mkdir(parents=True, exist_ok=True)
        out_path = suite_dir / f"results_{suite}_{resolved_key}_{context_mode}_s{stage_idx}_{stage}{tag_suffix}.json"
        payload = {
            "schema_version": "strata_cloud_bench_0.2",
            "suite": suite,
            "model_key": resolved_key,
            "model_id": str(spec["model_id"]),
            "model_display": f"{spec['display']} [{context_mode} | <= {stage}]",
            "provider": str(spec["provider"]),
            "family": str(spec.get("family") or spec["provider"]),
            "params_b": spec.get("params_b"),
            "active_params_b": spec.get("active_params_b"),
            "context_mode": context_mode,
            "stage_index": stage_idx,
            "stage": stage,
            "stages_completed": list(stages_completed),
            "temperature": float(temperature),
            "max_tokens": max_tokens,
            "cell_elapsed_s": round(time.perf_counter() - t_cell0, 3),
            "run_summary": run_summary,
            "escalation_summary": esc_summary,
            "records": ordered_records,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        out_paths.append(out_path)
        print(
            f"[Saved] {out_path} -> acc={esc_summary['cumulative_acceptable']}/{esc_summary['n_tasks']} "
            f"({100.0 * esc_summary['cumulative_acceptable_rate']:.1f}%) | "
            f"new_attempts={new_attempts} | recovered={recoveries}"
        )

        # Short-circuit further escalation if 100% of tasks are already acceptable!
        if esc_summary["cumulative_acceptable"] == esc_summary["n_tasks"]:
            print(f"[CLOUD:{suite}:{resolved_key}:{context_mode}] 100% acceptable reached at stage '{stage}'; stopping escalation.")
            break

    return out_paths


def aggregate_cloud_results(out_dir: Path) -> Tuple[Path, Path]:
    """Aggregate all `results_*.json` files in `out_dir` into `cloud_summary.json` and `cloud_comparison.md`."""
    json_files = sorted(Path(out_dir).rglob("results_*.json"))
    rows: List[Dict[str, Any]] = []
    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        rs = data.get("run_summary") or {}
        es = data.get("escalation_summary") or {}
        toks = rs.get("tokens") or {}
        lat = rs.get("latency_ms") or {}
        stage = str(data.get("stage") or "unknown")
        rows.append(
            {
                "file": str(jf.relative_to(out_dir)),
                "suite": str(data.get("suite") or ""),
                "model_key": str(data.get("model_key") or ""),
                "model_id": str(data.get("model_id") or ""),
                "provider": str(data.get("provider") or ""),
                "context_mode": str(data.get("context_mode") or ""),
                "stage_index": int(data.get("stage_index") or 0),
                "stage": stage,
                "n_tasks": int(rs.get("n_tasks") or 0),
                "passed": int(rs.get("passed") or 0),
                "pass_rate": float(rs.get("pass_rate") or 0.0),
                "acceptable": int(rs.get("acceptable") or 0),
                "acceptable_rate": float(rs.get("acceptable_rate") or 0.0),
                "recovered_this_stage": int((es.get("stage_recoveries") or {}).get(stage, 0)),
                "new_attempts_this_stage": int((es.get("stage_new_attempts") or {}).get(stage, 0)),
                "mean_prompt_tokens": float(toks.get("mean_prompt") or 0.0),
                "mean_thoughts_tokens": float(toks.get("mean_thoughts") or 0.0),
                "mean_answer_tokens": float(toks.get("mean_answer") or 0.0),
                "mean_completion_tokens": float(toks.get("mean_completion") or 0.0),
                "mean_total_tokens": float(toks.get("mean_total") or 0.0),
                "cum_total_tokens": int((es.get("cumulative_tokens") or {}).get("total") or 0),
                "mean_wall_ms": float(lat.get("mean_wall_ms") or 0.0),
                "p50_wall_ms": float(lat.get("p50_wall_ms") or 0.0),
                "mean_tokens_per_sec": float(toks.get("mean_tokens_per_sec") or 0.0),
            }
        )

    rows.sort(key=lambda r: (r["suite"], r["model_key"], r["context_mode"], r["stage_index"]))
    sum_json = Path(out_dir) / "cloud_summary.json"
    sum_json.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Cloud Frontier Adaptive Escalation Summary",
        "",
        "| Suite | Model | Context | Stage | Acceptable | Passed | New Attempts | Recovered | Mean Tokens (P / Th / Ans) | Cum Tokens | Mean Wall (ms) | tok/s |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        acc_str = f"{r['acceptable']}/{r['n_tasks']} ({100.0 * r['acceptable_rate']:.1f}%)"
        pas_str = f"{r['passed']}/{r['n_tasks']} ({100.0 * r['pass_rate']:.1f}%)"
        tok_str = f"{r['mean_prompt_tokens']:.0f} / {r['mean_thoughts_tokens']:.0f} / {r['mean_answer_tokens']:.0f}"
        md_lines.append(
            f"| {r['suite']} | `{r['model_key']}` | `{r['context_mode']}` | `{r['stage']}` | "
            f"{acc_str} | {pas_str} | {r['new_attempts_this_stage']} | +{r['recovered_this_stage']} | "
            f"{tok_str} | {r['cum_total_tokens']} | {r['mean_wall_ms']:.1f} | {r['mean_tokens_per_sec']:.1f} |"
        )
    sum_md = Path(out_dir) / "cloud_comparison.md"
    sum_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return sum_json, sum_md


def _parse_max_tokens(raw: str) -> Optional[int]:
    norm = str(raw or "").strip().lower()
    if norm in ("unlimited", "none", "nolimit", "inf", "-1", "0"):
        return None
    val = int(norm)
    return None if val <= 0 else val


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="STRATA Fair Multi-Suite Cloud Frontier Evaluator with Adaptive Failure Escalation"
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["gemini-2.5-flash", "gemma-4-31b-it", "orca-deepseek-v4.1-flash", "teamo-glm-5.3-flash"],
        help="Registry model keys or `<provider>:<model_id>` specs.",
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        choices=list(VALID_SUITES),
        default=list(VALID_SUITES),
        help="Benchmark suites to run.",
    )
    ap.add_argument(
        "--context-modes",
        nargs="+",
        choices=list(VALID_CONTEXT_MODES),
        default=["skill_md"],
        help="Prompt context modes for non-BFCL suites (default: skill_md; add 'pure', 'rag_skill_md', or 'full_skill_md' for 1M-ctx models).",
    )
    ap.add_argument(
        "--stages",
        nargs="+",
        choices=list(VALID_STAGES),
        default=["nothink", "think", "search"],
        help="Adaptive failure-triggered escalation stages (default: nothink -> think -> search).",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--max-tokens",
        default="unlimited",
        help="Output token limit or 'unlimited' (default: unlimited — omits cap and measures full usage).",
    )
    ap.add_argument("--timeout", type=float, default=180.0, help="HTTP + sandbox timeout seconds.")
    ap.add_argument("--min-interval", type=float, default=1.5, help="Minimum seconds between remote API requests.")
    ap.add_argument("--bfcl-per-split", type=int, default=40)
    ap.add_argument("--bcb-max-tasks", type=int, default=40)
    ap.add_argument("--ds1000-per-lib", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on tasks per suite for quick smoke tests.")
    ap.add_argument("--out-dir", default="test_logs/cloud_frontier_v1")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing per-task JSONL checkpoints.")
    ap.add_argument("--list-models", action="store_true", help="Print available models and .env credential readiness.")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, suites, and prompt shapes without API calls.")
    ap.add_argument("--aggregate-only", action="store_true", help="Only aggregate existing results in --out-dir.")
    return ap


def main(argv: Optional[List[str]] = None) -> None:
    load_dotenv_if_needed()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.list_models:
        print("Available Cloud Models & Credential Readiness (keys never printed):")
        for k, s in sorted(CLOUD_MODEL_REGISTRY.items()):
            env_k = str(s.get("api_key_env") or "OPENROUTER_API_KEY")
            status = "SET" if os.environ.get(env_k, "").strip() else "MISSING"
            print(
                f"  - {k:<26} | provider={s['provider']:<10} | id={s['model_id']:<34} "
                f"| search={str(bool(s.get('supports_search'))):<5} | {env_k}={status}"
            )
        return

    if args.aggregate_only:
        sj, sm = aggregate_cloud_results(out_dir)
        print(f"Aggregated cloud summary -> {sj} and {sm}")
        return

    max_tokens = _parse_max_tokens(args.max_tokens)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"[DRY-RUN] out_dir={out_dir} | suites={args.suites} | context_modes={args.context_modes} | stages={args.stages} | max_tokens={max_tokens}")
        for mk in args.models:
            rkey, spec = resolve_model_spec(mk)
            env_k = str(spec["api_key_env"])
            ready = "SET" if os.environ.get(env_k, "").strip() else "MISSING"
            print(f"  Model {rkey}: provider={spec['provider']} id={spec['model_id']} thinking={spec.get('thinking_api') or spec.get('thinking_style')} search={spec.get('supports_search')} [{env_k}={ready}]")
        for suite in args.suites:
            tasks = load_suite_tasks(
                suite,
                bfcl_per_split=int(args.bfcl_per_split),
                bcb_max_tasks=int(args.bcb_max_tasks),
                ds1000_per_lib=int(args.ds1000_per_lib),
                limit=args.limit,
            )
            eff_modes = ["bfcl_tools"] if suite == "bfcl" else list(args.context_modes)
            for cm in eff_modes:
                sample_msgs, sample_meta = build_messages_for_suite(
                    suite,
                    tasks[0],
                    context_mode="full_skill_md" if suite == "bfcl" else cm,
                )
                print(
                    f"  Suite {suite:<14} | mode={cm:<14} | tasks={len(tasks):<3} "
                    f"| sample_sys_chars={len(sample_msgs[0]['content'])} | truncated={sample_meta.get('truncated')}"
                )
        return

    for suite in args.suites:
        eff_modes = ["full_skill_md"] if suite == "bfcl" else list(args.context_modes)
        for context_mode in eff_modes:
            for model_key in args.models:
                try:
                    run_adaptive_escalation_cell(
                        suite=suite,
                        model_key=model_key,
                        context_mode=context_mode,
                        stages=args.stages,
                        temperature=float(args.temperature),
                        max_tokens=max_tokens,
                        timeout_s=float(args.timeout),
                        min_interval_s=float(args.min_interval),
                        out_dir=out_dir,
                        run_tag=str(args.run_tag or ""),
                        bfcl_per_split=int(args.bfcl_per_split),
                        bcb_max_tasks=int(args.bcb_max_tasks),
                        ds1000_per_lib=int(args.ds1000_per_lib),
                        limit=args.limit,
                        resume=not bool(args.no_resume),
                    )
                except DailyQuotaExhaustedError as exc:
                    print(f"[QUOTA] Skipping remaining stages for {model_key} on {suite}: {exc}")
                except Exception as exc:
                    print(f"[ERROR] {suite}/{model_key}/{context_mode} aborted cleanly: {exc}")

    sj, sm = aggregate_cloud_results(out_dir)
    print(f"Finished. Aggregated summary -> {sj} and {sm}")


if __name__ == "__main__":
    main()
