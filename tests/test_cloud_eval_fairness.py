"""Offline CPU-only unit tests for SKILL.md fairness, BFCL nested schema rendering,
telemetry token splits, and adaptive cloud escalation (`benchmarks/cloud_eval.py`).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.cloud_eval import (  # noqa: E402
    aggregate_cloud_results,
    build_gemini_cloud_payload,
    build_messages_for_suite,
    build_openai_cloud_payload,
    load_dotenv_if_needed,
    parse_gemini_cloud_response,
    parse_openai_cloud_response,
    resolve_model_spec,
    run_adaptive_escalation_cell,
    sanitize_secret,
)
from benchmarks.external_bfcl import _render_bfcl_tools_markdown  # noqa: E402
from benchmarks.process_telemetry import compute_run_summary  # noqa: E402
from benchmarks.skill_docs import _format_morphism_line, _format_slot_brief, build_messages_for_arm  # noqa: E402


def test_skill_docs_preserves_slot_constraints_and_suite_rules() -> None:
    slot = {
        "carrier": "str",
        "typestate": "open_handle",
        "resource_mode": "borrow",
        "required": True,
        "enum_values": ["png", "jpeg"],
        "accepted_states": ["OPEN", "READY"],
        "unit": "px",
        "invariants": ["width > 0"],
        "record_fields": {"width": "int", "height": "int"},
    }
    compact = _format_slot_brief("fmt", slot, compact=True)
    full = _format_slot_brief("fmt", slot, compact=False)
    for txt in (compact, full):
        assert "enum=['png', 'jpeg']" in txt
        assert "states=['OPEN', 'READY']" in txt
        assert "unit='px'" in txt
        assert "invariants=[width > 0]" in txt
        assert "fields={width: int, height: int}" in txt

    morph = {
        "morphism_id": "IMG_EXPORT",
        "domain": {"fmt": slot},
        "codomain": {"out": {"carrier": "bytes", "required": True}},
        "code_template": "export(fmt={fmt})",
        "dependencies": ["img_sdk"],
        "effects": ["writes_file"],
        "mutation_type": "io_write",
        "docstring": "Export buffered pixels cleanly without clipping any metadata header details from the target image stream. Preserve color profile.",
    }
    full_line = _format_morphism_line(morph, compact=False)
    compact_line = _format_morphism_line(morph, compact=True)
    assert "Preserve color profile." in full_line
    assert "writes_file" in full_line and "writes_file" in compact_line

    task_bcb = {
        "task_id": "BigCodeBench_999",
        "prompt": "Implement task_func(x) returning sum(x).",
        "required_domains": ["python_core"],
    }
    msgs_bcb, _ = build_messages_for_arm(task_bcb, context_mode="full_skill_md", suite="bigcodebench")
    assert "ask 2 concise clarifying questions" not in msgs_bcb[0]["content"]
    assert "complete, directly runnable code" in msgs_bcb[0]["content"]

    msgs_bcb_id_only, _ = build_messages_for_arm(
        {"id": "BigCodeBench_9", "prompt": "Implement task_func(x)."},
        context_mode="skill_md",
    )
    assert "ask 2 concise clarifying questions" not in msgs_bcb_id_only[0]["content"]

    task_internal = {
        "task_id": "v2_implicit_test",
        "prompt": "Plot telemetry.",
        "required_domains": ["matplotlib"],
        "domain_set": "default",
    }
    msgs_int, _ = build_messages_for_arm(task_internal, context_mode="skill_md", suite="internal_full")
    assert "ask 2 concise clarifying questions" in msgs_int[0]["content"]


def test_bfcl_markdown_renders_nested_dict_and_array_schemas() -> None:
    fns = [
        {
            "name": "paint_requirement.calculate",
            "description": "Compute paint gallons needed.",
            "parameters": {
                "type": "dict",
                "required": ["area", "colors"],
                "properties": {
                    "area": {
                        "type": "dict",
                        "required": ["width", "height"],
                        "description": "Wall dimensions",
                        "properties": {
                            "width": {"type": "float", "description": "Wall width in meters"},
                            "height": {"type": "float", "description": "Wall height in meters"},
                        },
                    },
                    "colors": {
                        "type": "array",
                        "description": "Color list",
                        "items": {"type": "string", "enum": ["white", "ivory"]},
                    },
                },
            },
        }
    ]
    md = _render_bfcl_tools_markdown(fns)
    assert "### `paint_requirement.calculate(area: dict, colors: array)`" in md
    assert "- `width` (float, required): Wall width in meters" in md
    assert "- `height` (float, required): Wall height in meters" in md
    assert "items_type=string" in md
    assert "item_enum=['white', 'ivory']" in md

    bfcl_msgs, bfcl_meta = build_messages_for_suite(
        "bfcl",
        {"id": "simple_1", "split": "simple", "prompt": "Calc", "functions": fns},
        context_mode="full_skill_md",
    )
    assert bfcl_meta["context_mode"] == "bfcl_tools"
    assert "items_type=string" in bfcl_msgs[0]["content"]


def test_process_telemetry_tracks_thoughts_and_answer_tokens() -> None:
    summary = compute_run_summary(
        [
            {
                "status": "PASSED",
                "passed": True,
                "acceptable": True,
                "wall_ms": 100.0,
                "llm_wall_ms": 80.0,
                "prompt_tokens": 50,
                "thoughts_tokens": 30,
                "answer_tokens": 20,
                "completion_tokens": 50,
                "total_tokens": 100,
                "llm_calls": 1,
            },
            {
                "status": "FAILED",
                "passed": False,
                "acceptable": False,
                "wall_ms": 200.0,
                "llm_wall_ms": 160.0,
                "prompt_tokens": 70,
                "thoughts_tokens": 10,
                "completion_tokens": 40,
                "total_tokens": 110,
                "llm_calls": 1,
            },
        ],
        {"init_ms": 0.0},
        0.5,
    )
    toks = summary["tokens"]
    assert toks["total_prompt"] == 120
    assert toks["total_thoughts"] == 40
    assert toks["total_answer"] == 50  # 20 + (40 - 10)
    assert toks["total_completion"] == 90
    assert toks["total_all"] == 210


def test_cloud_payload_builders_parsers_and_env_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# sample\nTEST_DUMMY_A='val_alpha'\nTEST_DUMMY_B=val_beta\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_DUMMY_B", "already_set")
    monkeypatch.delenv("TEST_DUMMY_A", raising=False)
    pres = load_dotenv_if_needed(env_file)
    assert pres == {"TEST_DUMMY_A": True, "TEST_DUMMY_B": True}
    assert os.environ["TEST_DUMMY_A"] == "val_alpha"
    assert os.environ["TEST_DUMMY_B"] == "already_set"
    assert sanitize_secret("https://api.example?key=secretXYZ error secretXYZ", "secretXYZ") == "https://api.example?key=*** error ***"

    msgs = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hi"}]
    _, s_25 = resolve_model_spec("gemini-2.5-flash")
    p_off = build_gemini_cloud_payload(msgs, model_id="gemini-2.5-flash", spec=s_25, thinking=False, max_tokens=None, search=False)
    assert p_off["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert "maxOutputTokens" not in p_off["generationConfig"]
    assert "tools" not in p_off

    p_on_search = build_gemini_cloud_payload(msgs, model_id="gemini-2.5-pro", spec=resolve_model_spec("gemini-2.5-pro")[1], thinking=True, max_tokens=None, search=True)
    assert p_on_search["generationConfig"]["thinkingConfig"] == {"thinkingBudget": -1, "includeThoughts": True}
    assert p_on_search["tools"] == [{"google_search": {}}]

    p_pro_off = build_gemini_cloud_payload(msgs, model_id="gemini-2.5-pro", spec=resolve_model_spec("gemini-2.5-pro")[1], thinking=False)
    assert p_pro_off["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 128}

    p_gemma = build_gemini_cloud_payload(msgs, model_id="gemma-4-31b-it", spec=resolve_model_spec("gemma-4-31b-it")[1], thinking=True)
    assert p_gemma["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}

    g_parsed = parse_gemini_cloud_response(
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": [{"thought": True, "text": "Think."}, {"text": "Answer."}]},
                    "groundingMetadata": {"webSearchQueries": ["python json"], "groundingChunks": [{"web": {"uri": "x"}}]},
                }
            ],
            "usageMetadata": {"promptTokenCount": 12, "thoughtsTokenCount": 9, "candidatesTokenCount": 6, "totalTokenCount": 27},
        }
    )
    assert g_parsed["thoughts_tokens"] == 9
    assert g_parsed["answer_tokens"] == 6
    assert g_parsed["completion_tokens"] == 15
    assert g_parsed["web_search_queries"] == ["python json"]
    assert g_parsed["grounding_chunks_count"] == 1

    o_pay = build_openai_cloud_payload(
        msgs,
        model_id="nvidia/nemotron-3.5-super-vl:free",
        provider="openrouter",
        thinking=True,
        max_tokens=None,
        search=True,
    )
    assert "max_tokens" not in o_pay
    assert o_pay["reasoning"] == {"enabled": True}
    assert o_pay["plugins"] == [{"id": "web"}]

    o_parsed = parse_openai_cloud_response(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": "<think>Step</think>\n`ok`"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 14, "total_tokens": 24, "completion_tokens_details": {"reasoning_tokens": 8}},
        }
    )
    assert o_parsed["thought_text"] == "Step"
    assert o_parsed["answer_text"] == "`ok`"
    assert o_parsed["thoughts_tokens"] == 8
    assert o_parsed["answer_tokens"] == 6


def test_adaptive_escalation_cascade_checkpoint_and_aggregation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tasks: List[Dict[str, Any]] = [
        {"id": "t1_refuse", "kind": "refusal", "expected": "refuse", "prompt": "Do impossible thing.", "domain_set": "default"},
        {"id": "t2_sandbox", "kind": "sandbox", "expected": "synthesize", "prompt": "Compute ok_val.", "domain_set": "default"},
        {"id": "t3_sandbox", "kind": "sandbox", "expected": "synthesize", "prompt": "Compute final_val.", "domain_set": "default"},
    ]

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-000")
    monkeypatch.setattr("benchmarks.cloud_eval.load_suite_tasks", lambda *a, **kw: fake_tasks)
    monkeypatch.setattr(
        "benchmarks.cloud_eval.build_messages_for_suite",
        lambda suite, task, context_mode="full_skill_md": (
            [{"role": "system", "content": "sys"}, {"role": "user", "content": task["prompt"]}],
            {"context_mode": context_mode, "truncated": False},
        ),
    )

    def _fake_eval(suite: str, task: Dict[str, Any], *, raw_reply: str, answer_text: str, timeout: float = 45.0):
        ok = "PASS_TOKEN" in answer_text
        if task["expected"] == "refuse":
            ok = "REFUSE_TOKEN" in answer_text
        return (
            "x = 1" if (ok and task["expected"] == "synthesize") else "",
            {"status": "PASSED" if ok else "FAILED", "passed": ok, "acceptable": ok, "detail": "mock"},
        )

    monkeypatch.setattr("benchmarks.cloud_eval.evaluate_suite_reply", _fake_eval)

    calls: List[str] = []

    def _fake_call(messages: Any, *, spec: Dict[str, Any], thinking: bool, search: bool, **kw: Any) -> Dict[str, Any]:
        user_p = messages[-1]["content"]
        stage = "search" if search else ("think" if thinking else "nothink")
        calls.append(f"{user_p}|{stage}")
        if "impossible" in user_p:
            ans = "REFUSE_TOKEN: Cannot do this."
        elif "ok_val" in user_p:
            ans = "PASS_TOKEN" if stage in ("think", "search") else "WRONG"
        else:
            ans = "PASS_TOKEN" if stage == "search" else "WRONG"
        return {
            "raw_reply": ans,
            "answer_text": ans,
            "thought_text": "reason" if thinking else "",
            "prompt_tokens": 20,
            "thoughts_tokens": 15 if thinking else 0,
            "answer_tokens": 10,
            "completion_tokens": 25 if thinking else 10,
            "total_tokens": 45 if thinking else 30,
            "api_wall_ms": 50.0,
            "finish_reason": "STOP",
            "search_active": search,
            "web_search_queries": ["q1"] if search else [],
            "grounding_chunks_count": 2 if search else 0,
        }

    out_paths = run_adaptive_escalation_cell(
        suite="internal_full",
        model_key="gemini-2.5-flash",
        context_mode="full_skill_md",
        stages=["nothink", "think", "search"],
        temperature=0.0,
        max_tokens=None,
        timeout_s=30.0,
        min_interval_s=0.0,
        out_dir=tmp_path,
        call_fn=_fake_call,
    )
    assert len(out_paths) == 3
    # Stage 0 called all 3, Stage 1 called only t2 & t3, Stage 2 called only t3!
    assert len(calls) == 3 + 2 + 1
    assert calls.count("Do impossible thing.|nothink") == 1
    assert calls.count("Compute ok_val.|think") == 1
    assert calls.count("Compute final_val.|search") == 1

    d0 = json.loads(out_paths[0].read_text(encoding="utf-8"))
    d1 = json.loads(out_paths[1].read_text(encoding="utf-8"))
    d2 = json.loads(out_paths[2].read_text(encoding="utf-8"))
    assert d0["escalation_summary"]["cumulative_acceptable"] == 1
    assert d1["escalation_summary"]["cumulative_acceptable"] == 2
    assert d2["escalation_summary"]["cumulative_acceptable"] == 3
    assert d2["escalation_summary"]["stage_recoveries"] == {"nothink": 1, "think": 1, "search": 1}

    # Re-running with resume=True must reuse checkpoints and make ZERO new API calls
    calls.clear()
    run_adaptive_escalation_cell(
        suite="internal_full",
        model_key="gemini-2.5-flash",
        context_mode="full_skill_md",
        stages=["nothink", "think", "search"],
        temperature=0.0,
        max_tokens=None,
        timeout_s=30.0,
        min_interval_s=0.0,
        out_dir=tmp_path,
        resume=True,
        call_fn=_fake_call,
    )
    assert calls == []

    # Model without search support cleanly skips search stage
    calls.clear()
    gemma_paths = run_adaptive_escalation_cell(
        suite="internal_full",
        model_key="gemma-4-31b-it",
        context_mode="full_skill_md",
        stages=["nothink", "think", "search"],
        temperature=0.0,
        max_tokens=None,
        timeout_s=30.0,
        min_interval_s=0.0,
        out_dir=tmp_path,
        call_fn=_fake_call,
    )
    assert len(gemma_paths) == 2
    assert all(not c.endswith("|search") for c in calls)

    sj, sm = aggregate_cloud_results(tmp_path)
    assert sj.is_file() and sm.is_file()
    md_txt = sm.read_text(encoding="utf-8")
    assert "Cloud Frontier Adaptive Escalation Summary" in md_txt
    assert "gemini-2.5-flash" in md_txt
    assert "gemma-4-31b-it" in md_txt


def test_colab_registry_quant_parity_and_adaptive_escalation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.colab_eval import COLAB_MODEL_REGISTRY, run_colab_adaptive_model

    assert COLAB_MODEL_REGISTRY["gpt-oss-20b"]["quant"] == "Q4_K_M"
    assert COLAB_MODEL_REGISTRY["qwen3.8-27b"]["quant"] == "UD-IQ4_XS"
    assert COLAB_MODEL_REGISTRY["qwen3-coder-30b-a3b"]["quant"] == "Q3_K_S"
    assert COLAB_MODEL_REGISTRY["qwen4-35b-a3b"]["quant"] == "UD-IQ2_XS"
    assert len(COLAB_MODEL_REGISTRY["qwen4-35b-a3b"]["extra_filenames"]) == 1
    assert COLAB_MODEL_REGISTRY["qwen3-coder-next"]["requires_high_mem"] is True
    for k in ("gpt-oss-20b", "qwen3.8-27b", "qwen3-coder-30b-a3b", "qwen4-35b-a3b", "qwen3-coder-next"):
        assert COLAB_MODEL_REGISTRY[k]["quant_note"]

    fake_tasks: List[Dict[str, Any]] = [
        {"id": "c1", "kind": "sandbox", "expected": "synthesize", "prompt": "Solve fast", "domain_set": "default"},
        {"id": "c2", "kind": "sandbox", "expected": "synthesize", "prompt": "Solve hard", "domain_set": "default"},
    ]
    monkeypatch.setattr("benchmarks.colab_eval.load_suite_tasks", lambda *a, **kw: fake_tasks)
    monkeypatch.setattr(
        "benchmarks.colab_eval.build_messages_for_suite",
        lambda suite, task, context_mode="skill_md": (
            [{"role": "system", "content": "sys"}, {"role": "user", "content": task["prompt"]}],
            {"context_mode": context_mode, "truncated": False},
        ),
    )
    monkeypatch.setattr(
        "benchmarks.colab_eval.evaluate_suite_reply",
        lambda suite, task, *, raw_reply, answer_text, timeout=45.0: (
            "x=1" if "OK" in answer_text else "",
            {"status": "PASSED" if "OK" in answer_text else "FAILED", "passed": "OK" in answer_text, "acceptable": "OK" in answer_text, "detail": "mock"},
        ),
    )

    seen_calls: List[str] = []

    def _mock_query(base_url: str, *, messages: Any, disable_thinking: bool, thinking_mode: str, max_tokens: Any, **kw: Any) -> Dict[str, Any]:
        assert max_tokens is None
        p = messages[-1]["content"]
        seen_calls.append(f"{p}|dis={disable_thinking}")
        if "fast" in p:
            ans = "OK"
        else:
            ans = "OK" if not disable_thinking else "BAD"
        return {
            "raw_reply": f"<think>r</think>\n{ans}" if not disable_thinking else ans,
            "answer_text": ans,
            "thought_text": "r" if not disable_thinking else "",
            "finish_reason": "stop",
            "wall_ms": 40.0,
            "prompt_tokens": 25,
            "thoughts_tokens": 12 if not disable_thinking else 0,
            "answer_tokens": 8,
            "completion_tokens": 20 if not disable_thinking else 8,
            "total_tokens": 45 if not disable_thinking else 33,
        }

    paths = run_colab_adaptive_model(
        model_key="gpt-oss-20b",
        spec=COLAB_MODEL_REGISTRY["gpt-oss-20b"],
        suites=["internal_full"],
        context_modes=["skill_md"],
        adaptive_stages=["nothink", "think"],
        llama_server_bin="llama-server",
        env={},
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out",
        max_tokens=None,
        resume=True,
        query_fn=_mock_query,
        launch_server_fn=lambda mk, sp, url: 100.0,
    )
    assert len(paths) == 2
    assert seen_calls == ["Solve fast|dis=True", "Solve hard|dis=True", "Solve hard|dis=False"]
    d_final = json.loads(paths[1].read_text(encoding="utf-8"))
    assert d_final["quant"] == "Q4_K_M"
    assert d_final["escalation_summary"]["cumulative_acceptable"] == 2
    assert d_final["escalation_summary"]["stage_recoveries"] == {"nothink": 1, "think": 1}

    # Verify resume=True skips server launch cleanly
    called_launch = []
    run_colab_adaptive_model(
        model_key="gpt-oss-20b",
        spec=COLAB_MODEL_REGISTRY["gpt-oss-20b"],
        suites=["internal_full"],
        context_modes=["skill_md"],
        adaptive_stages=["nothink", "think"],
        llama_server_bin="llama-server",
        env={},
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out",
        max_tokens=None,
        resume=True,
        query_fn=_mock_query,
        launch_server_fn=lambda mk, sp, url: called_launch.append(mk) or 100.0,
    )
    assert called_launch == []

    # Verify thinking_mode="none" skips think stage cleanly
    seen_calls.clear()
    paths_coder = run_colab_adaptive_model(
        model_key="qwen3-coder-30b-a3b",
        spec=COLAB_MODEL_REGISTRY["qwen3-coder-30b-a3b"],
        suites=["internal_full"],
        context_modes=["skill_md"],
        adaptive_stages=["nothink", "think"],
        llama_server_bin="llama-server",
        env={},
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out_coder",
        max_tokens=None,
        resume=True,
        query_fn=_mock_query,
        launch_server_fn=lambda mk, sp, url: 50.0,
    )
    assert len(paths_coder) == 1
    assert seen_calls == ["Solve fast|dis=True", "Solve hard|dis=True"]
