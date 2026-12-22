"""Unit tests for optional System-One decision model integration in Layer-1 LocalReranker."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

import config as config_mod
import profile_adapters as pa_mod
import reranker as reranker_mod
from config import resolve_profile_spec
from morphism_retriever import MorphismRetriever
from reranker import (
    LocalReranker,
    get_available_decision_models,
    get_available_rerankers,
)
from schema import MorphismSpec, SlotSpec


class _MockDecisionBackbone:
    """Minimal mock System-One AutoModel exposing `.predict(...)`."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.eval_called = False

    def to(self, _device: str) -> "_MockDecisionBackbone":
        return self

    def eval(self) -> "_MockDecisionBackbone":
        self.eval_called = True
        return self

    def parameters(self):
        return iter(())

    def predict(self, req: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(req)
        qs = req["questions"]
        if "pick" in qs:
            crit = qs["pick"]["criteria"]
            keys = list(crit.keys())
            if len(keys) == 2:
                probs = {keys[0]: 0.25, keys[1]: 0.75}
            elif len(keys) == 3:
                probs = {keys[0]: 0.15, keys[1]: 0.60, keys[2]: 0.25}
            else:
                p = 1.0 / max(1, len(keys))
                probs = {k: p for k in keys}
            return {"answers": {"pick": {"type": "choice", "probabilities": probs}}}

        if "entail" in qs:
            state = str(req.get("state", ""))
            if "INVALID_TOOL" in state:
                p_yes = 0.12
            elif "DOC_B" in state or "STEP_2" in state:
                p_yes = 0.85
            else:
                p_yes = 0.80
            return {"answers": {"entail": {"type": "noul", "noul": p_yes}}}

        if qs and all(k.startswith("doc_") for k in qs):
            answers: Dict[str, Any] = {}
            for k, q in qs.items():
                inst = str(q.get("instructions", ""))
                if "INVALID_TOOL" in inst:
                    p_yes = 0.12
                elif "DOC_B" in inst or "STEP_2" in inst:
                    p_yes = 0.85
                else:
                    p_yes = 0.80
                answers[k] = {"type": "noul", "noul": p_yes}
            return {"answers": answers}

        raise AssertionError(f"Unexpected question keys: {list(qs.keys())}")


def test_decision_model_discovery_isolated_from_default_rerankers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rr_dir = tmp_path / "rerankers"
    dec_dir = tmp_path / "decision_models"
    (rr_dir / "jina-reranker-v3.5").mkdir(parents=True)
    (dec_dir / "valen-decision-1.5-2b").mkdir(parents=True)
    (dec_dir / "valen-decision-1.5-2b" / "config.json").write_text(
        json.dumps({"valen_decision_version": "1.5"}),
        encoding="utf-8",
    )
    (dec_dir / "broken-no-config").mkdir(parents=True)

    monkeypatch.setattr(config_mod.settings, "rerankers_dir", rr_dir)
    monkeypatch.setattr(config_mod.settings, "decision_models_dir", dec_dir)
    monkeypatch.setattr(config_mod.settings, "preferred_rerankers", [])

    avail_rr = get_available_rerankers()
    avail_dec = get_available_decision_models()

    assert avail_rr == ["jina-reranker-v3.5"]
    assert "valen-decision-1.5-2b" not in avail_rr
    assert avail_dec == ["valen-decision-1.5-2b"]


def test_local_reranker_decision_model_choice_and_independent_noul(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dec_dir = tmp_path / "decision_models"
    valen_dir = dec_dir / "valen-decision-1.5-2b"
    valen_dir.mkdir(parents=True)
    (valen_dir / "config.json").write_text(
        json.dumps({"valen_decision_version": "1.5"}),
        encoding="utf-8",
    )

    mock_backbone = _MockDecisionBackbone()
    loaded_kwargs: Dict[str, Any] = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> _MockDecisionBackbone:
            loaded_kwargs["path"] = path
            loaded_kwargs.update(kwargs)
            return mock_backbone

    monkeypatch.setattr(config_mod.settings, "rerankers_dir", tmp_path / "rerankers")
    monkeypatch.setattr(config_mod.settings, "decision_models_dir", dec_dir)
    monkeypatch.setattr(reranker_mod, "AutoModel", _FakeAutoModel)
    monkeypatch.setattr(reranker_mod, "_ensure_reranker_imports", lambda: True)
    monkeypatch.setattr(reranker_mod, "torch", None)

    rr = LocalReranker(model_name_or_path="valen-decision-1.5-2b", device="cpu")
    assert loaded_kwargs["path"] == str(valen_dir)
    assert loaded_kwargs["dtype"] == "auto"
    assert rr._is_decision_model is True
    assert rr._is_cross_encoder is False
    assert mock_backbone.eval_called is True

    # Competing multi-candidate scoring includes explicit "__none__" abstention:
    # _MockDecisionBackbone returns {DOC_A: 0.15, DOC_B: 0.60, "__none__": 0.25}
    # -> p_in = 1.0 - 0.25 = 0.75, normalized relative to max candidate (0.60)
    scores = rr.score_documents("compute stats", ["DOC_A", "DOC_B"])
    assert len(scores) == 2
    assert math.isclose(scores[0], 0.75 * (0.15 / 0.60), rel_tol=1e-6)
    assert math.isclose(scores[1], 0.75, rel_tol=1e-6)

    # Single-doc query runs noul directly without distortion
    single = rr.score_documents("compute stats", ["INVALID_TOOL"])
    assert len(single) == 1
    assert math.isclose(single[0], 0.12, rel_tol=1e-6)

    # Independent entailment evaluates each tool via `noul` without zero-sum normalization
    ent = rr.score_entailment("multi-step task", ["STEP_1", "STEP_2"])
    assert len(ent) == 2
    assert math.isclose(ent[0], 0.80, rel_tol=1e-6)
    assert math.isclose(ent[1], 0.85, rel_tol=1e-6)
    assert all(s >= 0.80 for s in ent)


def test_morphism_retriever_and_profile_adapter_entailment_wiring() -> None:
    morph = MorphismSpec(
        morphism_id="OP_ALPHA",
        module_name="demo",
        domain={"x": SlotSpec(carrier="int", typestate="any")},
        codomain={"out": SlotSpec(carrier="int", typestate="any")},
        docstring="Alpha op",
        code_template="{out} = {x}",
    )

    ret_with_ent = MorphismRetriever(
        [morph],
        rerank_fn=lambda q, docs: [0.20 for _ in docs],
        rerank_entailment_fn=lambda q, docs: [0.91 for _ in docs],
    )
    assert ret_with_ent._run_reranker_single("q", ["d"]) == [0.20]
    assert ret_with_ent._run_reranker_entailment("q", ["d"]) == [0.91]

    cloned = ret_with_ent.with_extra_morphisms([])
    assert cloned._run_reranker_entailment("q", ["d"]) == [0.91]

    ret_fallback = MorphismRetriever(
        [morph],
        rerank_fn=lambda q, docs: [0.64 for _ in docs],
    )
    assert ret_fallback._run_reranker_entailment("q", ["d"]) == [0.64]

    class _StubRR:
        model = object()

        def score_documents(self, q: str, docs: List[str]) -> List[float]:
            return [0.5] * len(docs)

        def score_batch(self, items):
            return [[0.5] * len(docs) for _, docs in items]

        def score_entailment(self, q: str, docs: List[str]) -> List[float]:
            return [0.88] * len(docs)

    cb_e = pa_mod._resolve_profile_callbacks(resolve_profile_spec("E"), reranker=_StubRR())
    assert callable(cb_e["rerank_entailment_fn"])
    assert cb_e["rerank_entailment_fn"]("q", ["a", "b"]) == [0.88, 0.88]

    cb_a = pa_mod._resolve_profile_callbacks(resolve_profile_spec("A"), reranker=_StubRR())
    assert cb_a["rerank_entailment_fn"] is None
