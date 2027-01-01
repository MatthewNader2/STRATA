"""Pluggable feature encoders (hash, dense via PersistentEmbeddingCache, and hybrid) for STRATA GNN."""

from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
for _p in (str(_PROJECT_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _tokenize_identifier(text: str) -> List[str]:
    """Splits camelCase, snake_case, and punctuated text into lowercase alphanumeric tokens."""
    tokens: List[str] = []
    buf: List[str] = []
    n = len(text or "")
    for i, ch in enumerate(text or ""):
        if not ch.isalnum():
            if buf:
                tokens.append("".join(buf).lower())
                buf.clear()
            continue
        if buf:
            prev = buf[-1]
            if (
                (prev.islower() and ch.isupper())
                or (prev.isupper() and ch.isupper() and i + 1 < n and text[i + 1].islower())
                or (prev.isalpha() and ch.isdigit())
                or (prev.isdigit() and ch.isalpha())
            ):
                tokens.append("".join(buf).lower())
                buf = [ch]
                continue
        buf.append(ch)
    if buf:
        tokens.append("".join(buf).lower())
    return tokens


def hash_features(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic L2-normalized blake2b feature hashing over tokens and character trigrams."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize_identifier(text or "")
    if not tokens:
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"tok:{tok}", 1.0))
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append((f"tri:{tok[i:i + 3]}", 0.35))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        idx = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32, copy=False)
    mat = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = mat / safe
    zero_mask = (norms <= 1e-12).reshape(-1)
    if zero_mask.any():
        out[zero_mask] = 0.0
    return np.ascontiguousarray(out, dtype=np.float32)


def _accepts_mode_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
        return "mode" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


class FeatureEncoder:
    """Base interface for inductive node and query feature encoders."""

    dim: int
    encoder_type: str
    model_name: Optional[str]

    def encode_one(self, text: str, mode: str = "document") -> np.ndarray:
        mat = self.encode_batch([text], mode=mode)
        return mat[0] if len(mat) else np.zeros((self.dim,), dtype=np.float32)

    def encode_batch(self, texts: Sequence[str], mode: str = "document") -> np.ndarray:
        raise NotImplementedError

    def metadata(self) -> Dict[str, Any]:
        return {
            "encoder_type": self.encoder_type,
            "feat_dim": int(self.dim),
            "embedder_model": self.model_name,
        }


class HashFeatureEncoder(FeatureEncoder):
    """Deterministic blake2b token + trigram feature hashing encoder (zero external models)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = int(dim)
        self.encoder_type = "hash"
        self.model_name = None

    def encode_one(self, text: str, mode: str = "document") -> np.ndarray:
        return hash_features(text or "", dim=self.dim)

    def encode_batch(self, texts: Sequence[str], mode: str = "document") -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([hash_features(str(t or ""), dim=self.dim) for t in text_list]).astype(np.float32)


class DenseFeatureEncoder(FeatureEncoder):
    """Dense embedding encoder backed by any embed_fn and optional STRATA SQLite float16 cache."""

    def __init__(
        self,
        embed_fn: Callable[..., List[List[float]]],
        dim: int,
        model_name: str = "custom_dense",
        cache_db_path: Optional[str] = None,
    ) -> None:
        self.dim = int(dim)
        self.encoder_type = "dense"
        self.model_name = str(model_name or "custom_dense")
        self._cache_db_path = cache_db_path
        self._accepts_mode = _accepts_mode_kwarg(embed_fn)

        def _base_call(texts: Sequence[str], *, mode: str = "document") -> List[List[float]]:
            text_list = [str(t or "") for t in texts]
            if self._accepts_mode:
                return embed_fn(text_list, mode=mode)
            return embed_fn(text_list)

        if cache_db_path != "":
            from embedding_cache import wrap_persistent_embed_fn

            wrapped = wrap_persistent_embed_fn(
                _base_call,
                self.model_name,
                dim=self.dim,
                cache_path=cache_db_path if cache_db_path is not None else None,
            )
            self._embed_fn: Callable[..., List[List[float]]] = wrapped if wrapped is not None else _base_call
        else:
            self._embed_fn = _base_call

    def encode_batch(self, texts: Sequence[str], mode: str = "document") -> np.ndarray:
        text_list = [str(t or "") for t in texts]
        if not text_list:
            return np.zeros((0, self.dim), dtype=np.float32)

        non_empty_idx: List[int] = []
        non_empty_texts: List[str] = []
        for idx, txt in enumerate(text_list):
            if txt.strip():
                non_empty_idx.append(idx)
                non_empty_texts.append(txt)

        out = np.zeros((len(text_list), self.dim), dtype=np.float32)
        if not non_empty_texts:
            return out

        vecs = self._embed_fn(non_empty_texts, mode=mode)
        arr = _l2_normalize_rows(np.asarray(vecs, dtype=np.float32))
        if arr.shape[1] != self.dim:
            raise ValueError(f"DenseFeatureEncoder expected dim={self.dim}, got {arr.shape[1]}")
        for row_i, orig_idx in enumerate(non_empty_idx):
            out[orig_idx] = arr[row_i]
        return out


class HybridFeatureEncoder(FeatureEncoder):
    """Weighted concatenation of unit-norm dense semantic embeddings and lexical hash features."""

    def __init__(
        self,
        dense: DenseFeatureEncoder,
        hash_dim: int = 256,
        dense_weight: float = 0.75,
    ) -> None:
        self.dense = dense
        self.hash_dim = int(hash_dim)
        self.hash_enc = HashFeatureEncoder(dim=self.hash_dim)
        self.dense_weight = max(0.0, min(1.0, float(dense_weight)))
        self.dim = self.dense.dim + self.hash_enc.dim
        self.encoder_type = "hybrid"
        self.model_name = self.dense.model_name

    def encode_batch(self, texts: Sequence[str], mode: str = "document") -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dim), dtype=np.float32)
        d_arr = self.dense.encode_batch(text_list, mode=mode)
        h_arr = self.hash_enc.encode_batch(text_list, mode=mode)
        w_d = float(np.sqrt(self.dense_weight))
        w_h = float(np.sqrt(1.0 - self.dense_weight))
        combined = np.concatenate([w_d * d_arr, w_h * h_arr], axis=-1)
        return _l2_normalize_rows(combined)

    def metadata(self) -> Dict[str, Any]:
        return {
            "encoder_type": self.encoder_type,
            "feat_dim": int(self.dim),
            "embedder_model": self.model_name,
            "hash_dim": int(self.hash_dim),
            "dense_weight": float(self.dense_weight),
        }


def _resolve_st_device(device: str) -> str:
    req = str(device or "auto").strip().lower()
    if req != "auto":
        return req
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def build_feature_encoder(
    encoder_type: str = "hash",
    feat_dim: int = 256,
    embedder_model: Optional[str] = None,
    embed_fn: Optional[Callable[..., List[List[float]]]] = None,
    device: str = "auto",
    cache_db_path: Optional[str] = None,
    hash_dim: int = 256,
    dense_weight: float = 0.75,
) -> FeatureEncoder:
    """Constructs a hash, dense, or hybrid FeatureEncoder with optional SQLite caching."""
    kind = str(encoder_type or "hash").strip().lower()
    if kind == "hash":
        return HashFeatureEncoder(dim=feat_dim)
    if kind not in ("dense", "hybrid"):
        raise ValueError(f"Unknown encoder_type={encoder_type!r}; expected 'hash', 'dense', or 'hybrid'.")

    if embed_fn is not None:
        accepts_mode = _accepts_mode_kwarg(embed_fn)
        probe = embed_fn(["probe"], mode="document") if accepts_mode else embed_fn(["probe"])
        dense_dim = len(probe[0]) if (probe and len(probe[0]) > 0) else int(feat_dim)
        model_label = embedder_model or "custom_dense"
        dense_enc = DenseFeatureEncoder(
            embed_fn=embed_fn,
            dim=dense_dim,
            model_name=model_label,
            cache_db_path=cache_db_path,
        )
    else:
        from sentence_transformers import SentenceTransformer

        model_name = str(embedder_model or "BAAI/bge-small-en-v1.5").strip()
        dev_str = _resolve_st_device(device)
        st_kwargs: Dict[str, Any] = {"device": dev_str}
        if "jina" in model_name.lower():
            st_kwargs["trust_remote_code"] = True
        st_model = SentenceTransformer(model_name, **st_kwargs)
        if hasattr(st_model, "get_embedding_dimension"):
            dense_dim = int(st_model.get_embedding_dimension())
        else:
            dense_dim = int(st_model.get_sentence_embedding_dimension())

        def _st_embed(texts: List[str], *, mode: str = "document") -> List[List[float]]:
            vecs = st_model.encode(
                list(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32).tolist()

        dense_enc = DenseFeatureEncoder(
            embed_fn=_st_embed,
            dim=dense_dim,
            model_name=model_name,
            cache_db_path=cache_db_path,
        )

    if kind == "dense":
        return dense_enc
    return HybridFeatureEncoder(dense=dense_enc, hash_dim=hash_dim, dense_weight=dense_weight)

