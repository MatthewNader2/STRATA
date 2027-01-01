"""
src/embedding_cache.py — Persistent content-addressed float16 embedding cache
and contiguous BLAS cosine vector index for STRATA Layer 1 retrieval.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _NP
except ImportError:  # pragma: no cover
    _NP = None  # type: ignore[assignment]

try:
    from .config import settings
except (ImportError, ValueError):
    from config import settings


def compute_doc_sha256(text: str) -> str:
    """Return canonical UTF-8 SHA-256 hex digest for a morphism document string."""
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _py_normalize(vec: Sequence[float]) -> Tuple[float, ...]:
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in vals))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vals)
    inv = 1.0 / norm
    return tuple(x * inv for x in vals)


def _encode_f16_blob(vec: Sequence[float]) -> Tuple[int, bytes]:
    if not vec:
        return 0, b""
    if _NP is not None:
        arr = _NP.asarray(vec, dtype=_NP.float32).reshape(-1)
        dim = int(arr.shape[0])
        if dim == 0:
            return 0, b""
        nrm = float(_NP.linalg.norm(arr))
        if nrm > 1e-12:
            arr = arr / nrm
        else:
            arr = _NP.zeros((dim,), dtype=_NP.float32)
        return dim, _NP.ascontiguousarray(arr, dtype=_NP.float16).tobytes()
    u = _py_normalize(vec)
    import struct
    return len(u), struct.pack(f"<{len(u)}e", *u)


def _decode_f16_blob(blob: bytes, expected_dim: int) -> List[float]:
    if not blob or expected_dim <= 0:
        return []
    if _NP is not None:
        arr = _NP.frombuffer(blob, dtype=_NP.float16).astype(_NP.float32)
        if int(arr.shape[0]) != expected_dim:
            return []
        nrm = float(_NP.linalg.norm(arr))
        if nrm > 1e-12:
            arr = arr / nrm
        return arr.tolist()
    import struct
    if len(blob) != expected_dim * 2:
        return []
    vals = list(struct.unpack(f"<{expected_dim}e", blob))
    return list(_py_normalize(vals))


class PersistentEmbeddingCache:
    """SQLite-backed content-addressed float16 embedding cache keyed by (doc_sha256, embedder_id, dim)."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        default_p = getattr(settings, "embedding_cache_path", None) or (
            Path(settings.project_root) / "modules" / "embedding_cache.db"
        )
        self.db_path = Path(db_path) if db_path is not None else Path(default_p)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._hits = 0
        self._misses = 0

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA mmap_size = 67108864;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                doc_sha256  TEXT NOT NULL,
                embedder_id TEXT NOT NULL,
                dim         INTEGER NOT NULL,
                vec_f16     BLOB NOT NULL,
                updated_at  REAL NOT NULL,
                PRIMARY KEY (doc_sha256, embedder_id, dim)
            )
            """
        )
        conn.commit()
        self._conn = conn
        import atexit
        atexit.register(self.close)
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    def get_many(
        self,
        doc_hashes: Sequence[str],
        embedder_id: str,
        dim: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """Retrieve decoded unit-normalized vectors matching `(doc_sha256, embedder_id[, dim])`."""
        hashes = [str(h) for h in dict.fromkeys(doc_hashes) if h]
        if not hashes:
            return {}
        emb_id = str(embedder_id or "default").strip() or "default"
        out: Dict[str, List[float]] = {}
        with self._lock:
            if not self.db_path.exists():
                self._misses += len(hashes)
                return {}
            conn = self._ensure_conn()
            cur = conn.cursor()
            chunk_size = 450
            for start in range(0, len(hashes), chunk_size):
                chunk = hashes[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                if dim is not None and int(dim) > 0:
                    sql = (
                        f"SELECT doc_sha256, dim, vec_f16 FROM embedding_cache "
                        f"WHERE embedder_id = ? AND dim = ? AND doc_sha256 IN ({placeholders})"
                    )
                    params: List[Any] = [emb_id, int(dim), *chunk]
                else:
                    sql = (
                        f"SELECT doc_sha256, dim, vec_f16 FROM embedding_cache "
                        f"WHERE embedder_id = ? AND doc_sha256 IN ({placeholders})"
                    )
                    params = [emb_id, *chunk]
                for sha, row_dim, blob in cur.execute(sql, params).fetchall():
                    decoded = _decode_f16_blob(blob, int(row_dim))
                    if decoded:
                        out[str(sha)] = decoded
            self._hits += len(out)
            self._misses += max(0, len(hashes) - len(out))
        return out

    def put_many(
        self,
        entries: Sequence[Tuple[str, Sequence[float]]],
        embedder_id: str,
    ) -> int:
        """Quantize to unit float16 and persist `(doc_sha256, vector)` entries."""
        if not entries:
            return 0
        emb_id = str(embedder_id or "default").strip() or "default"
        now = time.time()
        rows: List[Tuple[str, str, int, bytes, float]] = []
        for sha, vec in entries:
            if not sha:
                continue
            dim, blob = _encode_f16_blob(vec)
            if dim > 0 and blob:
                rows.append((str(sha), emb_id, dim, blob, now))
        if not rows:
            return 0
        with self._lock:
            conn = self._ensure_conn()
            conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (doc_sha256, embedder_id, dim, vec_f16, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        return len(rows)

    def stats(self) -> Dict[str, int]:
        """Return cache size on disk and in-process hit/miss counts."""
        with self._lock:
            row_count = 0
            if self.db_path.exists():
                conn = self._ensure_conn()
                row = conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()
                row_count = int(row[0]) if row else 0
            return {
                "rows": row_count,
                "hits": self._hits,
                "misses": self._misses,
            }


_SHARED_EMBED_CACHES: Dict[Path, PersistentEmbeddingCache] = {}
_SHARED_EMBED_CACHES_LOCK = threading.RLock()


def get_shared_embedding_cache(db_path: Optional[Union[str, Path]] = None) -> PersistentEmbeddingCache:
    """Return process-wide cached PersistentEmbeddingCache instance for `db_path`."""
    default_p = getattr(settings, "embedding_cache_path", None) or (
        Path(settings.project_root) / "modules" / "embedding_cache.db"
    )
    resolved = (Path(db_path) if db_path is not None else Path(default_p)).resolve()
    with _SHARED_EMBED_CACHES_LOCK:
        inst = _SHARED_EMBED_CACHES.get(resolved)
        if inst is None:
            inst = PersistentEmbeddingCache(resolved)
            _SHARED_EMBED_CACHES[resolved] = inst
        return inst


def wrap_persistent_embed_fn(
    embed_fn: Optional[Callable[..., List[List[float]]]],
    embedder_id: str,
    *,
    dim: Optional[int] = None,
    cache_path: Optional[Union[str, Path]] = None,
) -> Optional[Callable[..., List[List[float]]]]:
    """Wrap an embedding callback so `mode='document'` hits/populates PersistentEmbeddingCache."""
    if embed_fn is None:
        return None
    cache = get_shared_embedding_cache(cache_path)
    emb_key = str(embedder_id or "default").strip() or "default"

    def _wrapped(texts: Sequence[str], *, mode: str = "document") -> List[List[float]]:
        text_list = [str(t) for t in texts]
        if not text_list:
            return []
        if mode != "document":
            return embed_fn(text_list, mode=mode)

        hashes = [compute_doc_sha256(t) for t in text_list]
        cached = cache.get_many(hashes, emb_key, dim=dim)
        missing_hashes: List[str] = []
        missing_texts: List[str] = []
        seen_miss = set()
        for h, txt in zip(hashes, text_list):
            if h not in cached and h not in seen_miss:
                seen_miss.add(h)
                missing_hashes.append(h)
                missing_texts.append(txt)

        if missing_texts:
            computed = embed_fn(missing_texts, mode="document")
            if len(computed) != len(missing_hashes):
                raise RuntimeError(
                    f"Embedder returned {len(computed)} vectors for {len(missing_hashes)} inputs."
                )
            to_store: List[Tuple[str, Sequence[float]]] = []
            for h, vec in zip(missing_hashes, computed):
                to_store.append((h, vec))
                cached[h] = list(vec) if not isinstance(vec, list) else vec
            cache.put_many(to_store, emb_key)

        return [cached[h] for h in hashes]

    return _wrapped


class DenseVectorIndex:
    """Contiguous unit-normalized float32 vector matrix for single-call BLAS cosine scoring."""

    def __init__(self, vectors: Sequence[Sequence[float]]) -> None:
        self._size = len(vectors)
        self._dim = len(vectors[0]) if vectors and len(vectors[0]) > 0 else 0
        self._np_mat = None
        self._py_vecs: Optional[List[Tuple[float, ...]]] = None
        if self._size == 0 or self._dim == 0:
            return
        if _NP is not None:
            mat = _NP.asarray(vectors, dtype=_NP.float32)
            norms = _NP.linalg.norm(mat, axis=1, keepdims=True)
            safe_norms = _NP.where(norms > 1e-12, norms, 1.0)
            zero_mask = (norms <= 1e-12).reshape(-1)
            mat = mat / safe_norms
            if zero_mask.any():
                mat[zero_mask] = 0.0
            self._np_mat = _NP.ascontiguousarray(mat, dtype=_NP.float32)
        else:
            self._py_vecs = [_py_normalize(v) for v in vectors]

    def __len__(self) -> int:
        return self._size

    def extend(self, extra_vectors: Sequence[Sequence[float]]) -> "DenseVectorIndex":
        """Return a new DenseVectorIndex appending `extra_vectors` without re-normalizing existing rows."""
        if not extra_vectors:
            return self
        extra_idx = DenseVectorIndex(extra_vectors)
        if self._size == 0:
            return extra_idx
        if extra_idx._size == 0:
            return self
        if self._np_mat is not None and extra_idx._np_mat is not None and _NP is not None:
            combined = DenseVectorIndex([])
            combined._size = self._size + extra_idx._size
            combined._dim = self._dim
            combined._np_mat = _NP.ascontiguousarray(
                _NP.vstack([self._np_mat, extra_idx._np_mat]), dtype=_NP.float32
            )
            return combined
        base_rows = list(self._py_vecs or ()) + list(extra_idx._py_vecs or ())
        return DenseVectorIndex(base_rows)

    def score_query(self, q_vec: Sequence[float]) -> List[float]:
        if self._size == 0:
            return []
        if self._np_mat is not None and _NP is not None:
            q = _NP.asarray(q_vec, dtype=_NP.float32).reshape(-1)
            if q.shape[0] != self._dim:
                return [0.0] * self._size
            qn = float(_NP.linalg.norm(q))
            if qn <= 1e-12:
                return [0.0] * self._size
            scores = self._np_mat @ (q / qn)
            return scores.tolist()
        q_u = _py_normalize(q_vec)
        return [
            sum(a * b for a, b in zip(row, q_u)) if len(row) == len(q_u) else 0.0
            for row in (self._py_vecs or ())
        ]

    def score_queries_batch(self, q_vecs: Sequence[Sequence[float]]) -> List[List[float]]:
        if not q_vecs:
            return []
        if self._size == 0:
            return [[] for _ in q_vecs]
        if self._np_mat is not None and _NP is not None:
            valid_rows: List[int] = []
            q_list: List[Any] = []
            for idx, qv in enumerate(q_vecs):
                q = _NP.asarray(qv, dtype=_NP.float32).reshape(-1)
                if q.shape[0] == self._dim:
                    qn = float(_NP.linalg.norm(q))
                    if qn > 1e-12:
                        valid_rows.append(idx)
                        q_list.append(q / qn)
            out: List[List[float]] = [[0.0] * self._size for _ in q_vecs]
            if q_list:
                q_mat = _NP.stack(q_list, axis=0)
                sim_mat = q_mat @ self._np_mat.T
                for orig_idx, row_scores in zip(valid_rows, sim_mat.tolist()):
                    out[orig_idx] = row_scores
            return out
        return [self.score_query(qv) for qv in q_vecs]


__all__ = [
    "PersistentEmbeddingCache",
    "DenseVectorIndex",
    "compute_doc_sha256",
    "get_shared_embedding_cache",
    "wrap_persistent_embed_fn",
]
