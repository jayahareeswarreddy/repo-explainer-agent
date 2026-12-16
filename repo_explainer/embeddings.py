"""Embedding providers.

`JinaEmbedder` calls the Jina API (no local model, tiny RAM), with
- task-specific embeddings (retrieval.passage vs retrieval.query),
- Matryoshka truncation to `EMBED_DIMS`,
- a content-addressed SQLite cache: re-indexing a new commit only embeds the
  chunks whose text changed, and a restart does not re-spend quota.

With no API key the app runs keyword-only (BM25), so it still works for free.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np
import requests

from .config import SETTINGS, Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], task: str,
              progress: Callable[[int, int], None] | None = None) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)


class VectorCache:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vec (k TEXT PRIMARY KEY, v BLOB)")
        self.db.commit()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                # only '?' placeholders are interpolated; values are bound parameters
                q = f"SELECT k, v FROM vec WHERE k IN ({','.join('?' * len(part))})"  # nosec B608
                for k, v in self.db.execute(q, part):
                    out[k] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, items: list[tuple[str, np.ndarray]]):
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO vec VALUES (?, ?)",
                                [(k, v.astype(np.float32).tobytes()) for k, v in items])
            self.db.commit()


class JinaEmbedder:
    URL = "https://api.jina.ai/v1/embeddings"

    def __init__(self, settings: Settings = SETTINGS, session: requests.Session | None = None,
                 cache: VectorCache | None = None):
        self.s = settings
        self.http = session or requests.Session()
        self.cache = cache or VectorCache(os.path.join(settings.cache_dir, "vectors.sqlite"))
        self.name = f"jina:{settings.jina_model}:{settings.embed_dims}"

    def _key(self, text: str, task: str) -> str:
        return hashlib.sha256(f"{self.name}|{task}|{text}".encode()).hexdigest()

    def _call(self, batch: list[str], task: str) -> list[list[float]]:
        for attempt in range(6):
            try:
                r = self.http.post(self.URL, timeout=60, headers={
                    "Authorization": f"Bearer {self.s.jina_api_key}", "Content-Type": "application/json"},
                    json={"model": self.s.jina_model, "input": batch, "task": task,
                          "dimensions": self.s.embed_dims, "truncate": True})
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200:
                return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(5 * (attempt + 1), 20))
                continue
            raise RuntimeError(f"Embedding API error {r.status_code}")
        raise RuntimeError("Embedding API is rate limited; try again in a minute.")

    def embed(self, texts, task, progress=None):
        keys = [self._key(t, task) for t in texts]
        cached = self.cache.get_many(keys) if task == "retrieval.passage" else {}
        todo = [i for i, k in enumerate(keys) if k not in cached]
        vecs: dict[int, np.ndarray] = {i: cached[k] for i, k in enumerate(keys) if k in cached}
        done = len(texts) - len(todo)
        if progress:
            progress(done, len(texts))
        bs = 32
        for b in range(0, len(todo), bs):
            idxs = todo[b:b + bs]
            out = self._call([texts[i] for i in idxs], task)
            fresh = []
            for i, v in zip(idxs, out, strict=True):
                arr = np.asarray(v, dtype=np.float32)
                vecs[i] = arr
                fresh.append((keys[i], arr))
            if task == "retrieval.passage":
                self.cache.put_many(fresh)
            done += len(idxs)
            if progress:
                progress(done, len(texts))
        if not texts:
            return np.zeros((0, self.s.embed_dims), dtype=np.float32)
        return _normalize(np.stack([vecs[i] for i in range(len(texts))]))


class HashEmbedder:
    """Deterministic, offline embedder (feature hashing). Used by tests and the
    eval harness to exercise the dense path without network access."""

    def __init__(self, dims: int = 256):
        self.dims = dims
        self.name = f"hash:{dims}"

    def embed(self, texts, task, progress=None):
        from .search import tokenize
        m = np.zeros((len(texts), self.dims), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode(), usedforsecurity=False).hexdigest()[:8], 16)
                m[i, h % self.dims] += 1.0 if (h >> 31) & 1 else -1.0
        if progress:
            progress(len(texts), len(texts))
        return _normalize(m)


def default_embedder(settings: Settings = SETTINGS) -> Embedder | None:
    return JinaEmbedder(settings) if settings.jina_api_key else None
