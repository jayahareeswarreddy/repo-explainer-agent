"""Hybrid retrieval: BM25 over code-aware tokens + dense vectors, fused with
reciprocal-rank fusion (RRF), plus exact-identifier and path boosts.

Why hybrid: embeddings find "where is auth handled?" but miss exact names like
`parse_repo_url`; BM25 is the reverse. RRF combines ranks, not raw scores, so
no per-repo score calibration is needed.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = set("""the a an and or of to in on for is are was be with as by at it this that from
if else return def class function const let var self import true false none null new
public private static void int str string""".split())


def tokenize(text: str) -> list[str]:
    """`parseRepoURL` -> parserepourl, parse, repo, url. snake_case likewise."""
    out = []
    for w in _WORD.findall(text):
        lw = w.lower()
        if len(lw) < 2 or lw in STOP:
            continue
        out.append(lw)
        if "_" in w or any(c.isupper() for c in w[1:]):
            for part in w.split("_"):
                for sub in _CAMEL.findall(part):
                    s = sub.lower()
                    if len(s) > 1 and s != lw and s not in STOP:
                        out.append(s)
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if self.n else 1.0
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                self.post[t].append((i, c))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for t in set(query_tokens):
            p = self.post.get(t)
            if not p:
                continue
            idf = self.idf[t]
            for i, tf in p:
                denom = tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                s[i] += idf * tf * (self.k1 + 1) / denom
        return s


@dataclass
class Hit:
    chunk_id: int
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    boosted: bool = False


def doc_text(path: str, symbols: list[str], text: str) -> str:
    """What gets indexed: path and symbol names are repeated so that a question
    naming a file or function matches strongly."""
    return f"{path} {path} {' '.join(symbols)} {' '.join(symbols)}\n{text}"


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    out: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for r, i in enumerate(ranking):
            out[i] += 1.0 / (k + r + 1)
    return out


def hybrid_search(query: str, bm25: BM25, matrix: np.ndarray | None, qvec: np.ndarray | None,
                  chunk_paths: list[str], chunk_symbols: list[list[str]], k: int = 8,
                  pool: int = 50, allowed: set[int] | None = None) -> list[Hit]:
    qt = tokenize(query)
    bm = bm25.scores(qt)
    # restrict BEFORE taking the top of each ranking, so a path filter cannot starve the results
    cand = np.array(sorted(allowed), dtype=int) if allowed is not None else np.arange(len(bm))
    if not len(cand):
        return []
    bm_c = bm[cand]
    bm_order = [int(cand[j]) for j in np.argsort(-bm_c)[:pool] if bm_c[j] > 0]
    dense_order: list[int] = []
    if matrix is not None and qvec is not None and len(matrix):
        embedded = cand[np.any(matrix[cand] != 0, axis=1)]  # chunks past the embedding cap have no vector
        if len(embedded):
            sims = matrix[embedded] @ qvec
            dense_order = [int(embedded[j]) for j in np.argsort(-sims)[:pool]]
    fused = rrf([r for r in (bm_order, dense_order) if r])

    # exact identifier / path mentions in the question are strong evidence
    idents = {w for w in re.findall(r"[A-Za-z_][\w.]*\w", query) if len(w) > 2}
    lower_idents = {w.lower() for w in idents}
    boosted = set()
    for i in list(fused) + bm_order[:pool]:
        path = chunk_paths[i].lower()
        base = path.rsplit("/", 1)[-1]
        syms = {s.split(".")[-1] for s in chunk_symbols[i]}
        if syms & idents or base in lower_idents or base.rsplit(".", 1)[0] in lower_idents or path in lower_idents:
            fused[i] = fused.get(i, 0) + 0.02
            boosted.add(i)

    bm_rank = {i: r for r, i in enumerate(bm_order)}
    dn_rank = {i: r for r, i in enumerate(dense_order)}
    ordered = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
    return [Hit(i, s, bm_rank.get(i), dn_rank.get(i), i in boosted) for i, s in ordered]
