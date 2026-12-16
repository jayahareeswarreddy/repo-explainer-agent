"""Retrieval benchmark: v1-style baseline vs the v2 evidence pipeline.

    python eval/run_eval.py            # keyword-only (no API keys needed)
    JINA_API_KEY=... python eval/run_eval.py   # adds dense vectors (hybrid)

Baseline ("v1-style") reproduces the original app's retrieval shape: fixed
60-line windows with 10-line overlap, top-4 chunks, no symbol lookup, no
file prioritisation. Its scorer here is BM25 because the original dense-only
scorer needs an embedding key; with JINA_API_KEY set the baseline uses dense
cosine like v1 did.

Metrics: hit@k (any expected file among the first k sources) and MRR.
Writes eval/results.md.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from repo_explainer import agent  # noqa: E402
from repo_explainer.config import Settings  # noqa: E402
from repo_explainer.embeddings import default_embedder  # noqa: E402
from repo_explainer.index import IndexStore  # noqa: E402
from repo_explainer.search import BM25, tokenize  # noqa: E402


def v1_chunks(files: dict[str, str]):
    out = []
    for path, text in files.items():
        lines = text.split("\n")
        i = 0
        while i < len(lines):
            out.append((path, "\n".join(lines[i:i + 60])))
            if i + 60 >= len(lines):
                break
            i += 50
    return out


def v1_rank(index, question: str, embedder) -> list[str]:
    chunks = v1_chunks(index.files)
    if embedder is not None:
        m = embedder.embed([t for _, t in chunks], "retrieval.passage")
        q = embedder.embed([question], "retrieval.query")[0]
        order = np.argsort(-(m @ q))[:4]
    else:
        order = np.argsort(-BM25([tokenize(t) for _, t in chunks]).scores(tokenize(question)))[:4]
    return [chunks[int(i)][0] for i in order]


def v2_rank(index, question: str) -> list[str]:
    ev = agent.gather(index, question, [], agent.detect_intent(question))
    return [e.path for e in ev.items if e.kind == "code"]


def score(ranked: list[str], expect: list[str], k: int) -> tuple[bool, float]:
    hit = any(p in expect for p in ranked[:k])
    rr = next((1.0 / (i + 1) for i, p in enumerate(ranked) if p in expect), 0.0)
    return hit, rr


def main():
    spec = json.load(open(os.path.join(ROOT, "eval", "questions.json"), encoding="utf-8"))
    settings = Settings(cache_dir=os.path.join(ROOT, ".cache"))
    embedder = default_embedder(settings)
    store = IndexStore(settings, embedder=embedder)
    indexes = {name: store.start(url).wait() for name, url in spec["repos"].items()}
    rows, agg = [], {"v1": {"h1": 0, "h4": 0, "rr": 0.0}, "v2": {"h1": 0, "h4": 0, "rr": 0.0}}
    t0 = time.time()
    for item in spec["questions"]:
        idx = indexes[item["repo"]]
        r1, r2 = v1_rank(idx, item["q"], embedder), v2_rank(idx, item["q"])
        for name, ranked in (("v1", r1), ("v2", r2)):
            h1, rr = score(ranked, item["expect"], 1)
            h4, _ = score(ranked, item["expect"], 4)
            agg[name]["h1"] += h1
            agg[name]["h4"] += h4
            agg[name]["rr"] += rr
        rows.append((item["repo"], item["q"], score(r1, item["expect"], 4)[0], score(r2, item["expect"], 4)[0],
                     r2[0] if r2 else "-"))
    n = len(spec["questions"])
    mode = "hybrid (BM25 + Jina dense)" if embedder else "keyword-only (BM25; no embedding key)"
    lines = ["# Retrieval benchmark\n", f"Mode: **{mode}** · {n} questions · 3 repos pinned to commits · "
             f"{time.time() - t0:.1f}s\n", "| Pipeline | hit@1 | hit@4 | MRR |", "|---|---|---|---|"]
    for name, label in (("v1", "v1-style (60-line windows, top-4)"), ("v2", "v2 evidence pipeline")):
        a = agg[name]
        lines.append(f"| {label} | {a['h1'] / n:.0%} | {a['h4'] / n:.0%} | {a['rr'] / n:.2f} |")
    lines += ["", "| Repo | Question | v1 hit@4 | v2 hit@4 | v2 first source |", "|---|---|---|---|---|"]
    lines += [f"| {r} | {q} | {'✓' if a else '✗'} | {'✓' if b else '✗'} | `{top}` |" for r, q, a, b, top in rows]
    out = "\n".join(lines) + "\n"
    open(os.path.join(ROOT, "eval", "results.md"), "w", encoding="utf-8").write(out)
    sys.stdout.reconfigure(encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
