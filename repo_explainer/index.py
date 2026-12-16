"""Per-commit repository indexes and the store that builds, caches and shares them.

- An index is keyed by `owner/repo@<40-char sha>` and never mutated after it
  is built, so any number of sessions can read it without locks.
- `IndexStore` keeps the most recently used indexes in memory (LRU), writes a
  compressed snapshot of the extracted files to disk (restart = no re-download,
  and the vector cache means no re-embedding), and de-duplicates concurrent
  builds of the same commit.
- Builds run on a worker thread and publish progress events that the UI streams.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import SETTINGS, Settings
from .embeddings import Embedder, default_embedder
from .github import ExtractStats, GitHubClient, RepoError, RepoRef, extract_files, is_auxiliary, parse_repo_url, priority
from .graph import CodeGraph, build_graph
from .parsing import Chunk, ParsedFile, chunk_file, parse_file
from .search import BM25, Hit, doc_text, hybrid_search, tokenize


@dataclass
class RepoIndex:
    owner: str
    name: str
    ref: str
    sha: str
    files: dict[str, str]
    all_paths: list[str]
    parsed: dict[str, ParsedFile]
    chunks: list[Chunk]
    bm25: BM25
    matrix: np.ndarray | None
    graph: CodeGraph
    stats: dict
    embedder: Embedder | None = None
    built_at: float = field(default_factory=time.time)

    @property
    def key(self) -> str:
        return f"{self.owner}/{self.name}@{self.sha}"

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    def github_url(self, path: str, start: int | None = None, end: int | None = None) -> str:
        """Permalink pinned to the indexed commit, so a citation never drifts."""
        url = f"https://github.com/{self.owner}/{self.name}/blob/{self.sha}/{path}"
        if start:
            url += f"#L{start}" + (f"-L{end}" if end and end != start else "")
        return url

    def resolve_path(self, path: str) -> str | None:
        p = (path or "").strip().strip("`").lstrip("./").lstrip("/")
        if not p:
            return None
        if p in self.files:
            return p
        cands = [f for f in self.files if f.endswith("/" + p)]
        return cands[0] if len(cands) == 1 else None

    def line_count(self, path: str) -> int:
        return self.files[path].count("\n") + 1

    def read(self, path: str, start: int = 1, end: int | None = None) -> tuple[str, int, int]:
        lines = self.files[path].split("\n")
        start = max(1, start)
        end = min(len(lines), end or len(lines))
        return "\n".join(lines[start - 1:end]), start, end

    def search(self, query: str, k: int = 8, path_prefix: str | None = None) -> list[Hit]:
        qvec = None
        if self.matrix is not None and self.embedder is not None:
            try:
                qvec = self.embedder.embed([query], "retrieval.query")[0]
            except Exception:  # dense is an enhancement; keyword search still answers
                qvec = None
        allowed = None
        if path_prefix:
            allowed = {c.id for c in self.chunks if c.path.startswith(path_prefix)}
        hits = hybrid_search(query, self.bm25, self.matrix, qvec,
                             [c.path for c in self.chunks], [c.symbols for c in self.chunks],
                             k=k * 2, allowed=allowed)
        # tests/docs/examples stay findable but rank below matching source code
        for h in hits:
            if is_auxiliary(self.chunks[h.chunk_id].path):
                h.score *= 0.8
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def find_symbol(self, name: str) -> list:
        name = name.strip().split(".")[-1].rstrip("()")
        return self.graph.symbols.get(name, [])

    def tree(self) -> list[dict]:
        return [{"path": p, "indexed": p in self.files} for p in self.all_paths]

    def summary(self) -> dict:
        return {"repo": self.full_name, "branch": self.ref, "sha": self.sha, "key": self.key,
                "num_files": len(self.files), "num_chunks": len(self.chunks),
                "num_symbols": sum(len(p.symbols) for p in self.parsed.values()),
                "num_edges": len(self.graph.edges), "dense": self.matrix is not None, **self.stats}


# ------------------------------------------------------------------ building

def build_index(owner: str, name: str, ref: str, sha: str, files: dict[str, str], all_paths: list[str],
                stats: dict, embedder: Embedder | None, settings: Settings = SETTINGS,
                emit=lambda *a, **k: None) -> RepoIndex:
    emit("parse", message=f"Parsing {len(files)} files")
    parsed = {p: parse_file(p, t) for p, t in files.items()}
    chunks: list[Chunk] = []
    order = sorted(files, key=lambda p: -priority(p, len(files[p])))
    for p in order:
        if len(chunks) >= settings.max_chunks:
            stats["chunks_capped"] = True
            break
        chunks.extend(chunk_file(parsed[p], files[p], start_id=len(chunks)))
    chunks = chunks[: settings.max_chunks]
    for i, c in enumerate(chunks):
        c.id = i
    emit("graph", message="Resolving imports and calls")
    graph = build_graph(parsed, files, all_paths)
    bm25 = BM25([tokenize(doc_text(c.path, c.symbols, c.text)) for c in chunks])

    matrix = None
    if embedder is not None and chunks:
        # embed the most useful chunks first if the repo exceeds the quota cap
        ranked = sorted(chunks, key=lambda c: (-priority(c.path, 0) - 100 * graph.rank.get(c.path, 0), c.id))
        chosen = ranked[: settings.max_embed_chunks]
        texts = [f"{c.path}\n{' '.join(c.symbols)}\n{c.text[:6000]}" for c in chosen]
        try:
            vecs = embedder.embed(texts, "retrieval.passage",
                                  progress=lambda d, t: emit("embed", done=d, total=t,
                                                             message=f"Embedding {d}/{t} chunks"))
            matrix = np.zeros((len(chunks), vecs.shape[1]), dtype=np.float32)
            for c, v in zip(chosen, vecs, strict=True):
                matrix[c.id] = v
            stats["embedded_chunks"] = len(chosen)
        except Exception as e:
            stats["dense_error"] = str(e)[:200]
            emit("warn", message="Semantic embeddings unavailable; using keyword search only.")
    return RepoIndex(owner, name, ref, sha, files, all_paths, parsed, chunks, bm25, matrix, graph,
                     stats, embedder)


# ------------------------------------------------------------------ jobs/store

class BuildJob:
    def __init__(self, request: str):
        self.id = uuid.uuid4().hex
        self.request = request
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.done = False
        self.index: RepoIndex | None = None  # cleared when the store evicts it, so jobs never pin memory
        self.key: str | None = None
        self.summary: dict | None = None
        self.error: RepoError | None = None
        self.created = time.time()

    def emit(self, stage: str, **data):
        with self.cond:
            self.events.append({"stage": stage, "t": round(time.time() - self.created, 2), **data})
            if len(self.events) > 400:  # keep the newest, never grow without bound
                self.events = self.events[:1] + self.events[-300:]
            self.cond.notify_all()

    def finish(self, index: RepoIndex | None = None, error: RepoError | None = None):
        with self.cond:
            self.index, self.error, self.done = index, error, True
            if index is not None:
                self.key, self.summary = index.key, index.summary()
            self.cond.notify_all()

    def wait(self, timeout: float = 600) -> RepoIndex:
        with self.cond:
            self.cond.wait_for(lambda: self.done, timeout=timeout)
        if self.error:
            raise self.error
        if not self.index:
            if self.done:
                raise RepoError("That index was released from memory; load the repository again.", 409)
            raise RepoError("Indexing timed out.", 504)
        return self.index

    def stream(self, heartbeat: float = 10.0) -> Iterator[dict]:
        sent = 0
        while True:
            with self.cond:
                if sent >= len(self.events) and not self.done:
                    self.cond.wait(timeout=heartbeat)
                new = self.events[sent:]
                sent = len(self.events)
                done = self.done
            if not new and not done:
                yield {"stage": "heartbeat"}
            yield from new
            if done:
                return


class IndexStore:
    def __init__(self, settings: Settings = SETTINGS, github: GitHubClient | None = None,
                 embedder: Embedder | None | str = "default"):
        self.s = settings
        self.gh = github or GitHubClient(settings)
        self.embedder = default_embedder(settings) if embedder == "default" else embedder
        self.lock = threading.Lock()
        self.lru: OrderedDict[str, RepoIndex] = OrderedDict()
        self.building: dict[str, BuildJob] = {}
        self.jobs: OrderedDict[str, BuildJob] = OrderedDict()
        self.ref_cache: dict[tuple, tuple[float, str, str]] = {}
        self.slots = threading.BoundedSemaphore(2)  # at most two builds share the RAM
        self.snap_dir = os.path.join(settings.cache_dir, "snapshots")

    # --- public ---------------------------------------------------------
    def get(self, key: str) -> RepoIndex | None:
        with self.lock:
            idx = self.lru.get(key)
            if idx:
                self.lru.move_to_end(key)
            return idx

    def job(self, job_id: str) -> BuildJob | None:
        with self.lock:
            return self.jobs.get(job_id)

    def start(self, repo_url: str) -> BuildJob:
        ref = parse_repo_url(repo_url)  # validate before spawning anything
        job = BuildJob(repo_url)
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > 50:
                self.jobs.popitem(last=False)
        threading.Thread(target=self._run, args=(job, ref), daemon=True).start()
        return job

    def ensure(self, key: str, admit: Callable[[], None] | None = None) -> RepoIndex:
        """Return the index for a key. If it was evicted, rebuild it from the local
        snapshot only: a key alone never triggers a download, so read endpoints cannot
        be used to fetch arbitrary repositories. `admit` runs only when this call is the
        one that actually rebuilds (callers use it to charge a rate limit)."""
        idx = self.get(key)
        if idx:
            return idx
        m = re.match(r"^([^/]+)/([^@]+)@([0-9a-f]{40})$", key)
        if not m:
            raise RepoError("Unknown repository index; load the repo again.", 404)
        job = BuildJob(key)
        self._run(job, RepoRef(m.group(1), m.group(2), m.group(3)), allow_download=False, admit=admit)
        return job.wait()

    # --- internals --------------------------------------------------------
    def _resolve(self, ref: RepoRef) -> tuple[str, str]:
        ck = (ref.owner.lower(), ref.name.lower(), ref.ref)
        hit = self.ref_cache.get(ck)
        if hit and time.time() - hit[0] < 300:
            return hit[1], hit[2]
        label, sha = self.gh.resolve(ref)
        self.ref_cache[ck] = (time.time(), label, sha)
        if len(self.ref_cache) > 500:
            self.ref_cache.clear()
        return label, sha

    def _run(self, job: BuildJob, ref: RepoRef, allow_download: bool = True,
             admit: Callable[[], None] | None = None):
        try:
            job.emit("resolve", message=f"Resolving {ref.full_name}")
            label, sha = self._resolve(ref)
            key = f"{ref.owner}/{ref.name}@{sha}"
            job.emit("resolved", ref=label, sha=sha, message=f"{label} @ {sha[:7]}")
            with self.lock:
                if key in self.lru:
                    self.lru.move_to_end(key)
                    idx = self.lru[key]
                    owner_job = None
                else:
                    idx = None
                    owner_job = self.building.get(key)
                    if owner_job is None:
                        self.building[key] = job
            if idx:
                job.emit("cached", message="Already indexed (cache hit)")
                job.finish(idx)
                return
            if owner_job is not None:
                job.emit("waiting", message="Another request is indexing this commit; sharing its result")
                job.finish(owner_job.wait())
                return
            try:
                if admit:
                    admit()
                with self.slots:
                    idx = self._build(job, ref, label, sha, allow_download)
                with self.lock:
                    self.lru[key] = idx
                    while len(self.lru) > self.s.max_indexes_in_memory:
                        evicted, _ = self.lru.popitem(last=False)
                        for j in self.jobs.values():  # finished jobs keep only their summary
                            if j.index is not None and j.key == evicted:
                                j.index = None
                job.emit("done", message="Ready", summary=idx.summary())
                job.finish(idx)
            finally:
                with self.lock:
                    self.building.pop(key, None)
        except RepoError as e:
            job.emit("error", message=str(e))
            job.finish(error=e)
        except Exception as e:  # never leak internals to the client
            err = RepoError(f"Indexing failed ({type(e).__name__}).", 500)
            job.emit("error", message=str(err))
            job.finish(error=err)

    def _snap_path(self, ref: RepoRef, sha: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{ref.owner}__{ref.name}__{sha}")
        return os.path.join(self.snap_dir, safe + ".json.gz")

    def _build(self, job: BuildJob, ref: RepoRef, label: str, sha: str, allow_download: bool = True) -> RepoIndex:
        snap = self._snap_path(ref, sha)
        files = all_paths = None
        stats: dict = {}
        if os.path.exists(snap):
            try:
                with gzip.open(snap, "rt", encoding="utf-8") as fh:
                    data = json.load(fh)
                files, all_paths, stats = data["files"], data["all_paths"], data["stats"]
                job.emit("snapshot", message="Loaded files from local snapshot")
            except (OSError, ValueError, KeyError):
                files = None
        if files is None:
            if not allow_download:
                raise RepoError("This repository is no longer loaded on the server; load it again.", 404)
            job.emit("download", message="Downloading archive", bytes=0)
            archive = self.gh.download_archive(
                ref, sha, progress=lambda n: job.emit("download", bytes=n, message=f"Downloading {n / 2**20:.1f} MB")
                if n % (1024 * 1024) < 65536 else None)
            with archive:
                job.emit("extract", message="Selecting and extracting files")
                files, all_paths, st = extract_files(archive, self.s)
            stats = asdict(st) if isinstance(st, ExtractStats) else dict(st)
            if not files:
                raise RepoError("No readable source files found in this repository.", 422)
            self._write_snapshot(snap, files, all_paths, stats)
        return build_index(ref.owner, ref.name, label, sha, files, all_paths, dict(stats), self.embedder,
                           self.s, emit=job.emit)

    def _write_snapshot(self, path: str, files, all_paths, stats):
        try:
            os.makedirs(self.snap_dir, exist_ok=True)
            tmp = path + ".tmp"
            with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                json.dump({"files": files, "all_paths": all_paths, "stats": stats}, fh)
            os.replace(tmp, path)
            snaps = sorted((os.path.join(self.snap_dir, f) for f in os.listdir(self.snap_dir)),
                           key=os.path.getmtime)
            for old in snaps[:-20]:  # bounded disk use
                os.remove(old)
        except OSError:
            pass  # a cache, not a requirement
