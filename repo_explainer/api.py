"""HTTP API and static workspace.

Every repo-scoped call carries the immutable index `key` (owner/repo@sha), so
browser tabs and users are isolated without server-side "current repo" state.
The legacy `/ingest` + `/ask` endpoints are kept for backward compatibility and
use a per-session current repo instead of the old process-wide global.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, analysis, diagram
from .agent import answer, answer_events
from .config import SETTINGS, Settings
from .github import RepoError
from .index import IndexStore, RepoIndex
from .llm import LLM, default_llm
from .parsing import language_of
from .sessions import RateLimiter, SessionStore

log = logging.getLogger("repo_explainer")

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
KEY_RE = r"^[A-Za-z0-9-]{1,39}/[A-Za-z0-9._-]{1,100}@[0-9a-f]{40}$"

CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
       "form-action 'self'")


class IndexReq(BaseModel):
    repo_url: str = Field(min_length=3, max_length=400)


class AskReq(BaseModel):
    key: str = Field(pattern=KEY_RE)
    question: str = Field(min_length=1, max_length=4000)
    deep: bool = False


class LegacyAskReq(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    deep: bool = False


class TraceReq(BaseModel):
    key: str = Field(pattern=KEY_RE)
    symbol: str = Field(min_length=1, max_length=200)
    narrate: bool = True


class CompareReq(BaseModel):
    key: str = Field(pattern=KEY_RE)
    base: str = Field(min_length=1, max_length=200)
    head: str = Field(min_length=1, max_length=200)


class KeyReq(BaseModel):
    key: str = Field(pattern=KEY_RE)


def sse(event: dict) -> str:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(settings: Settings = SETTINGS, store: IndexStore | None = None,
               llm: LLM | None | str = "default") -> FastAPI:
    app = FastAPI(title="Repo Explainer", version=__version__, docs_url="/api/docs", redoc_url=None)
    store = store or IndexStore(settings)
    model = default_llm(settings) if llm == "default" else llm
    sessions = SessionStore(settings.session_ttl_s, settings.max_sessions, settings.history_turns)
    limiter = RateLimiter()
    trusted_proxies = int(os.environ.get("TRUSTED_PROXIES", "1" if os.environ.get("RENDER") else "0"))
    cache_lock = threading.Lock()
    result_cache: OrderedDict[tuple, dict] = OrderedDict()
    app.state.store, app.state.llm, app.state.sessions = store, model, sessions

    def cached(key: tuple, fn):
        with cache_lock:
            if key in result_cache:
                result_cache.move_to_end(key)
                return result_cache[key]
        val = fn()
        with cache_lock:
            result_cache[key] = val
            while len(result_cache) > 64:
                result_cache.popitem(last=False)
        return val

    # ---------------------------------------------------------------- helpers
    def client_ip(request: Request) -> str:
        xff = request.headers.get("x-forwarded-for")
        if xff and trusted_proxies > 0:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if len(parts) >= trusted_proxies:
                return parts[-trusted_proxies]  # rightmost value added by our own proxy, not spoofable
        return request.client.host if request.client else "unknown"

    def session_for(request: Request):
        return sessions.get_or_create(request.cookies.get("rx_sid"))

    def with_cookie(resp: Response, request: Request, sess) -> Response:
        secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        resp.set_cookie("rx_sid", sess.id, httponly=True, samesite="lax", secure=secure, max_age=settings.session_ttl_s)
        return resp

    def limited(request: Request, bucket: str, limit: int):
        if not limiter.allow(client_ip(request), bucket, limit):
            return JSONResponse({"error": "Rate limit reached. Please wait a few minutes."}, status_code=429)
        return None

    def get_index(key: str, request: Request) -> RepoIndex:
        if not re.match(KEY_RE, key or ""):
            raise RepoError("Invalid repository key.", 400)

        def admit():  # rebuilding an evicted index costs as much as an ingest: charge it like one
            if not limiter.allow(client_ip(request), "ingest", settings.rl_ingest):
                raise RepoError("Rate limit reached. Please wait a few minutes.", 429)
        return store.ensure(key, admit=admit)

    @app.exception_handler(RepoError)
    async def repo_error(_req, exc: RepoError):
        return JSONResponse({"error": str(exc)}, status_code=exc.status)

    @app.exception_handler(Exception)
    async def unexpected(req, exc: Exception):  # never leak stack traces or internals
        log.error("unhandled error on %s %s", req.method, req.url.path, exc_info=exc)
        return JSONResponse({"error": f"Internal error ({type(exc).__name__})."}, status_code=500)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        return resp

    # ---------------------------------------------------------------- pages
    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"), headers={"Cache-Control": "no-cache"})

    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "version": __version__, "llm": getattr(model, "name", None),
                "embeddings": getattr(store.embedder, "name", None) or "keyword-only",
                "indexes_in_memory": len(store.lru)}

    # ---------------------------------------------------------------- indexing
    @app.post("/api/index")
    def start_index(req: IndexReq, request: Request):
        blocked = limited(request, "ingest", settings.rl_ingest)
        if blocked:
            return blocked
        job = store.start(req.repo_url)
        sess = session_for(request)
        return with_cookie(JSONResponse({"job_id": job.id}), request, sess)

    @app.get("/api/index/{job_id}/events")
    def index_events(job_id: str):
        job = store.job(job_id)
        if not job:
            raise RepoError("Unknown job.", 404)

        def gen() -> Iterator[str]:
            for ev in job.stream():
                if ev["stage"] == "heartbeat":
                    yield ": keep-alive\n\n"
                    continue
                yield sse({"type": "progress", **ev})
            if job.summary:
                yield sse({"type": "ready", "summary": job.summary})
            else:
                yield sse({"type": "error", "message": str(job.error) if job.error else "Indexing failed."})
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/repo")
    def repo_summary(key: str, request: Request):
        idx = get_index(key, request)
        return {**idx.summary(), "entry_points": idx.graph.entry_points[:8]}

    @app.get("/api/tree")
    def tree(key: str, request: Request):
        return {"tree": get_index(key, request).tree()}

    @app.get("/api/file")
    def read_file(key: str, request: Request, path: str = Query(max_length=500)):
        idx = get_index(key, request)
        p = idx.resolve_path(path)
        if not p:
            raise RepoError("File not indexed (binary, too large, or outside the selection).", 404)
        pf = idx.parsed[p]
        return {"path": p, "language": language_of(p), "text": idx.files[p], "lines": idx.line_count(p),
                "parser": pf.parser, "symbols": [s.to_dict() for s in pf.symbols][:400],
                "imports": [e.to_dict() for e in idx.graph.out_edges(p)],
                "imported_by": [e.to_dict() for e in idx.graph.in_edges(p)],
                "external": dict(idx.graph.external.get(p, {})), "url": idx.github_url(p)}

    @app.get("/api/symbols")
    def symbols(key: str, request: Request, q: str = Query("", max_length=100)):
        idx = get_index(key, request)
        ql = q.lower()
        out = []
        for name, defs in idx.graph.symbols.items():
            if ql in name.lower():
                out += [d.to_dict() for d in defs]
            if len(out) > 60:
                break
        out.sort(key=lambda d: (d["name"].lower() != ql, len(d["name"])))
        return {"symbols": out[:50]}

    @app.get("/api/search")
    def search(key: str, request: Request, q: str = Query(min_length=1, max_length=300)):
        idx = get_index(key, request)
        hits = idx.search(q, k=12)
        return {"results": [{"path": idx.chunks[h.chunk_id].path, "start": idx.chunks[h.chunk_id].start,
                             "end": idx.chunks[h.chunk_id].end, "symbols": idx.chunks[h.chunk_id].symbols,
                             "score": round(h.score, 4), "keyword_rank": h.bm25_rank, "semantic_rank": h.dense_rank,
                             "preview": idx.chunks[h.chunk_id].text[:300]} for h in hits]}

    # ---------------------------------------------------------------- Q&A
    @app.post("/api/ask")
    def ask(req: AskReq, request: Request):
        blocked = limited(request, "ask", settings.rl_ask)
        if blocked:
            return blocked
        idx = get_index(req.key, request)
        sess = session_for(request)
        hist = sess.history(idx.key)
        result = answer(idx, req.question, list(hist), model, deep=req.deep)
        hist.append((req.question, result.get("answer", "")))
        return with_cookie(JSONResponse(result), request, sess)

    @app.post("/api/ask/stream")
    def ask_stream(req: AskReq, request: Request):
        blocked = limited(request, "ask", settings.rl_ask)
        if blocked:
            return blocked
        idx = get_index(req.key, request)
        sess = session_for(request)
        hist = sess.history(idx.key)

        def gen() -> Iterator[str]:
            final = ""
            try:
                for ev in answer_events(idx, req.question, list(hist), model, deep=req.deep):
                    if ev["type"] == "done":
                        final = ev.get("answer", "")
                    yield sse(ev)
            except RepoError as e:
                yield sse({"type": "error", "message": str(e)})
            except Exception as e:
                yield sse({"type": "error", "message": f"Answer failed ({type(e).__name__})."})
            if final:
                hist.append((req.question, final))
        resp = StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return with_cookie(resp, request, sess)

    @app.post("/api/session/reset")
    def reset(req: KeyReq, request: Request):
        sess = session_for(request)
        sess.history(req.key).clear()
        return with_cookie(JSONResponse({"ok": True}), request, sess)

    # ---------------------------------------------------------------- diagrams
    @app.get("/api/diagram")
    def get_diagram(key: str, request: Request, enrich: bool = False, include_aux: bool = False,
                    component: str | None = Query(None, max_length=20)):
        idx = get_index(key, request)

        def build():
            d = diagram.build_components(idx, include_aux=include_aux)
            diagram.validate(d, idx)
            if enrich:
                diagram.enrich(d, idx, model)
            d["mermaid"] = diagram.to_mermaid(d)
            return d
        comp = cached((idx.key, "diagram", enrich and model is not None, include_aux), build)
        if component:
            node = next((n for n in comp["nodes"] if n["id"] == component), None)
            if not node:
                raise RepoError("Unknown component.", 404)
            fl = diagram.file_level(idx, node)
            diagram.validate(fl, idx)
            fl["mermaid"] = diagram.to_mermaid(fl)
            return fl
        return comp

    # ---------------------------------------------------------------- analyses
    @app.get("/api/analysis/{kind}")
    def run_analysis(kind: str, key: str, request: Request, narrate: bool = False):
        idx = get_index(key, request)
        if narrate:
            blocked = limited(request, "ask", settings.rl_ask)
            if blocked:
                return blocked
        if kind == "security":
            facts = cached((idx.key, "security"), lambda: analysis.security_scan(idx))
        elif kind == "api":
            facts = cached((idx.key, "api"), lambda: analysis.api_map(idx))
        elif kind == "onboarding":
            facts = cached((idx.key, "onboarding"), lambda: analysis.onboarding_facts(idx))
        else:
            raise RepoError("Unknown analysis.", 404)
        out = dict(facts)
        if narrate and kind in {"security", "onboarding"}:
            out["narrative"] = cached((idx.key, kind, "narrative", bool(model)),
                                      lambda: analysis.narrate(idx, model, kind, facts))
        return out

    @app.post("/api/trace")
    def trace(req: TraceReq, request: Request):
        idx = get_index(req.key, request)
        t = analysis.trace(idx, req.symbol)
        if req.narrate:
            blocked = limited(request, "ask", settings.rl_ask)
            if blocked:
                return blocked
            t["narrative"] = analysis.narrate(idx, model, "trace", t)
        return t

    @app.post("/api/compare")
    def compare(req: CompareReq, request: Request):
        blocked = limited(request, "ask", settings.rl_ask)
        if blocked:
            return blocked
        idx = get_index(req.key, request)
        return cached((idx.key, "compare", req.base, req.head, bool(model)),
                      lambda: analysis.compare(idx, store.gh, req.base, req.head, model))

    # ---------------------------------------------------------------- legacy API (v1 compatible)
    @app.post("/ingest", tags=["legacy"])
    def legacy_ingest(req: IndexReq, request: Request):
        blocked = limited(request, "ingest", settings.rl_ingest)
        if blocked:
            return blocked
        idx = store.start(req.repo_url).wait()
        sess = session_for(request)
        sess.current_key = idx.key
        s = idx.summary()
        return with_cookie(JSONResponse({"repo": s["repo"], "branch": s["branch"], "num_files": s["num_files"],
                                         "num_chunks": s["num_chunks"], "sha": s["sha"], "key": s["key"]}),
                           request, sess)

    @app.post("/ask", tags=["legacy"])
    def legacy_ask(req: LegacyAskReq, request: Request):
        sess = session_for(request)
        if not sess.current_key:
            return JSONResponse({"error": "Load a repo first."}, status_code=400)
        blocked = limited(request, "ask", settings.rl_ask)
        if blocked:
            return blocked
        idx = get_index(sess.current_key, request)
        hist = sess.history(idx.key)
        result = answer(idx, req.question, list(hist), model, deep=req.deep)
        hist.append((req.question, result.get("answer", "")))
        result["verified_citations"] = result["citations"]
        result["citations"] = [c["ref"] for c in result["citations"]]  # v1 shape: list of "path:a-b"
        return with_cookie(JSONResponse(result), request, sess)

    return app
