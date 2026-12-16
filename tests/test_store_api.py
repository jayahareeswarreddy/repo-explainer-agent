import json
import threading
import time

import pytest
from fakes import SHA, FakeGitHub, ScriptedLLM
from fastapi.testclient import TestClient

from repo_explainer.api import create_app
from repo_explainer.config import Settings
from repo_explainer.embeddings import HashEmbedder
from repo_explainer.github import RepoError
from repo_explainer.index import IndexStore
from repo_explainer.sessions import RateLimiter, SessionStore

KEY = f"acme/shop@{SHA}"


class SlowGitHub(FakeGitHub):
    def download_archive(self, ref, sha, progress=None):
        time.sleep(0.3)
        return super().download_archive(ref, sha, progress)


def test_concurrent_loads_of_same_commit_download_once(settings):
    gh = SlowGitHub(settings=settings)
    store = IndexStore(settings, github=gh, embedder=None)
    results = []
    ts = [threading.Thread(target=lambda: results.append(store.start("acme/shop").wait())) for _ in range(5)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert gh.downloads == 1 and len({id(r) for r in results}) == 1


def test_lru_eviction_and_snapshot_rebuild(tmp_path):
    s = Settings(cache_dir=str(tmp_path), max_indexes_in_memory=1)
    gh = FakeGitHub(settings=s)
    store = IndexStore(s, github=gh, embedder=None)
    a = store.start("acme/one").wait()
    store.start("acme/two").wait()
    assert store.get(a.key) is None  # evicted
    again = store.ensure(a.key)  # rebuilt from the on-disk snapshot, no re-download
    assert again.key == a.key and gh.downloads == 2


def test_build_errors_are_user_safe(store):
    job = store.start("acme/missing")
    with pytest.raises(RepoError) as e:
        job.wait()
    assert e.value.status == 404
    assert any(ev["stage"] == "error" for ev in job.events)


def test_rate_limiter_prunes():
    rl = RateLimiter(window=0.05)
    assert rl.allow("a", "x", 1) and not rl.allow("a", "x", 1)
    time.sleep(0.06)
    rl.last_prune = 0
    assert rl.allow("b", "x", 1)
    assert ("a", "x") not in rl.hits


def test_session_store_bounded():
    ss = SessionStore(ttl=100, max_sessions=3, turns=2)
    ids = [ss.get_or_create(None).id for _ in range(5)]
    assert len(ss.items) == 3 and ids[0] not in ss.items
    s = ss.get_or_create(ids[-1])
    h = s.history("k")
    for i in range(5):
        h.append((i, i))
    assert len(h) == 2


# ------------------------------------------------------------------ HTTP

@pytest.fixture
def client(settings):
    store = IndexStore(settings, github=FakeGitHub(settings=settings), embedder=HashEmbedder())
    app = create_app(settings, store=store, llm=ScriptedLLM())
    with TestClient(app) as c:
        yield c


def _sse(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def _load(c, url="https://github.com/acme/shop"):
    job = c.post("/api/index", json={"repo_url": url}).json()["job_id"]
    events = _sse(c.get(f"/api/index/{job}/events").text)
    assert events[-1]["type"] == "ready", events[-1]
    return events


def test_index_stream_and_repo_endpoints(client):
    events = _load(client)
    stages = [e.get("stage") for e in events if e["type"] == "progress"]
    assert stages[0] == "resolve" and "parse" in stages and "embed" in stages
    s = events[-1]["summary"]
    assert s["key"] == KEY and s["dense"]
    assert client.get("/api/repo", params={"key": KEY}).json()["entry_points"]
    tree = client.get("/api/tree", params={"key": KEY}).json()["tree"]
    assert {"path": "shop/main.py", "indexed": True} in tree
    f = client.get("/api/file", params={"key": KEY, "path": "shop/orders.py"}).json()
    assert f["parser"] == "ast" and f["imports"] and f["url"].endswith(f"{SHA}/shop/orders.py")
    assert client.get("/api/file", params={"key": KEY, "path": "../../etc/passwd"}).status_code == 404
    assert client.get("/api/symbols", params={"key": KEY, "q": "price"}).json()["symbols"][0]["name"] == "price_for"
    assert client.get("/api/search", params={"key": KEY, "q": "price_for"}).json()["results"]


def test_ask_stream_events(client):
    _load(client)
    r = client.post("/api/ask/stream", json={"key": KEY, "question": "How are orders priced?"})
    ev = _sse(r.text)
    types = [e["type"] for e in ev]
    assert types[0] == "step" and "sources" in types and "token" in types and types[-1] == "done"
    assert ev[-1]["grounding"] == 1.0
    assert "rx_sid" in r.cookies


def test_sessions_isolated_between_clients(settings):
    store = IndexStore(settings, github=FakeGitHub(settings=settings), embedder=None)
    llm = ScriptedLLM()
    app = create_app(settings, store=store, llm=llm)
    with TestClient(app) as a, TestClient(app) as b:
        _load(a)
        _load(b, "https://github.com/other/repo")
        a.post("/api/ask", json={"key": KEY, "question": "secret question from A"})
        b.post("/api/ask", json={"key": f"other/repo@{SHA}", "question": "hello from B"})
        _, msgs = llm.calls[-1]
        joined = json.dumps(msgs)
        assert "secret question from A" not in joined  # B's prompt never sees A's history
        a.post("/api/ask", json={"key": KEY, "question": "follow up"})
        assert "secret question from A" in json.dumps(llm.calls[-1][1])


def test_legacy_endpoints_keep_v1_shape(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 400
    r = client.post("/ingest", json={"repo_url": "https://github.com/acme/shop"}).json()
    assert {"repo", "branch", "num_files", "num_chunks"} <= set(r)
    a = client.post("/ask", json={"question": "How are orders priced?"}).json()
    assert isinstance(a["answer"], str) and all(isinstance(c, str) for c in a["citations"])


def test_diagram_analysis_trace_compare(client):
    _load(client)
    d = client.get("/api/diagram", params={"key": KEY}).json()
    assert d["validation"]["ok"] and d["mermaid"].startswith("flowchart")
    comp = d["nodes"][0]["id"]
    assert client.get("/api/diagram", params={"key": KEY, "component": comp}).json()["level"] == "file"
    for kind in ("security", "api", "onboarding"):
        assert client.get(f"/api/analysis/{kind}", params={"key": KEY}).status_code == 200
    assert client.get("/api/analysis/nope", params={"key": KEY}).status_code == 404
    on = client.get("/api/analysis/onboarding", params={"key": KEY, "narrate": True}).json()
    assert on["narrative"]["grounding"] == 1.0
    t = client.post("/api/trace", json={"key": KEY, "symbol": "create_order"}).json()
    assert t["root"]["name"] == "create_order"
    c = client.post("/api/compare", json={"key": KEY, "base": "v1", "head": "main"}).json()
    assert c["files"]


def test_input_validation_and_headers(client):
    r = client.get("/api/tree", params={"key": "not-a-key"})
    assert r.status_code == 400
    assert client.post("/api/ask", json={"key": "a/b@zz", "question": "q"}).status_code == 422
    assert client.post("/api/ask", json={"key": KEY, "question": "x" * 5000}).status_code == 422
    assert client.post("/api/index", json={"repo_url": "https://evil.com/a/b"}).status_code == 400
    h = client.get("/").headers
    assert "script-src 'self'" in h["content-security-policy"] and h["x-frame-options"] == "DENY"
    assert client.get("/healthz").json()["ok"]


def test_rate_limit_returns_429(settings):
    s = Settings(cache_dir=settings.cache_dir, rl_ingest=2)
    app = create_app(s, store=IndexStore(s, github=FakeGitHub(settings=s), embedder=None), llm=None)
    with TestClient(app) as c:
        codes = [c.post("/api/index", json={"repo_url": "acme/shop"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_spoofed_forwarded_for_does_not_bypass_limit(settings, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXIES", "1")
    s = Settings(cache_dir=settings.cache_dir, rl_ingest=1)
    app = create_app(s, store=IndexStore(s, github=FakeGitHub(settings=s), embedder=None), llm=None)
    with TestClient(app) as c:
        # the proxy appends the real client ip last; a forged first entry must not create a fresh bucket
        c1 = c.post("/api/index", json={"repo_url": "acme/shop"}, headers={"X-Forwarded-For": "1.1.1.1, 9.9.9.9"})
        c2 = c.post("/api/index", json={"repo_url": "acme/shop"}, headers={"X-Forwarded-For": "2.2.2.2, 9.9.9.9"})
    assert c1.status_code == 200 and c2.status_code == 429


def test_internal_errors_do_not_leak(settings, monkeypatch):
    store = IndexStore(settings, github=FakeGitHub(settings=settings), embedder=None)
    import repo_explainer.analysis as an

    def boom(_):
        raise RuntimeError("secret path /home/user/.env")
    monkeypatch.setattr(an, "api_map", boom)
    with TestClient(create_app(settings, store=store, llm=None), raise_server_exceptions=False) as c:
        _load(c)
        r = c.get("/api/analysis/api", params={"key": KEY})
    assert r.status_code == 500 and "secret" not in r.text


def test_finished_jobs_do_not_pin_evicted_indexes(tmp_path):
    s = Settings(cache_dir=str(tmp_path), max_indexes_in_memory=1)
    store = IndexStore(s, github=FakeGitHub(settings=s), embedder=None)
    first = store.start("acme/one")
    a = first.wait()
    store.start("acme/two").wait()
    assert store.get(a.key) is None
    assert first.index is None              # the job no longer holds the evicted index
    assert first.summary["key"] == a.key    # but its summary is still reportable
    assert all(j.index is None or store.get(j.key) is j.index for j in store.jobs.values())


def test_unknown_key_never_downloads(settings):
    gh = FakeGitHub(settings=settings)
    store = IndexStore(settings, github=gh, embedder=None)
    with pytest.raises(RepoError) as e:
        store.ensure("someone/else@" + "b" * 40)
    assert e.value.status == 404 and gh.downloads == 0


def test_read_endpoints_cannot_bypass_ingest_limit(tmp_path):
    s = Settings(cache_dir=str(tmp_path), max_indexes_in_memory=1, rl_ingest=3)
    gh = FakeGitHub(settings=s)
    app = create_app(s, store=IndexStore(s, github=gh, embedder=None), llm=None)
    with TestClient(app) as c:
        _load(c, "https://github.com/acme/one")          # ingest 1
        _load(c, "https://github.com/acme/two")          # ingest 2, evicts acme/one
        key_one = f"acme/one@{SHA}"
        assert c.get("/api/tree", params={"key": key_one}).status_code == 200   # rebuild = ingest 3
        assert c.get("/api/tree", params={"key": key_one}).status_code == 200   # in memory: free
        c.get("/api/tree", params={"key": f"acme/two@{SHA}"})                    # limit reached
        r = c.get("/api/tree", params={"key": f"acme/two@{SHA}"})
        assert r.status_code == 429
        r = c.get("/api/repo", params={"key": "x/y@" + "c" * 40})
        assert r.status_code in (404, 429) and gh.downloads == 2
