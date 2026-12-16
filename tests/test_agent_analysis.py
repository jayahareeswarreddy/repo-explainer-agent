import json

import pytest
from fakes import ScriptedLLM

from repo_explainer import agent, analysis, diagram
from repo_explainer.github import RepoError


def test_fast_answer_is_verified(index, llm):
    r = agent.answer(index, "How is an order priced?", [], llm)
    assert r["citations"] and r["grounding"] == 1.0
    c = r["citations"][0]
    assert c["url"].startswith("https://github.com/acme/shop/blob/" + "a" * 40 + "/")
    assert f"`{c['ref']}`" in r["answer"]


def test_fabricated_citations_are_flagged(index):
    r = agent.answer(index, "How is an order priced?", [], ScriptedLLM(fabricate=True))
    assert len(r["citations"]) == 1 and len(r["unverified"]) == 2
    assert r["grounding"] == pytest.approx(0.33, abs=0.01)
    assert "(unverified)" in r["answer"]


def test_no_llm_returns_evidence_only(index):
    r = agent.answer(index, "where are orders created", [], None)
    assert "unavailable" in r["answer"] and r["citations"]


def test_prompt_marks_repo_text_untrusted(index, llm):
    agent.answer(index, "How is an order priced?", [], llm)
    _, msgs = llm.calls[-1]
    assert "untrusted" in msgs[0]["content"] and "<evidence>" in msgs[-1]["content"]


def test_stack_trace_frames_become_evidence(index, llm):
    trace = 'Traceback (most recent call last):\n  File "/srv/app/shop/orders.py", line 8, in create_order\nsqlite3.OperationalError'
    events = list(agent.answer_events(index, trace, [], llm))
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert any(s["path"] == "shop/orders.py" and s["start"] <= 8 <= s["end"] and "stack frame" in s["reason"] for s in sources)
    assert events[0]["intent"] == "bug"


def test_symbol_in_question_pulls_definition(index, llm):
    events = list(agent.answer_events(index, "What does `price_for` return?", [], llm))
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert any(s["path"] == "shop/pricing.py" and "definition" in s["reason"] for s in sources)


def test_overview_includes_structure(index, llm):
    ev = agent.gather(index, "Give me an architecture overview", [], "overview")
    kinds = {e.kind for e in ev.items}
    reasons = " ".join(e.reason for e in ev.items)
    assert "tree" in kinds and "README" in reasons and "entry point" in reasons


def test_deep_mode_runs_tools_and_cites_their_output(index):
    llm = ScriptedLLM(tool_calls=[("read_file", {"path": "db.py", "start": 1, "end": 9}),
                                  ("find_symbol", {"name": "execute"})])
    events = list(agent.answer_events(index, "how is the database accessed", [], llm, deep=True))
    steps = [e["message"] for e in events if e["type"] == "step"]
    assert any(s.startswith("Read shop/db.py") for s in steps) and any("execute" in s for s in steps)
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert any(s["path"] == "shop/db.py" for s in sources)
    assert events[-1]["mode"] == "deep"


def test_run_tool_rejects_unknown_paths(index):
    from repo_explainer.evidence import EvidenceSet
    out, _ = agent.run_tool(index, EvidenceSet(), "read_file", {"path": "../../etc/passwd"})
    assert "not found" in out.lower()
    out, _ = agent.run_tool(index, EvidenceSet(), "read_file", {"path": ""})
    assert "not found" in out.lower()


def test_security_scan_finds_real_issues(index):
    r = analysis.security_scan(index)
    rules = {(f["rule"], f["path"]) for f in r["findings"]}
    assert ("SQL-FMT", "shop/orders.py") in rules
    assert ("JS-HTML", "web/src/api.ts") in rules
    f = next(f for f in r["findings"] if f["rule"] == "SQL-FMT")
    assert index.files[f["path"]].split("\n")[f["line"] - 1].strip().startswith("execute(")


def test_secret_detection_ignores_placeholders(store, gh):
    gh.files = {"cfg.py": 'API_KEY = "your_api_key_here_123456"\nTOKEN = "ghp_' + "A" * 36 + '"\n'}
    idx = store.start("https://github.com/acme/secrets").wait()
    found = [f["rule"] for f in analysis.security_scan(idx)["findings"]]
    assert "SECRET-GH" in found and found.count("SECRET-GENERIC") == 0


def test_api_map_uses_ast(index):
    r = analysis.api_map(index)
    app = [x for x in r["routes"] if not x["auxiliary"]]
    assert {(x["method"], x["path"], x["handler"]) for x in app} == {("GET", "/orders", "orders"), ("POST", "/orders", "new_order")}
    assert all(index.files[x["file"]].split("\n")[x["line"] - 1].lstrip().startswith("@app.") for x in app)


def test_api_map_ignores_docstring_examples(store, gh):
    gh.files = {"lib.py": 'def f():\n    """\n    @app.get("/fake")\n    """\n'}
    idx = store.start("https://github.com/acme/doc").wait()
    assert analysis.api_map(idx)["count"] == 0


def test_trace_follows_calls(index, llm):
    t = analysis.trace(index, "create_order")
    names = {n["name"] for n in t["nodes"]}
    assert {"create_order", "price_for", "execute"} <= names
    assert t["precision"] == "exact (AST)"
    assert any(c["caller"] == "new_order" for c in t["callers"])
    n = analysis.narrate(index, llm, "trace", t)
    assert n["grounding"] == 1.0
    with pytest.raises(RepoError):
        analysis.trace(index, "does_not_exist")


def test_onboarding_facts(index):
    f = analysis.onboarding_facts(index)
    assert f["entry_points"][0]["path"] == "shop/main.py"
    assert any("uvicorn" in s["command"] for s in f["setup"])
    assert all(not k["path"].startswith("tests/") for k in f["key_files"])


def test_compare_summarises_diff(index, gh, llm):
    c = analysis.compare(index, gh, "v1", "main", llm)
    assert c["files"][0]["path"] == "shop/orders.py" and c["total_commits"] == 1
    assert c["narrative"]["answer"]


def test_diagram_components_validate_and_mermaid(index):
    d = diagram.build_components(index)
    assert all(not any(f.startswith("tests/") for f in n["files"]) for n in d["nodes"])
    problems = diagram.validate(d, index)
    assert problems == [] and d["validation"]["ok"]
    for e in d["edges"]:
        assert e["evidence"] and all(x["url"].startswith("https://github.com/") for x in e["evidence"])
    m = diagram.to_mermaid(d)
    assert m.startswith("flowchart LR") and "click" in m


def test_diagram_validation_drops_bogus_parts(index):
    d = diagram.build_components(index)
    d["nodes"][0]["files"].append("ghost.py")
    d["nodes"][0]["url"] = "javascript:alert(1)"
    d["edges"].append({"id": "x", "src": d["nodes"][0]["id"], "dst": "nope", "count": 1, "evidence": []})
    problems = diagram.validate(d, index)
    assert problems and "ghost.py" not in d["nodes"][0]["files"] and d["nodes"][0]["url"] == ""
    assert all(e["dst"] != "nope" for e in d["edges"])


def test_diagram_enrich_accepts_only_known_ids(index):
    d = diagram.build_components(index)
    real = d["nodes"][0]["id"]
    llm = ScriptedLLM(json_reply={"summary": "A shop.", "components": [
        {"id": real, "label": 'Orders "API"<script>', "description": "Handles\norders", "kind": "api"},
        {"id": "c999", "label": "Invented", "description": "x", "kind": "api"},
        {"id": d["nodes"][-1]["id"], "label": "X", "kind": "not-a-kind"}]})
    diagram.enrich(d, index, llm)
    labels = [n["label"] for n in d["nodes"]]
    assert "Invented" not in labels and d["enriched"]
    n0 = next(n for n in d["nodes"] if n["id"] == real)
    assert "<" not in n0["label"] and n0["kind"] == "api" and "\n" not in n0["description"]
    assert d["nodes"][-1]["kind"] != "not-a-kind"
    mer = diagram.to_mermaid(d)
    assert "<script>" not in mer and '#quot;' in mer


def test_mermaid_only_github_links(index):
    d = diagram.build_components(index)
    d["nodes"][0]["url"] = 'https://evil.com/" onclick="x'
    assert "evil.com" not in diagram.to_mermaid(d)


def test_component_grouping_balances():
    paths = [f"backend/app/api/r{i}.py" for i in range(10)] + [f"backend/app/core/c{i}.py" for i in range(10)] + \
            [f"frontend/src/components/x{i}.tsx" for i in range(40)] + [f"frontend/src/routes/r{i}.tsx" for i in range(10)]
    g = diagram._group_files(paths)
    assert "backend/app/api" in g and "backend/app/core" in g  # backend is not starved by the bigger frontend
    assert sum(len(v) for v in g.values()) == len(paths)


def test_json_dump_of_results(index, llm):
    json.dumps(agent.answer(index, "q", [], llm))  # API responses must be serialisable


def test_diagram_flat_repo_uses_one_box_per_file(store, gh):
    # every file at the root: grouping by folder would give one box and no arrows
    gh.files = {
        "app.py": "from db import connect\nfrom auth import login\n\ndef main():\n    connect()\n    login()\n",
        "db.py": "import sqlite3\n\ndef connect():\n    return sqlite3.connect(':memory:')\n",
        "auth.py": "from db import connect\n\ndef login():\n    return connect()\n",
    }
    idx = store.start("https://github.com/acme/flat").wait()
    d = diagram.build_components(idx)
    assert d["per_file"] is True
    assert sorted(n["path"] for n in d["nodes"]) == ["app.py", "auth.py", "db.py"]
    by_id = {n["id"]: n["path"] for n in d["nodes"]}
    pairs = {(by_id[e["src"]], by_id[e["dst"]]) for e in d["edges"]}
    assert pairs == {("app.py", "db.py"), ("app.py", "auth.py"), ("auth.py", "db.py")}
    assert diagram.validate(d, idx) == []
    assert all(n["url"].startswith("https://github.com/acme/flat/blob/") for n in d["nodes"])


def test_diagram_nested_repo_keeps_folder_components(store, gh):
    gh.files = {f"{d}/m{i}.py": f"def f{i}():\n    return {i}\n" for d in ("api", "core", "web") for i in range(6)}
    idx = store.start("https://github.com/acme/nested").wait()
    d = diagram.build_components(idx)
    assert d["per_file"] is False
    assert sorted(n["label"] for n in d["nodes"]) == ["api", "core", "web"]


def test_diagram_two_connected_files_keep_their_edge(store, gh):
    gh.files = {"app.py": "from db import connect\n\nconnect()\n", "db.py": "def connect():\n    return 1\n"}
    idx = store.start("https://github.com/acme/two").wait()
    d = diagram.build_components(idx)
    diagram.validate(d, idx)
    assert len(d["nodes"]) == 2 and len(d["edges"]) == 1


def test_diagram_large_flat_repo_reports_truncation(store, gh):
    gh.files = {f"m{i:02}.py": (f"from m{i + 1:02} import f\n" if i < 49 else "") + "def f():\n    return 1\n"
                for i in range(50)}
    idx = store.start("https://github.com/acme/wide").wait()
    d = diagram.build_components(idx)
    problems = diagram.validate(d, idx)
    assert d["per_file"] and len(d["nodes"]) == diagram.MAX_NODES
    assert d["truncated"] == {"shown": diagram.MAX_NODES, "total": 50}
    assert problems == [] and d["validation"]["ok"]  # the cap is reported, not mistaken for invalid edges
    shown = {n["id"] for n in d["nodes"]}
    assert all(e["src"] in shown and e["dst"] in shown for e in d["edges"])


@pytest.mark.parametrize("q,kind", [("hi", "greeting"), ("Hello there!", "greeting"), ("thanks", "thanks"),
                                    ("ok thanks!", "thanks"), ("what can you do?", "help"),
                                    ("hi, where is the cart total computed?", None), ("history", None)])
def test_small_talk_detection(q, kind):
    assert agent.small_talk(q) == kind


def test_greeting_skips_retrieval_and_the_model(index):
    class Boom:
        def stream(self, *a, **k):
            raise AssertionError("small talk must not call the model")
        complete = stream
    events = list(agent.answer_events(index, "hi", [], Boom()))
    assert not [e for e in events if e["type"] == "sources"]
    done = events[-1]
    assert done["intent"] == "chat" and done["grounding"] is None and done["citations"] == []
    assert index.full_name in done["answer"] and "stack trace" in done["answer"]
