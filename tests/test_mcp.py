import asyncio
import json

import pytest

mcp = pytest.importorskip("mcp")

from fakes import FakeGitHub, ScriptedLLM  # noqa: E402

from repo_explainer.index import IndexStore  # noqa: E402
from repo_explainer.mcp_server import build_server  # noqa: E402


def _payload(result):
    """call_tool returns content blocks (and possibly structured output) depending on SDK version."""
    if isinstance(result, tuple):
        result = result[1] if result[1] is not None else result[0]
    if isinstance(result, dict):
        return result.get("result", result)
    if isinstance(result, list):
        texts = [getattr(b, "text", None) for b in result]
        return json.loads(texts[0]) if texts and texts[0] else result
    content = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if content is not None:
        return content.get("result", content)
    return json.loads(result.content[0].text)


def test_mcp_tools_registered_and_callable(settings):
    store = IndexStore(settings, github=FakeGitHub(settings=settings), embedder=None)
    server = build_server(store=store, llm=ScriptedLLM(), settings=settings)

    async def run():
        tools = {t.name for t in await server.list_tools()}
        assert {"index_repository", "ask_codebase", "search_code", "read_file", "architecture",
                "trace_execution", "api_map", "security_scan", "onboarding_guide", "compare_refs"} <= tools
        summary = _payload(await server.call_tool("index_repository", {"repo": "acme/shop"}))
        assert summary["repo"] == "acme/shop"
        ans = _payload(await server.call_tool("ask_codebase", {"repo": "acme/shop", "question": "How are orders priced?"}))
        assert ans["grounding"] == 1.0
        arch = _payload(await server.call_tool("architecture", {"repo": "acme/shop"}))
        assert arch["mermaid"].startswith("flowchart")
        f = _payload(await server.call_tool("read_file", {"repo": "acme/shop", "path": "../secret"}))
        assert "error" in f

    asyncio.run(run())
