"""MCP server: lets coding agents (Claude Code, Cursor, VS Code...) use the same
evidence-backed tools as the web app, over stdio.

    pip install -e ".[mcp]"
    claude mcp add repo-explainer -- python -m repo_explainer.mcp_server

Every tool takes `repo` as a GitHub URL or `owner/repo[/tree/<ref>]`. Indexes are
cached per commit in this process, so follow-up calls are fast. Results carry
file:line locations and commit-pinned GitHub links.
"""

from __future__ import annotations

from . import agent, analysis, diagram
from .config import SETTINGS, Settings
from .index import IndexStore, RepoIndex
from .llm import LLM, default_llm

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = (
    "Code intelligence over public GitHub repositories. Start with index_repository, then use "
    "ask_codebase for questions (answers carry verified file:line citations), architecture for "
    "an import-backed component graph, trace_execution to follow calls, and api_map / "
    "security_scan / onboarding_guide for structured facts. Every location returned is real."
)


def build_server(store: IndexStore | None = None, llm: LLM | None | str = "default",
                 settings: Settings = SETTINGS):
    store = store or IndexStore(settings)
    model = default_llm(settings) if llm == "default" else llm
    server = _Server("repo-explainer", instructions=INSTRUCTIONS)

    def load(repo: str) -> RepoIndex:
        return store.start(repo).wait()

    @server.tool()
    def index_repository(repo: str) -> dict:
        """Download, parse and index a public GitHub repository (pinned to a commit). Returns size, commit and entry points."""
        idx = load(repo)
        return {**idx.summary(), "entry_points": idx.graph.entry_points[:8]}

    @server.tool()
    def ask_codebase(repo: str, question: str, deep: bool = False) -> dict:
        """Answer a question about the code. Citations are verified against the lines the model saw; unverified ones are flagged."""
        r = agent.answer(load(repo), question, [], model, deep=deep)
        return {k: r.get(k) for k in ("answer", "citations", "unverified", "grounding", "intent", "steps")}

    @server.tool()
    def search_code(repo: str, query: str, k: int = 8) -> list[dict]:
        """Hybrid keyword+semantic search. Returns code chunks with path and line range."""
        idx = load(repo)
        out = []
        for h in idx.search(query, k=max(1, min(k, 20))):
            c = idx.chunks[h.chunk_id]
            out.append({"path": c.path, "start": c.start, "end": c.end, "symbols": c.symbols,
                        "url": idx.github_url(c.path, c.start, c.end), "code": c.text[:1500]})
        return out

    @server.tool()
    def read_file(repo: str, path: str, start: int = 1, end: int = 200) -> dict:
        """Read lines of an indexed file (max 400 lines per call)."""
        idx = load(repo)
        p = idx.resolve_path(path)
        if not p:
            return {"error": "File not indexed. Use search_code or architecture to find paths."}
        text, s, e = idx.read(p, start, min(end, start + 399))
        return {"path": p, "start": s, "end": e, "url": idx.github_url(p, s, e), "text": text}

    @server.tool()
    def architecture(repo: str, include_tests: bool = False) -> dict:
        """Component graph built from real import statements, with evidence per edge and Mermaid source."""
        idx = load(repo)
        d = diagram.build_components(idx, include_aux=include_tests)
        diagram.validate(d, idx)
        return {"components": [{k: n[k] for k in ("id", "label", "path", "kind", "file_count", "symbols", "external")}
                               for n in d["nodes"]],
                "dependencies": [{"from": e["src"], "to": e["dst"], "imports": e["count"], "evidence": e["evidence"][:3]}
                                 for e in d["edges"]],
                "mermaid": diagram.to_mermaid(d)}

    @server.tool()
    def trace_execution(repo: str, symbol: str) -> dict:
        """Static call tree from a function/method, plus its callers."""
        return analysis.trace(load(repo), symbol)

    @server.tool()
    def api_map(repo: str) -> dict:
        """HTTP routes found by static analysis (FastAPI/Flask via AST, Express, Spring, Go, Next.js)."""
        return analysis.api_map(load(repo))

    @server.tool()
    def security_scan(repo: str) -> dict:
        """Pattern-based security leads (injection, unsafe deserialization, secrets...) with exact locations."""
        return analysis.security_scan(load(repo))

    @server.tool()
    def onboarding_guide(repo: str) -> dict:
        """Entry points, most depended-on files, setup commands and external packages."""
        return analysis.onboarding_facts(load(repo))

    @server.tool()
    def compare_refs(repo: str, base: str, head: str) -> dict:
        """What changed between two refs: commits, files, and a cited summary when an LLM is configured."""
        idx = load(repo)
        return analysis.compare(idx, store.gh, base, head, model)

    return server


def main():
    build_server().run("stdio")


if __name__ == "__main__":
    main()
