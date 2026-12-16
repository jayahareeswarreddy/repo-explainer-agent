# Repo Explainer Agent

Point it at a public GitHub repository and it builds a commit-pinned index of the code, so you can:

- **Ask questions.** Answers are grounded in the code, and every citation is checked against the lines that were actually retrieved.
- **See the architecture** as an interactive diagram built from real imports.
- **Investigate** stack traces, execution flows, API routes, security issues and changes between two commits.

Everything is available from the browser, a JSON API, or an MCP server for coding agents.

**Links:** [Live demo](https://repo-explainer-agent.onrender.com) · FastAPI · Groq (gpt-oss-20b) · Jina embeddings v3 · Cytoscape

## Why the answers can be trusted

Most "chat with your repo" tools retrieve some text, hand it to an LLM and print whatever comes back. Here, every step that matters is checked:

| Step | What happens |
|---|---|
| Pinned | A branch or tag is resolved to its 40-char commit SHA before download. Every index, answer and citation link points at that exact commit, so links never drift. |
| Parsed | Python is parsed with `ast`. JS/TS, Go, Rust, Java, Kotlin, C#, Ruby, PHP, C/C++, Swift, Scala, Dart and Markdown use declaration and block parsers. Chunks follow function and class boundaries, not fixed 60-line windows. |
| Retrieved | Hybrid search: BM25 over identifier-split tokens, plus Jina dense vectors, fused with reciprocal rank fusion. Stack-trace frames, `Class.method` names and the call graph are resolved before search. |
| Shown | The model sees numbered sources `[S1]…[Sn]` with real line numbers, fenced as untrusted data, so prompt injection hidden in a repo is treated as text. |
| Verified | Each citation in the answer is checked against the line ranges the model was actually shown. Verified ones become SHA-pinned GitHub links. Anything else is marked **unverified**, and the UI shows the grounding ratio (e.g. "✓ 4/4 citations verified"). |

With no LLM key, the app still works. Answers fall back to the verified evidence locations, and all analyses are deterministic.

## Features

- **Architecture diagram.** Components are grouped from the directory structure. Edges are aggregated from resolved imports, and each edge carries the `file:line` import statements behind it.
  - Flat repositories (everything in one or two folders) get one box per file instead of a single box with no arrows.
  - The graph is validated before rendering. Optional LLM labels may only name ids that already exist; they cannot add nodes or edges.
  - Interactive: click a node to see its files and evidence, drill into a component to see a file-level graph, zoom and pan.
  - Export as PNG, Mermaid or JSON.
- **Chat.** Streaming answers with verified citation chips that open the source viewer at the cited lines.
  - Each browser session keeps its own history; nothing is global.
  - Deep mode lets the agent call tools: `search_code`, `read_file`, `find_symbol`, `list_files`, `get_dependencies`.
- **Bug investigation.** Paste a stack trace (Python, JS/Node, Java, Go). The frames are resolved to indexed files and lines and added to the evidence first.
- **Execution-flow tracing.** A callee tree and callers for any function or method, from the static call graph.
- **API map.** HTTP routes found by AST for Flask/FastAPI, and by patterns for Express, Spring, Go, Rails and Laravel styles. App routes are separated from test and example routes.
- **Security scan.** Rule-based findings, each with file, line and the matching snippet:
  - hard-coded secrets, plus SQL built by f-string, `%` or concatenation;
  - `eval`/`exec`, `shell=True`, `pickle`/`yaml.load`;
  - disabled TLS verification, debug mode, weak hashes, `innerHTML` sinks.
- **Commit comparison.** Changed files between two refs, via the GitHub compare API, with the risky files flagged.
- **Onboarding guide.** Stack, entry points, key files ranked by PageRank over the import graph, and where to start reading. All of it is derived from the code.
- **Workspace UI.**
  - File explorer and symbol search.
  - Syntax-highlighted source viewer with line highlighting.
  - Live indexing progress (resolve → download → parse → graph → embed).
  - Shareable URLs (`?repo=owner/repo/tree/branch`).
  - Resizable panels: drag the handles between the file explorer, the main view and the chat (or use the arrow keys). Sizes are remembered, and double-clicking a handle resets it.
  - Light and dark themes. The theme follows your system setting until you pick one with the sun/moon button, and the diagram redraws in matching colours.
  - Mobile layout.
- **MCP server.** Exposes the same capabilities to Claude Code, Cursor or any MCP client (see below).

## Measured

Retrieval benchmark: 24 questions over Flask, Click and Express, each pinned to a commit. Reproduce with `python eval/run_eval.py`; full table in [eval/results.md](eval/results.md).

| Pipeline | hit@1 | hit@4 | MRR |
|---|---|---|---|
| v1 (60-line windows, top-4) | 12% | 54% | 0.27 |
| v2 evidence pipeline | **83%** | **96%** | **0.89** |

This run is keyword-only (no embedding key), so it measures parsing, symbol resolution and ranking, not Jina. The questions were written by the author; treat this as a regression check, not a leaderboard.

**Memory.** About 56 MB at startup, and about 98 MB RSS with three repositories indexed (Flask, Express, full-stack-fastapi-template). That fits Render's free 512 MB instance with room to spare.

## Architecture

```
repo_explainer/
  config.py      every limit, read once from env
  github.py      URL parsing, ref → SHA (git smart-HTTP, no API quota), capped streaming download, safe zip extraction
  parsing.py     Python ast + multi-language declaration/import parsers, symbol-aligned chunks
  graph.py       import resolution (py, js/ts + path aliases, go.mod, rust, java, c, ruby), call graph, PageRank, entry points
  embeddings.py  Jina v3 client (batched, retried) + SQLite content-addressed vector cache
  search.py      BM25, reciprocal rank fusion, hybrid search
  index.py       RepoIndex, build pipeline with progress events, bounded LRU store, dedup of concurrent builds, gzip snapshots
  evidence.py    numbered evidence packing (merges overlaps, trims on line boundaries), citation verification
  agent.py       intent detection, evidence gathering, tool loop, streaming answers
  analysis.py    security scan, API map, trace, onboarding, compare
  diagram.py     component grouping, validation, constrained LLM enrichment, Mermaid export
  sessions.py    per-browser sessions, sliding-window rate limiter
  api.py         FastAPI app factory, SSE endpoints, security headers
  mcp_server.py  MCP tools over the same store
static/          workspace UI (vanilla JS; vendored marked, DOMPurify, highlight.js, Cytoscape + dagre)
```

Design choices:
- **No local ML runtime.** There is no PyTorch or ONNX. Embeddings come from Jina's API and are cached by content hash, so re-indexing a commit costs no embedding calls.
- **Bounded everything.** Download bytes, unzipped bytes, files, file size, chunks, embedded chunks, indexes in memory, sessions, history turns and request sizes all have a cap.
- **One index per commit, shared read-only.** Concurrent requests for the same repo wait on one build. User state, which is chat history, lives in the session.
- **Rendering is sanitized.** LLM output goes through `marked` + DOMPurify. The CSP is `script-src 'self'`, and links are restricted to github.com.

The bugs found in v1 and how each was fixed: [docs/AUDIT.md](docs/AUDIT.md).

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # optional: add GROQ_API_KEY, JINA_API_KEY
python app.py                                      # http://127.0.0.1:8050
```

Paste a repo (`pallets/flask`, a GitHub URL, or `owner/repo/tree/branch`) and press **Load**.

Free keys: Groq at https://console.groq.com and Jina at https://jina.ai/embeddings. Both are optional.

The app reads `.env` from the project folder on every start, so keys only need to be added once. Variables already set in the environment (for example on Render) take priority, and empty values are ignored. `.env` is gitignored.

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | – | Answers and diagram labels. Without it, answers show verified evidence only. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model id |
| `JINA_API_KEY` | – | Dense embeddings. Without it, search is BM25 only. |
| `GITHUB_TOKEN` | – | Only for **Compare** (GitHub API 60 → 5000 req/h). Indexing uses no API quota. |
| `MAX_INDEXES` | 3 | Repo indexes kept in memory (LRU) |
| `MAX_FILES` / `MAX_FILE_KB` | 600 / 200 | Files indexed per repo (highest value first) / per-file cap |
| `MAX_DOWNLOAD_MB` / `MAX_UNZIPPED_MB` | 80 / 40 | Archive caps |
| `MAX_CHUNKS` / `MAX_EMBED_CHUNKS` | 2500 / 1500 | Chunk caps |
| `EMBED_DIMS` | 512 | Jina Matryoshka dimensions |
| `CACHE_DIR` | `.cache` | Snapshots + embedding cache |
| `TRUSTED_PROXIES` | 0 | Set to 1 behind one reverse proxy so rate limits use the real client IP |
| `RL_INGEST` / `RL_ASK` | 20 / 60 | Requests per IP per 10 minutes |

## Deploy

**Render (free):** New → Blueprint, then select this repo. `render.yaml` sets the health check, a single worker, `/tmp` cache and `TRUSTED_PROXIES=1`. Add `GROQ_API_KEY` and `JINA_API_KEY` in the dashboard. On the free plan the instance sleeps when idle, and snapshots in `/tmp` are lost on restart.

**Docker (Koyeb, Fly, HF Spaces, anywhere):**
```bash
docker build -t repo-explainer .
docker run -p 8000:8000 -e GROQ_API_KEY=... -e JINA_API_KEY=... repo-explainer
```
The image runs as a non-root user and has a `/healthz` health check.

## MCP server

```bash
pip install -e ".[mcp]"
claude mcp add repo-explainer -- repo-explainer-mcp       # Claude Code
```
Any other client can launch `repo-explainer-mcp` (or `python -m repo_explainer.mcp_server`) over stdio. Tools:
- `index_repository`, `ask_codebase`, `search_code`, `read_file`;
- `architecture`, `trace_execution`, `api_map`;
- `security_scan`, `onboarding_guide`, `compare_refs`.

Every result carries commit-pinned paths and line numbers.

## HTTP API

Interactive docs at `/docs`. The main endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /api/index` → `GET /api/index/{job}/events` | Start indexing, then stream progress over SSE |
| `GET /api/repo`, `/api/tree`, `/api/file`, `/api/symbols`, `/api/search` | Browse the index |
| `POST /api/ask/stream` (SSE) · `POST /api/ask` | Answers with verified citations |
| `GET /api/diagram?key=…&enrich=&include_aux=&component=` | Architecture graph + Mermaid |
| `GET /api/analysis/{onboarding,api,security}` · `POST /api/trace` · `POST /api/compare` | Analyses |
| `POST /ingest`, `POST /ask` | v1-compatible endpoints, kept for existing clients |

## Development

```bash
pip install -r requirements-dev.txt
pytest                                   # offline: GitHub, LLM and embeddings are faked
ruff check repo_explainer tests app.py eval
bandit -c pyproject.toml -r repo_explainer
```
CI (`.github/workflows/ci.yml`) runs these on Python 3.11 and 3.13, along with `pip-audit`, a Docker build with a health check, and the retrieval benchmark.

## Limitations

- **Public repositories only.** Very large repos are indexed by priority (source before tests, docs and generated files) up to the caps above, so some files may be left out. The UI reports how many.
- **Static analysis only.** Non-Python parsing is heuristic, and the call graph cannot see dynamic dispatch. The security scan is pattern-based: a starting point for review, not an audit.
- **Optional services.** Groq's and Jina's free tiers have rate limits; the app retries with back-off and degrades rather than fails.

## License
MIT
