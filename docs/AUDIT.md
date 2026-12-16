# v1 audit and what v2 changed

The v1 app was a single 699-line `app.py`. Each finding below was checked against that code (`git show <v1 commit>:app.py`) before it was fixed. Line numbers refer to the v1 file.

## Security

| # | v1 problem | Impact | v2 fix |
|---|---|---|---|
| S1 | LLM output rendered with `innerHTML = marked.parse(answer)` and no sanitizer (L609, L685). Markdown came from CDN scripts with no CSP. | A repository can carry prompt-injection text that makes the model emit `<img onerror=…>`, which then runs in the visitor's browser. | `marked` + DOMPurify on every model-generated string. Libraries vendored under `static/vendor/`. CSP `script-src 'self'`, `frame-ancestors 'none'`. Every link passes `safeUrl()` (github.com only). |
| S2 | Rate limiter keyed on the first `X-Forwarded-For` value (L372). | Any client can send a fresh fake IP per request and bypass the limit, draining the Groq/Jina free quota. | `RateLimiter` uses the socket peer, or the right-most XFF hop only when `TRUSTED_PROXIES` says a proxy is in front. |
| S3 | Rate-limit dict never removed keys (L87). | Memory grows with every distinct (spoofable) IP. | Sliding windows are pruned, and the key count is bounded. |
| S4 | Archive downloaded fully into memory (`z.content`, L120) with no size limit. Total unzipped bytes were not limited. | One very large repo can exhaust a 512 MB instance. | Streamed download with a byte cap into a spooled temp file, a `Content-Length` pre-check, and real decompressed bytes counted against `MAX_UNZIPPED_MB` (sizes declared in the zip are not trusted). Paths are normalized, and `..` and absolute paths are rejected (entries are only read into memory, never written to disk). |
| S5 | Raw exception text returned to clients (`str(e)`, L384, L396). | Leaks internal details, which may include upstream error bodies. | Typed `RepoError`/`LLMUnavailable` messages for expected failures. Anything else gets a generic message, with the traceback logged on the server. |
| S6 | Repository text passed to the model as plain context. | Prompt injection in code or comments could steer answers. | Evidence is fenced as untrusted data, the system prompt says to ignore instructions inside it, and the answer is checked by citation verification (Q2). |

## Correctness and concurrency

| # | v1 problem | Impact | v2 fix |
|---|---|---|---|
| C1 | One global `INDEX` and `CONVO` (L83-84) shared by every visitor. | User B loading a repo silently replaced user A's index mid-conversation, and chat history leaked across users. | `IndexStore` keeps up to N indexes keyed by `owner/repo@sha`. Chat history is per browser session (`rx_sid` cookie) and per index. |
| C2 | Indexing ran inline in the request. Concurrent ingests of the same or different repos raced on the global state. | Corrupt or mixed state, plus long blocking requests. | Background builds with a semaphore (2). Duplicate requests join the running build. Progress is streamed over SSE. |
| C3 | Code was not pinned: the default-branch zip was used and links pointed at the branch. | Citations drift as the branch moves, and two users can see different code under one "index". | Ref is resolved to a 40-char SHA. The index key, snapshots and every GitHub link use the SHA. |
| C4 | Each load spent one GitHub REST call (L109) from the 60/hour unauthenticated quota. | The demo stops working after 60 loads per hour per server IP. | Refs are resolved through git's smart-HTTP `info/refs`, which uses no REST quota. Archives come from codeload by SHA. |
| C5 | File selection stopped at `MAX_FILES` in zip order (L143). | Large repos often lost their core source in favour of whatever came first. | Files are ranked before the cap: source first, then manifests and README, then tests, docs and generated files. Skipped counts are reported in the UI. |

## Answer quality

| # | v1 problem | Impact | v2 fix |
|---|---|---|---|
| Q1 | Fixed 60-line windows with cosine-only search, returning the top 4. | Function bodies were split across chunks, and exact names (e.g. `url_for`) were often missed. | Symbol-aligned chunks, BM25 + dense vectors with RRF, and stack-frame and `Class.method` resolution. Benchmark: hit@4 rose from 54% to 96% (see `eval/results.md`). |
| Q2 | "Citations" were every `path:a-b` string found in any tool output (L356), not what the answer actually cited. | The citation list looked authoritative but was not tied to the claims in the answer. | Citations are parsed from the answer and checked against the exact ranges the model saw. Unverified ones are labelled, and a grounding ratio is shown. |
| Q3 | Chunk headers had no real line numbers for the model to cite. | The model guessed line numbers. | Evidence is rendered with real line numbers, and overlapping ranges are merged. |

## Not changed on purpose

- **Groq and Jina remain the providers.** Both have free tiers and need no local ML runtime, which keeps memory around 100 MB.
- **The `POST /ingest` and `POST /ask` contracts still work** for existing clients. `/ask` adds `verified_citations` next to the old `citations` list.
