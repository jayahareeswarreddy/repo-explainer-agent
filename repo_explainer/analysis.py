"""Deterministic analyses. Each result is a list of facts with file:line evidence,
computed from the code itself, so nothing here can be hallucinated. An optional
LLM narrative (see `narrate`) is built on top of these facts and verified like
any other answer.
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
from collections import Counter, deque

from .evidence import EvidenceSet, add_chunk, verify_citations
from .github import CODE_EXTS, GitHubClient, RepoError, RepoRef, is_auxiliary
from .graph import sym_key
from .index import RepoIndex
from .llm import LLM, LLMUnavailable
from .parsing import language_of

# ------------------------------------------------------------------ security

SECURITY_RULES = [
    # id, severity, languages (None = any code), regex, title, advice
    ("PY-EVAL", "high", {"python"}, r"(?<![\w.])(eval|exec)\s*\(", "Dynamic code execution",
     "Avoid eval/exec on anything derived from input; use ast.literal_eval or explicit parsing."),
    ("PY-SHELL", "high", {"python"}, r"subprocess\.\w+\([^)]*shell\s*=\s*True|os\.system\s*\(|os\.popen\s*\(",
     "Shell command execution", "Pass an argument list without shell=True and validate inputs."),
    ("PY-PICKLE", "high", {"python"}, r"\b(pickle|cPickle|dill)\.loads?\s*\(|torch\.load\s*\((?![^)]*weights_only\s*=\s*True)",
     "Unsafe deserialization", "Never unpickle untrusted data; prefer JSON or safetensors."),
    ("PY-YAML", "medium", {"python"}, r"yaml\.load\s*\((?![^)]*Loader\s*=\s*(yaml\.)?SafeLoader)",
     "yaml.load without SafeLoader", "Use yaml.safe_load."),
    ("TLS-OFF", "medium", None, r"verify\s*=\s*False|rejectUnauthorized\s*:\s*false|InsecureSkipVerify\s*:\s*true",
     "TLS certificate verification disabled", "Keep certificate verification on."),
    ("SQL-FMT", "high", None,
     # an f-string, or a literal followed by % / .format / +, whose text is SQL with interpolation
     r"""\bf(["'])(?:(?!\1).)*\b(SELECT|INSERT|UPDATE|DELETE)\b(?:(?!\1).)*\{|"""
     r"""(["'])(?:(?!\3).)*\b(SELECT\b.*\bFROM|INSERT\s+INTO|UPDATE\b.*\bSET|DELETE\s+FROM)\b(?:(?!\3).)*\3\s*(%|\.format\(|\+\s*\w)""",
     "SQL built with string formatting", "Use parameterized queries."),
    ("JS-EVAL", "high", {"javascript", "typescript"}, r"(?<![\w.])eval\s*\(|new\s+Function\s*\(",
     "Dynamic code execution", "Remove eval/new Function or strictly validate the input."),
    ("JS-HTML", "medium", {"javascript", "typescript"},
     r"\.innerHTML\s*=(?!\s*['\"`]\s*['\"`]?\s*;?$)|dangerouslySetInnerHTML|document\.write\s*\(|\.outerHTML\s*=",
     "Raw HTML injection sink", "Sanitize (e.g. DOMPurify) or use textContent."),
    ("JS-CHILD", "high", {"javascript", "typescript"}, r"child_process\.(exec|execSync)\s*\(|\bexecSync\s*\(",
     "Shell command execution", "Use execFile/spawn with an argument array."),
    ("CORS-ANY", "low", None, r"allow_origins\s*=\s*\[\s*[\"']\*[\"']|Access-Control-Allow-Origin[\"']?\s*[,:]\s*[\"']\*|cors\(\s*\)",
     "CORS allows any origin", "Restrict allowed origins, especially with credentials."),
    ("DEBUG-ON", "low", {"python"}, r"\bDEBUG\s*=\s*True\b|\.run\([^)]*debug\s*=\s*True",
     "Debug mode enabled in code", "Read debug from the environment and keep it off in production."),
    ("WEAK-HASH", "low", None, r"\b(md5|sha1)\s*\(|createHash\(\s*['\"](md5|sha1)['\"]",
     "Weak hash function", "Fine for checksums; for passwords/signatures use bcrypt/argon2/SHA-256+HMAC."),
    ("GO-SQL", "high", {"go"}, r"(Query|Exec|QueryRow)\s*\(\s*fmt\.Sprintf\(", "SQL built with Sprintf",
     "Use placeholders ($1, ?) instead of Sprintf."),
]
_SECRET_RULES = [
    ("SECRET-AWS", r"\bAKIA[0-9A-Z]{16}\b", "AWS access key id"),
    ("SECRET-GH", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b", "GitHub token"),
    ("SECRET-SLACK", r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b", "Slack token"),
    ("SECRET-PK", r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----", "Private key"),
    ("SECRET-GENERIC", r"""(?i)\b(api[_-]?key|secret|passw(or)?d|token)\b\s*[:=]\s*["']([A-Za-z0-9_\-/+=]{16,})["']""",
     "Hard-coded credential"),
]
_PLACEHOLDER = re.compile(r"(?i)(your|example|changeme|xxx+|dummy|test|sample|placeholder|<|\$\{)")


def _is_test(path: str) -> bool:
    return is_auxiliary(path)


def security_scan(index: RepoIndex, limit: int = 200) -> dict:
    findings = []
    compiled = [(rid, sev, langs, re.compile(rx, re.I if rid == "SQL-FMT" else 0), title, advice)
                for rid, sev, langs, rx, title, advice in SECURITY_RULES]
    secrets = [(rid, re.compile(rx), title) for rid, rx, title in _SECRET_RULES]
    for path, text in index.files.items():
        lang = language_of(path)
        is_code = posixpath.splitext(path)[1].lower() in CODE_EXTS
        test = _is_test(path)
        for n, line in enumerate(text.split("\n"), 1):
            s = line.strip()
            if not s or len(s) > 400:
                continue
            if is_code and not s.startswith(("#", "//", "*", "/*")):
                for rid, sev, langs, rx, title, advice in compiled:
                    if langs and lang not in langs:
                        continue
                    if rx.search(line):
                        findings.append({"rule": rid, "severity": "low" if test else sev, "title": title,
                                         "advice": advice, "path": path, "line": n, "code": s[:200],
                                         "in_test": test, "url": index.github_url(path, n)})
            for rid, rx, title in secrets:
                m = rx.search(line)
                if m and not _PLACEHOLDER.search(m.group(0)) and not path.endswith((".example", ".sample", ".md")):
                    findings.append({"rule": rid, "severity": "high", "title": title,
                                     "advice": "Revoke the credential and load it from the environment.",
                                     "path": path, "line": n, "code": s[:60] + ("…" if len(s) > 60 else ""),
                                     "in_test": test, "url": index.github_url(path, n)})
                    break  # one secret finding per line; the most specific rule is listed first
            if len(findings) >= limit:
                break
    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (order[f["severity"]], f["in_test"], f["path"], f["line"]))
    return {"findings": findings[:limit], "counts": dict(Counter(f["severity"] for f in findings)),
            "scanned_files": len(index.files),
            "note": "Pattern-based static checks: each finding is a lead to review, not a confirmed vulnerability."}


# ------------------------------------------------------------------ API map

_PY_ROUTE = re.compile(r"@(\w+)\.(get|post|put|patch|delete|options|head|route|websocket|api_route)\(\s*[\"']([^\"']+)[\"']([^)]*)")
_JS_ROUTE = re.compile(r"\b(app|router|server|api|fastify|r)\.(get|post|put|patch|delete|all|use)\(\s*[\"'`](/[^\"'`]*)[\"'`]")
_DJ_ROUTE = re.compile(r"\b(?:re_)?path\(\s*r?[\"']([^\"']*)[\"']\s*,\s*([\w.]+)")
_SPRING = re.compile(r"@(Get|Post|Put|Patch|Delete|Request)Mapping\(\s*(?:value\s*=\s*|path\s*=\s*)?[\"']([^\"']+)[\"']")
_GO_ROUTE = re.compile(r"\.(HandleFunc|Handle|GET|POST|PUT|PATCH|DELETE|Get|Post|Put|Delete)\(\s*\"([^\"]+)\"")
_NEXT_API = re.compile(r"(^|/)(pages/api|app/api)/(.+?)(/route)?\.(t|j)sx?$")


_VERBS = {"get", "post", "put", "patch", "delete", "options", "head", "route", "websocket", "api_route"}


def _py_routes_ast(path: str, text: str) -> list[dict] | None:
    """Exact decorator-based routes (FastAPI/Flask/Starlette-style). Only real
    decorators count, so examples inside docstrings are ignored."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in _VERBS):
                continue
            if not (dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str)):
                continue
            verb = dec.func.attr.upper()
            if verb in {"ROUTE", "API_ROUTE"}:
                methods = next((kw.value for kw in dec.keywords if kw.arg == "methods"), None)
                if isinstance(methods, (ast.List, ast.Tuple, ast.Set)):
                    verb = ",".join(str(e.value).upper() for e in methods.elts if isinstance(e, ast.Constant))
                else:
                    verb = "GET"
            out.append({"method": verb, "path": dec.args[0].value, "file": path, "line": dec.lineno,
                        "handler": node.name, "framework": "FastAPI/Flask"})
    return out


def api_map(index: RepoIndex) -> dict:
    routes = []

    def handler_after(path: str, line: int) -> str:
        for s in index.parsed[path].symbols:
            if s.start >= line and s.start <= line + 6 and s.kind in {"function", "method"}:
                return s.qualname
        return ""

    for path, text in index.files.items():
        lang = language_of(path)
        if lang not in {"python", "javascript", "typescript", "java", "kotlin", "go"}:
            continue
        m = _NEXT_API.search(path)
        if m:
            methods = re.findall(r"export\s+(?:async\s+)?function\s+(GET|POST|PUT|PATCH|DELETE)", text) or ["ANY"]
            for meth in methods:
                routes.append({"method": meth, "path": "/api/" + re.sub(r"/index$", "", m.group(3)),
                               "file": path, "line": 1, "handler": meth, "framework": "Next.js"})
        py_ast = _py_routes_ast(path, text) if lang == "python" else None
        if py_ast is not None:
            routes += py_ast
        for n, line in enumerate(text.split("\n"), 1):
            if lang == "python":
                for mm in (_PY_ROUTE.finditer(line) if py_ast is None else ()):
                    verb = mm.group(2).upper()
                    if verb in {"ROUTE", "API_ROUTE"}:
                        ms = re.search(r"methods\s*=\s*\[([^\]]+)\]", mm.group(4))
                        verb = ",".join(re.findall(r"[A-Z]+", ms.group(1).upper())) if ms else "GET"
                    routes.append({"method": verb, "path": mm.group(3), "file": path, "line": n,
                                   "handler": handler_after(path, n), "framework": "FastAPI/Flask"})
                for mm in _DJ_ROUTE.finditer(line):
                    if "urls" in path:
                        routes.append({"method": "ANY", "path": "/" + mm.group(1), "file": path, "line": n,
                                       "handler": mm.group(2), "framework": "Django"})
            elif lang in {"javascript", "typescript"}:
                if line.lstrip().startswith(("*", "//", "/*")):
                    continue  # usage examples in doc comments are not routes
                for mm in _JS_ROUTE.finditer(line):
                    routes.append({"method": mm.group(2).upper().replace("ALL", "ANY").replace("USE", "MOUNT"),
                                   "path": mm.group(3), "file": path, "line": n, "handler": "",
                                   "framework": "Express-style"})
            elif lang in {"java", "kotlin"}:
                for mm in _SPRING.finditer(line):
                    routes.append({"method": mm.group(1).upper().replace("REQUEST", "ANY"), "path": mm.group(2),
                                   "file": path, "line": n, "handler": handler_after(path, n), "framework": "Spring"})
            elif lang == "go":
                for mm in _GO_ROUTE.finditer(line):
                    verb = mm.group(1).upper()
                    routes.append({"method": "ANY" if verb.startswith("HANDLE") else verb, "path": mm.group(2),
                                   "file": path, "line": n, "handler": "", "framework": "Go net/http-style"})
    for r in routes:
        r["url"] = index.github_url(r["file"], r["line"])
        r["auxiliary"] = is_auxiliary(r["file"])
    routes.sort(key=lambda r: (r["auxiliary"], r["path"], r["method"]))
    return {"routes": routes[:300], "count": len(routes),
            "app_routes": sum(1 for r in routes if not r["auxiliary"])}


# ------------------------------------------------------------------ trace

def trace(index: RepoIndex, symbol: str, depth: int = 3, max_nodes: int = 40) -> dict:
    """Static call tree from a symbol (AST-resolved for Python, heuristic otherwise)."""
    defs = index.find_symbol(symbol)
    if not defs:
        raise RepoError(f"Symbol '{symbol}' was not found in the index.", 404)
    root = defs[0]
    nodes = {sym_key(root): {"id": sym_key(root), "name": root.qualname, "path": root.path, "line": root.start,
                             "end": root.end, "depth": 0, "url": index.github_url(root.path, root.start, root.end)}}
    edges = []
    q = deque([(root, 0)])
    while q and len(nodes) < max_nodes:
        s, d = q.popleft()
        if d >= depth:
            continue
        for callee, line in index.graph.calls.get(sym_key(s), []):
            k = sym_key(callee)
            edges.append({"src": sym_key(s), "dst": k, "line": line, "path": s.path,
                          "url": index.github_url(s.path, line)})
            if k not in nodes and len(nodes) < max_nodes:
                nodes[k] = {"id": k, "name": callee.qualname, "path": callee.path, "line": callee.start,
                            "end": callee.end, "depth": d + 1,
                            "url": index.github_url(callee.path, callee.start, callee.end)}
                q.append((callee, d + 1))
    callers = []
    rk = sym_key(root)
    for caller_key, outs in index.graph.calls.items():
        for callee, line in outs:
            if sym_key(callee) == rk:
                p = caller_key.split("::")[0]
                callers.append({"caller": caller_key.split("::")[1], "path": p, "line": line,
                                "url": index.github_url(p, line)})
    parser = index.parsed[root.path].parser
    return {"root": nodes[rk], "nodes": list(nodes.values()), "edges": edges, "callers": callers[:30],
            "alternatives": [d.to_dict() for d in defs[1:6]], "precision": "exact (AST)" if parser == "ast" else "heuristic"}


# ------------------------------------------------------------------ onboarding

def onboarding_facts(index: RepoIndex) -> dict:
    langs = Counter(language_of(p) for p in index.files)
    for drop in ("text", "markdown"):
        langs.pop(drop, None)
    setup = []
    for p in ("package.json",):
        if p in index.files:
            try:
                scripts = json.loads(index.files[p]).get("scripts", {})
                setup += [{"command": f"npm run {k}", "detail": str(v)[:120], "path": p} for k, v in list(scripts.items())[:8]]
            except ValueError:
                pass
    for p, t in index.files.items():
        if posixpath.basename(p).lower().startswith("readme"):
            for m in re.finditer(r"```(?:bash|sh|shell|console|zsh)?\n(.*?)```", t, re.S):
                for ln in m.group(1).split("\n"):
                    ln = ln.strip().lstrip("$ ").strip()
                    if re.match(r"^(pip|npm|yarn|pnpm|bun|uv|poetry|go|cargo|make|docker|python|uvicorn|mvn|gradle|\./)", ln):
                        setup.append({"command": ln[:160], "detail": "from README", "path": p})
            break
    key = sorted(((p, s) for p, s in index.graph.rank.items() if not is_auxiliary(p)), key=lambda kv: -kv[1])[:10]
    tests = sorted({p.split("/")[0] for p in index.all_paths if _is_test(p)})[:5]
    return {
        "languages": langs.most_common(8),
        "entry_points": [{**e, "url": index.github_url(e["path"], e["line"])} for e in index.graph.entry_points],
        "key_files": [{"path": p, "score": round(s * 100, 2), "imported_by": len(index.graph.in_edges(p)),
                       "url": index.github_url(p)} for p, s in key],
        "setup": setup[:14],
        "test_locations": tests,
        "external_packages": Counter(pkg for c in index.graph.external.values() for pkg in c).most_common(15),
    }


def narrate(index: RepoIndex, llm: LLM | None, kind: str, facts: dict) -> dict | None:
    """Optional LLM write-up grounded in the facts plus the code they point to."""
    if llm is None:
        return None
    ev = EvidenceSet()
    if kind == "onboarding":
        for p in [p for p in index.files if posixpath.basename(p).lower().startswith("readme")][:1]:
            add_chunk(ev, index, p, 1, 50, reason="README")
        for e in facts["entry_points"][:3]:
            add_chunk(ev, index, e["path"], max(1, e["line"] - 3), e["line"] + 35, reason="entry point")
        for k in facts["key_files"][:4]:
            add_chunk(ev, index, k["path"], 1, 40, reason=f"key module, imported by {k['imported_by']} files")
        task = ("Write a developer onboarding guide: what the project does, how to run it, the 5 files to read "
                "first and why, how a request/command flows through the code, and where tests live.")
    elif kind == "security":
        for f in facts["findings"][:10]:
            add_chunk(ev, index, f["path"], max(1, f["line"] - 6), f["line"] + 6, reason=f"{f['rule']}: {f['title']}")
        task = ("Review these static-analysis leads. For each, say whether the code shown makes it a real risk "
                "(e.g. is the input user-controlled?), its impact and the fix. Be honest when it is a false positive.")
    elif kind == "trace":
        for n in facts["nodes"][:10]:
            add_chunk(ev, index, n["path"], n["line"], n["end"], reason=f"call-graph node {n['name']}")
        task = f"Explain the execution flow starting at {facts['root']['name']}, step by step, in call order."
    else:
        return None
    from .agent import SYSTEM
    packed = ev.pack(12000)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Repository: {index.full_name}\nTask: {task}\n\n<evidence>\n{packed}\n</evidence>"}]
    try:
        text = "".join(llm.stream(msgs, max_tokens=1400))
    except LLMUnavailable as e:
        return {"answer": f"⚠ {e}", "citations": [], "unverified": [], "grounding": None}
    return verify_citations(text, ev, index)


# ------------------------------------------------------------------ compare

def compare(index: RepoIndex, gh: GitHubClient, base: str, head: str, llm: LLM | None) -> dict:
    data = gh.compare(RepoRef(index.owner, index.name), base, head)
    files = data.get("files", [])[:100]
    summary = {
        "base": base, "head": head, "status": data.get("status"), "ahead_by": data.get("ahead_by"),
        "behind_by": data.get("behind_by"), "total_commits": data.get("total_commits"),
        "url": data.get("html_url", ""),
        "commits": [{"sha": c["sha"][:7], "message": (c.get("commit", {}).get("message") or "").split("\n")[0][:120],
                     "url": c.get("html_url")} for c in data.get("commits", [])[-30:]],
        "files": [{"path": f["filename"], "status": f["status"], "additions": f["additions"],
                   "deletions": f["deletions"], "url": f.get("blob_url")} for f in files],
    }
    by_dir = Counter(f["filename"].split("/")[0] if "/" in f["filename"] else "(root)" for f in files)
    summary["areas"] = by_dir.most_common(10)
    if llm is not None and files:
        ev = EvidenceSet()
        for f in sorted(files, key=lambda f: -(f["additions"] + f["deletions"]))[:8]:
            patch = (f.get("patch") or "")[:2500]
            if patch:
                ev.add(f["filename"], 0, 0, patch, reason=f"diff ({f['status']}, +{f['additions']}/-{f['deletions']})",
                       kind="diff", url=f.get("blob_url") or "")
        from .agent import SYSTEM
        msgs = [{"role": "system", "content": SYSTEM.replace("[S2:14-20]", "[S2]")},
                {"role": "user", "content": f"Summarise what changed between {base} and {head} in "
                 f"{index.full_name}: behaviour changes, risky changes, and anything reviewers should check. "
                 f"Cite diffs as [S#].\nCommits:\n" + "\n".join(c["message"] for c in summary["commits"])
                 + f"\n\n<evidence>\n{ev.pack(12000)}\n</evidence>"}]
        try:
            summary["narrative"] = verify_citations("".join(llm.stream(msgs, max_tokens=1200)), ev, None)
        except LLMUnavailable as e:
            summary["narrative"] = {"answer": f"⚠ {e}", "citations": [], "unverified": [], "grounding": None}
    return summary

