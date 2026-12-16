"""Dependency and call graphs built from parsed files.

Every edge carries the file and line it came from, so anything drawn or
claimed from the graph can be shown as source evidence.
"""

from __future__ import annotations

import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .parsing import ParsedFile, Symbol

JS_EXTS = [".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".d.ts"]


@dataclass
class Edge:
    src: str
    dst: str
    line: int
    kind: str = "import"

    def to_dict(self) -> dict:
        return {"src": self.src, "dst": self.dst, "line": self.line, "kind": self.kind}


@dataclass
class CodeGraph:
    edges: list[Edge] = field(default_factory=list)
    external: dict[str, Counter] = field(default_factory=dict)  # file -> package counts
    symbols: dict[str, list[Symbol]] = field(default_factory=dict)  # name -> defs
    calls: dict[str, list[tuple[Symbol, int]]] = field(default_factory=dict)  # caller qualkey -> (callee, line)
    rank: dict[str, float] = field(default_factory=dict)
    entry_points: list[dict] = field(default_factory=list)

    def out_edges(self, path: str) -> list[Edge]:
        return [e for e in self.edges if e.src == path]

    def in_edges(self, path: str) -> list[Edge]:
        return [e for e in self.edges if e.dst == path]


def sym_key(s: Symbol) -> str:
    return f"{s.path}::{s.qualname}"


# ------------------------------------------------------------- import resolution

class Resolver:
    def __init__(self, paths: list[str], files_text: dict[str, str]):
        self.paths = set(paths)
        self.py_modules: dict[str, str] = {}
        for p in paths:
            if p.endswith(".py"):
                mod = p[:-3].replace("/", ".")
                if mod.endswith(".__init__"):
                    mod = mod[: -len(".__init__")]
                parts = mod.split(".")
                for i in range(len(parts)):  # src/pkg/mod.py is importable as pkg.mod too
                    self.py_modules.setdefault(".".join(parts[i:]), p)
        self.by_suffix: dict[str, list[str]] = defaultdict(list)
        for p in paths:
            segs = p.split("/")
            for i in range(len(segs)):
                self.by_suffix["/".join(segs[i:])].append(p)
        # roots that `@/x` / `~/x` aliases usually point at: <pkg>/src next to each package manifest
        roots = {"src", "app", ""}
        for p in paths:
            if posixpath.basename(p) in {"tsconfig.json", "jsconfig.json", "package.json", "vite.config.ts",
                                          "next.config.js", "nuxt.config.ts"}:
                d = posixpath.dirname(p)
                roots.update({posixpath.join(d, "src"), posixpath.join(d, "app"), d})
        self.alias_roots = sorted(roots, key=len, reverse=True)
        self.go_module = ""
        gomod = files_text.get("go.mod", "")
        m = re.search(r"^module\s+(\S+)", gomod, re.M)
        if m:
            self.go_module = m.group(1)
        self.go_dirs: dict[str, list[str]] = defaultdict(list)
        for p in paths:
            if p.endswith(".go") and not p.endswith("_test.go"):
                self.go_dirs[posixpath.dirname(p)].append(p)

    def _first(self, cands: list[str]) -> str | None:
        for c in cands:
            if c in self.paths:
                return c
        return None

    def resolve(self, src: str, spec: str, lang: str) -> tuple[str | None, str | None]:
        """Returns (internal_path, external_package)."""
        d = posixpath.dirname(src)
        if lang == "python":
            if spec.startswith("."):
                level = len(spec) - len(spec.lstrip("."))
                base = d
                for _ in range(level - 1):
                    base = posixpath.dirname(base)
                rest = spec.lstrip(".").replace(".", "/")
                target = posixpath.join(base, rest) if rest else base
                hit = self._first([f"{target}.py", f"{target}/__init__.py"])
                return hit, None
            hit = self.py_modules.get(spec)
            return (hit, None) if hit else (None, spec.split(".")[0])
        if lang in {"javascript", "typescript"}:
            if spec.startswith((".", "/")) or spec.startswith(("@/", "~/")):
                if spec.startswith(("@/", "~/")):
                    # prefer the alias root that contains the importing file
                    roots = sorted(self.alias_roots, key=lambda r: (not src.startswith(r + "/") if r else True, -len(r)))
                    bases = [posixpath.join(r, spec[2:]) for r in roots]
                else:
                    bases = [posixpath.normpath(posixpath.join(d, spec))]
                for b in bases:
                    b = b.lstrip("/")
                    cands = [b] + [b + e for e in JS_EXTS] + [f"{b}/index{e}" for e in JS_EXTS]
                    if b.endswith(".js"):  # TS projects import './x.js' that is really x.ts
                        cands += [b[:-3] + e for e in (".ts", ".tsx")]
                    hit = self._first(cands)
                    if hit:
                        return hit, None
                return None, None
            pkg = "/".join(spec.split("/")[:2]) if spec.startswith("@") else spec.split("/")[0]
            return None, pkg
        if lang == "go":
            if self.go_module and spec.startswith(self.go_module):
                rel = spec[len(self.go_module):].lstrip("/")
                files = sorted(self.go_dirs.get(rel, []))
                return (files[0] if files else None), None
            return None, spec
        if lang == "rust":
            if spec.startswith(("crate::", "super::", "self::")) or "::" not in spec:
                segs = [s for s in spec.split("::") if s not in {"crate", "self", "super"}]
                root = "src" if spec.startswith("crate::") else d
                for k in range(len(segs), 0, -1):
                    b = posixpath.join(root, *segs[:k])
                    hit = self._first([f"{b}.rs", f"{b}/mod.rs"])
                    if hit:
                        return hit, None
                return None, None
            return None, spec.split("::")[0]
        if lang in {"java", "kotlin", "scala", "csharp"}:
            rel = spec.replace(".", "/")
            for ext in (".java", ".kt", ".scala", ".cs"):
                hits = self.by_suffix.get(rel + ext)
                if hits:
                    return hits[0], None
            return None, ".".join(spec.split(".")[:2])
        if lang in {"c", "cpp"}:
            hit = self._first([posixpath.normpath(posixpath.join(d, spec))])
            if not hit and self.by_suffix.get(spec):
                hit = self.by_suffix[spec][0]
            return hit, None
        if lang == "ruby":
            b = posixpath.normpath(posixpath.join(d, spec))
            hit = self._first([b, b + ".rb"]) or self._first([f"lib/{spec}.rb"])
            return hit, (None if hit else spec)
        if lang == "dart" and not spec.startswith("package:"):
            return self._first([posixpath.normpath(posixpath.join(d, spec))]), None
        return None, None


# ------------------------------------------------------------------ build graph

_ENTRY_NAME = re.compile(r"(^|/)(main|__main__|app|server|index|cli|manage|wsgi|asgi|cmd/[^/]+/main)\.\w+$")


def build_graph(parsed: dict[str, ParsedFile], files_text: dict[str, str], all_paths: list[str]) -> CodeGraph:
    g = CodeGraph()
    resolver = Resolver(all_paths, files_text)
    seen = set()
    for path, pf in parsed.items():
        ext_counter: Counter = Counter()
        ext_seen: set[tuple[str, int]] = set()
        for spec, line in pf.imports:
            hit, ext = resolver.resolve(path, spec, pf.language)
            if hit and hit != path and (path, hit) not in seen:
                seen.add((path, hit))
                g.edges.append(Edge(path, hit, line))
            elif ext and not hit and (ext, line) not in ext_seen:  # `from x import y` yields two specs
                ext_seen.add((ext, line))
                ext_counter[ext] += 1
        if ext_counter:
            g.external[path] = ext_counter

    for pf in parsed.values():
        for s in pf.symbols:
            if s.kind != "heading":
                g.symbols.setdefault(s.name, []).append(s)

    imports_of: dict[str, set[str]] = defaultdict(set)
    for e in g.edges:
        imports_of[e.src].add(e.dst)
    for pf in parsed.values():
        for s in pf.symbols:
            if not s.calls:
                continue
            resolved = []
            for name, line in s.calls:
                defs = g.symbols.get(name)
                if not defs:
                    continue
                pick = ([d for d in defs if d.path == s.path]
                        or [d for d in defs if d.path in imports_of[s.path]]
                        or (defs if len(defs) == 1 else []))
                if pick and sym_key(pick[0]) != sym_key(s):
                    resolved.append((pick[0], line))
            if resolved:
                g.calls[sym_key(s)] = resolved

    g.rank = pagerank([p for p in parsed], g.edges)
    g.entry_points = detect_entry_points(parsed, files_text, g)
    return g


def pagerank(nodes: list[str], edges: list[Edge], d: float = 0.85, iters: int = 30) -> dict[str, float]:
    """Files that many others depend on rank high: a cheap 'importance' signal."""
    if not nodes:
        return {}
    idx = {n: i for i, n in enumerate(nodes)}
    out_deg = Counter(e.src for e in edges if e.src in idx and e.dst in idx)
    incoming: dict[int, list[int]] = defaultdict(list)
    for e in edges:
        if e.src in idx and e.dst in idx:
            incoming[idx[e.dst]].append(idx[e.src])
    n = len(nodes)
    pr = [1.0 / n] * n
    for _ in range(iters):
        dangling = sum(pr[idx[x]] for x in nodes if out_deg[x] == 0)
        new = []
        for i in range(n):
            s = sum(pr[j] / out_deg[nodes[j]] for j in incoming.get(i, []))
            new.append((1 - d) / n + d * (s + dangling / n))
        pr = new
    return {nodes[i]: pr[i] for i in range(n)}


def detect_entry_points(parsed: dict[str, ParsedFile], files_text: dict[str, str], g: CodeGraph) -> list[dict]:
    from .github import CODE_EXTS, is_auxiliary

    out = []
    for path, text in files_text.items():
        if posixpath.splitext(path)[1].lower() not in CODE_EXTS:
            continue  # README snippets and CI YAML are not entry points
        reasons = []
        line = 1
        m = re.search(r'^if\s+__name__\s*==\s*["\']__main__["\']', text, re.M)
        if m:
            reasons.append("`if __name__ == \"__main__\"` block")
            line = text[: m.start()].count("\n") + 1
        m = re.search(r"^func\s+main\s*\(", text, re.M)
        if m and path.endswith(".go"):
            reasons.append("Go `func main()`")
            line = text[: m.start()].count("\n") + 1
        m = re.search(r"^[ \t]*(?:export\s+)?(?:const\s+|let\s+|var\s+)?\w+[ \t]*(?::[ \t]*\w+[ \t]*)?=[ \t]*"
                      r"(?:FastAPI|Flask|Starlette|Sanic|express|Koa|fastify|Hono)\s*\(", text, re.M)
        if m:
            reasons.append("creates a web application")
            line = text[: m.start()].count("\n") + 1
        m = re.search(r"\bfn\s+main\s*\(", text)
        if m and path.endswith(".rs"):
            reasons.append("Rust `fn main()`")
            line = text[: m.start()].count("\n") + 1
        m = re.search(r"public\s+static\s+void\s+main\s*\(", text)
        if m:
            reasons.append("Java `main` method")
            line = text[: m.start()].count("\n") + 1
        strength = 2 * len(reasons)  # concrete code evidence outranks a file-name convention
        if not reasons and _ENTRY_NAME.search(path) and path in parsed and parsed[path].language not in {"markdown", "text"}:
            reasons.append("conventional entry-point file name")
            strength = 1
        if reasons:
            out.append({"path": path, "line": line, "reasons": reasons, "auxiliary": is_auxiliary(path),
                        "strength": strength})
    for path in ("package.json",):
        if path in files_text:
            m = re.search(r'"(main|bin|start)"\s*:\s*"?([^",}]+)', files_text[path])
            if m:
                ln = files_text[path][: m.start()].count("\n") + 1
                out.append({"path": path, "line": ln, "reasons": [f"package.json `{m.group(1)}` field"],
                            "auxiliary": False, "strength": 2})
    out.sort(key=lambda e: (e["auxiliary"], -e["strength"], -g.rank.get(e["path"], 0), e["path"]))
    return out[:12]
