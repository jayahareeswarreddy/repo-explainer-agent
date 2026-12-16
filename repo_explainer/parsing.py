"""Code understanding without heavy dependencies.

- Python is parsed with the standard-library `ast`: exact symbol spans, imports
  and call sites.
- Other languages use declaration patterns plus brace/indent matching. This is
  a heuristic (reported as `parser: "heuristic"`), chosen over tree-sitter to
  keep the install small and memory low on free hosting.

Output feeds three consumers: symbol-aligned chunking, the import graph and
the call graph used for execution-flow tracing.
"""

from __future__ import annotations

import ast
import posixpath
import re
from dataclasses import dataclass, field

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".vue": "javascript", ".svelte": "javascript",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".kts": "kotlin",
    ".scala": "scala", ".cs": "csharp", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".dart": "dart",
    ".md": "markdown", ".rst": "markdown",
}


def language_of(path: str) -> str:
    base = posixpath.basename(path).lower()
    if base == "dockerfile":
        return "dockerfile"
    return LANG_BY_EXT.get(posixpath.splitext(base)[1], "text")


@dataclass
class Symbol:
    name: str
    qualname: str
    kind: str  # function | method | class | interface | struct | type | heading
    path: str
    start: int
    end: int
    signature: str = ""
    doc: str = ""
    calls: list[tuple[str, int]] = field(default_factory=list)  # (callee name, line)
    top_level: bool = True

    def to_dict(self) -> dict:
        return {"name": self.name, "qualname": self.qualname, "kind": self.kind, "path": self.path,
                "start": self.start, "end": self.end, "signature": self.signature, "doc": self.doc}


@dataclass
class ParsedFile:
    path: str
    language: str
    parser: str  # ast | heuristic | none
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[tuple[str, int]] = field(default_factory=list)  # (specifier, line)
    lines: int = 0
    error: str = ""


# ------------------------------------------------------------------ python (AST)

def _py_calls(node: ast.AST) -> list[tuple[str, int]]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                out.append((f.id, n.lineno))
            elif isinstance(f, ast.Attribute):
                out.append((f.attr, n.lineno))
    return out


def _py_signature(node, src_lines: list[str]) -> str:
    line = src_lines[node.lineno - 1].strip() if node.lineno - 1 < len(src_lines) else ""
    return line[:160]


def parse_python(path: str, text: str) -> ParsedFile:
    pf = ParsedFile(path, "python", "ast", lines=text.count("\n") + 1)
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as e:  # py2 code, templates, etc.
        pf.parser, pf.error = "heuristic", f"ast: {e.__class__.__name__}"
        hp = parse_heuristic(path, text, "python")
        pf.symbols, pf.imports = hp.symbols, hp.imports
        return pf
    src_lines = text.split("\n")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                pf.imports.append((a.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            pf.imports.append((mod, node.lineno))
            for a in node.names:  # `from pkg import submodule` may name a module
                if a.name != "*":
                    pf.imports.append((f"{mod}.{a.name}" if node.module else f"{mod}{a.name}", node.lineno))

    def visit(body, prefix: str, top: bool, in_class: bool):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else ("method" if in_class else "function")
                q = f"{prefix}{node.name}"
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                doc = (ast.get_docstring(node) or "").strip().split("\n")[0][:200]
                sym = Symbol(node.name, q, kind, path, start, node.end_lineno or node.lineno,
                             _py_signature(node, src_lines), doc, top_level=top)
                if kind != "class":
                    sym.calls = _py_calls(node)
                pf.symbols.append(sym)
                visit(node.body, q + ".", False, isinstance(node, ast.ClassDef))

    visit(tree.body, "", True, False)
    return pf


# ------------------------------------------------------------ other languages

_DECLS = {
    "javascript": [
        # res.send = function send(...)  /  exports.parse = (...) =>  /  Foo.prototype.bar = function
        (r"^\s*((?:[A-Za-z_$][\w$]*\.)+[A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>)", "member"),
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(", "function"),
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?"
         r"(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][\w$]*\s*=>)", "function"),
        (r"^\s+(?:public\s+|private\s+|protected\s+|static\s+|async\s+|get\s+|set\s+)*"
         r"(?!if\b|for\b|while\b|switch\b|catch\b|return\b|function\b)([A-Za-z_$][\w$]*)\s*\([^;]*\)\s*(?::[^{;]+)?\{\s*$",
         "method"),
    ],
    "typescript": [
        (r"^\s*(?:export\s+)?(?:declare\s+)?interface\s+([A-Za-z_$][\w$]*)", "interface"),
        (r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*=", "type"),
    ],
    "go": [
        (r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*[\[(]", "function"),
        (r"^type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b", "struct"),
    ],
    "rust": [
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+([A-Za-z_]\w*)", "function"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z_]\w*)", "struct"),
        (r"^\s*impl(?:<[^>]*>)?\s+(?:[\w:<>]+\s+for\s+)?([A-Za-z_]\w*)", "class"),
    ],
    "java": [
        (r"^\s*(?:public|private|protected|abstract|final|static|sealed|\s)*\s*(?:class|interface|enum|record)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s+(?:public|private|protected|static|final|synchronized|abstract|override|suspend|\s)+"
         r"[\w<>\[\],.? ]+\s+([A-Za-z_]\w*)\s*\([^;]*$", "method"),
    ],
    "kotlin": [
        (r"^\s*(?:[a-z]+\s+)*(?:class|interface|object)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:[a-z]+\s+)*fun\s+(?:<[^>]*>\s*)?(?:[\w.]+\.)?([A-Za-z_]\w*)\s*\(", "function"),
    ],
    "csharp": [
        (r"^\s*(?:public|private|protected|internal|static|abstract|sealed|partial|\s)*\s*(?:class|interface|struct|record|enum)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s+(?:public|private|protected|internal|static|virtual|override|async|\s)+[\w<>\[\],.? ]+\s+([A-Za-z_]\w*)\s*\([^;]*$", "method"),
    ],
    "ruby": [
        (r"^\s*def\s+(?:self\.)?([A-Za-z_]\w*[?!]?)", "function"),
        (r"^\s*(?:class|module)\s+([A-Z]\w*)", "class"),
    ],
    "php": [
        (r"^\s*(?:abstract\s+|final\s+)?class\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:public\s+|private\s+|protected\s+|static\s+)*function\s+([A-Za-z_]\w*)", "function"),
    ],
    "c": [
        (r"^(?!\s)(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*\{?\s*$", "function"),
        (r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_]\w*)\s*\{", "struct"),
    ],
    "python": [
        (r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)", "function"),
        (r"^\s*class\s+([A-Za-z_]\w*)", "class"),
    ],
    "markdown": [(r"^(#{1,3})\s+(.+?)\s*#*\s*$", "heading")],
}
_DECLS["typescript"] = _DECLS["typescript"] + _DECLS["javascript"]
_DECLS["cpp"] = _DECLS["c"] + [(r"^\s*(?:class|struct|namespace)\s+([A-Za-z_]\w*)", "class")]
_DECLS["swift"] = [(r"^\s*(?:[a-z]+\s+)*func\s+([A-Za-z_]\w*)", "function"),
                   (r"^\s*(?:[a-z]+\s+)*(?:class|struct|protocol|enum|extension)\s+([A-Za-z_]\w*)", "class")]
_DECLS["scala"] = [(r"^\s*(?:[a-z]+\s+)*def\s+([A-Za-z_]\w*)", "function"),
                   (r"^\s*(?:[a-z]+\s+)*(?:class|object|trait)\s+([A-Za-z_]\w*)", "class")]
_DECLS["dart"] = _DECLS["java"]
_COMPILED = {k: [(re.compile(p), kind) for p, kind in v] for k, v in _DECLS.items()}

_IMPORTS = {
    "javascript": [r"""^\s*import\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]""",
                   r"""\brequire\(\s*['"]([^'"]+)['"]\s*\)""", r"""\bimport\(\s*['"]([^'"]+)['"]\s*\)""",
                   r"""^\s*export\s+[^'"]*?\s+from\s+['"]([^'"]+)['"]"""],
    "go": [r'^\s*import\s+(?:\w+\s+)?"([^"]+)"', r'^\s+(?:[\w.]+\s+)?"([^"]+)"\s*$'],
    "rust": [r"^\s*(?:pub\s+)?use\s+([\w:]+)", r"^\s*(?:pub\s+)?mod\s+(\w+)\s*;"],
    "java": [r"^\s*import\s+(?:static\s+)?([\w.]+)"],
    "kotlin": [r"^\s*import\s+([\w.]+)"],
    "scala": [r"^\s*import\s+([\w.]+)"],
    "csharp": [r"^\s*using\s+([\w.]+)\s*;"],
    "ruby": [r"""^\s*require_relative\s+['"]([^'"]+)['"]""", r"""^\s*require\s+['"]([^'"]+)['"]"""],
    "php": [r"^\s*use\s+([\w\\]+)", r"""(?:require|include)(?:_once)?\s*\(?\s*['"]([^'"]+)['"]"""],
    "c": [r'^\s*#\s*include\s+"([^"]+)"'],
    "python": [r"^\s*from\s+([.\w]+)\s+import\b", r"^\s*import\s+([\w.]+)"],
    "dart": [r"""^\s*import\s+['"]([^'"]+)['"]"""],
}
_IMPORTS["typescript"] = _IMPORTS["javascript"]
_IMPORTS["cpp"] = _IMPORTS["c"]
_IMPORTS_C = {k: [re.compile(p) for p in v] for k, v in _IMPORTS.items()}

_KEYWORDS = set("""if for while switch catch return function new typeof sizeof await yield else elif
with assert print super self this def class import from not and or in is lambda try except raise
match case let const var fn func go defer select range map make len append int str float bool
list dict set tuple type isinstance require""".split())
_CALL_RE = re.compile(r"\b([A-Za-z_][\w]*)\s*\(")
_STR_RE = re.compile(r"""(["'`])(?:\\.|(?!\1).)*\1""")


def _block_end(lines: list[str], i: int, lang: str) -> int:
    """0-based index of the last line of the block that starts at line i."""
    if lang in {"python", "ruby", "markdown"}:
        if lang == "ruby":
            depth = 0
            for j in range(i, len(lines)):
                s = lines[j].strip()
                if re.match(r"^(def|class|module|if|unless|while|until|case|begin|do)\b", s) or re.search(r"\bdo(\s*\|[^|]*\|)?\s*$", s):
                    depth += 1
                if re.match(r"^end\b", s):
                    depth -= 1
                    if depth <= 0:
                        return j
            return len(lines) - 1
        indent = len(lines[i]) - len(lines[i].lstrip())
        last = i
        for j in range(i + 1, len(lines)):
            s = lines[j]
            if not s.strip():
                continue
            if len(s) - len(s.lstrip()) <= indent and not s.lstrip().startswith((")", "]", "}")):
                break
            last = j
        return last
    depth, opened = 0, False
    for j in range(i, min(len(lines), i + 3000)):
        s = _STR_RE.sub('""', lines[j].split("//")[0])
        depth += s.count("{") - s.count("}")
        if "{" in s:
            opened = True
        if opened and depth <= 0:
            return j
        if not opened and j > i + 3 :  # declaration without a body (prototype, interface member)
            return i
        if not opened and s.rstrip().endswith(";"):
            return j
    return i


def parse_heuristic(path: str, text: str, lang: str | None = None) -> ParsedFile:
    lang = lang or language_of(path)
    lines = text.split("\n")
    pf = ParsedFile(path, lang, "heuristic" if lang in _COMPILED else "none", lines=len(lines))
    pats = _COMPILED.get(lang, [])
    for rx in _IMPORTS_C.get(lang, []):
        for n, line in enumerate(lines, 1):
            for m in rx.finditer(line):
                pf.imports.append((m.group(1), n))
    if not pats:
        return pf
    in_go_import = False
    for n, line in enumerate(lines):
        if lang == "go":  # only accept the bare-string import form inside import ( ... )
            if line.startswith("import ("):
                in_go_import = True
            elif in_go_import and line.startswith(")"):
                in_go_import = False
        for rx, kind in pats:
            m = rx.match(line)
            if not m:
                continue
            if kind == "heading":
                name, end = m.group(2)[:80], n
                for j in range(n + 1, len(lines)):
                    h = re.match(r"^(#{1,3})\s", lines[j])
                    if h and len(h.group(1)) <= len(m.group(1)):
                        break
                    end = j
            else:
                name = m.group(1)
                qual = name
                if kind == "member":  # a.b.c = function: name `c`, qualname without `.prototype`
                    qual = name.replace(".prototype.", ".")
                    name = name.rsplit(".", 1)[-1]
                    kind = "function"
                if name in _KEYWORDS:
                    continue
                end = _block_end(lines, n, lang)
            indent = len(line) - len(line.lstrip())
            sym = Symbol(name, qual if kind != "heading" else name, kind, path, n + 1, end + 1, line.strip()[:160],
                         top_level=indent == 0)
            if kind not in {"class", "struct", "interface", "type", "heading"}:
                for k in range(n + 1, end + 1):
                    for cm in _CALL_RE.finditer(_STR_RE.sub('""', lines[k])):
                        if cm.group(1) not in _KEYWORDS and cm.group(1) != name:
                            sym.calls.append((cm.group(1), k + 1))
            pf.symbols.append(sym)
            break
    if lang == "go":
        pf.imports = [(s, n) for s, n in pf.imports if "/" in s or "." not in s]
    # nest qualnames for methods inside classes
    classes = [s for s in pf.symbols if s.kind in {"class", "struct"}]
    for s in pf.symbols:
        if s.kind == "method":
            owner = next((c for c in reversed(classes) if c.start < s.start <= c.end), None)
            if owner:
                s.qualname = f"{owner.name}.{s.name}"
                s.top_level = False
    return pf


def parse_file(path: str, text: str) -> ParsedFile:
    lang = language_of(path)
    if lang == "python":
        return parse_python(path, text)
    return parse_heuristic(path, text, lang)


# ----------------------------------------------------------------- chunking

@dataclass
class Chunk:
    id: int
    path: str
    start: int
    end: int
    text: str
    symbols: list[str]

    def header(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


TARGET_LINES = 70
MAX_LINES = 110
OVERLAP = 8


def chunk_file(pf: ParsedFile, text: str, start_id: int = 0) -> list[Chunk]:
    """Split a file into chunks whose boundaries fall on top-level declarations,
    so a chunk usually holds whole functions/classes rather than half of two."""
    lines = text.split("\n")
    n = len(lines)
    if n == 0 or not text.strip():
        return []
    tops = sorted({s.start for s in pf.symbols if s.top_level and 1 <= s.start <= n})
    cuts = sorted({1, *tops, n + 1})
    segments = [(cuts[i], cuts[i + 1] - 1) for i in range(len(cuts) - 1) if cuts[i] <= cuts[i + 1] - 1]

    spans: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for a, b in segments:
        if b - a + 1 > MAX_LINES:  # long segment: window it
            if cur:
                spans.append(cur)
                cur = None
            i = a
            while i <= b:
                j = min(i + TARGET_LINES - 1, b)
                spans.append((i, j))
                if j >= b:
                    break
                i = j + 1 - OVERLAP
            continue
        if cur and (b - cur[0] + 1) <= TARGET_LINES:
            cur = (cur[0], b)
        else:
            if cur:
                spans.append(cur)
            cur = (a, b)
    if cur:
        spans.append(cur)

    out = []
    for a, b in spans:
        body = "\n".join(lines[a - 1:b])
        if not body.strip():
            continue
        names = [s.qualname for s in pf.symbols if a <= s.start <= b][:12]
        out.append(Chunk(start_id + len(out), pf.path, a, b, body, names))
    return out
