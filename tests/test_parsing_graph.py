from repo_explainer.graph import build_graph
from repo_explainer.parsing import chunk_file, parse_file

PY = '''import os
from .util import helper


@decorator
def top(a):
    """Top doc."""
    return helper(a) + inner()


class Box:
    def put(self, x):
        return top(x)

    async def get(self):
        pass


def inner():
    return 1
'''


def test_python_ast_symbols_and_spans():
    pf = parse_file("pkg/mod.py", PY)
    assert pf.parser == "ast"
    by = {s.qualname: s for s in pf.symbols}
    assert by["top"].start == 5 and by["top"].end == 8  # decorator line included
    assert by["top"].doc == "Top doc."
    assert by["Box"].kind == "class" and by["Box.put"].kind == "method" and not by["Box.put"].top_level
    assert {c for c, _ in by["top"].calls} >= {"helper", "inner"}
    assert ("os", 1) in pf.imports and (".util", 2) in pf.imports


def test_python_syntax_error_falls_back_to_heuristic():
    pf = parse_file("old.py", "def f(:\n  print 'x'\n")
    assert pf.parser == "heuristic"


def test_typescript_heuristic():
    ts = """import { a } from './a';
const b = require('b');

export interface Props { x: number }

export async function load(id: string): Promise<void> {
  const r = await fetch(id);
  return parse(r);
}

export const handler = async (req) => {
  return load(req.id);
};

class Store {
  save(item) {
    return persist(item);
  }
}
"""
    pf = parse_file("src/x.ts", ts)
    names = {s.qualname: s for s in pf.symbols}
    assert {"Props", "load", "handler", "Store", "Store.save"} <= set(names)
    assert names["load"].start == 6 and names["load"].end == 9
    assert ("./a", 1) in pf.imports and ("b", 2) in pf.imports
    assert any(c == "parse" for c, _ in names["load"].calls)


def test_go_heuristic():
    go = 'package main\n\nimport (\n\t"fmt"\n\t"example.com/m/pkg"\n)\n\nfunc main() {\n\tfmt.Println(pkg.Run())\n}\n\ntype Srv struct {\n\tx int\n}\n'
    pf = parse_file("cmd/main.go", go)
    names = {s.name for s in pf.symbols}
    assert {"main", "Srv"} <= names
    assert ("example.com/m/pkg", 5) in pf.imports


def test_chunks_align_to_declarations_and_cover_file():
    text = "\n".join(f"def f{i}():\n" + "\n".join("    x = 1" for _ in range(30)) + "\n" for i in range(6))
    pf = parse_file("a.py", text)
    chunks = chunk_file(pf, text)
    starts = {s.start for s in pf.symbols}
    assert all(c.start in starts or c.start == 1 for c in chunks)
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end + 1))
        assert c.text == "\n".join(text.split("\n")[c.start - 1:c.end])  # line numbers are exact
    assert covered >= set(range(1, len(text.split("\n"))))


def test_graph_resolves_python_ts_and_calls(index):
    edges = {(e.src, e.dst) for e in index.graph.edges}
    assert ("shop/main.py", "shop/orders.py") in edges
    assert ("shop/orders.py", "shop/pricing.py") in edges
    assert ("web/src/api.ts", "web/src/format.ts") in edges
    assert ("tests/test_orders.py", "shop/orders.py") in edges  # absolute module import
    assert index.graph.external["shop/main.py"]["fastapi"] == 1
    calls = {c.qualname for c, _ in index.graph.calls["shop/orders.py::create_order"]}
    assert {"price_for", "execute"} <= calls
    ep = index.graph.entry_points[0]
    assert ep["path"] == "shop/main.py" and ep["line"] == 5


def test_ts_alias_and_rank():
    files = {"frontend/package.json": "{}", "frontend/src/lib/x.ts": "export const x = 1\n",
             "frontend/src/app.ts": "import { x } from '@/lib/x'\n"}
    parsed = {p: parse_file(p, t) for p, t in files.items()}
    g = build_graph(parsed, files, list(files))
    assert ("frontend/src/app.ts", "frontend/src/lib/x.ts") in {(e.src, e.dst) for e in g.edges}
    assert g.rank["frontend/src/lib/x.ts"] > g.rank["frontend/src/app.ts"]


def test_js_member_assignment_functions():
    js = "var res = module.exports = {};\n\nres.send = function send(body) {\n  return this.end(body);\n};\n\nView.prototype.render = function render(opts) {\n  return x(opts);\n};\n"
    pf = parse_file("lib/response.js", js)
    by = {s.qualname: s for s in pf.symbols}
    assert by["res.send"].name == "send" and (by["res.send"].start, by["res.send"].end) == (3, 5)
    assert "View.render" in by
