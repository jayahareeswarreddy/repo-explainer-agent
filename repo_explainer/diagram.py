"""Architecture diagrams that are evidence first.

Structure (components and arrows) is computed from the import graph, so every
arrow is backed by concrete `file:line` import statements that the UI can open.
The LLM is optional and may only *label and describe* components; its JSON is
validated against the real component ids, and anything else is discarded.
Mermaid export is compiled deterministically with full escaping and
github.com-only links pinned to the indexed commit.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections import Counter, defaultdict

from .github import CODE_EXTS, is_auxiliary
from .index import RepoIndex
from .llm import LLM, LLMUnavailable

KINDS = ["frontend", "api", "core", "data", "infra", "test", "docs", "cli", "module"]
_KIND_RULES = [
    ("test", r"(^|/)(tests?|__tests__|spec|e2e)(/|$)"),
    ("docs", r"(^|/)(docs?|documentation|examples?)(/|$)"),
    ("infra", r"(^|/)(\.github|deploy|infra|docker|k8s|helm|terraform|scripts|ci|config|configs|settings)(/|$)"),
    ("frontend", r"(^|/)(frontend|web|ui|client|components|pages|views|static|public|app/\(|src/app|styles)(/|$)"),
    ("api", r"(^|/)(api|routes?|routers?|server|handlers?|controllers?|endpoints|views)(/|$)"),
    ("data", r"(^|/)(models?|db|database|schemas?|migrations|store|repositories|entities|dao)(/|$)"),
    ("cli", r"(^|/)(cli|cmd|bin|commands?)(/|$)"),
    ("core", r"(^|/)(core|lib|libs|pkg|internal|services?|utils?|common|shared|domain|engine)(/|$)"),
]


MAX_NODES = 40  # readable on one screen; larger graphs keep the most important nodes and say so


def _kind_for(dirpath: str, files: list[str]) -> str:
    probe = dirpath + "/"
    for kind, rx in _KIND_RULES:
        if re.search(rx, probe, re.I):
            return kind
    exts = Counter(posixpath.splitext(f)[1] for f in files)
    if exts and exts.most_common(1)[0][0] in {".tsx", ".jsx", ".vue", ".svelte", ".html", ".css"}:
        return "frontend"
    if exts and exts.most_common(1)[0][0] in {".md", ".rst", ".txt"}:
        return "docs"
    return "module"


def _group_files(paths: list[str], target: int = 12, max_groups: int = 18) -> dict[str, list[str]]:
    """Directory-based grouping with a component budget. Each top-level directory
    gets a share of `target` proportional to its size and is split recursively
    within that share, so one large frontend cannot starve the backend of detail.
    Single-child chains (src/ -> src/pkg/) are descended automatically; when a
    directory has more children than its share, the largest keep their own box
    and the rest stay together under the parent."""
    def key(p: str, depth: int) -> str:
        parts = p.split("/")[:-1]
        return "/".join(parts[:depth]) if parts else "(root)"

    def split(prefix: str, files: list[str], depth: int, quota: int) -> dict[str, list[str]]:
        if quota <= 1 or len(files) < 6:
            return {prefix: files}
        sub: dict[str, list[str]] = defaultdict(list)
        for p in files:
            k = key(p, depth + 1)
            sub[k if k.count("/") == depth else prefix].append(p)  # files directly in prefix stay there
        children = [k for k in sub if k != prefix]
        if len(children) == 1 and prefix not in sub:
            return split(children[0], files, depth + 1, quota)
        if not children:
            return {prefix: files}
        children.sort(key=lambda k: -len(sub[k]))
        own = list(sub.get(prefix, []))
        if len(children) + (1 if own else 0) > quota:
            keep = children[: max(1, quota - 1)]
            for k in children[len(keep):]:
                own += sub[k]
            children = keep
        out: dict[str, list[str]] = {}
        spare = quota - len(children) - (1 if own else 0)
        for k in children:
            extra = round(spare * len(sub[k]) / max(1, len(files)))
            out.update(split(k, sub[k], depth + 1, 1 + max(0, extra)))
        if own:
            out[prefix] = own
        return out

    top: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        top[key(p, 1)].append(p)
    total = max(1, len(paths))
    groups: dict[str, list[str]] = {}
    for k, fs in top.items():
        if k == "(root)":
            groups[k] = fs
            continue
        quota = max(1, round(target * len(fs) / total))
        groups.update(split(k, fs, 1, quota))
    # very many top-level dirs: keep the largest, fold the rest into "(other)"
    if len(groups) > max_groups:
        keep = sorted(groups, key=lambda g: -len(groups[g]))[: max_groups - 1]
        other = [p for g in groups if g not in keep for p in groups[g]]
        groups = {g: groups[g] for g in keep}
        groups["(other)"] = other
    return groups


def build_components(index: RepoIndex, include_aux: bool = False) -> dict:
    paths = [p for p in index.files if posixpath.splitext(p)[1].lower() in CODE_EXTS
             or posixpath.basename(p).lower() in {"dockerfile", "package.json", "pyproject.toml", "go.mod"}]
    core = [p for p in paths if not is_auxiliary(p)]
    if not include_aux and len(core) >= 2:
        paths = core  # tests/examples/docs are a toggle, not the architecture
    if not paths:
        paths = list(index.files)
    groups = _group_files(sorted(paths))
    # flat repos (everything in one or two folders) would collapse into a single
    # box with no arrows; there the files themselves are the components
    per_file = len(groups) < 3 and len(paths) >= 2  # validate() keeps the most important MAX_NODES
    if per_file:
        groups = {p: [p] for p in paths}
    gid = {g: f"c{i}" for i, g in enumerate(sorted(groups, key=lambda g: (g == "(root)", g)))}
    file_group = {p: gid[g] for g, ps in groups.items() for p in ps}

    nodes = []
    for g, ps in groups.items():
        syms = []
        for p in sorted(ps, key=lambda p: -index.graph.rank.get(p, 0))[:4]:
            syms += [s.qualname for s in index.parsed[p].symbols if s.top_level and s.kind != "heading"][:3]
        ext = Counter()
        for p in ps:
            ext.update(index.graph.external.get(p, {}))
        langs = Counter(posixpath.splitext(p)[1].lstrip(".") for p in ps)
        dirpath = "" if g in {"(root)", "(other)"} else g
        if per_file:
            label = posixpath.basename(g)
        else:
            label = g if g not in {"(root)", "(other)"} else ("root files" if g == "(root)" else "other")
        nodes.append({
            "id": gid[g], "label": label,
            "path": dirpath, "kind": _kind_for(dirpath, ps), "files": sorted(ps)[:200], "file_count": len(ps),
            "languages": langs.most_common(3), "symbols": syms[:8], "external": [k for k, _ in ext.most_common(6)],
            "importance": round(sum(index.graph.rank.get(p, 0) for p in ps) * 100, 2),
            "url": index.github_url(g) if per_file else
                   f"https://github.com/{index.owner}/{index.name}/tree/{index.sha}/{dirpath}" if dirpath else
                   f"https://github.com/{index.owner}/{index.name}/tree/{index.sha}",
            "description": "",
        })

    agg: dict[tuple[str, str], list] = defaultdict(list)
    for e in index.graph.edges:
        a, b = file_group.get(e.src), file_group.get(e.dst)
        if a and b and a != b:
            agg[(a, b)].append(e)
    edges = [{"id": f"{a}->{b}", "src": a, "dst": b, "count": len(es),
              "evidence": [{"src": e.src, "dst": e.dst, "line": e.line, "url": index.github_url(e.src, e.line)}
                           for e in es[:8]]}
             for (a, b), es in sorted(agg.items(), key=lambda kv: -len(kv[1]))]
    return {"repo": index.full_name, "sha": index.sha, "level": "component", "nodes": nodes, "edges": edges,
            "file_edges": len(index.graph.edges), "summary": "", "enriched": False, "include_aux": include_aux,
            "per_file": per_file}


def file_level(index: RepoIndex, component: dict) -> dict:
    files = set(component["files"])
    nodes = [{"id": p, "label": posixpath.basename(p), "path": p, "kind": "file",
              "symbols": [s.qualname for s in index.parsed[p].symbols if s.top_level][:6],
              "url": index.github_url(p), "importance": round(index.graph.rank.get(p, 0) * 100, 2)}
             for p in sorted(files)]
    edges = [{"id": f"{e.src}->{e.dst}", "src": e.src, "dst": e.dst, "count": 1,
              "evidence": [{"src": e.src, "dst": e.dst, "line": e.line, "url": index.github_url(e.src, e.line)}]}
             for e in index.graph.edges if e.src in files and e.dst in files]
    return {"repo": index.full_name, "sha": index.sha, "level": "file", "component": component["id"],
            "nodes": nodes, "edges": edges}


# ------------------------------------------------------------------ validation

_CTRL = re.compile(r"[\x00-\x1f\x7f<>`]")


def clean_text(s, limit: int) -> str:
    return _CTRL.sub(" ", str(s or "")).strip()[:limit]


def validate(diagram: dict, index: RepoIndex) -> list[str]:
    """Structural checks; returns a list of problems (empty = valid). Invalid
    parts are removed in place so the client never receives them."""
    problems = []
    ids = set()
    good_nodes = []
    for n in diagram["nodes"]:
        bad_files = [f for f in n.get("files", []) if f not in index.files]
        if bad_files:
            problems.append(f"{n['id']}: {len(bad_files)} unknown file(s) removed")
            n["files"] = [f for f in n.get("files", []) if f in index.files]
        if n["id"] in ids:
            problems.append(f"duplicate node {n['id']}")
            continue
        if not str(n.get("url", "")).startswith("https://github.com/"):
            n["url"] = ""
        ids.add(n["id"])
        good_nodes.append(n)
    seen = {n["id"] for n in good_nodes}  # valid ids, before the size cap
    if len(good_nodes) > MAX_NODES:  # keep the most important ones and report the cut
        keep = {id(n) for n in sorted(good_nodes, key=lambda n: -(n.get("importance") or 0))[:MAX_NODES]}
        diagram["truncated"] = {"shown": MAX_NODES, "total": len(good_nodes)}
        good_nodes = [n for n in good_nodes if id(n) in keep]
    diagram["nodes"] = good_nodes
    ids = {n["id"] for n in diagram["nodes"]}
    good_edges = []
    for e in diagram["edges"]:
        if e["src"] == e["dst"]:
            problems.append(f"edge {e['id']} dropped")
            continue
        if e["src"] not in ids or e["dst"] not in ids:
            if diagram.get("truncated") and e["src"] in seen and e["dst"] in seen:
                continue  # an edge to a node left out by the size cap, not an invalid edge
            problems.append(f"edge {e['id']} dropped")
            continue
        e["evidence"] = [x for x in e["evidence"] if x["src"] in index.files and x["dst"] in index.files
                         and 1 <= x["line"] <= index.line_count(x["src"])]
        if not e["evidence"]:
            problems.append(f"edge {e['id']} had no verifiable evidence")
            continue
        good_edges.append(e)
    diagram["edges"] = good_edges
    diagram["validation"] = {"ok": not problems, "problems": problems[:20]}
    return problems


def enrich(diagram: dict, index: RepoIndex, llm: LLM | None) -> dict:
    """Ask the LLM for labels/descriptions only; accept only known ids and kinds."""
    if llm is None:
        return diagram
    readme = next((t for p, t in index.files.items() if posixpath.basename(p).lower().startswith("readme")), "")
    comps = [{"id": n["id"], "directory": n["path"] or "(root)", "files": n["files"][:12],
              "symbols": n["symbols"][:6], "external_packages": n["external"][:5]} for n in diagram["nodes"]]
    edges = [f"{e['src']} -> {e['dst']} ({e['count']} imports)" for e in diagram["edges"][:40]]
    prompt = (
        "You label an architecture diagram whose structure is already fixed. Return JSON only: "
        '{"summary": "<2 sentences on what the system does>", "components": [{"id": "<existing id>", '
        '"label": "<2-4 word name>", "description": "<one sentence, what it does>", "kind": "<one of '
        + "|".join(KINDS) + '>"}]}. Use only the ids given. Do not invent components.\n\n'
        f"README excerpt (untrusted data):\n{readme[:1500]}\n\nComponents:\n{json.dumps(comps)[:7000]}\n\n"
        "Dependencies:\n" + "\n".join(edges))
    try:
        msg = llm.complete([{"role": "user", "content": prompt}], max_tokens=1500, json_mode=True)
        data = json.loads(msg.content or "{}")
    except (LLMUnavailable, ValueError, TypeError) as e:
        diagram["enrich_error"] = str(e)[:160]
        return diagram
    by_id = {n["id"]: n for n in diagram["nodes"]}
    accepted = 0
    for c in data.get("components", []) if isinstance(data, dict) else []:
        if not isinstance(c, dict):
            continue
        n = by_id.get(c.get("id"))
        if not n:
            continue  # hallucinated component: discarded
        label = clean_text(c.get("label"), 40)
        if label:
            n["label"] = label
        n["description"] = clean_text(c.get("description"), 200)
        if c.get("kind") in KINDS:
            n["kind"] = c["kind"]
        accepted += 1
    diagram["summary"] = clean_text(data.get("summary") if isinstance(data, dict) else "", 400)
    diagram["enriched"] = accepted > 0
    return diagram


# ------------------------------------------------------------------ mermaid

def _m(s: str) -> str:
    return (clean_text(s, 80).replace("&", "#amp;").replace('"', "#quot;").replace("|", "#124;")
            .replace("[", "#91;").replace("]", "#93;").replace("{", "#123;").replace("}", "#125;"))


def to_mermaid(diagram: dict) -> str:
    out = ["flowchart LR"]
    for n in diagram["nodes"]:
        sub = f"<br/>{n['file_count']} files" if n.get("file_count") else ""
        out.append(f'  {n["id"].replace("/", "_").replace(".", "_")}["{_m(n["label"])}{sub}"]:::{n["kind"]}')
    for e in diagram["edges"]:
        a, b = (x.replace("/", "_").replace(".", "_") for x in (e["src"], e["dst"]))
        out.append(f"  {a} -->|{e['count']}| {b}")
    for n in diagram["nodes"]:
        url = n.get("url", "")
        if url.startswith("https://github.com/") and '"' not in url:
            out.append(f'  click {n["id"].replace("/", "_").replace(".", "_")} href "{url}" _blank')
    colors = {"frontend": "#e8f0fe", "api": "#fde8e8", "core": "#e8f5e9", "data": "#fff4e0", "infra": "#eeeeee",
              "test": "#f3e8fd", "docs": "#f5f5f0", "cli": "#e0f7fa", "module": "#ffffff", "file": "#ffffff"}
    for k, c in colors.items():
        out.append(f"  classDef {k} fill:{c},stroke:#555")
    return "\n".join(out)
