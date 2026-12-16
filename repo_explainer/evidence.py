"""Evidence packing and citation verification.

The model only ever sees numbered, line-numbered excerpts ([S1], [S2]...). After
it answers, every citation is checked against what it was shown:

- `[S2:14-20]` is valid only if S2 exists and lines 14-20 fall inside S2's range.
- `path:14-20` is valid only if the path is a shown source and the lines overlap it.
- Anything else is marked unverified in the answer and excluded from the
  citation list. The UI shows the grounding ratio next to every answer.

Citations are rewritten to a canonical `path:start-end` form and linked to the
indexed commit, so they cannot drift when the branch moves.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field

from .github import TEXT_EXTS
from .index import RepoIndex


@dataclass
class Evidence:
    sid: str
    path: str
    start: int
    end: int
    text: str
    reason: str = ""
    kind: str = "code"  # code | tree | diff | finding
    url: str = ""

    def render(self) -> str:
        if self.kind != "code":
            return f"[{self.sid}] {self.path} ({self.reason})\n{self.text}"
        lines = self.text.split("\n")
        width = len(str(self.start + len(lines)))
        body = "\n".join(f"{str(self.start + i).rjust(width)}| {ln}" for i, ln in enumerate(lines))
        return f"[{self.sid}] {self.path} lines {self.start}-{self.end}" + \
               (f" ({self.reason})" if self.reason else "") + f"\n{body}"


@dataclass
class EvidenceSet:
    items: list[Evidence] = field(default_factory=list)
    issued: int = 0  # ids are never reused, even after pack() drops items

    def add(self, path: str, start: int, end: int, text: str, reason: str = "", kind: str = "code",
            url: str = "") -> Evidence | None:
        self.issued += 1
        ev = Evidence(f"S{self.issued}", path, start, end, text, reason, kind, url)
        self.items.append(ev)
        return ev

    def by_sid(self, sid: str) -> Evidence | None:
        return next((e for e in self.items if e.sid.lower() == sid.lower()), None)

    def pack(self, budget: int) -> str:
        """Render in priority order. Items that do not fit are trimmed at a line
        boundary (keeping their real line numbers) or dropped, never cut mid-line."""
        out, used = [], 0
        kept = []
        for e in self.items:
            r = e.render()
            if used + len(r) <= budget:
                out.append(r)
                used += len(r) + 2
                kept.append(e)
                continue
            room = budget - used - 200
            if e.kind == "code" and room > 400:
                lines, acc = e.text.split("\n"), 0
                n = 0
                for ln in lines:
                    acc += len(ln) + 8
                    if acc > room:
                        break
                    n += 1
                if n >= 5:
                    e.text = "\n".join(lines[:n])
                    e.end = e.start + n - 1
                    r = e.render()
                    out.append(r)
                    used += len(r) + 2
                    kept.append(e)
        self.items = kept
        return "\n\n".join(out)


def add_chunk(ev: EvidenceSet, index: RepoIndex, path: str, start: int, end: int, reason: str = "",
              max_lines: int = 120) -> Evidence | None:
    path = index.resolve_path(path) or ""
    if not path:
        return None
    end = min(end, start + max_lines - 1)
    for item in ev.items:  # overlapping/adjacent range of the same file: grow it to the union
        if item.kind == "code" and item.path == path and start <= item.end + 2 and end >= item.start - 2:
            lo, hi = min(start, item.start), max(end, item.end)
            hi = min(hi, lo + 2 * max_lines - 1)
            item.text, item.start, item.end = index.read(path, lo, hi)
            item.url = index.github_url(path, item.start, item.end)
            return item
    text, s, e = index.read(path, start, end)
    if not text.strip():
        return None
    return ev.add(path, s, e, text, reason, url=index.github_url(path, s, e))


# ------------------------------------------------------------------ verification

# one source reference: S2, S2:14, S2:14-20, S2:1-4,7-20 (several ranges of one source)
_RANGE = r"L?\d+(?:\s*[-–]\s*L?\d+)?"
_REF = rf"S\d+(?:\s*:\s*{_RANGE}(?:\s*,\s*{_RANGE})*)?"
# a bracketed or parenthesised group of references: [S1], (S2:46-49), [S6:1-6, S5:1-10; S7]
_SID_GROUP = re.compile(rf"[\[(]\s*{_REF}(?:\s*(?:[,;]|\band\b)\s*{_REF})*\s*[\])]", re.I)
# a bare reference in prose must carry line numbers (a lone "S2" is too ambiguous)
_SID_BARE = re.compile(rf"\bS\d+\s*:\s*{_RANGE}(?:\s*,\s*{_RANGE})*", re.I)
_REF_PARTS = re.compile(r"(S\d+)(?:\s*:\s*((?:L?\d+(?:\s*[-–]\s*L?\d+)?\s*,?\s*)+))?", re.I)
_RANGE_PARTS = re.compile(r"L?(\d+)(?:\s*[-–]\s*L?(\d+))?")
_PATH_CIT = re.compile(r"`?((?:[\w.@-]+/)*[\w.@-]+\.[A-Za-z0-9]{1,8}|Dockerfile|Makefile)"
                       r":L?(\d+)(?:\s*[-–]\s*L?(\d+))?`?")


@dataclass
class Verified:
    path: str
    start: int
    end: int
    url: str
    sid: str

    @property
    def ref(self) -> str:
        return f"{self.path}:{self.start}-{self.end}" if self.end != self.start else f"{self.path}:{self.start}"

    def to_dict(self) -> dict:
        return {"path": self.path, "start": self.start, "end": self.end, "url": self.url,
                "sid": self.sid, "ref": self.ref}


def verify_citations(answer: str, ev: EvidenceSet, index: RepoIndex | None = None) -> dict:
    """Returns {answer, citations, unverified, grounding}."""
    verified: dict[str, Verified] = {}
    unverified: list[str] = []

    def accept(e: Evidence, a: int | None, b: int | None) -> Verified | None:
        if e.kind != "code":
            v = Verified(e.path, 0, 0, e.url, e.sid)
            verified.setdefault(f"{e.sid}", v)
            return v
        if a is None:
            a, b = e.start, e.end
        elif b is None:
            b = a
        if b < a:
            a, b = b, a
        if a < e.start or b > e.end:  # cited lines the model was not shown
            return None
        v = Verified(e.path, a, b, index.github_url(e.path, a, b) if index else e.url, e.sid)
        verified.setdefault(v.ref, v)
        return v

    def render_refs(text: str) -> str:
        """Check every (source, range) in a citation group; each range counts on its own."""
        rendered = []
        for rm in _REF_PARTS.finditer(text):
            sid, ranges = rm.group(1), rm.group(2)
            e = ev.by_sid(sid)
            spans = [(int(a), int(b) if b else None) for a, b in _RANGE_PARTS.findall(ranges)] if ranges else [(None, None)]
            for a, b in spans:
                v = accept(e, a, b) if e else None
                label = sid.upper() + (f":{a}" + (f"-{b}" if b else "") if a is not None else "")
                if not v:
                    unverified.append(label)
                    rendered.append(f"`{label} (unverified)`")
                else:
                    rendered.append(f"`{v.ref}`" if e.kind == "code" else f"[{e.sid}: {e.path}]")
        return ", ".join(rendered)

    out = _SID_GROUP.sub(lambda m: render_refs(m.group(0)), answer)
    pieces = re.split(r"(`[^`]*`)", out)  # bare references, outside what is already rendered
    out = "".join(p if p.startswith("`") else _SID_BARE.sub(lambda m: render_refs(m.group(0)), p) for p in pieces)

    def path_sub(m: re.Match) -> str:
        raw_path, a = m.group(1), int(m.group(2))
        b = int(m.group(3)) if m.group(3) else a
        if b < a:
            a, b = b, a
        for e in ev.items:  # verified only if every cited line was shown (no clipping)
            if e.kind == "code" and (e.path == raw_path or e.path.endswith("/" + raw_path)):
                v = accept(e, a, b)
                if v:
                    return f"`{v.ref}`"
        if index:  # a real location the model was not shown: keep, but not as verified evidence
            p = index.resolve_path(raw_path)
            if p and b <= index.line_count(p):
                unverified.append(m.group(0))
                return f"`{p}:{a}-{b}` (not in retrieved evidence)"
        if posixpath.splitext(raw_path)[1].lower() not in TEXT_EXTS:
            return m.group(0)  # e.g. a host:port, not a file citation
        unverified.append(m.group(0))
        return f"`{m.group(0).strip('`')} (unverified)`"

    # only rewrite path citations outside the ones we already canonicalised
    parts = re.split(r"(`[^`]*`)", out)
    for i, part in enumerate(parts):
        if part.startswith("`") and part.endswith("`"):
            inner = part[1:-1]
            if any(inner == v.ref for v in verified.values()) or inner.endswith("(unverified)"):
                continue
            if _PATH_CIT.fullmatch(inner):
                parts[i] = path_sub(_PATH_CIT.fullmatch(inner))
        else:
            parts[i] = _PATH_CIT.sub(path_sub, part)
    out = "".join(parts)

    cits = list(verified.values())
    total = len(cits) + len(unverified)
    return {"answer": out, "citations": [c.to_dict() for c in cits], "unverified": unverified,
            "grounding": round(len(cits) / total, 2) if total else None}
