/* Repo Explainer workspace. No framework, no build step.
   Security: all repository/model text is inserted with textContent, except
   Markdown answers, which go through marked -> DOMPurify. External links are
   allowed only to https://github.com/. */
"use strict";

const $ = (id) => document.getElementById(id);
const S = { key: null, summary: null, paths: [], indexed: new Set(), file: null, cy: null,
            diagram: null, component: null, busy: false, verified: new Map(), pending: [] };

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "href") { const u = safeUrl(v); if (u) el.setAttribute("href", u); }
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid instanceof Node ? kid : String(kid));
  return el;
}
/* replaceChildren that flattens nested arrays and skips null/false (native one would print "null") */
function put(el, ...kids) { el.replaceChildren(...kids.flat(3).filter((k) => k != null && k !== false)); return el; }
function safeUrl(u) { return typeof u === "string" && /^https:\/\/github\.com\//.test(u) ? u : null; }
function toast(msg) { const t = $("toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 2200); }

async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: "same-origin", ...opts,
    headers: opts.body ? { "Content-Type": "application/json" } : undefined });
  let data = null;
  try { data = await r.json(); } catch { /* non-JSON */ }
  if (!r.ok || (data && data.error)) throw new Error((data && (data.error || (data.detail && JSON.stringify(data.detail)))) || `HTTP ${r.status}`);
  return data;
}
const q = (params) => new URLSearchParams(params).toString();
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });

function renderMarkdown(container, text) {
  const html = DOMPurify.sanitize(marked.parse(text || ""), { USE_PROFILE: { html: true } });
  container.innerHTML = html;
  container.querySelectorAll("a").forEach((a) => {
    if (!safeUrl(a.getAttribute("href"))) a.removeAttribute("href");
    else { a.target = "_blank"; a.rel = "noopener noreferrer"; }
  });
}

/* Turn verified `path:a-b` code spans into clickable citation chips. */
function decorateCitations(container, citations) {
  const refs = new Map((citations || []).map((c) => [c.ref, c]));
  container.querySelectorAll("code").forEach((code) => {
    if (code.closest("pre")) return;
    const t = code.textContent.trim();
    const c = refs.get(t);
    if (c) {
      const b = h("button", { class: "cite", title: `Open ${c.ref} (verified against retrieved code)`,
        onclick: () => openFile(c.path, c.start, c.end) }, c.ref);
      code.replaceWith(b);
    } else if (/\(unverified\)$/.test(t)) {
      code.replaceWith(h("span", { class: "cite bad", title: "This citation does not match the code the model was shown, so it is not linked." }, t));
    }
  });
}

/* ------------------------------------------------------------------ loading */
const STAGES = [["resolve", "Resolve commit"], ["download", "Download"], ["extract", "Select files"],
  ["parse", "Parse (AST)"], ["graph", "Dependency graph"], ["embed", "Embeddings"], ["done", "Ready"]];

function setStage(name, cls) {
  const order = STAGES.map((s) => s[0]);
  const i = order.indexOf(name);
  [...$("stages").children].forEach((li, j) => {
    li.className = j < i ? "done" : j === i ? cls || "active" : "";
  });
  $("barFill").style.width = `${Math.round(((i + (cls === "done" ? 1 : 0.5)) / order.length) * 100)}%`;
}

async function loadRepo(url) {
  if (S.busy) return;
  S.busy = true; $("loadBtn").disabled = true;
  S.explicitRef = /\/(tree|commit|blob)\/|@[0-9a-f]{7,40}$/i.test(url);  // did the user pick a branch/commit?
  $("progress").classList.remove("hidden");
  put($("stages"), ...STAGES.map(([, label]) => h("li", {}, label)));
  setStage("resolve"); $("progressMsg").textContent = "Starting…";
  try {
    const { job_id } = await post("/api/index", { repo_url: url });
    await new Promise((resolve, reject) => {
      const es = new EventSource(`/api/index/${encodeURIComponent(job_id)}/events`);
      es.addEventListener("progress", (e) => {
        const d = JSON.parse(e.data);
        const map = { resolved: "download", snapshot: "parse", cached: "done", waiting: "download", warn: "embed" };
        const st = map[d.stage] || d.stage;
        if (STAGES.some((s) => s[0] === st)) setStage(st);
        if (d.stage === "embed" && d.total) $("barFill").style.width = `${70 + Math.round((d.done / d.total) * 25)}%`;
        if (d.message) $("progressMsg").textContent = d.message;
      });
      es.addEventListener("ready", (e) => { es.close(); setStage("done", "done"); resolve(JSON.parse(e.data).summary); });
      es.addEventListener("error", (e) => {
        es.close();
        if (e.data) { const d = JSON.parse(e.data); reject(new Error(d.message)); }
        else reject(new Error("Connection lost while indexing. Try again."));
      });
    }).then(onRepoReady);
    setTimeout(() => $("progress").classList.add("hidden"), 900);
  } catch (err) {
    [...$("stages").children].forEach((li) => { if (li.className === "active") li.className = "err"; });
    put($("progressMsg"), h("span", { class: "err" }, "⚠ " + err.message));
    if (S.pending.length) {  // never lose what the user typed
      $("question").value = S.pending.splice(0).join("\n\n");
      addMsg("bot", h("div", { class: "muted" }, "Loading failed, so the question was not sent. It is back in the box below."));
    }
  } finally {
    S.busy = false; $("loadBtn").disabled = false;
    drainPending();
  }
}

// Questions asked while a repository is loading wait for it, then go to the new repository.
function queueQuestion(question) {
  S.pending.push(question);
  addMsg("user", h("div", { class: "bubble" }, question));
  addMsg("bot", h("div", { class: "muted" }, "The repository is still loading. I'll answer this as soon as it's ready."));
}
async function drainPending() {
  while (S.pending.length && S.key && !S.busy) await ask(S.pending.shift());
}

async function onRepoReady(summary) {
  S.key = summary.key; S.summary = summary; S.file = null; S.component = null;
  const u = new URL(location.href); u.searchParams.set("repo", S.explicitRef ? `${summary.repo}/tree/${summary.branch}` : summary.repo); history.replaceState(null, "", u);
  $("empty").classList.add("hidden"); $("workspace").classList.remove("hidden"); $("mobileTabs").classList.remove("hidden");
  const badge = $("repoBadge");
  badge.textContent = `${summary.repo} @ ${summary.branch} · ${summary.sha.slice(0, 7)}`;
  badge.href = safeUrl(`https://github.com/${summary.repo}/tree/${summary.sha}`);
  badge.classList.remove("hidden");
  $("repoFacts").textContent = `${summary.num_files} files · ${summary.num_symbols} symbols · ${summary.num_edges} import edges · ` +
    (summary.dense ? "hybrid search" : "keyword search (no embedding key)") + (summary.skipped_cap ? ` · ${summary.skipped_cap} files over cap` : "");
  put($("messages"), h("div", { class: "muted" }, `Loaded ${summary.repo}. Ask anything about it — or paste a stack trace.`));
  put($("srcCode")); put($("srcSide")); $("srcPath").textContent = "Select a file";
  const { tree } = await api(`/api/tree?${q({ key: S.key })}`);
  S.paths = tree.map((t) => t.path); S.indexed = new Set(tree.filter((t) => t.indexed).map((t) => t.path));
  renderTree();
  showCenter("diagram");
  loadDiagram();
  S.insightsLoaded = {};
}

/* ------------------------------------------------------------------ explorer */
function buildTree(paths) {
  const root = {};
  for (const p of paths) {
    let node = root;
    const parts = p.split("/");
    parts.forEach((part, i) => {
      if (i === parts.length - 1) (node.__files ||= []).push(p);
      else node = node[part] ||= {};
    });
  }
  return root;
}
function renderTree() {
  const f = $("treeFilter").value.trim().toLowerCase();
  const el = $("tree");
  if (f) {
    const hits = S.paths.filter((p) => p.toLowerCase().includes(f)).slice(0, 400);
    put(el, ...hits.map(fileNode));
    return;
  }
  const t = buildTree(S.paths);
  put(el, dirNode(t, "", true));
}
function fileNode(p) {
  const ok = S.indexed.has(p);
  return h("div", { class: `node${ok ? "" : " off"}${S.file === p ? " sel" : ""}`, role: "treeitem", title: ok ? p : `${p} (not indexed)`,
    "data-path": p, onclick: ok ? () => openFile(p) : null }, h("span", { class: "tw" }, ""), p.split("/").pop());
}
function dirNode(node, prefix, open) {
  const box = h("div");
  const dirs = Object.keys(node).filter((k) => k !== "__files").sort();
  for (const d of dirs) {
    const kids = h("div", { class: "children" });
    let expanded = false;
    const tw = h("span", { class: "tw" }, "▸");
    const row = h("div", { class: "node", role: "treeitem", "aria-expanded": "false", onclick: () => {
      expanded = !expanded; tw.textContent = expanded ? "▾" : "▸"; row.setAttribute("aria-expanded", String(expanded));
      if (expanded && !kids.childElementCount) kids.append(dirNode(node[d], prefix + d + "/", false));
      kids.classList.toggle("hidden", !expanded);
    } }, tw, d + "/");
    box.append(row, kids);
    if (open && dirs.length <= 6) row.click();
  }
  for (const p of (node.__files || []).sort()) box.append(fileNode(p));
  return box;
}
$("treeFilter").addEventListener("input", () => {
  if (!$("symbolList").classList.contains("hidden")) return searchSymbols();
  renderTree();
});
document.querySelectorAll("[data-ltab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-ltab]").forEach((x) => x.classList.toggle("active", x === b));
  const sym = b.dataset.ltab === "symbols";
  $("tree").classList.toggle("hidden", sym); $("symbolList").classList.toggle("hidden", !sym);
  $("treeFilter").placeholder = sym ? "Search functions, classes…" : "Filter files…";
  if (sym) searchSymbols(); else renderTree();
}));
let symTimer;
function searchSymbols() {
  clearTimeout(symTimer);
  symTimer = setTimeout(async () => {
    if (!S.key) return;
    const { symbols } = await api(`/api/symbols?${q({ key: S.key, q: $("treeFilter").value.trim() })}`);
    const kindMark = { function: "ƒ", method: "m", class: "C", struct: "S", interface: "I", type: "T" };
    put($("symbolList"), ...symbols.map((s) => h("div", { class: "node sym", title: `${s.qualname} — ${s.path}:${s.start}`,
      onclick: () => openFile(s.path, s.start, s.end) }, h("span", { class: "k" }, kindMark[s.kind] || "·"), s.qualname,
      h("span", { class: "muted xs" }, "  " + s.path.split("/").pop()))));
  }, 180);
}

/* ------------------------------------------------------------------ source viewer */
const HL_LANG = { python: "python", javascript: "javascript", typescript: "typescript", go: "go", rust: "rust",
  java: "java", kotlin: "kotlin", csharp: "csharp", ruby: "ruby", php: "php", c: "c", cpp: "cpp", swift: "swift",
  scala: "scala", markdown: "markdown", dockerfile: "dockerfile" };

async function openFile(path, start, end) {
  showCenter("source");
  if (S.file !== path) {
    $("srcPath").textContent = path; put($("srcCode"), h("span", { class: "spin" }));
    let f;
    try { f = await api(`/api/file?${q({ key: S.key, path })}`); }
    catch (e) { put($("srcCode"), h("span", { class: "err" }, " " + e.message)); return; }
    S.file = f.path; S.fileData = f;
    $("srcPath").textContent = f.path;
    $("srcMeta").textContent = `${f.lines} lines · ${f.language} · ${f.parser === "ast" ? "AST-parsed" : f.parser === "heuristic" ? "pattern-parsed" : "text"}`;
    const gh = $("srcGh"); gh.href = safeUrl(f.url); gh.classList.remove("hidden");
    const lang = HL_LANG[f.language];
    const lines = f.text.split("\n");
    const frag = document.createDocumentFragment();
    const doHl = lang && window.hljs && hljs.getLanguage(lang) && lines.length < 4000;
    lines.forEach((ln, i) => {
      const span = h("span", { class: "ln", id: `L${i + 1}` });
      if (doHl && ln.length < 1000) span.innerHTML = DOMPurify.sanitize(hljs.highlight(ln, { language: lang, ignoreIllegals: true }).value);
      else span.textContent = ln;
      span.append("\n");
      frag.append(span);
    });
    put($("srcCode"), frag);
    renderSourceSide(f);
    document.querySelectorAll("#tree .node.sel").forEach((n) => n.classList.remove("sel"));
    const tn = document.querySelector(`#tree [data-path="${CSS.escape(f.path)}"]`); if (tn) tn.classList.add("sel");
  }
  document.querySelectorAll("#srcCode .hl").forEach((x) => x.classList.remove("hl", "hl-start"));
  if (start) {
    const e2 = Math.min(end || start, start + 400);
    for (let i = start; i <= e2; i++) { const el = $(`L${i}`); if (el) el.classList.add("hl"); }
    const first = $(`L${start}`);
    if (first) { first.classList.add("hl-start"); first.scrollIntoView({ block: "center" }); }
  } else $("srcCode").scrollTop = 0;
}

function renderSourceSide(f) {
  const side = $("srcSide");
  const sec = (title, items) => items.length ? [h("h4", {}, title), ...items] : [];
  put(side, 
    ...sec("Outline", f.symbols.filter((s) => s.kind !== "heading" || f.language === "markdown").slice(0, 150)
      .map((s) => h("span", { class: "item", title: s.signature || s.qualname, onclick: () => openFile(f.path, s.start, s.end) },
        `${s.kind === "class" ? "C " : s.kind === "method" ? "  m " : "ƒ "}${s.qualname}`))),
    ...sec("Imports", f.imports.map((e) => h("span", { class: "item", title: `line ${e.line}`, onclick: () => openFile(e.dst) }, "→ " + e.dst))),
    ...sec("Imported by", f.imported_by.map((e) => h("span", { class: "item", title: `${e.src}:${e.line}`, onclick: () => openFile(e.src, e.line) }, "← " + e.src))),
    ...sec("External packages", Object.keys(f.external || {}).map((p) => h("span", { class: "pill" }, p))),
  );
}

/* ------------------------------------------------------------------ center tabs */
function showCenter(name) {
  document.querySelectorAll("[data-ctab]").forEach((b) => b.classList.toggle("active", b.dataset.ctab === name));
  ["diagram", "source", "insights"].forEach((v) => $(`view-${v}`).classList.toggle("hidden", v !== name));
  if (name === "diagram" && S.cy) setTimeout(() => S.cy.resize(), 0);
  if (name === "insights") loadInsight(currentInsight);
  if (matchMedia("(max-width:820px)").matches) setMobile("center");
}
document.querySelectorAll("[data-ctab]").forEach((b) => b.addEventListener("click", () => showCenter(b.dataset.ctab)));

/* ------------------------------------------------------------------ diagram */
const KIND_COLORS_BY_THEME = {
  light: { frontend: "#DCE8F7", api: "#F6DCD4", core: "#DCEBDD", data: "#F6E7C8", infra: "#E5E1DA",
           test: "#EADCF2", docs: "#EFEBE0", cli: "#D5EEF0", module: "#FFFFFF", file: "#FFFFFF" },
  dark:  { frontend: "#0F2540", api: "#3A1414", core: "#0E2A17", data: "#33270B", infra: "#1A1A1A",
           test: "#2A1838", docs: "#141414", cli: "#0B2A2C", module: "#121212", file: "#121212" },
};
const isDark = () => document.documentElement.dataset.theme === "dark";
const kindColor = (k) => (KIND_COLORS_BY_THEME[isDark() ? "dark" : "light"][k]) || (isDark() ? "#121212" : "#FFFFFF");
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

async function loadDiagram(opts = {}) {
  if (!S.key) return;
  const enrich = !!opts.enrich, component = opts.component || null;
  put($("diagTitle"), h("span", { class: "spin" }), enrich ? " Asking the model to describe components…" : " Building diagram…");
  try {
    const params = { key: S.key, include_aux: $("diagAux").checked };
    if (enrich) params.enrich = true;
    if (component) params.component = component;
    const d = await api(`/api/diagram?${q(params)}`);
    if (!component) S.diagram = d;
    S.component = component;
    renderDiagram(d);
  } catch (e) { put($("diagTitle"), h("span", { class: "err" }, "⚠ " + e.message)); }
}

// Diagram labels: boxes are sized to their text so labels never spill out. Long paths wrap
// after "/" (zero-width spaces mark the break points) and the box grows to the wrapped height.
const NODE_CHAR = 6.7, NODE_PAD = 22, NODE_MAX_W = 230, NODE_LINE = 15;
function nodeBox(label, minW) {
  const lines = label.split("\n");
  const longest = Math.max(...lines.map((l) => l.length));
  const w = Math.max(minW, Math.min(NODE_MAX_W, Math.ceil(longest * NODE_CHAR) + NODE_PAD));
  const perLine = Math.max(4, Math.floor((w - NODE_PAD) / NODE_CHAR));
  const rows = lines.reduce((n, l) => n + Math.max(1, Math.ceil(l.length / perLine)), 0);
  return { w, hgt: Math.max(34, rows * NODE_LINE + 18) };
}
// "skills/reelkit/" shared by every box is shown once in the title instead of in each box
function sharedFolder(paths) {
  if (paths.length < 2) return "";
  const parts = paths.map((p) => p.split("/"));
  const limit = Math.min(...parts.map((p) => p.length)) - 1;  // leave every label at least one segment
  let n = 0;
  while (n < limit && parts.every((p) => p[n] === parts[0][n])) n++;
  return n ? parts[0].slice(0, n).join("/") + "/" : "";
}

function renderDiagram(d) {
  const fileLevel = d.level === "file";
  $("diagBack").hidden = !fileLevel;
  const v = d.validation || {};
  $("diagTitle").textContent = fileLevel
    ? `${d.nodes.length} files · ${d.edges.length} imports inside this component`
    : (d.per_file ? `${d.nodes.length} files (flat layout: one box per file) · ${d.edges.length} imports`
                  : `${d.nodes.length} components · ${d.edges.length} dependencies from ${d.file_edges} import statements`) +
      (v.ok === false ? ` · ${v.problems.length} invalid parts removed` : " · validated");
  if (d.truncated) $("diagTitle").textContent += ` · showing the ${d.truncated.shown} most important of ${d.truncated.total}`;
  const sum = $("diagSummary");
  if (!fileLevel && d.summary) { sum.textContent = "✦ " + d.summary; sum.classList.remove("hidden"); } else sum.classList.add("hidden");
  $("diagDetail").classList.add("hidden");

  const maxImp = Math.max(1, ...d.nodes.map((n) => n.importance || 0));
  const prefix = fileLevel || d.per_file ? "" : sharedFolder(d.nodes.map((n) => n.path).filter(Boolean));
  if (prefix) $("diagTitle").textContent += ` · in ${prefix}`;
  const els = [
    ...d.nodes.map((n) => {
      const name = n.path && n.label === n.path ? n.path.slice(prefix.length) : n.label;
      const label = fileLevel || d.per_file ? name : `${name}\n${n.file_count} file${n.file_count === 1 ? "" : "s"}`;
      const box = nodeBox(label, fileLevel || d.per_file ? 90 : 120);
      return { data: { id: n.id, label: label.replace(/([/_.-])/g, "$1\u200b"), kind: n.kind, w: box.w, hgt: box.hgt,
        tw: box.w - NODE_PAD, border: 1 + Math.round(((n.importance || 0) / maxImp) * 3) } };
    }),
    ...d.edges.map((e) => ({ data: { id: e.id, source: e.src, target: e.dst, count: e.count, label: e.count > 1 ? String(e.count) : "" } })),
  ];
  if (S.cy) S.cy.destroy();
  if (window.cytoscapeDagre && !S.dagreReg) { cytoscape.use(cytoscapeDagre); S.dagreReg = true; }
  S.cy = cytoscape({
    container: $("cy"), elements: els, minZoom: 0.15, maxZoom: 3,
    style: [
      { selector: "node", style: { shape: "round-rectangle", "background-color": (n) => kindColor(n.data("kind")),
        "border-color": isDark() ? "#4A4A4A" : "#8F826A", "border-width": "data(border)", label: "data(label)", "text-wrap": "wrap", "text-max-width": "data(tw)",
        "font-family": "ui-monospace, Consolas, monospace", "font-size": 11, color: cssVar("--fg"), "text-valign": "center",
        width: "data(w)", height: "data(hgt)", padding: "6px" } },
      { selector: "edge", style: { width: (e) => Math.min(6, 1 + Math.log2(e.data("count") || 1)), "line-color": isDark() ? "#5A5A5A" : "#B5A88F",
        "target-arrow-color": isDark() ? "#5A5A5A" : "#B5A88F", "target-arrow-shape": "triangle", "curve-style": "bezier", label: "data(label)",
        "font-size": 9, color: cssVar("--mfg"), "text-background-color": cssVar("--code-bg"), "text-background-opacity": 1, "text-background-padding": 2 } },
      { selector: ".faded", style: { opacity: 0.18 } },
      { selector: "node:selected", style: { "border-color": cssVar("--accent"), "border-width": 4 } },
      { selector: "edge.hot", style: { "line-color": cssVar("--accent"), "target-arrow-color": cssVar("--accent"), width: 3 } },
    ],
    layout: window.cytoscapeDagre ? { name: "dagre", rankDir: "LR", nodeSep: 30, rankSep: 70, padding: 20 }
                                  : { name: "cose", padding: 20, animate: false },
  });
  const cy = S.cy;
  cy.on("mouseover", "node", (e) => { const n = e.target; cy.elements().addClass("faded"); n.closedNeighborhood().removeClass("faded"); n.connectedEdges().addClass("hot"); });
  cy.on("mouseout", "node", () => cy.elements().removeClass("faded hot"));
  cy.on("tap", "node", (e) => showNodeDetail(d, e.target.id()));
  cy.on("tap", "edge", (e) => showEdgeDetail(d, e.target.id()));
  cy.on("dbltap", "node", (e) => {
    const id = e.target.id();
    if (!fileLevel && !d.per_file) loadDiagram({ component: id });
    else openFile((d.nodes.find((n) => n.id === id) || {}).path || id);
  });
  const kinds = [...new Set(d.nodes.map((n) => n.kind))];
  put($("diagLegend"), ...kinds.map((k) => h("span", {}, h("i", { style: `background:${kindColor(k)}` }), k)),
    h("span", {}, "· arrow = imports (number = import statements) · click for evidence · double-click to drill in"));
  S.cyData = d;
}

function evidenceList(d, edges, dir) {
  return edges.flatMap((e) => e.evidence.map((x) => h("span", { class: "item", title: "Open the import statement",
    onclick: () => openFile(x.src, x.line) }, `${dir === "out" ? "→" : "←"} ${x.src}:${x.line} imports ${x.dst.split("/").pop()}`)));
}
function showNodeDetail(d, id) {
  const n = d.nodes.find((x) => x.id === id); if (!n) return;
  const out = d.edges.filter((e) => e.src === id), inn = d.edges.filter((e) => e.dst === id);
  const name = (cid) => (d.nodes.find((x) => x.id === cid) || {}).label || cid;
  const panel = $("diagDetail");
  const fileLevel = d.level === "file" || !!d.per_file;
  put(panel, 
    h("button", { class: "btn ghost xs", style: "float:right", onclick: () => panel.classList.add("hidden") }, "×"),
    h("h3", {}, n.label), h("span", { class: "kind" }, n.kind),
    n.description ? h("p", {}, n.description, h("span", { class: "muted xs" }, " (AI description)")) : null,
    h("div", {}, h("a", { href: n.url, target: "_blank", rel: "noopener" }, (n.path || "repository root") + " ↗")),
    !fileLevel ? h("div", { style: "margin-top:8px" }, h("button", { class: "btn ghost xs", onclick: () => loadDiagram({ component: id }) }, "Show files and internal imports")) : null,
    fileLevel ? h("div", { style: "margin-top:8px" }, h("button", { class: "btn ghost xs", onclick: () => openFile(n.path) }, "Open source")) : null,
    n.symbols && n.symbols.length ? [h("h4", {}, "Key symbols"), ...n.symbols.map((s) => h("span", { class: "pill" }, s))] : null,
    n.external && n.external.length ? [h("h4", {}, "External packages"), ...n.external.map((s) => h("span", { class: "pill" }, s))] : null,
    out.length ? [h("h4", {}, "Depends on"), ...out.map((e) => h("div", { class: "muted xs" }, `${name(e.dst)} · ${e.count} import${e.count > 1 ? "s" : ""}`)), ...evidenceList(d, out, "out").slice(0, 12)] : null,
    inn.length ? [h("h4", {}, "Used by"), ...inn.map((e) => h("div", { class: "muted xs" }, `${name(e.src)} · ${e.count}`)), ...evidenceList(d, inn, "in").slice(0, 12)] : null,
    n.files && n.files.length ? [h("h4", {}, `Files (${n.file_count})`), ...n.files.slice(0, 80).map((f) => h("span", { class: "item", onclick: () => openFile(f) }, f))] : null,
  );
  panel.classList.remove("hidden");
}
function showEdgeDetail(d, id) {
  const e = d.edges.find((x) => x.id === id); if (!e) return;
  const name = (cid) => (d.nodes.find((x) => x.id === cid) || {}).label || cid;
  const panel = $("diagDetail");
  put(panel, 
    h("button", { class: "btn ghost xs", style: "float:right", onclick: () => panel.classList.add("hidden") }, "×"),
    h("h3", {}, `${name(e.src)} → ${name(e.dst)}`),
    h("p", { class: "muted" }, `${e.count} import statement${e.count > 1 ? "s" : ""}. Each one below is a verified source location:`),
    ...evidenceList(d, [e], "out"));
  panel.classList.remove("hidden");
}
$("diagBack").addEventListener("click", () => { if (S.diagram) { S.component = null; renderDiagram(S.diagram); } });
$("diagFit").addEventListener("click", () => S.cy && S.cy.fit(undefined, 20));
$("diagEnrich").addEventListener("click", () => loadDiagram({ enrich: true }));
$("diagAux").addEventListener("change", () => loadDiagram());
$("diagExportBtn").addEventListener("click", () => { $("diagExport").hidden = !$("diagExport").hidden; });
document.addEventListener("click", (e) => { if (!e.target.closest(".menu")) $("diagExport").hidden = true; });
$("diagExport").addEventListener("click", async (e) => {
  const kind = e.target.dataset.exp; if (!kind || !S.cyData) return;
  $("diagExport").hidden = true;
  const base = (S.summary.repo || "diagram").replace("/", "_");
  if (kind === "png") download(S.cy.png({ full: true, scale: 2, bg: cssVar("--code-bg"), output: "blob" }), `${base}-architecture.png`);
  if (kind === "json") download(new Blob([JSON.stringify(S.cyData, null, 2)], { type: "application/json" }), `${base}-graph.json`);
  if (kind === "mermaid") { await navigator.clipboard.writeText(S.cyData.mermaid || ""); toast("Mermaid source copied"); }
});
function download(blob, name) {
  const a = h("a", {}); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/* ------------------------------------------------------------------ insights */
let currentInsight = "onboarding";
document.querySelectorAll("[data-itab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-itab]").forEach((x) => x.classList.toggle("active", x === b));
  currentInsight = b.dataset.itab; loadInsight(currentInsight);
}));
const loc = (path, line, label) => h("button", { class: "loc", onclick: () => openFile(path, line) }, label || `${path}:${line}`);
const spinner = (msg) => h("div", { class: "muted" }, h("span", { class: "spin" }), " " + msg);

function narrativeBlock(n) {
  if (!n) return null;
  const box = h("div", { class: "md" });
  renderMarkdown(box, n.answer); decorateCitations(box, n.citations);
  return h("div", {}, box, groundingBadge(n));
}
function groundingBadge(r) {
  const total = (r.citations || []).length + (r.unverified || []).length;
  if (!total) return h("span", { class: "ground none" }, "no citations");
  const ok = r.citations.length;
  return h("span", { class: `ground ${ok === total ? "ok" : "part"}`, title: "Citations checked against the exact lines the model was shown" },
    `✓ ${ok}/${total} citations verified`);
}

async function loadInsight(kind) {
  const body = $("insightBody");
  if (!S.key) return;
  if (kind === "trace") return renderTraceForm(body);
  if (kind === "compare") return renderCompareForm(body);
  body.dataset.kind = kind;
  put(body, spinner("Analysing…"));
  try {
    const d = await api(`/api/analysis/${kind}?${q({ key: S.key })}`);
    if (kind === "onboarding") renderOnboarding(body, d);
    if (kind === "api") renderApi(body, d);
    if (kind === "security") renderSecurity(body, d);
  } catch (e) { put(body, h("p", { class: "err" }, "⚠ " + e.message)); }
}

function aiButton(kind, label) {
  const slot = h("div");
  const btn = h("button", { class: "btn ghost", onclick: async () => {
    btn.disabled = true; put(slot, spinner("Writing from the evidence…"));
    try {
      const d = await api(`/api/analysis/${kind}?${q({ key: S.key, narrate: true })}`);
      put(slot, d.narrative ? narrativeBlock(d.narrative) : h("p", { class: "muted" }, "No language model configured (set GROQ_API_KEY)."));
    } catch (e) { put(slot, h("p", { class: "err" }, "⚠ " + e.message)); }
    btn.disabled = false;
  } }, label);
  return [btn, slot];
}

function renderOnboarding(body, d) {
  put(body, 
    h("div", { class: "row" }, ...aiButton("onboarding", "✦ Write an onboarding guide")),
    h("h3", {}, "Languages"), h("div", {}, ...d.languages.map(([l, n]) => h("span", { class: "pill" }, `${l} · ${n}`))),
    h("h3", {}, "Entry points"),
    d.entry_points.length ? h("table", {}, h("tr", {}, h("th", {}, "Location"), h("th", {}, "Why")),
      ...d.entry_points.map((e) => h("tr", {}, h("td", {}, loc(e.path, e.line)), h("td", {}, e.reasons.join("; "), e.auxiliary ? h("span", { class: "pill" }, "example/test") : null))))
      : h("p", { class: "muted" }, "No entry points detected."),
    h("h3", {}, "Start reading here (most depended-on files)"),
    h("table", {}, h("tr", {}, h("th", {}, "File"), h("th", {}, "Imported by")),
      ...d.key_files.map((k) => h("tr", {}, h("td", {}, loc(k.path, null, k.path)), h("td", {}, `${k.imported_by} files`)))),
    h("h3", {}, "Setup & scripts"),
    d.setup.length ? h("table", {}, ...d.setup.map((s) => h("tr", {}, h("td", {}, h("code", {}, s.command)), h("td", { class: "muted" }, s.detail))))
      : h("p", { class: "muted" }, "No setup commands found in README or package.json."),
    h("h3", {}, "External packages"), h("div", {}, ...d.external_packages.map(([p, n]) => h("span", { class: "pill" }, `${p} · ${n}`))),
    d.test_locations.length ? [h("h3", {}, "Tests, examples & docs"), h("div", {}, ...d.test_locations.map((t) => h("span", { class: "pill" }, t)))] : null,
  );
}

function renderApi(body, d) {
  const app = d.routes.filter((r) => !r.auxiliary), aux = d.routes.filter((r) => r.auxiliary);
  const table = (rs) => h("table", {}, h("tr", {}, h("th", {}, "Method"), h("th", {}, "Path"), h("th", {}, "Handler"), h("th", {}, "Location")),
    ...rs.map((r) => h("tr", {}, h("td", {}, h("b", {}, r.method)), h("td", {}, h("code", {}, r.path)), h("td", {}, r.handler || "—"),
      h("td", {}, loc(r.file, r.line), h("span", { class: "muted xs" }, " " + r.framework)))));
  const auxBox = h("div", { class: "hidden" }, table(aux));
  put(body, 
    h("p", { class: "muted" }, `${app.length} application route${app.length === 1 ? "" : "s"} found by static analysis (decorators, router calls, file-based routes). Python routes come from the AST.`),
    app.length ? table(app) : h("p", {}, "No application routes detected."),
    aux.length ? h("button", { class: "btn ghost", onclick: (e) => { auxBox.classList.toggle("hidden"); e.target.remove(); } }, `Show ${aux.length} routes in tests/examples/docs`) : null,
    auxBox);
}

function renderSecurity(body, d) {
  const c = d.counts || {};
  put(body, 
    h("div", { class: "row" }, h("span", { class: "sev high" }, `${c.high || 0} high`), h("span", { class: "sev medium" }, `${c.medium || 0} medium`),
      h("span", { class: "sev low" }, `${c.low || 0} low`), h("span", { class: "muted" }, `· ${d.scanned_files} files scanned`)),
    h("p", { class: "muted" }, d.note),
    h("div", { class: "row" }, ...aiButton("security", "✦ Review leads with AI")),
    d.findings.length ? h("table", {}, h("tr", {}, h("th", {}, "Severity"), h("th", {}, "Finding"), h("th", {}, "Location"), h("th", {}, "Code")),
      ...d.findings.map((f) => h("tr", {}, h("td", {}, h("span", { class: `sev ${f.severity}` }, f.severity)),
        h("td", {}, h("b", {}, f.title), h("div", { class: "muted xs" }, f.advice)),
        h("td", {}, loc(f.path, f.line), f.in_test ? h("span", { class: "pill" }, "test/example") : null),
        h("td", {}, h("code", {}, f.code)))))
      : h("p", {}, "No findings from the rule set."));
}

function renderTraceForm(body) {
  if (body.dataset.kind === "trace" && body.dataset.key === S.key) return;
  body.dataset.kind = "trace"; body.dataset.key = S.key;
  const input = h("input", { placeholder: "function or method name, e.g. build_index", size: 36, list: "symDL" });
  const dl = h("datalist", { id: "symDL" });
  input.addEventListener("input", async () => {
    if (input.value.length < 2) return;
    const { symbols } = await api(`/api/symbols?${q({ key: S.key, q: input.value })}`);
    put(dl, ...symbols.slice(0, 20).map((s) => h("option", { value: s.name }, `${s.qualname} — ${s.path}`)));
  });
  const out = h("div");
  const run = async () => {
    if (!input.value.trim()) return;
    put(out, spinner("Tracing calls…"));
    try {
      const t = await post("/api/trace", { key: S.key, symbol: input.value.trim(), narrate: true });
      const byId = new Map(t.nodes.map((n) => [n.id, n]));
      const kids = new Map();
      t.edges.forEach((e) => { if (!kids.has(e.src)) kids.set(e.src, []); kids.get(e.src).push(e); });
      const seen = new Set();
      const lines = [];
      const walk = (id, depth) => {
        const n = byId.get(id); if (!n) return;
        lines.push(h("div", { style: `padding-left:${depth * 18}px` }, depth ? "└ " : "", loc(n.path, n.line, n.name), h("span", { class: "muted xs" }, ` ${n.path}:${n.line}`)));
        if (seen.has(id)) return; seen.add(id);
        for (const e of kids.get(id) || []) if (byId.has(e.dst) && depth < 4) walk(e.dst, depth + 1);
      };
      walk(t.root.id, 0);
      put(out, 
        h("p", { class: "muted" }, `Static call tree (${t.precision}). Click any node to open it.`),
        h("div", { class: "tree-trace" }, ...lines),
        t.callers.length ? [h("h3", {}, "Called from"), ...t.callers.map((c) => h("div", {}, loc(c.path, c.line, `${c.caller}  (${c.path}:${c.line})`)))] : null,
        t.alternatives.length ? h("p", { class: "muted xs" }, `Other definitions with this name: ${t.alternatives.map((a) => a.path + ":" + a.start).join(", ")}`) : null,
        t.narrative ? [h("h3", {}, "Execution walkthrough"), narrativeBlock(t.narrative)] : null);
    } catch (e) { put(out, h("p", { class: "err" }, "⚠ " + e.message)); }
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
  put(body, h("p", { class: "muted" }, "Follow the execution flow from a function: what it calls, and what calls it."),
    h("div", { class: "row" }, input, dl, h("button", { class: "btn", onclick: run }, "Trace")), out);
}

function renderCompareForm(body) {
  if (body.dataset.kind === "compare" && body.dataset.key === S.key) return;
  body.dataset.kind = "compare"; body.dataset.key = S.key;
  const base = h("input", { placeholder: "base: tag, branch or sha (e.g. v1.0.0)", size: 30 });
  const head = h("input", { value: S.summary.sha.slice(0, 12), size: 20 });
  const out = h("div");
  const run = async () => {
    if (!base.value.trim()) return toast("Enter a base ref");
    put(out, spinner("Comparing on GitHub…"));
    try {
      const c = await post("/api/compare", { key: S.key, base: base.value.trim(), head: head.value.trim() });
      put(out, 
        h("p", {}, `${c.total_commits} commits · ${c.files.length} files changed · status: ${c.status}`, " ",
          c.url ? h("a", { href: c.url, target: "_blank", rel: "noopener" }, "view on GitHub ↗") : null),
        c.narrative ? [h("h3", {}, "What changed"), narrativeBlock(c.narrative)] : null,
        h("h3", {}, "Areas"), h("div", {}, ...c.areas.map(([a, n]) => h("span", { class: "pill" }, `${a} · ${n}`))),
        h("h3", {}, "Files"), h("table", {}, h("tr", {}, h("th", {}, "File"), h("th", {}, "Status"), h("th", {}, "+/−")),
          ...c.files.map((f) => h("tr", {}, h("td", {}, f.url ? h("a", { href: f.url, target: "_blank", rel: "noopener" }, f.path) : f.path),
            h("td", {}, f.status), h("td", {}, `+${f.additions} −${f.deletions}`)))),
        h("h3", {}, "Commits"), ...c.commits.map((m) => h("div", {}, h("code", {}, m.sha), " ", m.message)));
    } catch (e) { put(out, h("p", { class: "err" }, "⚠ " + e.message)); }
  };
  put(body, h("p", { class: "muted" }, "Compare two commits, tags or branches: changed files, commits and an evidence-cited summary of the diff."),
    h("div", { class: "row" }, base, h("span", {}, "…"), head, h("button", { class: "btn", onclick: run }, "Compare")), out);
}

/* ------------------------------------------------------------------ chat */
function addMsg(cls, ...kids) { const m = h("div", { class: `msg ${cls}` }, ...kids); $("messages").append(m); m.scrollIntoView({ block: "end" }); return m; }

async function* sseStream(response) {
  const reader = response.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      const data = block.split("\n").filter((l) => l.startsWith("data: ")).map((l) => l.slice(6)).join("\n");
      if (data) yield JSON.parse(data);
    }
  }
}

async function ask(question) {
  if (!S.key || !question.trim()) return;
  $("askBtn").disabled = true;
  addMsg("user", h("div", { class: "bubble" }, question));
  const steps = h("div", { class: "steps" });
  const md = h("div", { class: "md cursor" });
  const meta = h("div", { class: "meta" });
  const sources = h("div");
  const msg = addMsg("bot", steps, md, meta, sources);
  let text = "", last = 0;
  try {
    const r = await fetch("/api/ask/stream", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key: S.key, question, deep: $("deepMode").checked }) });
    if (!r.ok) { let m = `HTTP ${r.status}`; try { m = (await r.json()).error || m; } catch {} throw new Error(m); }
    for await (const ev of sseStream(r)) {
      if (ev.type === "step") steps.append(h("div", {}, ev.message));
      else if (ev.type === "token") {
        text += ev.text;
        if (Date.now() - last > 70) { renderMarkdown(md, text); last = Date.now(); msg.scrollIntoView({ block: "end" }); }
      } else if (ev.type === "done") {
        md.classList.remove("cursor");
        renderMarkdown(md, ev.answer); decorateCitations(md, ev.citations);
        steps.classList.add("hidden");
        const toggleSteps = h("button", { class: "btn ghost xs", onclick: () => steps.classList.toggle("hidden") }, `${ev.mode} · ${ev.intent} · steps`);
        const copy = h("button", { class: "btn ghost xs", onclick: () => { navigator.clipboard.writeText(ev.answer); toast("Answer copied"); } }, "Copy");
        put(meta, ev.intent === "chat" ? null : groundingBadge(ev), ev.intent === "chat" ? null : toggleSteps, copy);
      } else if (ev.type === "sources") {
        const det = h("details", { class: "sources" }, h("summary", {}, `${ev.sources.length} evidence sources`),
          ...ev.sources.map((s) => h("div", { class: "src" }, h("b", {}, s.sid),
            s.kind === "code" ? loc(s.path, s.start, `${s.path}:${s.start}-${s.end}`) : h("span", {}, s.path),
            h("span", { class: "muted xs" }, s.reason))));
        put(sources, det);
      } else if (ev.type === "error") throw new Error(ev.message);
    }
  } catch (e) {
    md.classList.remove("cursor");
    md.append(h("p", { class: "err" }, "⚠ " + e.message));
  } finally {
    $("askBtn").disabled = false; msg.scrollIntoView({ block: "end" });
  }
}

$("askForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const t = $("question"), v = t.value;
  if (!v.trim()) return;
  t.value = "";
  if (S.busy) queueQuestion(v); else ask(v);
});
$("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("askForm").requestSubmit(); } });
$("deepMode").addEventListener("change", (e) => { $("askHint").textContent = e.target.checked ? "Deep mode: the agent searches, reads and follows imports (slower)" : "Fast mode: one retrieval + one LLM call"; });
$("newChat").addEventListener("click", async () => {
  if (!S.key) return;
  await post("/api/session/reset", { key: S.key });
  put($("messages"), h("div", { class: "muted" }, "New conversation."));
});

/* ------------------------------------------------------------------ resizable panes */
const PANES = { left: { prop: "--wl", min: 160, max: 560, el: ".pane.explorer" },
                right: { prop: "--wr", min: 280, max: 820, el: ".pane.chat" } };
const CENTER_MIN = 360;
let cyResizeQueued = false;
function refitCanvas() {
  if (cyResizeQueued || !S.cy) return;
  cyResizeQueued = true;
  requestAnimationFrame(() => { cyResizeQueued = false; if (S.cy) S.cy.resize(); });
}
function setPaneWidth(side, px, save = true) {
  const ws = $("workspace"), p = PANES[side], other = PANES[side === "left" ? "right" : "left"];
  const otherW = ws.querySelector(other.el).getBoundingClientRect().width;
  const room = ws.clientWidth - otherW - CENTER_MIN;
  const w = Math.round(Math.max(p.min, Math.min(p.max, room, px)));
  ws.style.setProperty(p.prop, w + "px");
  if (save) try { localStorage.setItem("rx_pane_" + side, String(w)); } catch { /* storage disabled */ }
  refitCanvas();
}
function resetPane(side) {
  $("workspace").style.removeProperty(PANES[side].prop);
  try { localStorage.removeItem("rx_pane_" + side); } catch { /* storage disabled */ }
  refitCanvas();
}
document.querySelectorAll(".gutter").forEach((g) => {
  const side = g.dataset.side;
  const widthAt = (x) => { const r = $("workspace").getBoundingClientRect(); return side === "left" ? x - r.left : r.right - x; };
  g.addEventListener("pointerdown", (e) => {
    e.preventDefault(); g.setPointerCapture(e.pointerId);
    g.classList.add("dragging"); document.body.classList.add("resizing");
  });
  g.addEventListener("pointermove", (e) => { if (g.hasPointerCapture(e.pointerId)) setPaneWidth(side, widthAt(e.clientX), false); });
  const end = (e) => {
    if (!g.hasPointerCapture(e.pointerId)) return;
    g.releasePointerCapture(e.pointerId);
    g.classList.remove("dragging"); document.body.classList.remove("resizing");
    setPaneWidth(side, widthAt(e.clientX));
  };
  g.addEventListener("pointerup", end);
  g.addEventListener("pointercancel", end);
  g.addEventListener("dblclick", () => resetPane(side));
  g.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const cur = $("workspace").querySelector(PANES[side].el).getBoundingClientRect().width;
    const grow = (e.key === "ArrowRight") === (side === "left");
    setPaneWidth(side, cur + (grow ? 1 : -1) * (e.shiftKey ? 64 : 16));
  });
});
function restorePanes() {
  for (const side of Object.keys(PANES)) {
    let v = null;
    try { v = localStorage.getItem("rx_pane_" + side); } catch { /* storage disabled */ }
    if (v && /^\d+$/.test(v)) $("workspace").style.setProperty(PANES[side].prop, v + "px");
  }
}
restorePanes();
// canvas size changes (detail panel, drag handles, window) need cytoscape to re-measure
if (window.ResizeObserver) new ResizeObserver(refitCanvas).observe($("cy"));

/* ------------------------------------------------------------------ theme */
function paintThemeButton() {
  const dark = isDark(), b = $("themeBtn");
  b.textContent = dark ? "\u2600" : "\u263E";
  const label = dark ? "Switch to light theme" : "Switch to dark theme";
  b.title = label; b.setAttribute("aria-label", label);
}
$("themeBtn").addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("rx_theme", next); } catch { /* storage disabled */ }
  paintThemeButton();
  if (S.cy && S.cyData) renderDiagram(S.cyData);  // canvas colours are not CSS, redraw
});
paintThemeButton();

/* ------------------------------------------------------------------ boot */
$("loadForm").addEventListener("submit", (e) => { e.preventDefault(); const v = $("repoInput").value.trim(); if (v) loadRepo(v); });
function setMobile(which) {
  document.querySelectorAll(".workspace > .pane").forEach((p) => p.classList.toggle("mobile-active", p.classList.contains(which)));
  document.querySelectorAll("[data-mtab]").forEach((b) => b.classList.toggle("active", b.dataset.mtab === which));
}
document.querySelectorAll("[data-mtab]").forEach((b) => b.addEventListener("click", () => setMobile(b.dataset.mtab)));
setMobile("center");
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { $("diagDetail").classList.add("hidden"); $("diagExport").hidden = true; }
  if (e.key === "/" && document.activeElement === document.body) { e.preventDefault(); $("question").focus(); }
});
const initial = new URL(location.href).searchParams.get("repo");
if (initial) { $("repoInput").value = initial; loadRepo(initial); }
