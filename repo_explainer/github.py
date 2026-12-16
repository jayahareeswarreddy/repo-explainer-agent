"""GitHub access: URL parsing, commit resolution, bounded archive download and
safe, prioritized file extraction.

Security notes
- Owner/repo names are validated against GitHub's own character rules before
  they go into any URL, so user input cannot redirect requests elsewhere.
- The archive is streamed with a hard byte cap (Content-Length is checked first
  but never trusted) into a spooled temp file, never fully into RAM.
- Nothing is written to disk from the zip, so zip-slip is impossible; member
  names are still normalised and `..`/absolute paths are rejected. Uncompressed
  bytes are counted as they are actually read (zip-bomb guard).
"""

from __future__ import annotations

import posixpath
import re
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass

import requests

from .config import SETTINGS, Settings

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class RepoError(Exception):
    """An error whose message is safe to show to the user."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str
    ref: str | None = None  # branch, tag or sha the user asked for; None = default branch

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"


def parse_repo_url(text: str) -> RepoRef:
    """Accepts https://github.com/o/r, .../tree/<ref>, .../commit/<sha>, git@github.com:o/r.git
    and the `o/r` shorthand."""
    s = (text or "").strip()
    if len(s) > 400:
        raise RepoError("Repository URL is too long.")
    s = re.sub(r"^git@github\.com:", "https://github.com/", s)
    m = re.match(r"^(?:https?://)?(?:www\.)?github\.com/(.+)$", s, re.I)
    path = m.group(1) if m else s
    path = path.split("#", 1)[0].split("?", 1)[0].strip("/")
    parts = path.split("/")
    shorthand_ref = len(parts) >= 4 and parts[2] in {"tree", "commit", "blob"}
    if len(parts) < 2 or (not m and len(parts) != 2 and not shorthand_ref):
        raise RepoError("Enter a GitHub repository URL like https://github.com/owner/repo.")
    owner, name = parts[0], re.sub(r"\.git$", "", parts[1])
    if not _OWNER_RE.match(owner) or not _REPO_RE.match(name) or name in {".", ".."}:
        raise RepoError("That does not look like a valid GitHub owner/repository name.")
    ref = None
    if len(parts) >= 4 and parts[2] in {"tree", "commit", "blob"}:
        ref = "/".join(parts[3:]) if parts[2] == "tree" else parts[3]
        if not _REF_RE.match(ref) or ".." in ref:
            raise RepoError("Invalid branch, tag or commit in the URL.")
    return RepoRef(owner, name, ref)


# --------------------------------------------------------------------------- HTTP

class GitHubClient:
    API = "https://api.github.com"

    def __init__(self, settings: Settings = SETTINGS, session: requests.Session | None = None):
        self.s = settings
        self.http = session or requests.Session()
        self.headers = {"Accept": "application/vnd.github+json", "User-Agent": "repo-explainer"}
        if settings.github_token:
            self.headers["Authorization"] = f"Bearer {settings.github_token}"

    def _get(self, url: str, **kw) -> requests.Response:
        headers = {**self.headers, **kw.pop("headers", {})}
        for attempt in range(3):
            try:
                r = self.http.get(url, headers=headers, timeout=30, **kw)
            except requests.RequestException as e:
                if attempt == 2:
                    raise RepoError(f"Could not reach GitHub ({type(e).__name__}).", 502) from e
                time.sleep(1 + attempt)
                continue
            # GitHub's secondary limits answer 429/5xx transiently while quota remains: retry those
            transient = r.status_code >= 500 or (r.status_code == 429 and r.headers.get("X-RateLimit-Remaining") != "0")
            if not transient or attempt == 2:
                break
            ra = r.headers.get("Retry-After", "")
            time.sleep(min(int(ra), 10) if ra.isdigit() else 1.5 * (attempt + 1))
        if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
            raise RepoError("GitHub API rate limit reached (60/hour without a token). "
                            "Set GITHUB_TOKEN to raise it to 5000/hour.", 429)
        if r.status_code == 429:
            raise RepoError("GitHub is temporarily throttling requests; try again in a minute.", 429)
        if r.status_code == 404:
            raise RepoError("Repository, branch or commit not found (only public repos are supported).", 404)
        if r.status_code == 422:
            raise RepoError("GitHub could not resolve that branch, tag or commit.", 404)
        if r.status_code >= 400:
            raise RepoError(f"GitHub API error ({r.status_code}).", 502)
        return r

    def ls_remote(self, ref: RepoRef, want: str | None = None,
                  cap: int = 4 * 2**20) -> tuple[str | None, dict[str, str]]:
        """Read git's smart-HTTP ref advertisement (what `git ls-remote` uses).
        Unlike the REST API this costs no API quota and is not subject to the
        REST endpoint throttling, and it names the default branch (HEAD symref).
        Parsing is incremental and stops as soon as `want` (None = HEAD) is known,
        because busy repos advertise megabytes of refs/pull/* after it.
        Returns (default_branch, {refname: sha})."""
        url = f"https://github.com/{ref.owner}/{ref.name}.git/info/refs?service=git-upload-pack"
        refs: dict[str, str] = {}
        default = None

        def satisfied(last: str) -> bool:
            if want is None:
                return "HEAD" in refs
            if f"refs/heads/{want}" in refs:
                return True
            tag = f"refs/tags/{want}"
            return tag in refs and last != tag  # the peeled ^{} line, if any, directly follows the tag

        try:
            r = self.http.get(url, headers={"User-Agent": "git/2.45 repo-explainer"}, stream=True, timeout=(10, 30))
        except requests.RequestException as e:
            raise RepoError(f"Could not reach GitHub ({type(e).__name__}).", 502) from e
        with r:
            if r.status_code in (401, 403, 404):
                raise RepoError("Repository not found (only public repos are supported).", 404)
            if r.status_code != 200:
                raise RepoError(f"GitHub error ({r.status_code}).", 502)
            buf = bytearray()
            read = 0
            for block in r.iter_content(64 * 1024):
                buf += block
                read += len(block)
                while len(buf) >= 4:
                    try:
                        n = int(buf[:4], 16)
                    except ValueError:
                        return default, refs
                    if n == 0:
                        del buf[:4]
                        continue
                    if len(buf) < n:
                        break  # wait for the rest of this pkt-line
                    line = bytes(buf[4:n]).rstrip(b"\n")
                    del buf[:n]
                    if line.startswith(b"#"):
                        continue
                    head, _, caps = line.partition(b"\x00")
                    sha, _, name = head.decode("utf-8", "replace").partition(" ")
                    if not _SHA_RE.match(sha):
                        continue
                    m = re.search(rb"symref=HEAD:refs/heads/(\S+)", caps)
                    if m:
                        default = m.group(1).decode("utf-8", "replace")
                    refs[name] = sha
                    if satisfied(name):
                        return default, refs
                if read >= cap:
                    break
        return default, refs

    def resolve(self, ref: RepoRef) -> tuple[str, str]:
        """Returns (branch_or_ref_label, commit_sha). Pinning to a sha makes the
        index cache key and every citation link immutable."""
        base = f"{self.API}/repos/{ref.owner}/{ref.name}"
        label = ref.ref
        if label and _SHA_RE.match(label):
            return label, label
        default, refs = self.ls_remote(ref, want=label)
        if not label:
            if "HEAD" in refs:
                return default or "HEAD", refs["HEAD"]
            raise RepoError("Repository is empty.", 422)
        for name in (f"refs/heads/{label}", f"refs/tags/{label}^{{}}", f"refs/tags/{label}"):
            if name in refs:  # ^{} is the commit an annotated tag points to
                return label, refs[name]
        # short sha or a ref beyond the advertisement cap: fall back to the REST API
        r = self._get(f"{base}/commits/{requests.utils.quote(label, safe='/')}",
                      headers={"Accept": "application/vnd.github.sha"})
        sha = r.text.strip()
        if not _SHA_RE.match(sha):
            raise RepoError("GitHub returned an unexpected commit id.", 502)
        return label, sha

    def download_archive(self, ref: RepoRef, sha: str,
                         progress: Callable[[int], None] | None = None) -> tempfile.SpooledTemporaryFile:
        url = f"https://codeload.github.com/{ref.owner}/{ref.name}/zip/{sha}"
        try:
            r = self.http.get(url, headers=self.headers, stream=True, timeout=(15, 120))
        except requests.RequestException as e:
            raise RepoError(f"Download failed ({type(e).__name__}).", 502) from e
        with r:
            if r.status_code != 200:
                raise RepoError(f"Archive download failed ({r.status_code}).", 502)
            cap = self.s.max_download_bytes
            declared = r.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > cap:
                raise RepoError(f"Repository archive is too large (>{cap // 2**20} MB).", 413)
            buf = tempfile.SpooledTemporaryFile(max_size=8 * 2**20)
            total = 0
            for block in r.iter_content(64 * 1024):
                total += len(block)
                if total > cap:
                    buf.close()
                    raise RepoError(f"Repository archive is too large (>{cap // 2**20} MB).", 413)
                buf.write(block)
                if progress:
                    progress(total)
            buf.seek(0)
            return buf

    def compare(self, ref: RepoRef, base: str, head: str) -> dict:
        for v in (base, head):
            if not _REF_RE.match(v) or ".." in v:
                raise RepoError("Invalid ref for comparison.")
        url = f"{self.API}/repos/{ref.owner}/{ref.name}/compare/{base}...{head}"
        return self._get(url, params={"per_page": 100}).json()


# --------------------------------------------------------------------- extraction

TEXT_EXTS = {
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue", ".svelte",
    ".java", ".kt", ".kts", ".scala", ".go", ".rs", ".rb", ".php", ".cs", ".swift",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".m", ".dart", ".ex", ".exs", ".erl", ".lua",
    ".r", ".jl", ".sh", ".bash", ".ps1", ".sql", ".graphql", ".proto", ".tf",
    ".md", ".rst", ".txt", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".json", ".xml",
    ".html", ".css", ".scss",
}
SPECIAL_FILES = {"dockerfile", "makefile", "procfile", "gemfile", "rakefile", "justfile",
                 "jenkinsfile", "vagrantfile"}
SKIP_DIRS = {"node_modules", ".git", "dist", "build", "vendor", ".next", ".nuxt", "out",
             "__pycache__", "venv", ".venv", "env", "site-packages", "target", "coverage",
             ".idea", ".vscode", ".tox", ".mypy_cache", ".pytest_cache", "bower_components",
             "third_party", "external", ".gradle", "Pods", ".terraform"}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock",
              "composer.lock", "gemfile.lock", "go.sum", "uv.lock", "pipfile.lock", "bun.lockb"}
CODE_EXTS = TEXT_EXTS - {".md", ".rst", ".txt", ".yml", ".yaml", ".toml", ".cfg", ".ini",
                         ".json", ".xml", ".html", ".css", ".scss"}
MANIFESTS = {"package.json", "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt",
             "go.mod", "cargo.toml", "pom.xml", "build.gradle", "build.gradle.kts", "gemfile",
             "dockerfile", "docker-compose.yml", "compose.yaml", "makefile", "render.yaml"}
_TESTY = re.compile(r"(^|/)(tests?|__tests__|spec|specs|testdata|fixtures?|examples?|samples?|docs?|"
                    r"benchmarks?|migrations)(/|$)|(_test\.go|\.test\.[jt]sx?|\.spec\.[jt]sx?|(^|/)test_[^/]*\.py|"
                    r"(^|/)conftest\.py)$", re.I)


def is_auxiliary(path: str) -> bool:
    """Tests, examples, docs, fixtures, benchmarks: useful context, but not the system's architecture."""
    return bool(_TESTY.search(path)) or path.startswith((".github/", ".devcontainer/", ".circleci/"))


def _wanted(path: str) -> bool:
    parts = path.split("/")
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return False
    base = parts[-1].lower()
    if base in SKIP_FILES or base.endswith((".min.js", ".min.css", ".map", ".bundle.js")):
        return False
    ext = posixpath.splitext(base)[1]
    return ext in TEXT_EXTS or base in SPECIAL_FILES


def priority(path: str, size: int) -> float:
    """Higher is more useful for understanding the codebase. Used to choose
    which files survive the caps instead of whatever order the zip lists."""
    base = posixpath.basename(path).lower()
    ext = posixpath.splitext(base)[1]
    depth = path.count("/")
    score = 0.0
    if base.startswith("readme"):
        score += 100 - depth * 20
    if base in MANIFESTS:
        score += 60 - depth * 10
    if ext in CODE_EXTS:
        score += 40
    elif ext in {".md", ".rst"}:
        score += 10
    else:
        score += 5
    if _TESTY.search(path):
        score -= 25
    if re.search(r"(^|/)(main|app|index|server|cli|__main__|api|routes?|core)\.\w+$", path, re.I):
        score += 15
    score -= depth * 2
    score -= min(size / 20_000, 10)
    return score


def _safe_member_path(name: str) -> str | None:
    rel = name.split("/", 1)[1] if "/" in name else ""  # strip "<repo>-<sha>/"
    if not rel or rel.endswith("/"):
        return None
    norm = posixpath.normpath(rel)
    if norm.startswith(("/", "../")) or norm == ".." or "\\" in norm or "\x00" in norm:
        return None
    return norm


@dataclass
class ExtractStats:
    considered: int = 0
    kept: int = 0
    skipped_size: int = 0
    skipped_binary: int = 0
    skipped_cap: int = 0
    total_paths: int = 0


def extract_files(archive, settings: Settings = SETTINGS) -> tuple[dict[str, str], list[str], ExtractStats]:
    """Returns (files, all_paths, stats). `files` holds the text of the kept files;
    `all_paths` lists every path in the repo (for the explorer and tree context)."""
    stats = ExtractStats()
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as e:
        raise RepoError("The downloaded archive is not a valid zip.", 502) from e
    with zf:
        all_paths: list[str] = []
        candidates = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            path = _safe_member_path(info.filename)
            if not path:
                continue
            parts = path.split("/")
            if any(p in SKIP_DIRS for p in parts[:-1]):
                continue
            all_paths.append(path)
            if not _wanted(path):
                continue
            stats.considered += 1
            if info.file_size > settings.max_file_bytes:
                stats.skipped_size += 1
                continue
            candidates.append((priority(path, info.file_size), path, info))
        stats.total_paths = len(all_paths)
        candidates.sort(key=lambda c: (-c[0], c[1]))

        files: dict[str, str] = {}
        budget = settings.max_unzipped_bytes
        for _, path, info in candidates:
            if len(files) >= settings.max_files or budget <= 0:
                stats.skipped_cap += 1
                continue
            limit = min(settings.max_file_bytes, budget)
            with zf.open(info) as fh:
                raw = fh.read(limit + 1)  # real bytes, not the header's claim; never more than the budget left
            if len(raw) > limit:
                if limit < settings.max_file_bytes:  # fits the per-file cap but not what is left of the total
                    stats.skipped_cap += 1
                else:
                    stats.skipped_size += 1
                continue
            if b"\x00" in raw[:8192]:
                stats.skipped_binary += 1
                continue
            budget -= len(raw)
            files[path] = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        stats.kept = len(files)
    return files, sorted(all_paths), stats
