import io
import zipfile

import pytest
from fakes import make_zip

from repo_explainer.config import Settings
from repo_explainer.github import GitHubClient, RepoError, extract_files, is_auxiliary, parse_repo_url


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/pallets/flask", ("pallets", "flask", None)),
    ("github.com/pallets/flask.git", ("pallets", "flask", None)),
    ("pallets/flask", ("pallets", "flask", None)),
    ("git@github.com:pallets/flask.git", ("pallets", "flask", None)),
    ("https://github.com/pallets/flask/tree/feature/x-y", ("pallets", "flask", "feature/x-y")),
    ("https://github.com/pallets/flask/commit/" + "a" * 40, ("pallets", "flask", "a" * 40)),
    ("https://github.com/pallets/flask/blob/main/src/app.py#L3", ("pallets", "flask", "main")),
    ("https://github.com/pallets/flask?tab=readme", ("pallets", "flask", None)),
    ("pallets/flask/tree/main", ("pallets", "flask", "main")),  # the form the UI writes to ?repo=
])
def test_parse_repo_url_accepts(url, expected):
    r = parse_repo_url(url)
    assert (r.owner, r.name, r.ref) == expected


@pytest.mark.parametrize("url", [
    "", "https://gitlab.com/a/b", "https://github.com/onlyowner", "a/b/c",
    "https://github.com/../etc", "https://github.com/a/b/tree/../../x", "https://github.com/-bad/repo",
    "https://github.com/a/b%2F..", "x" * 500,
])
def test_parse_repo_url_rejects(url):
    with pytest.raises(RepoError):
        parse_repo_url(url)


def _zip(entries: dict[str, bytes]) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    buf.seek(0)
    return buf


def test_extract_skips_unsafe_and_junk(settings):
    z = _zip({
        "r-1/src/app.py": b"print('hi')\n",
        "r-1/node_modules/x/index.js": b"junk",
        "r-1/../../evil.py": b"bad",
        "r-1/img.png.py": b"\x89PNG\x00\x00binary",
        "r-1/package-lock.json": b"{}",
        "r-1/dist/bundle.js": b"x",
        "r-1/lib/x.min.js": b"x",
    })
    files, all_paths, stats = extract_files(z, settings)
    assert list(files) == ["src/app.py"]
    assert stats.skipped_binary == 1
    assert not any(".." in p for p in all_paths)


def test_extract_prioritises_source_over_tests_and_respects_caps():
    s = Settings(cache_dir=".c", max_files=3)
    z = _zip({"r/README.md": b"# r", "r/tests/test_a.py": b"x", "r/docs/a.md": b"x",
              "r/pkg/core.py": b"x", "r/pkg/main.py": b"x", "r/examples/e.py": b"x"})
    files, _, stats = extract_files(z, s)
    assert set(files) == {"README.md", "pkg/core.py", "pkg/main.py"}
    assert stats.skipped_cap == 3


def test_extract_counts_real_bytes_not_headers():
    s = Settings(cache_dir=".c", max_file_bytes=10)
    z = _zip({"r/a.py": b"x" * 50, "r/b.py": b"ok"})
    files, _, stats = extract_files(z, s)
    assert list(files) == ["b.py"] and stats.skipped_size == 1


def test_extract_unzipped_budget():
    s = Settings(cache_dir=".c", max_unzipped_bytes=100)
    z = _zip({f"r/m{i}.py": b"y" * 60 for i in range(5)})
    files, _, stats = extract_files(z, s)
    assert sum(len(t) for t in files.values()) <= 100  # never exceeds the uncompressed budget
    assert len(files) == 1 and stats.skipped_cap == 4


def test_extract_budget_still_takes_smaller_files_that_fit():
    s = Settings(cache_dir=".c", max_unzipped_bytes=100)
    z = _zip({"r/big1.py": b"a" * 70, "r/big2.py": b"b" * 70, "r/s.py": b"c" * 20})
    files, _, _ = extract_files(z, s)
    assert sum(len(t) for t in files.values()) <= 100 and "s.py" in files


def test_is_auxiliary():
    assert is_auxiliary("tests/test_x.py") and is_auxiliary("pkg/test_x.py") and is_auxiliary("examples/a.js")
    assert is_auxiliary("src/a.spec.ts") and is_auxiliary(".github/workflows/ci.yml")
    assert not is_auxiliary("src/app.py") and not is_auxiliary("contest/x.py")


class _Resp:
    def __init__(self, status=200, body=b"", headers=None, text=""):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, text

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Session:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def get(self, url, **kw):
        self.calls.append(url)
        return self.resp


def test_download_cap_enforced_while_streaming():
    s = Settings(cache_dir=".c", max_download_bytes=1000)
    gh = GitHubClient(s, session=_Session(_Resp(200, b"z" * 5000)))  # no Content-Length: must still stop
    with pytest.raises(RepoError) as e:
        gh.download_archive(parse_repo_url("a/b"), "a" * 40)
    assert e.value.status == 413


def test_download_rejects_declared_oversize():
    s = Settings(cache_dir=".c", max_download_bytes=1000)
    gh = GitHubClient(s, session=_Session(_Resp(200, b"", {"Content-Length": "999999"})))
    with pytest.raises(RepoError):
        gh.download_archive(parse_repo_url("a/b"), "a" * 40)


def _pkt(s: bytes) -> bytes:
    return b"%04x" % (len(s) + 4) + s


def test_ls_remote_head_branch_and_peeled_tag():
    head, main, feat, tag_obj, tag_commit = "1" * 40, "1" * 40, "2" * 40, "3" * 40, "4" * 40
    body = (_pkt(b"# service=git-upload-pack\n") + b"0000"
            + _pkt(head.encode() + b" HEAD\x00multi_ack symref=HEAD:refs/heads/main agent=git\n")
            + _pkt(feat.encode() + b" refs/heads/feature\n")
            + _pkt(main.encode() + b" refs/heads/main\n")
            + _pkt(tag_obj.encode() + b" refs/tags/v1\n")
            + _pkt(tag_commit.encode() + b" refs/tags/v1^{}\n") + b"0000")
    gh = GitHubClient(Settings(cache_dir=".c"), session=_Session(_Resp(200, body)))
    assert gh.resolve(parse_repo_url("a/b")) == ("main", head)
    assert gh.resolve(parse_repo_url("https://github.com/a/b/tree/feature")) == ("feature", feat)
    assert gh.resolve(parse_repo_url("https://github.com/a/b/tree/v1")) == ("v1", tag_commit)  # peeled, not the tag object


def test_ls_remote_missing_repo():
    gh = GitHubClient(Settings(cache_dir=".c"), session=_Session(_Resp(404)))
    with pytest.raises(RepoError) as e:
        gh.resolve(parse_repo_url("a/b"))
    assert e.value.status == 404


def test_make_zip_roundtrip():
    files, paths, _ = extract_files(io.BytesIO(make_zip({"a.py": "x = 1\n"})), Settings(cache_dir=".c"))
    assert files == {"a.py": "x = 1\n"}


def test_load_dotenv_fills_only_missing_keys(tmp_path, monkeypatch):
    from repo_explainer.config import load_dotenv
    env = tmp_path / ".env"
    env.write_text('# comment\nRX_A=from_file\nRX_B="quoted"\nRX_C=\nRX_D=file\n', encoding="utf-8")
    for k in ("RX_A", "RX_B", "RX_C"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RX_D", "real_env")
    load_dotenv(env)
    import os
    assert os.environ["RX_A"] == "from_file" and os.environ["RX_B"] == "quoted"
    assert "RX_C" not in os.environ          # empty placeholder is ignored
    assert os.environ["RX_D"] == "real_env"  # real environment wins
    for k in ("RX_A", "RX_B"):
        monkeypatch.delenv(k)
