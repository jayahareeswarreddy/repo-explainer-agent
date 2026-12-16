"""Offline fakes: a GitHub client backed by an in-memory zip, and a scripted LLM."""

from __future__ import annotations

import io
import json
import re
import zipfile
from types import SimpleNamespace

from repo_explainer.github import GitHubClient, RepoError, RepoRef

SAMPLE_REPO = {
    "README.md": "# Shop API\n\nA tiny shop service.\n\n```bash\npip install -r requirements.txt\nuvicorn shop.main:app\n```\n",
    "requirements.txt": "fastapi\nrequests\n",
    "shop/__init__.py": "",
    "shop/main.py": (
        "from fastapi import FastAPI\n"
        "from .orders import create_order, list_orders\n"
        "from .db import get_conn\n"
        "\n"
        "app = FastAPI()\n"
        "\n"
        "\n"
        "@app.get('/orders')\n"
        "def orders():\n"
        "    return list_orders(get_conn())\n"
        "\n"
        "\n"
        "@app.post('/orders')\n"
        "def new_order(item: str, qty: int):\n"
        "    return create_order(get_conn(), item, qty)\n"
    ),
    "shop/orders.py": (
        "from .db import execute\n"
        "from .pricing import price_for\n"
        "\n"
        "\n"
        "def create_order(conn, item, qty):\n"
        "    \"\"\"Insert an order after pricing it.\"\"\"\n"
        "    total = price_for(item) * qty\n"
        "    execute(conn, f\"INSERT INTO orders VALUES ('{item}', {qty}, {total})\")\n"
        "    return {'item': item, 'total': total}\n"
        "\n"
        "\n"
        "def list_orders(conn):\n"
        "    return execute(conn, 'SELECT * FROM orders')\n"
    ),
    "shop/pricing.py": (
        "PRICES = {'apple': 3, 'pear': 4}\n"
        "\n"
        "\n"
        "def price_for(item):\n"
        "    return PRICES.get(item, 0)\n"
    ),
    "shop/db.py": (
        "import sqlite3\n"
        "\n"
        "\n"
        "def get_conn():\n"
        "    return sqlite3.connect('shop.db')\n"
        "\n"
        "\n"
        "def execute(conn, sql):\n"
        "    return conn.execute(sql).fetchall()\n"
    ),
    "web/src/api.ts": (
        "import { formatPrice } from './format';\n"
        "\n"
        "export async function fetchOrders(): Promise<any[]> {\n"
        "  const r = await fetch('/orders');\n"
        "  return r.json();\n"
        "}\n"
        "\n"
        "export function render(el: HTMLElement, html: string) {\n"
        "  el.innerHTML = html;\n"
        "}\n"
    ),
    "web/src/format.ts": "export function formatPrice(n: number): string {\n  return `$${n}`;\n}\n",
    "tests/test_orders.py": "from shop.orders import create_order\n\n\ndef test_create():\n    assert create_order\n",
}

SHA = "a" * 40


def make_zip(files: dict[str, str], prefix: str = "shop-aaaaaaa") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{prefix}/", "")
        for p, t in files.items():
            zf.writestr(f"{prefix}/{p}", t)
    return buf.getvalue()


class FakeGitHub(GitHubClient):
    def __init__(self, files=None, sha=SHA, settings=None):
        from repo_explainer.config import Settings
        super().__init__(settings or Settings(cache_dir=".cache-test"))
        self.files = files if files is not None else SAMPLE_REPO
        self.sha = sha
        self.downloads = 0
        self.resolves = 0

    def resolve(self, ref: RepoRef):
        self.resolves += 1
        if ref.name == "missing":
            raise RepoError("Repository not found (only public repos are supported).", 404)
        return (ref.ref or "main"), (ref.ref if ref.ref and len(ref.ref) == 40 else self.sha)

    def download_archive(self, ref, sha, progress=None):
        import tempfile
        self.downloads += 1
        buf = tempfile.SpooledTemporaryFile()
        buf.write(make_zip(self.files))
        buf.seek(0)
        if progress:
            progress(1024)
        return buf

    def compare(self, ref, base, head):
        return {"status": "ahead", "ahead_by": 1, "behind_by": 0, "total_commits": 1,
                "html_url": f"https://github.com/{ref.owner}/{ref.name}/compare/{base}...{head}",
                "commits": [{"sha": "b" * 40, "commit": {"message": "Price orders"}, "html_url": "https://github.com/x"}],
                "files": [{"filename": "shop/orders.py", "status": "modified", "additions": 3, "deletions": 1,
                           "blob_url": "https://github.com/o/r/blob/x/shop/orders.py",
                           "patch": "@@ -1 +1 @@\n-total = 0\n+total = price_for(item) * qty"}]}


class ScriptedLLM:
    """Answers by citing the first evidence source it was shown, plus optionally
    a fabricated citation, so tests can check verification both ways."""

    name = "scripted"

    def __init__(self, fabricate: bool = False, tool_calls: list | None = None, json_reply: dict | None = None):
        self.fabricate = fabricate
        self.tool_calls = list(tool_calls or [])
        self.json_reply = json_reply
        self.calls = []

    def _answer(self, messages) -> str:
        user = messages[-1]["content"]
        m = re.search(r"\[(S\d+)\] (\S+) lines (\d+)-(\d+)", user)
        if not m:
            return "I could not find this in the evidence."
        sid, _path, a, _b = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        text = f"The logic lives here [{sid}:{a}-{a + 1}]."
        if self.fabricate:
            text += " It is also configured in [S99:1-2] and `nowhere/fake.py:10-20`."
        return text

    def complete(self, messages, max_tokens=1200, tools=None, json_mode=False):
        self.calls.append(("complete", messages))
        if json_mode:
            return SimpleNamespace(content=json.dumps(self.json_reply or {}), tool_calls=None)
        if tools and self.tool_calls:
            name, args = self.tool_calls.pop(0)
            call = SimpleNamespace(id=f"call{len(self.calls)}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
            return SimpleNamespace(content="", tool_calls=[call])
        return SimpleNamespace(content=self._answer(messages), tool_calls=None)

    def stream(self, messages, max_tokens=1200):
        self.calls.append(("stream", messages))
        text = self._answer(messages)
        for i in range(0, len(text), 7):
            yield text[i:i + 7]
