import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fakes import FakeGitHub, ScriptedLLM  # noqa: E402

from repo_explainer.config import Settings  # noqa: E402
from repo_explainer.embeddings import HashEmbedder  # noqa: E402
from repo_explainer.index import IndexStore  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    return Settings(cache_dir=str(tmp_path / "cache"), groq_api_key="", jina_api_key="")


@pytest.fixture
def gh(settings):
    return FakeGitHub(settings=settings)


@pytest.fixture
def store(settings, gh):
    return IndexStore(settings, github=gh, embedder=HashEmbedder())


@pytest.fixture
def index(store):
    return store.start("https://github.com/acme/shop").wait()


@pytest.fixture
def llm():
    return ScriptedLLM()
