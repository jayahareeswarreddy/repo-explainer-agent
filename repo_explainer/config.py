"""Settings, read once from the environment. Every limit that protects memory,
quota or the host lives here so it can be tuned without touching code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: str | os.PathLike | None = None) -> None:
    """Read KEY=value lines from the project's .env into os.environ. Values
    already set in the real environment win, so hosts like Render are unaffected."""
    p = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(default_factory=lambda: os.environ.get("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"))
    jina_api_key: str = field(
        default_factory=lambda: os.environ.get("JINA_API_KEY") or os.environ.get("JINA_API_TOKEN", ""))
    jina_model: str = "jina-embeddings-v3"
    # Matryoshka truncation: 512 dims keeps ~all retrieval quality at half the RAM of 1024.
    embed_dims: int = field(default_factory=lambda: _int("EMBED_DIMS", 512))
    github_token: str = field(default_factory=lambda: os.environ.get("GITHUB_TOKEN", ""))

    # ingestion limits (free-tier memory safety)
    max_download_bytes: int = field(default_factory=lambda: _int("MAX_DOWNLOAD_MB", 80) * 1024 * 1024)
    max_unzipped_bytes: int = field(default_factory=lambda: _int("MAX_UNZIPPED_MB", 40) * 1024 * 1024)
    max_files: int = field(default_factory=lambda: _int("MAX_FILES", 600))
    max_file_bytes: int = field(default_factory=lambda: _int("MAX_FILE_KB", 200) * 1024)
    max_chunks: int = field(default_factory=lambda: _int("MAX_CHUNKS", 2500))
    max_embed_chunks: int = field(default_factory=lambda: _int("MAX_EMBED_CHUNKS", 1500))

    # caches / sessions
    cache_dir: str = field(default_factory=lambda: os.environ.get("CACHE_DIR", ".cache"))
    max_indexes_in_memory: int = field(default_factory=lambda: _int("MAX_INDEXES", 3))
    session_ttl_s: int = field(default_factory=lambda: _int("SESSION_TTL_S", 6 * 3600))
    max_sessions: int = field(default_factory=lambda: _int("MAX_SESSIONS", 500))
    history_turns: int = 6

    # rate limits per client IP per 10 minutes
    rl_ingest: int = field(default_factory=lambda: _int("RL_INGEST", 20))
    rl_ask: int = field(default_factory=lambda: _int("RL_ASK", 60))

    # context budget for the LLM (chars; ~4 chars/token)
    context_chars: int = field(default_factory=lambda: _int("CONTEXT_CHARS", 14000))


SETTINGS = Settings()
