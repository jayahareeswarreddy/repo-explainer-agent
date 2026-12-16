"""Thin Groq wrapper: retries only on real rate-limit/5xx errors (by type, not by
string matching), honours the server's retry hint, and supports streaming."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from typing import Protocol

from .config import SETTINGS, Settings


class LLMUnavailable(Exception):
    pass


class LLM(Protocol):
    name: str

    def complete(self, messages: list[dict], max_tokens: int = 1200, tools: list | None = None,
                 json_mode: bool = False): ...

    def stream(self, messages: list[dict], max_tokens: int = 1200) -> Iterator[str]: ...


class GroqLLM:
    def __init__(self, settings: Settings = SETTINGS):
        if not settings.groq_api_key:
            raise LLMUnavailable("GROQ_API_KEY is not set")
        import groq  # imported lazily so tests and keyword-only mode need no key

        self._groq = groq
        self.client = groq.Groq(api_key=settings.groq_api_key, max_retries=0, timeout=60)
        self.name = settings.groq_model
        self.extra = {"reasoning_effort": "low"} if "gpt-oss" in settings.groq_model else {}

    def _retry(self, fn):
        g = self._groq
        for attempt in range(4):
            try:
                return fn()
            except g.RateLimitError as e:
                m = re.search(r"try again in ([0-9.]+)(ms|s)", str(e))
                wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 8 * (attempt + 1)
                if wait > 45:
                    break
                time.sleep(wait + 0.5)
            except (g.APIConnectionError, g.InternalServerError):
                time.sleep(2 * (attempt + 1))
        raise LLMUnavailable("The language model is rate limited (free tier). Wait a minute and retry.")

    def complete(self, messages, max_tokens=1200, tools=None, json_mode=False):
        kw = dict(model=self.name, messages=messages, temperature=0.1, max_completion_tokens=max_tokens)
        if self.extra:
            kw["extra_body"] = self.extra
        if tools:
            kw.update(tools=tools, tool_choice="auto")
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        return self._retry(lambda: self.client.chat.completions.create(**kw)).choices[0].message

    def stream(self, messages, max_tokens=1200):
        kw = dict(model=self.name, messages=messages, temperature=0.1, max_completion_tokens=max_tokens,
                  stream=True)
        if self.extra:
            kw["extra_body"] = self.extra
        resp = self._retry(lambda: self.client.chat.completions.create(**kw))
        for part in resp:
            if part.choices and part.choices[0].delta and part.choices[0].delta.content:
                yield part.choices[0].delta.content


def default_llm(settings: Settings = SETTINGS) -> LLM | None:
    try:
        return GroqLLM(settings)
    except LLMUnavailable:
        return None
