"""Per-browser sessions and rate limiting, both bounded in memory.

A session holds only conversation history per repository index; the index
itself is shared (read-only) through IndexStore. Two users on different repos,
or the same user in two tabs on two repos, never see each other's context.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict, deque


class Session:
    def __init__(self, sid: str, turns: int):
        self.id = sid
        self.turns = turns
        self.histories: OrderedDict[str, deque] = OrderedDict()
        self.current_key: str | None = None  # for the legacy /ingest + /ask API
        self.last_seen = time.time()

    def history(self, key: str) -> deque:
        h = self.histories.get(key)
        if h is None:
            h = self.histories[key] = deque(maxlen=self.turns)
            while len(self.histories) > 5:
                self.histories.popitem(last=False)
        return h


class SessionStore:
    def __init__(self, ttl: int, max_sessions: int, turns: int):
        self.ttl, self.max, self.turns = ttl, max_sessions, turns
        self.lock = threading.Lock()
        self.items: OrderedDict[str, Session] = OrderedDict()

    def get_or_create(self, sid: str | None) -> Session:
        now = time.time()
        with self.lock:
            s = self.items.get(sid) if sid else None
            if s and now - s.last_seen > self.ttl:
                self.items.pop(s.id, None)
                s = None
            if s is None:
                s = Session(secrets.token_urlsafe(24), self.turns)
                self.items[s.id] = s
            s.last_seen = now
            self.items.move_to_end(s.id)
            while len(self.items) > self.max:
                self.items.popitem(last=False)
            return s


class RateLimiter:
    """Sliding window per (client, bucket). Empty keys are pruned so the map
    cannot grow without bound, unlike the old per-IP list."""

    def __init__(self, window: float = 600, max_keys: int = 20000):
        self.window, self.max_keys = window, max_keys
        self.lock = threading.Lock()
        self.hits: dict[tuple[str, str], deque] = {}
        self.last_prune = time.time()

    def allow(self, client: str, bucket: str, limit: int) -> bool:
        now = time.time()
        with self.lock:
            if now - self.last_prune > 60 or len(self.hits) > self.max_keys:
                self._prune(now)
            q = self.hits.setdefault((client, bucket), deque())
            while q and q[0] < now - self.window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def _prune(self, now: float):
        for k in [k for k, q in self.hits.items() if not q or q[-1] < now - self.window]:
            del self.hits[k]
        if len(self.hits) > self.max_keys:  # under attack: drop oldest
            for k in sorted(self.hits, key=lambda k: self.hits[k][-1])[: len(self.hits) - self.max_keys]:
                del self.hits[k]
        self.last_prune = now
