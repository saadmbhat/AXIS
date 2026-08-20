"""
Thin adapter over the existing MemoryManager (memory.py).

The hybrid engine only needs three things from memory: recent dialogue history,
relevant long-term recall, and the ability to persist a turn. We isolate that
behind this bridge so the engine has no hard dependency on chromadb / sentence-
transformers being installed -- on a minimal cloud deployment those can be heavy,
so we fall back to an in-process ring buffer.
"""

from __future__ import annotations

import logging
from collections import deque

log = logging.getLogger("axis.memory")


class _InMemoryFallback:
    """Zero-dependency history store used when MemoryManager can't load."""

    def __init__(self, maxlen: int = 50):
        self._buf = deque(maxlen=maxlen)

    def add_message(self, role: str, content: str):
        self._buf.append((role, content))

    def get_recent_history(self, limit: int = 10) -> list[tuple[str, str]]:
        return list(self._buf)[-limit:]

    def retrieve_relevant_memories(self, query_text: str, top_k: int = 3) -> list[str]:
        return []

    def add_long_term_memory(self, text: str):
        self._buf.append(("memory", text))


class MemoryBridge:
    def __init__(self):
        self.backend = None
        self.kind = "fallback"
        try:
            from memory import MemoryManager

            self.backend = MemoryManager()
            self.kind = "full"
            print("[Memory] Full MemoryManager (ChromaDB + retriever) active.")
        except Exception as exc:
            print(f"[Memory] Falling back to in-memory store ({exc}).")
            self.backend = _InMemoryFallback()

    def add(self, role: str, content: str):
        try:
            self.backend.add_message(role, content)
        except Exception as exc:
            # Memory is a best-effort enhancement: never fail a user's turn
            # because persistence hiccuped.
            log.debug("memory add failed: %s", exc)

    def recent(self, limit: int = 6) -> list[tuple[str, str]]:
        try:
            return self.backend.get_recent_history(limit=limit)
        except Exception:
            return []

    def recall(self, query: str, top_k: int = 3) -> list[str]:
        try:
            return self.backend.retrieve_relevant_memories(query, top_k=top_k) or []
        except Exception:
            return []

    def remember(self, text: str):
        try:
            self.backend.add_long_term_memory(text)
        except Exception as exc:
            log.debug("long-term memory write failed: %s", exc)
