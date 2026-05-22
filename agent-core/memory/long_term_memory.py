"""Long-term memory with optional file or store-backed persistence."""

## 文件职责：长期记忆存储：基于键值的持久化记忆，支持分类检索
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from storage.interface import MemoryStore


@dataclass
class MemoryEntry:
    key: str
    content: str
    category: str = "decision"
    timestamp: float = field(default_factory=time.time)
    ttl: float | None = None           # 存活秒数，None 表示永不过期
    expires_at: float | None = None    # 绝对过期时间戳
    embedding: list[float] | None = None  # 语义向量（可选，用于 RAG 检索）

    def __post_init__(self):
        if self.ttl is not None and self.expires_at is None:
            self.expires_at = self.timestamp + self.ttl


class LongTermMemory:
    def __init__(self, memory_dir: Path | None = None, store: MemoryStore | None = None, *, scope: str | None = None, tenant_id: str | None = None):
        self._store: MemoryStore | None = store
        self._scope = scope
        self._tenant_id = tenant_id or ""
        self.memory_dir = Path(memory_dir) if memory_dir is not None else None
        if self.memory_dir is not None:
            self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, MemoryEntry] = {}
        self._loaded_categories: set[str] = set()
        self._lock = None  # asyncio.Lock() created lazily (Python 3.8 compat)
        if self.memory_dir is not None:
            self._load_files()
        if self._store is not None:
            self._load_store_entries()

    def _scoped_key(self, key: str) -> str:
        parts = [p for p in (self._tenant_id, self._scope, key) if p]
        return ":".join(parts) if parts else key

    def remember(self, key: str, content: str, category: str = "decision", *, ttl: float | None = None, embedding: list[float] | None = None):
        scoped_key = self._scoped_key(key)
        entry = MemoryEntry(key=scoped_key, content=content, category=category, ttl=ttl, embedding=embedding)
        self._entries[scoped_key] = entry
        if self._store is not None:
            self._run_async(
                self._store.save(
                    key=entry.key,
                    content=entry.content,
                    category=entry.category,
                    metadata={
                        "timestamp": entry.timestamp,
                        "ttl": entry.ttl,
                        "expires_at": entry.expires_at,
                        "embedding": entry.embedding,
                    },
                )
            )
        elif self.memory_dir is not None:
            self._save_file(entry)

    def recall(self, key: str) -> str | None:
        scoped_key = self._scoped_key(key)
        entry = self._entries.get(scoped_key)
        if entry is None and self._store is not None:
            stored = self._run_async_read(self._store.load(scoped_key))
            if stored:
                entry = self._cache_entry(stored)
        if entry is None:
            return None
        if self._is_expired(entry):
            self._entries.pop(scoped_key, None)
            if self._store is not None:
                self._run_async(self._store.delete(scoped_key))
            elif self.memory_dir is not None:
                (self.memory_dir / f"{scoped_key}.json").unlink(missing_ok=True)
            return None
        return entry.content

    def forget(self, key: str):
        """删除指定记忆条目（内存 + 持久化存储）。"""
        scoped_key = self._scoped_key(key)
        self._entries.pop(scoped_key, None)
        if self._store is not None:
            self._run_async(self._store.delete(scoped_key))
        elif self.memory_dir is not None:
            (self.memory_dir / f"{scoped_key}.json").unlink(missing_ok=True)

    def update(self, key: str, content: str | None = None, category: str | None = None):
        """原地更新已有条目的 content 和/或 category，刷新 timestamp。"""
        scoped_key = self._scoped_key(key)
        entry = self._entries.get(scoped_key)
        if entry is None and self._store is not None:
            stored = self._run_async_read(self._store.load(scoped_key))
            if stored:
                entry = self._cache_entry(stored)
        if entry is None:
            return
        if content is not None:
            entry.content = content
        if category is not None:
            entry.category = category
        entry.timestamp = time.time()
        if entry.ttl is not None:
            entry.expires_at = entry.timestamp + entry.ttl
        if self._store is not None:
            self._run_async(
                self._store.save(
                    key=entry.key,
                    content=entry.content,
                    category=entry.category,
                    metadata={
                        "timestamp": entry.timestamp,
                        "ttl": entry.ttl,
                        "expires_at": entry.expires_at,
                        "embedding": entry.embedding,
                    },
                )
            )
        elif self.memory_dir is not None:
            self._save_file(entry)

    @staticmethod
    def _is_expired(entry: MemoryEntry) -> bool:
        return entry.expires_at is not None and time.time() > entry.expires_at

    def recall_by_category(self, category: str) -> list[str]:
        if self._store is not None and category not in self._loaded_categories:
            stored_entries = self._run_async_read(self._store.load_by_category(category)) or []
            for item in stored_entries:
                self._cache_entry(item)
            self._loaded_categories.add(category)
        entries = sorted(self._entries.values(), key=lambda item: item.timestamp)
        return [
            entry.content
            for entry in entries
            if entry.category == category and not self._is_expired(entry)
        ]

    def get_injectable_context(self) -> str:
        if not self._entries and self._store is None:
            return ""
        decisions = self.recall_by_category("decision")
        milestones = self.recall_by_category("milestone")
        errors = self.recall_by_category("error_pattern")
        parts = []
        if decisions:
            parts.append("[Key Decisions]\n" + "\n".join(f"- {item}" for item in decisions[-10:]))
        if milestones:
            parts.append("[Completed Milestones]\n" + "\n".join(f"- {item}" for item in milestones[-5:]))
        if errors:
            parts.append("[Known Error Patterns]\n" + "\n".join(f"- {item}" for item in errors[-5:]))
        return "\n\n".join(parts)

    # ── Semantic search (RAG) ─────────────────────────────

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b) or len(a) == 0:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search_similar(self, query_embedding: list[float], top_k: int = 5, min_score: float = 0.0) -> list[tuple[str, float]]:
        """语义召回：返回 top_k 条最相似记忆的 (content, score) 列表。"""
        if not query_embedding:
            return []

        candidates: list[tuple[MemoryEntry, float]] = []
        for entry in self._entries.values():
            if self._is_expired(entry) or entry.embedding is None:
                continue
            score = self._cosine_similarity(query_embedding, entry.embedding)
            if score >= min_score:
                candidates.append((entry, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return [(entry.content, score) for entry, score in candidates[:top_k]]

    def search_similar_with_keys(self, query_embedding: list[float], top_k: int = 5, min_score: float = 0.0) -> list[tuple[str, str, float]]:
        """语义召回（带键名）：返回 (key, content, score) 三元组。"""
        if not query_embedding:
            return []

        candidates: list[tuple[MemoryEntry, float]] = []
        for entry in self._entries.values():
            if self._is_expired(entry) or entry.embedding is None:
                continue
            score = self._cosine_similarity(query_embedding, entry.embedding)
            if score >= min_score:
                candidates.append((entry, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return [(entry.key, entry.content, score) for entry, score in candidates[:top_k]]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _run_async(coro) -> None:
        """Run an async coroutine, usable from both sync and async contexts."""
        async def _safe_coro():
            try:
                await coro
            except Exception as err:
                import logging
                logging.getLogger("agent_core.memory").warning("LongTermMemory store write failed: %s", err)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_safe_coro())
            return
        loop.create_task(_safe_coro())

    @staticmethod
    def _run_async_read(coro):
        """Run an async coroutine for reads. Returns None if an event loop is already running."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        # Event loop already running: cannot block here.
        # The in-memory cache should have the data.
        coro.close()
        return None

    def _load_store_entries(self):
        assert self._store is not None
        stored_entries = self._run_async_read(self._store.load_all()) or []
        for item in stored_entries:
            self._cache_entry(item)

    def _cache_entry(self, item: dict[str, Any]) -> MemoryEntry:
        metadata = item.get("metadata") or {}
        embedding_raw = metadata.get("embedding") or item.get("embedding")
        embedding: list[float] | None = None
        if embedding_raw is not None and isinstance(embedding_raw, list):
            embedding = [float(x) for x in embedding_raw]
        entry = MemoryEntry(
            key=item["key"],
            content=item["content"],
            category=item.get("category", "decision"),
            timestamp=metadata.get("timestamp", time.time()),
            ttl=metadata.get("ttl") or item.get("ttl"),
            expires_at=metadata.get("expires_at") or item.get("expires_at"),
            embedding=embedding,
        )
        self._entries[entry.key] = entry
        return entry

    def _load_files(self):
        for path in sorted(self.memory_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            self._cache_entry(payload)

    def _save_file(self, entry: MemoryEntry):
        (self.memory_dir / f"{entry.key}.json").write_text(
            json.dumps(entry.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
