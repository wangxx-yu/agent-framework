"""基于 SQLite 的持久化存储实现 —— 生产环境可用（非阻塞异步）"""

## 文件职责：SQLite 存储实现：基于 aiosqlite 的会话与记忆持久化
from __future__ import annotations

import asyncio
import json
from functools import partial
from pathlib import Path

from storage.interface import MemoryStore, MessageStore, SkillStore


class _AsyncSQLiteMixin:
    """将同步 sqlite3 操作卸载到线程池，避免阻塞事件循环"""

    @staticmethod
    async def _run_sync(func, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(func, *args, **kwargs))


class SqliteMessageStore(MessageStore, _AsyncSQLiteMixin):
    def __init__(self, db_path: str | Path = "agent_messages.db"):
        self.db_path = str(db_path)
        self._init_sync()

    def _init_sync(self):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    session_id TEXT NOT NULL,
                    message_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT,
                    tool_calls TEXT,
                    tool_call_id TEXT,
                    created_at REAL DEFAULT (julianday('now')),
                    PRIMARY KEY (session_id, message_index)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id)")

    async def save(self, session_id: str, messages: list[dict]) -> str:
        return await self._run_sync(self._save_sync, session_id, messages)

    def _save_sync(self, session_id: str, messages: list[dict]) -> str:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            for i, msg in enumerate(messages):
                conn.execute(
                    "INSERT INTO messages (session_id, message_index, role, content, tool_calls, tool_call_id) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        session_id, i,
                        msg.get("role", ""),
                        msg.get("content"),
                        json.dumps(msg.get("tool_calls")) if msg.get("tool_calls") else None,
                        msg.get("tool_call_id"),
                    ),
                )
        return session_id

    async def load(self, session_id: str) -> list[dict]:
        return await self._run_sync(self._load_sync, session_id)

    def _load_sync(self, session_id: str) -> list[dict]:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT role, content, tool_calls, tool_call_id FROM messages "
                "WHERE session_id = ? ORDER BY message_index",
                (session_id,),
            ).fetchall()
        messages = []
        for row in rows:
            msg = {"role": row[0], "content": row[1]}
            if row[2]:
                msg["tool_calls"] = json.loads(row[2])
            if row[3]:
                msg["tool_call_id"] = row[3]
            messages.append(msg)
        return messages

    async def delete(self, session_id: str):
        return await self._run_sync(self._delete_sync, session_id)

    def _delete_sync(self, session_id: str):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    async def list_sessions(self, limit: int = 50) -> list[str]:
        return await self._run_sync(self._list_sessions_sync, limit)

    def _list_sessions_sync(self, limit: int) -> list[str]:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT session_id FROM messages "
                "GROUP BY session_id "
                "ORDER BY MAX(created_at) DESC, MAX(rowid) DESC, session_id DESC "
                "LIMIT ?",
                (limit,),
            ).fetchall()
        return [r[0] for r in rows]


class SqliteMemoryStore(MemoryStore, _AsyncSQLiteMixin):
    def __init__(self, db_path: str | Path = "agent_memory.db"):
        self.db_path = str(db_path)
        self._init_sync()

    def _init_sync(self):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'decision',
                    metadata TEXT DEFAULT '{}',
                    created_at REAL DEFAULT (julianday('now')),
                    updated_at REAL DEFAULT (julianday('now'))
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_category ON memories(category)")

    async def save(self, key: str, content: str, category: str = "decision", metadata: dict | None = None):
        return await self._run_sync(self._save_sync, key, content, category, metadata)

    def _save_sync(self, key: str, content: str, category: str, metadata: dict | None):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO memories (key, content, category, metadata, updated_at) "
                "VALUES (?, ?, ?, ?, julianday('now'))",
                (key, content, category, json.dumps(metadata or {})),
            )

    async def load(self, key: str) -> dict | None:
        return await self._run_sync(self._load_sync, key)

    def _load_sync(self, key: str) -> dict | None:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT key, content, category, metadata FROM memories WHERE key = ?", (key,)
            ).fetchone()
        if row:
            return {"key": row[0], "content": row[1], "category": row[2], "metadata": json.loads(row[3])}
        return None

    async def load_by_category(self, category: str) -> list[dict]:
        return await self._run_sync(self._load_by_category_sync, category)

    def _load_by_category_sync(self, category: str) -> list[dict]:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT key, content, category, metadata FROM memories WHERE category = ?", (category,)
            ).fetchall()
        return [
            {"key": r[0], "content": r[1], "category": r[2], "metadata": json.loads(r[3])}
            for r in rows
        ]

    async def load_all(self) -> list[dict]:
        return await self._run_sync(self._load_all_sync)

    def _load_all_sync(self) -> list[dict]:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT key, content, category, metadata FROM memories ORDER BY updated_at ASC"
            ).fetchall()
        return [
            {"key": r[0], "content": r[1], "category": r[2], "metadata": json.loads(r[3])}
            for r in rows
        ]

    async def delete(self, key: str):
        return await self._run_sync(self._delete_sync, key)

    def _delete_sync(self, key: str):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM memories WHERE key = ?", (key,))

    async def search(self, query: str, limit: int = 10) -> list[dict]:
        return await self._run_sync(self._search_sync, query, limit)

    def _search_sync(self, query: str, limit: int) -> list[dict]:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT key, content, category, metadata FROM memories "
                "WHERE content LIKE ? OR key LIKE ? LIMIT ?",
                (f"%{query}%", f"%{query}%", limit),
            ).fetchall()
        return [
            {"key": r[0], "content": r[1], "category": r[2], "metadata": json.loads(r[3])}
            for r in rows
        ]


class SqliteSkillStore(SkillStore, _AsyncSQLiteMixin):
    def __init__(self, db_path: str | Path = "agent_skills.db"):
        self.db_path = str(db_path)
        self._init_sync()

    def _init_sync(self):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS skills (
                    name TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    created_at REAL DEFAULT (julianday('now')),
                    updated_at REAL DEFAULT (julianday('now'))
                )
            """)

    async def save(self, skill_data: dict):
        return await self._run_sync(self._save_sync, skill_data)

    def _save_sync(self, skill_data: dict):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO skills (name, data, updated_at) VALUES (?, ?, julianday('now'))",
                (skill_data["name"], json.dumps(skill_data, ensure_ascii=False)),
            )

    async def load(self, name: str) -> dict | None:
        return await self._run_sync(self._load_sync, name)

    def _load_sync(self, name: str) -> dict | None:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT data FROM skills WHERE name = ?", (name,)).fetchone()
        return json.loads(row[0]) if row else None

    async def load_all(self) -> list[dict]:
        return await self._run_sync(self._load_all_sync)

    def _load_all_sync(self) -> list[dict]:
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT data FROM skills").fetchall()
        return [json.loads(r[0]) for r in rows]

    async def delete(self, name: str):
        return await self._run_sync(self._delete_sync, name)

    def _delete_sync(self, name: str):
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM skills WHERE name = ?", (name,))
