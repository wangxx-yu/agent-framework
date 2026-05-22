"""持久化存储抽象接口 —— MessageStore, MemoryStore, SkillStore"""

## 文件职责：存储抽象接口：MemoryStore 和 SessionStore 的异步协议定义
from __future__ import annotations

from abc import ABC, abstractmethod


class MessageStore(ABC):
    """消息持久化存储抽象"""

    @abstractmethod
    async def save(self, session_id: str, messages: list[dict]) -> str:
        ...

    @abstractmethod
    async def load(self, session_id: str) -> list[dict]:
        ...

    @abstractmethod
    async def delete(self, session_id: str):
        ...

    @abstractmethod
    async def list_sessions(self, limit: int = 50) -> list[str]:
        ...


class MemoryStore(ABC):
    """长期记忆持久化存储抽象"""

    @abstractmethod
    async def save(self, key: str, content: str, category: str = "decision", metadata: dict | None = None):
        ...

    @abstractmethod
    async def load(self, key: str) -> dict | None:
        ...

    @abstractmethod
    async def load_by_category(self, category: str) -> list[dict]:
        ...

    @abstractmethod
    async def load_all(self) -> list[dict]:
        ...

    @abstractmethod
    async def delete(self, key: str):
        ...

    @abstractmethod
    async def search(self, query: str, limit: int = 10) -> list[dict]:
        ...


class SkillStore(ABC):
    """Skill 持久化存储抽象"""

    @abstractmethod
    async def save(self, skill_data: dict):
        ...

    @abstractmethod
    async def load(self, name: str) -> dict | None:
        ...

    @abstractmethod
    async def load_all(self) -> list[dict]:
        ...

    @abstractmethod
    async def delete(self, name: str):
        ...
