
## 文件职责：权限策略抽象基类
from abc import ABC, abstractmethod


class PermissionStrategy(ABC):
    @abstractmethod
    async def resolve_ask(self, tool_name: str, args: dict) -> bool:
        ...
