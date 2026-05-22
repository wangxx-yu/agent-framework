
## 文件职责：自动审批策略：预定义规则的白名单/黑名单匹配
from permissions.strategies.base import PermissionStrategy


class AutoApproveStrategy(PermissionStrategy):
    async def resolve_ask(self, tool_name: str, args: dict) -> bool:
        return True


class AutoDenyStrategy(PermissionStrategy):
    async def resolve_ask(self, tool_name: str, args: dict) -> bool:
        return False
