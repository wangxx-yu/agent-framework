
## 文件职责：交互式审批策略：通过控制台 I/O 向用户请求工具使用许可
from permissions.strategies.base import PermissionStrategy


class InteractiveStrategy(PermissionStrategy):
    def __init__(self, prompt_fn: callable = None):
        self._prompt = prompt_fn or input

    async def resolve_ask(self, tool_name: str, args: dict) -> bool:
        answer = self._prompt(f"\n[权限] 允许执行 {tool_name}? [y/N] ")
        return answer.lower() == "y"
