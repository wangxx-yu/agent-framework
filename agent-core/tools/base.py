"""工具抽象基类 —— 所有工具的契约"""

## 文件职责：工具抽象基类：ToolResult 数据模型和 call() 异步接口
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    """工具执行结果。

    Attributes:
        success: 执行是否成功。
        data: 返回数据。约定使用可 JSON 序列化的 dict/list/str/int/float/bool/None。
              json.dumps(..., default=str) 作为兜底序列化。
        error: 失败时的错误信息。
    """
    success: bool
    data: Any
    error: str | None = None


class BaseTool(ABC):
    name: str = ""
    description: str = ""
    is_read_only: bool = True
    requires_approval: bool = False
    output_schema: dict | None = None  # JSON Schema 格式，用于结果校验。None 表示不校验

    @abstractmethod
    async def call(self, args: dict[str, Any]) -> ToolResult:
        ...

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.get_parameters_schema(),
            },
        }

    @abstractmethod
    def get_parameters_schema(self) -> dict:
        ...
