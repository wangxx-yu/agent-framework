
## 文件职责：Glob 工具：基于文件系统模式匹配的文件搜索
from pathlib import Path
from tools.base import BaseTool, ToolResult


class GlobTool(BaseTool):
    name = "glob"
    description = "按 glob 模式查找文件（如 **/*.py）"
    is_read_only = True

    def __init__(self, root_dir: str = "."):
        self.root_dir = Path(root_dir).resolve()

    async def call(self, args: dict) -> ToolResult:
        pattern = args["pattern"]
        matches = sorted(self.root_dir.glob(pattern))
        ignored = {".git", "node_modules", "__pycache__", ".venv", "dist", "build"}
        filtered = [
            str(m.relative_to(self.root_dir))
            for m in matches
            if not any(p in ignored for p in m.parts)
        ]
        return ToolResult(success=True, data={"pattern": pattern, "matches": filtered[:200]})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {"pattern": {"type": "string", "description": "glob 模式，如 **/*.py"}},
            "required": ["pattern"],
        }
