
## 文件职责：文件读取工具：带路径穿越防护和安全边界检查
from pathlib import Path
from tools.base import BaseTool, ToolResult


class FileReadTool(BaseTool):
    name = "file_read"
    description = "读取文件内容。支持指定 offset 和 limit 分页读取。"
    is_read_only = True
    output_schema = {
        "path": {"type": "string"},
        "total_lines": {"type": "integer"},
        "displayed": {"type": "string"},
    }

    def __init__(self, root_dir: str = "."):
        self.root_dir = Path(root_dir).resolve()

    async def call(self, args: dict) -> ToolResult:
        file_path = (self.root_dir / args["file_path"]).resolve()
        if not str(file_path).startswith(str(self.root_dir)):
            return ToolResult(success=False, data=None, error="文件路径超出允许范围")
        if not file_path.exists():
            return ToolResult(success=False, data=None, error=f"文件不存在: {file_path}")
        try:
            content = file_path.read_text(encoding="utf-8")
            lines = content.split("\n")
            offset = args.get("offset", 1) - 1
            limit = args.get("limit", len(lines))
            page = lines[offset : offset + limit]
            result = [f"{i:6}|{line}" for i, line in enumerate(page, start=offset + 1)]
            return ToolResult(
                success=True,
                data={
                    "path": str(file_path),
                    "total_lines": len(lines),
                    "displayed": "\n".join(result),
                },
            )
        except UnicodeDecodeError:
            return ToolResult(success=False, data=None, error="无法以 UTF-8 解码该文件")

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "相对于工作目录的文件路径"},
                "offset": {"type": "integer", "description": "起始行号（1-indexed）", "default": 1},
                "limit": {"type": "integer", "description": "读取行数"},
            },
            "required": ["file_path"],
        }
