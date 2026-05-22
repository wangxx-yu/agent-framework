
## 文件职责：文件编辑工具：基于精确字符串替换的文件修改
from pathlib import Path
from tools.base import BaseTool, ToolResult


class FileEditTool(BaseTool):
    name = "file_edit"
    description = "通过精确匹配 old_string 并替换为 new_string 来编辑文件"
    is_read_only = False

    def __init__(self, root_dir: str = "."):
        self.root_dir = Path(root_dir).resolve()

    async def call(self, args: dict) -> ToolResult:
        file_path = (self.root_dir / args["file_path"]).resolve()
        if not str(file_path).startswith(str(self.root_dir)):
            return ToolResult(success=False, data=None, error="文件路径超出允许范围")
        if not file_path.exists():
            return ToolResult(success=False, data=None, error=f"文件不存在: {file_path}")

        content = file_path.read_text(encoding="utf-8")
        old_string = args["old_string"]
        new_string = args.get("new_string", "")

        if old_string not in content:
            return ToolResult(
                success=False,
                data=None,
                error="old_string 在文件中不存在。请用 file_read 确认当前文件内容。",
            )
        if content.count(old_string) > 1:
            return ToolResult(
                success=False,
                data=None,
                error=f"old_string 匹配到 {content.count(old_string)} 处。请提供更多上下文使其唯一。",
            )

        updated = content.replace(old_string, new_string, 1)
        file_path.write_text(updated, encoding="utf-8")
        return ToolResult(success=True, data={"path": str(file_path), "replaced": True})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "要编辑的文件路径"},
                "old_string": {"type": "string", "description": "要替换的精确文本"},
                "new_string": {"type": "string", "description": "替换后的文本", "default": ""},
            },
            "required": ["file_path", "old_string", "new_string"],
        }
