
## 文件职责：Grep 工具：基于正则表达式的文件内容搜索
import asyncio
import os
import re
from pathlib import Path

from tools.base import BaseTool, ToolResult


class GrepTool(BaseTool):
    name = "grep"
    description = "搜索文件内容，优先使用 ripgrep，未安装 rg 时自动回退到 Python 搜索"
    is_read_only = True
    _MAX_OUTPUT = 20000
    _SKIP_DIRS = {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "node_modules",
    }

    async def call(self, args: dict) -> ToolResult:
        pattern = args["pattern"]
        path = args.get("path", ".")
        cmd = ["rg", "--line-number", "--no-heading", "--color=never"]
        if args.get("-i"):
            cmd.append("-i")
        if before := args.get("-B"):
            cmd.extend(["-B", str(before)])
        if after := args.get("-A"):
            cmd.extend(["-A", str(after)])
        cmd.extend([pattern, path])
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await proc.communicate()
            output = stdout.decode("utf-8", errors="replace")[: self._MAX_OUTPUT]
            return ToolResult(
                success=proc.returncode in (0, 1),
                data={"matches": output if output else "（无匹配）"},
            )
        except FileNotFoundError:
            return self._search_with_python(pattern, path, args)

    def _search_with_python(self, pattern: str, path: str, args: dict) -> ToolResult:
        flags = re.IGNORECASE if args.get("-i") else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            return ToolResult(success=False, data=None, error=f"无效正则表达式: {exc}")

        before = max(int(args.get("-B") or 0), 0)
        after = max(int(args.get("-A") or 0), 0)
        root = Path(path)
        if not root.exists():
            return ToolResult(success=False, data=None, error=f"搜索路径不存在: {path}")

        matches: list[str] = []
        truncated = False
        for file_path in self._iter_files(root):
            try:
                lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue

            for idx, line in enumerate(lines):
                if not regex.search(line):
                    continue
                start = max(0, idx - before)
                end = min(len(lines), idx + after + 1)
                for line_index in range(start, end):
                    separator = ":" if line_index == idx else "-"
                    matches.append(f"{file_path}{separator}{line_index + 1}{separator}{lines[line_index]}")
                current_size = sum(len(item) + 1 for item in matches)
                if current_size >= self._MAX_OUTPUT:
                    truncated = True
                    break
            if truncated:
                break

        if not matches:
            return ToolResult(success=True, data={"matches": "（无匹配）"})

        output = "\n".join(matches)
        if truncated:
            output = output[: self._MAX_OUTPUT] + "\n...（结果已截断）"
        return ToolResult(success=True, data={"matches": output})

    def _iter_files(self, root: Path):
        if root.is_file():
            yield root
            return
        for current_root, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                dirname
                for dirname in dirnames
                if dirname not in self._SKIP_DIRS and not dirname.startswith(".pytest_tmp")
            ]
            for filename in filenames:
                yield Path(current_root) / filename

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "正则表达式搜索模式"},
                "path": {"type": "string", "description": "搜索路径", "default": "."},
                "-i": {"type": "boolean", "description": "忽略大小写"},
                "-B": {"type": "integer", "description": "显示匹配行之前的行数"},
                "-A": {"type": "integer", "description": "显示匹配行之后的行数"},
            },
            "required": ["pattern"],
        }
