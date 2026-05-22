from __future__ import annotations

## 文件职责：Bash 工具：命令行执行，支持沙箱隔离和超时控制

import asyncio
import shlex
from contextlib import suppress

from permissions.engine import PermissionEngine
from safety.sandbox import Sandbox
from tools.base import BaseTool, ToolResult


class BashTool(BaseTool):
    name = "bash"
    description = "执行 shell 命令并返回 stdout/stderr。安全模式下使用 shlex.split 解析参数。"
    is_read_only = False
    requires_approval = True

    def __init__(self, cwd: str = ".", *, sandbox: Sandbox | None = None):
        self.cwd = cwd
        self._sandbox = sandbox

    async def call(self, args: dict) -> ToolResult:
        command = args["command"]
        timeout = args.get("timeout", 120)
        allowed, message = PermissionEngine.validate_bash_command(command)
        if not allowed:
            return ToolResult(
                success=False,
                data={"exit_code": None, "stdout": "", "stderr": ""},
                error=message,
            )

        if self._sandbox is not None:
            return await self._execute_sandboxed(command, timeout)

        return await self._execute_direct(command, timeout)

    async def _execute_sandboxed(self, command: str, _timeout: int) -> ToolResult:
        try:
            result = await self._sandbox.execute(command, cwd=self.cwd)
            exit_code = result["exit_code"]
            data = {
                "exit_code": exit_code,
                "stdout": result["stdout"][:10000],
                "stderr": result["stderr"][:10000],
                "isolation": result.get("isolation", "unknown"),
            }
            # exit_code -1 indicates sandbox internal error (timeout, docker not found, etc.)
            if exit_code == -1:
                return ToolResult(
                    success=False,
                    data=data,
                    error=result.get("stderr", "") or "Sandbox execution failed",
                )
            return ToolResult(
                success=exit_code == 0,
                data=data,
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    async def _execute_direct(self, command: str, timeout: int) -> ToolResult:
        proc = None
        try:
            proc = await self._create_process(command)
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout,
            )
            return ToolResult(
                success=proc.returncode == 0,
                data={
                    "exit_code": proc.returncode,
                    "stdout": stdout.decode("utf-8", errors="replace")[:10000],
                    "stderr": stderr.decode("utf-8", errors="replace")[:10000],
                },
            )
        except asyncio.TimeoutError:
            await self._terminate_process(proc)
            return ToolResult(success=False, data=None, error=f"命令超时 ({timeout}s)")
        except Exception as e:
            await self._terminate_process(proc)
            return ToolResult(success=False, data=None, error=str(e))

    async def _terminate_process(self, proc) -> None:
        if proc is None or proc.returncode is not None:
            return
        with suppress(ProcessLookupError):
            proc.kill()
        with suppress(Exception):
            await proc.wait()

    async def _create_process(self, command: str):
        shell_operators = {'|', '>', '<', '&', ';', '$', '`'}
        use_shell = any(op in command for op in shell_operators)
        if use_shell:
            return await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.cwd,
            )
        try:
            cmd_parts = shlex.split(command)
            return await asyncio.create_subprocess_exec(
                *cmd_parts,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.cwd,
            )
        except FileNotFoundError:
            # Fall back to shell for built-in commands (e.g. echo, dir, cd on Windows)
            return await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.cwd,
            )

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "要执行的 shell 命令"},
                "timeout": {"type": "integer", "description": "超时秒数", "default": 120},
            },
            "required": ["command"],
        }
