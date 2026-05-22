"""沙箱执行 —— 子进程隔离 + 超时控制 + Docker 隔离"""

## 文件职责：沙箱隔离：PROCESS/DOCKER/NONE 三级命令执行隔离
from __future__ import annotations

import asyncio
import os
import shutil
from contextlib import suppress
from dataclasses import dataclass, field
from enum import Enum


class IsolationLevel(str, Enum):
    PROCESS = "process"    # 子进程隔离（默认，轻量）
    DOCKER = "docker"      # Docker 容器隔离（最安全）
    NONE = "none"          # 无隔离（仅测试用）


@dataclass
class SandboxConfig:
    timeout: int = 120
    max_output_bytes: int = 1_000_000
    isolation: IsolationLevel = IsolationLevel.PROCESS
    allowed_paths: list[str] = field(default_factory=lambda: ["."])
    network_enabled: bool = False
    memory_limit_mb: int = 512
    docker_image: str = "python:3.11-slim"


class Sandbox:
    """沙箱执行器 —— 支持进程级和 Docker 级隔离"""

    def __init__(self, config: SandboxConfig | None = None):
        self.config = config or SandboxConfig()

    async def execute(self, command: str, cwd: str = ".") -> dict:
        if self.config.isolation == IsolationLevel.DOCKER:
            return await self._execute_docker(command, cwd)
        elif self.config.isolation == IsolationLevel.NONE:
            return await self._execute_raw(command, cwd)
        return await self._execute_process(command, cwd)

    async def _execute_process(self, command: str, cwd: str) -> dict:
        """子进程隔离执行"""
        proc = None
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.config.timeout,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": stdout.decode("utf-8", errors="replace")[: self.config.max_output_bytes],
                "stderr": stderr.decode("utf-8", errors="replace")[: self.config.max_output_bytes],
                "isolation": "process",
            }
        except asyncio.TimeoutError:
            await self._terminate_process(proc)
            return {"exit_code": -1, "stdout": "", "stderr": f"命令超时 ({self.config.timeout}s)", "isolation": "process"}
        except Exception as e:
            await self._terminate_process(proc)
            return {"exit_code": -1, "stdout": "", "stderr": str(e), "isolation": "process"}

    async def _execute_docker(self, command: str, cwd: str) -> dict:
        """Docker 容器隔离执行 —— 最强安全级别"""
        if not shutil.which("docker"):
            return {"exit_code": -1, "stdout": "", "stderr": "Docker 未安装，无法使用容器隔离", "isolation": "none"}

        abs_cwd = os.path.abspath(cwd)
        docker_cmd = [
            "docker", "run", "--rm",
            f"--memory={self.config.memory_limit_mb}m",
            "--network", "host" if self.config.network_enabled else "none",
            "-v", f"{abs_cwd}:/workspace",
            "-w", "/workspace",
            self.config.docker_image,
            "sh", "-c", command,
        ]

        # 添加允许的路径挂载
        for path in self.config.allowed_paths:
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path) and abs_path != abs_cwd:
                docker_cmd.insert(-5, "-v")
                docker_cmd.insert(-5, f"{abs_path}:{abs_path}:ro")

        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.config.timeout,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": stdout.decode("utf-8", errors="replace")[: self.config.max_output_bytes],
                "stderr": stderr.decode("utf-8", errors="replace")[: self.config.max_output_bytes],
                "isolation": "docker",
            }
        except asyncio.TimeoutError:
            await self._terminate_process(proc)
            return {"exit_code": -1, "stdout": "", "stderr": f"Docker 命令超时 ({self.config.timeout}s)", "isolation": "docker"}
        except Exception as e:
            await self._terminate_process(proc)
            return {"exit_code": -1, "stdout": "", "stderr": str(e), "isolation": "docker"}

    async def _execute_raw(self, command: str, cwd: str) -> dict:
        """无隔离执行（仅测试用，生产禁用）"""
        return {"exit_code": 0, "stdout": "raw execution not implemented", "stderr": "", "isolation": "none"}

    async def _terminate_process(self, proc) -> None:
        if proc is None or proc.returncode is not None:
            return
        with suppress(ProcessLookupError):
            proc.kill()
        with suppress(Exception):
            await proc.wait()
