"""Tests for BashTool + Sandbox integration."""
from __future__ import annotations

import pytest

from safety.sandbox import IsolationLevel, Sandbox, SandboxConfig
from tools.bash import BashTool


@pytest.mark.asyncio
async def test_bash_tool_without_sandbox_works_as_before():
    """Default behavior unchanged: no sandbox means direct execution."""
    tool = BashTool()
    result = await tool.call({"command": "echo hello"})
    assert result.success is True
    assert result.data["exit_code"] == 0
    assert "hello" in result.data["stdout"]
    assert "isolation" not in result.data


@pytest.mark.asyncio
async def test_bash_tool_rejects_dangerous_command_without_sandbox():
    """Direct BashTool calls still enforce dangerous command validation."""
    tool = BashTool()
    result = await tool.call({"command": "echo before && rm -rf /"})
    assert result.success is False
    assert "危险" in result.error or "danger" in result.error.lower()


@pytest.mark.asyncio
async def test_bash_tool_rejects_dangerous_command_with_sandbox():
    """Sandbox mode should not be the only safety boundary for dangerous commands."""
    sandbox = Sandbox(SandboxConfig(isolation=IsolationLevel.PROCESS, timeout=30))
    tool = BashTool(sandbox=sandbox)
    result = await tool.call({"command": "sudo reboot"})
    assert result.success is False
    assert "危险" in result.error or "danger" in result.error.lower()


@pytest.mark.asyncio
async def test_bash_tool_with_sandbox_process_isolation():
    """When sandbox is provided, execution is delegated through it."""
    sandbox = Sandbox(
        SandboxConfig(isolation=IsolationLevel.PROCESS, timeout=30)
    )
    tool = BashTool(sandbox=sandbox)
    result = await tool.call({"command": "echo hello_from_sandbox"})
    assert result.success is True
    assert result.data["exit_code"] == 0
    assert "hello_from_sandbox" in result.data["stdout"]


@pytest.mark.asyncio
async def test_bash_tool_with_sandbox_returns_isolation_field():
    """Sandboxed execution includes the isolation level in result data."""
    sandbox = Sandbox(
        SandboxConfig(isolation=IsolationLevel.PROCESS, timeout=30)
    )
    tool = BashTool(sandbox=sandbox)
    result = await tool.call({"command": "echo test"})
    assert result.success is True
    assert result.data["isolation"] == "process"


@pytest.mark.asyncio
async def test_bash_tool_with_sandbox_handles_command_failure():
    """A failing command under sandbox still returns a ToolResult, not an exception."""
    sandbox = Sandbox(
        SandboxConfig(isolation=IsolationLevel.PROCESS, timeout=30)
    )
    tool = BashTool(sandbox=sandbox)
    result = await tool.call({"command": "exit 42"})
    assert result.success is False
    assert result.data is not None
    assert result.data["exit_code"] == 42
    assert result.data["isolation"] == "process"


@pytest.mark.asyncio
async def test_bash_tool_with_sandbox_respects_timeout():
    """Sandbox with a short timeout returns an error result for slow commands."""
    sandbox = Sandbox(
        SandboxConfig(isolation=IsolationLevel.PROCESS, timeout=1)
    )
    tool = BashTool(sandbox=sandbox)
    # Cross-platform sleep that outlasts the sandbox timeout.
    result = await tool.call({"command": "python -c \"import time; time.sleep(10)\""})
    assert result.success is False
    assert result.error is not None


@pytest.mark.asyncio
async def test_bash_tool_with_sandbox_output_truncated():
    """Sandbox output respects the max_output_bytes limit, then BashTool caps at 10000."""
    sandbox = Sandbox(
        SandboxConfig(
            isolation=IsolationLevel.PROCESS,
            timeout=30,
            max_output_bytes=200,
        )
    )
    tool = BashTool(sandbox=sandbox)
    # Generate more than 200 bytes of output.
    result = await tool.call({"command": "python -c \"print('x' * 5000)\""})
    assert result.success is True
    # Sandbox caps at 200, BashTool further caps at 10000 — the tighter wins.
    assert len(result.data["stdout"]) <= 200 + 2  # +2 for possible line ending


@pytest.mark.asyncio
async def test_bash_tool_sandbox_default_config_is_process_isolation():
    """Sandbox() with no config defaults to PROCESS isolation."""
    sandbox = Sandbox()  # uses default SandboxConfig
    tool = BashTool(sandbox=sandbox)
    result = await tool.call({"command": "echo default_isolation"})
    assert result.success is True
    assert result.data["isolation"] == "process"
