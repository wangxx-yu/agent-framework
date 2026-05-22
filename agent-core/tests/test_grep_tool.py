from __future__ import annotations

import pytest

from tools.grep import GrepTool


@pytest.mark.asyncio
async def test_grep_tool_falls_back_to_python_when_rg_is_missing(monkeypatch, tmp_path):
    source = tmp_path / "sample.py"
    source.write_text("def sync():\n    pass\n\nasync def run():\n    return 1\n", encoding="utf-8")

    async def missing_rg(*args, **kwargs):
        raise FileNotFoundError("rg")

    monkeypatch.setattr("tools.grep.asyncio.create_subprocess_exec", missing_rg)

    result = await GrepTool().call({"pattern": "async def", "path": str(tmp_path)})

    assert result.success is True
    assert "sample.py" in result.data["matches"]
    assert "async def run" in result.data["matches"]


@pytest.mark.asyncio
async def test_grep_tool_python_fallback_reports_invalid_regex(monkeypatch, tmp_path):
    (tmp_path / "sample.py").write_text("async def run():\n    pass\n", encoding="utf-8")

    async def missing_rg(*args, **kwargs):
        raise FileNotFoundError("rg")

    monkeypatch.setattr("tools.grep.asyncio.create_subprocess_exec", missing_rg)

    result = await GrepTool().call({"pattern": "[", "path": str(tmp_path)})

    assert result.success is False
    assert "无效正则表达式" in result.error
