"""ticket_agent/test_ticket_agent.py —— 工单 Agent 测试脚本"""
import asyncio
import importlib
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from examples.ticket_agent.agent import create_ticket_agent, load_workflows  # noqa: E402
from examples.ticket_agent.ticket_tools import (  # noqa: E402
    ClassifyTicketTool,
    GenerateReplyTool,
    LogTicketTool,
    SearchKnowledgeBaseTool,
    SendAlertTool,
)


class TestTicketTools:
    """测试工单工具"""

    @pytest.mark.asyncio
    async def test_classify_urgent(self):
        tool = ClassifyTicketTool()
        result = await tool.call({"title": "系统崩溃", "content": "服务器宕机了，紧急处理"})
        assert result.success
        assert result.data["category"] == "urgent"

    @pytest.mark.asyncio
    async def test_classify_bug(self):
        tool = ClassifyTicketTool()
        result = await tool.call({"title": "登录报错", "content": "点击登录按钮后显示 500 错误"})
        assert result.success
        assert result.data["category"] == "bug"

    @pytest.mark.asyncio
    async def test_classify_feature(self):
        tool = ClassifyTicketTool()
        result = await tool.call({"title": "希望增加导出功能", "content": "建议添加批量导出"})
        assert result.success
        assert result.data["category"] == "feature_request"

    @pytest.mark.asyncio
    async def test_search_kb(self):
        tool = SearchKnowledgeBaseTool()
        result = await tool.call({"query": "登录问题", "category": "bug"})
        assert result.success
        assert len(result.data["results"]) > 0

    @pytest.mark.asyncio
    async def test_generate_reply(self):
        tool = GenerateReplyTool()
        result = await tool.call({"category": "urgent", "customer_name": "测试用户"})
        assert result.success
        assert "紧急" in result.data["reply"]

    @pytest.mark.asyncio
    async def test_log_ticket(self, tmp_path):
        tool = LogTicketTool(log_dir=str(tmp_path))
        result = await tool.call({
            "ticket_id": "TEST-001",
            "category": "bug",
            "reply": "测试回复",
            "references": ["KB-001"],
        })
        assert result.success
        assert result.data["logged"]

    @pytest.mark.asyncio
    async def test_send_alert(self):
        tool = SendAlertTool()
        result = await tool.call({"ticket_id": "TEST-001", "level": "critical", "message": "now"})
        assert result.success
        assert result.data["sent"] is True


class TestWorkflowLoading:
    """测试工作流加载"""

    def test_load_workflows(self):
        workflows = load_workflows()
        assert "ticket_auto_dispatch" in workflows
        wf = workflows["ticket_auto_dispatch"]
        assert wf.name == "ticket_auto_dispatch"
        assert len(wf.steps) >= 4


class TestAgentCreation:
    """测试 Agent 创建"""

    def test_create_agent(self):
        agent = create_ticket_agent()
        assert agent is not None
        assert agent.tools is not None
        assert len(agent.tools.get_all()) >= 5
        assert agent.tools.get("send_alert") is not None

    def test_config_env_key_wins_over_example_placeholder_api_key(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "sk-env-real")
        module = importlib.reload(importlib.import_module("examples.ticket_agent.config"))
        assert module.CONFIG["llm_api_key"] == "sk-env-real"


async def run_manual_test():
    """手动运行测试（不依赖 pytest）"""
    print("=== 工单工具手动测试 ===\n")

    # Test classify
    tool = ClassifyTicketTool()
    result = await tool.call({"title": "紧急: 服务器宕机", "content": "线上系统全面崩溃"})
    print(f"1. 分类测试: category={result.data['category']} -> {'PASS' if result.data['category'] == 'urgent' else 'FAIL'}")

    # Test search KB
    kb = SearchKnowledgeBaseTool()
    result = await kb.call({"query": "登录", "category": "bug"})
    print(f"2. 知识库搜索: found={len(result.data['results'])} -> {'PASS' if len(result.data['results']) > 0 else 'FAIL'}")

    # Test generate reply
    reply = GenerateReplyTool()
    result = await reply.call({"category": "urgent", "customer_name": "客户A"})
    print(f"3. 回复生成: length={len(result.data['reply'])} -> {'PASS' if len(result.data['reply']) > 0 else 'FAIL'}")

    # Test workflow loading
    workflows = load_workflows()
    print(f"4. 工作流加载: workflows={list(workflows.keys())} -> {'PASS' if 'ticket_auto_dispatch' in workflows else 'FAIL'}")

    # Test agent creation
    agent = create_ticket_agent()
    print(f"5. Agent 创建: tools={agent.tools.list_names()} -> {'PASS' if len(agent.tools.list_names()) >= 4 else 'FAIL'}")

    print("\n=== 所有手动测试完成 ===")


if __name__ == "__main__":
    asyncio.run(run_manual_test())
