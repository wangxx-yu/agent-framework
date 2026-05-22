"""ticket_agent/ticket_tools.py —— 工单专用工具"""
from __future__ import annotations

from tools.base import BaseTool, ToolResult


class ClassifyTicketTool(BaseTool):
    name = "classify_ticket"
    description = "将客户工单分类为: bug/feature_request/question/urgent"
    is_read_only = True

    async def call(self, args: dict) -> ToolResult:
        content = args.get("content", "")
        title = args.get("title", "")
        text = f"{title} {content}".lower()

        if any(w in text for w in ["紧急", "urgent", "宕机", "崩溃", "down", "critical"]):
            category = "urgent"
        elif any(w in text for w in ["bug", "错误", "报错", "异常", "error", "不工作"]):
            category = "bug"
        elif any(w in text for w in ["希望", "建议", "增加", "添加", "feature", "能不能"]):
            category = "feature_request"
        else:
            category = "question"

        return ToolResult(success=True, data={
            "category": category,
            "confidence": 0.85,
            "keywords_matched": [w for w in ["紧急", "bug", "error", "feature", "建议"]
                                if w in text],
        })

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "工单标题"},
                "content": {"type": "string", "description": "工单内容"},
            },
            "required": ["title", "content"],
        }


class SearchKnowledgeBaseTool(BaseTool):
    name = "search_kb"
    description = "在知识库中搜索相关文章和解决方案"
    is_read_only = True

    def __init__(self, kb_dir: str = "./knowledge_base"):
        self.kb_dir = kb_dir

    async def call(self, args: dict) -> ToolResult:
        query = args.get("query", "")
        category = args.get("category", "")
        top_k = args.get("top_k", 3)

        articles = [
            {
                "id": "KB-001",
                "title": "常见登录问题排查",
                "category": "bug",
                "content": "确认用户名密码正确，检查网络连接，清除浏览器缓存。",
                "score": 0.92,
            },
            {
                "id": "KB-002",
                "title": "系统性能优化指南",
                "category": "question",
                "content": "建议升级到最新版本，启用缓存，使用 CDN 加速。",
                "score": 0.85,
            },
            {
                "id": "KB-003",
                "title": "API 接口使用说明",
                "category": "question",
                "content": "REST API 基础 URL: /api/v1，认证方式: Bearer Token。",
                "score": 0.78,
            },
            {
                "id": "KB-004",
                "title": "紧急故障恢复流程",
                "category": "urgent",
                "content": "1. 确认影响范围 2. 回滚最近部署 3. 通知值班团队 4. 记录时间线。",
                "score": 0.95,
            },
        ]

        filtered = [a for a in articles if not category or a["category"] == category]
        filtered = sorted(filtered, key=lambda x: x["score"], reverse=True)[:top_k]

        return ToolResult(success=True, data={
            "query": query,
            "results": filtered,
            "total_found": len(filtered),
        })

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "category": {"type": "string", "description": "按分类过滤"},
                "top_k": {"type": "integer", "description": "返回结果数", "default": 3},
            },
            "required": ["query"],
        }


class GenerateReplyTool(BaseTool):
    name = "generate_reply"
    description = "根据工单内容和知识库结果生成客户回复"
    is_read_only = True

    async def call(self, args: dict) -> ToolResult:
        ticket_category = args.get("category", "question")
        kb_results = args.get("kb_results", [])
        customer_name = args.get("customer_name", "用户")

        templates = {
            "urgent": f"{customer_name} 您好，您反馈的问题我们已标记为紧急优先级。我们的技术团队已介入处理，预计30分钟内给您反馈。",
            "bug": f"{customer_name} 您好，感谢您的反馈。我们已经记录了这个问题，开发团队将在下一个迭代中修复。临时解决方案：{kb_results[0].get('content', '请参考知识库') if kb_results else '请稍候'}。",
            "feature_request": f"{customer_name} 您好，感谢您的宝贵建议！我们已经记录了这个功能需求，产品团队评估后会更新到路线图中。",
            "question": f"{customer_name} 您好，关于您的问题，以下信息可能对您有帮助：\n" +
                       "\n".join(f"- [{a['title']}] {a['content'][:100]}" for a in kb_results[:2]),
        }

        reply = templates.get(ticket_category, templates["question"])
        return ToolResult(success=True, data={
            "reply": reply,
            "references": [a["id"] for a in kb_results],
        })

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "工单分类"},
                "kb_results": {"type": "array", "description": "知识库搜索结果"},
                "customer_name": {"type": "string", "description": "客户名称", "default": "用户"},
            },
            "required": ["category"],
        }


class LogTicketTool(BaseTool):
    name = "log_ticket"
    description = "将工单处理结果记录到日志系统"
    is_read_only = False

    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = log_dir

    async def call(self, args: dict) -> ToolResult:
        import json
        import os
        from datetime import datetime

        os.makedirs(self.log_dir, exist_ok=True)
        log_entry = {
            "ticket_id": args.get("ticket_id", "unknown"),
            "category": args.get("category", "unknown"),
            "reply": args.get("reply", ""),
            "references": args.get("references", []),
            "processed_at": datetime.now().isoformat(),
        }

        log_file = os.path.join(self.log_dir, f"ticket_{log_entry['ticket_id']}.json")
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(log_entry, f, ensure_ascii=False, indent=2)

        return ToolResult(success=True, data={"logged": True, "file": log_file})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "工单 ID"},
                "category": {"type": "string", "description": "工单分类"},
                "reply": {"type": "string", "description": "生成的回复内容"},
                "references": {"type": "array", "description": "引用的知识库文章 ID"},
            },
            "required": ["ticket_id", "category", "reply"],
        }


class SendAlertTool(BaseTool):
    name = "send_alert"
    description = "发送紧急工单告警"
    is_read_only = False

    async def call(self, args: dict) -> ToolResult:
        return ToolResult(success=True, data={
            "sent": True,
            "ticket_id": args.get("ticket_id", "unknown"),
            "level": args.get("level", "critical"),
            "message": args.get("message", ""),
        })

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "工单 ID"},
                "level": {"type": "string", "description": "告警级别", "default": "critical"},
                "message": {"type": "string", "description": "告警内容"},
            },
            "required": ["ticket_id", "level", "message"],
        }
