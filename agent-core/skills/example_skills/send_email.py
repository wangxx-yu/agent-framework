"""示例 Skill: send_email —— 邮件发送 Skill
依赖: db_query (查询收件人), report_summary (生成报告内容)
输出: email_sent (bool), message_id (str)
"""

## 文件职责：示例技能：邮件发送任务模板
from memory.learning_loop import Skill

send_email_skill = Skill(
    name="send_email",
    description="发送邮件通知，支持 HTML 格式和附件。依赖 db_query 获取收件人列表。",
    trigger_patterns=["发送邮件", "邮件", "email", "通知", "发邮件"],
    steps=[
        "获取收件人列表（依赖 db_query）",
        "构建邮件内容（依赖 report_summary）",
        "通过 SMTP 发送邮件",
        "记录发送日志",
    ],
    requires=["db_query", "report_summary"],
    output_schema={
        "email_sent": {"type": "boolean", "description": "是否发送成功"},
        "message_id": {"type": "string", "description": "邮件消息 ID"},
    },
    success_count=0,
    last_used=0.0,
)
