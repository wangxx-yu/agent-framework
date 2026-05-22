"""示例 Skill: report_summary —— 报告生成 Skill
依赖: db_query (获取原始数据)
输出: report_html (str), summary_text (str), metrics (dict)
"""

## 文件职责：示例技能：报告摘要生成任务模板
from memory.learning_loop import Skill

report_summary_skill = Skill(
    name="report_summary",
    description="基于数据生成分析报告摘要，支持 HTML 和纯文本格式。依赖 db_query 获取原始数据。",
    trigger_patterns=["报告", "报告摘要", "summary", "汇总", "报表", "分析报告"],
    steps=[
        "获取原始数据（依赖 db_query）",
        "计算关键指标（平均值、趋势、异常点）",
        "生成 HTML 报告",
        "提取纯文本摘要",
    ],
    requires=["db_query"],
    output_schema={
        "report_html": {"type": "string", "description": "HTML 格式的完整报告"},
        "summary_text": {"type": "string", "description": "纯文本摘要"},
        "metrics": {"type": "object", "description": "关键指标字典"},
    },
    success_count=0,
    last_used=0.0,
)
