"""示例 Skill: db_query —— 数据库查询 Skill
依赖: 无
输出: query_results (list[dict])
"""

## 文件职责：示例技能：数据库查询任务模板
from memory.learning_loop import Skill

db_query_skill = Skill(
    name="db_query",
    description="执行数据库查询，获取结构化数据结果",
    trigger_patterns=["查询", "数据库", "query", "select", "查一下", "查数据"],
    steps=[
        "连接数据库",
        "执行 SQL 查询",
        "格式化查询结果为 list[dict]",
        "关闭连接",
    ],
    requires=[],
    output_schema={
        "query_results": {"type": "array", "items": {"type": "object"}, "description": "查询结果集"},
        "row_count": {"type": "integer", "description": "结果行数"},
    },
    success_count=0,
    last_used=0.0,
)
