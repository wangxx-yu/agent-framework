# Agent Core 业务接入指南

本文档面向需要在新业务中快速接入 Agent 能力的开发者，提供三步接入法、上下文注入、工作流编排的完整示例。

---

## 三步接入法

### Step 1: 定义业务工具

继承 `BaseTool`，实现 `call()` 和 `get_parameters_schema()`：

```python
from tools.base import BaseTool, ToolResult

class MyBusinessTool(BaseTool):
    name = "my_tool"
    description = "执行业务操作"
    is_read_only = True

    async def call(self, args: dict) -> ToolResult:
        # 你的业务逻辑
        return ToolResult(success=True, data={"result": "done"})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "参数1"},
            },
            "required": ["param1"],
        }
```

### Step 2: 编写计划模板（可选）

在 `planning/planner.py` 的 Planner 中编写计划模板或在系统提示词中提供步骤指南。

```python
system_prompt = """
你是业务助手。标准处理流程：
1. 分析用户需求
2. 调用相关工具获取数据
3. 汇总结果并给出建议
"""
```

### Step 3: 预置业务 Skill

使用增强版 Skill 系统，定义业务 Skill 及其依赖关系：

```python
from memory.learning_loop import Skill

my_skill = Skill(
    name="customer_analysis",
    description="分析客户数据并生成洞察",
    trigger_patterns=["客户分析", "分析客户", "customer analysis"],
    steps=["查询客户数据", "计算关键指标", "生成分析报告"],
    requires=["db_query"],            # 前置 Skill
    output_schema={                    # 预期输出格式
        "report": {"type": "string"},
        "metrics": {"type": "object"},
    },
)
```

---

## 业务上下文注入

### 编写 BusinessContextProvider

```python
from context_enricher import BusinessContextProvider

class DBBusinessContextProvider(BusinessContextProvider):
    """从数据库读取业务指标和约束"""

    def __init__(self, db_connection):
        self.db = db_connection

    async def get_context(self) -> dict:
        # 从数据库读取当前业务状态
        metrics = await self.db.query("SELECT * FROM business_metrics WHERE date = TODAY()")
        constraints = await self.db.query("SELECT * FROM active_constraints")

        return {
            "current_metrics": metrics,
            "active_constraints": constraints,
            "sla_deadline": "2026-05-20 18:00",
        }
```

### 注入到 Agent

```python
from context_enricher import ContextEnricher

enricher = ContextEnricher()
enricher.add_provider(DBBusinessContextProvider(db_conn))
enricher.add_knowledge("产品 V3.0 已于 2026-05-15 上线")
enricher.add_decision("Q2 战略: 优先提升客户留存率")

agent = AgentLoop(
    config=...,
    llm=...,
    tools=...,
    context_enricher=enricher,  # 注入
    ...
)
```

Agent 运行前会自动将业务上下文注入到系统提示词中。

---

## 工作流编排示例

### 场景: 客户工单自动分派

**YAML 工作流定义** (`workflows/ticket_dispatch.yaml`):

```yaml
name: ticket_dispatch
version: "1.0"
description: 客户工单自动分派

inputs:
  ticket_id: ""
  title: ""
  content: ""
  customer_name: "用户"

steps:
  - id: classify
    type: tool
    tool: classify_ticket
    params:
      title: "$title"
      content: "$content"

  - id: search
    type: tool
    tool: search_kb
    params:
      query: "$title"
      category: "$classify.data.category"

  - id: reply
    type: tool
    tool: generate_reply
    params:
      category: "$classify.data.category"
      kb_results: "$search.data.results"
      customer_name: "$customer_name"

  - id: log
    type: tool
    tool: log_ticket
    params:
      ticket_id: "$ticket_id"
      category: "$classify.data.category"
      reply: "$reply.data.reply"

  - id: urgent_check
    type: condition
    condition:
      field: classify.data.category
      op: eq
      value: urgent
    then:
      - id: notify
        type: tool
        tool: send_alert
        params:
          level: critical
          message: "紧急工单: $ticket_id"
    else: []
```

### 在 Agent 中启用工作流

```python
from workflow.engine import WorkflowEngine, WorkflowToolBridge
from workflow.schema import WorkflowDefinition

# 加载工作流
wf = WorkflowDefinition.from_yaml("workflows/ticket_dispatch.yaml")
engine = WorkflowEngine(tools)
bridge = WorkflowToolBridge(engine, {"ticket_dispatch": wf})

# 注入 Agent
agent = AgentLoop(
    ...,
    workflow_bridge=bridge,
    enable_workflow=True,
)
```

Agent 会自动获得 `run_workflow` 工具，可以按工作流定义执行复杂业务流程。

### 工作流 DSL 语法参考

| 步骤类型 | YAML 关键字 | 说明 |
|---------|------------|------|
| 工具调用 | `type: tool` | 调用已注册的工具 |
| 条件分支 | `type: condition` | if/else 条件判断 |
| 并行执行 | `type: parallel` | 多个分支同时执行 |
| 循环 | `type: foreach` | 遍历列表并执行子步骤 |

**参数引用**: 使用 `$step_id.data.field` 引用前置步骤的输出。

**失败策略**:
- `on_failure: abort` — 终止工作流（默认）
- `on_failure: skip` — 跳过该步骤继续执行
- `on_failure: continue` — 标记失败但继续

---

## Skill 依赖管理

### 定义依赖关系

```python
# db_query 为基础 Skill，无依赖
db_query = Skill(name="db_query", requires=[], ...)

# report_summary 依赖 db_query
report_summary = Skill(name="report_summary", requires=["db_query"], ...)

# send_email 依赖 db_query 和 report_summary
send_email = Skill(name="send_email", requires=["db_query", "report_summary"], ...)
```

### 自动解析执行链

```python
from skills.manifest import SkillOrchestrator

orchestrator = SkillOrchestrator(learning_loop, llm)

# 自动解析依赖
chain = orchestrator.resolve_chain(["send_email"])
# → ["db_query", "report_summary", "send_email"]

# LLM 辅助选择
skill_names = await orchestrator.select_by_llm("生成客户报告并发送邮件")
# → ["db_query", "report_summary", "send_email"]

# 执行
results = orchestrator.execute_chain(skill_names, {"customer_id": "C001"})
```

---

## 完整接入检查清单

- [ ] 定义业务工具（继承 BaseTool）
- [ ] 注册工具到 ToolRegistry
- [ ] 配置权限规则（PermissionEngine）
- [ ] 编写 BusinessContextProvider（可选）
- [ ] 编写工作流 YAML（可选）
- [ ] 预置业务 Skill（可选）
- [ ] 配置系统提示词
- [ ] 组装 AgentLoop 并注入所有依赖
- [ ] 运行 `main.py` 验证
- [ ] 添加监控和日志
