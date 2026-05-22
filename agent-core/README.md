# Agent Core 

可复用的 AI Agent 核心骨架 —— 从单 Agent 到多 Agent 协作的完整基础设施。

## 项目定位

Agent Core 是一个**生产级 Agent 代码骨架**，覆盖从 LLM 调用、工具系统、权限引擎、工作流 DSL、Skill 编排、错误恢复、多 Agent 协作到 FastAPI 服务的全链路。通过 `pip install -e .` 作为公共库导入到任何业务项目。

### 核心特性

- **ReAct Agent 循环**: Reasoning → Action → Observation，支持流式输出、Token 预算管理、上下文压缩
- **错误恢复体系**: 指数退避重试 → 降级 → 默认值 → 人工介入 → 熔断，五级容错
- **工作流 DSL**: YAML/JSON 描述，顺序/并行/条件/循环，`$step_id.field` 引用解析
- **Skill 编排**: 依赖拓扑排序 + LLM 辅助选择 + output_schema 校验
- **多 Agent 协作**: Planner → Executor × N → Reviewer → Coordinator，错误隔离 + 上下文隔离 + 任务板自认领
- **FastAPI 服务**: REST + SSE 流式，会话管理，中断恢复，指标查询
- **权限引擎**: ALLOW/DENY/ASK 三级 + auto/interactive 策略模式
- **可观测性**: @trace 装饰器 + MetricsCollector + Monitor
- **持久化存储**: MessageStore/MemoryStore/SkillStore 抽象 + SQLite 异步实现
- **人工中断**: 权限审批/工具确认/澄清三类中断，暂停-决策-恢复
- **语义缓存**: ChromaDB 嵌入向量相似度匹配（可选）
- **上下文增强**: 业务指标、知识库片段、历史决策运行前注入

## 快速开始

```bash
# 1. 进入项目
cd agent-core

# 2. 安装依赖
pip install -r requirements.txt
pip install -e .

# 3. 配置 API Key
cp .env.example .env  # 编辑 .env 填入 LLM_API_KEY

# 4. 交互模式
python main.py

# 5. 启动 API 服务
python server_launcher.py
# 访问 http://localhost:8080/docs 查看 Swagger
```

### 运行示例

```bash
# 工单 Agent
cd examples/ticket_agent && python main.py

# 多 Agent 协作演示
python examples/multi_agent_demo.py
```

## 项目结构

```
agent-core/
├── main.py                    # CLI 交互模式入口
├── server_launcher.py         # FastAPI 服务启动入口
├── agent_loop.py              # Agent 主循环 v4（ReAct + 错误恢复 + 校验）
├── token_budget.py            # Token 预算管理
├── monitoring.py              # 轻量监控
├── context_enricher.py        # 业务上下文注入
│
├── core/                      # 核心: LLM客户端 + 会话上下文
│   ├── llm.py                 #   OpenAI 兼容客户端（指数退避 + 语义缓存集成）
│   └── context.py             #   会话上下文
│
├── tools/                     # 工具系统
│   ├── base.py                #   BaseTool 抽象 + ToolResult
│   ├── registry.py            #   ToolRegistry
│   ├── orchestrator.py        #   并行工具执行编排
│   ├── bash.py                #   Shell 执行（超时保护）
│   ├── file_read.py           #   文件读取
│   ├── file_edit.py           #   文件编辑（路径安全 + 唯一性校验）
│   ├── glob.py                #   文件查找
│   └── grep.py                #   内容搜索
│
├── permissions/               # 权限引擎
│   ├── engine.py              #   PermissionEngine（ALLOW/DENY/ASK）
│   └── strategies/            #   策略: AutoApprove, AutoDeny, Interactive
│
├── recovery/                  # 错误恢复体系 ★新增
│   ├── retry.py               #   RetryPolicy（指数退避 + jitter）
│   ├── error_classifier.py    #   ErrorClassifier（异常类型 + 消息模式）
│   └── fallback.py            #   FallbackStrategy（重试→跳过→默认→问人→放弃）
│
├── validation/                # 结果校验 ★新增
│   └── result_validator.py    #   JSON Schema 校验 + Skill 输出校验
│
├── multi_agent/               # 多Agent协作 ★新增
│   ├── types.py               #   AgentRole, SubTask, CollaborationResult
│   ├── orchestrator.py        #   MultiAgentOrchestrator（规划→分发→执行→审查→汇总）
│   ├── task_board.py          #   TaskBoard（依赖感知自认领）
│   ├── error_isolation.py     #   ErrorIsolationExecutor（崩溃隔离 + 并行执行）
│   └── context_isolation.py   #   ContextIsolationManager（独立上下文 + 知识共享）
│
├── api/                       # FastAPI 服务层 ★新增
│   ├── server.py              #   AgentService + create_app 工厂
│   ├── routes.py              #   9 个端点: chat, chat/stream, sessions, interrupts, metrics
│   └── schemas.py             #   ChatRequest/Response, Interrupt 等 10 个数据模型
│
├── safety/                    # 安全防护
│   ├── circuit_breaker.py     #   每工具独立熔断器
│   └── sandbox.py             #   沙箱执行（进程/Docker/无隔离）
│
├── planning/                  # 规划
│   ├── planner.py             #   Plan → Execute → Verify → Replan
│   ├── spec_lock.py           #   硬性约束注入防漂移
│   └── reasoning_sandwich.py  #   推理三明治
│
├── memory/                    # 记忆
│   ├── long_term_memory.py    #   长期记忆（决策/里程碑/错误模式）
│   ├── context_compressor.py  #   Token 预算不足时自动压缩
│   └── learning_loop.py       #   闭环学习（自动提炼 Skill）
│
├── messages/                  # 消息管道
│   ├── pipeline.py            #   MessagePipeline（去重 + 批处理）
│   └── types.py               #   Message, StreamEvent, ToolCall
│
├── workflow/                  # 工作流引擎
│   ├── schema.py              #   YAML/JSON DSL + 条件/并行/循环步骤
│   └── engine.py              #   WorkflowEngine + WorkflowToolBridge
│
├── skills/                    # Skill 编排
│   ├── manifest.py            #   SkillOrchestrator（依赖解析 + LLM选择）
│   └── example_skills/        #   db_query, send_email, report_summary
│
├── observability/             # 可观测性
│   ├── tracer.py              #   @trace 装饰器 + JSON 日志
│   └── metrics.py             #   MetricsCollector + get_metrics()
│
├── storage/                   # 持久化存储
│   ├── interface.py           #   MessageStore/MemoryStore/SkillStore (ABC)
│   └── sqlite_store.py        #   SQLite 异步实现（线程池卸载）
│
├── interrupts/                # 人工中断
│   └── interrupt.py           #   Interrupt + InterruptHandler
│
├── caching/                   # 语义缓存
│   └── semantic_cache.py      #   ChromaDB 嵌入向量相似度查找
│
├── examples/
│   ├── ticket_agent/          # 工单自动分发完整示例
│   │   ├── main.py
│   │   ├── agent.py
│   │   ├── ticket_tools.py
│   │   ├── workflows/         # YAML 工作流定义
│   │   └── test_ticket_agent.py
│   └── multi_agent_demo.py    # 多Agent协作演示 ★新增
│
├── BUSINESS_GUIDE.md          # 业务接入指南
├── pyproject.toml             # pip install -e . 配置
└── .env                       # API 密钥配置
```

## 架构总览

```
┌──────────────────────────────────────────────────────┐
│              API 层 (FastAPI + SSE)                   │
├──────────────────────────────────────────────────────┤
│         多Agent编排 (可选, 复杂任务用)                 │
│   Planner → Executor×N → Reviewer → Coordinator      │
├──────────────────────────────────────────────────────┤
│         AgentLoop v4 (ReAct 核心，全依赖注入)          │
├─────────┬──────────┬──────────┬──────────┬──────────┤
│ 工具执行 │ 权限校验  │ 错误恢复  │ 结果校验  │ 熔断保护  │
├─────────┴──────────┴──────────┴──────────┴──────────┤
│              LLM Client (DeepSeek/Qwen/GLM)          │
└──────────────────────────────────────────────────────┘
```

## 关键模块说明

### AgentLoop v4

集成所有模块的核心循环，全部通过依赖注入：

```python
agent = AgentLoop(
    config=QueryConfig(max_turns=100),
    llm=llm,                    # → 换模型仅此一处
    tools=tools,                # → 加工具 register 就行
    permissions=permissions,    # → 换策略全换
    ctx=ctx,
    interrupt_handler=handler,  # → 需人工介入就传
    message_store=store,        # → 需持久化就传
    context_enricher=enricher,  # → 需注入上下文就传
    workflow_bridge=bridge,     # → 需工作流就传
    circuit_breaker=cb,         # → 需熔断就传
)
```

### 错误恢复链路

```
工具调用 → 权限检查 → 熔断器 → RetryPolicy(指数退避) →
  ├─ 成功 → 结果校验(output_schema)
  ├─ 可重试 → 重试(max_retries)
  ├─ 可降级 → 跳过/使用默认值
  ├─ 需人工 → Interrupt(暂停等决策)
  └─ 不可恢复 → 记录错误, 继续或中止
```

### 多Agent协作

```python
from multi_agent import (
    AgentDescriptor, AgentRole,
    MultiAgentOrchestrator, OrchestrationConfig,
)

agents = [
    AgentDescriptor("planner",   AgentRole.PLANNER,    "你是规划专家..."),
    AgentDescriptor("worker-a",  AgentRole.EXECUTOR,   "你是执行专家A..."),
    AgentDescriptor("reviewer",  AgentRole.REVIEWER,   "你是审查专家..."),
    AgentDescriptor("coord",     AgentRole.COORDINATOR, "你是协调专家..."),
]

orchestrator = MultiAgentOrchestrator(
    llm, agents,
    OrchestrationConfig(max_parallel=3),
)

result = await orchestrator.run("分析 Go vs Rust 在系统编程场景的优劣")
# result.sub_tasks   → 每个子任务状态和结果
# result.final_answer → Coordinator 汇总的最终答案
```

### FastAPI 服务

```bash
python server_launcher.py --port 8080 --reload
```

| 方法 | 端点 | 说明 |
|------|------|------|
| `GET` | `/api/v1/health` | 健康检查 |
| `POST` | `/api/v1/chat` | 对话（非流式） |
| `POST` | `/api/v1/chat/stream` | 对话（SSE 流式） |
| `GET` | `/api/v1/sessions` | 会话列表 |
| `GET` | `/api/v1/sessions/{id}` | 会话详情 |
| `DELETE` | `/api/v1/sessions/{id}` | 删除会话 |
| `GET` | `/api/v1/interrupts` | 待处理中断 |
| `POST` | `/api/v1/interrupts/{id}/resolve` | 人工决策 |
| `GET` | `/api/v1/metrics` | 运行指标 |

### 工作流 DSL

```python
from workflow.schema import WorkflowDefinition
from workflow.engine import WorkflowEngine

wf = WorkflowDefinition.from_yaml("workflow.yaml")
engine = WorkflowEngine(tools)
ctx = await engine.execute(wf, {"input_key": "value"})
# ctx.step_results → 所有步骤的执行结果
```

### Skill 编排

```python
from skills.manifest import SkillOrchestrator

orchestrator = SkillOrchestrator(learning_loop, llm)
chain = orchestrator.resolve_chain(["send_email"])
# → ["db_query", "report_summary", "send_email"]  # 自动解析依赖链
results = orchestrator.execute_chain(chain, input_data)
```

## 扩展点

| 扩展点 | 接口 | 位置 |
|--------|------|------|
| 自定义工具 | 继承 `BaseTool` | `tools/base.py` |
| 业务上下文 | 实现 `BusinessContextProvider` | `context_enricher.py` |
| 权限策略 | 实现 `PermissionStrategy` | `permissions/strategies/base.py` |
| 持久化存储 | 实现 `MessageStore` / `MemoryStore` / `SkillStore` | `storage/interface.py` |
| 工作流 | 编写 YAML 工作流定义 | `workflow/schema.py` |
| Skill | 创建 Skill 对象并注册 | `memory/learning_loop.py` |
| Agent 角色 | 创建 `AgentDescriptor` | `multi_agent/types.py` |
| 降级策略 | `FallbackChain().add()` | `recovery/fallback.py` |
| API 鉴权 | FastAPI middleware | `api/server.py` |

## 模型切换

（模型名需小写）

```bash
# DeepSeek (默认)
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-v4-pro

# 阿里 Qwen
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus

# 智谱 GLM
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
LLM_MODEL=glm-4

# 月之暗面 Moonshot
LLM_BASE_URL=https://api.moonshot.cn/v1
LLM_MODEL=moonshot-v1-8k
```

## 项目统计

| 维度 | 数量 |
|------|------|
| Python 文件 | 78 |
| 模块目录 | 14 |
| 工具 | 5 (bash, file_read, file_edit, glob, grep) |
| 示例 Skill | 3 (db_query, send_email, report_summary) |
| API 端点 | 9 |
| 中间件 | 2 (熔断器, 权限引擎) |
| 容错层 | 5 (重试, 降级, 熔断, 校验, 隔离) |

