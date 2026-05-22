# Agent Framework

[English](README.md) | [简体中文](README.zh-CN.md)

Agent Framework 是一个 Python Agent 运行时框架，用于构建具备工具调用、工作流编排和多 Agent 协作能力的 LLM 应用。

## 核心功能

- Agent 主循环，支持 OpenAI 兼容 LLM 客户端和函数/工具调用。
- 内置工具：Shell 执行、文件读取、文件编辑、通配符查找、代码内容搜索。
- 权限引擎：支持 allow/deny/ask 策略，并内置危险命令和路径穿越防护。
- Workflow DSL：使用 YAML 定义和执行业务工作流。
- 多 Agent 编排：支持 Planner、Executor、Reviewer、Coordinator 等协作模式。
- 运行时安全能力：熔断器、重试/降级、沙箱执行、输出脱敏、token 预算控制。
- FastAPI Server 模式：提供 chat、SSE 流式输出、会话、中断、指标和监控面板。
- 完整测试与示例：覆盖核心运行时、API、沙箱、Redis 消息总线、工作流和 benchmark。

## 快速开始

### 1. 克隆仓库

```powershell
git clone https://github.com/yourname/agent-framework.git
cd agent-framework\agent-core
```

### 2. 创建并激活环境

如果你已经有 `winagent` Conda 环境：

```powershell
conda activate winagent
```

或者新建环境：

```powershell
conda create -n winagent python=3.11 -y
conda activate winagent
pip install -e ".[dev]"
```

### 3. 配置环境变量

复制示例配置文件，并填入你自己的 API key：

```powershell
cd agent-core
copy .env.example .env
```

然后编辑 `agent-core\.env`：

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=deepseek-v4-pro
MAX_TURNS=100
TOKEN_BUDGET=200000
```

不要提交 `.env` 文件，它已经被 `.gitignore` 忽略。

### 4. 运行交互式 Agent

```powershell
python main.py
```

示例输入：

```text
读取 config.py 的内容，总结它的主要配置项
搜索项目中所有使用了 async def 的地方
列出当前项目的所有 Python 文件
```

### 5. 运行示例

工单工作流示例：

```powershell
python examples\ticket_agent\main.py
```

多 Agent 协作示例：

```powershell
python examples\multi_agent_demo.py
```

### 6. 运行 Server 模式

```powershell
python server_launcher.py --host 127.0.0.1 --port 8080
```

打开监控面板：

```text
http://localhost:8080/monitor
```

## 架构亮点

- `agent_loop.py`：协调 LLM 调用、工具执行、中断恢复、重试、token 预算和最终回答。
- `tools/`：定义暴露给 LLM 的工具及其参数 schema。
- `permissions/`：负责工具级和参数级权限控制。
- `workflow/`：解析并执行 YAML 工作流。
- `multi_agent/`：提供规划、执行、审查、协调等多 Agent 编排能力。
- `api/`：通过 FastAPI 暴露 HTTP API 和 SSE 流式接口。
- `safety/`、`recovery/`、`observability/`：提供安全护栏、降级恢复、指标和追踪。

## 测试方法

运行全部测试：

```powershell
python -m pytest tests/ -v --tb=short
```

运行示例测试：

```powershell
python -m pytest examples/ -v --tb=short
```

运行 benchmark：

```powershell
python -m pytest tests/test_benchmarks.py -v -m benchmark
```

运行 lint：

```powershell
python -m ruff check .
```

运行覆盖率：

```powershell
python -m pytest tests/ --cov=. --cov-report=term-missing
```

## 贡献

欢迎提交 issue 和 pull request。请先阅读 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)。

## 行为准则

本项目采用 Contributor Covenant 2.1 行为准则。请阅读 [CODE_OF_CONDUCT.zh-CN.md](CODE_OF_CONDUCT.zh-CN.md)。

## 开源协议

本项目使用 MIT 协议开源。英文原文见 [LICENSE](LICENSE)，中文参考译文见 [LICENSE.zh-CN](LICENSE.zh-CN)。
