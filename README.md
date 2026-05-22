# Agent Framework

[English](README.md) | [简体中文](README.zh-CN.md)

Agent Framework is a Python agent runtime for building tool-using, workflow-driven, and multi-agent LLM applications.

## Core Features

- Agent loop with OpenAI-compatible LLM clients and function/tool calling.
- Built-in tools for shell execution, file reading/editing, glob search, and grep search.
- Permission engine with allow/deny/ask policies and dangerous command/path traversal checks.
- Workflow DSL for YAML-defined business flows.
- Multi-agent orchestration, task boards, message bus, and adversarial debate examples.
- Runtime safety features including circuit breakers, retry/fallback handling, sandbox execution, and output sanitization.
- FastAPI server mode with chat, streaming, sessions, interrupts, metrics, and monitor page.
- Tests and examples for core runtime, API, sandbox, Redis message bus, workflows, and benchmarks.

## Quick Start

### 1. Clone the repository

```powershell
git clone https://github.com/yourname/agent-framework.git
cd agent-framework\agent-core
```

### 2. Create and activate the environment

If you already use the provided Conda environment:

```powershell
conda activate winagent
```

Or create a fresh environment:

```powershell
conda create -n winagent python=3.11 -y
conda activate winagent
pip install -e ".[dev]"
```

### 3. Configure environment variables

Copy the example file and fill in your own API key:

```powershell
cd agent-core
copy .env.example .env
```

Then edit `agent-core\.env`:

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=deepseek-chat
MAX_TURNS=100
TOKEN_BUDGET=200000
```

Do not commit `.env`; it is ignored by Git.

### 4. Run the interactive agent

```powershell
python main.py
```

Example prompts:

```text
读取 config.py 的内容，总结它的主要配置项
搜索项目中所有使用了 async def 的地方
列出当前项目的所有 Python 文件
```

### 5. Run examples

Ticket workflow demo:

```powershell
python examples\ticket_agent\main.py
```

Multi-agent demo:

```powershell
python examples\multi_agent_demo.py
```

### 6. Run server mode

```powershell
python server_launcher.py --host 127.0.0.1 --port 8080
```

Open the monitor:

```text
http://localhost:8080/monitor
```

## Architecture Highlights

- `agent_loop.py` coordinates LLM calls, tool execution, interrupts, retries, token budget control, and final answer generation.
- `tools/` contains runtime tools and schemas exposed to the LLM.
- `permissions/` controls tool-level and parameter-level execution policy.
- `workflow/` parses and executes YAML workflows.
- `multi_agent/` provides planner/executor/reviewer/coordinator orchestration primitives.
- `api/` exposes the runtime through FastAPI endpoints and SSE streaming.
- `safety/`, `recovery/`, and `observability/` provide guardrails, fallback behavior, metrics, and tracing.

## Testing

Run all tests:

```powershell
python -m pytest tests/ -v --tb=short
```

Run example tests:

```powershell
python -m pytest examples/ -v --tb=short
```

Run benchmarks:

```powershell
python -m pytest tests/test_benchmarks.py -v -m benchmark
```

Run linting:

```powershell
python -m ruff check .
```

Run coverage:

```powershell
python -m pytest tests/ --cov=. --cov-report=term-missing
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
