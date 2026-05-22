# 贡献指南

[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)

感谢你考虑为 Agent Framework 贡献代码。

## 开发环境

```powershell
git clone https://github.com/yourname/agent-framework.git
cd agent-framework\agent-core
conda create -n winagent python=3.11 -y
conda activate winagent
pip install -e ".[dev]"
```

如果需要进行真实 LLM 手动测试，请在本地创建 `.env` 文件。不要提交密钥、token 或任何敏感配置。

## 开始之前

1. 大功能、行为变更或架构调整，请先创建 issue 或 discussion。
2. 每个 PR 尽量只解决一个问题。
3. 遵循现有代码风格和模块边界。
4. 修改行为时，请同步添加或更新测试。

## 运行测试

在 `agent-core` 目录下执行：

```powershell
python -m pytest tests/ -v --tb=short
python -m pytest examples/ -v --tb=short
python -m ruff check .
```

运行覆盖率：

```powershell
python -m pytest tests/ --cov=. --cov-report=term-missing
```

运行 benchmark：

```powershell
python -m pytest tests/test_benchmarks.py -v -m benchmark
```

## Pull Request 规范

- 使用清晰的 PR 标题，例如 `Fix grep fallback when rg is missing`。
- 说明改了什么、为什么改。
- 如有关联 issue，请在 PR 中链接。
- 在 PR 描述中写明已运行的测试命令和结果。
- 不要提交生成文件、本地缓存、日志、数据库、`.env` 等文件。
- 新增依赖前请确认必要性，并在文档中说明。

## Commit 规范

使用简洁的祈使句：

```text
Fix token budget fallback in agent loop
Add API route for session interrupts
Document server mode quick start
```

## Code Review 关注点

Review 会重点关注：

- 行为是否正确，失败路径是否可控。
- 是否有覆盖变更行为的测试。
- 工具、权限、沙箱、文件访问是否存在安全影响。
- 是否兼容 Windows 和 Python 3.11+。
- 是否保持简单，并符合项目已有模式。

## 报告 Bug

请尽量提供：

- 环境信息：操作系统、Python 版本、安装方式。
- 执行的命令和输入的 prompt。
- 期望行为。
- 实际行为和日志。
- 最小复现步骤。
