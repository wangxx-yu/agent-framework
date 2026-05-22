# Contributing

[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)

Thank you for considering a contribution to Agent Framework.

## Development Setup

```powershell
git clone https://github.com/yourname/agent-framework.git
cd agent-framework\agent-core
conda create -n winagent python=3.11 -y
conda activate winagent
pip install -e ".[dev]"
```

Create a local `.env` file for LLM-backed manual testing. Never commit secrets.

## Before You Start

1. Open an issue or discussion for large features, behavior changes, or architectural refactors.
2. Keep pull requests focused on one concern.
3. Follow the existing code style and module boundaries.
4. Add or update tests for behavior changes.

## Running Tests

From `agent-core`:

```powershell
python -m pytest tests/ -v --tb=short
python -m pytest examples/ -v --tb=short
python -m ruff check .
```

For coverage:

```powershell
python -m pytest tests/ --cov=. --cov-report=term-missing
```

For benchmarks:

```powershell
python -m pytest tests/test_benchmarks.py -v -m benchmark
```

## Pull Request Guidelines

- Use a clear PR title, for example `Fix grep fallback when rg is missing`.
- Explain what changed and why.
- Link related issues when applicable.
- Include test results in the PR description.
- Keep generated files, local caches, logs, databases, and `.env` files out of the PR.
- Do not introduce new dependencies unless they are necessary and documented.

## Commit Style

Use concise, imperative commit messages:

```text
Fix token budget fallback in agent loop
Add API route for session interrupts
Document server mode quick start
```

## Code Review Expectations

Review focuses on:

- Correctness and failure modes.
- Test coverage for changed behavior.
- Security impact of tools, permissions, sandboxing, and file access.
- Compatibility with Windows and Python 3.11+.
- Simplicity and consistency with existing patterns.

## Reporting Bugs

Please include:

- Environment: OS, Python version, install method.
- Exact command and prompt used.
- Expected behavior.
- Actual behavior and logs.
- Minimal reproduction steps.
