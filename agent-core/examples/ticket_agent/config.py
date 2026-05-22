"""ticket_agent/config.py —— 工单 Agent 配置"""
import os
from pathlib import Path
from dotenv import dotenv_values


BASE_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = BASE_DIR.parent.parent
PLACEHOLDER_API_KEYS = {"", "your_api_key_here", "changeme", "replace_me"}


def _load_values() -> dict[str, str]:
    values = {
        key: value
        for key, value in dotenv_values(PROJECT_ROOT / ".env").items()
        if value is not None
    }
    example_values = {
        key: value
        for key, value in dotenv_values(BASE_DIR / ".env").items()
        if value is not None
    }
    if example_values.get("LLM_API_KEY") in PLACEHOLDER_API_KEYS:
        example_values.pop("LLM_API_KEY", None)
    values.update(example_values)
    values.update(os.environ)
    return values


def _path_value(values: dict[str, str], key: str, default: Path) -> Path:
    raw_value = values.get(key)
    if not raw_value:
        return default
    path = Path(raw_value)
    return path if path.is_absolute() else BASE_DIR / path


_ENV = _load_values()

CONFIG = {
    "llm_base_url": _ENV.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
    "llm_api_key": _ENV.get("LLM_API_KEY", ""),
    "llm_model": _ENV.get("LLM_MODEL", "deepseek-chat"),
    "max_turns": int(_ENV.get("MAX_TURNS", "50")),
    "token_budget": int(_ENV.get("TOKEN_BUDGET", "100000")),
    "knowledge_base_dir": _path_value(_ENV, "KNOWLEDGE_BASE_DIR", BASE_DIR / "knowledge_base"),
    "log_dir": _path_value(_ENV, "LOG_DIR", BASE_DIR / "logs"),
    "workflow_dir": BASE_DIR / "workflows",
}
