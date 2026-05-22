"""G0-4: 集中配置 Config 单元测试。"""

from __future__ import annotations

from config import Config


def test_config_from_env_defaults(monkeypatch):
    """验证 from_env 默认值。"""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("TOKEN_BUDGET", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("MAX_TURNS", "42")

    cfg = Config.from_env()

    assert cfg.llm_api_key == "sk-test"
    assert cfg.llm_model == "test-model"
    assert cfg.max_turns == 42
    assert cfg.token_budget == 200_000
    assert cfg.llm_base_url == "https://api.deepseek.com/v1"


def test_config_from_env_overrides_env(monkeypatch):
    """验证 override dict 覆盖环境变量。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    monkeypatch.setenv("MAX_TURNS", "10")
    monkeypatch.setenv("TOKEN_BUDGET", "5000")

    cfg = Config.from_env(override={"max_turns": 99, "cwd": "/override/path"})

    assert cfg.llm_api_key == "sk-env"        # 未被 override
    assert cfg.max_turns == 99                # 被 override
    assert cfg.token_budget == 5000           # 未被 override
    assert cfg.cwd == "/override/path"        # 被 override


def test_config_invalid_override_ignored(monkeypatch):
    """未知的 override key 被静默忽略。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")

    cfg = Config.from_env(override={"nonexistent_field": 123})

    assert cfg.llm_api_key == "sk-test"


def test_config_build_tools_returns_registry():
    """build_tools 返回 ToolRegistry 且包含预期工具。"""
    cfg = Config.from_env()

    registry = cfg.build_tools()

    assert registry.get("bash") is not None
    assert registry.get("file_read") is not None
    assert registry.get("file_edit") is not None
    assert registry.get("glob") is not None
    assert registry.get("grep") is not None


def test_config_build_permissions_has_expected_rules():
    """build_permissions 返回 PermissionEngine 且包含预期规则。"""
    from permissions.engine import Decision

    engine = Config.build_permissions()

    assert engine.check("file_read") == Decision.ALLOW
    assert engine.check("bash") == Decision.ALLOW
    assert engine.check("file_edit") == Decision.ASK


def test_config_build_system_prompt_includes_model_name(monkeypatch):
    """build_system_prompt 包含模型名。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "my-custom-model")

    cfg = Config.from_env()

    prompt = cfg.build_system_prompt()

    assert "my-custom-model" in prompt
    assert "file_read" in prompt
    assert "bash" in prompt


def test_llm_client_accepts_config_params(monkeypatch):
    """LLMClient 构造函数接受 api_key/base_url/model 参数，优先于环境变量。"""
    from core.llm import LLMClient

    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    monkeypatch.setenv("LLM_BASE_URL", "https://env.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "env-model")

    # 构造参数覆盖环境变量
    client = LLMClient(
        api_key="sk-arg",
        base_url="https://arg.example.com/v1",
        model="arg-model",
        fallback_model="fb-arg",
    )

    assert client._api_key == "sk-arg"
    assert str(client.client.base_url).rstrip("/") == "https://arg.example.com/v1"
    assert client.model == "arg-model"
    assert client.fallback_model == "fb-arg"


def test_llm_client_falls_back_to_env(monkeypatch):
    """不传构造参数时，LLMClient 回退到环境变量。"""
    from core.llm import LLMClient

    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    monkeypatch.setenv("LLM_BASE_URL", "https://env.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fb-env")

    client = LLMClient()

    assert client._api_key == "sk-env"
    assert str(client.client.base_url).rstrip("/") == "https://env.example.com/v1"
    assert client.model == "env-model"
    assert client.fallback_model == "fb-env"
