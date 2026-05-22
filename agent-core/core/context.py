"""会话上下文 —— 替代全局单例，通过依赖注入传递"""

## 文件职责：会话上下文管理：项目根、当前工作目录、会话 ID 等运行时状态
from dataclasses import dataclass, field


@dataclass
class SessionContext:
    session_id: str
    project_root: str
    original_cwd: str
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    business_context: dict = field(default_factory=dict)

    def add_usage(self, input_tokens: int, output_tokens: int):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

    def set_business_context(self, **kwargs):
        self.business_context.update(kwargs)
