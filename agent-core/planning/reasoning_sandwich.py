"""推理三明治 —— 推理 → 动作 → 自批判"""

## 文件职责：推理三明治模式：思考-行动-反思的结构化推理模板
from __future__ import annotations

import json

from core.llm import LLMClient


class ReasoningSandwich:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def reason(self, goal: str, context: str, tools: list[str]) -> dict:
        prompt = (
            f"目标：{goal}\n上下文：{context}\n可用工具：{', '.join(tools)}\n\n"
            "在行动前分析：1) 根因 2) 3种可能方案 3) 推荐方案及理由。"
            '输出 JSON：{"analysis": "...", "recommended_action": "..."}'
        )
        response = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="先思考，再行动。输出纯净 JSON。",
        )
        return json.loads(response["choices"][0]["message"]["content"])
