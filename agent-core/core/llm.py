"""统一 LLM 客户端 —— 兼容所有 OpenAI 兼容 API，集成语义缓存"""

## 文件职责：LLM 客户端：OpenAI 兼容 API 调用封装
from __future__ import annotations

import asyncio
import json
import os
from typing import AsyncGenerator

from openai import APIError, APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError


class LLMError(Exception):
    """LLM 调用错误基类"""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class LLMClient:
    """封装所有国产模型的统一调用接口，支持语义缓存"""

    def __init__(self, max_retries: int = 3, base_delay: float = 1.0, cache=None, fallback_model: str | None = None,
                 api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        self._api_key = api_key or os.environ.get("LLM_API_KEY")
        if not self._api_key:
            raise LLMError("Missing required environment variable: LLM_API_KEY", retryable=False)

        self.client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=base_url or os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
            timeout=120.0,
            max_retries=0,
        )
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-chat")
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._cache = cache
        self.fallback_model = fallback_model or os.environ.get("LLM_FALLBACK_MODEL")

    async def chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        tool_choice: str = "auto",
    ) -> dict:
        """发起 Chat Completion 请求并返回完整响应（带指数退避重试 + 语义缓存）"""
        msg_list = []
        if system_prompt:
            msg_list.append({"role": "system", "content": system_prompt})
        msg_list.extend(messages)

        kwargs = dict(
            model=self.model, messages=msg_list, temperature=temperature, max_tokens=max_tokens
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        query_text = None
        if self._cache:
            query_text = self._extract_query_text(msg_list)
            cached = await self._cache.lookup(query_text)
            if cached:
                return cached

        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(**kwargs)
                result = response.model_dump()

                if self._cache and query_text is not None:
                    await self._cache.store(query_text, result)

                return result
            except RateLimitError as e:
                last_error = e
                await asyncio.sleep(self.base_delay * (2**attempt))
            except (APIConnectionError, APITimeoutError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.base_delay * (2**attempt))
            except APIError as e:
                raise LLMError(f"API 错误: {e}", retryable=False)

        if self.fallback_model and self.model != self.fallback_model:
            original_model = self.model
            self.model = self.fallback_model
            try:
                return await self.chat(
                    messages=messages, system_prompt=system_prompt,
                    tools=tools, temperature=temperature, max_tokens=max_tokens,
                )
            finally:
                self.model = original_model

        raise LLMError(f"重试 {self.max_retries} 次后仍然失败: {last_error}", retryable=False)

    async def chat_stream(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> AsyncGenerator[dict, None]:
        """流式 Chat Completion —— 逐 token 返回事件"""
        msg_list = []
        if system_prompt:
            msg_list.append({"role": "system", "content": system_prompt})
        msg_list.extend(messages)

        kwargs = dict(
            model=self.model,
            messages=msg_list,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        accumulated_content = ""
        accumulated_tool_calls: list[dict] = []
        finish_reason = None

        stream = await self.client.chat.completions.create(**kwargs)
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            finish_reason = chunk.choices[0].finish_reason if chunk.choices else None

            if delta:
                if delta.content:
                    accumulated_content += delta.content
                    yield {"type": "text_delta", "content": delta.content}
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        while len(accumulated_tool_calls) <= idx:
                            accumulated_tool_calls.append(
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                            )
                        if tc_delta.id:
                            accumulated_tool_calls[idx]["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                accumulated_tool_calls[idx]["function"]["name"] += tc_delta.function.name
                            if tc_delta.function.arguments:
                                accumulated_tool_calls[idx]["function"]["arguments"] += tc_delta.function.arguments
            if chunk.usage:
                yield {"type": "usage", "usage": chunk.usage.model_dump()}

        message = {"role": "assistant", "content": accumulated_content or None}
        if accumulated_tool_calls:
            message["tool_calls"] = accumulated_tool_calls
        yield {"type": "done", "message": message, "finish_reason": finish_reason or "stop"}

    @staticmethod
    def count_tokens(text: str) -> int:
        return len(text) // 3

    @staticmethod
    def _extract_query_text(messages: list[dict]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user" and msg.get("content"):
                return msg["content"][:500]
        return json.dumps(messages, ensure_ascii=False, default=str)[:500]
