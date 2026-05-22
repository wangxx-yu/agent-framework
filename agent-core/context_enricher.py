"""Helpers for injecting business context into the system prompt."""

## 文件职责：上下文增强器：注入静态和动态上下文到系统提示词
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BusinessContextProvider(ABC):
    """Abstract provider for business-specific context."""

    @abstractmethod
    async def get_context(self) -> dict[str, Any]:
        """Return the current business context as a flat dictionary."""


class StaticContextProvider(BusinessContextProvider):
    """Provider backed by a local in-memory dictionary."""

    def __init__(self, context: dict[str, Any] | None = None):
        self._context = context or {}

    def update(self, **kwargs):
        self._context.update(kwargs)

    async def get_context(self) -> dict[str, Any]:
        return dict(self._context)


class ContextEnricher:
    """Builds system prompt additions from providers, notes, and decisions."""

    def __init__(self):
        self._providers: list[BusinessContextProvider] = []
        self._knowledge_base: list[str] = []
        self._recent_decisions: list[str] = []

    def add_provider(self, provider: BusinessContextProvider):
        self._providers.append(provider)
        return self

    def add_knowledge(self, snippet: str):
        self._knowledge_base.append(snippet)
        return self

    def add_decision(self, decision: str):
        self._recent_decisions.append(decision)
        return self

    async def build_context_prompt(self) -> str:
        parts: list[str] = []

        provider_sections = await self._collect_provider_sections()
        if provider_sections:
            parts.extend(provider_sections)

        if self._knowledge_base:
            parts.append("[Relevant Knowledge]\n" + "\n".join(f"- {item}" for item in self._knowledge_base[-5:]))

        if self._recent_decisions:
            parts.append("[Recent Decisions]\n" + "\n".join(f"- {item}" for item in self._recent_decisions[-5:]))

        return "\n\n".join(parts)

    async def build_system_prompt(self, base_prompt: str) -> str:
        context_prompt = await self.build_context_prompt()
        if context_prompt:
            return "\n\n".join([base_prompt, context_prompt])
        return base_prompt

    def wrap_system_prompt(self, base_prompt: str) -> str:
        parts: list[str] = []

        for provider in self._providers:
            if isinstance(provider, StaticContextProvider) and provider._context:
                parts.append("[Business Context]\n" + "\n".join(f"- {k}: {v}" for k, v in provider._context.items()))

        if self._knowledge_base:
            parts.append("[Relevant Knowledge]\n" + "\n".join(f"- {item}" for item in self._knowledge_base[-5:]))

        if self._recent_decisions:
            parts.append("[Recent Decisions]\n" + "\n".join(f"- {item}" for item in self._recent_decisions[-5:]))

        if parts:
            return "\n\n".join([base_prompt] + parts)
        return base_prompt

    async def _collect_provider_sections(self) -> list[str]:
        sections: list[str] = []
        for provider in self._providers:
            context = await provider.get_context()
            if context:
                sections.append("[Business Context]\n" + "\n".join(f"- {k}: {v}" for k, v in context.items()))
        return sections
