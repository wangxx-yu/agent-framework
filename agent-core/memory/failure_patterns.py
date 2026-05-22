"""Failure pattern store — structured case library for error recovery.

Stores failure signatures, categories, resolutions, and frequency counts.
Supports matching new errors against known patterns to suggest fixes.
"""

## 文件职责：失败模式案例库：记录、检索、建议——基于历史失败的结构化知识库
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FailurePattern:
    signature: str          # 规范化错误签名（去参数化后的消息）
    category: str           # "tool_error" | "llm_error" | "timeout" | "permission" | "network" | "unknown"
    messages: list[str]     # 原始错误消息列表（去重）
    resolution: str         # 建议的修复/恢复步骤
    success_count: int = 0  # 此方案生效次数
    failure_count: int = 1  # 此模式出现总次数
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "signature": self.signature,
            "category": self.category,
            "messages": self.messages,
            "resolution": self.resolution,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "last_seen": self.last_seen,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FailurePattern":
        return cls(
            signature=data["signature"],
            category=data.get("category", "unknown"),
            messages=data.get("messages", []),
            resolution=data.get("resolution", ""),
            success_count=data.get("success_count", 0),
            failure_count=data.get("failure_count", 1),
            last_seen=data.get("last_seen", time.time()),
        )


class FailurePatternStore:
    """失败模式案例库：记录、检索、建议修复方案。"""

    # 去参数化正则：替换 UUID、数字、路径、时间戳等可变部分
    _NORMALIZE_PATTERNS: list[tuple[str, str]] = [
        (r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "{UUID}"),
        (r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}", "{TIMESTAMP}"),
        (r"(?:/[-\w.]+)+\.\w{2,4}", "{PATH}"),
        (r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "{IP}"),
        (r"\b0x[0-9a-fA-F]+\b", "{HEX}"),
        (r"\b\d+\b", "{N}"),
    ]

    def __init__(self, store_dir: Path | None = None):
        self.patterns: dict[str, FailurePattern] = {}  # signature -> pattern
        self.store_dir = Path(store_dir) if store_dir else None
        if self.store_dir:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    def record(self, error_message: str, category: str = "unknown", resolution: str = ""):
        """记录一个失败案例。自动去参数化并合并到已有模式。"""
        signature = self._normalize(error_message)
        if signature in self.patterns:
            existing = self.patterns[signature]
            existing.failure_count += 1
            existing.last_seen = time.time()
            if error_message not in existing.messages:
                existing.messages.append(error_message)
            if resolution and not existing.resolution:
                existing.resolution = resolution
        else:
            self.patterns[signature] = FailurePattern(
                signature=signature,
                category=category,
                messages=[error_message],
                resolution=resolution,
            )
        if self.store_dir:
            self._save(signature)

    def mark_resolved(self, signature: str):
        """标记某个失败模式的解决方案生效。"""
        pattern = self.patterns.get(signature)
        if pattern:
            pattern.success_count += 1
            if self.store_dir:
                self._save(signature)

    def search(self, error_message: str, top_k: int = 5) -> list[FailurePattern]:
        """搜索与给定错误最相似的失败模式（去参数化后精确匹配优先，其次关键词匹配）。"""
        signature = self._normalize(error_message)
        results: list[tuple[FailurePattern, float]] = []

        # 精确匹配
        if signature in self.patterns:
            results.append((self.patterns[signature], 1.0))

        # 关键词匹配
        keywords = self._extract_keywords(error_message)
        for sig, pattern in self.patterns.items():
            if sig == signature:
                continue
            score = self._keyword_score(keywords, pattern)
            if score > 0:
                results.append((pattern, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return [p for p, _ in results[:top_k]]

    def suggest(self, error_message: str) -> str | None:
        """为新错误建议修复方案。返回最佳匹配的 resolution，或 None。"""
        matches = self.search(error_message, top_k=3)
        for pattern in matches:
            if pattern.resolution:
                return pattern.resolution
        return None

    def get_by_signature(self, signature: str) -> FailurePattern | None:
        return self.patterns.get(signature)

    def list_by_category(self, category: str) -> list[FailurePattern]:
        return [p for p in self.patterns.values() if p.category == category]

    def stats(self) -> dict:
        """返回模式库统计信息。"""
        return {
            "total_patterns": len(self.patterns),
            "total_failures": sum(p.failure_count for p in self.patterns.values()),
            "top_categories": sorted(
                ((cat, sum(1 for p in self.patterns.values() if p.category == cat))
                 for cat in {p.category for p in self.patterns.values()}),
                key=lambda x: x[1], reverse=True,
            )[:5],
            "with_resolution": sum(1 for p in self.patterns.values() if p.resolution),
            "proven_resolutions": sum(1 for p in self.patterns.values() if p.success_count > 0),
        }

    @classmethod
    def _normalize(cls, message: str) -> str:
        """去参数化：替换可变部分为占位符，生成稳定的错误签名。"""
        result = message
        for pattern, placeholder in cls._NORMALIZE_PATTERNS:
            result = re.sub(pattern, placeholder, result)
        return result.strip().lower()

    @staticmethod
    def _extract_keywords(message: str, min_len: int = 3) -> list[str]:
        """从错误消息中提取关键词。"""
        words = re.findall(r"[a-zA-Z_]{3,}", message.lower())
        return [w for w in words if len(w) >= min_len and w not in {"the", "and", "for", "was", "has", "not", "error", "with"}]

    @staticmethod
    def _keyword_score(keywords: list[str], pattern: FailurePattern) -> float:
        """计算关键词匹配得分。"""
        if not keywords:
            return 0.0
        full_text = " ".join(pattern.messages).lower()
        hits = sum(1 for kw in keywords if kw in full_text)
        return hits / len(keywords)

    def _load(self):
        assert self.store_dir
        for f in sorted(self.store_dir.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                pattern = FailurePattern.from_dict(data)
                self.patterns[pattern.signature] = pattern
            except (OSError, json.JSONDecodeError, KeyError):
                continue

    def _save(self, signature: str):
        assert self.store_dir
        pattern = self.patterns.get(signature)
        if pattern is None:
            return
        safe_name = re.sub(r"[^\w\-]", "_", signature)[:80]
        (self.store_dir / f"{safe_name}.json").write_text(
            json.dumps(pattern.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
