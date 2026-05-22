"""语义缓存 —— 基于 chromadb 的嵌入向量相似度缓存"""

## 文件职责：LLM 响应的语义缓存，基于嵌入向量的相似度匹配
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class SemanticCache:
    """基于 chromadb 嵌入向量的语义缓存 —— 相似问题命中缓存结果"""

    def __init__(self, collection_name: str = "llm_cache", persist_dir: str = "./cache_db"):
        self._enabled = False
        self._collection = None
        self._embed_fn = None
        try:
            import chromadb
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._client = chromadb.PersistentClient(path=persist_dir)
            self._embed_fn = DefaultEmbeddingFunction()
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                embedding_function=self._embed_fn,
                metadata={"hnsw:space": "cosine"},
            )
            self._enabled = True
        except ImportError:
            logger.warning("chromadb 未安装，语义缓存已禁用。pip install chromadb 启用。")
        except Exception as e:
            logger.warning(f"chromadb 初始化失败，语义缓存已禁用: {e}")

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def lookup(self, query_text: str, similarity_threshold: float = 0.92) -> dict | None:
        """语义搜索：用查询文本的嵌入向量找最相似的缓存结果"""
        if not self._enabled or not self._collection or not self._embed_fn:
            return None
        try:
            results = self._collection.query(
                query_texts=[query_text],
                n_results=1,
                include=["metadatas", "distances"],
            )
            if results and results["ids"] and results["ids"][0]:
                distance = results["distances"][0][0] if results.get("distances") else 1.0
                similarity = 1.0 - distance
                if similarity >= similarity_threshold:
                    data = results["metadatas"][0][0]
                    return json.loads(data.get("response", "null"))
        except Exception as e:
            logger.debug(f"语义缓存查询失败: {e}")
        return None

    async def store(self, query_text: str, response: dict, ttl: int = 3600):
        """存储查询文本的嵌入向量和响应"""
        if not self._enabled or not self._collection:
            return
        try:
            import hashlib

            cache_id = hashlib.sha256(query_text.encode()).hexdigest()[:32]
            self._collection.upsert(
                ids=[cache_id],
                documents=[query_text],
                metadatas=[{"response": json.dumps(response, ensure_ascii=False), "ttl": str(ttl)}],
            )
        except Exception as e:
            logger.debug(f"语义缓存存储失败: {e}")

    async def invalidate(self, query_text: str):
        if not self._enabled or not self._collection:
            return
        try:
            import hashlib
            cache_id = hashlib.sha256(query_text.encode()).hexdigest()[:32]
            self._collection.delete(ids=[cache_id])
        except Exception as e:
            logger.debug(f"语义缓存失效失败: {e}")

    def stats(self) -> dict[str, Any]:
        if not self._enabled or not self._collection:
            return {"enabled": False, "count": 0}
        try:
            return {"enabled": True, "count": self._collection.count()}
        except Exception:
            return {"enabled": False, "count": 0}
