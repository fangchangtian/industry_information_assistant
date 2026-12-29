"""
高可用 Embedding 与 Rerank 客户端适配器 (EmbeddingService)

解决原项目痛点：
1. 剔除仅为调一个百炼 Rerank 接口而引入的庞大 `llama-index` (数百 MB 级重依赖)，直接用轻量 `openai` SDK + `httpx` 原生调用 DashScope Rerank REST 接口；
2. 严格遵守阿里云百炼 Embedding 单批最多 10 条限制 (`batch_size=10`)，且任意批次异常或未配 Key 时优雅返回 `None`，触发上层 BM25 词法路无缝兜底。
"""

import logging
from typing import List, Optional, Tuple

import httpx

from app.core.config import Settings, get_settings

logger = logging.getLogger("app.embedding")

DASHSCOPE_RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"


def is_usable_dashscope_key(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.startswith("your-")


class EmbeddingService:
    """向量嵌入与交叉编码重排服务"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def is_configured(self) -> bool:
        return is_usable_dashscope_key(self.settings.dashscope_api_key)

    def embed_texts(self, texts: List[str], batch_size: int = 10) -> Optional[List[List[float]]]:
        """批量生成文本向量（按阿里云百炼上限每批 10 条切分）"""
        if not texts or not self.is_configured:
            return None

        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.settings.dashscope_api_key,
                base_url=self.settings.dashscope_base_url,
                timeout=15.0,
            )
            all_vectors: List[List[float]] = []
            for start in range(0, len(texts), batch_size):
                batch = [t[:6000] if t else " " for t in texts[start : start + batch_size]]
                resp = client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                    dimensions=self.settings.embedding_dim,
                )
                # 按 index 排序保证顺序与输入严格一一对应
                sorted_items = sorted(resp.data, key=lambda d: d.index)
                all_vectors.extend(list(item.embedding) for item in sorted_items)

            if len(all_vectors) != len(texts):
                logger.warning("Embedding 返回数量不匹配 (%d vs %d)", len(all_vectors), len(texts))
                return None
            return all_vectors
        except Exception as exc:
            logger.warning("Embedding 批量生成失败，已自动降级: %s", exc)
            return None

    def embed_query(self, query: str) -> Optional[List[float]]:
        """生成单条查询向量"""
        res = self.embed_texts([query])
        return res[0] if res else None

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        """
        调用阿里云百炼 gte-rerank 模型对候选切片精排。
        返回 [(原始候选下标 index, relevance_score), ...]（按得分降序）；不可用时返回 None。
        """
        if not documents or not self.is_configured:
            return None

        limit_n = min(top_n or len(documents), len(documents))
        payload = {
            "model": self.settings.rerank_model,
            "input": {
                "query": query,
                "documents": [d[:4000] for d in documents],
            },
            "parameters": {
                "top_n": limit_n,
                "return_documents": False,
            },
        }
        headers = {
            "Authorization": f"Bearer {self.settings.dashscope_api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(DASHSCOPE_RERANK_URL, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
            raw_results = body.get("output", {}).get("results", [])
            ranked: List[Tuple[int, float]] = [
                (int(item["index"]), float(item["relevance_score"]))
                for item in raw_results
                if "index" in item and "relevance_score" in item
            ]
            return ranked if ranked else None
        except Exception as exc:
            logger.warning("DashScope Rerank 精排不可用，保留 RRF 融合排序: %s", exc)
            return None


_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
