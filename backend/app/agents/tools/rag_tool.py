"""知识库混合检索工具（强制执行租户与 `ctx.kb_ids` 授权白名单隔离）"""

import asyncio
from typing import Any, Dict, List, Optional

from app.agents.tools.base import BaseTool, ToolContext, ToolResult
from app.schemas.knowledge import RAGRetrieveRequest
from app.services.rag_service import HybridRAGService, get_hybrid_rag_service


class KnowledgeSearchTool(BaseTool):
    """基于第 4 关 HybridRAGService 的本地知识库检索工具"""

    name = "knowledge_search"
    description = (
        "检索当前用户已授权的私有知识库文档（支持 Dense 向量 + jieba BM25 + RRF 混合检索与可选 Rerank），"
        "适用于查询内部研报、政策汇编、业务材料等私有知识。"
    )
    parameters_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索关键词或自然语言问题"},
            "kb_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "可选：限定检索的知识库 ID 列表",
            },
            "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            "mode": {
                "type": "string",
                "enum": ["hybrid", "vector", "bm25"],
                "default": "hybrid",
                "description": "检索模式",
            },
            "enable_rerank": {"type": "boolean", "default": False, "description": "是否启用 Rerank 精排"},
        },
        "required": ["query"],
    }

    def __init__(self, rag_service: Optional[HybridRAGService] = None) -> None:
        self.rag_service = rag_service or get_hybrid_rag_service()

    async def execute(self, params: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(params.get("query") or "").strip()
        if not query:
            return ToolResult(tool_name=self.name, success=False, error="检索 query 不能为空")
        if ctx.db is None or ctx.user_id is None:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error="knowledge_search 需要注入 user_id 与数据库会话 ctx.db",
            )

        requested_kb_ids = params.get("kb_ids")
        effective_kb_ids: Optional[List[str]]
        if ctx.kb_ids is not None:
            # 强授权白名单：即便大模型传入了其他 kb_id，也只允许取交集！
            allowed_set = set(ctx.kb_ids)
            if requested_kb_ids is not None:
                effective_kb_ids = [kid for kid in requested_kb_ids if kid in allowed_set]
            else:
                effective_kb_ids = list(ctx.kb_ids)
            if not effective_kb_ids:
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    data={"mode_used": "whitelist_blocked", "total": 0, "results": []},
                    summary="未命中授权白名单内的知识库，已安全拦截越权检索。",
                    sources=[],
                )
        else:
            effective_kb_ids = list(requested_kb_ids) if requested_kb_ids is not None else None

        req = RAGRetrieveRequest(
            query=query,
            kb_ids=effective_kb_ids,
            top_k=max(1, min(int(params.get("top_k", 5)), 20)),
            mode=str(params.get("mode", "hybrid")),
            enable_rerank=bool(params.get("enable_rerank", False)),
        )
        rag_resp = await asyncio.to_thread(self.rag_service.retrieve, ctx.db, ctx.user_id, req)

        sources = [
            {
                "url": f"local://{hit.knowledge_base_id}/{hit.document_id}",
                "title": hit.filename,
                "snippet": hit.content[:240],
                "content": hit.content,
                "score": hit.score,
                "kb_id": hit.knowledge_base_id,
                "doc_id": hit.document_id,
                "chunk_id": hit.chunk_id,
                "source": "knowledge_base",
            }
            for hit in rag_resp.results
        ]

        summary = (
            f"知识库检索({rag_resp.mode_used})命中 {rag_resp.total} 条片段"
            if rag_resp.total > 0
            else "知识库中未检索到相关内容"
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data=rag_resp.model_dump(),
            summary=summary,
            sources=sources,
        )
