"""
知识库与混合检索 RAG 数据契约 (Pydantic v2)

严格对齐前端 `frontend/src/api/knowledge.ts`：
- 注意 `DocumentUploadResponse` 顶层包含 `status: "success"`，完全适配前端 Axios `servicePlugin` 拦截器；
- 新增 `RAGRetrieveRequest` / `RAGRetrieveResponse`，支持知识库范围白名单 (`kb_ids`)、双路混合检索 (`hybrid` / `vector` / `bm25`) 与重排评分透出。
"""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class KnowledgeBaseCreate(BaseModel):
    """创建知识库入参"""

    name: str = Field(..., min_length=1, max_length=255, description="知识库名称（支持中英文与符号）")
    description: Optional[str] = Field(default=None, max_length=2000, description="知识库描述")

    @field_validator("name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("知识库名称不能为空")
        return cleaned


class KnowledgeBaseUpdate(BaseModel):
    """更新知识库入参"""

    name: Optional[str] = Field(default=None, min_length=1, max_length=255, description="新知识库名称")
    description: Optional[str] = Field(default=None, max_length=2000, description="新知识库描述")

    @field_validator("name")
    @classmethod
    def strip_optional_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("知识库名称不能为空")
        return cleaned


class KnowledgeBaseResponse(BaseModel):
    """知识库摘要响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: Optional[str] = None
    document_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentResponse(BaseModel):
    """知识库文档元数据响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    knowledge_base_id: str
    filename: str
    file_type: Optional[str] = None
    file_size: Optional[int] = None
    status: str  # pending / processing / completed / failed
    chunk_count: int = 0
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class KnowledgeBaseWithDocuments(KnowledgeBaseResponse):
    """带文档列表的知识库详情响应"""

    documents: List[DocumentResponse] = Field(default_factory=list)


class DocumentUploadResponse(BaseModel):
    """上传文档即时响应（status 固定为 'success' 兼容前端 servicePlugin）"""

    status: Literal["success"] = "success"
    id: str
    filename: str
    process_status: str
    message: str


class ChunkInfo(BaseModel):
    """单个文档切片展示项（兼容前端 ChunksDrawer）"""

    index: int
    content: str


class DocumentChunksResponse(BaseModel):
    """查看文档切片抽屉响应"""

    document_id: str
    filename: str
    chunk_count: int
    chunks: List[ChunkInfo] = Field(default_factory=list)


# ==================== 混合检索 RAG 契约 ====================

class RAGRetrieveRequest(BaseModel):
    """知识库混合检索请求"""

    query: str = Field(..., min_length=1, description="检索问题")
    kb_ids: Optional[List[str]] = Field(
        default=None,
        description="允许检索的知识库 ID 白名单（为空则检索当前用户全部知识库）",
    )
    top_k: int = Field(default=5, ge=1, le=30, description="返回切片数量")
    mode: Literal["hybrid", "vector", "bm25"] = Field(
        default="hybrid",
        description="检索策略：hybrid(向量+BM25 RRF融合) / vector(仅向量) / bm25(仅词法)",
    )
    enable_rerank: bool = Field(default=True, description="是否启用百炼 Rerank 模型精排（不可用时自动降级保留 RRF 分数）")


class RAGChunkHit(BaseModel):
    """单条 RAG 命中切片详情"""

    chunk_id: str
    document_id: str
    knowledge_base_id: str
    filename: str
    chunk_index: int
    content: str
    score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None
    source: str = "knowledge"


class RAGRetrieveResponse(BaseModel):
    """知识库混合检索响应"""

    query: str
    mode_used: str
    total: int
    results: List[RAGChunkHit] = Field(default_factory=list)
