"""
长期记忆 Pydantic v2 数据契约

严格对齐现有前端 `frontend/src/api/memory.ts` 中的 Memory / MemoryListResponse / MemorySearchResult。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class MemoryResponse(BaseModel):
    """单条长期记忆响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: Optional[str] = None
    summary: str
    key_insights: Optional[Dict[str, Any]] = None
    token_count: Optional[int] = None
    created_at: datetime


class MemoryListResponse(BaseModel):
    """长期记忆分页列表响应"""

    memories: List[MemoryResponse] = Field(default_factory=list)
    total: int = 0


class CreateMemoryRequest(BaseModel):
    """从指定会话提炼长期记忆请求"""

    session_id: str = Field(..., description="要总结的会话 UUID")


class MemorySearchRequest(BaseModel):
    """语义/关键词搜索长期记忆请求"""

    query: str = Field(..., min_length=1, description="检索查询词")
    top_k: int = Field(default=5, ge=1, le=20, description="最大召回条数")


class MemorySearchResult(BaseModel):
    """记忆检索结果项"""

    id: str
    session_id: Optional[str] = None
    memory_type: str
    content: str
    score: float
