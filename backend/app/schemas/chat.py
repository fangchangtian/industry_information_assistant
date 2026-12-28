"""
会话、消息、聊天附件与长期记忆 Pydantic v2 数据契约

严格对齐现有前端契约：
- `frontend/src/api/session.ts` (Session, Message, SessionWithMessages, Attachment, AttachmentListResponse)
- `frontend/src/api/memory.ts` (Memory, MemoryListResponse, MemorySearchResult)
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ==================== 会话与消息契约 ====================

class SessionCreate(BaseModel):
    """创建会话请求"""

    title: Optional[str] = Field(default=None, max_length=255, description="会话标题")
    session_type: Literal["chat", "deepsearch"] = Field(default="chat", description="会话类型")


class SessionUpdate(BaseModel):
    """更新会话标题请求"""

    title: str = Field(..., min_length=1, max_length=255, description="新会话标题")

    @field_validator("title")
    @classmethod
    def strip_title(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("会话标题不能为空")
        return cleaned


class MessageCreate(BaseModel):
    """新增消息请求"""

    role: Literal["user", "assistant", "system"] = Field(..., description="发言角色")
    content: str = Field(..., min_length=1, description="消息正文")
    thinking: Optional[str] = Field(default=None, description="推理思考过程")
    references_data: Optional[Dict[str, Any]] = Field(default=None, description="引用资料元数据")
    image_results: Optional[List[Dict[str, Any]]] = Field(default=None, description="关联图片结果")


class MessageResponse(BaseModel):
    """单条消息响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    role: str
    content: str
    thinking: Optional[str] = None
    references_data: Optional[Dict[str, Any]] = None
    image_results: Optional[List[Dict[str, Any]]] = None
    created_at: datetime


class SessionResponse(BaseModel):
    """会话摘要响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    session_type: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class SessionWithMessagesResponse(SessionResponse):
    """带完整消息列表的会话详情响应"""

    messages: List[MessageResponse] = Field(default_factory=list)


# ==================== 聊天附件契约 ====================

class AttachmentResponse(BaseModel):
    """聊天附件响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    message_id: Optional[str] = None
    filename: str
    file_type: str
    file_size: int
    status: str  # pending / processing / completed / failed
    error_message: Optional[str] = None
    created_at: datetime


class AttachmentListResponse(BaseModel):
    """会话附件列表响应"""

    attachments: List[AttachmentResponse] = Field(default_factory=list)
    total: int = 0


# ==================== 长期记忆契约 ====================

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
