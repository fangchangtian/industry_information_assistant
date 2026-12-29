"""
会话与消息 Pydantic v2 数据契约

严格对齐现有前端 `frontend/src/api/session.ts` 中的 Session / Message / SessionWithMessages。
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
