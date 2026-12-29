"""
聊天附件 Pydantic v2 数据契约

严格对齐现有前端 `frontend/src/api/session.ts` 中的 Attachment / AttachmentListResponse。
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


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
