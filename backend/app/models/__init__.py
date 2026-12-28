"""ORM 数据模型统一注册出口（确保 Base.metadata.create_all 能扫描到所有表）"""

from app.models.chat import ChatAttachment, ChatMessage, ChatSession, LongTermMemory
from app.models.user import User

__all__ = [
    "User",
    "ChatSession",
    "ChatMessage",
    "ChatAttachment",
    "LongTermMemory",
]
