"""ORM 数据模型统一注册出口（确保 Base.metadata.create_all 能扫描到所有表）"""

from app.models.chat import (
    ChatAttachment,
    ChatAttachmentChunk,
    ChatMessage,
    ChatSession,
    LongTermMemory,
)
from app.models.conversation_state import ConversationRecord
from app.models.industry_data import CompanyData, IndustryStats, PolicyData
from app.models.knowledge import Document, DocumentChunk, KnowledgeBase
from app.models.news import BiddingInfo, IndustryNews, NewsCollectionTask
from app.models.research import ResearchCheckpoint
from app.models.user import User

__all__ = [
    "ConversationRecord",
    "User",
    "ChatSession",
    "ChatMessage",
    "ChatAttachment",
    "ChatAttachmentChunk",
    "LongTermMemory",
    "KnowledgeBase",
    "Document",
    "DocumentChunk",
    "IndustryStats",
    "CompanyData",
    "PolicyData",
    "ResearchCheckpoint",
    "IndustryNews",
    "BiddingInfo",
    "NewsCollectionTask",
]
