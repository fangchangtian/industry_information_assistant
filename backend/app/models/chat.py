"""
会话、消息、聊天附件与长期记忆 ORM 模型 (SQLAlchemy 2.0)

重构亮点：
1. 采用 `JSON().with_variant(JSONB(), "postgresql")` 跨方言 JSON 类型：
   - 生产环境 PostgreSQL 自动使用高性能二进制 `JSONB`；
   - 本地单元测试 SQLite 自动降级为标准 `JSON`，彻底解决原项目 `postgresql.JSONB` / `ARRAY` 无法跑本地单测的痛点；
2. 明确配置外键 `ondelete="CASCADE"` / `"SET NULL"` 与复合查询索引，支撑高并发会话列表按 `updated_at` 倒序检索。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Integer, JSON, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.models.base import TimestampMixin, utc_now

# 跨数据库兼容的 JSONB 类型定义（PG -> JSONB, SQLite -> JSON）
JsonVariant = JSON().with_variant(JSONB(), "postgresql")


class ChatSession(Base, TimestampMixin):
    """聊天/研究会话表 (`chat_sessions`)"""

    __tablename__ = "chat_sessions"
    __table_args__ = (
        Index("idx_chat_sessions_user_updated", "user_id", "updated_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255), default="新对话", nullable=False)
    session_type: Mapped[str] = mapped_column(String(50), default="chat", nullable=False)

    # 关联关系
    messages: Mapped[List["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.created_at.asc()",
    )
    attachments: Mapped[List["ChatAttachment"]] = relationship(
        "ChatAttachment",
        back_populates="session",
        cascade="all, delete-orphan",
    )
    memories: Mapped[List["LongTermMemory"]] = relationship(
        "LongTermMemory",
        back_populates="session",
    )


class ChatMessage(Base):
    """聊天消息表 (`chat_messages`)"""

    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("idx_chat_messages_session_created", "session_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # user / assistant / system
    content: Mapped[str] = mapped_column(Text, nullable=False)
    thinking: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    references_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(JsonVariant, nullable=True)
    image_results: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JsonVariant, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # 关联关系
    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="messages")
    attachments: Mapped[List["ChatAttachment"]] = relationship("ChatAttachment", back_populates="message")


class ChatAttachment(Base, TimestampMixin):
    """聊天附件表 (`chat_attachments`)"""

    __tablename__ = "chat_attachments"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    message_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_messages.id", ondelete="CASCADE"),
        nullable=True,
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    content_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 关联关系
    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="attachments")
    message: Mapped[Optional["ChatMessage"]] = relationship("ChatMessage", back_populates="attachments")


class LongTermMemory(Base):
    """用户长期记忆表 (`long_term_memories`)"""

    __tablename__ = "long_term_memories"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    key_insights: Mapped[Optional[Dict[str, Any]]] = mapped_column(JsonVariant, nullable=True)
    milvus_ids: Mapped[Optional[List[str]]] = mapped_column(JsonVariant, nullable=True)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # 关联关系
    session: Mapped[Optional["ChatSession"]] = relationship("ChatSession", back_populates="memories")
