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

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.infra.database import Base
from app.models.base import JsonVariant, TimestampMixin, utc_now

#这段代码一共定义了四个 ORM 模型，对应数据库中的四张表。

class ChatSession(Base, TimestampMixin):
    """聊天/研究会话表 (`chat_sessions`)"""

    __tablename__ = "chat_sessions" #指定当前 Python 类对应的数据库表名称。
    #数据库在原表旁边，额外单独建了一本薄薄的“目录”（B+ 树）。
    #这本目录里只摘抄了 user_id、updated_at 和“这一行在正文的哪一页（物理地址）”
    #真正严格按照 (user_id, updated_at) 顺序排列的，是这本“目录”
    #“每次增、删、改时都在动态维护”
    #复合索引是在建表时立下排序规矩，让数据库在原表之外额外维护一份始终按 (列A, 列B) 排好序的目录
    __table_args__ = (
        Index("idx_chat_sessions_user_updated", "user_id", "updated_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        #在数据库层面把这列和 users 表的 id 列绑死。如果你往 chat_sessions 里存一个不存在的 user_id，数据库会直接拦截报错，防止出现“无主幽灵会话”。
        #ondelete="CASCADE"（级联删除）：CASCADE 是“瀑布/连锁反应”的意思。一旦 users 表里某个用户被删除了，数据库会自动顺藤摸瓜，把这个用户名下的所有会话全部删干净
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    #title表示 Python 对象中的属性名称，默认也对应数据库中的字段名称。
    #Mapped[str]表示这是一个 ORM 映射属性，其 Python 类型为字符串，
    #mapped_column()负责定义数据库字段的具体配置。
    title: Mapped[str] = mapped_column(String(255), default="新对话", nullable=False)
    session_type: Mapped[str] = mapped_column(String(50), default="chat", nullable=False)

    # 关联关系
    #前面讲的 mapped_column 会在数据库里生成真实的列；而这里的 relationship 不会在数据库的 chat_sessions 表里增加任何一列
    #没有它，你想查某个会话的消息，每次都要手写查询：去 chat_messages 表里找 session_id == 当前会话id 的所有行
    messages: Mapped[List["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="session", #两边双向打通、实时同步
        #此处管的是 Python 内存里的 ORM 操作：外键里不是已经写过 ondelete="CASCADE"管的是数据库底层
        #如果一条消息从会话列表里被踢出来了（比如你在 Python 里写了 my_session.messages.remove(bad_msg)），这条消息就成了没有爹妈的“孤儿”。
        #因为 session_id 不允许为空，加上 delete-orphan 后，SQLAlchemy 会直接把这条孤儿消息从数据库里删掉，而不是报错。
        cascade="all, delete-orphan",
        order_by="ChatMessage.message_seq.asc()",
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
        Index("uq_chat_messages_seq", "session_id", "message_seq", unique=True),
        Index("idx_chat_messages_session_created", "session_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    message_seq: Mapped[int] = mapped_column(BigInteger, nullable=False)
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
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 关联关系
    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="attachments")
    message: Mapped[Optional["ChatMessage"]] = relationship("ChatMessage", back_populates="attachments")
    chunks: Mapped[List["ChatAttachmentChunk"]] = relationship(
        "ChatAttachmentChunk",
        back_populates="attachment",
        cascade="all, delete-orphan",
        order_by="ChatAttachmentChunk.chunk_index.asc()",
    )


class ChatAttachmentChunk(Base):
    """会话级临时附件切片持久化表 (`chat_attachment_chunks`)"""

    __tablename__ = "chat_attachment_chunks"
    __table_args__ = (
        Index("idx_att_chunks_att_idx", "attachment_id", "chunk_index"),
        Index("idx_att_chunks_user_att", "user_id", "attachment_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    attachment_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_attachments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # 关联关系
    attachment: Mapped["ChatAttachment"] = relationship("ChatAttachment", back_populates="chunks")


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
