"""
知识库、文档与持久化切片 ORM 模型 (SQLAlchemy 2.0)

重构亮点：
1. 新增 `DocumentChunk` (`document_chunks`) 表作为切片持久化真相源：
   - 彻底改变原项目“切片只塞 Milvus、删文档不删向量、翻看切片高度脆弱”的缺陷；
   - 原生支撑【向量语义路 (Milvus) + 词法精确路 (BM25)】双路混合检索 (Hybrid RAG) 与离线高可用降级；
2. 增加 `(user_id, name)` 联合唯一约束，在数据库层彻底杜绝同一用户并发创建重名知识库。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.infra.database import Base
from app.models.base import JsonVariant, TimestampMixin, utc_now


class KnowledgeBase(Base, TimestampMixin):
    """知识库表 (`knowledge_bases`)"""

    __tablename__ = "knowledge_bases"
    #在数据库层面给 knowledge_bases 表添加一条「联合唯一约束」——规定 (user_id, name) 的组合不能重复
    #即：同一个用户不能创建两个同名知识库，但不同用户可以各自拥有同名知识库
    #"user_id", "name",把 user_id 和 name 绑定在一起检查唯一性
    #name="uq_knowledge_bases_user_name"给这条约束显式命名（常见命名规范：uq_<表名>_<字段名>）
    #高并发场景下，纯代码查重（先 SELECT 判断不存在，再 INSERT）存在竞态条件
    #两个请求同时执行 SELECT，都发现数据库里还没有 "行业研报"，接着两个请求都去 INSERT。
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_knowledge_bases_user_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    document_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # 关联关系
    #relationship(...) 不会在数据库的 knowledge_bases 表里新增任何一列。
    # 它只是给 Python 对象 kb 挂上一个快捷属性，让你可以直接用 kb.documents 拿到这个知识库下的所有文档列表，
    # 而不用每次手写 WHERE knowledge_base_id = ... 去查
    documents: Mapped[List["Document"]] = relationship( #一对多 关联关系，表明 kb.documents 是一个 Document 对象组成的列表
        "Document", #自动顺着 Document 表里定义的 ForeignKey("knowledge_bases.id") 找到两张表的关联条件
        back_populates="knowledge_base", #双向绑定：它与 Document 类遥相呼应，让两边的属性在内存中自动双向同步
        cascade="all, delete-orphan",#控制 ORM 层的级联操作（父对象动，子对象跟着动）
        order_by="Document.created_at.desc()",#按创建时间 created_at 降序排列（最新上传的文档排在最前面）。同样写成字符串形式，是为了避免类尚未定义的前向引用问题。
    )
    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
    )


class Document(Base, TimestampMixin):
    """知识库文档表 (`documents`)"""

    __tablename__ = "documents"
    #创建一个名为 idx_documents_kb_status 的复合索引
    #让数据库额外维护一份始终按 (knowledge_base_id, status) 排好序的 B+ 树“目录”，
    # 专门用来加速“按知识库 + 文档状态查询”的速度
    #“先 knowledge_base_id，相同知识库内再按 status”的顺序排
    #复合索引的列顺序非常讲究，通常要把区分度高、最常作为必选过滤条件的列放前面
    __table_args__ = (
        Index("idx_documents_kb_status", "knowledge_base_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    #在 documents 表中定义一个真实存在的数据库外键列 knowledge_base_id，用来记录“这篇文档归属于哪个知识库”
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),#as_uuid=True，表示从数据库读出这一列时，自动转换成 Python 的 uuid.UUID 对象
        #ondelete="CASCADE"（级联删除）
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),#在数据库底层把这一列绑定到 knowledge_bases 表的 id 列
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    file_size: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    file_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="pending", nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 关联关系
    knowledge_base: Mapped["KnowledgeBase"] = relationship("KnowledgeBase", back_populates="documents")
    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index.asc()",
    )


class DocumentChunk(Base):
    """文档切片持久化表 (`document_chunks`)"""

    __tablename__ = "document_chunks"
    __table_args__ = (
        Index("idx_doc_chunks_doc_idx", "document_id", "chunk_index"),
        Index("idx_doc_chunks_user_kb", "user_id", "knowledge_base_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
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
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JsonVariant, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # 关联关系
    document: Mapped["Document"] = relationship("Document", back_populates="chunks")
    knowledge_base: Mapped["KnowledgeBase"] = relationship("KnowledgeBase", back_populates="chunks")
