"""
会话与消息领域服务层 (SessionService)

解决原项目痛点：
1. 用单条 `LEFT OUTER JOIN + GROUP BY` 聚合 SQL 彻底消灭原 `get_sessions` 的 51 次 N+1 查询瓶颈；
2. 统一新旧两套割裂存储：以 PostgreSQL 为唯一持久化真相源，以 Redis 为短期对话滑窗缓存 (Cache-Aside)；
3. 强制执行 `user_id` 多租户归属校验，并封装统一的 UUID 安全解析函数。
"""

import os
from typing import Dict, List, Optional
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import NotFoundException
from app.infra.embedding_client import is_usable_dashscope_key
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store
from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.base import utc_now
from app.models.chat import ChatMessage, ChatSession
from app.schemas.session import (
    MessageCreate,
    MessageResponse,
    SessionCreate,
    SessionResponse,
    SessionUpdate,
    SessionWithMessagesResponse,
)
from app.utils.identifiers import parse_uuid_or_400
from app.utils.text_utils import estimate_token_count

RECENT_MESSAGES_CACHE_LIMIT = 20


def to_session_response(session: ChatSession, message_count: int = 0) -> SessionResponse:
    return SessionResponse(
        id=str(session.id),
        title=session.title or "新对话",
        session_type=session.session_type or "chat",
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=int(message_count or 0),
    )


def to_message_response(msg: ChatMessage) -> MessageResponse:
    return MessageResponse(
        id=str(msg.id),
        session_id=str(msg.session_id),
        role=msg.role,
        content=msg.content,
        thinking=msg.thinking,
        references_data=msg.references_data,
        image_results=msg.image_results,
        created_at=msg.created_at,
    )


def get_owned_session_or_404(db: Session, session_id: str | uuid.UUID, user_id: uuid.UUID) -> ChatSession:
    """查询会话并强制校验当前用户所有权（防水平越权 IDOR）"""
    session_uuid = session_id if isinstance(session_id, uuid.UUID) else parse_uuid_or_400(session_id, "会话ID")
    stmt = select(ChatSession).where(
        ChatSession.id == session_uuid,
        ChatSession.user_id == user_id,
    )
    session = db.execute(stmt).scalar_one_or_none()
    if session is None:
        raise NotFoundException("会话不存在")
    return session


def list_user_sessions(
    db: Session,
    user_id: uuid.UUID,
    limit: int = 50,
    offset: int = 0,
    session_type: Optional[str] = None,
) -> List[SessionResponse]:
    """
    单次 SQL 聚合查询当前用户的会话列表及每个会话的消息总数（零 N+1 查询）
    """
    stmt = (
        select(ChatSession, func.count(ChatMessage.id).label("msg_count"))
        .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.id)
        .where(ChatSession.user_id == user_id)
    )
    if session_type:
        stmt = stmt.where(ChatSession.session_type == session_type)

    stmt = (
        stmt.group_by(ChatSession.id)
        .order_by(ChatSession.updated_at.desc())
        .offset(offset)
        .limit(limit)
    )
    rows = db.execute(stmt).all()
    return [to_session_response(sess, count) for sess, count in rows]


def create_user_session(db: Session, user_id: uuid.UUID, data: SessionCreate) -> SessionResponse:
    """创建新会话"""
    title = (data.title or "").strip() or "新对话"
    session = ChatSession(
        user_id=user_id,
        title=title,
        session_type=data.session_type,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return to_session_response(session, 0)


def get_session_detail(db: Session, session_id: str, user_id: uuid.UUID) -> SessionWithMessagesResponse:
    """获取单个会话详情及按时间正序排列的消息列表"""
    session = get_owned_session_or_404(db, session_id, user_id)
    msg_stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.created_at.asc())
    )
    messages = list(db.execute(msg_stmt).scalars().all())
    return SessionWithMessagesResponse(
        id=str(session.id),
        title=session.title or "新对话",
        session_type=session.session_type or "chat",
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=len(messages),
        messages=[to_message_response(m) for m in messages],
    )


def update_session_title(
    db: Session,
    session_id: str,
    user_id: uuid.UUID,
    data: SessionUpdate,
) -> SessionResponse:
    """修改会话标题"""
    session = get_owned_session_or_404(db, session_id, user_id)
    session.title = data.title
    session.updated_at = utc_now()
    db.add(session)
    db.commit()
    db.refresh(session)

    count_stmt = select(func.count(ChatMessage.id)).where(ChatMessage.session_id == session.id)
    msg_count = db.execute(count_stmt).scalar() or 0
    return to_session_response(session, msg_count)


def delete_user_session(
    db: Session,
    session_id: str,
    user_id: uuid.UUID,
    cache: Optional[RedisCache] = None,
    milvus_store: Optional[MilvusVectorStore] = None,
) -> None:
    """删除会话，同时清理磁盘上的附件文件、临时附件 Milvus 向量与 Redis 短期记忆滑窗缓存"""
    session = get_owned_session_or_404(db, session_id, user_id)

    # 先清理会话关联的磁盘物理附件文件，并检查是否存在可能已写入向量的多切片附件
    has_vector_candidates = False
    for att in session.attachments:
        if (att.chunk_count or 0) > 1:
            has_vector_candidates = True
        if att.file_path and os.path.exists(att.file_path):
            try:
                os.remove(att.file_path)
            except OSError:
                pass

    target_session_uuid = session.id
    session_key = str(target_session_uuid)
    db.delete(session)
    db.commit()

    if milvus_store is not None or (
        has_vector_candidates and is_usable_dashscope_key(get_settings().dashscope_api_key)
    ):
        (milvus_store or get_milvus_store()).delete_attachments_by_session_id(target_session_uuid)

    redis_cache = cache or get_redis_cache()
    redis_cache.delete(f"session:recent:{session_key}")


def list_session_messages(
    db: Session,
    session_id: str,
    user_id: uuid.UUID,
    limit: int = 100,
    offset: int = 0,
) -> List[MessageResponse]:
    """分页获取会话消息列表"""
    session = get_owned_session_or_404(db, session_id, user_id)
    stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.created_at.asc())
        .offset(offset)
        .limit(limit)
    )
    messages = db.execute(stmt).scalars().all()
    return [to_message_response(m) for m in messages]


def append_session_message(
    db: Session,
    session_id: str,
    user_id: uuid.UUID,
    data: MessageCreate,
    cache: Optional[RedisCache] = None,
) -> MessageResponse:
    """
    向会话追加消息：
    1. 若是首条用户提问且标题仍为“新对话”，自动截取前 20 字生成语义标题；
    2. 持久化到 PostgreSQL 并刷新会话 updated_at；
    3. 同步推入 Redis 定长短期滑窗缓存，供后续 ReAct 对话快速读取上下文。
    """
    session = get_owned_session_or_404(db, session_id, user_id)

    message = ChatMessage(
        session_id=session.id,
        role=data.role,
        content=data.content,
        thinking=data.thinking,
        references_data=data.references_data,
        image_results=data.image_results,
    )
    db.add(message)

    session.updated_at = utc_now()
    if data.role == "user" and session.title == "新对话":
        cleaned = data.content.strip().replace("\n", " ")
        session.title = cleaned[:20] + ("..." if len(cleaned) > 20 else "")
    db.add(session)

    db.commit()
    db.refresh(message)

    # 同步写入 Redis 短期记忆滑窗（push_bounded_list 头插，最新消息在索引 0）
    redis_cache = cache or get_redis_cache()
    redis_cache.push_bounded_list(
        f"session:recent:{session.id}",
        {"role": message.role, "content": message.content},
        max_length=RECENT_MESSAGES_CACHE_LIMIT,
    )

    return to_message_response(message)


def get_prompt_history(
    db: Session,
    session_id: uuid.UUID,
    token_budget: int = 5000,
    max_turns: int = RECENT_MESSAGES_CACHE_LIMIT,
    cache: Optional[RedisCache] = None,
) -> List[Dict[str, str]]:
    """
    获取供大模型 Prompt 使用的最近历史消息（优先走 Redis 短期滑窗，未命中自动回源 PG），
    并按 token_budget 从近到远裁剪，保证不撑爆模型上下文窗口。
    """
    redis_cache = cache or get_redis_cache()
    cached_newest_first = redis_cache.get_list(f"session:recent:{session_id}", 0, max_turns - 1)

    if cached_newest_first:
        # Redis lpush 头插存储，因此索引 0 是最新消息
        candidates_newest_first = cached_newest_first
    else:
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(max_turns)
        )
        rows = db.execute(stmt).scalars().all()
        candidates_newest_first = [{"role": r.role, "content": r.content} for r in rows]

    selected_chronological: List[Dict[str, str]] = []
    used_tokens = 0
    for item in candidates_newest_first:
        content = item.get("content", "")
        cost = estimate_token_count(content)
        if selected_chronological and (used_tokens + cost > token_budget):
            break
        selected_chronological.append({"role": item["role"], "content": content})
        used_tokens += cost

    selected_chronological.reverse()
    return selected_chronological
