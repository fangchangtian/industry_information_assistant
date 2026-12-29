"""
多源对话上下文装配器 (Context Assembler)

职责：
在 SSE 流开始前的**短生命周期数据库会话**中，一次性完成：
1. `session_id` 所有权校验（防水平越权 IDOR）与 Redis 短期滑窗历史读取；
2. 自动剔除前端提前落库的重复末尾 user 问题，避免大模型 Prompt 看到两次相同提问；
3. 按需注入当前用户的个性化长期记忆 (`[相关历史记忆]`)；
4. `attachment_ids` 强制附加 `user_id` 归属过滤后拼接已完成解析的附件正文。
"""

from dataclasses import dataclass, field
import logging
from typing import Dict, List, Optional
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.chat import ChatAttachment
from app.services.memory_service import MemoryService, get_memory_service
from app.services.session_service import get_owned_session_or_404, get_prompt_history

logger = logging.getLogger("app.agents.react.context")

MAX_SINGLE_ATTACHMENT_CHARS = 8000
MAX_TOTAL_ATTACHMENT_CHARS = 20000


@dataclass
class AssembledChatContext:
    """脱离 SQLAlchemy Session 后仍可安全跨异步流使用的纯内存上下文快照"""

    session_uuid: Optional[uuid.UUID] = None
    history_messages: List[Dict[str, str]] = field(default_factory=list)
    memory_context: str = ""
    attachment_context: str = ""
    attachment_filenames: List[str] = field(default_factory=list)
    user_question_already_persisted: bool = False


def _load_owned_attachments(
    db: Session,
    user_id: uuid.UUID,
    attachment_ids: Optional[List[str]],
) -> tuple[str, List[str]]:
    """严格限定 `user_id` 读取已完成解析的附件正文，彻底杜绝越权读取他人附件"""
    if not attachment_ids:
        return "", []

    parsed_uuids: List[uuid.UUID] = []
    for raw_id in attachment_ids:
        try:
            parsed_uuids.append(uuid.UUID(str(raw_id).strip()))
        except (ValueError, TypeError):
            continue

    if not parsed_uuids:
        return "", []

    stmt = (
        select(ChatAttachment)
        .where(
            ChatAttachment.id.in_(parsed_uuids),
            ChatAttachment.user_id == user_id,
            ChatAttachment.status == "completed",
        )
        .order_by(ChatAttachment.created_at.asc())
    )
    rows = list(db.execute(stmt).scalars().all())
    if not rows:
        return "", []

    blocks: List[str] = []
    filenames: List[str] = []
    total_chars = 0
    for att in rows:
        content = (att.content_text or "").strip()
        if not content:
            continue
        remaining = MAX_TOTAL_ATTACHMENT_CHARS - total_chars
        if remaining <= 0:
            break
        snippet = content[: min(MAX_SINGLE_ATTACHMENT_CHARS, remaining)]
        blocks.append(f"--- {att.filename} ---\n{snippet}")
        filenames.append(att.filename)
        total_chars += len(snippet)

    if not blocks:
        return "", []

    assembled = (
        "=== 用户上传的附件内容 ===\n"
        + "\n\n".join(blocks)
        + "\n=== 附件内容结束 ==="
    )
    return assembled, filenames


def assemble_chat_context(
    db: Session,
    user_id: uuid.UUID,
    question: str,
    session_id: Optional[str] = None,
    attachment_ids: Optional[List[str]] = None,
    redis_cache: Optional[RedisCache] = None,
    memory_service: Optional[MemoryService] = None,
) -> AssembledChatContext:
    """组装脱离 DB 连接的纯数据上下文快照"""
    cache = redis_cache or get_redis_cache()
    mem_svc = memory_service or get_memory_service()

    session_uuid: Optional[uuid.UUID] = None
    history_messages: List[Dict[str, str]] = []
    already_persisted = False

    if session_id:
        owned_session = get_owned_session_or_404(db, session_id, user_id)
        session_uuid = owned_session.id
        history = get_prompt_history(
            db=db,
            session_id=owned_session.id,
            token_budget=4000,
            cache=cache,
        )
        # 前端在调用 SSE 前会提前 POST /sessions/{id}/messages 落库 user 消息，此处自动去重末尾相同问题
        if (
            history
            and history[-1].get("role") == "user"
            and (history[-1].get("content") or "").strip() == question.strip()
        ):
            history = history[:-1]
            already_persisted = True
        history_messages = history

    memory_context = ""
    try:
        memory_context = mem_svc.build_memory_context(
            db=db,
            user_id=user_id,
            current_query=question,
            max_memories=3,
        )
    except Exception as exc:
        logger.warning("装配长期记忆失败，已平滑降级为空上下文: %s", exc)

    attachment_context, attachment_filenames = _load_owned_attachments(
        db=db,
        user_id=user_id,
        attachment_ids=attachment_ids,
    )

    return AssembledChatContext(
        session_uuid=session_uuid,
        history_messages=history_messages,
        memory_context=memory_context,
        attachment_context=attachment_context,
        attachment_filenames=attachment_filenames,
        user_question_already_persisted=already_persisted,
    )
