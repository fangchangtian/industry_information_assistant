from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional
import uuid

from sqlalchemy.orm import Session

from app.infra.redis_client import RedisCache, get_redis_cache
from app.services.attachment_rag_service import (
    AttachmentContextResult,
    AttachmentRAGService,
    get_attachment_rag_service,
)
from app.services.memory_service import MemoryService, get_memory_service
from app.services.session_service import get_owned_session_or_404

if TYPE_CHECKING:
    from app.agents.react.state import AgentState
from app.context.state_manager import load_for_question

logger = logging.getLogger(__name__)


def assemble_chat_context(
    db: Session,
    user_id: uuid.UUID,
    question: str,
    session_id: Optional[str] = None,
    attachment_ids: Optional[List[str]] = None,
    redis_cache: Optional[RedisCache] = None,
    memory_service: Optional[MemoryService] = None,
    attachment_rag_service: Optional[AttachmentRAGService] = None,
) -> AgentState:
    """统一编排短期对话历史、长期记忆与会话级附件 RAG，组装脱离 DB 连接的纯数据快照"""
    from app.agents.react.state import AgentState

    cache = redis_cache or get_redis_cache()
    mem_svc = memory_service or get_memory_service()
    att_rag_svc = attachment_rag_service or get_attachment_rag_service()

    session_uuid: Optional[uuid.UUID] = None
    history_messages: List[Dict[str, str]] = []
    conversation = None
    already_persisted = False

    if session_id:
        owned_session = get_owned_session_or_404(db, session_id, user_id)
        session_uuid = owned_session.id
        conversation, already_persisted = load_for_question(db, session_uuid, cache, question)
        history_messages = [m.prompt() for m in conversation.messages]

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

    att_result = AttachmentContextResult()
    if attachment_ids:
        try:
            att_result = att_rag_svc.build_attachment_context(
                db=db,
                user_id=user_id,
                attachment_ids=attachment_ids,
                current_query=question,
            )
        except Exception as exc:
            logger.warning("装配会话级附件上下文失败，已平滑降级为空附件上下文: %s", exc)

    return AgentState(
        conversation=conversation,
        session_uuid=session_uuid,
        history_messages=history_messages,
        memory_context=memory_context,
        attachment_context=att_result.context_text,
        attachment_filenames=att_result.filenames,
        attachment_notices=att_result.notices,
        user_question_already_persisted=already_persisted,
    )
