"""
多源对话上下文装配器 (Context Assembler)

职责（纯粹编排层，不承载底层检索算法细节）：
在 SSE 流开始前的**短生命周期数据库会话**中，统一调度领域服务一次性完成：
1. `session_service`：`session_id` 所有权校验（防水平越权 IDOR）、Redis 短期滑窗历史读取及末尾预落库重复问题去重；
2. `memory_service`：按需注入当前用户的个性化长期记忆 (`[相关历史记忆]`)，异常时自动平滑降级；
3. `attachment_rag_service`：按需执行会话级临时附件公平预算分配与双路混合 RAG 检索（短附件全文直通 / 长附件精准片段召回），
   最终打包为脱离 ORM 连接的纯内存快照 `AssembledChatContext`。
"""

from dataclasses import dataclass, field
import logging
from typing import Dict, List, Optional
import uuid

from sqlalchemy.orm import Session

from app.infra.redis_client import RedisCache, get_redis_cache
from app.services.attachment_rag_service import (
    AttachmentContextResult,
    AttachmentRAGService,
    get_attachment_rag_service,
)
from app.services.memory_service import MemoryService, get_memory_service
from app.services.session_service import get_owned_session_or_404, get_prompt_history

logger = logging.getLogger("app.agents.react.context")


@dataclass
class AssembledChatContext:
    """脱离 SQLAlchemy Session 后仍可安全跨异步流使用的纯内存上下文快照"""

    session_uuid: Optional[uuid.UUID] = None
    history_messages: List[Dict[str, str]] = field(default_factory=list)
    memory_context: str = ""
    attachment_context: str = ""
    attachment_filenames: List[str] = field(default_factory=list)
    attachment_notices: List[str] = field(default_factory=list)
    user_question_already_persisted: bool = False


def assemble_chat_context(
    db: Session,
    user_id: uuid.UUID,
    question: str,
    session_id: Optional[str] = None,
    attachment_ids: Optional[List[str]] = None,
    redis_cache: Optional[RedisCache] = None,
    memory_service: Optional[MemoryService] = None,
    attachment_rag_service: Optional[AttachmentRAGService] = None,
) -> AssembledChatContext:
    """统一编排短期对话历史、长期记忆与会话级附件 RAG，组装脱离 DB 连接的纯数据快照"""
    cache = redis_cache or get_redis_cache()
    mem_svc = memory_service or get_memory_service()
    att_rag_svc = attachment_rag_service or get_attachment_rag_service()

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

    return AssembledChatContext(
        session_uuid=session_uuid,
        history_messages=history_messages,
        memory_context=memory_context,
        attachment_context=att_result.context_text,
        attachment_filenames=att_result.filenames,
        attachment_notices=att_result.notices,
        user_question_already_persisted=already_persisted,
    )
