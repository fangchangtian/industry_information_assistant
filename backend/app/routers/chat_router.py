"""ReAct 智能对话与 SSE 流式网关路由（100% 兼容前端 /chat/* 协议）"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.agents.react import ReActChatController, assemble_chat_context
from app.core.deps import get_current_user_required
from app.infra.database import get_db
from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.user import User
from app.schemas.chat import (
    ChatRequest,
    ChatWithAttachmentsRequest,
    LegacySessionResponse,
)
from app.schemas.session import SessionCreate
from app.services.attachment_rag_service import (
    AttachmentRAGService,
    get_attachment_rag_service,
)
from app.services.memory_service import MemoryService, get_memory_service
from app.services.session_service import create_user_session

router = APIRouter(prefix="/chat", tags=["Chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def get_react_controller() -> ReActChatController:
    """控制器依赖工厂（便于单元测试通过 dependency_overrides 注入 Mock LLM / Fake Redis）"""
    return ReActChatController()


@router.post("/session", response_model=LegacySessionResponse)
async def create_legacy_chat_session(
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> LegacySessionResponse:
    """创建新聊天会话（真实写入 PostgreSQL，同时返回兼容前端旧版 /chat/session 的字段结构）"""
    sess = create_user_session(
        db=db,
        user_id=current_user.id,
        data=SessionCreate(title="新对话", session_type="chat"),
    )
    return LegacySessionResponse(
        session_id=sess.id,
        created_at=int(sess.created_at.timestamp()),
        updated_at=int(sess.updated_at.timestamp()),
        message_count=sess.message_count,
    )


@router.post("/completion")
async def chat_completion(
    request: ChatRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    redis_cache: RedisCache = Depends(get_redis_cache),
    memory_service: MemoryService = Depends(get_memory_service),
    controller: ReActChatController = Depends(get_react_controller),
) -> StreamingResponse:
    """
    ReAct 流式智能对话接口：
    1. 在流开始前的短会话中校验 `session_id` 所有权并装配历史、记忆；
    2. 进入 `StreamingResponse` 后不再占用请求级 DB 连接，每次工具调用使用独立短会话。
    """
    assembled_ctx = assemble_chat_context(
        db=db,
        user_id=current_user.id,
        question=request.question,
        session_id=request.session_id,
        attachment_ids=None,
        redis_cache=redis_cache,
        memory_service=memory_service,
    )
    return StreamingResponse(
        controller.stream_chat(
            user_id=current_user.id,
            request=request,
            assembled_ctx=assembled_ctx,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.post("/completion/v3")
async def chat_completion_with_attachments(
    request: ChatWithAttachmentsRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    redis_cache: RedisCache = Depends(get_redis_cache),
    memory_service: MemoryService = Depends(get_memory_service),
    attachment_rag_service: AttachmentRAGService = Depends(get_attachment_rag_service),
    controller: ReActChatController = Depends(get_react_controller),
) -> StreamingResponse:
    """带附件上下文的 ReAct 流式智能对话接口（强制校验附件 `user_id` 归属防 IDOR 越权）"""
    assembled_ctx = assemble_chat_context(
        db=db,
        user_id=current_user.id,
        question=request.question,
        session_id=request.session_id,
        attachment_ids=request.attachment_ids,
        redis_cache=redis_cache,
        memory_service=memory_service,
        attachment_rag_service=attachment_rag_service,
    )
    return StreamingResponse(
        controller.stream_chat(
            user_id=current_user.id,
            request=request,
            assembled_ctx=assembled_ctx,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
