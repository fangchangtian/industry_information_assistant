"""
会话与消息 API 路由 (/sessions/*)

端点契约 100% 兼容现有前端 `frontend/src/api/session.ts`：
- GET    /sessions                       -> 当前用户会话列表（单次聚合 SQL，零 N+1）
- POST   /sessions                       -> 创建新会话
- GET    /sessions/{session_id}          -> 获取会话详情（含消息列表）
- PUT    /sessions/{session_id}          -> 修改会话标题
- DELETE /sessions/{session_id}          -> 删除会话（级联清理消息、附件物理文件与 Redis 缓存）
- GET    /sessions/{session_id}/messages -> 分页获取会话消息
- POST   /sessions/{session_id}/messages -> 追加消息（首问自动生成标题 + 同步更新 Redis 短期窗口）
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.infra.database import get_db
from app.core.deps import get_current_user_required
from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.user import User
from app.schemas.session import (
    MessageCreate,
    MessageResponse,
    SessionCreate,
    SessionResponse,
    SessionUpdate,
    SessionWithMessagesResponse,
)
from app.services.session_service import (
    append_session_message,
    create_user_session,
    delete_user_session,
    get_session_detail,
    list_session_messages,
    list_user_sessions,
    update_session_title,
)

router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.get("", response_model=List[SessionResponse])
async def get_sessions(
    limit: int = Query(50, ge=1, le=100, description="返回条数上限"),
    offset: int = Query(0, ge=0, description="分页偏移量"),
    session_type: Optional[str] = Query(None, description="按会话类型过滤: chat / deepsearch"),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> List[SessionResponse]:
    return list_user_sessions(
        db=db,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
        session_type=session_type,
    )


@router.post("", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    session_data: SessionCreate,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> SessionResponse:
    return create_user_session(db=db, user_id=current_user.id, data=session_data)


@router.get("/{session_id}", response_model=SessionWithMessagesResponse)
async def get_session(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> SessionWithMessagesResponse:
    return get_session_detail(db=db, session_id=session_id, user_id=current_user.id)


@router.put("/{session_id}", response_model=SessionResponse)
async def update_session(
    session_id: str,
    session_data: SessionUpdate,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> SessionResponse:
    return update_session_title(
        db=db,
        session_id=session_id,
        user_id=current_user.id,
        data=session_data,
    )


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    cache: RedisCache = Depends(get_redis_cache),
) -> Response:
    delete_user_session(db=db, session_id=session_id, user_id=current_user.id, cache=cache)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{session_id}/messages", response_model=List[MessageResponse])
async def get_messages(
    session_id: str,
    limit: int = Query(100, ge=1, le=500, description="返回条数上限"),
    offset: int = Query(0, ge=0, description="分页偏移量"),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> List[MessageResponse]:
    return list_session_messages(
        db=db,
        session_id=session_id,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
    )


@router.post("/{session_id}/messages", response_model=MessageResponse, status_code=status.HTTP_201_CREATED)
async def add_message(
    session_id: str,
    message_data: MessageCreate,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    cache: RedisCache = Depends(get_redis_cache),
) -> MessageResponse:
    return append_session_message(
        db=db,
        session_id=session_id,
        user_id=current_user.id,
        data=message_data,
        cache=cache,
    )
