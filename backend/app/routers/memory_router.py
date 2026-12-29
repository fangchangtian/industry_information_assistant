"""
长期记忆 API 路由 (/memories/*)

端点契约 100% 兼容现有前端 `frontend/src/api/memory.ts`：
- GET    /memories                 -> 分页获取当前用户长期记忆列表
- GET    /memories/context/{query} -> 拼装与 query 相关的历史记忆 Prompt 上下文
- POST   /memories/search          -> 向量 + 关系库双路高可用记忆检索
- POST   /memories/create          -> 从指定会话总结并提炼长期记忆
- GET    /memories/{memory_id}     -> 查看单条长期记忆详情
- DELETE /memories/{memory_id}     -> 删除长期记忆（同步尝试清理向量库）
"""

from typing import Dict, List

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.infra.database import get_db
from app.core.deps import get_current_user_required
from app.models.user import User
from app.schemas.memory import (
    CreateMemoryRequest,
    MemoryListResponse,
    MemoryResponse,
    MemorySearchRequest,
    MemorySearchResult,
)
from app.services.memory_service import (
    MemoryService,
    get_memory_service,
    to_memory_response,
)

router = APIRouter(prefix="/memories", tags=["Memories"])


@router.get("", response_model=MemoryListResponse)
async def get_memories(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryListResponse:
    return service.list_memories(db=db, user_id=current_user.id, limit=limit, offset=offset)


@router.get("/context/{query}", response_model=Dict[str, str])
async def get_memory_context(
    query: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: MemoryService = Depends(get_memory_service),
) -> Dict[str, str]:
    context = service.build_memory_context(
        db=db,
        user_id=current_user.id,
        current_query=query,
        max_memories=3,
    )
    return {"context": context}


@router.post("/search", response_model=List[MemorySearchResult])
async def search_memories(
    request: MemorySearchRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: MemoryService = Depends(get_memory_service),
) -> List[MemorySearchResult]:
    return service.search_memories(
        db=db,
        user_id=current_user.id,
        query=request.query,
        top_k=request.top_k,
    )


@router.post("/create", response_model=MemoryResponse)
async def create_memory(
    request: CreateMemoryRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    return service.create_memory_from_session(
        db=db,
        user_id=current_user.id,
        session_id=request.session_id,
    )


@router.get("/{memory_id}", response_model=MemoryResponse)
async def get_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    mem = service.get_owned_memory_or_404(db=db, memory_id=memory_id, user_id=current_user.id)
    return to_memory_response(mem)


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: MemoryService = Depends(get_memory_service),
) -> Response:
    service.delete_memory(db=db, memory_id=memory_id, user_id=current_user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
