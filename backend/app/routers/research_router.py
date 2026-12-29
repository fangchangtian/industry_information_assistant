"""LangGraph 多智能体深度研究、取消与检查点路由（全接口鉴权 + 多租户隔离）"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from app.agents.deep_research import DeepResearchGraph
from app.core.deps import get_current_user_required
from app.models.user import User
from app.schemas.research import (
    CancelResearchResponse,
    CheckpointListResponse,
    CheckpointResponse,
    ResearchRequest,
)
from app.services.checkpoint_service import CheckpointService, get_checkpoint_service

router = APIRouter(prefix="/research", tags=["Deep Research"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def get_research_graph() -> DeepResearchGraph:
    """研究图工厂（便于测试通过 dependency_overrides 注入隔离实例）"""
    return DeepResearchGraph()


@router.post("/stream")
async def stream_research(
    request: ResearchRequest,
    current_user: User = Depends(get_current_user_required),
    graph: DeepResearchGraph = Depends(get_research_graph),
) -> StreamingResponse:
    """启动深度研究任务并输出前端兼容的 SSE 事件流"""
    return StreamingResponse(
        graph.stream_research(
            query=request.query,
            session_id=request.session_id,
            user_id=str(current_user.id),
            search_web=request.get_search_web(),
            search_local=request.get_search_local(),
            kb_ids=request.kb_ids,
            allowed_kb=request.allowed_kb,
            max_iterations=request.max_iterations,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.get("/stream")
async def stream_research_get(
    query: str = Query(..., min_length=1, description="研究问题"),
    session_id: Optional[str] = Query(None),
    max_iterations: int = Query(3, ge=1, le=5),
    search_web: bool = Query(True),
    search_local: bool = Query(False),
    current_user: User = Depends(get_current_user_required),
    graph: DeepResearchGraph = Depends(get_research_graph),
) -> StreamingResponse:
    """兼容 GET 方式的深度研究 SSE 流式接口"""
    return StreamingResponse(
        graph.stream_research(
            query=query,
            session_id=session_id,
            user_id=str(current_user.id),
            search_web=search_web,
            search_local=search_local,
            max_iterations=max_iterations,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.post("/cancel/{session_id}", response_model=CancelResearchResponse)
async def cancel_research(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    checkpoint_service: CheckpointService = Depends(get_checkpoint_service),
) -> CancelResearchResponse:
    """向指定研究会话发送 Redis 取消信号"""
    checkpoint_service.request_cancel(session_id)
    return CancelResearchResponse(success=True, message="Research cancellation requested")


@router.get("/checkpoint/{session_id}", response_model=CheckpointResponse)
async def get_checkpoint(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    checkpoint_service: CheckpointService = Depends(get_checkpoint_service),
) -> CheckpointResponse:
    """获取当前用户指定会话的检查点元信息"""
    info = checkpoint_service.get_checkpoint_info(session_id, user_id=current_user.id)
    if info:
        return CheckpointResponse(success=True, checkpoint=info)
    return CheckpointResponse(success=False, message="No checkpoint found")


@router.get("/checkpoint/{session_id}/full", response_model=CheckpointResponse)
async def get_full_checkpoint(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    checkpoint_service: CheckpointService = Depends(get_checkpoint_service),
) -> CheckpointResponse:
    """获取当前用户指定会话的完整检查点（含 UI 状态与报告）"""
    full_data = checkpoint_service.load_full_checkpoint(session_id, user_id=current_user.id)
    if full_data:
        return CheckpointResponse(success=True, checkpoint=full_data)
    return CheckpointResponse(success=False, message="No checkpoint found")


@router.get("/checkpoints", response_model=CheckpointListResponse)
async def list_checkpoints(
    status_filter: Optional[str] = Query(None, alias="status", description="过滤状态"),
    limit: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user_required),
    checkpoint_service: CheckpointService = Depends(get_checkpoint_service),
) -> CheckpointListResponse:
    """列出当前用户的深度研究检查点"""
    checkpoints = checkpoint_service.list_checkpoints(
        user_id=current_user.id,
        status=status_filter,
        limit=limit,
    )
    return CheckpointListResponse(success=True, checkpoints=checkpoints, total=len(checkpoints))


@router.delete("/checkpoint/{session_id}", response_model=CancelResearchResponse)
async def delete_checkpoint(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    checkpoint_service: CheckpointService = Depends(get_checkpoint_service),
) -> CancelResearchResponse:
    """删除当前用户指定会话的检查点"""
    deleted = checkpoint_service.delete_checkpoint(session_id, user_id=current_user.id)
    if deleted:
        return CancelResearchResponse(success=True, message="Checkpoint deleted")
    return CancelResearchResponse(success=False, message="Checkpoint not found")


@router.post("/resume/{session_id}")
async def resume_research(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    checkpoint_service: CheckpointService = Depends(get_checkpoint_service),
    graph: DeepResearchGraph = Depends(get_research_graph),
) -> StreamingResponse:
    """从检查点保存的 phase 真正跳步恢复研究任务"""
    info = checkpoint_service.get_checkpoint_info(session_id, user_id=current_user.id)
    if not info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No checkpoint found for this session",
        )
    if info.get("status") == "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Research already completed",
        )

    return StreamingResponse(
        graph.stream_research(
            query=info.get("query", ""),
            session_id=session_id,
            user_id=str(current_user.id),
            resume=True,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
