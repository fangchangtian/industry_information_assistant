"""
聊天附件 API 路由 (/attachments/*)

端点契约 100% 兼容现有前端 `frontend/src/api/session.ts`：
- POST   /attachments                     -> 上传文件并异步提取真实正文 (TXT/CSV/PDF/DOCX/XLSX)
- GET    /attachments/session/{session_id} -> 获取会话下所有附件（静态前缀声明在动态参数前）
- GET    /attachments/{attachment_id}     -> 获取单个附件状态与元数据
- DELETE /attachments/{attachment_id}     -> 删除附件记录与磁盘物理文件
"""

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.infra.database import get_db, get_session_factory
from app.core.deps import get_current_user_required
from app.models.user import User
from app.schemas.attachment import AttachmentListResponse, AttachmentResponse
from app.services.attachment_service import (
    delete_owned_attachment,
    get_owned_attachment_or_404,
    list_session_attachments,
    process_attachment_task,
    save_uploaded_attachment,
    to_attachment_response,
)

router = APIRouter(prefix="/attachments", tags=["Attachments"])


@router.post("", response_model=AttachmentResponse, status_code=status.HTTP_201_CREATED)
async def upload_attachment(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: str = Form(...),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> AttachmentResponse:
    attachment = await save_uploaded_attachment(
        db=db,
        upload_file=file,
        session_id=session_id,
        user_id=current_user.id,
    )
    background_tasks.add_task(
        process_attachment_task,
        attachment.id,
        get_session_factory(),
    )
    return to_attachment_response(attachment)


@router.get("/session/{session_id}", response_model=AttachmentListResponse)
async def get_session_attachments(
    session_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> AttachmentListResponse:
    return list_session_attachments(db=db, session_id=session_id, user_id=current_user.id)


@router.get("/{attachment_id}", response_model=AttachmentResponse)
async def get_attachment(
    attachment_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> AttachmentResponse:
    att = get_owned_attachment_or_404(db=db, attachment_id=attachment_id, user_id=current_user.id)
    return to_attachment_response(att)


@router.delete("/{attachment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_attachment(
    attachment_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> Response:
    delete_owned_attachment(db=db, attachment_id=attachment_id, user_id=current_user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
