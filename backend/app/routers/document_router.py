"""
向后兼容的快捷文档上传路由 (/documents/*)

兼容原项目 README 中的命令行测试方式 (`POST /documents/upload`)：
若当前用户尚未拥有同名默认知识库（如 `默认知识库`），自动为其创建并同步完成解析切片入库。
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.infra.database import get_db, get_session_factory
from app.core.deps import get_current_user_required
from app.models.knowledge import Document, KnowledgeBase
from app.models.user import User
from app.schemas.knowledge import KnowledgeBaseCreate
from app.infra.embedding_client import EmbeddingService, get_embedding_service
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store
from app.services.rag_service import (
    create_user_knowledge_base,
    process_kb_document_task,
    save_kb_document_upload,
)

router = APIRouter(prefix="/documents", tags=["Documents (Legacy Compat)"])


@router.post("/upload")
async def legacy_upload_document(
    file: UploadFile = File(...),
    kb_name: str = Query(default="默认政策知识库", description="目标知识库名称（不存在则自动创建）"),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    milvus_store: MilvusVectorStore = Depends(get_milvus_store),
) -> Dict[str, Any]:
    stmt = select(KnowledgeBase).where(
        KnowledgeBase.user_id == current_user.id,
        KnowledgeBase.name == kb_name.strip(),
    )
    kb = db.execute(stmt).scalar_one_or_none()
    if kb is None:
        kb_resp = create_user_knowledge_base(
            db=db,
            user_id=current_user.id,
            data=KnowledgeBaseCreate(name=kb_name.strip(), description="快捷上传自动创建的知识库"),
        )
        kb_id_str = kb_resp.id
    else:
        kb_id_str = str(kb.id)

    doc = await save_kb_document_upload(
        db=db,
        kb_id=kb_id_str,
        upload_file=file,
        user_id=current_user.id,
    )
    process_kb_document_task(
        document_id=doc.id,
        session_factory=get_session_factory(),
        embedding_service=embedding_service,
        milvus_store=milvus_store,
    )
    db.expire_all()
    refreshed = db.get(Document, doc.id)
    chunk_count = refreshed.chunk_count if refreshed else 0

    return {
        "status": "success",
        "document_id": str(doc.id),
        "knowledge_base_id": kb_id_str,
        "message": f"成功处理 {chunk_count} 个切片",
        "document_count": chunk_count,
    }
