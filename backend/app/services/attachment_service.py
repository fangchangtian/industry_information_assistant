"""
聊天附件安全存储与多格式真实文本解析服务 (AttachmentService)

重构亮点：
1. 修复严重水平越权漏洞 (IDOR)：上传、查询、列表、删除全链路强制校验会话与用户归属；
2. 文件安全校验、流式落盘与多格式正文解析均单向复用 `app.utils`，与 `rag_service` 共享同一套底座；
3. 后台任务采用同步 `def`（由 FastAPI 调度至线程池），不阻塞事件循环。
"""

import logging
import os
from pathlib import Path
from typing import Optional
import uuid

from fastapi import UploadFile
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundException
from app.infra.embedding_client import EmbeddingService, get_embedding_service, is_usable_dashscope_key
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store
from app.models.chat import ChatAttachment, ChatAttachmentChunk
from app.schemas.attachment import AttachmentListResponse, AttachmentResponse
from app.services.session_service import get_owned_session_or_404
from app.utils.document_parser import extract_text_from_file
from app.utils.file_utils import save_upload_file_stream
from app.utils.identifiers import parse_uuid_or_400
from app.utils.text_utils import estimate_token_count, split_text_semantically

logger = logging.getLogger("app.attachment")


def to_attachment_response(att: ChatAttachment) -> AttachmentResponse:
    return AttachmentResponse(
        id=str(att.id),
        session_id=str(att.session_id),
        message_id=str(att.message_id) if att.message_id else None,
        filename=att.filename,
        file_type=att.file_type,
        file_size=att.file_size,
        status=att.status,
        error_message=att.error_message,
        created_at=att.created_at,
    )


def process_attachment_task(
    attachment_id: uuid.UUID,
    session_factory: sessionmaker[Session],
    settings: Optional[Settings] = None,
    embedding_service: Optional[EmbeddingService] = None,
    milvus_store: Optional[MilvusVectorStore] = None,
) -> None:
    """后台任务：提取附件全文、构建会话级语义切片索引（PG + 可选 Milvus 向量）并更新状态"""
    cfg = settings or get_settings()
    embed_svc = embedding_service or get_embedding_service()
    vec_store = milvus_store or get_milvus_store()

    with session_factory() as db:
        att = db.get(ChatAttachment, attachment_id)
        if att is None:
            return

        att.status = "processing"
        db.commit()

        try:
            extracted = extract_text_from_file(att.file_path, att.filename)
            att.content_text = extracted

            # 幂等清理旧切片，重新按语义边界切分持久化至 PG（支撑双路混合检索与离线 BM25 兜底）
            db.execute(delete(ChatAttachmentChunk).where(ChatAttachmentChunk.attachment_id == att.id))
            text_chunks = split_text_semantically(
                extracted,
                chunk_size=cfg.rag_chunk_size,
                chunk_overlap=cfg.rag_chunk_overlap,
            )

            chunk_rows: List[ChatAttachmentChunk] = []
            if att.user_id is not None and text_chunks:
                for idx, chunk_text in enumerate(text_chunks):
                    row = ChatAttachmentChunk(
                        id=uuid.uuid4(),
                        attachment_id=att.id,
                        session_id=att.session_id,
                        user_id=att.user_id,
                        chunk_index=idx,
                        content=chunk_text,
                        token_count=estimate_token_count(chunk_text),
                    )
                    db.add(row)
                    chunk_rows.append(row)

                # 对多切片长附件自动执行批量向量化并写入隔离的临时附件向量集合（不可用时优雅跳过）
                if len(chunk_rows) > 1:
                    vectors = embed_svc.embed_texts([c.content for c in chunk_rows])
                    if vectors and len(vectors) == len(chunk_rows):
                        milvus_records = [
                            {
                                "id": str(c.id),
                                "user_id": str(c.user_id),
                                "session_id": str(c.session_id),
                                "attachment_id": str(c.attachment_id),
                                "filename": att.filename,
                                "chunk_index": c.chunk_index,
                                "content": c.content,
                                "vector": vec,
                            }
                            for c, vec in zip(chunk_rows, vectors)
                        ]
                        vec_store.insert_attachment_chunks(milvus_records)

            att.chunk_count = len(chunk_rows)
            att.status = "completed"
            att.error_message = None
        except Exception as exc:
            logger.exception("解析附件失败 (id=%s, file=%s): %s", attachment_id, att.filename, exc)
            att.status = "failed"
            att.error_message = str(exc)

        db.add(att)
        db.commit()


async def save_uploaded_attachment(
    db: Session,
    upload_file: UploadFile,
    session_id: str,
    user_id: uuid.UUID,
    settings: Optional[Settings] = None,
) -> ChatAttachment:
    """校验归属权、扩展名与文件体积上限，流式落盘并写入待处理记录"""
    cfg = settings or get_settings()
    session = get_owned_session_or_404(db, session_id, user_id)

    safe_name, file_type, dest_path, written_bytes = await save_upload_file_stream(
        upload_file=upload_file,
        dest_dir=Path(cfg.upload_dir),
        max_size_mb=cfg.max_upload_size_mb,
    )

    attachment = ChatAttachment(
        session_id=session.id,
        user_id=user_id,
        filename=safe_name,
        file_type=file_type,
        file_size=written_bytes,
        file_path=str(dest_path),
        status="pending",
    )
    db.add(attachment)
    db.commit()
    db.refresh(attachment)
    return attachment


def get_owned_attachment_or_404(db: Session, attachment_id: str, user_id: uuid.UUID) -> ChatAttachment:
    """获取单个附件并校验当前登录用户拥有其所属会话"""
    att_uuid = parse_uuid_or_400(attachment_id, "附件ID")
    att = db.get(ChatAttachment, att_uuid)
    if att is None:
        raise NotFoundException("附件不存在")
    get_owned_session_or_404(db, att.session_id, user_id)
    return att


def list_session_attachments(
    db: Session,
    session_id: str,
    user_id: uuid.UUID,
) -> AttachmentListResponse:
    """列出指定会话下的所有附件"""
    session = get_owned_session_or_404(db, session_id, user_id)
    stmt = (
        select(ChatAttachment)
        .where(ChatAttachment.session_id == session.id)
        .order_by(ChatAttachment.created_at.desc())
    )
    items = list(db.execute(stmt).scalars().all())
    return AttachmentListResponse(
        attachments=[to_attachment_response(a) for a in items],
        total=len(items),
    )


def delete_owned_attachment(
    db: Session,
    attachment_id: str,
    user_id: uuid.UUID,
    milvus_store: Optional[MilvusVectorStore] = None,
) -> None:
    """删除附件记录（级联删除 PG 切片）并同步移除磁盘文件与临时 Milvus 向量"""
    att = get_owned_attachment_or_404(db, attachment_id, user_id)
    if att.file_path and os.path.exists(att.file_path):
        try:
            os.remove(att.file_path)
        except OSError:
            pass
    target_att_id = att.id
    had_multi_chunks = (att.chunk_count or 0) > 1
    db.delete(att)
    db.commit()

    if milvus_store is not None or (
        had_multi_chunks and is_usable_dashscope_key(get_settings().dashscope_api_key)
    ):
        (milvus_store or get_milvus_store()).delete_by_attachment_id(target_att_id)
