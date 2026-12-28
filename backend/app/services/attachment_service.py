"""
聊天附件安全存储与多格式真实文本解析服务 (AttachmentService)

解决原项目痛点：
1. 修复严重水平越权漏洞 (IDOR)：上传、查询、列表、删除全链路强制校验会话与用户归属；
2. 消除路径穿越与磁盘打爆隐患：清洗危险文件名 + 分块流式写入并校验 `max_upload_size_mb`；
3. 告别 Windows `/tmp` 硬编码：统一使用配置中心的 `upload_dir`；
4. 实装真实文档解析器（取代原项目的 `[PDF 文件]` 假占位符）：原生支持 TXT/MD/CSV/代码（含 UTF-8 与 GB18030 中文编码自适应）、PDF (`pypdf`)、Word (`python-docx`) 与 Excel (`openpyxl`) 文本抽取！
"""

import logging
import os
from pathlib import Path
import re
from typing import List, Optional, Set
import uuid

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import AppException, NotFoundException
from app.models.chat import ChatAttachment
from app.schemas.chat import AttachmentListResponse, AttachmentResponse
from app.services.session_service import get_owned_session_or_404, parse_uuid_or_400

logger = logging.getLogger("app.attachment")

TEXT_EXTENSIONS: Set[str] = {
    ".txt", ".md", ".html", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".xml", ".csv",
}
IMAGE_EXTENSIONS: Set[str] = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
}
DOCUMENT_EXTENSIONS: Set[str] = {
    ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt",
}
ALLOWED_EXTENSIONS: Set[str] = TEXT_EXTENSIONS | IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS

MAX_EXTRACTED_TEXT_CHARS = 50000
STREAM_CHUNK_BYTES = 64 * 1024


def sanitize_filename(raw_filename: Optional[str]) -> str:
    """剥离目录路径与危险字符，防止 `../../` 路径穿越攻击"""
    base = Path(raw_filename or "unnamed").name.strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base)
    return cleaned or "unnamed"


def get_file_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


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


def _read_plain_text_with_fallback(path: Path) -> str:
    """优先按 UTF-8 (含 BOM) 解码，失败则回退到 GB18030（兼容中文 Windows 导出的 CSV/TXT）"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_text_from_file(file_path: str | Path, original_filename: str) -> str:
    """从本地附件中提取真实文本内容，供大模型问答直接引用"""
    path = Path(file_path)
    ext = get_file_extension(original_filename)

    if ext in TEXT_EXTENSIONS:
        content = _read_plain_text_with_fallback(path)
    elif ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[第 {idx} 页]\n{page_text}")
        content = "\n\n".join(pages) if pages else f"[扫描件或无文本层 PDF: {original_filename}]"
    elif ext == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        content = "\n".join(parts) if parts else f"[空 Word 文档: {original_filename}]"
    elif ext == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(filename=str(path), read_only=True, data_only=True)
        sheet_blocks: List[str] = []
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows_str: List[str] = []
                for row in ws.iter_rows(max_row=200, values_only=True):
                    vals = ["" if v is None else str(v).strip() for v in row]
                    if any(vals):
                        rows_str.append(" | ".join(vals))
                if rows_str:
                    sheet_blocks.append(f"### 工作表: {sheet_name}\n" + "\n".join(rows_str))
        finally:
            wb.close()
        content = "\n\n".join(sheet_blocks) if sheet_blocks else f"[空 Excel 表格: {original_filename}]"
    elif ext in IMAGE_EXTENSIONS:
        content = f"[图片附件: {original_filename}]"
    else:
        content = f"[二进制文档附件: {original_filename}，建议转换为 PDF/DOCX/XLSX 获取全文解析]"

    if len(content) > MAX_EXTRACTED_TEXT_CHARS:
        content = content[:MAX_EXTRACTED_TEXT_CHARS] + "\n...[内容超长已截断]"
    return content


def process_attachment_task(
    attachment_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    """后台任务：提取附件正文并更新状态为 completed / failed"""
    with session_factory() as db:
        att = db.get(ChatAttachment, attachment_id)
        if att is None:
            return

        att.status = "processing"
        db.commit()

        try:
            extracted = extract_text_from_file(att.file_path, att.filename)
            att.content_text = extracted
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

    safe_name = sanitize_filename(upload_file.filename)
    ext = get_file_extension(safe_name)
    if ext not in ALLOWED_EXTENSIONS:
        raise AppException(
            f"不支持的文件类型: {ext or '未知'}",
            status_code=400,
            code="UNSUPPORTED_FILE_TYPE",
        )

    storage_dir = Path(cfg.upload_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)

    stored_name = f"{uuid.uuid4().hex}_{safe_name}"
    dest_path = storage_dir / stored_name
    max_bytes = cfg.max_upload_size_mb * 1024 * 1024
    written_bytes = 0

    try:
        with dest_path.open("wb") as out_f:
            while True:
                chunk = await upload_file.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                written_bytes += len(chunk)
                if written_bytes > max_bytes:
                    raise AppException(
                        f"文件体积超过上限 ({cfg.max_upload_size_mb} MB)",
                        status_code=413,
                        code="FILE_TOO_LARGE",
                    )
                out_f.write(chunk)
    except Exception:
        if dest_path.exists():
            try:
                dest_path.unlink()
            except OSError:
                pass
        raise

    attachment = ChatAttachment(
        session_id=session.id,
        user_id=user_id,
        filename=safe_name,
        file_type=ext.lstrip(".") or "unknown",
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
    # 校验所属会话归属权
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


def delete_owned_attachment(db: Session, attachment_id: str, user_id: uuid.UUID) -> None:
    """删除附件记录并同步移除磁盘文件"""
    att = get_owned_attachment_or_404(db, attachment_id, user_id)
    if att.file_path and os.path.exists(att.file_path):
        try:
            os.remove(att.file_path)
        except OSError:
            pass
    db.delete(att)
    db.commit()
