"""
跨领域文件安全校验与流式落盘工具

供 `attachment_service`（聊天附件）与 `rag_service`（知识库文档）共同单向复用，
彻底消除业务模块间的横向耦合与重复流式写入代码。
"""

from pathlib import Path
import re
from typing import Optional, Set, Tuple
import uuid

from fastapi import UploadFile

from app.core.exceptions import AppException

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

STREAM_CHUNK_BYTES = 64 * 1024


def sanitize_filename(raw_filename: Optional[str]) -> str:
    """剥离目录路径与危险字符，防止 `../../` 路径穿越攻击"""
    base = Path(raw_filename or "unnamed").name.strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base)
    return cleaned or "unnamed"


def get_file_extension(filename: str) -> str:
    """获取归一化小写扩展名"""
    return Path(filename).suffix.lower()


async def save_upload_file_stream(
    upload_file: UploadFile,
    dest_dir: Path,
    max_size_mb: int,
    allowed_extensions: Optional[Set[str]] = None,
) -> Tuple[str, str, Path, int]:
    """
    安全流式落盘上传文件：
    1. 清洗文件名防路径穿越；
    2. 校验扩展名白名单；
    3. 64KB 分块写入并强制校验体积上限（超限抛 413 并自动清理残余文件）。

    Returns:
        (safe_name, file_type, dest_path, written_bytes)
    """
    safe_name = sanitize_filename(upload_file.filename)
    ext = get_file_extension(safe_name)
    whitelist = allowed_extensions if allowed_extensions is not None else ALLOWED_EXTENSIONS
    if ext not in whitelist:
        raise AppException(
            f"不支持的文件类型: {ext or '未知'}",
            status_code=400,
            code="UNSUPPORTED_FILE_TYPE",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{uuid.uuid4().hex}_{safe_name}"
    max_bytes = max_size_mb * 1024 * 1024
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
                        f"文件体积超过上限 ({max_size_mb} MB)",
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

    return safe_name, ext.lstrip(".") or "unknown", dest_path, written_bytes
