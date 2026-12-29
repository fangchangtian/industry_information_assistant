"""跨领域标识符安全校验工具"""

import uuid

from app.core.exceptions import AppException


def parse_uuid_or_400(raw_id: str, label: str = "ID") -> uuid.UUID:
    """安全解析 UUID 字符串，格式非法时统一抛出 400 业务异常"""
    try:
        return uuid.UUID(str(raw_id))
    except (ValueError, TypeError):
        raise AppException(f"无效的{label}格式", status_code=400, code="INVALID_UUID")
