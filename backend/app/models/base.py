"""
SQLAlchemy 2.0 通用字段 Mixin 与跨方言类型定义

1. 使用带时区的 UTC 时间 (timezone.utc) 替代 Python 3.12+ 已弃用的 datetime.utcnow；
2. 集中提供跨方言的 `JsonVariant`（PG -> JSONB, SQLite -> JSON），解除模型模块间横向依赖。
"""

from datetime import datetime, timezone

from sqlalchemy import DateTime, JSON
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

# 跨数据库兼容的 JSONB 类型定义（PG -> JSONB, SQLite -> JSON）
JsonVariant = JSON().with_variant(JSONB(), "postgresql")


def utc_now() -> datetime:
    """生成带 UTC 时区的当前时间"""
    return datetime.now(timezone.utc)


class TimestampMixin:
    """通用创建时间与更新时间字段 Mixin"""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )
