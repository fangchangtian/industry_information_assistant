"""
数据库 ORM 模型层的公共时间戳字段混入（Mixin）模块，
主要作用是为系统中所有数据表提供统一的、符合现代 Python 与 SQLAlchemy 2.0 规范的时间字段复能力。
"""

#公共时间戳字段混入（Mixin）模块
from datetime import datetime, timezone

from sqlalchemy import DateTime
from sqlalchemy.orm import Mapped, mapped_column

#生成带 UTC 时区信息（timezone-aware）的当前时间。
def utc_now() -> datetime:
    """生成带 UTC 时区的当前时间"""
    return datetime.now(timezone.utc)

#混入类
#统一封装了业务表最常见的两个审计字段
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
