"""
用户 ORM 模型 (SQLAlchemy 2.0 强类型写法)

重构亮点：
1. 采用 Mapped[...] + mapped_column(...)，IDE 与类型检查器可精准推导属性类型；
2. 使用 sqlalchemy.Uuid(as_uuid=True) 替代 postgresql 专属方言 UUID，兼顾 PG 原生性能与 SQLite 内存单测；
3. 按关卡解耦模型关系，不在第 2 关硬编码尚未创建的表关系，避免 Mapper 初始化耦合崩溃。
"""

import uuid

from sqlalchemy import Boolean, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

#Base（继承自 DeclarativeBase）：把 User 注册为一张真正的数据库表，驱动 SQLAlchemy 的声明式元类去扫描所有字段。
from app.infra.database import Base
#（普通 Python 类，没有继承 Base，也没有 __tablename__）：只负责贡献公共字段，自己不会单独在数据库里生成一张表。
from app.models.base import TimestampMixin  


class User(Base, TimestampMixin):
    """系统用户表 (`users`)"""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    username: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False,
        index=True,
    )
    email: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
        index=True,
    )
    hashed_password: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )
    is_superuser: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
