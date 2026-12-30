"""
SQLAlchemy 2.0 数据库引擎、连接池管理与隔离库自举

解决原项目痛点：
1. 不再在模块 import 顶层直接连接数据库与建表，防止中间件未就绪或单元测试时直接崩溃；
2. 显式配置高并发连接池参数 (pool_size / max_overflow / pool_pre_ping / pool_recycle)；
3. 自动检测并按需创建独立数据库 `industry_assistant_rebuild` 及 `uuid-ossp` 扩展，安全隔离原项目数据；
4. 原生兼容 SQLite URL，让本地单元测试无需外部数据库也能毫秒级运行。
"""

import logging
import re
import time
from typing import Generator, Optional, Tuple

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import Settings, get_settings

logger = logging.getLogger("app.database")


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 声明式 ORM 基类"""


# 可以为 None 为懒加载提供基础
_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None


# 负责如何创建引擎
def build_engine(settings: Optional[Settings] = None) -> Engine:
    """根据配置构建 SQLAlchemy Engine"""
    cfg = settings or get_settings()  # 如果外部传入了配置对象，就使用外部配置，否则获取系统默认配置。
    # postgresql+psycopg2://user:password@localhost:5432/mydb，SQLAlchemy 根据这个 URL 判断应该使用哪种数据库方言和驱动程序。
    url = cfg.sqlalchemy_database_url  # 获取数据库连接地址，包含数据库类型、驱动程序、认证信息以及服务器地址等信息

    # 判断当前配置使用的是否为 SQLite 数据库。
    if url.startswith("sqlite"):
        return create_engine(
            url,
            # 解除限制，允许同一个数据库连接在不同线程中使用。
            connect_args={"check_same_thread": False},  # 解除 SQLite 的线程限制，connect_args 用于向底层数据库驱动传递连接参数。
        )

    # 针对 PostgreSQL 创建 Engine
    return create_engine(
        url,
        pool_size=cfg.db_pool_size,  # 连接池常驻容量，操作结束并释放连接后，连接被归还到连接池，而不是直接断开。
        max_overflow=cfg.db_max_overflow,  # 额外连接容量，在常规连接全部被占用时，连接池最多可以额外创建 max_overflow 个连接。
        pool_pre_ping=True,  # 开启这个参数后，SQLAlchemy 在从连接池取出连接时，会先检查连接是否有效。
        pool_recycle=cfg.db_pool_recycle,  # 表示当连接的存活时间超过规定时间，下次从连接池取出该连接时，将关闭旧连接并建立新连接。
        connect_args={"connect_timeout": cfg.db_connect_timeout},  # 连接超时
    )


# 负责何时创建引擎
def get_engine() -> Engine:
    """懒加载获取全局数据库引擎"""
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """懒加载获取 Session 工厂"""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),  # 将 Session 工厂与数据库 Engine 绑定。
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _session_factory


def reset_db_engine(custom_engine: Optional[Engine] = None) -> None:
    """重置或替换全局引擎（供测试注入内存库或生命周期关闭使用）"""
    global _engine, _session_factory
    if _engine is not None and custom_engine is None:
        _engine.dispose()
    _engine = custom_engine
    _session_factory = (
        sessionmaker(bind=custom_engine, autocommit=False, autoflush=False, expire_on_commit=False)
        if custom_engine is not None
        else None
    )


def ensure_isolated_database_exists(settings: Optional[Settings] = None) -> bool:
    """
    若使用的是 PostgreSQL，自动检查目标隔离库（如 industry_assistant_rebuild）是否存在，
    不存在则连接默认维护库自动创建，并开启 uuid-ossp 扩展。
    """
    from app.infra.message_schema import upgrade_message_schema

    cfg = settings or get_settings()
    if (_engine is not None and str(_engine.url).startswith("sqlite")) or cfg.sqlalchemy_database_url.startswith("sqlite"):
        import app.models  # noqa: F401

        upgrade_message_schema(get_engine())
        Base.metadata.create_all(bind=get_engine())
        return True

    db_name = cfg.postgres_db
    if not re.fullmatch(r"[A-Za-z0-9_]+", db_name):
        raise ValueError(f"非法的数据库名称: {db_name}")

    admin_engine = create_engine(
        cfg.sqlalchemy_admin_url,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": cfg.db_connect_timeout},
    )
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": db_name},
            ).scalar()
            if not exists:
                logger.info("检测到隔离数据库 [%s] 不存在，正在自动创建...", db_name)
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
                logger.info("隔离数据库 [%s] 创建成功", db_name)
    finally:
        admin_engine.dispose()

    # 确保所有 ORM 模型已加载注册，并在目标库启用 uuid-ossp 扩展与建表
    import app.models  # noqa: F401

    target_engine = get_engine()
    with target_engine.begin() as conn:
        conn.execute(text('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"'))
    upgrade_message_schema(target_engine)
    Base.metadata.create_all(bind=target_engine)
    return True


def check_db_health() -> Tuple[bool, float, str]:
    """探测数据库连通性与响应延迟 (ok, latency_ms, message)"""
    start = time.perf_counter()
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return True, latency_ms, "connected"
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return False, latency_ms, str(exc)


def get_db() -> Generator[Session, None, None]:
    """FastAPI 路由层数据库会话依赖注入"""
    session_local = get_session_factory()
    db = session_local()
    try:
        yield db
    finally:
        db.close()
