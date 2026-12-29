"""
FastAPI 应用组装工厂与生命周期管理

第 1 关工程底座核心职责：
1. 采用工厂函数 `create_app()` 创建应用，支持生产运行与单元测试灵活隔离；
2. 在 `lifespan` 中输出脱敏配置快照，尝试自举隔离数据库（中间件未启动时打印告警而不直接崩溃）；
3. 挂载 CORS 与纯 ASGI `RequestTraceMiddleware`（对 SSE 零阻塞）；
4. 提供 `/health` (存活探针) 与 `/health/ready` (深度就绪探针，实时返回 PG 与 Redis 状态及延迟)。
"""

from contextlib import asynccontextmanager
import logging
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import RequestTraceMiddleware, setup_logging
from app.infra.database import check_db_health, ensure_isolated_database_exists, reset_db_engine
from app.infra.milvus_store import get_milvus_store
from app.infra.redis_client import get_redis_cache
from app.routers.attachment_router import router as attachment_router
from app.routers.auth_router import router as auth_router
from app.routers.chat_router import router as chat_router
from app.routers.database_router import router as database_router
from app.routers.document_router import router as document_router
from app.routers.knowledge_router import router as knowledge_router
from app.routers.memory_router import router as memory_router
from app.routers.news_router import router as news_router
from app.routers.research_router import router as research_router
from app.routers.search_router import router as search_router
from app.routers.session_router import router as session_router
from app.services.database_service import seed_industry_database_if_empty
from app.services.news_service import seed_news_and_bidding_if_empty
from app.services.scheduler_service import get_scheduler_service

logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """应用启动与优雅停机生命周期"""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger.info("应用启动配置快照: %s", settings.masked_summary())

    # 尝试自举隔离数据库（若本地 Docker 尚未启动，仅告警不阻断进程启动，方便通过 /health/ready 诊断）
    try:
        ensure_isolated_database_exists(settings)
        seed_info = seed_industry_database_if_empty()
        news_seed_info = seed_news_and_bidding_if_empty()
        logger.info(
            "数据库就绪检查完成 (db=%s, industry_seed=%s, news_seed=%s)",
            settings.postgres_db,
            seed_info,
            news_seed_info,
        )
    except Exception as exc:
        logger.warning(
            "启动阶段未能连接 PostgreSQL (%s)，请确认 Docker 容器已启动并通过 /health/ready 检查状态",
            exc,
        )

    scheduler = get_scheduler_service()
    if settings.enable_scheduler:
        scheduler.start()

    yield

    logger.info("应用正在优雅关闭，停止定时调度器并释放数据库连接池...")
    await scheduler.astop()
    reset_db_engine(None)


def create_app() -> FastAPI:
    """构建并配置 FastAPI 实例"""
    settings = get_settings()
    setup_logging(settings.log_level)

    application = FastAPI(
        title=settings.app_name,
        description="基于高并发高可用 Agent 工程化底座重构的行业信息助手 API",
        version=settings.app_version,
        lifespan=lifespan,
    )

    # 跨域中间件（兼容本地 Vite 前端联调）
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )

    # 纯 ASGI 链路追踪中间件
    application.add_middleware(RequestTraceMiddleware)

    # 全局统一异常处理器
    register_exception_handlers(application)

    # ==================== 挂载业务路由 ====================
    application.include_router(auth_router)
    application.include_router(chat_router)
    application.include_router(session_router)
    application.include_router(attachment_router)
    application.include_router(memory_router)
    application.include_router(knowledge_router)
    application.include_router(document_router)
    application.include_router(database_router)
    application.include_router(search_router)
    application.include_router(research_router)
    application.include_router(news_router)

    # ==================== 基础健康检查端点 ====================
    @application.get("/health", tags=["System"])
    async def liveness_probe() -> Dict[str, Any]:
        """轻量存活探针 (Liveness Probe)"""
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": settings.app_version,
        }

    @application.get("/health/ready", tags=["System"])
    async def readiness_probe() -> Dict[str, Any]:
        """深度就绪探针 (Readiness Probe)：实时检测 PostgreSQL、Redis 与 Milvus 连通性"""
        db_ok, db_ms, db_msg = check_db_health()
        redis_ok, redis_ms, redis_msg = get_redis_cache().check_health()
        milvus_ok, milvus_ms, milvus_msg = get_milvus_store().check_health()

        overall = "ok" if (db_ok and redis_ok) else "degraded"
        return {
            "status": overall,
            "components": {
                "postgres": {
                    "status": "up" if db_ok else "down",
                    "database": settings.postgres_db,
                    "latency_ms": db_ms,
                    "message": db_msg,
                },
                "redis": {
                    "status": "up" if redis_ok else "down",
                    "key_prefix": settings.redis_key_prefix,
                    "latency_ms": redis_ms,
                    "message": redis_msg,
                },
                "milvus": {
                    "status": "up" if milvus_ok else "down",
                    "collection_prefix": settings.milvus_collection_prefix,
                    "latency_ms": milvus_ms,
                    "message": milvus_msg,
                },
            },
        }

    @application.get("/hello", tags=["System"])
    async def hello_world() -> Dict[str, str]:
        """兼容原项目的连通性验证端点"""
        return {
            "status": "success",
            "message": "Hello World! The rebuilt API foundation is working correctly.",
        }

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=_settings.app_port,
        reload=(_settings.app_env == "development"),
    )
