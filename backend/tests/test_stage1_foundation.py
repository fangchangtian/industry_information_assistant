"""
第 1 关自动化验收测试：工程底座与统一配置中心

验收点：
1. 强类型配置加载与敏感信息脱敏（防止密码/Key 明文泄露）；
2. Request-ID 追踪头自动生成、透传与耗时统计头 (`X-Request-ID`, `X-Process-Time-Ms`)；
3. 统一业务异常拦截（既兼容前端 `detail` 字段，又携带 `code` 与 `request_id`）；
4. SQLAlchemy 2.0 引擎与会话依赖注入；
5. Redis 命名空间隔离 (`rebuild:` 前缀) 与断连优雅降级（不抛未捕获异常阻断主流程）；
6. `/health` 与 `/health/ready` 探针契约校验（含 `postgres`, `redis`, `milvus`）。
"""

from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import Settings
from app.core.exceptions import NotFoundException
from app.infra.database import check_db_health, get_db, reset_db_engine
from app.infra.redis_client import RedisCache
from app.main import create_app
from tests.conftest import create_fake_redis_cache, create_sqlite_test_engine


def test_settings_masking_and_urls() -> None:
    """验证配置中心 URL 组装与密钥脱敏安全性"""
    cfg = Settings(
        postgres_user="postgres",
        postgres_password="my@complex:password123",
        postgres_host="127.0.0.1",
        postgres_port=5432,
        postgres_db="industry_assistant_rebuild",
        dashscope_api_key="sk-abcdef1234567890",
    )
    assert "my%40complex%3Apassword123" in cfg.sqlalchemy_database_url
    assert cfg.sqlalchemy_database_url.endswith("/industry_assistant_rebuild")
    assert cfg.sqlalchemy_admin_url.endswith("/postgres")

    summary_str = str(cfg.masked_summary())
    assert "sk-abcdef1234567890" not in summary_str
    assert "my@complex:password123" not in summary_str
    assert "sk-a...890" in summary_str


def test_request_trace_and_exception_contract() -> None:
    """验证纯 ASGI 追踪中间件与统一异常响应格式"""
    test_app = create_app()

    @test_app.get("/_test/not-found")
    async def trigger_not_found():
        raise NotFoundException("测试文档不存在")

    with TestClient(test_app, raise_server_exceptions=False) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert "x-request-id" in resp.headers
        assert "x-process-time-ms" in resp.headers

        custom_req_id = "trace-stage1-001"
        err_resp = client.get("/_test/not-found", headers={"X-Request-ID": custom_req_id})
        assert err_resp.status_code == 404
        assert err_resp.headers["x-request-id"] == custom_req_id
        body = err_resp.json()
        assert body["detail"] == "测试文档不存在"
        assert body["code"] == "NOT_FOUND"
        assert body["request_id"] == custom_req_id


def test_database_engine_and_session_dependency() -> None:
    """验证 SQLAlchemy 2.0 引擎切换、健康检查与 get_db 依赖"""
    create_sqlite_test_engine()
    try:
        ok, latency_ms, msg = check_db_health()
        assert ok is True
        assert latency_ms >= 0
        assert msg == "connected"

        gen = get_db()
        session = next(gen)
        val = session.execute(text("SELECT 42")).scalar()
        assert val == 42
        try:
            next(gen)
        except StopIteration:
            pass
    finally:
        reset_db_engine(None)


def test_redis_namespace_isolation_and_graceful_fallback() -> None:
    """验证 Redis 键前缀隔离与故障降级高可用特性"""
    cfg = Settings(redis_key_prefix="rebuild:")
    cache, mock_backend = create_fake_redis_cache(settings=cfg)

    assert cache.set("session:u1", {"name": "Alice"}, expire=60) is True
    assert "rebuild:session:u1" in mock_backend.kv_store
    assert "session:u1" not in mock_backend.kv_store
    assert cache.get("session:u1") == {"name": "Alice"}

    broken_client = MagicMock()
    broken_client.get.side_effect = ConnectionError("Redis connection refused")
    broken_client.setex.side_effect = ConnectionError("Redis connection refused")

    broken_cache = RedisCache(settings=cfg, client=broken_client)
    assert broken_cache.get("session:u1") is None
    assert broken_cache.set("session:u1", {"a": 1}) is False


def test_readiness_probe_structure(monkeypatch) -> None:
    """验证 /health/ready 深度就绪探针返回结构（含 postgres / redis / milvus）"""
    create_sqlite_test_engine()
    fake_cache, _ = create_fake_redis_cache(Settings(redis_key_prefix="rebuild:"))
    fake_milvus = MagicMock()
    fake_milvus.check_health.return_value = (True, 1.2, "connected")

    monkeypatch.setattr("app.main.get_redis_cache", lambda: fake_cache)
    monkeypatch.setattr("app.main.get_milvus_store", lambda: fake_milvus)

    try:
        test_app = create_app()
        with TestClient(test_app) as client:
            resp = client.get("/health/ready")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert "postgres" in data["components"]
            assert "redis" in data["components"]
            assert "milvus" in data["components"]
            assert data["components"]["postgres"]["database"] == "industry_assistant_rebuild"
            assert data["components"]["redis"]["key_prefix"] == "rebuild:"
            assert data["components"]["milvus"]["collection_prefix"] == "rebuild_"
    finally:
        reset_db_engine(None)
