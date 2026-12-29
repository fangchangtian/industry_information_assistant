"""
共享自动化测试底座 (pytest fixtures & reusable helpers)

集中管理内存 SQLite 引擎、内存 Redis 模拟器与用户注册鉴权工具，
彻底消除各关卡测试文件中的重复样板代码。
"""

from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, get_settings
from app.infra.database import Base, reset_db_engine
from app.infra.redis_client import RedisCache


class InMemoryRedisMock:
    """轻量内存 Redis 模拟器（支持 KV / exists / delete 与 List pipeline）"""

    def __init__(self) -> None:
        self.kv_store: Dict[str, str] = {}
        self.list_store: Dict[str, List[str]] = {}
        self.client = MagicMock()

        self.client.setex.side_effect = lambda k, ttl, v: self.kv_store.__setitem__(k, v)
        self.client.get.side_effect = lambda k: self.kv_store.get(k)
        self.client.exists.side_effect = lambda k: 1 if k in self.kv_store else 0
        self.client.ping.return_value = True

        def _delete(k: str) -> None:
            self.kv_store.pop(k, None)
            self.list_store.pop(k, None)

        self.client.delete.side_effect = _delete
        self.client.lrange.side_effect = (
            lambda k, s, e: self.list_store.get(k, [])[s : (None if e == -1 else e + 1)]
        )

        parent = self

        class _FakePipeline:
            def __init__(self) -> None:
                self.ops: List[Tuple[str, str, object]] = []

            def lpush(self, k: str, v: str):
                self.ops.append(("lpush", k, v))
                return self

            def ltrim(self, k: str, s: int, e: int):
                self.ops.append(("ltrim", k, (s, e)))
                return self

            def execute(self):
                for op, key, val in self.ops:
                    if op == "lpush":
                        parent.list_store.setdefault(key, []).insert(0, str(val))
                    elif op == "ltrim":
                        s, e = val  # type: ignore[misc]
                        parent.list_store[key] = parent.list_store.get(key, [])[s : e + 1]
                self.ops.clear()
                return []

        self.client.pipeline.side_effect = _FakePipeline


def create_fake_redis_cache(settings: Optional[Settings] = None) -> Tuple[RedisCache, InMemoryRedisMock]:
    """创建带内存后端的 RedisCache 实例及底层模拟对象（供测试断言 Key 前缀与状态）"""
    mock_backend = InMemoryRedisMock()
    cache = RedisCache(settings=settings or get_settings(), client=mock_backend.client)
    return cache, mock_backend


def create_sqlite_test_engine() -> Tuple[Engine, sessionmaker[Session]]:
    """初始化内存 SQLite 引擎、替换全局引擎并自动创建全部已注册表"""
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    reset_db_engine(sqlite_engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=sqlite_engine)
    session_factory = sessionmaker(
        bind=sqlite_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    return sqlite_engine, session_factory


def register_and_auth_headers(
    client: TestClient,
    username: str,
    email_domain: str = "test.ai",
    password: str = "password123",
) -> Dict[str, str]:
    """注册测试账号并返回可直接使用的 Bearer 鉴权请求头"""
    resp = client.post(
        "/auth/register",
        json={
            "username": username,
            "email": f"{username}@{email_domain}",
            "password": password,
        },
    )
    assert resp.status_code == 201, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}
