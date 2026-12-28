"""
第 2 关自动化验收测试：用户认证与安全体系

验收点：
1. 原生 Bcrypt 密码哈希、验证与 >72 字节输入防崩溃保护；
2. 注册链路：返回 201 + JWT + 脱敏用户信息，自动做用户名去空格、邮箱小写归一化；
3. 唯一性约束：重复用户名、重复邮箱（含不同大小写变体）均准确拦截并返回 400 + 前端兼容 `detail`；
4. 多标识登录链路：支持【用户名登录】、【邮箱登录】、【OAuth2 表单登录 (/auth/token)】；
5. 安全防线：密码错误返回 401、账号被禁用返回 403、伪造非 UUID sub 的 Token 返回 401（绝不爆 500 DataError）；
6. 密码修改与服务端 Token 吊销黑名单：登出或改密后，原 Token 立即失效（返回 401）。
"""

from typing import Dict, Generator
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.core.database import Base, get_db, reset_db_engine
from app.core.exceptions import AppException
from app.core.redis_client import RedisCache, get_redis_cache
from app.core.security import create_access_token, hash_password, verify_password
from app.main import create_app
from app.models.user import User


@pytest.fixture()
def auth_test_env() -> Generator[tuple[TestClient, sessionmaker], None, None]:
    """构建带独立内存 SQLite + 内存模拟 Redis 的测试环境"""
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    reset_db_engine(sqlite_engine)
    Base.metadata.create_all(bind=sqlite_engine)
    session_factory = sessionmaker(bind=sqlite_engine, autocommit=False, autoflush=False, expire_on_commit=False)

    # 使用内存字典模拟 Redis，以完整测试 JTI 服务端 Token 吊销黑名单
    redis_store: Dict[str, str] = {}
    mock_redis_raw = MagicMock()
    mock_redis_raw.setex.side_effect = lambda k, ttl, v: redis_store.__setitem__(k, v)
    mock_redis_raw.get.side_effect = lambda k: redis_store.get(k)
    mock_redis_raw.exists.side_effect = lambda k: 1 if k in redis_store else 0
    fake_cache = RedisCache(settings=Settings(redis_key_prefix="rebuild:"), client=mock_redis_raw)

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, session_factory

    reset_db_engine(None)


def test_bcrypt_password_security_and_72_byte_guard() -> None:
    """验证密码哈希匹配与超长 72 字节输入防御"""
    hashed = hash_password("StrongPass#2026")
    assert hashed != "StrongPass#2026"
    assert verify_password("StrongPass#2026", hashed) is True
    assert verify_password("WrongPass", hashed) is False

    # 超过 72 字节（如 30 个中文字符 = 90 UTF-8 字节）时应优雅抛 400 业务异常而非底层 ValueError 500
    overlong_pwd = "密" * 30
    with pytest.raises(AppException) as exc_info:
        hash_password(overlong_pwd)
    assert exc_info.value.status_code == 400
    assert verify_password(overlong_pwd, hashed) is False


def test_register_normalization_and_uniqueness(auth_test_env) -> None:
    """验证注册成功契约、大小写/空格清洗及重复拦截"""
    client, _ = auth_test_env

    resp = client.post(
        "/auth/register",
        json={
            "username": "  alice_agent  ",
            "email": "Alice.Agent@Example.COM",
            "password": "password123",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["user"]["username"] == "alice_agent"
    assert body["user"]["email"] == "alice.agent@example.com"
    assert body["user"]["is_active"] is True
    assert "hashed_password" not in body["user"]
    # 确保顶层不含非 success 的 status 字段（兼容前端 axios servicePlugin）
    assert "status" not in body

    # 重复用户名拦截
    dup_user = client.post(
        "/auth/register",
        json={"username": "alice_agent", "email": "other@example.com", "password": "password123"},
    )
    assert dup_user.status_code == 400
    assert "用户名已被注册" in dup_user.json()["detail"]

    # 重复邮箱拦截（即使大小写不同）
    dup_email = client.post(
        "/auth/register",
        json={"username": "bob_agent", "email": "ALICE.AGENT@example.com", "password": "password123"},
    )
    assert dup_email.status_code == 400
    assert "邮箱已被注册" in dup_email.json()["detail"]


def test_login_variants_and_protected_me(auth_test_env) -> None:
    """验证用户名登录、邮箱登录、OAuth2 表单登录及异常边界"""
    client, session_factory = auth_test_env

    client.post(
        "/auth/register",
        json={"username": "researcher", "email": "res@industry.ai", "password": "secret_password"},
    )

    # 1. 用户名 JSON 登录
    r1 = client.post("/auth/login", json={"username": "researcher", "password": "secret_password"})
    assert r1.status_code == 200
    token = r1.json()["access_token"]

    # 2. 邮箱大写变体 JSON 登录
    r2 = client.post("/auth/login", json={"username": "RES@INDUSTRY.AI", "password": "secret_password"})
    assert r2.status_code == 200

    # 3. Swagger OAuth2 表单登录 (/auth/token)
    r3 = client.post("/auth/token", data={"username": "researcher", "password": "secret_password"})
    assert r3.status_code == 200
    assert r3.json()["access_token"]

    # 4. 错误密码 -> 401
    bad = client.post("/auth/login", json={"username": "researcher", "password": "wrong"})
    assert bad.status_code == 401

    # 5. 访问受保护接口 /auth/me
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "researcher"

    # 6. 非法 UUID 的 sub 载荷 -> 必须优雅返回 401 而非数据库 DataError 500
    non_uuid_token = create_access_token(subject="not-a-valid-uuid", username="ghost")
    ghost_me = client.get("/auth/me", headers={"Authorization": f"Bearer {non_uuid_token}"})
    assert ghost_me.status_code == 401

    # 7. 禁用用户 -> 登录与访问 /auth/me 均返回 403
    with session_factory() as db:
        user_obj = db.query(User).filter(User.username == "researcher").first()
        user_obj.is_active = False
        db.commit()

    disabled_me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert disabled_me.status_code == 403
    disabled_login = client.post("/auth/login", json={"username": "researcher", "password": "secret_password"})
    assert disabled_login.status_code == 403


def test_change_password_and_logout_token_revocation(auth_test_env) -> None:
    """验证修改密码与登出后旧 Token 立即被 Redis 黑名单吊销"""
    client, _ = auth_test_env

    reg = client.post(
        "/auth/register",
        json={"username": "charlie", "email": "charlie@industry.ai", "password": "old_password_1"},
    )
    first_token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {first_token}"}

    # 旧密码错误 -> 400
    wrong_old = client.post(
        "/auth/change-password",
        headers=headers,
        json={"old_password": "wrong_old", "new_password": "new_password_2"},
    )
    assert wrong_old.status_code == 400

    # 正确修改密码 -> 成功，且当前旧 Token 自动被吊销
    ok_change = client.post(
        "/auth/change-password",
        headers=headers,
        json={"old_password": "old_password_1", "new_password": "new_password_2"},
    )
    assert ok_change.status_code == 200
    assert ok_change.json()["message"] == "密码修改成功"

    # 被吊销的旧 Token 再次访问 /auth/me -> 401
    after_change_me = client.get("/auth/me", headers=headers)
    assert after_change_me.status_code == 401

    # 用新密码重新登录 -> 成功拿到新 Token
    relogin = client.post("/auth/login", json={"username": "charlie", "password": "new_password_2"})
    assert relogin.status_code == 200
    second_token = relogin.json()["access_token"]
    second_headers = {"Authorization": f"Bearer {second_token}"}
    assert client.get("/auth/me", headers=second_headers).status_code == 200

    # 执行登出 -> second_token 也被吊销
    logout_resp = client.post("/auth/logout", headers=second_headers)
    assert logout_resp.status_code == 200
    assert client.get("/auth/me", headers=second_headers).status_code == 401
