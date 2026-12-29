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

from typing import Generator

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.security import create_access_token, hash_password, verify_password
from app.infra.database import reset_db_engine
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.models.user import User
from tests.conftest import create_fake_redis_cache, create_sqlite_test_engine


@pytest.fixture()
def auth_test_env() -> Generator[tuple[TestClient, sessionmaker], None, None]:
    """构建带独立内存 SQLite + 内存模拟 Redis 的测试环境"""
    _, session_factory = create_sqlite_test_engine()
    fake_cache, _ = create_fake_redis_cache(Settings(redis_key_prefix="rebuild:"))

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
    assert "status" not in body

    dup_user = client.post(
        "/auth/register",
        json={"username": "alice_agent", "email": "other@example.com", "password": "password123"},
    )
    assert dup_user.status_code == 400
    assert "用户名已被注册" in dup_user.json()["detail"]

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

    r1 = client.post("/auth/login", json={"username": "researcher", "password": "secret_password"})
    assert r1.status_code == 200
    token = r1.json()["access_token"]

    r2 = client.post("/auth/login", json={"username": "RES@INDUSTRY.AI", "password": "secret_password"})
    assert r2.status_code == 200

    r3 = client.post("/auth/token", data={"username": "researcher", "password": "secret_password"})
    assert r3.status_code == 200
    assert r3.json()["access_token"]

    bad = client.post("/auth/login", json={"username": "researcher", "password": "wrong"})
    assert bad.status_code == 401

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "researcher"

    non_uuid_token = create_access_token(subject="not-a-valid-uuid", username="ghost")
    ghost_me = client.get("/auth/me", headers={"Authorization": f"Bearer {non_uuid_token}"})
    assert ghost_me.status_code == 401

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

    wrong_old = client.post(
        "/auth/change-password",
        headers=headers,
        json={"old_password": "wrong_old", "new_password": "new_password_2"},
    )
    assert wrong_old.status_code == 400

    ok_change = client.post(
        "/auth/change-password",
        headers=headers,
        json={"old_password": "old_password_1", "new_password": "new_password_2"},
    )
    assert ok_change.status_code == 200
    assert ok_change.json()["message"] == "密码修改成功"

    after_change_me = client.get("/auth/me", headers=headers)
    assert after_change_me.status_code == 401

    relogin = client.post("/auth/login", json={"username": "charlie", "password": "new_password_2"})
    assert relogin.status_code == 200
    second_token = relogin.json()["access_token"]
    second_headers = {"Authorization": f"Bearer {second_token}"}
    assert client.get("/auth/me", headers=second_headers).status_code == 200

    logout_resp = client.post("/auth/logout", headers=second_headers)
    assert logout_resp.status_code == 200
    assert client.get("/auth/me", headers=second_headers).status_code == 401
