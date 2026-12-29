"""
安全与密码学核心组件：原生 Bcrypt 哈希 + PyJWT 签发校验 + Redis JTI 吊销黑名单

解决原项目痛点：
1. 弃用 Python 3.13 下存在兼容缺陷的 passlib，直接使用原生 bcrypt，并处理 >72 字节输入防崩溃；
2. 弃用模块顶层硬编码 os.getenv，统一通过 get_settings() 动态读取密钥配置；
3. 为每个 Token 注入唯一 `jti` 与标准 UTC `iat`/`exp`，结合第 1 关的 RedisCache 支持真正的服务端登出吊销。
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
import uuid

import bcrypt
import jwt
from jwt import InvalidTokenError
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.exceptions import AppException
from app.infra.redis_client import RedisCache, get_redis_cache


class TokenPayload(BaseModel):
    """解码后的 JWT 载荷结构"""

    sub: str
    username: Optional[str] = None
    jti: Optional[str] = None
    exp: Optional[int] = None


def hash_password(plain_password: str) -> str:
    """使用 Bcrypt 安全哈希明文密码（防御 72 字节上限异常）"""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        raise AppException("密码长度超出安全上限（最多 72 字节）", status_code=400, code="PASSWORD_TOO_LONG")
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """校验明文密码与哈希值是否匹配"""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        return False
    try:
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(
    subject: str,
    username: str,
    expires_delta: Optional[timedelta] = None,
    settings: Optional[Settings] = None,
) -> str:
    """签发带 jti 唯一标识的 JWT Access Token"""
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=cfg.jwt_access_token_expire_minutes))

    payload: Dict[str, Any] = {
        "sub": str(subject),
        "username": username,
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)


def decode_access_token(
    token: str,
    settings: Optional[Settings] = None,
) -> Optional[TokenPayload]:
    """校验并解码 JWT Token，过期、签名不符或缺少 sub 时统一返回 None"""
    cfg = settings or get_settings()
    try:
        raw = jwt.decode(
            token,
            cfg.jwt_secret_key,
            algorithms=[cfg.jwt_algorithm],
        )
        sub = raw.get("sub")
        if not sub:
            return None
        return TokenPayload(
            sub=str(sub),
            username=raw.get("username"),
            jti=raw.get("jti"),
            exp=raw.get("exp"),
        )
    except InvalidTokenError:
        return None


def revoke_token(payload: TokenPayload, cache: Optional[RedisCache] = None) -> bool:
    """
    将 Token 的 JTI 加入 Redis 吊销黑名单（TTL 对齐剩余过期秒数）。
    得益于 RedisCache 的优雅降级，即使本地未启动 Redis 也不会抛错中断登出请求。
    """
    if not payload.jti:
        return False
    redis_cache = cache or get_redis_cache()
    now_ts = int(datetime.now(timezone.utc).timestamp())
    ttl = max((payload.exp or now_ts) - now_ts, 60)
    return redis_cache.set(f"auth:blacklist:{payload.jti}", {"revoked": True}, expire=ttl)


def is_token_revoked(payload: TokenPayload, cache: Optional[RedisCache] = None) -> bool:
    """检查 Token 是否已被服务端吊销"""
    if not payload.jti:
        return False
    redis_cache = cache or get_redis_cache()
    return redis_cache.exists(f"auth:blacklist:{payload.jti}")
