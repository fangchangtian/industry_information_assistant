"""
全局通用 FastAPI 依赖注入中心 (Dependencies)

重构亮点：
将鉴权依赖从 `auth_router.py` 抽离到 `core/deps.py`，
使后续所有业务模块（会话、知识库、聊天、深度研究）都单向依赖 `core/deps.py`，彻底消除路由间循环引用。
"""

from typing import Optional

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.infra.database import get_db
from app.core.exceptions import ForbiddenException, UnauthorizedException
from app.infra.redis_client import RedisCache, get_redis_cache
from app.core.security import TokenPayload, decode_access_token, is_token_revoked
from app.models.user import User
from app.services.auth_service import get_user_by_id

# auto_error=False 允许我们在同一个 scheme 上同时构建“可选登录”与“强制登录”两种依赖
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)


def get_current_token_payload(
    token: Optional[str] = Depends(oauth2_scheme),
    cache: RedisCache = Depends(get_redis_cache),
) -> Optional[TokenPayload]:
    """提取并校验当前请求的 Token 载荷（含 Redis JTI 黑名单检查），无 Token 或无效时返回 None"""
    if not token:
        return None
    payload = decode_access_token(token)
    if payload is None:
        return None
    if is_token_revoked(payload, cache=cache):
        return None
    return payload


def get_current_user_optional(
    payload: Optional[TokenPayload] = Depends(get_current_token_payload),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """获取当前登录用户（可选鉴权：游客访问返回 None，用于兼容匿名与登录双态接口）"""
    if payload is None:
        return None
    user = get_user_by_id(db, payload.sub)
    if user is None or not user.is_active:
        return None
    return user


def get_current_user_required(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
    cache: RedisCache = Depends(get_redis_cache),
) -> User:
    """获取当前登录用户（强制鉴权：未携带、过期、已登出或账号禁用均抛出标准异常）"""
    if not token:
        raise UnauthorizedException("未提供认证凭据，请先登录")

    payload = decode_access_token(token)
    if payload is None:
        raise UnauthorizedException("无法验证凭据或登录已过期")

    if is_token_revoked(payload, cache=cache):
        raise UnauthorizedException("登录凭证已注销，请重新登录")

    user = get_user_by_id(db, payload.sub)
    if user is None:
        raise UnauthorizedException("无法验证凭据")

    if not user.is_active:
        raise ForbiddenException("用户已被禁用")

    return user
