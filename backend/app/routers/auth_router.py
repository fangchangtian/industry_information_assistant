"""
用户认证 API 路由 (/auth/*)

端点清单（100% 兼容现有前端 `frontend/src/api/auth.ts` 与 Swagger `/docs` 调试）：
- POST /auth/register        -> 注册并直接签发 JWT
- POST /auth/login           -> JSON 登录（支持用户名或邮箱）
- POST /auth/token           -> OAuth2 表单登录（支持 Swagger UI 右上角 Authorize 按钮一键授权）
- GET  /auth/me              -> 获取当前登录用户信息
- POST /auth/change-password -> 修改当前用户密码并吊销当前旧 Token
- POST /auth/logout          -> 登出并将当前 Token 写入 Redis JTI 黑名单
"""

from typing import Optional

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.infra.database import get_db
from app.core.deps import get_current_token_payload, get_current_user_required
from app.infra.redis_client import RedisCache, get_redis_cache
from app.core.security import TokenPayload, create_access_token, revoke_token
from app.models.user import User
from app.schemas.user import (
    MessageResponse,
    PasswordChange,
    TokenResponse,
    UserCreate,
    UserLogin,
    UserResponse,
)
from app.services.auth_service import (
    authenticate_user,
    change_user_password,
    register_user,
)

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    user_data: UserCreate,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """注册新用户并返回登录 Token"""
    user = register_user(db, user_data)
    access_token = create_access_token(subject=str(user.id), username=user.username)
    return TokenResponse(
        access_token=access_token,
        user=UserResponse.model_validate(user),
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    user_data: UserLogin,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """用户 JSON 登录（支持用户名或邮箱）"""
    user = authenticate_user(db, user_data.username, user_data.password)
    access_token = create_access_token(subject=str(user.id), username=user.username)
    return TokenResponse(
        access_token=access_token,
        user=UserResponse.model_validate(user),
    )


@router.post("/token", response_model=TokenResponse)
async def login_for_oauth2_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
) -> TokenResponse:
    """OAuth2 标准表单登录（供 OpenAPI `/docs` 交互文档 Authorize 按钮使用）"""
    user = authenticate_user(db, form_data.username, form_data.password)
    access_token = create_access_token(subject=str(user.id), username=user.username)
    return TokenResponse(
        access_token=access_token,
        user=UserResponse.model_validate(user),
    )


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user_required),
) -> UserResponse:
    """获取当前登录用户信息"""
    return UserResponse.model_validate(current_user)


@router.post("/change-password", response_model=MessageResponse)
async def change_password(
    password_data: PasswordChange,
    current_user: User = Depends(get_current_user_required),
    payload: Optional[TokenPayload] = Depends(get_current_token_payload),
    db: Session = Depends(get_db),
    cache: RedisCache = Depends(get_redis_cache),
) -> MessageResponse:
    """修改当前用户密码，并吊销当前正在使用的旧 Token"""
    change_user_password(db, current_user, password_data)
    if payload is not None:
        revoke_token(payload, cache=cache)
    return MessageResponse(message="密码修改成功")


@router.post("/logout", response_model=MessageResponse)
async def logout(
    _: User = Depends(get_current_user_required),
    payload: Optional[TokenPayload] = Depends(get_current_token_payload),
    cache: RedisCache = Depends(get_redis_cache),
) -> MessageResponse:
    """登出当前会话并将当前 JWT 写入服务端吊销黑名单"""
    if payload is not None:
        revoke_token(payload, cache=cache)
    return MessageResponse(message="登出成功")
