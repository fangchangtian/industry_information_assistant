"""
用户认证领域服务层 (AuthService)

重构设计原则 —— 关注点分离 (Separation of Concerns)：
- Router 层只负责 HTTP 协议解析与状态码映射；
- Service 层负责数据库事务、唯一性冲突回滚、UUID 安全解析与密码校验逻辑，可被任意入口复用与单测。
"""

from typing import Optional
import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppException, ForbiddenException, UnauthorizedException
from app.core.security import hash_password, verify_password
from app.models.user import User
from app.schemas.user import PasswordChange, UserCreate


def get_user_by_username(db: Session, username: str) -> Optional[User]:
    """按用户名精确查询用户"""
    stmt = select(User).where(User.username == username.strip())
    return db.execute(stmt).scalar_one_or_none()


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """按归一化小写邮箱查询用户"""
    stmt = select(User).where(User.email == email.strip().lower())
    return db.execute(stmt).scalar_one_or_none()


def get_user_by_id(db: Session, user_id: str | uuid.UUID) -> Optional[User]:
    """
    按主键 UUID 安全查询用户。
    若传入的 user_id 不是合法 UUID 字符串，安全返回 None 而非触发数据库 DataError (500)。
    """
    try:
        parsed_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(str(user_id))
    except (ValueError, TypeError):
        return None
    stmt = select(User).where(User.id == parsed_uuid)
    return db.execute(stmt).scalar_one_or_none()


def register_user(db: Session, data: UserCreate) -> User:
    """
    注册新用户：
    1. 前置可读性查重，给出明确的“用户名已被注册”或“邮箱已被注册”提示；
    2. commit 时兜底捕获高并发竞态下的 IntegrityError 并回滚，杜绝并发注册爆 500。
    """
    if get_user_by_username(db, data.username):
        raise AppException("用户名已被注册", status_code=400, code="USERNAME_EXISTS")

    if get_user_by_email(db, data.email):
        raise AppException("邮箱已被注册", status_code=400, code="EMAIL_EXISTS")

    user = User(
        username=data.username,
        email=data.email,
        hashed_password=hash_password(data.password),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise AppException("用户名或邮箱已被注册", status_code=400, code="USER_CONFLICT")
    db.refresh(user)
    return user


def authenticate_user(db: Session, identifier: str, password: str) -> User:
    """
    校验登录凭据（同时支持用户名或邮箱登录）：
    - 账号不存在或密码不匹配统一抛 401（防止通过不同文案枚举探测存量账号）；
    - 账号被禁用抛 403。
    """
    cleaned = identifier.strip()
    user = get_user_by_username(db, cleaned)
    if user is None and "@" in cleaned:
        user = get_user_by_email(db, cleaned.lower())
    elif user is None:
        user = get_user_by_email(db, cleaned.lower())

    if user is None or not verify_password(password, user.hashed_password):
        raise UnauthorizedException("用户名或密码错误")

    if not user.is_active:
        raise ForbiddenException("用户已被禁用")

    return user


def change_user_password(db: Session, user: User, data: PasswordChange) -> None:
    """校验旧密码并更新为新密码"""
    if not verify_password(data.old_password, user.hashed_password):
        raise AppException("旧密码错误", status_code=400, code="INVALID_OLD_PASSWORD")

    if data.old_password == data.new_password:
        raise AppException("新密码不能与旧密码相同", status_code=400, code="PASSWORD_UNCHANGED")

    user.hashed_password = hash_password(data.new_password)
    db.add(user)
    db.commit()
