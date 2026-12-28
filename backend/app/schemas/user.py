"""
用户认证请求与响应数据契约 (Pydantic v2)

注意前端兼容性要求：
1. 字段结构与 frontend/src/api/auth.ts 的 LoginParams / RegisterParams / UserInfo / AuthResponse 完全对齐；
2. 响应字典中不包含非 `"success"` 的 `status` 字段，完美兼容前端 axios `servicePlugin` 拦截器；
3. 自动清洗首尾空白并将邮箱统一转为小写，避免大小写重复注册与登录失败。
"""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class UserBase(BaseModel):
    """用户公共基础字段"""

    username: str = Field(..., min_length=3, max_length=50, description="用户名")
    email: EmailStr = Field(..., description="电子邮箱")

    @field_validator("username")
    @classmethod
    def normalize_username(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 3:
            raise ValueError("用户名去除空格后长度不能少于 3 个字符")
        return cleaned

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: EmailStr) -> str:
        return str(v).strip().lower()


class UserCreate(UserBase):
    """用户注册入参"""

    password: str = Field(..., min_length=6, max_length=72, description="登录密码")


class UserLogin(BaseModel):
    """用户登录入参（支持用户名或邮箱）"""

    username: str = Field(..., min_length=1, description="用户名或邮箱")
    password: str = Field(..., min_length=1, description="登录密码")

    @field_validator("username")
    @classmethod
    def strip_identifier(cls, v: str) -> str:
        return v.strip()


class UserResponse(BaseModel):
    """对外返回的安全用户信息（绝不暴露 hashed_password）"""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    username: str
    email: EmailStr
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    """登录/注册成功后的认证响应"""

    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class PasswordChange(BaseModel):
    """修改密码入参"""

    old_password: str = Field(..., min_length=1, description="当前旧密码")
    new_password: str = Field(..., min_length=6, max_length=72, description="新密码")


class MessageResponse(BaseModel):
    """通用操作提示响应"""

    message: str
