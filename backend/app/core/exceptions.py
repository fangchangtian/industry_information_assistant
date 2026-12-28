"""
统一业务异常与全局异常处理器

设计要点：
1. 保持响应体包含 `detail` 字段，100% 兼容现有 React 前端的错误提示逻辑 (`err.response?.data?.detail`)；
2. 同时附带结构化 `code` 与 `request_id`，便于前端埋点与后端日志精准对齐。
"""

import logging
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_request_id

logger = logging.getLogger("app.exception")

#FastAPI 全局异常处理器

#业务异常
#所有业务异常都可以继承 AppException，从而共享相同的数据结构，
# 并被同一个全局异常处理器捕获，不需要为每种业务异常单独编写处理逻辑。
# raise AppException(
#     message="书籍不存在",
#     status_code=404,
#     code="BOOK_NOT_FOUND",
#     extra={"book_id": 123}
# )
class AppException(Exception):
    """应用统一业务异常基类"""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        code: str = "BAD_REQUEST",
        extra: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.extra = extra

#第二部分，定义具体业务异常，这一部分是在统一异常基类的基础上，进一步封装常见的业务异常。
#全部继承自AppException
#用户未登录、Token 过期
class UnauthorizedException(AppException):
    def __init__(self, message: str = "未登录或凭证已过期") -> None:
        super().__init__(message=message, status_code=401, code="UNAUTHORIZED")

#用户没有操作权限
class ForbiddenException(AppException):
    def __init__(self, message: str = "无权限执行该操作") -> None:
        super().__init__(message=message, status_code=403, code="FORBIDDEN")

#请求的资源不存在
class NotFoundException(AppException):
    def __init__(self, message: str = "请求的资源不存在") -> None:
        super().__init__(message=message, status_code=404, code="NOT_FOUND")

#大模型 API、搜索服务等外部依赖暂时不可用
class ExternalServiceException(AppException):
    def __init__(self, message: str = "外部依赖服务暂时不可用") -> None:
        super().__init__(message=message, status_code=503, code="EXTERNAL_SERVICE_ERROR")

#第三部分：注册全局异常处理器
#通常在应用初始化阶段调用：
# app = FastAPI()
# register_exception_handlers(app)
def register_exception_handlers(app: FastAPI) -> None:
    """在 FastAPI 实例上注册全局异常拦截器"""

    @app.exception_handler(AppException)#注解的作用，当请求处理过程中出现 AppException 或其子类异常时，调用下面的 handle_app_exception 函数进行处理。
    async def handle_app_exception(_: Request, exc: AppException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "code": exc.code,
                "request_id": get_request_id(),
                **({"extra": exc.extra} if exc.extra is not None else {}),
            },
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "code": f"HTTP_{exc.status_code}",
                "request_id": get_request_id(),
            },
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_exception(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "请求参数校验失败",
                "code": "VALIDATION_ERROR",
                "errors": exc.errors(),
                "request_id": get_request_id(),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("未捕获的系统异常: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "服务器内部错误，请稍后重试",
                "code": "INTERNAL_SERVER_ERROR",
                "request_id": get_request_id(),
            },
        )
