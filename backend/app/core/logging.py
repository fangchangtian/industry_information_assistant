"""
高并发链路追踪与日志组件

解决原项目痛点：
1. 告别散落的 print()，所有日志自动携带当前请求的 request_id；
2. 采用纯 ASGI 中间件（而非 BaseHTTPMiddleware），对 SSE 流式响应零缓冲、零额外协程开销；
3. 自动在响应头注入 X-Request-ID 与 X-Process-Time-Ms，方便前后端联调排障。
"""

from contextvars import ContextVar
import logging
import sys
import time
import uuid
from typing import Callable

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# 协程安全的上下文变量：在异步并发下每个请求拥有独立的 request_id，保存当前请求的唯一标识，实现请求上下文隔离
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

#获取当前请求的唯一标识
def get_request_id() -> str:
    """获取当前请求上下文的 Request ID"""
    return request_id_ctx.get()

#自动为日志注入 request_id
class RequestContextFilter(logging.Filter):
    """为每条日志记录自动注入 request_id 字段"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True

#第三阶段：初始化全局日志系统，通常在 FastAPI 应用启动时执行一次，用于统一整个应用的日志配置。
def setup_logging(level: str = "INFO") -> None:
    """初始化全局统一日志格式"""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # 避免重复挂载 handler
    if any(getattr(h, "_is_rebuild_handler", False) for h in root_logger.handlers):
        return

    handler = logging.StreamHandler(sys.stdout)# 创建日志处理器
    handler._is_rebuild_handler = True  # type: ignore[attr-defined]
    handler.addFilter(RequestContextFilter())
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | [req:%(request_id)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    root_logger.handlers = [handler]


class RequestTraceMiddleware:
    """
    纯 ASGI 请求追踪中间件：
    - 读取或生成 X-Request-ID 并写入 ContextVar；
    - 统计首包响应耗时 X-Process-Time-Ms；
    - 对 SSE (text/event-stream) 流式输出完全透传不阻塞。
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.logger = logging.getLogger("app.access")

    async def __call__(self, 
        scope: Scope, #	保存请求的基本信息，例如路径、请求方法、请求头
        receive: Receive, #异步接收客户端发送的消息
        send: Send #异步向服务器发送响应消息，由服务器传给客户端
        ) -> None:
        #ASGI 不仅支持 HTTP，还支持 WebSocket 和 Lifespan 等协议类型。
        #当前中间件只负责 HTTP 请求，因此其他类型直接交给下游应用处理。
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # 从请求头提取外部传入的 X-Request-ID，若无则生成 12 位短追踪码
        raw_headers = dict(scope.get("headers", []))
        incoming_req_id = raw_headers.get(b"x-request-id", b"").decode("latin1").strip()
        req_id = incoming_req_id or uuid.uuid4().hex[:12]

        token = request_id_ctx.set(req_id)
        start_perf = time.perf_counter()
        status_code_holder = [500]

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_code_holder[0] = message["status"]
                elapsed_ms = (time.perf_counter() - start_perf) * 1000
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = req_id
                headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.perf_counter() - start_perf) * 1000
            method = scope.get("method", "UNKNOWN")
            path = scope.get("path", "")
            self.logger.info("%s %s -> %s (%.2fms)", method, path, status_code_holder[0], elapsed_ms)
            request_id_ctx.reset(token)
