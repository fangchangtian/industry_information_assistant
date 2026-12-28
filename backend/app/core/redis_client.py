"""
高可用 Redis 客户端封装（带键前缀隔离与超时降级）

解决原项目痛点：
1. 自动为所有 Key 加上 `rebuild:` 命名空间前缀，与原项目共用同一 Docker Redis 容器也绝不串数据；
2. 配置严格的连接与读写超时 (socket_connect_timeout / socket_timeout)，防止 Redis 抖动挂死工作线程；
3. 缓存读写异常优雅降级并输出结构化日志，不因缓存故障中断核心业务请求。
"""

import json
import logging
import time
from typing import Any, List, Optional, Tuple

import redis

from app.core.config import Settings, get_settings

logger = logging.getLogger("app.redis")


class RedisCache:
    """带命名空间隔离与高可用降级的 Redis 工具类"""
    
    #第一阶段：初始化 Redis 客户端
    def __init__(self, settings: Optional[Settings] = None, client: Optional[redis.Redis] = None) -> None:
        cfg = settings or get_settings()
        self.prefix = cfg.redis_key_prefix
        if client is not None:
            self._client = client
        else:
            pool = redis.ConnectionPool(
                host=cfg.redis_host, #Redis 服务器地址
                port=cfg.redis_port, #Redis 服务端口
                password=cfg.redis_password or None, #Redis 认证密码
                db=cfg.redis_db, #使用的逻辑数据库编号
                decode_responses=True, #自动将响应字节转换为字符串
                max_connections=30, #连接池最大连接数量
                socket_connect_timeout=cfg.redis_socket_timeout,#建立连接的超时时间
                socket_timeout=cfg.redis_socket_timeout,#建立连接的超时时间
            )
            self._client = redis.Redis(connection_pool=pool)

    #第二阶段：命名空间隔离
    #责为所有 Redis Key 添加统一前缀，避免不同项目之间发生键名冲突
    def format_key(self, key: str) -> str:
        """统一拼接隔离前缀（幂等保护：已带前缀则不重复拼接）"""
        if self.prefix and not key.startswith(self.prefix): #防止重复添加前缀
            return f"{self.prefix}{key}"
        return key
    #. get() —— 读取缓存
    def get(self, key: str) -> Optional[Any]:
        """读取 JSON 缓存，异常时降级返回 None"""
        full_key = self.format_key(key)#完善前缀
        try:
            raw = self._client.get(full_key)
            #将 JSON 字符串转换为 Python 字典，方便业务代码直接使用
            return json.loads(raw) if raw is not None else None 
        except Exception as exc:
            #对于普通缓存业务，上层可以将其视为缓存未命中，继续从数据库获取数据。
            logger.warning("Redis GET 降级 (key=%s): %s", full_key, exc)
            return None

    #set() —— 写入缓存
    def set(self, key: str, value: Any, expire: int = 3600) -> bool:
        """写入 JSON 缓存，默认 TTL 1 小时"""
        full_key = self.format_key(key)
        try:
            payload = json.dumps(value, ensure_ascii=False) #将 Python 对象序列化为 JSON 字符串
            self._client.setex(full_key, expire, payload)
            return True
        except Exception as exc:
            logger.warning("Redis SET 降级 (key=%s): %s", full_key, exc)
            return False

    def delete(self, key: str) -> bool:
        """删除缓存键"""
        full_key = self.format_key(key)
        try:
            self._client.delete(full_key)
            return True
        except Exception as exc:
            logger.warning("Redis DELETE 降级 (key=%s): %s", full_key, exc)
            return False

    def exists(self, key: str) -> bool:
        """检查键是否存在"""
        full_key = self.format_key(key)
        try:
            return bool(self._client.exists(full_key))
        except Exception as exc:
            logger.warning("Redis EXISTS 降级 (key=%s): %s", full_key, exc)
            return False

    def push_bounded_list(self, key: str, value: Any, max_length: int = 100) -> bool:
        """向定长列表头部推入元素（用于会话短期记忆窗口）"""
        full_key = self.format_key(key)
        try:
            pipe = self._client.pipeline()
            pipe.lpush(full_key, json.dumps(value, ensure_ascii=False))
            pipe.ltrim(full_key, 0, max_length - 1)
            pipe.execute()
            return True
        except Exception as exc:
            logger.warning("Redis LIST PUSH 降级 (key=%s): %s", full_key, exc)
            return False

    def get_list(self, key: str, start: int = 0, end: int = -1) -> List[Any]:
        """读取列表元素"""
        full_key = self.format_key(key)
        try:
            items = self._client.lrange(full_key, start, end)
            return [json.loads(item) for item in items]
        except Exception as exc:
            logger.warning("Redis LIST GET 降级 (key=%s): %s", full_key, exc)
            return []

    def check_health(self) -> Tuple[bool, float, str]:
        """探测 Redis 连通性与延迟 (ok, latency_ms, message)"""
        start = time.perf_counter()
        try:
            self._client.ping()
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return True, latency_ms, "connected"
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return False, latency_ms, str(exc)


_redis_cache: Optional[RedisCache] = None


def get_redis_cache() -> RedisCache:
    """获取全局 RedisCache 实例"""
    global _redis_cache
    if _redis_cache is None:
        _redis_cache = RedisCache()
    return _redis_cache
