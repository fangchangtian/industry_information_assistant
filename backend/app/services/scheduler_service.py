"""
纯 asyncio 轻量级定时任务调度服务（零外部调度器依赖，支持优雅停机）

解决原项目痛点：
1. 淘汰重量级 APScheduler 依赖，改用原生 `asyncio.Task` + `asyncio.Event` 实现精确每日触发与零泄漏取消；
2. 由 FastAPI `lifespan` 显式启停 (`start()` / `await astop()`)，杜绝后台孤儿协程；
3. 支持 `Settings.enable_scheduler` 开关及依赖注入，方便单元测试快速隔离验证。
"""

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.infra.database import get_session_factory
from app.services.news_service import NewsCollectionService

logger = logging.getLogger("app.services.scheduler")

CollectionRunner = Callable[[], Awaitable[Dict[str, Any]]]


def compute_next_daily_run(now: datetime, hour: int, minute: int) -> datetime:
    """计算下一次每日触发时间（保持与 `now` 相同的时区）"""
    tz = now.tzinfo or timezone.utc
    local_now = now.astimezone(tz)
    candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= local_now:
        candidate += timedelta(days=1)
    return candidate


class SchedulerService:
    """纯 asyncio 每日资讯采集调度器"""

    JOB_ID = "daily_news_collection"
    JOB_NAME = "每日资讯采集"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        collection_runner: Optional[CollectionRunner] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory = session_factory
        self._collection_runner = collection_runner
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._running: bool = False
        self._next_run_time: Optional[datetime] = None

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def _get_session_factory(self) -> sessionmaker[Session]:
        return self._session_factory or get_session_factory()

    def start(self) -> None:
        """在当前运行中的事件循环中启动后台调度任务"""
        if self.is_running:
            return
        now = datetime.now().astimezone()
        self._next_run_time = compute_next_daily_run(
            now,
            self.settings.scheduler_daily_hour,
            self.settings.scheduler_daily_minute,
        )
        self._stop_event = asyncio.Event()
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="news-daily-scheduler")
        logger.info(
            "定时任务调度器已启动，下次执行时间: %s (%02d:%02d)",
            self._next_run_time.isoformat(),
            self.settings.scheduler_daily_hour,
            self.settings.scheduler_daily_minute,
        )

    async def _loop(self) -> None:
        assert self._stop_event is not None
        try:
            while not self._stop_event.is_set():
                now = datetime.now().astimezone()
                self._next_run_time = compute_next_daily_run(
                    now,
                    self.settings.scheduler_daily_hour,
                    self.settings.scheduler_daily_minute,
                )
                delay = max(0.0, (self._next_run_time - now).total_seconds())
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    break  # 收到停止信号
                except asyncio.TimeoutError:
                    pass

                try:
                    await self.run_collection_now()
                except Exception as exc:
                    logger.exception("定时资讯采集执行失败: %s", exc)
        except asyncio.CancelledError:
            raise
        finally:
            self._running = False

    async def astop(self) -> None:
        """异步优雅停止调度器并等待后台任务彻底退出"""
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._next_run_time = None
        logger.info("定时任务调度器已优雅停止")

    def stop(self) -> None:
        """同步触发取消（仅供无法 await 的场景兜底）"""
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def run_collection_now(
        self,
        db: Optional[Session] = None,
        max_news: int = 20,
        max_bidding: int = 20,
        industry_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """立即执行一次采集任务"""
        if self._collection_runner is not None:
            return await self._collection_runner()

        if db is not None:
            service = NewsCollectionService(db, settings=self.settings)
            return await service.collect_all(
                max_news=max_news,
                max_bidding=max_bidding,
                industry_id=industry_id,
            )

        factory = self._get_session_factory()
        with factory() as session:
            service = NewsCollectionService(session, settings=self.settings)
            return await service.collect_all(
                max_news=max_news,
                max_bidding=max_bidding,
                industry_id=industry_id,
            )

    def get_jobs_info(self) -> List[Dict[str, Any]]:
        """返回兼容前端 `/news/scheduler/status` 的任务描述列表"""
        trigger = f"daily[{self.settings.scheduler_daily_hour:02d}:{self.settings.scheduler_daily_minute:02d}]"
        if not self.is_running:
            return []
        return [
            {
                "id": self.JOB_ID,
                "name": self.JOB_NAME,
                "next_run_time": self._next_run_time.isoformat() if self._next_run_time else None,
                "trigger": trigger,
            }
        ]


_scheduler_service: Optional[SchedulerService] = None


def get_scheduler_service() -> SchedulerService:
    """获取全局调度器单例"""
    global _scheduler_service
    if _scheduler_service is None:
        _scheduler_service = SchedulerService()
    return _scheduler_service


def reset_scheduler_service() -> None:
    """重置调度器单例（供测试隔离使用）"""
    global _scheduler_service
    _scheduler_service = None
