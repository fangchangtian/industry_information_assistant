"""进程内有界后台任务。任务失败时保留原文，下一条助手消息可重新触发。"""
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from sqlalchemy.orm import sessionmaker

from app.context.compression.compressor import compress
from app.infra.embedding_client import is_usable_dashscope_key

logger = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="summary")
_lock = Lock()
_pending = {}


def _run(factory, sid, settings):
    while True:
        with _lock:
            _pending[sid] = False
        try:
            compress(factory, sid, settings)
        except Exception as exc:
            logger.warning("摘要任务失败，保留原始历史: %s", type(exc).__name__)
        with _lock:
            if not _pending[sid]:
                del _pending[sid]
                return


def schedule_compression(engine, sid, settings):
    if not is_usable_dashscope_key(settings.dashscope_api_key):
        return
    with _lock:
        if sid in _pending:
            _pending[sid] = True
            return
        if len(_pending) >= 128:
            logger.warning("摘要队列已满，延至下轮处理")
            return
        _pending[sid] = False
        try:
            _pool.submit(_run, sessionmaker(bind=engine), sid, settings)
        except RuntimeError:
            del _pending[sid]
            logger.warning("摘要线程池不可用")
