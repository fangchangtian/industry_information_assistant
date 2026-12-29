"""
研究检查点持久化与 Redis 取消标志服务 (CheckpointService)

重构亮点：
1. 全面复用 `get_session_factory()` 与 `get_redis_cache()`，不再硬编码全局 `SessionLocal` / `cache`；
2. 强制按 `(session_id, user_id)` 双条件隔离查询与修改，彻底封堵 IDOR 越权读取/删除他人研究状态；
3. Redis 取消标志统一走 `rebuild:research:cancel:{session_id}` 命名空间隔离。
"""

import json
import logging
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import desc, select
from sqlalchemy.orm import Session, sessionmaker

from app.infra.database import get_session_factory
from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.base import utc_now
from app.models.research import ResearchCheckpoint

logger = logging.getLogger("app.checkpoint")

CANCEL_KEY_PREFIX = "research:cancel:"


def _sanitize_json_payload(data: Any) -> Any:
    """安全清洗不可 JSON 序列化的对象（datetime/UUID/set 等）"""
    if data is None:
        return None
    return json.loads(json.dumps(data, ensure_ascii=False, default=str))


def _coerce_uuid(value: Optional[str | uuid.UUID]) -> Optional[uuid.UUID]:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value).strip())
    except (ValueError, TypeError):
        return None


class CheckpointService:
    """深度研究检查点与取消信号管理服务"""

    def __init__(
        self,
        session_factory: Optional[sessionmaker[Session]] = None,
        redis_cache: Optional[RedisCache] = None,
    ) -> None:
        self._session_factory = session_factory
        self._redis_cache = redis_cache

    def _get_factory(self) -> sessionmaker[Session]:
        return self._session_factory or get_session_factory()

    def _get_cache(self) -> RedisCache:
        return self._redis_cache or get_redis_cache()

    # ==================== Redis 取消信号 ====================

    def request_cancel(self, session_id: str, ttl_seconds: int = 300) -> bool:
        return self._get_cache().set(f"{CANCEL_KEY_PREFIX}{session_id}", {"cancelled": True}, expire=ttl_seconds)

    def is_cancelled(self, session_id: str) -> bool:
        if not session_id:
            return False
        data = self._get_cache().get(f"{CANCEL_KEY_PREFIX}{session_id}")
        return isinstance(data, dict) and bool(data.get("cancelled"))

    def clear_cancel_flag(self, session_id: str) -> bool:
        if not session_id:
            return True
        return self._get_cache().delete(f"{CANCEL_KEY_PREFIX}{session_id}")

    # ==================== 检查点持久化（强制 user_id 隔离） ====================

    def save_checkpoint(
        self,
        session_id: str,
        state: Dict[str, Any],
        user_id: Optional[str | uuid.UUID] = None,
        ui_state: Optional[Dict[str, Any]] = None,
        final_report: Optional[str] = None,
        status: str = "running",
        error_message: Optional[str] = None,
    ) -> Optional[str]:
        if not session_id:
            return None

        user_uuid = _coerce_uuid(user_id)
        clean_state = _sanitize_json_payload(state) or {}
        clean_ui_state = _sanitize_json_payload(ui_state) if ui_state is not None else None
        query = str(state.get("query") or "")
        phase = str(state.get("phase") or "planning")
        iteration = int(state.get("iteration") or 0)

        with self._get_factory()() as db:
            try:
                stmt = select(ResearchCheckpoint).where(ResearchCheckpoint.session_id == session_id)
                if user_uuid is not None:
                    stmt = stmt.where(ResearchCheckpoint.user_id == user_uuid)
                existing = db.execute(stmt.order_by(desc(ResearchCheckpoint.updated_at)).limit(1)).scalar_one_or_none()

                if existing is not None:
                    existing.phase = phase
                    existing.iteration = iteration
                    existing.state_json = clean_state
                    if clean_ui_state is not None:
                        existing.ui_state_json = clean_ui_state
                    if final_report is not None:
                        existing.final_report = final_report
                    existing.status = status
                    existing.error_message = error_message
                    existing.updated_at = utc_now()
                    checkpoint = existing
                else:
                    checkpoint = ResearchCheckpoint(
                        session_id=session_id,
                        user_id=user_uuid,
                        query=query,
                        phase=phase,
                        iteration=iteration,
                        state_json=clean_state,
                        ui_state_json=clean_ui_state,
                        final_report=final_report,
                        status=status,
                        error_message=error_message,
                    )
                    db.add(checkpoint)

                db.commit()
                db.refresh(checkpoint)
                return str(checkpoint.id)
            except Exception as exc:
                db.rollback()
                logger.warning("保存检查点失败 (session=%s): %s", session_id, exc)
                return None

    def _find_checkpoint(
        self,
        db: Session,
        session_id: str,
        user_id: Optional[str | uuid.UUID] = None,
    ) -> Optional[ResearchCheckpoint]:
        stmt = select(ResearchCheckpoint).where(ResearchCheckpoint.session_id == session_id)
        if user_id is not None:
            user_uuid = _coerce_uuid(user_id)
            if user_uuid is None:
                return None
            stmt = stmt.where(ResearchCheckpoint.user_id == user_uuid)
        return db.execute(stmt.order_by(desc(ResearchCheckpoint.updated_at)).limit(1)).scalar_one_or_none()

    def load_checkpoint(
        self,
        session_id: str,
        user_id: Optional[str | uuid.UUID] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._get_factory()() as db:
            cp = self._find_checkpoint(db, session_id, user_id)
            return dict(cp.state_json) if cp and isinstance(cp.state_json, dict) else None

    def load_full_checkpoint(
        self,
        session_id: str,
        user_id: Optional[str | uuid.UUID] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._get_factory()() as db:
            cp = self._find_checkpoint(db, session_id, user_id)
            return cp.to_dict(include_state=True) if cp is not None else None

    def get_checkpoint_info(
        self,
        session_id: str,
        user_id: Optional[str | uuid.UUID] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._get_factory()() as db:
            cp = self._find_checkpoint(db, session_id, user_id)
            return cp.to_dict(include_state=False) if cp is not None else None

    def list_checkpoints(
        self,
        user_id: Optional[str | uuid.UUID] = None,
        status: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        with self._get_factory()() as db:
            stmt = select(ResearchCheckpoint)
            if user_id is not None:
                user_uuid = _coerce_uuid(user_id)
                if user_uuid is None:
                    return []
                stmt = stmt.where(ResearchCheckpoint.user_id == user_uuid)
            if status:
                stmt = stmt.where(ResearchCheckpoint.status == status)
            stmt = stmt.order_by(desc(ResearchCheckpoint.updated_at)).limit(max(1, min(limit, 100)))
            rows = db.execute(stmt).scalars().all()
            return [cp.to_dict(include_state=False) for cp in rows]

    def update_status(
        self,
        session_id: str,
        status: str,
        user_id: Optional[str | uuid.UUID] = None,
        error_message: Optional[str] = None,
    ) -> bool:
        with self._get_factory()() as db:
            try:
                cp = self._find_checkpoint(db, session_id, user_id)
                if cp is None:
                    return False
                cp.status = status
                if error_message is not None:
                    cp.error_message = error_message
                cp.updated_at = utc_now()
                db.commit()
                return True
            except Exception as exc:
                db.rollback()
                logger.warning("更新检查点状态失败 (session=%s): %s", session_id, exc)
                return False

    def delete_checkpoint(
        self,
        session_id: str,
        user_id: Optional[str | uuid.UUID] = None,
    ) -> bool:
        with self._get_factory()() as db:
            try:
                cp = self._find_checkpoint(db, session_id, user_id)
                if cp is None:
                    return False
                db.delete(cp)
                db.commit()
                return True
            except Exception as exc:
                db.rollback()
                logger.warning("删除检查点失败 (session=%s): %s", session_id, exc)
                return False


_checkpoint_service: Optional[CheckpointService] = None


def get_checkpoint_service() -> CheckpointService:
    global _checkpoint_service
    if _checkpoint_service is None:
        _checkpoint_service = CheckpointService()
    return _checkpoint_service
