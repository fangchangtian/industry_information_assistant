"""
深度研究检查点 ORM 模型（SQLAlchemy 2.0 跨方言实现）

用于持久化 LangGraph 多智能体状态机的后端状态与前端恢复 UI 状态，
支持断点真正跳步续传与多租户 `user_id` 安全隔离。
"""

from typing import Any, Dict, Optional
import uuid

from sqlalchemy import ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.database import Base
from app.models.base import JsonVariant, TimestampMixin


class ResearchCheckpoint(TimestampMixin, Base):
    """研究检查点表"""

    __tablename__ = "research_checkpoints"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=True,
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    phase: Mapped[str] = mapped_column(String(32), nullable=False, default="planning")
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    state_json: Mapped[Dict[str, Any]] = mapped_column(JsonVariant, nullable=False)
    ui_state_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JsonVariant, nullable=True)
    final_report: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="running")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    def to_dict(self, include_state: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "id": str(self.id),
            "session_id": self.session_id,
            "user_id": str(self.user_id) if self.user_id else None,
            "query": self.query,
            "phase": self.phase,
            "iteration": self.iteration,
            "status": self.status,
            "error_message": self.error_message,
            "final_report": self.final_report,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if include_state:
            payload["state_json"] = self.state_json
            payload["ui_state_json"] = self.ui_state_json
        return payload
