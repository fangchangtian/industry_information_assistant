import uuid

from sqlalchemy import BigInteger, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.database import Base
from app.models.base import JsonVariant


class ConversationRecord(Base):
    __tablename__ = "conversation_states"

    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    summary: Mapped[dict] = mapped_column(JsonVariant, default=dict)
    summarized_until_seq: Mapped[int] = mapped_column(BigInteger, default=0)
    version: Mapped[int] = mapped_column(BigInteger, default=0)
