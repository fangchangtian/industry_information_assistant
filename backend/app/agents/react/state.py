from dataclasses import dataclass, field
from typing import Dict, List, Optional
import uuid

from app.context.state import ConversationState


@dataclass
class AgentState:
    """脱离 SQLAlchemy Session 后仍可安全跨异步流使用的纯内存上下文快照"""

    session_uuid: Optional[uuid.UUID] = None
    history_messages: List[Dict[str, str]] = field(default_factory=list)
    memory_context: str = ""
    attachment_context: str = ""
    attachment_filenames: List[str] = field(default_factory=list)
    attachment_notices: List[str] = field(default_factory=list)
    user_question_already_persisted: bool = False
    conversation: ConversationState | None = None
