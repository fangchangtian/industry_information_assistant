from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.utils.text_utils import estimate_token_count


class KeyFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact: str
    source_message_seq: int = Field(gt=0)
    source: str


class ConversationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_goal: str = ""
    entities: list[str] = []
    constraints: list[str] = []
    key_facts: list[KeyFact] = []
    decisions: list[str] = []
    completed_tasks: list[str] = []
    pending_tasks: list[str] = []
    corrections: list[str] = []
    current_focus: str = ""

    @model_validator(mode="after")
    def check_content(self):
        if not any(self.model_dump().values()):
            raise ValueError("摘要为空")
        return self


@dataclass(frozen=True)
class Message:
    seq: int
    role: str
    content: str

    @property
    def tokens(self):
        return estimate_token_count(self.content) + 4

    def prompt(self):
        return {"role": self.role, "content": self.content}


@dataclass
class ConversationState:
    session_id: UUID
    messages: list[Message]
    summary: ConversationSummary | None = None
    summarized_until_seq: int = 0
    version: int = 0

    @property
    def message_tokens(self):
        return sum(m.tokens for m in self.messages)
