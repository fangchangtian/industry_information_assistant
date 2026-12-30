from app.core.config import get_settings
from app.repositories.conversation_state_repository import load_state


def load_for_question(db, sid, cache, question):
    state = load_state(db, sid, cache, recent_budget=get_settings().chat_input_budget)
    history = state.messages
    persisted = bool(history and history[-1].role == "user"
                     and history[-1].content.strip() == question.strip())
    if persisted:
        history.pop()
    return state, persisted
