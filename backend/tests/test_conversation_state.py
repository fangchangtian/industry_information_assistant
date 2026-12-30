from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.context.assembler import assemble_chat_context
from app.context.compression.compressor import compress
from app.context.compression.policy import compression_prefix
from app.context.message_builder import build_messages
from app.context.state import ConversationState, ConversationSummary, Message
from app.core.config import Settings
from app.infra.database import Base
from app.infra.message_schema import upgrade_message_schema
from app.models import ChatMessage, ChatSession, User
from app.repositories.conversation_state_repository import load_state, save_summary
from app.schemas.session import MessageCreate
from app.services.session_service import append_session_message


@pytest.fixture
def conversation(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'history.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)
    user, sid = uuid4(), uuid4()
    cache = Mock()
    cache.get_list.return_value = [{"role": "assistant", "content": "stale"}]
    schedule = Mock()
    monkeypatch.setattr("app.services.session_service.schedule_compression", schedule)
    with factory() as db:
        db.add(User(id=user, email="demo@example.org", username="demo", hashed_password="test"))
        db.add(ChatSession(id=sid, user_id=user))
        db.commit()

    def append(n):
        with factory() as db:
            for i in range(n):
                data = MessageCreate(role="assistant" if i % 2 else "user", content="问题" * 10)
                append_session_message(db, str(sid), user, data, cache)

    append(26)
    assert schedule.call_count == 13
    return factory, user, sid, append, cache


def config():
    return Settings(_env_file=None, history_compress_threshold=100, history_retain_target=60)


def test_rolling_summary_and_new_writes(conversation):
    factory, user, sid, append, cache = conversation
    first = ConversationSummary(user_goal="分析宁德时代")
    second = ConversationSummary(user_goal="对比比亚迪")

    def generate(old, batch, settings):
        assert old is None and [m.seq for m in batch] == list(range(1, 23))
        append(4)
        return first

    assert compress(factory, sid, config(), generate)
    with factory() as db:
        stale = load_state(db, sid)
        assert stale.summary == first
        assert [m.seq for m in stale.messages] == list(range(23, 31))
    generate2 = Mock(return_value=second)
    assert compress(factory, sid, config(), generate2)
    assert generate2.call_args.args[0] == first
    assert [m.seq for m in generate2.call_args.args[1]] == [23, 24, 25, 26]
    assert not compress(factory, sid, config(), generate2)
    append(1)
    with factory() as db:
        assert not save_summary(db, stale, first, 26)
        assert len(db.scalars(select(ChatMessage)).all()) == 31
        mem = Mock()
        mem.build_memory_context.return_value = ""
        ctx = assemble_chat_context(db, user, "问题" * 10, str(sid), redis_cache=cache, memory_service=mem)
        assert ctx.user_question_already_persisted
        result = build_messages("rules", ctx, "追问", 1000)
        assert "对比比亚迪" in result[0]["content"]
        assert len(result) == 6 and result[-1]["content"] == "追问"
        limited = build_messages("rules", ctx, "追问", 100)
        assert len(limited) < 6 and len(limited) % 2 == 0


def test_failed_generation_preserves_cursor(conversation):
    factory, _, sid, _, _ = conversation
    with pytest.raises(RuntimeError):
        compress(factory, sid, config(), Mock(side_effect=RuntimeError()))
    with factory() as db:
        state = load_state(db, sid)
        assert not state.summary and not state.summarized_until_seq
        assert len(state.messages) == 26


def test_threshold_and_unfinished_turn():
    msgs = [Message(i, "assistant" if i % 2 == 0 else "user", "文本" * 20) for i in range(1, 8)]
    state = ConversationState(uuid4(), msgs)
    cfg = config()
    cfg.history_compress_threshold = state.message_tokens
    assert not compression_prefix(state, cfg)
    cfg.history_compress_threshold -= 1
    assert compression_prefix(state, cfg) == msgs[:2]


def test_upgrade_existing_database_twice():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE chat_messages(id INT PRIMARY KEY, session_id INT, created_at INT)")
        conn.exec_driver_sql("INSERT INTO chat_messages VALUES (3,1,3),(1,1,3),(4,2,5)")
    upgrade_message_schema(engine)
    upgrade_message_schema(engine)
    with engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT message_seq FROM chat_messages ORDER BY id").scalars().all() == [1,2,1]


def test_background_retry_and_cache(monkeypatch, conversation):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import MagicMock
    from app.tasks import compression_task

    factory, user, sid, _, cache = conversation
    cfg = config()
    cfg.dashscope_api_key = "mock"
    mock = MagicMock()
    monkeypatch.setattr("app.context.compression.summarizer.OpenAI", mock)
    api = mock.return_value.__enter__.return_value.chat.completions.create
    bad, good = MagicMock(), MagicMock()
    bad.choices[0].message.content = "{}"
    good.choices[0].message.content = '{"constraints":["金额用亿元"]}'
    api.side_effect = [bad, good]
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(compression_task, "_pool", pool)
        compression_task.schedule_compression(factory.kw["bind"], sid, cfg)
    assert api.call_count == 2
    cache.get_list.return_value = [c.args[1] for c in reversed(cache.push_bounded_list.call_args_list[-4:])]
    with factory() as db:
        ctx = assemble_chat_context(db, user, "继续", str(sid), redis_cache=cache, memory_service=Mock())
        assert ctx.conversation.summarized_until_seq == 22
        assert "金额用亿元" in build_messages("rules", ctx, "继续", 1000)[0]["content"]
        assert len(ctx.history_messages) == 4


def test_large_turn_batches_keep_all_text():
    from app.context.compression.compressor import batches

    messages = [Message(1, "user", "问"), Message(2, "assistant", "回答" * 500)]
    parts = list(batches(messages, 100))
    assert len(parts) > 1
    assert "".join(m.content for batch in parts for m in batch) == "问" + "回答" * 500
