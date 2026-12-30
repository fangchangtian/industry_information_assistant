"""摘要以数据库为准。Redis 只缓存可核验连续性的近期原文。"""
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.context.state import ConversationState, ConversationSummary, Message
from app.models.chat import ChatMessage, ChatSession
from app.models.conversation_state import ConversationRecord


def latest_seq(db, sid):
    return db.scalar(select(func.max(ChatMessage.message_seq)).where(ChatMessage.session_id == sid)) or 0


def allocate_seq(db, sid):
    # 同一会话的写入串行直到消息提交，其他会话互不阻塞。
    db.scalar(select(ChatSession.id).where(ChatSession.id == sid).with_for_update())
    return latest_seq(db, sid) + 1


def load_state(db, sid, cache=None, *, recent_budget=None):
    row = db.get(ConversationRecord, sid)
    state = ConversationState(sid, [])
    if row:
        state.summary = ConversationSummary.model_validate(row.summary)
        state.summarized_until_seq = row.summarized_until_seq
        state.version = row.version
    start = state.summarized_until_seq
    end = latest_seq(db, sid)
    if cache and 0 < end - start <= 20:
        items = cache.get_list(f"session:recent:{sid}", 0, end - start - 1)
        if [x.get("seq") for x in items] == list(range(end, start, -1)):
            state.messages = [Message(**item) for item in reversed(items)]
            return state
    seq = ChatMessage.message_seq
    stmt = select(seq, ChatMessage.role, ChatMessage.content).where(
        ChatMessage.session_id == sid, seq > start, seq <= end
    )
    if recent_budget is None:
        state.messages = [Message(*r) for r in db.execute(stmt.order_by(seq))]
    else:
        # 无可用摘要模型时，避免为单次问答加载无限增长的历史。
        used = 0
        for r in db.execute(stmt.order_by(seq.desc()).execution_options(yield_per=32)):
            msg = Message(*r)
            state.messages.append(msg)
            used += msg.tokens
            if used > recent_budget and msg.role == "user" and len(state.messages) > 1:
                break
        state.messages.reverse()
    return state


def save_summary(db, state, summary, end):
    """仅提交已读取前缀，期间追加的新消息不受影响。"""
    values = dict(summary=summary.model_dump(), summarized_until_seq=end, version=state.version + 1)
    if not state.version:
        db.add(ConversationRecord(session_id=state.session_id, **values))
        try:
            db.commit()
        except IntegrityError:  # 另一任务已插入，或会话已被删除
            db.rollback()
            return False
    else:
        result = db.execute(update(ConversationRecord).where(
            ConversationRecord.session_id == state.session_id,
            ConversationRecord.version == state.version,
            ConversationRecord.summarized_until_seq == state.summarized_until_seq,
        ).values(**values))
        db.commit()
        return result.rowcount == 1
    return True
