from dataclasses import replace

from app.context.compression.policy import compression_prefix, turns
from app.context.compression.summarizer import summarize
from app.repositories.conversation_state_repository import load_state, save_summary


def batches(prefix, limit):
    """超长单轮可分片生成中间摘要，只在全部成功后提交整轮进度。"""
    batch = []
    used = 0
    for group in turns(prefix):
        cost = sum(m.tokens for m in group)
        if batch and used + cost > limit:
            yield batch
            batch, used = [], 0
        if cost > limit:
            for message in group:
                for i in range(0, len(message.content) or 1, limit):
                    yield [replace(message, content=message.content[i:i + limit])]
        else:
            batch.extend(group)
            used += cost
    if batch:
        yield batch


def compress(factory, sid, settings, generate=summarize):
    with factory() as db:
        state = load_state(db, sid)
    prefix = compression_prefix(state, settings)
    if not prefix:
        return False
    # 积压历史按完整轮次分批处理，调用模型时不占用数据库连接。
    summary = state.summary
    for batch in batches(prefix, max(1, settings.chat_input_budget // 2)):
        summary = generate(summary, batch, settings)
    with factory() as db:
        return save_summary(db, state, summary, prefix[-1].seq)
