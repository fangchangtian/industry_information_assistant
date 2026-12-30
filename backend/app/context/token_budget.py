import json

from app.utils.text_utils import estimate_token_count


def token_cost(value):
    return estimate_token_count(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def fit_history(history, remaining):
    """按整轮移除最早的消息，绝不拆分工具调用和返回值。"""
    start = 0
    cost = sum(token_cost(m) + 1 for m in history)
    while start < len(history) and cost > remaining:
        msg = history[start]
        cost -= token_cost(msg) + 1
        start += 1
        while start < len(history) and history[start]["role"] == "assistant":
            cost -= token_cost(history[start]) + 1
            start += 1
    return history[start:]
