"""只在助手回答后切分，保留末尾未完成的用户输入。"""
def turns(messages):
    begin = 0
    for i, msg in enumerate(messages):
        if msg.role == "assistant":
            yield messages[begin:i + 1]
            begin = i + 1
    if begin < len(messages):
        yield messages[begin:]


def compression_prefix(state, settings):
    if state.message_tokens <= settings.history_compress_threshold:
        return []
    groups = list(turns(state.messages))
    retained = count = 0
    while groups:
        group = groups[-1]
        cost = sum(m.tokens for m in group)
        if count >= settings.min_retain_turns and retained + cost > settings.history_retain_target:
            break
        retained += cost
        count += int(group[-1].role == "assistant")
        groups.pop()
    return [m for group in groups for m in group]
