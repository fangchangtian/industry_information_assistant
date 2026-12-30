import json
import logging
from dataclasses import asdict

from openai import OpenAI

from app.agents.prompts.summary_prompts import SUMMARY_PROMPT
from app.context.state import ConversationSummary
from app.utils.text_utils import estimate_token_count

logger = logging.getLogger(__name__)


def summarize(previous, messages, settings):
    payload = json.dumps({
        "previous": previous.model_dump() if previous else {},
        "messages": [asdict(m) for m in messages],
    }, ensure_ascii=False)
    system = SUMMARY_PROMPT + json.dumps(ConversationSummary.model_json_schema(), ensure_ascii=False)
    if estimate_token_count(system + payload) > settings.chat_input_budget:
        raise ValueError("摘要批次超过输入预算")
    with OpenAI(api_key=settings.dashscope_api_key, base_url=settings.dashscope_base_url,
                timeout=20, max_retries=0) as client:
        for attempt in range(settings.summary_max_retries + 1):
            try:
                result = client.chat.completions.create(
                    model=settings.default_llm_model, temperature=0.1,
                    max_tokens=settings.summary_max_tokens,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": payload}],
                )
                summary = ConversationSummary.model_validate_json(result.choices[0].message.content)
                if estimate_token_count(summary.model_dump_json()) > settings.summary_max_tokens:
                    raise ValueError("摘要超过长度限制")
                if any(f.source_message_seq > messages[-1].seq for f in summary.key_facts):
                    raise ValueError("摘要引用了未读取的消息")
                return summary
            except Exception as exc:
                logger.warning("生成会话摘要失败: %s", type(exc).__name__)
                if attempt == settings.summary_max_retries:
                    raise
