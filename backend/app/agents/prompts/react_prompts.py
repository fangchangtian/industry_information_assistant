"""ReAct 智能对话与多源证据综合 Prompt 模板"""

from typing import List


def build_react_system_prompt(
    memory_context: str = "",
    attachment_context: str = "",
    enabled_tools: List[str] | None = None,
) -> str:
    """构建原生 Function Calling ReAct 系统的 System Prompt"""
    tools_desc = ", ".join(enabled_tools) if enabled_tools else "无外部工具"
    parts = [
        "你是一名严谨、专业的企业级行业信息分析助手，采用 ReAct（思考-行动-观察）范式解答用户问题。",
        "",
        f"当前可用工具：{tools_desc}",
        "",
        "工具调用策略：",
        "1. 涉及行业市场规模、增速、细分占比、企业财报对比或政策列表等结构化数据时，优先调用 `text2sql_query`；",
        "2. 涉及企业内部研报、私有文档、指定知识库内容时，优先调用 `knowledge_search`；",
        "3. 涉及具体上市公司股价、涨跌幅或最新财报快照时，调用 `stock_query`；",
        "4. 涉及最新互联网新闻、行业动态或公开信息补充时，调用 `web_search`；",
        "5. 若问题只需基于常识、历史对话或已上传附件即可准确回答，无需强行调用工具。",
        "",
        "回答规范：",
        "- 严禁编造数据与来源；引用工具返回事实时，请使用 `##编号$$` 格式标注来源（如 `##1$$`）；",
        "- 若工具未返回数据或存在信息缺口，请如实说明，不得臆测；",
        "- 回答结构清晰、重点突出，优先使用分点或 Markdown 表格呈现关键指标。",
    ]

    if memory_context.strip():
        parts.extend(["", memory_context.strip()])

    if attachment_context.strip():
        parts.extend(["", attachment_context.strip()])

    return "\n".join(parts)


def build_synthesis_system_prompt(
    memory_context: str = "",
    attachment_context: str = "",
    references_text: str = "",
) -> str:
    """当 ReAct 达到 max_steps 后，用于最终流式综合总结的 System Prompt"""
    parts = [
        "你是一名专业的行业信息分析助手。已达到最大工具调用轮次，请立即基于下方已收集的证据、",
        "长期记忆与附件内容，为用户生成完整、客观、结构化的最终回答。",
        "",
        "要求：",
        "1. 仅陈述有证据支持的结论；",
        "2. 引用参考资料时标注 `##编号$$`（例如 `##1$$`）；",
        "3. 若仍存在未查明的信息缺口，请在结尾明确列出。",
    ]

    if memory_context.strip():
        parts.extend(["", memory_context.strip()])

    if attachment_context.strip():
        parts.extend(["", attachment_context.strip()])

    if references_text.strip():
        parts.extend(["", "=== 已收集参考资料 ===", references_text.strip(), "=== 参考资料结束 ==="])

    return "\n".join(parts)
