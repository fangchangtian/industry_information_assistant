"""旧导入路径兼容层。"""
from app.agents.react.state import AgentState as AssembledChatContext
from app.context.assembler import assemble_chat_context

__all__ = ["AssembledChatContext", "assemble_chat_context"]
