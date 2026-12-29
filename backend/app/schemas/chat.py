"""ReAct 智能对话与流式网关 Pydantic 契约（兼容前端 /chat/* 协议）"""

from typing import List, Optional

from pydantic import BaseModel, Field


class LegacySessionResponse(BaseModel):
    """兼容前端 /chat/session 端点的会话响应（无顶层 status 字段）"""

    session_id: str = Field(..., description="会话ID")
    created_at: int = Field(..., description="创建时间戳（秒）")
    updated_at: int = Field(..., description="更新时间戳（秒）")
    message_count: int = Field(0, description="消息数量")


class ChatRequest(BaseModel):
    """普通/ReAct 流式对话请求"""

    session_id: Optional[str] = Field(None, description="会话ID（用于归属校验与上下文历史）")
    question: str = Field(..., min_length=1, description="用户问题")
    search_knowledge: bool = Field(True, description="是否允许检索本地知识库")
    search_web: bool = Field(True, description="是否允许联网搜索")
    kb_ids: Optional[List[str]] = Field(None, description="可选：限定允许检索的知识库ID白名单")
    enable_react: bool = Field(True, description="是否启用 ReAct 多工具推理循环")
    max_steps: int = Field(4, ge=1, le=8, description="ReAct 最大推理轮次")
    persist_messages: bool = Field(
        False,
        description="是否在服务端自动将本轮问答落库（前端已自行调用 /sessions/{id}/messages，默认 False 防重复）",
    )


class ChatWithAttachmentsRequest(ChatRequest):
    """带附件的多模态上下文流式对话请求（/chat/completion/v3）"""

    attachment_ids: Optional[List[str]] = Field(None, description="当前用户已上传并解析完成的附件ID列表")


class ChatReferenceDocument(BaseModel):
    """标准化引用来源条目（100% 兼容前端 reference 展示）"""

    id: int
    title: str
    link: str = ""
    content: str
    source: str = Field(..., description="来源类型: knowledge / web / database / stock")
