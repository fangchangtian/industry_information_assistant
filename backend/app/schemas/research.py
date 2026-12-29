"""深度研究与检查点 Pydantic Schemas（严格对齐前端 /research/* 契约，顶层不使用 status 键）"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """深度研究请求体"""

    query: str = Field(..., min_length=1, description="研究问题")
    session_id: Optional[str] = Field(None, description="会话ID（用于检查点持久化与断点续传）")
    max_iterations: int = Field(3, ge=1, le=5, description="最大审核/补充研究迭代轮次")
    kb_name: Optional[str] = Field(None, description="可选：限定单个知识库名称")
    kb_ids: Optional[List[str]] = Field(None, description="可选：限定允许检索的知识库 UUID 列表")
    allowed_kb: Optional[str] = Field(None, description="可选：评测/白名单知识库标识")
    search_web: Optional[bool] = Field(None, description="是否搜索网络（兼容旧字段）")
    search_local: Optional[bool] = Field(None, description="是否搜索本地知识库（兼容旧字段）")
    search_modes: Optional[List[str]] = Field(None, description="搜索模式: ['web', 'local']")
    version: Literal["v1", "v2"] = Field("v2", description="研究引擎版本（默认 v2 多智能体）")

    def get_search_web(self) -> bool:
        if self.search_modes is not None:
            return "web" in self.search_modes
        return self.search_web if self.search_web is not None else True

    def get_search_local(self) -> bool:
        if self.search_modes is not None:
            return "local" in self.search_modes
        return self.search_local if self.search_local is not None else True


class CancelResearchResponse(BaseModel):
    """取消/删除操作响应"""

    success: bool
    message: str


class CheckpointResponse(BaseModel):
    """单个研究检查点响应"""

    success: bool
    checkpoint: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


class CheckpointListResponse(BaseModel):
    """研究检查点列表响应"""

    success: bool
    checkpoints: List[Dict[str, Any]] = Field(default_factory=list)
    total: int = 0
