"""联网搜索、股票行情与 Agent 工具 Schema 响应模型"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class WebSearchRequest(BaseModel):
    """联网搜索请求"""

    query: str = Field(..., min_length=1, description="搜索关键词")
    count: int = Field(5, ge=1, le=20, description="返回条数")
    gl: str = Field("cn", description="国家/地区代码")
    hl: str = Field("zh-cn", description="语言代码")
    autocorrect: bool = Field(True, description="是否自动纠错")
    page: int = Field(1, ge=1, le=10, description="页码")
    search_type: str = Field("search", description="搜索类型: search/news/images")
    provider: Optional[str] = Field(None, description="指定搜索引擎: bocha/serper，不传则自动选择")


class SearchResultItem(BaseModel):
    """标准化搜索结果条目"""

    type: str = "organic"
    title: str = ""
    link: str = ""
    snippet: str = ""
    summary: Optional[str] = None
    site_name: Optional[str] = None
    site_icon: Optional[str] = None
    position: Optional[int] = None
    source: str = "web"


class WebSearchResponse(BaseModel):
    """联网搜索响应"""

    success: bool
    message: Optional[str] = None
    query: str
    provider: str = ""
    cached: bool = False
    results: List[SearchResultItem] = Field(default_factory=list)
    raw_results: Optional[Dict[str, Any]] = None


class StockQueryResponse(BaseModel):
    """股票行情/快照查询响应"""

    success: bool
    query: str
    resolved_code: Optional[str] = None
    source: str = ""
    cached: bool = False
    data: Optional[Dict[str, Any]] = None
    display: str = ""
    error: Optional[str] = None


class ToolSchemaInfo(BaseModel):
    """已注册 Agent 工具元数据"""

    name: str
    description: str
    parameters: Dict[str, Any]
