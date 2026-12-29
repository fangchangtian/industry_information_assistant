"""Agent 工具箱统一出口与默认注册工厂"""

from app.agents.tools.base import BaseTool, ToolContext, ToolRegistry, ToolResult
from app.agents.tools.bidding_tool import BiddingSearchTool
from app.agents.tools.rag_tool import KnowledgeSearchTool
from app.agents.tools.stock_tool import (
    COMPANY_STOCK_MAP,
    StockQueryTool,
    StockService,
    find_companies_in_query,
    normalize_stock_code,
)
from app.agents.tools.text2sql_tool import Text2SQLTool
from app.agents.tools.web_search_tool import WebSearchService, WebSearchTool
from app.services.bidding_service import BiddingService


def build_default_tool_registry(
    web_search_service: WebSearchService | None = None,
    stock_service: StockService | None = None,
    bidding_service: BiddingService | None = None,
    include_bidding: bool = False,
) -> ToolRegistry:
    """构建默认工具注册中心（默认保持 4 大核心工具；按需开启 `include_bidding=True` 挂载招投标工具）"""
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool())
    registry.register(Text2SQLTool())
    registry.register(WebSearchTool(search_service=web_search_service))
    registry.register(StockQueryTool(stock_service=stock_service))
    if include_bidding:
        registry.register(BiddingSearchTool(bidding_service=bidding_service))
    return registry


__all__ = [
    "BaseTool",
    "ToolContext",
    "ToolResult",
    "ToolRegistry",
    "KnowledgeSearchTool",
    "Text2SQLTool",
    "WebSearchService",
    "WebSearchTool",
    "StockService",
    "StockQueryTool",
    "BiddingSearchTool",
    "COMPANY_STOCK_MAP",
    "normalize_stock_code",
    "find_companies_in_query",
    "build_default_tool_registry",
]
