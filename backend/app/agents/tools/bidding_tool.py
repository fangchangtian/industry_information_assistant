"""Agent 招投标检索工具（封装 BiddingService，支持 81API 与本地库离线降级）"""

from typing import Any, Dict, Optional

from app.agents.tools.base import BaseTool, ToolContext, ToolResult
from app.services.bidding_service import BiddingService


class BiddingSearchTool(BaseTool):
    """查询行业招标、采购与中标公告"""

    name = "bidding_search"
    description = "按关键词搜索政府与企业招投标公告（支持筛选招标/中标及离线本地招投标库降级）。"
    parameters_schema = {
        "type": "object",
        "properties": {
            "keyword": {
                "type": "string",
                "description": "招投标项目关键词，例如 '智慧交通'、'储能系统' 或 '车路协同'",
            },
            "notice_type": {
                "type": "string",
                "description": "可选公告类型过滤：'招标' 或 '中标'",
                "enum": ["招标", "中标"],
            },
            "page": {
                "type": "integer",
                "description": "页码（从 1 开始）",
                "default": 1,
            },
        },
        "required": ["keyword"],
    }

    def __init__(self, bidding_service: Optional[BiddingService] = None) -> None:
        self._bidding_service = bidding_service

    def _get_service(self) -> BiddingService:
        return self._bidding_service or BiddingService()

    async def execute(self, params: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        keyword = str(params.get("keyword") or "").strip()
        notice_type = params.get("notice_type")
        page = max(1, int(params.get("page") or 1))
        if not keyword:
            return ToolResult(tool_name=self.name, success=False, error="缺少必填参数 keyword")

        service = self._get_service()
        result = await service.search_bids(
            keyword=keyword,
            category=str(notice_type) if notice_type else None,
            page=page,
            db=ctx.db,
        )
        if not result.get("success"):
            return ToolResult(
                tool_name=self.name,
                success=False,
                data=result,
                error=result.get("error") or "招投标查询失败",
            )

        items = result.get("results") or []
        sources = [
            {
                "title": str(item.get("title") or "招投标公告"),
                "url": "",
                "snippet": f"[{item.get('notice_type', '-')}] {item.get('province', '')} {item.get('city', '')} · {item.get('publish_time', '')}".strip(),
                "source": str(item.get("source") or "bidding"),
            }
            for item in items[:10]
        ]
        summary = f"命中 {len(items)} 条招投标公告（总计 {result.get('total', len(items))} 条）"
        return ToolResult(
            tool_name=self.name,
            success=True,
            data=result,
            summary=summary,
            sources=sources,
            cached=bool(result.get("cached", False)),
        )
