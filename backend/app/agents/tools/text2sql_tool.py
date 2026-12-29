"""行业数据库 Text2SQL 自然语言查询工具"""

from typing import Any, Dict, Optional

from app.agents.tools.base import BaseTool, ToolContext, ToolResult
from app.services.database_service import Text2SQLService, get_text2sql_service


class Text2SQLTool(BaseTool):
    """查询行业统计表 (industry_stats)、企业数据表 (company_data) 与政策表 (policy_data)"""

    name = "text2sql_query"
    description = (
        "将自然语言问题安全转换为只读 SQL 并查询本地行业数据库"
        "（涵盖 industry_stats 行业统计、company_data 企业财务、policy_data 政策法规三张白名单表）。"
    )
    parameters_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "要查询的结构化行业/企业/政策自然语言问题"},
            "intent": {
                "type": "string",
                "enum": ["stats", "trend", "comparison", "detail"],
                "default": "stats",
                "description": "查询意图",
            },
        },
        "required": ["question"],
    }

    def __init__(self, text2sql_service: Optional[Text2SQLService] = None) -> None:
        self.text2sql_service = text2sql_service or get_text2sql_service()

    async def execute(self, params: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        question = str(params.get("question") or "").strip()
        intent = str(params.get("intent") or "stats").strip()
        if not question:
            return ToolResult(tool_name=self.name, success=False, error="question 不能为空")
        if ctx.db is None:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error="text2sql_query 需要注入数据库会话 ctx.db",
            )

        res = await self.text2sql_service.query(ctx.db, question=question, intent=intent)
        success = bool(res.get("success", False))
        row_count = int(res.get("row_count", 0))
        summary = (
            f"Text2SQL 查询成功，返回 {row_count} 条记录（可视化建议: {res.get('visualization_hint', 'table')}）"
            if success
            else f"Text2SQL 查询失败: {res.get('error', '未知错误')}"
        )
        return ToolResult(
            tool_name=self.name,
            success=success,
            data=res,
            summary=summary,
            sources=(
                [
                    {
                        "url": "db://industry_assistant_rebuild",
                        "title": "行业数据库查询结果",
                        "snippet": res.get("sql", ""),
                        "source": "database",
                    }
                ]
                if success
                else []
            ),
            error=res.get("error"),
        )
