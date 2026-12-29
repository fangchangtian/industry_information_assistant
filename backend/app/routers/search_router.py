"""联网搜索、股票行情查询与 Agent 工具清单路由"""

from typing import List

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.agents.tools import (
    StockService,
    WebSearchService,
    build_default_tool_registry,
)
from app.core.deps import get_current_user_required
from app.infra.database import get_db
from app.models.user import User
from app.schemas.search import (
    StockQueryResponse,
    ToolSchemaInfo,
    WebSearchRequest,
    WebSearchResponse,
)

router = APIRouter(prefix="/search", tags=["Search & Tools"])


def get_web_search_service() -> WebSearchService:
    return WebSearchService()


def get_stock_service() -> StockService:
    return StockService()


@router.post("/web", response_model=WebSearchResponse)
async def web_search(
    request: WebSearchRequest,
    current_user: User = Depends(get_current_user_required),
    search_service: WebSearchService = Depends(get_web_search_service),
) -> WebSearchResponse:
    """执行双引擎异步联网搜索（Bocha 主 + Serper 备 + Redis 缓存）"""
    result = await search_service.search(
        query=request.query,
        count=request.count,
        page=request.page,
        gl=request.gl,
        hl=request.hl,
        autocorrect=request.autocorrect,
        search_type=request.search_type,
        provider=request.provider,
    )
    return WebSearchResponse(**result)


@router.get("/stock/{query}", response_model=StockQueryResponse)
async def stock_query(
    query: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    stock_service: StockService = Depends(get_stock_service),
) -> StockQueryResponse:
    """查询 A 股实时行情（支持中文公司名/代码）或降级查询本地企业财报快照"""
    result = await stock_service.query(query, db=db)
    return StockQueryResponse(**result)


@router.get("/tools", response_model=List[ToolSchemaInfo])
async def list_registered_tools(
    current_user: User = Depends(get_current_user_required),
) -> List[ToolSchemaInfo]:
    """查看当前已注册的全部 Agent 工具及其 OpenAI Function Calling 参数 Schema"""
    registry = build_default_tool_registry()
    return [ToolSchemaInfo(**t) for t in registry.list_tools()]
