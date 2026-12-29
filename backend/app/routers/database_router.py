"""行业数据库探索、安全只读 SQL 与 Text2SQL 路由"""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_required
from app.infra.database import get_db
from app.models.user import User
from app.schemas.database import (
    QueryRequest,
    QueryResponse,
    SeedResultResponse,
    TableDataResponse,
    TableInfo,
    TableSchema,
    Text2SQLRequest,
    Text2SQLResponse,
)
from app.services.database_service import (
    DatabaseExplorerService,
    Text2SQLService,
    get_database_explorer,
    get_text2sql_service,
    seed_industry_database,
)

router = APIRouter(prefix="/database", tags=["Database"])


@router.get("/tables", response_model=List[TableInfo])
async def get_tables(
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    explorer: DatabaseExplorerService = Depends(get_database_explorer),
) -> List[TableInfo]:
    """获取白名单内的行业数据表列表（绝不暴露用户/系统表）"""
    tables = explorer.get_tables(db)
    return [TableInfo(**t) for t in tables]


@router.get("/tables/{table_name}/schema", response_model=TableSchema)
async def get_table_schema(
    table_name: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    explorer: DatabaseExplorerService = Depends(get_database_explorer),
) -> TableSchema:
    """获取指定白名单行业表的结构详情"""
    schema = explorer.get_table_schema(db, table_name)
    return TableSchema(**schema)


@router.get("/tables/{table_name}/data", response_model=TableDataResponse)
async def get_table_data(
    table_name: str,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    order_by: Optional[str] = Query(None),
    order_dir: str = Query("asc"),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    explorer: DatabaseExplorerService = Depends(get_database_explorer),
) -> TableDataResponse:
    """分页浏览指定白名单行业表的数据"""
    data = explorer.get_table_data(
        db=db,
        table_name=table_name,
        limit=limit,
        offset=offset,
        order_by=order_by,
        order_dir=order_dir,
    )
    return TableDataResponse(**data)


@router.post("/query", response_model=QueryResponse)
async def execute_query(
    request: QueryRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    explorer: DatabaseExplorerService = Depends(get_database_explorer),
) -> QueryResponse:
    """执行只读 SQL 查询（仅支持白名单表的 SELECT / WITH）"""
    result = explorer.execute_readonly_query(db, sql=request.sql, limit=request.limit)
    return QueryResponse(**result)


@router.post("/text2sql", response_model=Text2SQLResponse)
async def text2sql_query(
    request: Text2SQLRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    service: Text2SQLService = Depends(get_text2sql_service),
) -> Text2SQLResponse:
    """自然语言转 SQL 并安全执行（支持无 Key 规则引擎自动降级）"""
    result = await service.query(db, question=request.question, intent=request.intent)
    return Text2SQLResponse(**result)


@router.post("/seed", response_model=SeedResultResponse)
async def seed_database(
    force: bool = Query(False, description="是否清空并强制重新灌入示例数据"),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> SeedResultResponse:
    """幂等初始化智慧交通与新能源汽车行业示例数据"""
    result = seed_industry_database(db, force=force)
    return SeedResultResponse(**result)
