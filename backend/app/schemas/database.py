"""行业数据库探索与 Text2SQL Pydantic Schemas（严格对齐 frontend/src/api/database.ts）"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TableInfo(BaseModel):
    """数据表概览信息"""

    name: str
    size: str
    column_count: int
    row_count: int


class ColumnInfo(BaseModel):
    """数据列元数据"""

    name: str
    type: str
    max_length: Optional[int] = None
    nullable: bool
    default: Optional[str] = None


class IndexInfo(BaseModel):
    """索引信息"""

    name: str
    definition: str


class TableSchema(BaseModel):
    """表结构详情"""

    table_name: str
    columns: List[ColumnInfo]
    primary_keys: List[str]
    indexes: List[IndexInfo]


class TableDataResponse(BaseModel):
    """表数据分页响应"""

    table_name: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    total: int
    limit: int
    offset: int


class QueryRequest(BaseModel):
    """只读 SQL 查询请求"""

    sql: str = Field(..., min_length=1, description="SQL 查询语句（仅支持只读 SELECT / WITH）")
    limit: int = Field(100, ge=1, le=1000, description="返回行数上限")


class QueryResponse(BaseModel):
    """只读 SQL 查询响应"""

    columns: List[str]
    rows: List[Dict[str, Any]]
    row_count: int


class Text2SQLRequest(BaseModel):
    """Text2SQL 自然语言查询请求"""

    question: str = Field(..., min_length=1, description="自然语言问题")
    intent: str = Field("stats", description="查询意图: stats/trend/comparison/detail")


class Text2SQLResponse(BaseModel):
    """Text2SQL 响应（无顶层 status 字段，兼容前端 Axios 拦截器）"""

    success: bool
    sql: str = ""
    explanation: str = ""
    data: List[Dict[str, Any]] = Field(default_factory=list)
    columns: List[str] = Field(default_factory=list)
    visualization_hint: str = "table"
    confidence: Optional[float] = None
    row_count: int = 0
    error: Optional[str] = None


class SeedResultResponse(BaseModel):
    """行业示例数据幂等初始化结果"""

    seeded: bool
    industry_stats: int
    company_data: int
    policy_data: int
