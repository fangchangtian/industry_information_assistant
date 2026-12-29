"""
行业数据 ORM 模型（SQLAlchemy 2.0 跨方言实现）

用于行业数据库可视化探索与 Text2SQL 安全查询，包含三张白名单业务表：
1. `industry_stats` - 行业统计数据
2. `company_data` - 企业财务与运营数据
3. `policy_data` - 行业政策法规数据

重构亮点：
- 统一采用 `Uuid(as_uuid=True)` 与 `JsonVariant`（PostgreSQL -> JSONB, SQLite -> JSON），兼容本地极速单元测试；
- 复用 `TimestampMixin`（带 UTC 时区），消除弃用的 `datetime.utcnow`。
"""

from datetime import date
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import Date, Float, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.database import Base
from app.models.base import JsonVariant, TimestampMixin


class IndustryStats(TimestampMixin, Base):
    """行业统计数据表"""

    __tablename__ = "industry_stats"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    industry_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True, comment="行业名称")
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True, comment="指标名称")
    metric_value: Mapped[float] = mapped_column(Float, nullable=False, comment="指标值")
    unit: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, comment="单位")
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True, comment="年份")
    quarter: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="季度(1-4)")
    month: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="月份(1-12)")
    region: Mapped[str] = mapped_column(String(50), nullable=False, default="全国", comment="地区")
    source: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, comment="数据来源")
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="来源链接")
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="备注说明")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "industry_name": self.industry_name,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "year": self.year,
            "quarter": self.quarter,
            "region": self.region,
            "source": self.source,
        }


class CompanyData(TimestampMixin, Base):
    """企业财务与运营数据表"""

    __tablename__ = "company_data"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    company_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True, comment="企业名称")
    stock_code: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, comment="股票代码")
    industry: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True, comment="所属行业")
    sub_industry: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, comment="细分行业")

    # 财务数据
    revenue: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="营收(亿元)")
    net_profit: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="净利润(亿元)")
    gross_margin: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="毛利率(%)")
    market_cap: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="市值(亿元)")

    # 运营数据
    employees: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="员工数")
    market_share: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="市场份额(%)")

    # 时间维度
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True, comment="年份")
    quarter: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="季度")

    # 元数据
    data_source: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, comment="数据来源")
    extra_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(JsonVariant, nullable=True, comment="扩展数据")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "company_name": self.company_name,
            "stock_code": self.stock_code,
            "industry": self.industry,
            "sub_industry": self.sub_industry,
            "revenue": self.revenue,
            "net_profit": self.net_profit,
            "gross_margin": self.gross_margin,
            "market_cap": self.market_cap,
            "employees": self.employees,
            "market_share": self.market_share,
            "year": self.year,
            "quarter": self.quarter,
            "data_source": self.data_source,
        }


class PolicyData(TimestampMixin, Base):
    """行业政策法规数据表"""

    __tablename__ = "policy_data"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    policy_name: Mapped[str] = mapped_column(String(500), nullable=False, comment="政策名称")
    policy_number: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, comment="政策文号")
    department: Mapped[str] = mapped_column(String(200), nullable=False, index=True, comment="发布部门")
    level: Mapped[str] = mapped_column(String(50), nullable=False, default="国家级", comment="政策级别")

    # 时间
    publish_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, index=True, comment="发布日期")
    effective_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, comment="生效日期")
    expiry_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, comment="失效日期")

    # 内容
    category: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True, comment="政策类别")
    industry: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True, comment="相关行业")
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="政策摘要")
    key_points: Mapped[Optional[List[Any]]] = mapped_column(JsonVariant, nullable=True, comment="关键要点")
    full_text_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="全文链接")

    # 影响
    impact_level: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, comment="影响程度")
    affected_entities: Mapped[Optional[List[Any]]] = mapped_column(JsonVariant, nullable=True, comment="受影响主体")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "policy_name": self.policy_name,
            "policy_number": self.policy_number,
            "department": self.department,
            "level": self.level,
            "publish_date": self.publish_date.isoformat() if self.publish_date else None,
            "category": self.category,
            "industry": self.industry,
            "summary": self.summary,
            "impact_level": self.impact_level,
        }
