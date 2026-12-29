"""行业资讯、招投标与采集任务 ORM 模型（SQLAlchemy 2.0 跨方言 + 时区安全）"""

from datetime import datetime
from typing import Any, Dict, Optional
import uuid

from sqlalchemy import Boolean, DateTime, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.database import Base
from app.models.base import TimestampMixin, utc_now


class IndustryNews(Base, TimestampMixin):
    """行业资讯表"""

    __tablename__ = "industry_news"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    industry_id: Mapped[str] = mapped_column(
        String(50),
        index=True,
        nullable=False,
        default="smart_transportation",
        comment="行业ID",
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False, comment="资讯标题")
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="资讯内容/摘要")
    source: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, comment="来源")
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="来源链接")
    category: Mapped[str] = mapped_column(
        String(50),
        index=True,
        nullable=False,
        default="新闻",
        comment="分类：政策/纪要/研报/新闻",
    )
    department: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, comment="发布部门/机构")
    publish_time: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=True,
        comment="发布时间",
    )
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=False,
        default=utc_now,
        comment="采集时间",
    )
    keywords: Mapped[Optional[str]] = mapped_column(String(500), nullable=True, comment="关键词")
    is_read: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否已读")

    def to_dict(self) -> Dict[str, Any]:
        """序列化为兼容前端 `NewsItem` TS 接口的字典（字符串字段统一兜底为 ''）"""
        return {
            "id": str(self.id),
            "industry_id": self.industry_id or "smart_transportation",
            "title": self.title or "",
            "content": self.content or "",
            "source": self.source or "",
            "source_url": self.source_url or "",
            "category": self.category or "新闻",
            "department": self.department or "",
            "publish_time": self.publish_time.isoformat() if self.publish_time else "",
            "collected_at": self.collected_at.isoformat() if self.collected_at else "",
            "keywords": self.keywords or "",
            "is_read": bool(self.is_read),
            "created_at": self.created_at.isoformat() if self.created_at else "",
        }


class BiddingInfo(Base, TimestampMixin):
    """招投标信息表"""

    __tablename__ = "bidding_info"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    industry_id: Mapped[str] = mapped_column(
        String(50),
        index=True,
        nullable=False,
        default="smart_transportation",
        comment="行业ID",
    )
    bid_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        index=True,
        nullable=False,
        comment="招投标项目唯一ID",
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False, comment="项目标题")
    notice_type: Mapped[str] = mapped_column(
        String(50),
        index=True,
        nullable=False,
        default="招标",
        comment="公告类型：招标/中标/采购等",
    )
    province: Mapped[Optional[str]] = mapped_column(String(50), index=True, nullable=True, comment="省份")
    city: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, comment="城市")
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="详细内容")
    publish_time: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=True,
        comment="发布时间",
    )
    source: Mapped[str] = mapped_column(String(200), nullable=False, default="81api", comment="数据来源")
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=False,
        default=utc_now,
        comment="采集时间",
    )
    is_read: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否已读")

    def to_dict(self) -> Dict[str, Any]:
        """序列化为兼容前端 `BiddingItem` TS 接口的字典（字符串字段统一兜底为 ''）"""
        return {
            "id": str(self.id),
            "industry_id": self.industry_id or "smart_transportation",
            "bid_id": self.bid_id or "",
            "title": self.title or "",
            "notice_type": self.notice_type or "招标",
            "province": self.province or "",
            "city": self.city or "",
            "content": self.content or "",
            "publish_time": self.publish_time.isoformat() if self.publish_time else "",
            "source": self.source or "",
            "collected_at": self.collected_at.isoformat() if self.collected_at else "",
            "is_read": bool(self.is_read),
            "created_at": self.created_at.isoformat() if self.created_at else "",
        }


class NewsCollectionTask(Base):
    """资讯采集任务审计记录表"""

    __tablename__ = "news_collection_tasks"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False, comment="任务类型：news/bidding")
    industry_id: Mapped[Optional[str]] = mapped_column(String(50), index=True, nullable=True, comment="行业ID")
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        comment="状态：pending/running/completed/failed",
    )
    total_collected: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="本次新增采集数量")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="错误信息")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, comment="开始时间")
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, comment="完成时间")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "task_type": self.task_type,
            "industry_id": self.industry_id or "",
            "status": self.status,
            "total_collected": self.total_collected,
            "error_message": self.error_message or "",
            "started_at": self.started_at.isoformat() if self.started_at else "",
            "completed_at": self.completed_at.isoformat() if self.completed_at else "",
            "created_at": self.created_at.isoformat() if self.created_at else "",
        }
