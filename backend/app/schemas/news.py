"""行业资讯、招投标与定时调度 Pydantic v2 响应契约（100% 对齐 frontend/src/api/news.ts，无顶层 status 字段）"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class NewsItemSchema(BaseModel):
    id: str
    industry_id: str = "smart_transportation"
    title: str
    content: str = ""
    source: str = ""
    source_url: str = ""
    category: str = "新闻"
    department: str = ""
    publish_time: str = ""
    collected_at: str = ""
    keywords: str = ""
    is_read: bool = False
    created_at: str = ""


class BiddingItemSchema(BaseModel):
    id: str
    industry_id: str = "smart_transportation"
    bid_id: str
    title: str
    notice_type: str = "招标"
    province: str = ""
    city: str = ""
    content: str = ""
    publish_time: str = ""
    source: str = "81api"
    collected_at: str = ""
    is_read: bool = False
    created_at: str = ""


class NewsStatsSchema(BaseModel):
    total: int = 0
    recent_24h: int = 0
    by_category: Dict[str, int] = Field(default_factory=dict)


class BiddingStatsSchema(BaseModel):
    total: int = 0
    by_type: Dict[str, int] = Field(default_factory=dict)
    by_province: Dict[str, int] = Field(default_factory=dict)


class NewsListResponse(BaseModel):
    success: bool = True
    data: List[NewsItemSchema] = Field(default_factory=list)
    total: int = 0
    stats: Optional[NewsStatsSchema] = None


class BiddingListResponse(BaseModel):
    success: bool = True
    data: List[BiddingItemSchema] = Field(default_factory=list)
    total: int = 0
    stats: Optional[BiddingStatsSchema] = None


class AllStatsResponse(BaseModel):
    success: bool = True
    news: NewsStatsSchema
    bidding: BiddingStatsSchema


class CollectionResponse(BaseModel):
    success: bool
    message: str
    news_collected: int = 0
    bidding_collected: int = 0
    errors: List[str] = Field(default_factory=list)


class IndustrySummary(BaseModel):
    id: str
    name: str
    description: str


class IndustryListResponse(BaseModel):
    success: bool = True
    industries: List[IndustrySummary] = Field(default_factory=list)


class IndustryDetail(BaseModel):
    id: str
    name: str
    description: str
    news_keywords: List[str] = Field(default_factory=list)
    bidding_keywords: List[str] = Field(default_factory=list)


class IndustryDetailResponse(BaseModel):
    success: bool = True
    industry: IndustryDetail


class NewsDataCheckResponse(BaseModel):
    success: bool = True
    has_data: bool = False
    news_count: int = 0
    bidding_count: int = 0
    news_recent_24h: int = 0


class SchedulerJobInfo(BaseModel):
    id: str
    name: str
    next_run_time: Optional[str] = None
    trigger: str


class SchedulerStatusResponse(BaseModel):
    success: bool = True
    running: bool = False
    jobs: List[SchedulerJobInfo] = Field(default_factory=list)


class MarkReadResponse(BaseModel):
    success: bool = True
    id: str
    is_read: bool = True
    message: str = "已标记为已读"
