"""行业资讯、招投标与定时调度路由（全接口鉴权 + 100% 兼容 frontend/src/api/news.ts）"""

import logging
from typing import Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_required
from app.core.industry_config import get_all_industries, get_industry_config
from app.infra.database import get_db
from app.models.user import User
from app.schemas.news import (
    AllStatsResponse,
    BiddingItemSchema,
    BiddingListResponse,
    BiddingStatsSchema,
    CollectionResponse,
    IndustryDetail,
    IndustryDetailResponse,
    IndustryListResponse,
    IndustrySummary,
    MarkReadResponse,
    NewsDataCheckResponse,
    NewsItemSchema,
    NewsListResponse,
    NewsStatsSchema,
    SchedulerJobInfo,
    SchedulerStatusResponse,
)
from app.services.news_service import NewsCollectionService
from app.services.scheduler_service import SchedulerService, get_scheduler_service

logger = logging.getLogger("app.routers.news")

router = APIRouter(prefix="/news", tags=["Industry News & Bidding"])


def get_news_service(db: Session = Depends(get_db)) -> NewsCollectionService:
    """资讯采集服务依赖工厂（便于测试通过 dependency_overrides 注入 Mock 搜索/招投标服务）"""
    return NewsCollectionService(db)


@router.get("/list", response_model=NewsListResponse)
async def get_news_list(
    category: Optional[str] = Query(None, description="分类：政策/纪要/研报/新闻"),
    industry_id: Optional[str] = Query(None, description="行业ID"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> NewsListResponse:
    """分页获取行业资讯列表及统计信息"""
    items, filtered_total = service.get_news_list(
        category=category,
        industry_id=industry_id,
        limit=limit,
        offset=offset,
    )
    stats = service.get_news_stats(industry_id=industry_id)
    return NewsListResponse(
        success=True,
        data=[NewsItemSchema(**item) for item in items],
        total=filtered_total,
        stats=NewsStatsSchema(**stats),
    )


@router.get("/bidding/list", response_model=BiddingListResponse)
async def get_bidding_list(
    notice_type: Optional[str] = Query(None, description="公告类型：招标/中标"),
    province: Optional[str] = Query(None, description="省份"),
    industry_id: Optional[str] = Query(None, description="行业ID"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> BiddingListResponse:
    """分页获取招投标信息列表及统计信息"""
    items, filtered_total = service.get_bidding_list(
        notice_type=notice_type,
        province=province,
        industry_id=industry_id,
        limit=limit,
        offset=offset,
    )
    stats = service.get_bidding_stats(industry_id=industry_id)
    return BiddingListResponse(
        success=True,
        data=[BiddingItemSchema(**item) for item in items],
        total=filtered_total,
        stats=BiddingStatsSchema(**stats),
    )


@router.get("/stats", response_model=AllStatsResponse)
async def get_all_stats(
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> AllStatsResponse:
    """获取行业资讯与招投标汇总统计"""
    return AllStatsResponse(
        success=True,
        news=NewsStatsSchema(**service.get_news_stats()),
        bidding=BiddingStatsSchema(**service.get_bidding_stats()),
    )


@router.post("/collect", response_model=CollectionResponse)
async def trigger_collection(
    max_news: int = Query(50, ge=1, le=200),
    max_bidding: int = Query(50, ge=1, le=200),
    industry_id: Optional[str] = Query(None, description="行业ID"),
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> CollectionResponse:
    """手动触发指定行业资讯与招投标采集（需登录鉴权 + 并发锁保护）"""
    try:
        result = await service.collect_all(
            max_news=max_news,
            max_bidding=max_bidding,
            industry_id=industry_id,
        )
        news_result = result.get("news") or {}
        bidding_result = result.get("bidding") or {}

        errors = []
        errors.extend(news_result.get("errors") or [])
        errors.extend(bidding_result.get("errors") or [])

        return CollectionResponse(
            success=bool(result.get("success", False)),
            message="采集完成",
            news_collected=int(news_result.get("collected", 0)),
            bidding_collected=int(bidding_result.get("collected", 0)),
            errors=errors[:10],
        )
    except Exception as exc:
        logger.exception("手动触发采集异常: %s", exc)
        return CollectionResponse(
            success=False,
            message=f"采集失败: {exc}",
            errors=[str(exc)],
        )


@router.get("/scheduler/status", response_model=SchedulerStatusResponse)
async def get_scheduler_status(
    current_user: User = Depends(get_current_user_required),
    scheduler: SchedulerService = Depends(get_scheduler_service),
) -> SchedulerStatusResponse:
    """获取纯 asyncio 定时调度器运行状态与计划任务"""
    jobs = scheduler.get_jobs_info()
    return SchedulerStatusResponse(
        success=True,
        running=scheduler.is_running,
        jobs=[SchedulerJobInfo(**job) for job in jobs],
    )


@router.get("/check", response_model=NewsDataCheckResponse)
async def check_data_status(
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> NewsDataCheckResponse:
    """检查资讯与招投标数据就绪状态"""
    news_stats = service.get_news_stats()
    bidding_stats = service.get_bidding_stats()
    return NewsDataCheckResponse(
        success=True,
        has_data=service.has_data(),
        news_count=news_stats["total"],
        bidding_count=bidding_stats["total"],
        news_recent_24h=news_stats.get("recent_24h", 0),
    )


@router.get("/industries", response_model=IndustryListResponse)
async def list_industries(
    current_user: User = Depends(get_current_user_required),
) -> IndustryListResponse:
    """获取全部预定义行业列表"""
    return IndustryListResponse(
        success=True,
        industries=[IndustrySummary(**item) for item in get_all_industries()],
    )


@router.get("/industries/{industry_id}", response_model=IndustryDetailResponse)
async def get_industry(
    industry_id: str,
    current_user: User = Depends(get_current_user_required),
) -> IndustryDetailResponse:
    """获取单个行业关键词配置详情"""
    cfg = get_industry_config(industry_id)
    return IndustryDetailResponse(
        success=True,
        industry=IndustryDetail(
            id=cfg.id,
            name=cfg.name,
            description=cfg.description,
            news_keywords=cfg.news_keywords,
            bidding_keywords=cfg.bidding_keywords,
        ),
    )


@router.patch("/{news_id}/read", response_model=MarkReadResponse)
async def mark_news_read(
    news_id: uuid.UUID,
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> MarkReadResponse:
    """将单条行业资讯标记为已读"""
    item = service.mark_news_read(news_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="资讯不存在",
        )
    return MarkReadResponse(success=True, id=str(item.id), is_read=bool(item.is_read))


@router.patch("/bidding/{bidding_id}/read", response_model=MarkReadResponse)
async def mark_bidding_read(
    bidding_id: uuid.UUID,
    current_user: User = Depends(get_current_user_required),
    service: NewsCollectionService = Depends(get_news_service),
) -> MarkReadResponse:
    """将单条招投标信息标记为已读"""
    item = service.mark_bidding_read(bidding_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="招投标信息不存在",
        )
    return MarkReadResponse(success=True, id=str(item.id), is_read=bool(item.is_read))
