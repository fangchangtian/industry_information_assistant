"""
招投标信息服务（81API 异步客户端 + URL 安全编码 + Redis 缓存 + 本地数据库降级）

解决原项目痛点：
1. 淘汰裸 `os.getenv("BID_APP_CODE")` 与 `print()` 告警，统一接入 `Settings` 与结构化日志；
2. 修复中文关键词未 URL 编码直接拼接路径的隐患（统一使用 `urllib.parse.quote`）；
3. SSL 证书验证改为配置项 `bid_verify_ssl`（默认兼容 81API 历史证书问题，生产可开启校验）；
4. 接入 Redis 缓存 (`bidding:{endpoint}:{hash}`) 与 403 配额用尽熔断标记；
5. 未配置 `BID_APP_CODE` 时支持安全降级查询本地 `bidding_info` 表，保障离线可用。
"""

from dataclasses import dataclass
import hashlib
import logging
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.news import BiddingInfo

logger = logging.getLogger("app.services.bidding")


def _is_usable_api_key(value: str) -> bool:
    cleaned = (value or "").strip()
    return bool(cleaned) and not cleaned.startswith("your-")


def _cache_key(endpoint: str, keyword: str, page: int) -> str:
    digest = hashlib.sha256(f"{endpoint}|{keyword.strip().lower()}|{page}".encode("utf-8")).hexdigest()[:16]
    return f"bidding:{digest}"


@dataclass(frozen=True)
class BidRecord:
    """招投标结构化记录"""

    id: str
    title: str
    notice_type: str
    province: str
    city: str
    publish_time: str
    source: str = "81api"

    @classmethod
    def from_api_dict(cls, data: Dict[str, Any]) -> "BidRecord":
        return cls(
            id=str(data.get("bid") or data.get("id") or ""),
            title=str(data.get("title") or ""),
            notice_type=str(data.get("noticeType") or data.get("notice_type") or ""),
            province=str(data.get("province") or ""),
            city=str(data.get("city") or ""),
            publish_time=str(data.get("publishTime") or data.get("publish_time") or ""),
            source="81api",
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "notice_type": self.notice_type,
            "province": self.province,
            "city": self.city,
            "publish_time": self.publish_time,
            "source": self.source,
        }


class BiddingService:
    """招投标异步检索服务"""

    ENDPOINTS = {
        "win_bid": "/queryWinBid",
        "bid": "/queryBid",
        "detail": "/queryBidDetail",
    }

    def __init__(
        self,
        settings: Optional[Settings] = None,
        redis_cache: Optional[RedisCache] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.redis_cache = redis_cache or get_redis_cache()
        self._http_client = http_client

    def has_api_key(self) -> bool:
        """判断是否已配置可用的 81API 密钥"""
        return _is_usable_api_key(self.settings.bid_app_code)

    async def _get(self, url: str, headers: Dict[str, str]) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.get(url, headers=headers)
        async with httpx.AsyncClient(timeout=15.0, verify=self.settings.bid_verify_ssl) as client:
            return await client.get(url, headers=headers)

    async def _search_remote(self, endpoint: str, keyword: str, page: int = 1) -> Dict[str, Any]:
        cleaned_keyword = (keyword or "").strip()
        if not self.has_api_key():
            return {
                "success": False,
                "error": "招投标API未配置，请设置 BID_APP_CODE 环境变量",
                "results": [],
                "total": 0,
            }
        if not cleaned_keyword:
            return {
                "success": False,
                "error": "请提供搜索关键词",
                "results": [],
                "total": 0,
            }

        key = _cache_key(endpoint, cleaned_keyword, page)
        cached = self.redis_cache.get(key)
        if isinstance(cached, dict) and cached.get("success"):
            return {**cached, "cached": True}

        encoded_kw = quote(cleaned_keyword, safe="")
        base_url = self.settings.bid_base_url.rstrip("/")
        url = f"{base_url}{endpoint}/{encoded_kw}/{page}"
        headers = {"Authorization": f"APPCODE {self.settings.bid_app_code.strip()}"}

        try:
            response = await self._get(url, headers=headers)
            if response.status_code == 200:
                payload = response.json()
                if str(payload.get("status")) == "200":
                    result_data = payload.get("data") or {}
                    items = result_data.get("list") or []
                    total = int(result_data.get("total") or 0)
                    results = [BidRecord.from_api_dict(item).to_dict() for item in items]
                    result_envelope: Dict[str, Any] = {
                        "success": True,
                        "results": results,
                        "total": total,
                        "page": page,
                        "count": len(results),
                        "message": str(payload.get("message") or ""),
                        "cached": False,
                    }
                    self.redis_cache.set(key, result_envelope, expire=self.settings.bidding_cache_ttl)
                    return result_envelope

                return {
                    "success": False,
                    "error": str(payload.get("message") or "招投标查询失败"),
                    "results": [],
                    "total": 0,
                }

            if response.status_code == 403:
                header_err = str(response.headers.get("x-ca-error-message") or "")
                body_err = response.text or ""
                if "quota" in header_err.lower() or "quota" in body_err.lower() or "配额" in body_err:
                    logger.warning("招投标 81API 配额已用尽 (keyword=%s)", cleaned_keyword)
                    return {
                        "success": False,
                        "error": "API 调用配额已用尽，请续费或等待配额重置",
                        "results": [],
                        "total": 0,
                        "quota_exhausted": True,
                    }

            return {
                "success": False,
                "error": f"HTTP {response.status_code}",
                "results": [],
                "total": 0,
            }
        except httpx.TimeoutException:
            logger.warning("招投标 81API 请求超时 (keyword=%s)", cleaned_keyword)
            return {
                "success": False,
                "error": "请求超时",
                "results": [],
                "total": 0,
            }
        except Exception as exc:
            logger.warning("招投标 81API 请求异常 (keyword=%s): %s", cleaned_keyword, exc)
            return {
                "success": False,
                "error": str(exc),
                "results": [],
                "total": 0,
            }

    @staticmethod
    def _fallback_query_db(
        db: Session,
        keyword: str,
        category: Optional[str] = None,
        page: int = 1,
        page_size: int = 10,
    ) -> Dict[str, Any]:
        cleaned = (keyword or "").strip()
        query = db.query(BiddingInfo).order_by(BiddingInfo.collected_at.desc())
        if cleaned:
            like_pattern = f"%{cleaned}%"
            query = query.filter(
                or_(
                    BiddingInfo.title.ilike(like_pattern),
                    BiddingInfo.content.ilike(like_pattern),
                    BiddingInfo.province.ilike(like_pattern),
                    BiddingInfo.city.ilike(like_pattern),
                )
            )
        if category:
            if "招标" in category:
                query = query.filter(
                    or_(
                        BiddingInfo.notice_type.ilike("%招标%"),
                        BiddingInfo.notice_type.ilike("%采购%"),
                        BiddingInfo.notice_type.ilike("%询价%"),
                    )
                )
            elif "中标" in category:
                query = query.filter(
                    or_(
                        BiddingInfo.notice_type.ilike("%中标%"),
                        BiddingInfo.notice_type.ilike("%结果%"),
                    )
                )

        total = query.count()
        offset = max(0, (page - 1) * page_size)
        rows = query.offset(offset).limit(page_size).all()
        results = [
            {
                "id": row.bid_id,
                "title": row.title,
                "notice_type": row.notice_type,
                "province": row.province or "",
                "city": row.city or "",
                "publish_time": row.publish_time.isoformat() if row.publish_time else "",
                "source": "local_bidding_db",
                "content": row.content or "",
            }
            for row in rows
        ]
        return {
            "success": True,
            "results": results,
            "total": total,
            "page": page,
            "count": len(results),
            "source": "local_bidding_db",
            "cached": False,
        }

    async def search_bid_notices(self, keyword: str, page: int = 1) -> Dict[str, Any]:
        """搜索招标公告"""
        return await self._search_remote(self.ENDPOINTS["bid"], keyword=keyword, page=page)

    async def search_win_bids(self, keyword: str, page: int = 1) -> Dict[str, Any]:
        """搜索中标公告"""
        return await self._search_remote(self.ENDPOINTS["win_bid"], keyword=keyword, page=page)

    async def search_bids(
        self,
        keyword: str,
        category: Optional[str] = None,
        page: int = 1,
        page_size: int = 10,
        db: Optional[Session] = None,
    ) -> Dict[str, Any]:
        """统一招投标查询入口：优先 81API，未配置密钥且传入 `db` 时安全降级查询本地库"""
        if self.has_api_key():
            endpoint = self.ENDPOINTS["bid"] if (category and "招标" in category) else self.ENDPOINTS["win_bid"]
            return await self._search_remote(endpoint, keyword=keyword, page=page)
        if db is not None:
            return self._fallback_query_db(db=db, keyword=keyword, category=category, page=page, page_size=page_size)
        return {
            "success": False,
            "error": "招投标API未配置，请设置 BID_APP_CODE 环境变量",
            "results": [],
            "total": 0,
        }

    async def get_bid_detail(self, bid_id: str) -> Dict[str, Any]:
        """查询标书详情"""
        cleaned_id = (bid_id or "").strip()
        if not self.has_api_key():
            return {
                "success": False,
                "error": "招投标API未配置，请设置 BID_APP_CODE 环境变量",
                "data": None,
            }
        if not cleaned_id:
            return {
                "success": False,
                "error": "标书 ID 不能为空",
                "data": None,
            }

        encoded_id = quote(cleaned_id, safe="")
        base_url = self.settings.bid_base_url.rstrip("/")
        url = f"{base_url}{self.ENDPOINTS['detail']}/{encoded_id}"
        headers = {"Authorization": f"APPCODE {self.settings.bid_app_code.strip()}"}

        try:
            response = await self._get(url, headers=headers)
            if response.status_code == 200:
                payload = response.json()
                if str(payload.get("status")) == "200":
                    return {
                        "success": True,
                        "data": payload.get("data") or {},
                        "message": str(payload.get("message") or ""),
                    }
                return {
                    "success": False,
                    "error": str(payload.get("message") or "查询失败"),
                    "data": None,
                }
            return {
                "success": False,
                "error": f"HTTP {response.status_code}",
                "data": None,
            }
        except Exception as exc:
            logger.warning("查询标书详情异常 (bid_id=%s): %s", cleaned_id, exc)
            return {
                "success": False,
                "error": str(exc),
                "data": None,
            }

    @staticmethod
    def format_results(results: List[Dict[str, Any]]) -> str:
        """将招投标列表格式化为可读摘要"""
        if not results:
            return "未找到相关招投标信息"
        lines: List[str] = []
        for idx, item in enumerate(results, start=1):
            location = item.get("province", "")
            if item.get("city"):
                location = f"{location} {item['city']}".strip()
            lines.append(
                f"{idx}. {item.get('title', '无标题')} | "
                f"类型: {item.get('notice_type', '-')} | "
                f"地区: {location or '-'} | "
                f"时间: {item.get('publish_time', '-')}"
            )
        return "\n".join(lines)


def get_bidding_service() -> BiddingService:
    """获取招投标服务实例（便于 FastAPI Depends 覆盖）"""
    return BiddingService()
