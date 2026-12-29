"""
异步双引擎联网搜索服务与 Agent 工具 (Bocha 主 + Serper 备 + Redis 分布式缓存)

解决原项目痛点：
1. 淘汰阻塞式 `http.client` 与同步 `requests`，全面改用异步 `httpx.AsyncClient`；
2. 淘汰进程内全局字典 `_search_cache`（多 worker 无法共享、无界内存泄漏），改为 Redis 隔离前缀缓存；
3. 未配置搜索 Key 时结构化返回失败提示，不抛未捕获异常打断 Agent 推理链。
"""

import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.agents.tools.base import BaseTool, ToolContext, ToolResult
from app.core.config import Settings, get_settings
from app.infra.redis_client import RedisCache, get_redis_cache

logger = logging.getLogger("app.agents.tools.web_search")


def _cache_key(provider: str, query: str, count: int, page: int) -> str:
    digest = hashlib.sha256(f"{query.strip().lower()}|{count}|{page}".encode("utf-8")).hexdigest()[:16]
    return f"websearch:{provider}:{digest}"


class WebSearchService:
    """支持 Bocha AI 与 Serper 双引擎的异步联网搜索服务"""

    SERPER_ENDPOINT = "https://google.serper.dev/search"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        redis_cache: Optional[RedisCache] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.redis_cache = redis_cache or get_redis_cache()
        self._http_client = http_client

    def _resolve_provider(self, preferred: Optional[str]) -> Optional[str]:
        pref = (preferred or "").strip().lower()
        if pref == "bocha":
            return "bocha" if self.settings.bocha_api_key else None
        if pref == "serper":
            return "serper" if self.settings.serper_api_key else None
        if self.settings.bocha_api_key:
            return "bocha"
        if self.settings.serper_api_key:
            return "serper"
        return None

    async def _post_json(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self._http_client is not None:
            resp = await self._http_client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def _search_bocha(self, query: str, count: int, page: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        auth = self.settings.bocha_api_key.strip()
        if not auth.lower().startswith("bearer "):
            auth = f"Bearer {auth}"
        raw = await self._post_json(
            self.settings.bocha_endpoint,
            headers={"Authorization": auth, "Content-Type": "application/json"},
            payload={"query": query, "summary": True, "count": count, "page": page},
        )
        value_list = raw.get("data", {}).get("webPages", {}).get("value", []) or []
        items: List[Dict[str, Any]] = []
        for idx, entry in enumerate(value_list, start=1):
            url = str(entry.get("url") or "")
            snippet = str(entry.get("snippet") or entry.get("summary") or "")
            if not url or not snippet:
                continue
            items.append(
                {
                    "type": "organic",
                    "title": str(entry.get("name") or ""),
                    "link": url,
                    "snippet": snippet,
                    "summary": str(entry.get("summary") or snippet),
                    "site_name": str(entry.get("siteName") or ""),
                    "site_icon": str(entry.get("siteIcon") or ""),
                    "position": idx,
                    "source": "bocha",
                }
            )
        return items, raw

    async def _search_serper(
        self,
        query: str,
        count: int,
        page: int,
        gl: str,
        hl: str,
        autocorrect: bool,
        search_type: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        raw = await self._post_json(
            self.SERPER_ENDPOINT,
            headers={"X-API-KEY": self.settings.serper_api_key.strip(), "Content-Type": "application/json"},
            payload={
                "q": query,
                "num": count,
                "gl": gl,
                "hl": hl,
                "autocorrect": autocorrect,
                "page": page,
                "type": search_type,
            },
        )
        items: List[Dict[str, Any]] = []
        kg = raw.get("knowledgeGraph")
        if isinstance(kg, dict):
            items.append(
                {
                    "type": "knowledgeGraph",
                    "title": str(kg.get("title") or ""),
                    "link": str(kg.get("descriptionLink") or ""),
                    "snippet": str(kg.get("description") or ""),
                    "summary": str(kg.get("description") or ""),
                    "site_name": str(kg.get("descriptionSource") or ""),
                    "source": "serper",
                }
            )
        for entry in raw.get("organic", []) or []:
            items.append(
                {
                    "type": "organic",
                    "title": str(entry.get("title") or ""),
                    "link": str(entry.get("link") or ""),
                    "snippet": str(entry.get("snippet") or ""),
                    "summary": str(entry.get("snippet") or ""),
                    "position": entry.get("position"),
                    "source": "serper",
                }
            )
        return items[:count], raw

    async def search(
        self,
        query: str,
        count: int = 5,
        page: int = 1,
        gl: str = "cn",
        hl: str = "zh-cn",
        autocorrect: bool = True,
        search_type: str = "search",
        provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        q_clean = (query or "").strip()
        if not q_clean:
            return {"success": False, "message": "搜索关键词不能为空", "query": query, "provider": "", "cached": False, "results": []}

        chosen = self._resolve_provider(provider)
        if chosen is None:
            return {
                "success": False,
                "message": "未配置搜索 API Key (BOCHA_API_KEY / SERPER_API_KEY)",
                "query": q_clean,
                "provider": provider or "none",
                "cached": False,
                "results": [],
            }

        key = _cache_key(chosen, q_clean, count, page)
        cached_payload = self.redis_cache.get(key)
        if isinstance(cached_payload, dict) and "results" in cached_payload:
            return {
                "success": True,
                "message": None,
                "query": q_clean,
                "provider": chosen,
                "cached": True,
                "results": cached_payload["results"],
                "raw_results": cached_payload.get("raw_results"),
            }

        try:
            if chosen == "bocha":
                items, raw = await self._search_bocha(q_clean, count=count, page=page)
            else:
                items, raw = await self._search_serper(
                    q_clean,
                    count=count,
                    page=page,
                    gl=gl,
                    hl=hl,
                    autocorrect=autocorrect,
                    search_type=search_type,
                )
        except Exception as exc:
            logger.warning("联网搜索失败 (provider=%s, query=%s): %s", chosen, q_clean, exc)
            return {
                "success": False,
                "message": f"搜索请求失败 ({chosen}): {exc}",
                "query": q_clean,
                "provider": chosen,
                "cached": False,
                "results": [],
            }

        self.redis_cache.set(
            key,
            {"results": items, "raw_results": raw},
            expire=max(60, int(self.settings.web_search_cache_ttl)),
        )
        return {
            "success": True,
            "message": None,
            "query": q_clean,
            "provider": chosen,
            "cached": False,
            "results": items,
            "raw_results": raw,
        }


class WebSearchTool(BaseTool):
    """联网实时资讯搜索工具"""

    name = "web_search"
    description = "通过 Bocha AI 或 Serper 检索最新互联网资讯、行业新闻、公告与公开统计数据。"
    parameters_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"},
            "count": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            "page": {"type": "integer", "default": 1, "minimum": 1, "maximum": 10},
        },
        "required": ["query"],
    }

    def __init__(self, search_service: Optional[WebSearchService] = None) -> None:
        self.search_service = search_service or WebSearchService()

    async def execute(self, params: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        res = await self.search_service.search(
            query=str(params.get("query") or ""),
            count=max(1, min(int(params.get("count", 5)), 20)),
            page=max(1, min(int(params.get("page", 1)), 10)),
        )
        items = res.get("results") or []
        sources = [
            {
                "url": item.get("link", ""),
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "site_name": item.get("site_name", ""),
                "source": "web",
            }
            for item in items
        ]
        summary = (
            f"联网搜索({res.get('provider')})返回 {len(items)} 条结果"
            if res.get("success")
            else str(res.get("message") or "搜索失败")
        )
        return ToolResult(
            tool_name=self.name,
            success=bool(res.get("success")),
            data=res,
            summary=summary,
            sources=sources,
            error=None if res.get("success") else res.get("message"),
            cached=bool(res.get("cached")),
        )
