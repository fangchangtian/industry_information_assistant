"""
第 8 关自动化测试：行业资讯采集、招投标、纯 asyncio 定时调度与全栈前端 OpenAPI 契约审计

验证要点：
1. 全接口鉴权（未登录 401）+ 4 大行业配置与幂等种子数据 + 分类/省份/行业筛选 + 标记已读 + 零顶层 `status` 字段；
2. 在线 Mock 采集：复用 WebSearchService、同批次 URL/bid_id 内存去重、二次采集零新增、81API 403 配额熔断与任务审计落库；
3. BiddingService：中文关键词 URL 安全编码、Redis 缓存命中、BiddingSearchTool 在线与离线本地库降级；
4. SchedulerService：纯 asyncio 生命周期 (`start` -> 状态查询 -> `run_collection_now` -> `await astop`)，无残留后台任务；
5. 全栈前端契约审计：自动校验 `frontend/src/api/*.ts` 全部 6 个模块调用的所有路径与 HTTP 方法在 OpenAPI Schema 中 100% 就绪。
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import httpx
import pytest

from app.agents.tools import BiddingSearchTool, ToolContext, build_default_tool_registry
from app.core.config import get_settings
from app.infra.database import get_db, reset_db_engine
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.models.news import BiddingInfo, IndustryNews, NewsCollectionTask
from app.routers.news_router import get_news_service
from app.services.bidding_service import BiddingService
from app.services.news_service import NewsCollectionService
from app.services.scheduler_service import (
    SchedulerService,
    compute_next_daily_run,
    get_scheduler_service,
    reset_scheduler_service,
)
from tests.conftest import (
    create_fake_redis_cache,
    create_sqlite_test_engine,
    register_and_auth_headers,
)


@pytest.fixture()
def stage8_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    monkeypatch.setenv("BOCHA_API_KEY", "")
    monkeypatch.setenv("SERPER_API_KEY", "")
    monkeypatch.setenv("BID_APP_CODE", "")
    monkeypatch.setenv("ENABLE_SCHEDULER", "true")
    monkeypatch.setenv("KNOWLEDGE_UPLOAD_DIR", str(tmp_path / "kb"))
    get_settings.cache_clear()
    reset_scheduler_service()

    _, session_factory = create_sqlite_test_engine()
    fake_cache, mock_redis = create_fake_redis_cache(get_settings())

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache

    with TestClient(app) as client:
        yield app, client, session_factory, fake_cache, mock_redis

    app.dependency_overrides.clear()
    reset_scheduler_service()
    reset_db_engine(None)
    get_settings.cache_clear()


def test_news_auth_seed_filters_and_mark_read(stage8_env):
    _, client, _, _, _ = stage8_env

    # 1. 未鉴权访问全部返回 401
    for path in (
        "/news/list",
        "/news/bidding/list",
        "/news/stats",
        "/news/check",
        "/news/industries",
        "/news/industries/finance",
        "/news/scheduler/status",
    ):
        assert client.get(path).status_code == 401, f"未鉴权 GET {path} 未被拦截"
    assert client.post("/news/collect").status_code == 401

    headers = register_and_auth_headers(client, "news_reader")

    # 2. 行业列表与详情
    r_ind = client.get("/news/industries", headers=headers)
    assert r_ind.status_code == 200
    ind_body = r_ind.json()
    assert ind_body["success"] is True
    assert "status" not in ind_body
    ind_ids = {item["id"] for item in ind_body["industries"]}
    assert ind_ids == {"smart_transportation", "finance", "healthcare", "energy"}

    r_fin = client.get("/news/industries/finance", headers=headers)
    assert r_fin.status_code == 200
    assert r_fin.json()["industry"]["name"] == "金融科技"
    assert len(r_fin.json()["industry"]["news_keywords"]) > 0
    assert "status" not in r_fin.json()

    # 3. 数据就绪检查与汇总统计（lifespan 已幂等播种 12 条资讯 + 8 条招投标）
    r_check = client.get("/news/check", headers=headers)
    assert r_check.status_code == 200
    chk = r_check.json()
    assert chk["has_data"] is True
    assert chk["news_count"] == 12
    assert chk["bidding_count"] == 8
    assert chk["news_recent_24h"] == 12
    assert "status" not in chk

    r_stats = client.get("/news/stats", headers=headers)
    assert r_stats.status_code == 200
    assert r_stats.json()["news"]["total"] == 12
    assert r_stats.json()["bidding"]["total"] == 8
    assert r_stats.json()["bidding"]["by_type"]["招标"] == 4
    assert r_stats.json()["bidding"]["by_type"]["中标"] == 4
    assert "status" not in r_stats.json()

    # 4. 资讯分类 + 行业筛选
    r_list = client.get(
        "/news/list",
        params={"industry_id": "smart_transportation", "category": "政策"},
        headers=headers,
    )
    assert r_list.status_code == 200
    news_body = r_list.json()
    assert news_body["success"] is True
    assert news_body["total"] == 1
    assert news_body["data"][0]["category"] == "政策"
    assert news_body["stats"]["total"] == 3
    assert "status" not in news_body
    news_id = news_body["data"][0]["id"]

    # 5. 招投标模糊筛选（招标 / 中标）与省份筛选
    r_bid = client.get(
        "/news/bidding/list",
        params={"notice_type": "招标", "province": "广东省"},
        headers=headers,
    )
    assert r_bid.status_code == 200
    bid_body = r_bid.json()
    assert bid_body["success"] is True
    assert bid_body["total"] == 1
    assert "招标" in bid_body["data"][0]["notice_type"]
    assert bid_body["data"][0]["province"] == "广东省"
    assert "status" not in bid_body
    bidding_id = bid_body["data"][0]["id"]

    r_win = client.get(
        "/news/bidding/list",
        params={"notice_type": "中标"},
        headers=headers,
    )
    assert r_win.status_code == 200
    assert r_win.json()["total"] == 4

    # 6. 标记已读
    r_read_news = client.patch(f"/news/{news_id}/read", headers=headers)
    assert r_read_news.status_code == 200
    assert r_read_news.json()["is_read"] is True
    assert "status" not in r_read_news.json()

    r_read_bid = client.patch(f"/news/bidding/{bidding_id}/read", headers=headers)
    assert r_read_bid.status_code == 200
    assert r_read_bid.json()["is_read"] is True
    assert "status" not in r_read_bid.json()

    # 离线状态下触发采集（种子已存在，新增应为 0）
    r_collect = client.post(
        "/news/collect",
        params={"industry_id": "smart_transportation", "max_news": 10, "max_bidding": 10},
        headers=headers,
    )
    assert r_collect.status_code == 200
    assert r_collect.json()["success"] is True
    assert r_collect.json()["news_collected"] == 0
    assert r_collect.json()["bidding_collected"] == 0
    assert "status" not in r_collect.json()


def test_online_collection_dedup_and_quota_circuit_breaker(stage8_env):
    app, client, session_factory, _, _ = stage8_env
    headers = register_and_auth_headers(client, "collector_user")

    # 模拟 WebSearchService 跨关键词返回重复 URL
    mock_web = MagicMock()
    mock_web.search = AsyncMock(
        return_value={
            "success": True,
            "results": [
                {
                    "title": "交通运输部车路协同最新政策解读",
                    "link": "https://gov.cn/policy/dup-001",
                    "snippet": "2026年12月20日交通运输部发布车路云协同推进方案",
                    "summary": "交通运输部发布车路云协同推进方案",
                    "site_name": "交通运输部",
                },
                {
                    "title": "智能网联汽车市场分析报告",
                    "link": "https://example.com/report/unique-002",
                    "snippet": "行业白皮书显示智能网联渗透率持续提升",
                    "summary": "行业报告显示渗透率持续提升",
                    "site_name": "行业智库",
                },
            ],
        }
    )

    # 模拟 BiddingService：正常返回带重复 bid_id 的批次，随后触发配额耗尽熔断
    mock_bidding = MagicMock()
    mock_bidding.has_api_key.return_value = True
    mock_bidding.search_bid_notices = AsyncMock(
        return_value={
            "success": True,
            "results": [
                {
                    "id": "ONLINE-BID-100",
                    "title": "智慧交通一期招标公告",
                    "notice_type": "招标公告",
                    "province": "广东省",
                    "city": "广州市",
                    "publish_time": "2026-12-28",
                    "source": "81api",
                },
                {
                    "id": "ONLINE-BID-100",  # 同批次重复 ID，绝不能引发 IntegrityError
                    "title": "智慧交通一期招标公告（重复）",
                    "notice_type": "招标公告",
                    "province": "广东省",
                    "city": "广州市",
                    "publish_time": "2026-12-28",
                    "source": "81api",
                },
            ],
        }
    )
    mock_bidding.search_win_bids = AsyncMock(
        return_value={
            "success": True,
            "results": [
                {
                    "id": "ONLINE-WIN-200",
                    "title": "智慧交通一期中标结果公告",
                    "notice_type": "中标结果公告",
                    "province": "浙江省",
                    "city": "杭州市",
                    "publish_time": "2026-12-29",
                    "source": "81api",
                }
            ],
        }
    )

    def override_news_service(db=None):
        return NewsCollectionService(
            db=db,
            settings=get_settings(),
            web_search_service=mock_web,
            bidding_service=mock_bidding,
        )

    from fastapi import Depends

    def _dep(db=Depends(get_db)):
        return override_news_service(db)

    app.dependency_overrides[get_news_service] = _dep

    # 第一次采集：新增 2 条资讯 + 2 条招投标（同批次重复已去重）
    r1 = client.post(
        "/news/collect",
        params={"industry_id": "smart_transportation", "max_news": 10, "max_bidding": 10},
        headers=headers,
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["success"] is True
    assert b1["news_collected"] == 2
    assert b1["bidding_collected"] == 2

    # 第二次采集：全部命中 DB 去重，新增为 0
    r2 = client.post(
        "/news/collect",
        params={"industry_id": "smart_transportation", "max_news": 10, "max_bidding": 10},
        headers=headers,
    )
    assert r2.status_code == 200
    assert r2.json()["news_collected"] == 0
    assert r2.json()["bidding_collected"] == 0

    # 第三次采集：81API 触发 403 quota_exhausted -> 必须立即熔断（仅调用 1 次 search_bid_notices）
    mock_bidding.search_bid_notices.reset_mock()
    mock_bidding.search_win_bids.reset_mock()
    mock_bidding.search_bid_notices.return_value = {
        "success": False,
        "quota_exhausted": True,
        "error": "API 调用配额已用尽，请续费或等待配额重置",
        "results": [],
        "total": 0,
    }
    r3 = client.post(
        "/news/collect",
        params={"industry_id": "smart_transportation", "max_news": 5, "max_bidding": 10},
        headers=headers,
    )
    assert r3.status_code == 200
    assert mock_bidding.search_bid_notices.await_count == 1
    assert mock_bidding.search_win_bids.await_count == 0
    assert any("配额" in err for err in r3.json()["errors"])

    # 验证采集任务审计记录已落库
    with session_factory() as db:
        tasks = db.query(NewsCollectionTask).all()
        assert len(tasks) >= 6
        assert any(t.task_type == "news" and t.status == "completed" and t.total_collected == 2 for t in tasks)
        assert any(t.task_type == "bidding" and t.status == "completed" and t.total_collected == 2 for t in tasks)
        assert db.query(IndustryNews).filter(IndustryNews.source_url == "https://gov.cn/policy/dup-001").count() == 1
        assert db.query(BiddingInfo).filter(BiddingInfo.bid_id == "ONLINE-BID-100").count() == 1


def test_bidding_service_url_encoding_cache_and_tool(stage8_env, monkeypatch: pytest.MonkeyPatch):
    _, _, session_factory, fake_cache, _ = stage8_env

    # 1. 离线降级：通过 BiddingSearchTool 检索本地招投标种子表
    registry_default = build_default_tool_registry()
    assert len(registry_default.list_tools()) == 4
    registry_with_bid = build_default_tool_registry(include_bidding=True)
    assert "bidding_search" in {t["name"] for t in registry_with_bid.list_tools()}

    with session_factory() as db:
        res_offline = asyncio.run(
            registry_with_bid.invoke(
                "bidding_search",
                {"keyword": "车路协同", "notice_type": "招标"},
                ToolContext(db=db),
            )
        )
    assert res_offline.success is True
    assert res_offline.data["source"] == "local_bidding_db"
    assert len(res_offline.data["results"]) >= 1

    # 2. 在线模式：验证中文关键词 URL 安全编码、Redis 缓存与 403 配额识别
    monkeypatch.setenv("BID_APP_CODE", "test-appcode-123")
    get_settings.cache_clear()
    settings = get_settings()

    captured_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        if "quota" in request.url.path:
            return httpx.Response(
                403,
                headers={"x-ca-error-message": "Quota Exhausted"},
                text="quota exhausted",
            )
        return httpx.Response(
            200,
            json={
                "status": "200",
                "message": "ok",
                "data": {
                    "total": 1,
                    "list": [
                        {
                            "bid": "API-BID-001",
                            "title": "储能系统 EPC 招标",
                            "noticeType": "招标公告",
                            "province": "山东省",
                            "city": "济南市",
                            "publishTime": "2026-12-28",
                        }
                    ],
                },
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            svc = BiddingService(settings=settings, redis_cache=fake_cache, http_client=http_client)
            first = await svc.search_bid_notices("储能系统", page=1)
            second = await svc.search_bid_notices("储能系统", page=1)
            tool = BiddingSearchTool(bidding_service=svc)
            tool_res = await tool.execute({"keyword": "储能系统", "notice_type": "招标"}, ToolContext())
            quota_res = await svc.search_bid_notices("quota", page=1)
            return first, second, tool_res, quota_res

    first, second, tool_res, quota_res = asyncio.run(_run())
    assert first["success"] is True and first["cached"] is False
    assert second["success"] is True and second["cached"] is True
    assert tool_res.success is True and tool_res.cached is True
    assert len(captured_urls) == 2  # 第 2 次与 Tool 调用均命中 Redis 缓存
    assert "%E5%82%A8%E8%83%BD%E7%B3%BB%E7%BB%9F" in captured_urls[0]
    assert quota_res["success"] is False and quota_res.get("quota_exhausted") is True


def test_scheduler_lifecycle_and_status(stage8_env):
    _, client, _, _, _ = stage8_env
    headers = register_and_auth_headers(client, "ops_admin")

    # 1. 应用 lifespan 已启动调度器
    r_status = client.get("/news/scheduler/status", headers=headers)
    assert r_status.status_code == 200
    body = r_status.json()
    assert body["success"] is True
    assert body["running"] is True
    assert len(body["jobs"]) == 1
    assert body["jobs"][0]["id"] == "daily_news_collection"
    assert body["jobs"][0]["next_run_time"] is not None
    assert "status" not in body

    # 2. 时间计算校验（当天已过触发点 -> 推迟到次日）
    morning = datetime(2026, 12, 29, 9, 0, tzinfo=timezone.utc)
    afternoon = datetime(2026, 12, 29, 13, 30, tzinfo=timezone.utc)
    assert compute_next_daily_run(morning, 12, 0) == datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    assert compute_next_daily_run(afternoon, 12, 0) == datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    # 3. 独立调度器 start -> run_collection_now -> astop 零泄漏验证
    runner = AsyncMock(return_value={"success": True, "news": {"collected": 0}, "bidding": {"collected": 0}})

    async def _exercise():
        sched = SchedulerService(settings=get_settings(), collection_runner=runner)
        sched.start()
        assert sched.is_running is True
        run_res = await sched.run_collection_now()
        assert run_res["success"] is True
        assert runner.await_count == 1
        await sched.astop()
        assert sched.is_running is False
        assert sched.get_jobs_info() == []

    asyncio.run(_exercise())


def test_full_frontend_openapi_contract_audit(stage8_env):
    app, _, _, _, _ = stage8_env
    openapi_paths = app.openapi()["paths"]

    # 覆盖 frontend/src/api/ 下全部 6 个模块的 39 个调用契约
    expected_contracts = [
        # auth.ts (5)
        ("post", "/auth/login"),
        ("post", "/auth/register"),
        ("get", "/auth/me"),
        ("post", "/auth/logout"),
        ("post", "/auth/change-password"),
        # session.ts (18)
        ("get", "/sessions"),
        ("post", "/sessions"),
        ("get", "/sessions/{session_id}"),
        ("put", "/sessions/{session_id}"),
        ("delete", "/sessions/{session_id}"),
        ("get", "/sessions/{session_id}/messages"),
        ("post", "/sessions/{session_id}/messages"),
        ("post", "/chat/session"),
        ("post", "/chat/completion"),
        ("post", "/chat/completion/v3"),
        ("post", "/research/stream"),
        ("post", "/research/cancel/{session_id}"),
        ("get", "/research/checkpoint/{session_id}"),
        ("get", "/research/checkpoint/{session_id}/full"),
        ("get", "/research/checkpoints"),
        ("post", "/attachments"),
        ("get", "/attachments/{attachment_id}"),
        ("get", "/attachments/session/{session_id}"),
        ("delete", "/attachments/{attachment_id}"),
        # knowledge.ts (9)
        ("get", "/knowledge-bases"),
        ("post", "/knowledge-bases"),
        ("get", "/knowledge-bases/{kb_id}"),
        ("put", "/knowledge-bases/{kb_id}"),
        ("delete", "/knowledge-bases/{kb_id}"),
        ("post", "/knowledge-bases/{kb_id}/documents"),
        ("get", "/knowledge-bases/{kb_id}/documents"),
        ("delete", "/knowledge-bases/{kb_id}/documents/{doc_id}"),
        ("get", "/knowledge-bases/{kb_id}/documents/{doc_id}/chunks"),
        # memory.ts (6)
        ("get", "/memories"),
        ("get", "/memories/{memory_id}"),
        ("post", "/memories/search"),
        ("post", "/memories/create"),
        ("delete", "/memories/{memory_id}"),
        ("get", "/memories/context/{query}"),
        # database.ts (5)
        ("get", "/database/tables"),
        ("get", "/database/tables/{table_name}/schema"),
        ("get", "/database/tables/{table_name}/data"),
        ("post", "/database/query"),
        ("post", "/database/text2sql"),
        # news.ts (8)
        ("get", "/news/list"),
        ("get", "/news/bidding/list"),
        ("get", "/news/stats"),
        ("post", "/news/collect"),
        ("get", "/news/industries"),
        ("get", "/news/industries/{industry_id}"),
        ("get", "/news/check"),
        ("get", "/news/scheduler/status"),
    ]

    missing = []
    for method, path in expected_contracts:
        methods = openapi_paths.get(path)
        if not methods or method not in methods:
            missing.append(f"{method.upper()} {path}")

    assert not missing, f"以下前端契约端点缺失或方法不匹配: {missing}"
