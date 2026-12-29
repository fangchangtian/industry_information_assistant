"""
第 5 关自动化测试：行业数据库探索、只读 SQL 沙箱、Text2SQL 与统一 Agent 工具体系

验证要点：
1. 幂等示例数据种子 + 白名单表探索 + 跨表越权拦截（禁止访问 users 等系统表）；
2. SQL 安全护栏：合法 `SELECT ... created_at, updated_at` 不被误杀；
   `DELETE` / 多语句堆叠 / CTE 写注入 / 查 `users` / 注释 / `sqlite_master` 全部被 400 拦截；
3. Text2SQL：无 Key 离线规则引擎降级可返回真实行；Mock LLM 输出危险 SQL 时被安全守卫拦截；
4. ToolRegistry + 四大工具端到端验证：OpenAI Schema 导出、`knowledge_search` 白名单防越权、
   `web_search` Bocha Mock + Redis 缓存、`stock_query` 中文映射 + 聚合 API Mock + 本地快照降级。
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import httpx
import pytest

from app.agents.tools import (
    KnowledgeSearchTool,
    StockService,
    ToolContext,
    WebSearchService,
    build_default_tool_registry,
    normalize_stock_code,
)
from app.core.config import Settings, get_settings
from app.infra.database import reset_db_engine
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.models.knowledge import Document, DocumentChunk, KnowledgeBase
from app.models.user import User
from app.routers.search_router import get_stock_service, get_web_search_service
from app.services.database_service import Text2SQLService, seed_industry_database
from tests.conftest import (
    create_fake_redis_cache,
    create_sqlite_test_engine,
    register_and_auth_headers,
)


@pytest.fixture()
def stage5_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    monkeypatch.setenv("BOCHA_API_KEY", "")
    monkeypatch.setenv("SERPER_API_KEY", "")
    monkeypatch.setenv("JUHE_STOCK_API_KEY", "")
    monkeypatch.setenv("KNOWLEDGE_UPLOAD_DIR", str(tmp_path / "kb"))
    get_settings.cache_clear()

    _, session_factory = create_sqlite_test_engine()
    fake_cache, mock_redis = create_fake_redis_cache(get_settings())

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache
    app.dependency_overrides[get_web_search_service] = lambda: WebSearchService(
        settings=get_settings(), redis_cache=fake_cache
    )
    app.dependency_overrides[get_stock_service] = lambda: StockService(
        settings=get_settings(), redis_cache=fake_cache
    )
    with TestClient(app) as client:
        yield client, session_factory, fake_cache, mock_redis

    app.dependency_overrides.clear()
    reset_db_engine(None)
    get_settings.cache_clear()


def test_database_seed_explore_and_whitelist(stage5_env):
    client, _, _, _ = stage5_env
    headers = register_and_auth_headers(client, "db_admin")

    # 1. 幂等初始化（lifespan 已自动 seed 一次，再次调用 seeded 应为 False 且条数不变）
    r_first = client.post("/database/seed", headers=headers)
    assert r_first.status_code == 200, r_first.text
    first_body = r_first.json()
    assert first_body["industry_stats"] >= 20
    assert first_body["company_data"] >= 14
    assert first_body["policy_data"] >= 12
    assert first_body["seeded"] is False

    r_second = client.post("/database/seed", headers=headers)
    assert r_second.status_code == 200
    assert r_second.json() == first_body

    # 2. 仅暴露 3 张白名单表，绝不泄露 users / chat_messages 等敏感表
    r_tables = client.get("/database/tables", headers=headers)
    assert r_tables.status_code == 200
    table_names = [t["name"] for t in r_tables.json()]
    assert table_names == ["industry_stats", "company_data", "policy_data"]
    assert "status" not in r_tables.json()[0]

    # 3. 表结构与分页排序
    r_schema = client.get("/database/tables/industry_stats/schema", headers=headers)
    assert r_schema.status_code == 200
    schema = r_schema.json()
    assert schema["table_name"] == "industry_stats"
    assert "id" in schema["primary_keys"]
    assert any(c["name"] == "metric_value" for c in schema["columns"])

    r_data = client.get(
        "/database/tables/company_data/data",
        params={"limit": 5, "offset": 0, "order_by": "revenue", "order_dir": "desc"},
        headers=headers,
    )
    assert r_data.status_code == 200
    page = r_data.json()
    assert len(page["rows"]) == 5
    revenues = [row["revenue"] for row in page["rows"]]
    assert revenues == sorted(revenues, reverse=True)

    # 4. 越权探测系统表 -> 400
    assert client.get("/database/tables/users/schema", headers=headers).status_code == 400
    assert client.get("/database/tables/users/data", headers=headers).status_code == 400


def test_readonly_sql_guard_and_no_false_positives(stage5_env):
    client, _, _, _ = stage5_env
    headers = register_and_auth_headers(client, "sql_tester")

    # 合法查询包含 created_at / updated_at（原项目会误杀 CREATE / UPDATE！）
    r_ok = client.post(
        "/database/query",
        json={
            "sql": "SELECT industry_name, metric_value, created_at, updated_at FROM industry_stats WHERE notes IS NULL OR notes != 'update' LIMIT 5",
            "limit": 10,
        },
        headers=headers,
    )
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["row_count"] == 5

    # 各类注入与越权 SQL 均应返回 400
    malicious_queries = [
        "DELETE FROM industry_stats",
        "SELECT * FROM industry_stats; DROP TABLE users",
        "WITH x AS (DELETE FROM industry_stats RETURNING *) SELECT * FROM x",
        "SELECT * FROM users",
        "SELECT * FROM industry_stats -- comment",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM industry_stats /* block comment */",
    ]
    for bad_sql in malicious_queries:
        resp = client.post("/database/query", json={"sql": bad_sql}, headers=headers)
        assert resp.status_code == 400, f"恶意 SQL 未被拦截: {bad_sql} -> {resp.status_code} {resp.text}"


def test_text2sql_rule_fallback_and_llm_guard(stage5_env):
    client, session_factory, _, _ = stage5_env
    headers = register_and_auth_headers(client, "t2s_user")

    # 1. 无 Key 离线降级：查询市场规模
    r1 = client.post(
        "/database/text2sql",
        json={"question": "智慧交通市场规模是多少", "intent": "stats"},
        headers=headers,
    )
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["success"] is True
    assert b1["row_count"] > 0
    assert "status" not in b1
    assert "规则引擎" in b1["explanation"]

    # 2. 无 Key 离线降级：查询指定企业
    r2 = client.post(
        "/database/text2sql",
        json={"question": "海康威视营收是多少", "intent": "detail"},
        headers=headers,
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["success"] is True
    assert any(row["company_name"] == "海康威视" for row in b2["data"])

    # 3. Mock LLM 返回越权 SQL -> 必须被安全守卫拦截并返回 success=False
    fake_llm = MagicMock()
    fake_llm.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"sql": "SELECT username, email FROM users LIMIT 10", "explanation": "越权探测", "visualization_hint": "table", "confidence": 0.9}'
                )
            )
        ]
    )
    service = Text2SQLService(settings=get_settings(), llm_client=fake_llm)
    with session_factory() as db:
        guarded = asyncio.run(service.query(db, "列出所有用户邮箱"))
    assert guarded["success"] is False
    assert "不允许查询的表" in (guarded["error"] or "")


def test_tool_registry_and_four_tools(stage5_env):
    client, session_factory, fake_cache, mock_redis = stage5_env
    headers = register_and_auth_headers(client, "tool_user")

    # 1. ToolRegistry 与 /search/tools
    registry = build_default_tool_registry()
    openai_tools = registry.get_openai_tools()
    names = {t["function"]["name"] for t in openai_tools}
    assert names == {"knowledge_search", "text2sql_query", "web_search", "stock_query"}

    r_tools = client.get("/search/tools", headers=headers)
    assert r_tools.status_code == 200
    assert len(r_tools.json()) == 4

    # 2. knowledge_search 白名单隔离（用户要求只允许查 kb_a，工具调用传入 kb_b 必须被拦截）
    with session_factory() as db:
        seed_industry_database(db, force=False)
        user = db.query(User).filter(User.username == "tool_user").one()
        kb_a = KnowledgeBase(user_id=user.id, name="授权库A", document_count=1)
        kb_b = KnowledgeBase(user_id=user.id, name="未授权库B", document_count=1)
        db.add_all([kb_a, kb_b])
        db.flush()
        doc_a = Document(
            knowledge_base_id=kb_a.id,
            user_id=user.id,
            filename="a.txt",
            file_type="txt",
            file_size=100,
            file_path="",
            status="completed",
            chunk_count=1,
        )
        doc_b = Document(
            knowledge_base_id=kb_b.id,
            user_id=user.id,
            filename="b.txt",
            file_type="txt",
            file_size=100,
            file_path="",
            status="completed",
            chunk_count=1,
        )
        db.add_all([doc_a, doc_b])
        db.flush()
        db.add_all(
            [
                DocumentChunk(
                    knowledge_base_id=kb_a.id,
                    document_id=doc_a.id,
                    user_id=user.id,
                    chunk_index=0,
                    content="甲地区2025年末公共充电桩达到1200台",
                    token_count=20,
                ),
                DocumentChunk(
                    knowledge_base_id=kb_b.id,
                    document_id=doc_b.id,
                    user_id=user.id,
                    chunk_index=0,
                    content="乙地区2025年末公共充电桩达到9000台",
                    token_count=20,
                ),
            ]
        )
        db.commit()

        rag_tool = KnowledgeSearchTool()
        # 恶意请求传入 kb_b，但 ctx.kb_ids 白名单仅允许 kb_a
        blocked_res = asyncio.run(
            rag_tool.execute(
                {"query": "公共充电桩", "kb_ids": [str(kb_b.id)], "mode": "bm25"},
                ToolContext(user_id=user.id, db=db, kb_ids=[str(kb_a.id)]),
            )
        )
        assert blocked_res.success is True
        assert blocked_res.sources == []

        allowed_res = asyncio.run(
            rag_tool.execute(
                {"query": "公共充电桩", "mode": "bm25"},
                ToolContext(user_id=user.id, db=db, kb_ids=[str(kb_a.id)]),
            )
        )
        assert allowed_res.success is True
        assert len(allowed_res.sources) == 1
        assert "1200台" in allowed_res.sources[0]["content"]

    # 3. web_search（Mock Bocha + Redis 缓存验证）
    bocha_payload = {
        "data": {
            "webPages": {
                "value": [
                    {
                        "name": "智慧交通报告2025",
                        "url": "https://example.com/report-2025",
                        "snippet": "2025年智慧交通市场规模预计达到3680亿元",
                        "summary": "2025年智慧交通市场规模预计达到3680亿元",
                        "siteName": "行业观察",
                    }
                ]
            }
        }
    }
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.post.return_value = httpx.Response(200, json=bocha_payload, request=httpx.Request("POST", "https://api.bochaai.com/v1/web-search"))
    ws_service = WebSearchService(
        settings=Settings(bocha_api_key="test-bocha-key", redis_key_prefix="rebuild:"),
        redis_cache=fake_cache,
        http_client=mock_http,
    )
    first_ws = asyncio.run(ws_service.search("智慧交通 2025"))
    second_ws = asyncio.run(ws_service.search("智慧交通 2025"))
    assert first_ws["success"] is True and first_ws["provider"] == "bocha" and first_ws["cached"] is False
    assert second_ws["success"] is True and second_ws["cached"] is True
    assert mock_http.post.await_count == 1
    assert any(k.startswith("rebuild:websearch:bocha:") for k in mock_redis.kv_store.keys())

    # 4. stock_query（中文映射 + Mock 聚合 API + 本地企业库降级）
    assert normalize_stock_code("比亚迪") == "sz002594"
    assert normalize_stock_code("002415.SZ") == "sz002415"
    assert normalize_stock_code("600519") == "sh600519"

    juhe_payload = {
        "resultcode": "200",
        "reason": "SUCCESSED!",
        "result": [
            {
                "data": {
                    "gid": "sz002594",
                    "name": "比亚迪",
                    "nowPri": "262.50",
                    "increase": "4.50",
                    "increPer": "1.74",
                    "todayStartPri": "258.00",
                    "yestodEndPri": "258.00",
                    "todayMax": "265.00",
                    "todayMin": "256.50",
                    "traAmount": "12580000",
                    "traNumber": "3302250000",
                }
            }
        ],
    }
    mock_stock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_stock_http.get.return_value = httpx.Response(200, json=juhe_payload, request=httpx.Request("GET", StockService.BASE_URL))
    stock_svc = StockService(
        settings=Settings(juhe_stock_api_key="test-juhe-key", redis_key_prefix="rebuild:"),
        redis_cache=fake_cache,
        http_client=mock_stock_http,
    )
    st1 = asyncio.run(stock_svc.query("比亚迪"))
    st2 = asyncio.run(stock_svc.query("002594.SZ"))
    assert st1["success"] is True and st1["source"] == "juhe_api" and st1["cached"] is False
    assert st2["success"] is True and st2["cached"] is True
    assert mock_stock_http.get.await_count == 1
    assert any(k == "rebuild:stock:sz002594" for k in mock_redis.kv_store.keys())

    # 无 JUHE Key -> 通过 HTTP 路由自动降级查询本地 company_data 快照
    r_stock_fallback = client.get("/search/stock/海康威视", headers=headers)
    assert r_stock_fallback.status_code == 200, r_stock_fallback.text
    sf = r_stock_fallback.json()
    assert sf["success"] is True
    assert sf["source"] == "local_company_data"
    assert sf["resolved_code"] == "sz002415"
    assert sf["data"]["company_name"] == "海康威视"
