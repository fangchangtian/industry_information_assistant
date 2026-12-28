"""
第 3 关自动化验收测试：会话、附件与长期记忆模块

验收点：
1. 会话全生命周期 CRUD、首问自动生成语义标题、单条聚合 SQL 消除 N+1 查询验证；
2. 短期记忆滑窗 `get_prompt_history`（Redis 命中 + Token 预算裁剪）；
3. 多租户安全隔离（防水平越权 IDOR）：用户 B 绝不能查看、上传、修改或删除用户 A 的会话、附件和长期记忆；
4. 聊天附件上传安全与多格式真实文本抽取：
   - 危险路径名清洗 (`../../evil.txt` -> `evil.txt`)
   - 非法扩展名拦截 (.exe -> 400) 与超大体积拦截 (413)
   - TXT (含 GB18030 中文编码) 与 DOCX / XLSX 真实正文提取并标记 `status == "completed"`；
5. 长期记忆双路高可用架构：在离线/无外部 API Key/无 Milvus 环境下，依然能从会话提炼结构化记忆、通过关键词相关性精准搜索并拼装 `[相关历史记忆]` 上下文。
"""

import io
from pathlib import Path
from typing import Dict, Generator, List
from unittest.mock import MagicMock

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from openpyxl import Workbook
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, get_settings
from app.core.database import Base, reset_db_engine
from app.core.redis_client import RedisCache, get_redis_cache
from app.main import create_app
from app.models.chat import ChatAttachment
from app.services.memory_service import MemoryService, get_memory_service
from app.services.session_service import get_prompt_history


@pytest.fixture()
def stage3_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[TestClient, sessionmaker, object], None, None]:
    """构建带 SQL 计数监听器、临时上传目录与内存模拟 Redis 的第 3 关测试环境"""
    upload_dir = tmp_path / "attachments"
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")  # 测试离线高可用兜底链路
    get_settings.cache_clear()

    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    reset_db_engine(sqlite_engine)
    Base.metadata.create_all(bind=sqlite_engine)
    session_factory = sessionmaker(bind=sqlite_engine, autocommit=False, autoflush=False, expire_on_commit=False)

    # 内存模拟 Redis（同时支持 KV 与 List pipeline）
    kv_store: Dict[str, str] = {}
    list_store: Dict[str, List[str]] = {}
    mock_redis = MagicMock()
    mock_redis.setex.side_effect = lambda k, ttl, v: kv_store.__setitem__(k, v)
    mock_redis.get.side_effect = lambda k: kv_store.get(k)
    mock_redis.exists.side_effect = lambda k: 1 if k in kv_store else 0

    def _delete(k: str) -> None:
        kv_store.pop(k, None)
        list_store.pop(k, None)

    mock_redis.delete.side_effect = _delete
    mock_redis.lrange.side_effect = lambda k, s, e: list_store.get(k, [])[s : (None if e == -1 else e + 1)]

    class FakePipeline:
        def __init__(self) -> None:
            self.ops = []

        def lpush(self, k: str, v: str):
            self.ops.append(("lpush", k, v))
            return self

        def ltrim(self, k: str, s: int, e: int):
            self.ops.append(("ltrim", k, s, e))
            return self

        def execute(self):
            for op in self.ops:
                if op[0] == "lpush":
                    list_store.setdefault(op[1], []).insert(0, op[2])
                elif op[0] == "ltrim":
                    list_store[op[1]] = list_store.get(op[1], [])[op[2] : op[3] + 1]
            self.ops.clear()
            return []

    mock_redis.pipeline.side_effect = FakePipeline
    fake_cache = RedisCache(settings=get_settings(), client=mock_redis)
    mem_service = MemoryService(settings=get_settings())

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache
    app.dependency_overrides[get_memory_service] = lambda: mem_service

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, session_factory, sqlite_engine

    reset_db_engine(None)
    get_settings.cache_clear()


def _register_and_headers(client: TestClient, username: str) -> Dict[str, str]:
    resp = client.post(
        "/auth/register",
        json={"username": username, "email": f"{username}@test.ai", "password": "password123"},
    )
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_sessions_crud_auto_title_and_zero_n_plus_1(stage3_env) -> None:
    """验证会话 CRUD、首问自动标题、短期记忆滑窗与零 N+1 聚合 SQL"""
    client, session_factory, engine = stage3_env
    alice_headers = _register_and_headers(client, "alice_s3")
    bob_headers = _register_and_headers(client, "bob_s3")

    # 创建 5 个会话并各写入消息
    created_ids = []
    for idx in range(5):
        r = client.post("/sessions", headers=alice_headers, json={"session_type": "chat"})
        assert r.status_code == 201
        sid = r.json()["id"]
        created_ids.append(sid)
        msg_r = client.post(
            f"/sessions/{sid}/messages",
            headers=alice_headers,
            json={"role": "user", "content": f"请深入分析第{idx}号新能源汽车产业链与固态电池竞争格局报告"},
        )
        assert msg_r.status_code == 201

    # 验证首条用户提问已将“新对话”自动更新为前 20 字标题
    detail = client.get(f"/sessions/{created_ids[0]}", headers=alice_headers)
    assert detail.status_code == 200
    assert detail.json()["title"].endswith("...")
    assert detail.json()["message_count"] == 1
    assert len(detail.json()["messages"]) == 1

    # 统计拉取 5 个会话列表执行的 SELECT 语句数量：1 次查用户鉴权 + 1 次聚合查会话列表 = 共 2 次（绝不是 1 + 1 + 5 = 7 次！）
    sql_statements: List[str] = []

    def _before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            sql_statements.append(statement)

    event.listen(engine, "before_cursor_execute", _before_cursor_execute)
    try:
        list_resp = client.get("/sessions", headers=alice_headers)
    finally:
        event.remove(engine, "before_cursor_execute", _before_cursor_execute)

    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 5
    assert all(item["message_count"] == 1 for item in list_resp.json())
    assert len(sql_statements) == 2  # 证明 N+1 查询已被彻底消灭！

    # 验证水平越权防护：Bob 访问、修改、删除 Alice 的会话均返回 404
    assert client.get(f"/sessions/{created_ids[0]}", headers=bob_headers).status_code == 404
    assert client.put(f"/sessions/{created_ids[0]}", headers=bob_headers, json={"title": "篡改"}).status_code == 404
    assert client.delete(f"/sessions/{created_ids[0]}", headers=bob_headers).status_code == 404

    # 验证短期记忆滑窗上下文读取
    import uuid
    with session_factory() as db:
        prompt_msgs = get_prompt_history(db=db, session_id=uuid.UUID(created_ids[0]), token_budget=2000)
        assert len(prompt_msgs) == 1
        assert prompt_msgs[0]["role"] == "user"


def test_attachment_security_and_real_document_parsing(stage3_env) -> None:
    """验证附件路径清洗、类型/体积安全防线、跨用户隔离及 GBK/DOCX/XLSX 真实文本解析"""
    client, session_factory, _ = stage3_env
    alice_headers = _register_and_headers(client, "alice_att")
    bob_headers = _register_and_headers(client, "bob_att")

    sid = client.post("/sessions", headers=alice_headers, json={}).json()["id"]

    # 1. 上传路径穿越文件名 + GB18030 编码中文 TXT
    gbk_bytes = "2025年矿山安责险保费规模达到58亿元".encode("gb18030")
    up_txt = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("../../恶意路径.txt", gbk_bytes, "text/plain")},
    )
    assert up_txt.status_code == 201
    att_txt_id = up_txt.json()["id"]
    assert ".." not in up_txt.json()["filename"]

    # TestClient 会同步跑完 BackgroundTasks，直接检查数据库提取出的正文与状态
    import uuid
    with session_factory() as db:
        att_row = db.get(ChatAttachment, uuid.UUID(att_txt_id))
        assert att_row.status == "completed"
        assert "58亿元" in (att_row.content_text or "")

    # 2. 内存生成真实 Word (.docx) 上传并验证真实正文抽取
    docx_buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph("储能行业核心研究结论：工商业储能IRR提升至12.5%。")
    doc.save(docx_buf)
    docx_buf.seek(0)

    up_docx = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("report.docx", docx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up_docx.status_code == 201
    with session_factory() as db:
        docx_row = db.get(ChatAttachment, uuid.UUID(up_docx.json()["id"]))
        assert docx_row.status == "completed"
        assert "12.5%" in (docx_row.content_text or "")

    # 3. 内存生成真实 Excel (.xlsx) 上传并验证表格抽取
    xlsx_buf = io.BytesIO()
    wb = Workbook()
    ws = wb.active
    ws.title = "装机统计"
    ws.append(["年份", "公共充电桩(万台)"])
    ws.append([2025, 398])
    wb.save(xlsx_buf)
    xlsx_buf.seek(0)

    up_xlsx = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("stats.xlsx", xlsx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert up_xlsx.status_code == 201
    with session_factory() as db:
        xlsx_row = db.get(ChatAttachment, uuid.UUID(up_xlsx.json()["id"]))
        assert xlsx_row.status == "completed"
        assert "公共充电桩" in (xlsx_row.content_text or "")
        assert "398" in (xlsx_row.content_text or "")

    # 4. 非法扩展名 (.exe) 拦截 -> 400
    bad_ext = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # 5. 超出大小上限 (> 1MB) 拦截 -> 413
    oversized = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("huge.txt", b"a" * (1024 * 1024 + 100), "text/plain")},
    )
    assert oversized.status_code == 413

    # 6. 跨用户 IDOR 防护：Bob 无法查看或删除 Alice 的附件
    assert client.get(f"/attachments/{att_txt_id}", headers=bob_headers).status_code == 404
    assert client.get(f"/attachments/session/{sid}", headers=bob_headers).status_code == 404
    assert client.delete(f"/attachments/{att_txt_id}", headers=bob_headers).status_code == 404

    # Alice 自己查询与删除成功
    list_att = client.get(f"/attachments/session/{sid}", headers=alice_headers)
    assert list_att.status_code == 200
    assert list_att.json()["total"] == 3
    assert client.delete(f"/attachments/{att_txt_id}", headers=alice_headers).status_code == 204


def test_long_term_memory_lifecycle_and_fallback_retrieval(stage3_env) -> None:
    """验证长期记忆提炼、双路降级搜索、Prompt 上下文拼装与用户隔离"""
    client, _, _ = stage3_env
    alice_headers = _register_and_headers(client, "alice_mem")
    bob_headers = _register_and_headers(client, "bob_mem")

    sid = client.post("/sessions", headers=alice_headers, json={"title": "光伏逆变器调研"}).json()["id"]

    # 空会话创建记忆 -> 400
    empty_mem = client.post("/memories/create", headers=alice_headers, json={"session_id": sid})
    assert empty_mem.status_code == 400

    # 写入多轮行业对话
    client.post(
        f"/sessions/{sid}/messages",
        headers=alice_headers,
        json={"role": "user", "content": "请问2025年微型光伏逆变器在欧洲户用市场的渗透率趋势如何？"},
    )
    client.post(
        f"/sessions/{sid}/messages",
        headers=alice_headers,
        json={"role": "assistant", "content": "2025年欧洲户用微型光伏逆变器库存去化结束，渗透率预计稳步回升至22%左右。"},
    )

    # 提炼长期记忆（离线无 API Key 下自动走启发式高可用总结器）
    create_resp = client.post("/memories/create", headers=alice_headers, json={"session_id": sid})
    assert create_resp.status_code == 200
    mem_data = create_resp.json()
    mem_id = mem_data["id"]
    assert "光伏逆变器" in mem_data["summary"]
    assert mem_data["token_count"] > 0

    # 获取记忆列表与详情
    mem_list = client.get("/memories", headers=alice_headers)
    assert mem_list.status_code == 200
    assert mem_list.json()["total"] == 1
    assert client.get(f"/memories/{mem_id}", headers=alice_headers).status_code == 200

    # 跨用户隔离：Bob 看不到也搜不到 Alice 的记忆
    assert client.get(f"/memories/{mem_id}", headers=bob_headers).status_code == 404
    bob_search = client.post("/memories/search", headers=bob_headers, json={"query": "光伏逆变器", "top_k": 5})
    assert bob_search.json() == []

    # Alice 搜索记忆（走 PG 关键词打分兜底链路）并拼装上下文
    search_resp = client.post("/memories/search", headers=alice_headers, json={"query": "光伏逆变器渗透率", "top_k": 5})
    assert search_resp.status_code == 200
    hits = search_resp.json()
    assert len(hits) >= 1
    assert hits[0]["score"] > 0

    ctx_resp = client.get("/memories/context/欧洲光伏逆变器", headers=alice_headers)
    assert ctx_resp.status_code == 200
    assert "[相关历史记忆]" in ctx_resp.json()["context"]
    assert "光伏逆变器" in ctx_resp.json()["context"]

    # 删除记忆
    assert client.delete(f"/memories/{mem_id}", headers=alice_headers).status_code == 204
    assert client.get("/memories", headers=alice_headers).json()["total"] == 0
