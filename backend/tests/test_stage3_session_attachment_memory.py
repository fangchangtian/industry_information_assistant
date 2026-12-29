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
from typing import Generator, List
import uuid

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from openpyxl import Workbook
import pytest
from sqlalchemy import event
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.infra.database import reset_db_engine
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.models.chat import ChatAttachment
from app.services.memory_service import MemoryService, get_memory_service
from app.services.session_service import get_prompt_history
from tests.conftest import (
    create_fake_redis_cache,
    create_sqlite_test_engine,
    register_and_auth_headers,
)


@pytest.fixture()
def stage3_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, sessionmaker, object], None, None]:
    """构建带 SQL 计数监听器、临时上传目录与内存模拟 Redis 的第 3 关测试环境"""
    upload_dir = tmp_path / "attachments"
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    get_settings.cache_clear()

    sqlite_engine, session_factory = create_sqlite_test_engine()
    fake_cache, _ = create_fake_redis_cache(get_settings())
    mem_service = MemoryService(settings=get_settings())

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache
    app.dependency_overrides[get_memory_service] = lambda: mem_service

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, session_factory, sqlite_engine

    reset_db_engine(None)
    get_settings.cache_clear()


def test_sessions_crud_auto_title_and_zero_n_plus_1(stage3_env) -> None:
    """验证会话 CRUD、首问自动标题、短期记忆滑窗与零 N+1 聚合 SQL"""
    client, session_factory, engine = stage3_env
    alice_headers = register_and_auth_headers(client, "alice_s3")
    bob_headers = register_and_auth_headers(client, "bob_s3")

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

    detail = client.get(f"/sessions/{created_ids[0]}", headers=alice_headers)
    assert detail.status_code == 200
    assert detail.json()["title"].endswith("...")
    assert detail.json()["message_count"] == 1
    assert len(detail.json()["messages"]) == 1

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
    assert len(sql_statements) == 2

    assert client.get(f"/sessions/{created_ids[0]}", headers=bob_headers).status_code == 404
    assert client.put(f"/sessions/{created_ids[0]}", headers=bob_headers, json={"title": "篡改"}).status_code == 404
    assert client.delete(f"/sessions/{created_ids[0]}", headers=bob_headers).status_code == 404

    with session_factory() as db:
        prompt_msgs = get_prompt_history(db=db, session_id=uuid.UUID(created_ids[0]), token_budget=2000)
        assert len(prompt_msgs) == 1
        assert prompt_msgs[0]["role"] == "user"


def test_attachment_security_and_real_document_parsing(stage3_env) -> None:
    """验证附件路径清洗、类型/体积安全防线、跨用户隔离及 GBK/DOCX/XLSX 真实文本解析"""
    client, session_factory, _ = stage3_env
    alice_headers = register_and_auth_headers(client, "alice_att")
    bob_headers = register_and_auth_headers(client, "bob_att")

    sid = client.post("/sessions", headers=alice_headers, json={}).json()["id"]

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

    with session_factory() as db:
        att_row = db.get(ChatAttachment, uuid.UUID(att_txt_id))
        assert att_row.status == "completed"
        assert "58亿元" in (att_row.content_text or "")

    docx_buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph("储能行业核心研究结论：工商业储能IRR提升至12.5%。")
    doc.save(docx_buf)
    docx_buf.seek(0)

    up_docx = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={
            "file": (
                "report.docx",
                docx_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up_docx.status_code == 201
    with session_factory() as db:
        docx_row = db.get(ChatAttachment, uuid.UUID(up_docx.json()["id"]))
        assert docx_row.status == "completed"
        assert "12.5%" in (docx_row.content_text or "")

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
        files={
            "file": (
                "stats.xlsx",
                xlsx_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert up_xlsx.status_code == 201
    with session_factory() as db:
        xlsx_row = db.get(ChatAttachment, uuid.UUID(up_xlsx.json()["id"]))
        assert xlsx_row.status == "completed"
        assert "公共充电桩" in (xlsx_row.content_text or "")
        assert "398" in (xlsx_row.content_text or "")

    bad_ext = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    oversized = client.post(
        "/attachments",
        headers=alice_headers,
        data={"session_id": sid},
        files={"file": ("huge.txt", b"a" * (1024 * 1024 + 100), "text/plain")},
    )
    assert oversized.status_code == 413

    assert client.get(f"/attachments/{att_txt_id}", headers=bob_headers).status_code == 404
    assert client.get(f"/attachments/session/{sid}", headers=bob_headers).status_code == 404
    assert client.delete(f"/attachments/{att_txt_id}", headers=bob_headers).status_code == 404

    list_att = client.get(f"/attachments/session/{sid}", headers=alice_headers)
    assert list_att.status_code == 200
    assert list_att.json()["total"] == 3
    assert client.delete(f"/attachments/{att_txt_id}", headers=alice_headers).status_code == 204


def test_long_term_memory_lifecycle_and_fallback_retrieval(stage3_env) -> None:
    """验证长期记忆提炼、双路降级搜索、Prompt 上下文拼装与用户隔离"""
    client, _, _ = stage3_env
    alice_headers = register_and_auth_headers(client, "alice_mem")
    bob_headers = register_and_auth_headers(client, "bob_mem")

    sid = client.post("/sessions", headers=alice_headers, json={"title": "光伏逆变器调研"}).json()["id"]

    empty_mem = client.post("/memories/create", headers=alice_headers, json={"session_id": sid})
    assert empty_mem.status_code == 400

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

    create_resp = client.post("/memories/create", headers=alice_headers, json={"session_id": sid})
    assert create_resp.status_code == 200
    mem_data = create_resp.json()
    mem_id = mem_data["id"]
    assert "光伏逆变器" in mem_data["summary"]
    assert mem_data["token_count"] > 0

    mem_list = client.get("/memories", headers=alice_headers)
    assert mem_list.status_code == 200
    assert mem_list.json()["total"] == 1
    assert client.get(f"/memories/{mem_id}", headers=alice_headers).status_code == 200

    assert client.get(f"/memories/{mem_id}", headers=bob_headers).status_code == 404
    bob_search = client.post("/memories/search", headers=bob_headers, json={"query": "光伏逆变器", "top_k": 5})
    assert bob_search.json() == []

    search_resp = client.post("/memories/search", headers=alice_headers, json={"query": "光伏逆变器渗透率", "top_k": 5})
    assert search_resp.status_code == 200
    hits = search_resp.json()
    assert len(hits) >= 1
    assert hits[0]["score"] > 0

    ctx_resp = client.get("/memories/context/欧洲光伏逆变器", headers=alice_headers)
    assert ctx_resp.status_code == 200
    assert "[相关历史记忆]" in ctx_resp.json()["context"]
    assert "光伏逆变器" in ctx_resp.json()["context"]

    assert client.delete(f"/memories/{mem_id}", headers=alice_headers).status_code == 204
    assert client.get("/memories", headers=alice_headers).json()["total"] == 0
