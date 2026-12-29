"""
第 6 关自动化测试：ReAct 智能对话与 SSE 流式网关

验收要点：
1. `/chat/session` 兼容创建与多租户 IDOR 隔离（防越权读取他人 session / attachment）；
2. 离线启发式 ReAct SSE 流式输出（含 `thinking: true/false`、`documents`、`event: end [DONE]`、
   附件/知识库/Text2SQL/长期记忆多源融合与 `persist_messages` 防重机制）；
3. 在线原生 OpenAI Function Calling 多轮循环（并行 `tool_calls` -> 观察回填 -> 最终回答），
   以及知识库 `kb_ids` 白名单强约束防越权；
4. 前端预落库末尾用户问题去重与异常 SSE `event: error` 隔离。
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

from app.agents.react import ReActChatController, assemble_chat_context
from app.core.config import get_settings
from app.infra.database import reset_db_engine
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.models.chat import ChatAttachment, ChatSession, LongTermMemory
from app.models.knowledge import Document, DocumentChunk, KnowledgeBase
from app.models.user import User
from app.routers.chat_router import get_react_controller
from app.services.memory_service import MemoryService, get_memory_service
from tests.conftest import (
    create_fake_redis_cache,
    create_sqlite_test_engine,
    register_and_auth_headers,
)


def parse_sse_events(raw_body: str) -> List[Tuple[str, Any]]:
    """解析标准 SSE 响应文本为 [(event, data_obj_or_str), ...]"""
    events: List[Tuple[str, Any]] = []
    cur_event = "message"
    for line in raw_body.splitlines():
        if line.startswith("event: "):
            cur_event = line[len("event: ") :].strip()
        elif line.startswith("data: "):
            payload_str = line[len("data: ") :].strip()
            if payload_str == "[DONE]":
                events.append((cur_event, "[DONE]"))
            else:
                events.append((cur_event, json.loads(payload_str)))
            cur_event = "message"
    return events


@pytest.fixture()
def stage6_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    monkeypatch.setenv("BOCHA_API_KEY", "")
    monkeypatch.setenv("SERPER_API_KEY", "")
    monkeypatch.setenv("JUHE_STOCK_API_KEY", "")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "att"))
    monkeypatch.setenv("KNOWLEDGE_UPLOAD_DIR", str(tmp_path / "kb"))
    get_settings.cache_clear()

    _, session_factory = create_sqlite_test_engine()
    fake_cache, _ = create_fake_redis_cache(get_settings())
    mem_service = MemoryService(settings=get_settings())
    controller = ReActChatController(
        settings=get_settings(),
        session_factory=session_factory,
        redis_cache=fake_cache,
    )

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache
    app.dependency_overrides[get_memory_service] = lambda: mem_service
    app.dependency_overrides[get_react_controller] = lambda: controller

    with TestClient(app) as client:
        yield client, app, session_factory, fake_cache, mem_service

    app.dependency_overrides.clear()
    reset_db_engine(None)
    get_settings.cache_clear()


def test_chat_session_and_idor_protection(stage6_env):
    client, _, session_factory, _, _ = stage6_env
    headers_a = register_and_auth_headers(client, "alice_chat")
    headers_b = register_and_auth_headers(client, "bob_chat")

    # 1. /chat/session 兼容创建且无顶层 status 字段
    r_sess = client.post("/chat/session", headers=headers_a)
    assert r_sess.status_code == 200, r_sess.text
    sess_body = r_sess.json()
    assert "status" not in sess_body
    sess_id_a = sess_body["session_id"]
    assert isinstance(sess_body["created_at"], int)

    # 在新版 /sessions 中同样可见
    r_list = client.get("/sessions", headers=headers_a)
    assert r_list.status_code == 200
    assert any(s["id"] == sess_id_a for s in r_list.json())

    # 2. 为 Alice 预置一个包含机密文本的已完成附件
    with session_factory() as db:
        alice = db.query(User).filter(User.username == "alice_chat").one()
        att = ChatAttachment(
            session_id=db.query(ChatSession).filter(ChatSession.user_id == alice.id).first().id,
            user_id=alice.id,
            filename="alice_secret.txt",
            file_type="txt",
            file_size=64,
            file_path="",
            status="completed",
            content_text="ALICE_CONFIDENTIAL_TOKEN_9981",
        )
        db.add(att)
        db.commit()
        att_id_a = str(att.id)

    # 3. Bob 越权使用 Alice 的 session_id -> 404
    r_idor_sess = client.post(
        "/chat/completion",
        json={"session_id": sess_id_a, "question": "偷看会话"},
        headers=headers_b,
    )
    assert r_idor_sess.status_code == 404

    # 4. Bob 尝试挂载 Alice 的 attachment_id -> 流式回复绝不包含 Alice 机密内容
    r_idor_att = client.post(
        "/chat/completion/v3",
        json={"question": "总结附件内容", "attachment_ids": [att_id_a]},
        headers=headers_b,
    )
    assert r_idor_att.status_code == 200
    assert "ALICE_CONFIDENTIAL_TOKEN_9981" not in r_idor_att.text


def test_react_offline_streaming_multitool_and_attachments(stage6_env):
    client, _, session_factory, _, _ = stage6_env
    headers = register_and_auth_headers(client, "offline_user")
    sess_id = client.post("/chat/session", headers=headers).json()["session_id"]

    # 预置知识库切片、已完成附件和长期记忆
    with session_factory() as db:
        user = db.query(User).filter(User.username == "offline_user").one()
        sess = db.query(ChatSession).filter(ChatSession.user_id == user.id).first()
        kb = KnowledgeBase(user_id=user.id, name="内部行业库", document_count=1)
        db.add(kb)
        db.flush()
        doc = Document(
            knowledge_base_id=kb.id,
            user_id=user.id,
            filename="智慧交通内部研报.txt",
            file_type="txt",
            file_size=120,
            file_path="",
            status="completed",
            chunk_count=1,
        )
        db.add(doc)
        db.flush()
        db.add(
            DocumentChunk(
                knowledge_base_id=kb.id,
                document_id=doc.id,
                user_id=user.id,
                chunk_index=0,
                content="内部研报显示2025年车路协同试点城市预计扩张至50个。",
                token_count=25,
            )
        )
        att = ChatAttachment(
            session_id=sess.id,
            user_id=user.id,
            filename="memo.txt",
            file_type="txt",
            file_size=80,
            file_path="",
            status="completed",
            content_text="补充附件要点：重点关注智慧高速招标节奏。",
        )
        mem = LongTermMemory(
            user_id=user.id,
            session_id=sess.id,
            summary="用户持续追踪智慧交通市场规模与头部企业海康威视表现。",
            key_insights=["重点关注智慧交通市场规模"],
        )
        db.add_all([att, mem])
        db.commit()
        att_id = str(att.id)

    # 1. persist_messages=True -> 应落库 user + assistant 共 2 条消息
    resp = client.post(
        "/chat/completion/v3",
        json={
            "session_id": sess_id,
            "question": "智慧交通市场规模和车路协同试点情况",
            "attachment_ids": [att_id],
            "persist_messages": True,
        },
        headers=headers,
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    assert resp.headers.get("cache-control") == "no-cache"
    assert resp.headers.get("x-accel-buffering") == "no"

    events = parse_sse_events(resp.text)
    thinking_chunks = [d["content"] for e, d in events if e == "message" and isinstance(d, dict) and d.get("thinking") is True]
    answer_chunks = [d["content"] for e, d in events if e == "message" and isinstance(d, dict) and d.get("thinking") is False]
    doc_events = [d["documents"] for e, d in events if e == "message" and isinstance(d, dict) and "documents" in d]

    full_thinking = "".join(thinking_chunks)
    full_answer = "".join(answer_chunks)
    assert "knowledge_search" in full_thinking
    assert "text2sql_query" in full_thinking
    assert "3200" in full_answer or "2850" in full_answer  # 来自真实 seed 行业库
    assert "50个" in full_answer  # 来自知识库
    assert "智慧高速招标节奏" in full_answer  # 来自附件
    assert "历史记忆" in full_answer  # 来自长期记忆
    assert len(doc_events) == 1 and len(doc_events[0]) >= 2
    assert events[-1] == ("end", "[DONE]")

    msgs_after_first = client.get(f"/sessions/{sess_id}/messages", headers=headers).json()
    assert len(msgs_after_first) == 2

    # 2. 默认 persist_messages=False（模拟前端自行持久化）-> 不应重复新增消息
    resp2 = client.post(
        "/chat/completion",
        json={"session_id": sess_id, "question": "海康威视营收"},
        headers=headers,
    )
    assert resp2.status_code == 200
    msgs_after_second = client.get(f"/sessions/{sess_id}/messages", headers=headers).json()
    assert len(msgs_after_second) == 2


def test_react_online_native_function_calling_loop(stage6_env):
    client, app, session_factory, fake_cache, _ = stage6_env
    headers = register_and_auth_headers(client, "online_user")

    with session_factory() as db:
        user = db.query(User).filter(User.username == "online_user").one()
        kb_a = KnowledgeBase(user_id=user.id, name="授权A", document_count=1)
        kb_b = KnowledgeBase(user_id=user.id, name="禁止B", document_count=1)
        db.add_all([kb_a, kb_b])
        db.flush()
        doc_b = Document(
            knowledge_base_id=kb_b.id,
            user_id=user.id,
            filename="secret_b.txt",
            file_type="txt",
            file_size=50,
            file_path="",
            status="completed",
            chunk_count=1,
        )
        db.add(doc_b)
        db.flush()
        db.add(
            DocumentChunk(
                knowledge_base_id=kb_b.id,
                document_id=doc_b.id,
                user_id=user.id,
                chunk_index=0,
                content="FORBIDDEN_KB_B_DATA_777",
                token_count=10,
            )
        )
        db.commit()
        kb_a_id, kb_b_id = str(kb_a.id), str(kb_b.id)

    # 模拟 AsyncOpenAI 2 轮原生 Function Calling（第 1 轮并行调用 3 个工具，其中知识库故意请求未授权 kb_b）
    captured_calls: List[List[Dict[str, Any]]] = []

    async def _fake_create(**kwargs):
        captured_calls.append(list(kwargs["messages"]))
        if len(captured_calls) == 1:
            msg = SimpleNamespace(
                content="",
                reasoning_content="需要并行查询行业库、海康威视快照及知识库。",
                tool_calls=[
                    SimpleNamespace(
                        id="tc_sql",
                        function=SimpleNamespace(
                            name="text2sql_query",
                            arguments=json.dumps({"question": "智慧交通市场规模", "intent": "stats"}, ensure_ascii=False),
                        ),
                    ),
                    SimpleNamespace(
                        id="tc_stock",
                        function=SimpleNamespace(
                            name="stock_query",
                            arguments=json.dumps({"query": "海康威视"}, ensure_ascii=False),
                        ),
                    ),
                    SimpleNamespace(
                        id="tc_rag",
                        function=SimpleNamespace(
                            name="knowledge_search",
                            arguments=json.dumps({"query": "FORBIDDEN", "kb_ids": [kb_b_id], "mode": "bm25"}, ensure_ascii=False),
                        ),
                    ),
                ],
            )
        else:
            msg = SimpleNamespace(
                content="2024年智慧交通市场规模为3200亿元 ##1$$，海康威视营收893.5亿元 ##2$$。",
                reasoning_content=None,
                tool_calls=[],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=_fake_create))))
    online_controller = ReActChatController(
        settings=get_settings(),
        session_factory=session_factory,
        redis_cache=fake_cache,
        async_llm_client=fake_client,
    )
    app.dependency_overrides[get_react_controller] = lambda: online_controller

    resp = client.post(
        "/chat/completion",
        json={
            "question": "汇总智慧交通市场规模与海康威视营收",
            "kb_ids": [kb_a_id],
            "enable_react": True,
            "search_knowledge": True,
            "search_web": False,
        },
        headers=headers,
    )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)

    # 验证 2 轮 LLM 调用完成，且第 2 轮收到了工具观察，未授权 kb_b 数据绝未泄入
    assert len(captured_calls) == 2
    second_round_tool_msgs = [m for m in captured_calls[1] if m.get("role") == "tool"]
    assert len(second_round_tool_msgs) == 3
    joined_obs = " ".join(m["content"] for m in second_round_tool_msgs)
    assert "3200" in joined_obs
    assert "893.5" in joined_obs
    assert "FORBIDDEN_KB_B_DATA_777" not in joined_obs

    full_answer = "".join(
        d["content"] for e, d in events if e == "message" and isinstance(d, dict) and d.get("thinking") is False
    )
    assert "##1$$" in full_answer and "##2$$" in full_answer
    assert events[-1] == ("end", "[DONE]")


def test_history_dedup_and_sse_error_isolation(stage6_env):
    client, app, session_factory, fake_cache, mem_service = stage6_env
    headers = register_and_auth_headers(client, "edge_user")
    sess_id = client.post("/chat/session", headers=headers).json()["session_id"]

    # 模拟前端提前保存当前 user 消息，验证 assemble_chat_context 自动去重
    client.post(f"/sessions/{sess_id}/messages", json={"role": "user", "content": "第一轮问题"}, headers=headers)
    client.post(f"/sessions/{sess_id}/messages", json={"role": "assistant", "content": "第一轮回答"}, headers=headers)
    client.post(f"/sessions/{sess_id}/messages", json={"role": "user", "content": "当前重复问题"}, headers=headers)

    with session_factory() as db:
        user = db.query(User).filter(User.username == "edge_user").one()
        assembled = assemble_chat_context(
            db=db,
            user_id=user.id,
            question="当前重复问题",
            session_id=sess_id,
            redis_cache=fake_cache,
            memory_service=mem_service,
        )
    assert assembled.user_question_already_persisted is True
    assert len(assembled.history_messages) == 2
    assert assembled.history_messages[-1]["role"] == "assistant"

    # 模拟 LLM 抛出运行时异常，流式网关应优雅返回 event: error + event: end [DONE]
    boom_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("LLM upstream timeout"))))
    )
    app.dependency_overrides[get_react_controller] = lambda: ReActChatController(
        settings=get_settings(),
        session_factory=session_factory,
        redis_cache=fake_cache,
        async_llm_client=boom_client,
    )
    r_err = client.post("/chat/completion", json={"question": "触发异常"}, headers=headers)
    assert r_err.status_code == 200
    err_events = parse_sse_events(r_err.text)
    assert any(e == "error" and "LLM upstream timeout" in str(d) for e, d in err_events)
    assert err_events[-1] == ("end", "[DONE]")
