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
from app.models.chat import ChatAttachment, ChatAttachmentChunk, ChatSession, LongTermMemory
from app.models.knowledge import Document, DocumentChunk, KnowledgeBase
from app.models.user import User
from app.routers.chat_router import get_react_controller
from app.services.attachment_rag_service import AttachmentRAGService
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


def test_level3_session_attachment_hybrid_rag_and_fair_budget(stage6_env):
    """
    验收 Level 3 会话级临时附件 RAG：
    1. 25,000+ 字超长附件自动切片入库，末尾第 23,000 字处的关键结论可被精准跨页召回（彻底告别前 8000 字一刀切丢失）；
    2. 多附件（1 短 + 4 超长）注水式公平预算分配：短附件全文无损注入，第 4 个大附件绝不被 `break` 饿死；
    3. 支持 Dense Vector + BM25 的 `hybrid_rrf+rerank` 融合及宽泛总结的首中尾结构化采样；
    4. SSE `thinking: true` 帧透明播报每份附件是“完整加载全文”还是“启用会话级 RAG 检索”；
    5. 删除附件时级联清理 `chat_attachment_chunks` 切片记录。
    """
    from unittest.mock import MagicMock

    client, _, session_factory, fake_cache, mem_service = stage6_env
    headers = register_and_auth_headers(client, "rag_att_user")
    sess_id = client.post("/chat/session", headers=headers).json()["session_id"]

    # 构造一份 > 24,000 字的超长报告，核心答案藏在最末尾（旧版 8000 字硬截断必丢）
    filler_paragraphs = [
        f"第{idx}章节背景综述：传统液态锂离子电池产业链在正极材料、隔膜与电解液环节保持平稳演进，产能利用率逐步出清。" * 5
        for idx in range(1, 110)
    ]
    tail_conclusion = (
        "最终章核心预测结论：2026年全固态电池量产装车量预计突破8.6GWh，头部产线良品率达到91.4%，"
        "硫化物电解质成本下降至每公斤380元。"
    )
    huge_report_text = "\n\n".join(["第一章 2025-2026动力电池技术演进白皮书导言"] + filler_paragraphs + [tail_conclusion])
    assert len(huge_report_text) > 24000

    up_huge = client.post(
        "/attachments",
        headers=headers,
        data={"session_id": sess_id},
        files={"file": ("solid_state_whitepaper.txt", huge_report_text.encode("utf-8"), "text/plain")},
    )
    assert up_huge.status_code == 201
    huge_att_id = up_huge.json()["id"]

    # 再上传 1 个短附件 + 3 个 10,000 字长附件（共 5 个附件，总字数 > 54,000 字，验证第 5 个文件不会饿死）
    up_short = client.post(
        "/attachments",
        headers=headers,
        data={"session_id": sess_id},
        files={"file": ("quick_note.txt", "会议纪要：重点核实固态电池良品率与钠电渗透率。".encode("utf-8"), "text/plain")},
    )
    short_att_id = up_short.json()["id"]

    other_long_ids: List[str] = []
    for i in range(1, 4):
        pad = "\n\n".join([f"附录{i}-第{k}段常规宏观经济与上游矿产价格波动跟踪数据记录。" * 5 for k in range(60)])
        extra_tail = (
            "第四份长附件专项结论：2026年钠离子电池在电动两轮车细分市场的渗透率预计达35.8%。"
            if i == 3
            else f"附录{i}结尾常规说明。"
        )
        body = f"附录{i}导览标题\n\n{pad}\n\n{extra_tail}"
        assert len(body) > 9000
        r_up = client.post(
            "/attachments",
            headers=headers,
            data={"session_id": sess_id},
            files={"file": (f"appendix_{i}.txt", body.encode("utf-8"), "text/plain")},
        )
        assert r_up.status_code == 201
        other_long_ids.append(r_up.json()["id"])

    all_att_ids = [huge_att_id, short_att_id, *other_long_ids]

    # 1. 验证后台任务已自动生成持久化语义切片
    import uuid as _uuid

    with session_factory() as db:
        user = db.query(User).filter(User.username == "rag_att_user").one()
        huge_chunks = (
            db.query(ChatAttachmentChunk)
            .filter(
                ChatAttachmentChunk.attachment_id == _uuid.UUID(huge_att_id),
                ChatAttachmentChunk.user_id == user.id,
            )
            .count()
        )
        assert huge_chunks > 30

        # 2. 验证离线 BM25 + 公平预算分配：短文件全文无损，第 1 个超长文件尾部与最后 1 个超长文件尾部同时被精准召回！
        assembled = assemble_chat_context(
            db=db,
            user_id=user.id,
            question="2026年全固态电池量产装车量、良品率以及钠离子电池两轮车渗透率分别是多少？",
            session_id=sess_id,
            attachment_ids=all_att_ids,
            redis_cache=fake_cache,
            memory_service=mem_service,
        )
        assert len(assembled.attachment_filenames) == 5  # 0 个附件被饿死丢弃
        assert "完整全文" in assembled.attachment_context
        assert "8.6GWh" in assembled.attachment_context
        assert "91.4%" in assembled.attachment_context
        assert "35.8%" in assembled.attachment_context
        assert any("已完整加载全文" in n for n in assembled.attachment_notices)
        assert any("会话级 RAG 检索" in n for n in assembled.attachment_notices)

        # 3. 验证在线 Vector + BM25 -> hybrid_rrf+rerank 双路融合分支
        last_chunk_row = (
            db.query(ChatAttachmentChunk)
            .filter(ChatAttachmentChunk.attachment_id == _uuid.UUID(huge_att_id))
            .order_by(ChatAttachmentChunk.chunk_index.desc())
            .first()
        )
        mock_embed = MagicMock()
        mock_embed.is_configured = True
        mock_embed.embed_query.return_value = [0.12] * 16
        mock_embed.rerank.return_value = [(0, 0.99)]

        mock_milvus = MagicMock()
        mock_milvus.search_attachment_chunks.return_value = [
            {
                "chunk_id": str(last_chunk_row.id),
                "session_id": sess_id,
                "attachment_id": huge_att_id,
                "filename": "solid_state_whitepaper.txt",
                "chunk_index": last_chunk_row.chunk_index,
                "content": last_chunk_row.content,
                "score": 0.96,
            }
        ]
        custom_att_rag = AttachmentRAGService(
            settings=get_settings(),
            embedding_service=mock_embed,
            milvus_store=mock_milvus,
        )
        assembled_hybrid = assemble_chat_context(
            db=db,
            user_id=user.id,
            question="全固态电池量产装车量预测",
            session_id=sess_id,
            attachment_ids=[huge_att_id],
            redis_cache=fake_cache,
            memory_service=mem_service,
            attachment_rag_service=custom_att_rag,
        )
        assert "hybrid_rrf+rerank" in assembled_hybrid.attachment_context
        assert "8.6GWh" in assembled_hybrid.attachment_context

    # 4. 验证 SSE 流式接口向前端透明推送 `[附件上下文]` 思考帧并命中长文尾部答案
    sse_resp = client.post(
        "/chat/completion/v3",
        headers=headers,
        json={
            "session_id": sess_id,
            "question": "2026年全固态电池量产装车量与良品率预测是多少？",
            "attachment_ids": [huge_att_id, short_att_id],
        },
    )
    assert sse_resp.status_code == 200
    sse_events = parse_sse_events(sse_resp.text)
    thinking_str = "".join(
        d["content"] for e, d in sse_events if e == "message" and isinstance(d, dict) and d.get("thinking") is True
    )
    answer_str = "".join(
        d["content"] for e, d in sse_events if e == "message" and isinstance(d, dict) and d.get("thinking") is False
    )
    assert "[附件上下文]" in thinking_str
    assert "会话级 RAG 检索" in thinking_str
    assert "已完整加载全文" in thinking_str
    assert "8.6GWh" in answer_str
    assert "91.4%" in answer_str

    # 5. 验证删除附件后级联清空其持久化切片，杜绝幽灵数据残留
    del_resp = client.delete(f"/attachments/{huge_att_id}", headers=headers)
    assert del_resp.status_code == 204
    with session_factory() as db:
        import uuid as _uuid

        rem = (
            db.query(ChatAttachmentChunk)
            .filter(ChatAttachmentChunk.attachment_id == _uuid.UUID(huge_att_id))
            .count()
        )
        assert rem == 0
