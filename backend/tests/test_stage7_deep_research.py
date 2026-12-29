"""
第 7 关自动化测试：LangGraph 多智能体深度研究、证据完整性评测基准与容错调度

验收要点：
1. `tests/fixtures/research_cases.json` 全量断言：
   - 6 章大纲调度
   - `allowed_kb="A"` 严格排除越权干扰项 `X1`（报告绝不出现 `9000` / `乙地区`）
   - 同源转载聚类 `[["W1", "W2"]]`
   - 首轮冲突识别 `["W3", "W4"]` -> 自动触发 `re_research` -> `W5` 权威仲裁定案
   - 零 `exec()` 确定性算术精确匹配 `after_supplement` 全部 9 项指标
   - 显式披露缺口 `"分区明细"` 不可得
2. D17 故障并发演练：`max_concurrent_sections=3`、`section_timeout_ms=500`、最多 2 次尝试 ->
   `failed_sections=["s2"]`、`successful_sections=5`、`total_attempts=8`
3. `/research/stream` SSE 全事件链路 + 检查点 CRUD + `user_id` IDOR 多租户隔离
4. 取消信号 (`research_cancelled`) 与真正跳步断点续传 (`POST /research/resume/{session_id}`)
"""

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest

from app.agents.deep_research import (
    DeepResearchGraph,
    ResearchPhase,
    create_initial_state,
    execute_sections_with_resilience,
)
from app.core.config import get_settings
from app.infra.database import reset_db_engine
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.routers.research_router import get_research_graph
from app.services.checkpoint_service import CheckpointService, get_checkpoint_service
from tests.conftest import (
    create_fake_redis_cache,
    create_sqlite_test_engine,
    register_and_auth_headers,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "research_cases.json"


def parse_research_sse(raw_text: str) -> List[Any]:
    events: List[Any] = []
    for line in raw_text.splitlines():
        if line.startswith("data: "):
            body = line[len("data: ") :].strip()
            if body == "[DONE]":
                events.append("[DONE]")
            else:
                events.append(json.loads(body))
    return events


@pytest.fixture()
def stage7_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    monkeypatch.setenv("BOCHA_API_KEY", "")
    monkeypatch.setenv("SERPER_API_KEY", "")
    get_settings.cache_clear()

    _, session_factory = create_sqlite_test_engine()
    fake_cache, _ = create_fake_redis_cache(get_settings())
    cp_service = CheckpointService(session_factory=session_factory, redis_cache=fake_cache)
    graph = DeepResearchGraph(
        settings=get_settings(),
        checkpoint_service=cp_service,
        session_factory=session_factory,
    )

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache
    app.dependency_overrides[get_checkpoint_service] = lambda: cp_service
    app.dependency_overrides[get_research_graph] = lambda: graph

    with TestClient(app) as client:
        yield client, graph, cp_service, session_factory

    app.dependency_overrides.clear()
    reset_db_engine(None)
    get_settings.cache_clear()


def test_research_cases_evidence_integrity_and_arbitration(stage7_env):
    _, graph, _, _ = stage7_env
    case = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    expected = case["expected"]

    final_state = asyncio.run(
        graph.run_sync(
            query=case["query"],
            session_id="eval-case-1",
            allowed_kb=case["allowed_kb"],
            preset_outline=case["sections"],
            evidence_provider=lambda _s: case["initial"],
            supplement_provider=lambda _s: case["supplement"],
            skip_checkpoint=True,
        )
    )

    assert len(final_state["outline"]) == expected["scheduled_sections"]
    assert final_state["excluded_ids"] == expected["excluded_ids"]
    assert final_state["dedup_groups"] == expected["same_origin"]

    # 验证冲突发现与 W5 权威仲裁
    assert final_state["unresolved_conflicts"] == 0
    assert final_state["resolution_sources"] == [expected["resolution_source"]]
    assert any(
        c["source_ids"] == expected["conflict_before_supplement"] and c["resolved"] is True
        for c in final_state["conflicts"]
    )

    # 验证零 exec() 确定性算术精确匹配全部 9 项期望数值
    metrics = final_state["computed_metrics"]
    for key, exp_val in expected["after_supplement"].items():
        assert metrics.get(key) == exp_val, f"指标 {key} 不匹配: 实际={metrics.get(key)} 期望={exp_val}"

    # 验证缺口显式披露且排除越权干扰项
    assert any(g["topic"] == expected["unavailable"] for g in final_state["evidence_gaps"])
    report = final_state["final_report"]
    assert expected["unavailable"] in report
    assert "9000" not in report
    assert "乙地区" not in report


def test_research_cases_fault_tolerance_scheduler():
    case = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    faults = case["faults"]
    exp_fault = case["expected"]["fault_run"]

    async def _fault_worker(sec: Dict[str, Any], attempt_idx: int) -> str:
        sid = sec["id"]
        scripted = faults["attempts"].get(sid, [])
        outcome = scripted[attempt_idx - 1] if attempt_idx - 1 < len(scripted) else faults["default_result"]
        if outcome == "timeout":
            await asyncio.sleep((faults["section_timeout_ms"] + 150) / 1000.0)
            return f"{sid}-never"
        if outcome == "temporary_error":
            await asyncio.sleep(faults["normal_delay_ms"] / 1000.0)
            raise RuntimeError("transient upstream 503")
        await asyncio.sleep(faults["normal_delay_ms"] / 1000.0)
        return f"{sid}-ok"

    report = asyncio.run(
        execute_sections_with_resilience(
            sections=case["sections"],
            worker_fn=_fault_worker,
            max_concurrent_sections=faults["max_concurrent_sections"],
            section_timeout_ms=faults["section_timeout_ms"],
            max_attempts=2,
        )
    )

    assert report.max_observed_concurrency <= faults["max_concurrent_sections"]
    assert report.failed_sections == exp_fault["failed_sections"]
    assert report.successful_sections == exp_fault["successful_sections"]
    assert report.total_attempts == exp_fault["total_attempts"]


def test_research_stream_sse_checkpoints_and_idor(stage7_env):
    client, _, _, _ = stage7_env
    headers_a = register_and_auth_headers(client, "research_alice")
    headers_b = register_and_auth_headers(client, "research_bob")

    sid = "sess-research-001"
    resp = client.post(
        "/research/stream",
        json={
            "query": "智慧交通市场规模与发展趋势",
            "session_id": sid,
            "search_modes": ["local"],
        },
        headers=headers_a,
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    assert resp.headers.get("x-accel-buffering") == "no"

    events = parse_research_sse(resp.text)
    event_types = {e["type"] for e in events if isinstance(e, dict) and "type" in e}
    for required_type in (
        "research_start",
        "phase",
        "outline",
        "search_results",
        "knowledge_graph",
        "charts",
        "section_content",
        "report_draft",
        "review",
        "checkpoint_saved",
        "research_complete",
    ):
        assert required_type in event_types, f"缺少 SSE 事件: {required_type}"
    assert events[-1] == "[DONE]"

    # 检查点查询与列表（Alice 可见）
    r_cp = client.get(f"/research/checkpoint/{sid}", headers=headers_a)
    assert r_cp.status_code == 200 and r_cp.json()["success"] is True
    assert r_cp.json()["checkpoint"]["status"] == "completed"

    r_full = client.get(f"/research/checkpoint/{sid}/full", headers=headers_a)
    assert r_full.status_code == 200 and r_full.json()["checkpoint"]["ui_state_json"] is not None

    r_list = client.get("/research/checkpoints", headers=headers_a)
    assert r_list.status_code == 200 and r_list.json()["total"] == 1

    # 多租户 IDOR 隔离（Bob 绝不能读取或删除 Alice 的检查点）
    assert client.get(f"/research/checkpoint/{sid}", headers=headers_b).json()["success"] is False
    assert client.delete(f"/research/checkpoint/{sid}", headers=headers_b).json()["success"] is False
    assert client.get(f"/research/checkpoint/{sid}", headers=headers_a).json()["success"] is True


def test_research_cancel_and_true_checkpoint_resume(stage7_env):
    client, _, cp_service, session_factory = stage7_env
    headers = register_and_auth_headers(client, "resume_user")
    from app.models.user import User

    with session_factory() as db:
        user_id = str(db.query(User).filter(User.username == "resume_user").one().id)

    # 1. 预置一个停在 analyzing 阶段的 paused 检查点，验证 resume 真正跳步（跳过 plan/research）
    sid_resume = "sess-resume-001"
    paused_state = create_initial_state(
        query="测试断点续传研究",
        session_id=sid_resume,
        user_id=user_id,
        search_web=False,
        search_local=False,
    )
    paused_state["phase"] = ResearchPhase.ANALYZING.value
    paused_state["outline"] = [{"id": "s1", "title": "已有章节", "description": "跳过规划与搜索"}]
    paused_state["raw_evidence"] = [{"id": "E1", "kind": "local", "text": "预置证据：2025年末公共充电桩1200台。"}]
    cp_service.save_checkpoint(
        session_id=sid_resume,
        state=paused_state,
        user_id=user_id,
        ui_state={"research_steps": [{"type": "planning", "status": "completed"}]},
        status="paused",
    )

    r_resume = client.post(f"/research/resume/{sid_resume}", headers=headers)
    assert r_resume.status_code == 200
    resume_events = parse_research_sse(r_resume.text)
    phases = [e.get("phase") for e in resume_events if isinstance(e, dict) and e.get("type") == "phase"]
    assert "planning" not in phases
    assert "researching" not in phases
    assert "analyzing" in phases and "writing" in phases and "reviewing" in phases
    assert any(isinstance(e, dict) and e.get("type") == "research_complete" for e in resume_events)

    # 2. 验证取消标志触发 research_cancelled 事件
    sid_cancel = "sess-cancel-001"
    r_cancel = client.post(f"/research/cancel/{sid_cancel}", headers=headers)
    assert r_cancel.status_code == 200 and r_cancel.json()["success"] is True
    assert cp_service.is_cancelled(sid_cancel) is True

    _, graph, _, _ = stage7_env
    cancelled_state = asyncio.run(
        graph.run_sync(query="会被取消的研究", session_id=sid_cancel, user_id=user_id)
    )
    assert cancelled_state["cancelled"] is True
    assert cancelled_state["phase"] == ResearchPhase.CANCELLED.value


def test_five_concrete_agents_online_llm_and_revise_loop(stage7_env):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.agents.deep_research import (
        BaseResearchAgent,
        ChiefArchitect,
        CriticMaster,
        DataAnalyst,
        DeepScout,
        LeadWriter,
    )

    _, _, cp_service, session_factory = stage7_env

    # 按调用顺序模拟 5 大具象 Agent 的在线 LLM 响应：
    # 1. ChiefArchitect 规划 -> 2. DataAnalyst 洞察 -> 3. LeadWriter 初稿
    # 4. CriticMaster 第 1 轮打回修订 -> 5. LeadWriter 修订稿 -> 6. CriticMaster 第 2 轮通过
    scripted_outputs = [
        json.dumps(
            {
                "outline": [
                    {"id": "s1", "title": "政策背景", "description": "梳理政策"},
                    {"id": "s2", "title": "市场展望", "description": "研判趋势"},
                ],
                "research_questions": ["核心政策有哪些？"],
                "key_entities": ["智慧交通"],
            },
            ensure_ascii=False,
        ),
        json.dumps({"insights": ["智慧交通进入规模化落地期"]}, ensure_ascii=False),
        "# 初稿报告\n内容尚需补充数据支撑。",
        json.dumps(
            {
                "quality_score": 6.5,
                "verdict": "revise",
                "issues": [{"issue_type": "depth", "severity": "major", "description": "补充定量结论"}],
            },
            ensure_ascii=False,
        ),
        "# 修订终稿\n已补充定量结论与智慧交通规模化落地分析。",
        json.dumps({"quality_score": 9.2, "verdict": "pass", "issues": []}, ensure_ascii=False),
    ]
    call_idx = 0

    async def _fake_llm(**_kwargs):
        nonlocal call_idx
        content = scripted_outputs[call_idx]
        call_idx += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=_fake_llm)))
    )
    online_graph = DeepResearchGraph(
        settings=get_settings(),
        checkpoint_service=cp_service,
        session_factory=session_factory,
        async_llm_client=fake_client,
    )

    # 校验 5 大具象 Agent 类型完整独立
    assert isinstance(online_graph.architect, ChiefArchitect) and isinstance(online_graph.architect, BaseResearchAgent)
    assert isinstance(online_graph.scout, DeepScout) and isinstance(online_graph.scout, BaseResearchAgent)
    assert isinstance(online_graph.analyst, DataAnalyst) and isinstance(online_graph.analyst, BaseResearchAgent)
    assert isinstance(online_graph.writer, LeadWriter) and isinstance(online_graph.writer, BaseResearchAgent)
    assert isinstance(online_graph.critic, CriticMaster) and isinstance(online_graph.critic, BaseResearchAgent)

    final_state = asyncio.run(
        online_graph.run_sync(
            query="智慧交通 2025 趋势分析",
            session_id="eval-5agents-online",
            evidence_provider=lambda _s: [
                {"id": "E1", "kind": "local", "text": "2025年智慧交通市场规模预计达到3680亿元。"}
            ],
            skip_checkpoint=True,
        )
    )

    assert call_idx == 6
    assert final_state["phase"] == ResearchPhase.COMPLETED.value
    assert final_state["iteration"] == 1
    assert final_state["quality_score"] == 9.2
    assert "修订终稿" in final_state["final_report"]
    assert "智慧交通进入规模化落地期" in final_state["insights"]

    logged_agents = {entry["agent"] for entry in final_state["logs"]}
    assert logged_agents == {
        "ChiefArchitect",
        "DeepScout",
        "DataAnalyst",
        "LeadWriter",
        "CriticMaster",
    }
