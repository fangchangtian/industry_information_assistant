"""
DeepResearch V2 - 纯 LangGraph 多智能体编排器

遵循“图归编排，Agent 归决策，Engine 归确定性计算”的三层解耦架构：
  [conditional entry by state.phase]
    plan        -> ChiefArchitect.run()
    research    -> DeepScout.run()
    analyze     -> DataAnalyst.run()
    write       -> LeadWriter.run()
    review      -> CriticMaster.run()
         |-- re_research -> DeepScout.run_supplement() -> write
         |-- revise      -> LeadWriter.revise()        -> review
         `-- complete    -> END

`graph.py` 本身只负责：拓扑连线、断点跳步入口、取消检查、检查点持久化与 SSE 流式转发。
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional
import uuid

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session, sessionmaker

from app.agents.deep_research.agents import (
    ChiefArchitect,
    CriticMaster,
    DataAnalyst,
    DeepScout,
    LeadWriter,
    emit_stream_event,
)
from app.agents.deep_research.scheduler import SectionWorkerFn
from app.agents.deep_research.state import (
    ResearchPhase,
    ResearchState,
    create_initial_state,
)
from app.agents.tools import ToolRegistry, build_default_tool_registry
from app.core.config import Settings, get_settings
from app.services.checkpoint_service import CheckpointService, get_checkpoint_service

logger = logging.getLogger("app.agents.deep_research.graph")


def _format_sse_data(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _build_ui_state(state: Dict[str, Any], step_info: Dict[str, Any], existing_ui: Dict[str, Any]) -> Dict[str, Any]:
    steps = list(existing_ui.get("research_steps") or [])
    matched = next((s for s in steps if s.get("type") == step_info.get("type")), None)
    if matched:
        matched.update(step_info)
    else:
        steps.append(step_info)

    search_results = [
        {
            "id": str(item.get("id") or i),
            "title": str(item.get("title") or item.get("source_name") or item.get("id") or f"证据 {i+1}"),
            "source": str(item.get("kind") or "web"),
            "date": str(item.get("date") or ""),
            "url": str(item.get("url") or item.get("link") or ""),
            "snippet": str(item.get("text") or item.get("content") or "")[:220],
        }
        for i, item in enumerate(state.get("unique_evidence") or [])
    ]

    return {
        "research_steps": steps,
        "search_results": search_results,
        "charts": state.get("charts") or [],
        "knowledge_graph": state.get("knowledge_graph") or {"nodes": [], "edges": []},
        "streaming_report": state.get("final_report") or "",
    }


class DeepResearchGraph:
    """基于 LangGraph StateGraph 的高可靠多智能体纯编排器"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        tool_registry: Optional[ToolRegistry] = None,
        checkpoint_service: Optional[CheckpointService] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        async_llm_client: Optional[Any] = None,
        max_concurrent_sections: int = 3,
        section_timeout_ms: int = 15000,
        max_section_attempts: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self.tool_registry = tool_registry or build_default_tool_registry()
        self.checkpoint_service = checkpoint_service or get_checkpoint_service()

        # 组装 5 大具象 Agent（各自独立封装提示词与双模 LLM 推理）
        self.architect = ChiefArchitect(settings=self.settings, async_llm_client=async_llm_client)
        self.scout = DeepScout(
            settings=self.settings,
            async_llm_client=async_llm_client,
            tool_registry=self.tool_registry,
            session_factory=session_factory,
            max_concurrent_sections=max_concurrent_sections,
            section_timeout_ms=section_timeout_ms,
            max_section_attempts=max_section_attempts,
        )
        self.analyst = DataAnalyst(settings=self.settings, async_llm_client=async_llm_client)
        self.writer = LeadWriter(settings=self.settings, async_llm_client=async_llm_client)
        self.critic = CriticMaster(settings=self.settings, async_llm_client=async_llm_client)

        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(ResearchState)

        workflow.add_node("plan", self._plan_node)
        workflow.add_node("research", self._research_node)
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("write", self._write_node)
        workflow.add_node("review", self._review_node)
        workflow.add_node("re_research", self._re_research_node)
        workflow.add_node("revise", self._revise_node)

        # 真正的断点跳步入口：根据检查点保存的 phase 直接跳转到对应阶段
        workflow.set_conditional_entry_point(
            self._route_entry,
            {
                "plan": "plan",
                "research": "research",
                "analyze": "analyze",
                "write": "write",
                "review": "review",
                "re_research": "re_research",
                "revise": "revise",
                "end": END,
            },
        )

        workflow.add_conditional_edges("plan", lambda s: "end" if s.get("cancelled") else "research", {"research": "research", "end": END})
        workflow.add_conditional_edges("research", lambda s: "end" if s.get("cancelled") else "analyze", {"analyze": "analyze", "end": END})
        workflow.add_conditional_edges("analyze", lambda s: "end" if s.get("cancelled") else "write", {"write": "write", "end": END})
        workflow.add_conditional_edges("write", lambda s: "end" if s.get("cancelled") else "review", {"review": "review", "end": END})
        workflow.add_conditional_edges(
            "review",
            self._route_after_review,
            {"re_research": "re_research", "revise": "revise", "complete": END},
        )
        workflow.add_conditional_edges("re_research", lambda s: "end" if s.get("cancelled") else "write", {"write": "write", "end": END})
        workflow.add_conditional_edges("revise", lambda s: "end" if s.get("cancelled") else "review", {"review": "review", "end": END})
        return workflow.compile()

    @staticmethod
    def _route_entry(state: ResearchState) -> str:
        phase = str(state.get("phase") or ResearchPhase.INIT.value)
        mapping = {
            ResearchPhase.INIT.value: "plan",
            ResearchPhase.PLANNING.value: "plan",
            ResearchPhase.RESEARCHING.value: "research",
            ResearchPhase.ANALYZING.value: "analyze",
            ResearchPhase.WRITING.value: "write",
            ResearchPhase.REVIEWING.value: "review",
            ResearchPhase.RE_RESEARCHING.value: "re_research",
            ResearchPhase.REVISING.value: "revise",
            ResearchPhase.COMPLETED.value: "end",
            ResearchPhase.CANCELLED.value: "end",
        }
        return mapping.get(phase, "plan")

    @staticmethod
    def _route_after_review(state: ResearchState) -> Literal["re_research", "revise", "complete"]:
        if state.get("cancelled"):
            return "complete"
        phase = str(state.get("phase") or "")
        if phase == ResearchPhase.RE_RESEARCHING.value:
            return "re_research"
        if phase == ResearchPhase.REVISING.value:
            return "revise"
        return "complete"

    def _check_cancel(self, state: ResearchState) -> Optional[Dict[str, Any]]:
        session_id = str(state.get("session_id") or "")
        if session_id and self.checkpoint_service.is_cancelled(session_id):
            emit_stream_event({"type": "research_cancelled", "session_id": session_id, "content": "研究已被用户取消"})
            self.checkpoint_service.update_status(
                session_id=session_id,
                status="paused",
                user_id=state.get("user_id"),
            )
            return {"cancelled": True, "phase": ResearchPhase.CANCELLED.value}
        return None

    def _persist_checkpoint(
        self,
        state: ResearchState,
        delta: Dict[str, Any],
        config: RunnableConfig,
        step_info: Dict[str, Any],
        status: str = "running",
    ) -> None:
        configurable = (config or {}).get("configurable", {})
        if configurable.get("skip_checkpoint"):
            return
        session_id = str(state.get("session_id") or "")
        if not session_id:
            return
        merged = {**state, **delta}
        ui_state = _build_ui_state(merged, step_info, configurable.get("ui_state") or {})
        configurable["ui_state"] = ui_state
        cp_id = self.checkpoint_service.save_checkpoint(
            session_id=session_id,
            state=merged,
            user_id=merged.get("user_id"),
            ui_state=ui_state,
            final_report=merged.get("final_report") or None,
            status=status,
        )
        if cp_id:
            emit_stream_event({"type": "checkpoint_saved", "phase": merged.get("phase", ""), "session_id": session_id})

    # ==================== 7 个轻量编排节点（仅委托给对应具象 Agent） ====================

    async def _plan_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "planning", "content": f"{self.architect.name} 正在拆解研究大纲..."})
        delta = await self.architect.run(state, config)
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "planning", "title": "📋 规划阶段", "status": "completed", "stats": {"sections_count": len(delta.get("outline") or [])}},
        )
        return delta

    async def _research_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "researching", "content": f"{self.scout.name} 正在并发采证..."})
        delta = await self.scout.run(state, config)
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "searching", "title": "🔍 搜索阶段", "status": "completed", "stats": {"results_count": len(delta.get("unique_evidence") or [])}},
        )
        return delta

    async def _analyze_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "analyzing", "content": f"{self.analyst.name} 正在仲裁冲突与计算指标..."})
        delta = await self.analyst.run(state, config)
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "analyzing", "title": "📊 分析阶段", "status": "completed", "stats": {"charts_count": len(delta.get("charts") or [])}},
        )
        return delta

    async def _write_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "writing", "content": f"{self.writer.name} 正在撰写研究报告..."})
        delta = await self.writer.run(state, config)
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "writing", "title": "✍️ 写作阶段", "status": "completed", "stats": {"word_count": len(delta.get("final_report") or "")}},
        )
        return delta

    async def _review_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "reviewing", "content": f"{self.critic.name} 正在执行对抗式审计..."})
        delta = await self.critic.run(state, config)
        done = delta.get("phase") == ResearchPhase.COMPLETED.value
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "reviewing", "title": "🔎 审核阶段", "status": "completed" if done else "running"},
            status="completed" if done else "running",
        )
        return delta

    async def _re_research_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "re_researching", "content": f"{self.scout.name} 正在拉取权威补充证据..."})
        delta = await self.scout.run_supplement(state, config)
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "re_researching", "title": "🔄 补充搜索", "status": "completed"},
        )
        return delta

    async def _revise_node(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        if cancelled := self._check_cancel(state):
            return cancelled
        emit_stream_event({"type": "phase", "phase": "revising", "content": f"{self.writer.name} 正在按评审意见修订..."})
        delta = await self.writer.revise(state, config)
        self._persist_checkpoint(
            state,
            delta,
            config,
            {"type": "revising", "title": "📝 修订阶段", "status": "completed"},
        )
        return delta

    # ==================== 对外执行入口 ====================

    async def run_sync(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        search_web: bool = True,
        search_local: bool = False,
        kb_ids: Optional[List[str]] = None,
        allowed_kb: Optional[str] = None,
        max_iterations: int = 3,
        preset_outline: Optional[List[Dict[str, Any]]] = None,
        evidence_provider: Any = None,
        supplement_provider: Any = None,
        section_worker: Optional[SectionWorkerFn] = None,
        skip_checkpoint: bool = False,
        resume_state: Optional[ResearchState] = None,
    ) -> ResearchState:
        """非流式运行完整 LangGraph 状态图（供单元测试与批量评测使用）"""
        sid = session_id or str(uuid.uuid4())
        state = resume_state or create_initial_state(
            query=query,
            session_id=sid,
            user_id=user_id,
            search_web=search_web,
            search_local=search_local,
            kb_ids=kb_ids,
            allowed_kb=allowed_kb,
            max_iterations=max_iterations,
            preset_outline=preset_outline,
        )
        config: RunnableConfig = {
            "configurable": {
                "user_id": user_id,
                "ui_state": {"research_steps": []},
                "evidence_provider": evidence_provider,
                "supplement_provider": supplement_provider,
                "section_worker": section_worker,
                "skip_checkpoint": skip_checkpoint,
            }
        }
        return await self.graph.ainvoke(state, config=config)

    async def stream_research(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        search_web: bool = True,
        search_local: bool = False,
        kb_ids: Optional[List[str]] = None,
        allowed_kb: Optional[str] = None,
        max_iterations: int = 3,
        resume: bool = False,
        preset_outline: Optional[List[Dict[str, Any]]] = None,
        evidence_provider: Any = None,
        supplement_provider: Any = None,
    ) -> AsyncGenerator[str, None]:
        """流式执行 LangGraph 深度研究，实时产出前端兼容 SSE 事件帧"""
        sid = session_id or str(uuid.uuid4())
        ui_state: Dict[str, Any] = {"research_steps": []}

        if resume:
            full_cp = self.checkpoint_service.load_full_checkpoint(sid, user_id=user_id)
            if not full_cp or not isinstance(full_cp.get("state_json"), dict):
                yield _format_sse_data({"type": "error", "content": "未找到可恢复的研究检查点"})
                yield "data: [DONE]\n\n"
                return
            state = dict(full_cp["state_json"])  # type: ignore[assignment]
            if isinstance(full_cp.get("ui_state_json"), dict):
                ui_state = dict(full_cp["ui_state_json"])
            self.checkpoint_service.clear_cancel_flag(sid)
        else:
            self.checkpoint_service.clear_cancel_flag(sid)
            state = create_initial_state(
                query=query,
                session_id=sid,
                user_id=user_id,
                search_web=search_web,
                search_local=search_local,
                kb_ids=kb_ids,
                allowed_kb=allowed_kb,
                max_iterations=max_iterations,
                preset_outline=preset_outline,
            )

        yield _format_sse_data(
            {
                "type": "research_start",
                "query": state.get("query", query),
                "session_id": sid,
                "resumed": resume,
                "start_phase": state.get("phase", ResearchPhase.INIT.value),
            }
        )

        config: RunnableConfig = {
            "configurable": {
                "user_id": user_id,
                "ui_state": ui_state,
                "evidence_provider": evidence_provider,
                "supplement_provider": supplement_provider,
            }
        }

        final_state: Dict[str, Any] = dict(state)
        try:
            async for mode, chunk in self.graph.astream(
                state,
                config=config,
                stream_mode=["updates", "custom"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    yield _format_sse_data(chunk)
                elif mode == "updates" and isinstance(chunk, dict):
                    for _, node_delta in chunk.items():
                        if isinstance(node_delta, dict):
                            final_state.update(node_delta)

            if not final_state.get("cancelled"):
                yield _format_sse_data(
                    {
                        "type": "research_complete",
                        "session_id": sid,
                        "final_report": final_state.get("final_report", ""),
                        "references": final_state.get("references", []),
                        "quality_score": final_state.get("quality_score", 0.0),
                        "audit_summary": {
                            "excluded_ids": final_state.get("excluded_ids", []),
                            "dedup_groups": final_state.get("dedup_groups", []),
                            "conflicts": final_state.get("conflicts", []),
                            "evidence_gaps": final_state.get("evidence_gaps", []),
                            "computed_metrics": final_state.get("computed_metrics", {}),
                        },
                    }
                )
        except asyncio.CancelledError:
            logger.info("客户端断开深度研究 SSE 连接 (session_id=%s)", sid)
            raise
        except Exception as exc:
            logger.exception("深度研究执行异常 (session_id=%s): %s", sid, exc)
            self.checkpoint_service.update_status(sid, status="failed", user_id=user_id, error_message=str(exc))
            yield _format_sse_data({"type": "error", "content": str(exc)})

        yield "data: [DONE]\n\n"
