"""DeepScout（深度侦察员）：有界并发多源证据采集与冲突补充检索"""

import asyncio
import time
from typing import Any, Dict, List, Optional
import uuid

from langchain_core.runnables import RunnableConfig
from sqlalchemy.orm import Session, sessionmaker

from app.agents.deep_research.agents.architect import build_default_outline
from app.agents.deep_research.agents.base import BaseResearchAgent, emit_stream_event
from app.agents.deep_research.evidence_engine import compile_evidence_snapshot
from app.agents.deep_research.scheduler import (
    SectionWorkerFn,
    execute_sections_with_resilience,
)
from app.agents.deep_research.state import ResearchPhase, ResearchState
from app.agents.tools import ToolContext, ToolRegistry, build_default_tool_registry
from app.core.config import Settings
from app.infra.database import get_session_factory


class DeepScout(BaseResearchAgent):
    """深度侦察员 Agent：负责调用 ToolRegistry 并发采证与补充检索"""

    name = "DeepScout"
    role = "深度侦察员"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        async_llm_client: Optional[Any] = None,
        model: Optional[str] = None,
        tool_registry: Optional[ToolRegistry] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        max_concurrent_sections: int = 3,
        section_timeout_ms: int = 15000,
        max_section_attempts: int = 2,
    ) -> None:
        super().__init__(settings=settings, async_llm_client=async_llm_client, model=model)
        self.tool_registry = tool_registry or build_default_tool_registry()
        self._session_factory = session_factory
        self.max_concurrent_sections = max_concurrent_sections
        self.section_timeout_ms = section_timeout_ms
        self.max_section_attempts = max_section_attempts

    def _get_session_factory(self) -> sessionmaker[Session]:
        return self._session_factory or get_session_factory()

    async def _collect_real_evidence_for_section(
        self,
        sec: Dict[str, Any],
        state: ResearchState,
    ) -> List[Dict[str, Any]]:
        """调用第 5 关统一 ToolRegistry 收集单章多源证据（每个工具使用独立短 Session）"""
        sec_id = str(sec.get("id") or "")
        sec_query = f"{state.get('query', '')} {sec.get('title', '')}".strip()
        user_id_raw = state.get("user_id")
        user_uuid: Optional[uuid.UUID] = None
        if user_id_raw:
            try:
                user_uuid = uuid.UUID(str(user_id_raw))
            except ValueError:
                user_uuid = None

        collected: List[Dict[str, Any]] = []
        factory = self._get_session_factory()

        def _make_ctx(db: Session) -> ToolContext:
            return ToolContext(
                user_id=user_uuid,
                db=db,
                kb_ids=state.get("kb_ids"),
                session_id=state.get("session_id"),
            )

        # 1. 结构化行业数据库 Text2SQL
        if state.get("search_local") or sec_id in ("s1", "s2", "s3"):
            with factory() as db:
                sql_res = await self.tool_registry.invoke(
                    "text2sql_query",
                    {"question": sec_query, "intent": "stats"},
                    _make_ctx(db),
                )
            if sql_res.success and isinstance(sql_res.data, dict):
                rows = sql_res.data.get("data") or []
                if rows:
                    summary_lines = [
                        ", ".join(f"{k}={v}" for k, v in r.items() if v is not None)
                        for r in rows[:5]
                    ]
                    collected.append(
                        {
                            "id": f"DB_{sec_id}",
                            "kind": "database",
                            "title": f"行业数据库-{sec.get('title', sec_id)}",
                            "url": "db://industry_assistant_rebuild",
                            "text": "；".join(summary_lines),
                        }
                    )

        # 2. 私有知识库混合检索（严格遵循 kb_ids 白名单）
        if state.get("search_local") and user_uuid is not None:
            with factory() as db:
                rag_res = await self.tool_registry.invoke(
                    "knowledge_search",
                    {"query": sec_query, "top_k": 3, "mode": "hybrid"},
                    _make_ctx(db),
                )
            for idx, src in enumerate(rag_res.sources or [], start=1):
                collected.append(
                    {
                        "id": f"L_{sec_id}_{idx}",
                        "kind": "local",
                        "kb_id": src.get("kb_id"),
                        "doc_id": src.get("doc_id"),
                        "title": src.get("title", "知识库文档"),
                        "url": src.get("url", ""),
                        "text": str(src.get("content") or src.get("snippet") or ""),
                    }
                )

        # 3. 联网实时搜索
        if state.get("search_web"):
            with factory() as db:
                ws_res = await self.tool_registry.invoke(
                    "web_search",
                    {"query": sec_query, "count": 3},
                    _make_ctx(db),
                )
            for idx, src in enumerate(ws_res.sources or [], start=1):
                collected.append(
                    {
                        "id": f"W_{sec_id}_{idx}",
                        "kind": "web",
                        "title": src.get("title", "网页来源"),
                        "url": src.get("url", ""),
                        "text": str(src.get("snippet") or ""),
                    }
                )

        return collected

    async def run(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        start = time.perf_counter()
        configurable = (config or {}).get("configurable", {})
        evidence_provider = configurable.get("evidence_provider")
        section_worker: Optional[SectionWorkerFn] = configurable.get("section_worker")
        outline = list(state.get("outline") or []) or build_default_outline(state.get("query", ""))

        emit_stream_event(
            {
                "type": "research_step",
                "content": {
                    "step_type": "searching",
                    "title": "🔍 搜索阶段",
                    "subtitle": f"{self.name} 并发采集多源证据",
                    "status": "running",
                },
            }
        )

        raw_evidence: List[Dict[str, Any]] = []
        failed_sections: List[str] = []
        successful_sections = len(outline)
        total_attempts = len(outline)
        section_errors: Dict[str, str] = {}
        mode = "tools"

        if evidence_provider is not None:
            provided = evidence_provider(state)
            if asyncio.iscoroutine(provided):
                provided = await provided
            raw_evidence = list(provided or [])
            mode = "injected"
        else:
            worker = section_worker or (lambda sec, _attempt: self._collect_real_evidence_for_section(sec, state))
            report = await execute_sections_with_resilience(
                sections=outline,
                worker_fn=worker,
                max_concurrent_sections=configurable.get("max_concurrent_sections", self.max_concurrent_sections),
                section_timeout_ms=configurable.get("section_timeout_ms", self.section_timeout_ms),
                max_attempts=configurable.get("max_section_attempts", self.max_section_attempts),
            )
            failed_sections = report.failed_sections
            successful_sections = report.successful_sections
            total_attempts = report.total_attempts
            section_errors = report.errors
            for sec_res in report.section_results.values():
                if isinstance(sec_res, list):
                    raw_evidence.extend(sec_res)

        snapshot = compile_evidence_snapshot(
            query=state.get("query", ""),
            raw_evidence=raw_evidence,
            allowed_kb=state.get("allowed_kb"),
            kb_ids=state.get("kb_ids"),
        )

        emit_stream_event(
            {
                "type": "search_results",
                "content": {
                    "results": [
                        {
                            "id": str(item.get("id") or i),
                            "title": str(item.get("title") or item.get("source_name") or item.get("id") or "来源"),
                            "source": str(item.get("kind") or "web"),
                            "date": str(item.get("date") or ""),
                            "url": str(item.get("url") or item.get("link") or ""),
                            "snippet": str(item.get("text") or item.get("content") or "")[:200],
                        }
                        for i, item in enumerate(snapshot["unique_evidence"])
                    ]
                },
            }
        )
        emit_stream_event(
            {
                "type": "research_step",
                "content": {
                    "step_type": "searching",
                    "title": "🔍 搜索阶段",
                    "subtitle": f"保留 {len(snapshot['unique_evidence'])} 条独立证据",
                    "status": "completed",
                    "stats": {"results_count": len(snapshot["unique_evidence"])},
                },
            }
        )

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="collect_evidence",
            summary=(
                f"采集 {len(raw_evidence)} 条证据 -> 过滤排除 {len(snapshot['excluded_ids'])} 条 -> "
                f"保留独立证据 {len(snapshot['unique_evidence'])} 条，未解冲突 {snapshot['unresolved_conflicts']} 处"
            ),
            duration_ms=duration_ms,
            mode=mode,
        )
        return {
            "phase": ResearchPhase.ANALYZING.value,
            "raw_evidence": raw_evidence,
            "failed_sections": failed_sections,
            "successful_sections": successful_sections,
            "total_attempts": total_attempts,
            "section_errors": section_errors,
            "logs": self.append_log(state, log_entry),
            **snapshot,
        }

    async def run_supplement(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        """针对 CriticMaster 检出的冲突，执行高权威补充检索并重新编译证据快照"""
        start = time.perf_counter()
        configurable = (config or {}).get("configurable", {})
        supplement_provider = configurable.get("supplement_provider")
        supplement_items: List[Dict[str, Any]] = []
        mode = "tools"

        if supplement_provider is not None:
            provided = supplement_provider(state)
            if asyncio.iscoroutine(provided):
                provided = await provided
            supplement_items = list(provided or [])
            mode = "injected"
        elif state.get("search_web"):
            pending = state.get("pending_search_queries") or [state.get("query", "")]
            factory = self._get_session_factory()
            for idx, pq in enumerate(pending[:2], start=1):
                with factory() as db:
                    ws_res = await self.tool_registry.invoke(
                        "web_search",
                        {"query": pq, "count": 3},
                        ToolContext(db=db, session_id=state.get("session_id")),
                    )
                for j, src in enumerate(ws_res.sources or [], start=1):
                    supplement_items.append(
                        {
                            "id": f"WSUP_{idx}_{j}",
                            "kind": "web",
                            "title": src.get("title", "补充来源"),
                            "url": src.get("url", ""),
                            "text": str(src.get("snippet") or ""),
                        }
                    )

        combined_raw = list(state.get("raw_evidence") or []) + supplement_items
        snapshot = compile_evidence_snapshot(
            query=state.get("query", ""),
            raw_evidence=combined_raw,
            allowed_kb=state.get("allowed_kb"),
            kb_ids=state.get("kb_ids"),
        )

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="supplement_search",
            summary=(
                f"补充 {len(supplement_items)} 条权威证据；"
                f"仲裁来源={snapshot['resolution_sources']}，剩余未解冲突={snapshot['unresolved_conflicts']}"
            ),
            duration_ms=duration_ms,
            mode=mode,
        )
        return {
            "phase": ResearchPhase.WRITING.value,
            "iteration": int(state.get("iteration") or 0) + 1,
            "supplement_fetched": True,
            "raw_evidence": combined_raw,
            "logs": self.append_log(state, log_entry),
            **snapshot,
        }
