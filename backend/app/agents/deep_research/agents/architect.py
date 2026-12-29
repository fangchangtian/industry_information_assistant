"""ChiefArchitect（首席架构师）：拆解研究大纲、核心子问题与关键实体"""

import time
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig

from app.agents.deep_research.agents.base import BaseResearchAgent, emit_stream_event
from app.agents.deep_research.state import ResearchPhase, ResearchState


def build_default_outline(query: str) -> List[Dict[str, Any]]:
    """离线/降级默认 4 章行业研究大纲"""
    return [
        {"id": "s1", "title": "研究背景与统计口径", "description": f"界定「{query}」范围与核心指标"},
        {"id": "s2", "title": "市场规模与核心数据", "description": "梳理历史与最新定量指标"},
        {"id": "s3", "title": "政策环境与竞争格局", "description": "分析代表企业与关键政策影响"},
        {"id": "s4", "title": "证据缺口与趋势研判", "description": "说明信息缺口并总结展望"},
    ]


class ChiefArchitect(BaseResearchAgent):
    """首席架构师 Agent：负责研究规划与大纲拆解"""

    name = "ChiefArchitect"
    role = "首席架构师"

    async def run(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        start = time.perf_counter()
        query = str(state.get("query") or "")
        emit_stream_event(
            {
                "type": "research_step",
                "content": {
                    "step_type": "planning",
                    "title": "📋 规划阶段",
                    "subtitle": f"{self.name} 拆解研究大纲",
                    "status": "running",
                },
            }
        )

        preset_outline = list(state.get("outline") or [])
        questions: List[str] = []
        key_entities: List[str] = []
        mode = "preset"

        if preset_outline:
            outline = preset_outline
            questions = [f"围绕「{s.get('title', '')}」核验关键依据与数据" for s in outline]
        else:
            outline = []
            if self.has_llm():
                parsed = await self.invoke_llm_json(
                    system_prompt=(
                        "你是资深行业研究首席架构师。请将用户研究课题拆解为 3~6 个逻辑递进的章节大纲，"
                        "仅返回 JSON 对象：{\"outline\": [{\"id\": \"s1\", \"title\": \"...\", \"description\": \"...\"}], "
                        "\"research_questions\": [\"...\"], \"key_entities\": [\"...\"]}。"
                    ),
                    user_prompt=f"研究课题：{query}",
                    temperature=0.2,
                )
                if parsed and isinstance(parsed.get("outline"), list) and parsed["outline"]:
                    validated = [
                        {
                            "id": str(sec.get("id") or f"s{i}"),
                            "title": str(sec.get("title") or f"章节 {i}"),
                            "description": str(sec.get("description") or ""),
                        }
                        for i, sec in enumerate(parsed["outline"][:6], start=1)
                        if isinstance(sec, dict)
                    ]
                    if validated:
                        outline = validated
                        questions = [str(q) for q in (parsed.get("research_questions") or []) if q]
                        key_entities = [str(e) for e in (parsed.get("key_entities") or []) if e]
                        mode = "llm"

            if not outline:
                outline = build_default_outline(query)
                questions = [f"围绕「{s.get('title', '')}」核验关键依据与数据" for s in outline]
                mode = "offline"

        emit_stream_event(
            {
                "type": "outline",
                "content": {
                    "outline": outline,
                    "research_questions": questions,
                    "key_entities": key_entities,
                },
            }
        )
        emit_stream_event(
            {
                "type": "research_step",
                "content": {
                    "step_type": "planning",
                    "title": "📋 规划阶段",
                    "subtitle": "大纲已生成",
                    "status": "completed",
                    "stats": {"sections_count": len(outline), "questions_count": len(questions)},
                },
            }
        )

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="plan_outline",
            summary=f"生成 {len(outline)} 个研究章节与 {len(questions)} 个核心子问题",
            duration_ms=duration_ms,
            mode=mode,
        )
        return {
            "phase": ResearchPhase.RESEARCHING.value,
            "outline": outline,
            "research_questions": questions,
            "key_entities": key_entities,
            "logs": self.append_log(state, log_entry),
        }
