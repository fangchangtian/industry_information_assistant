"""DataAnalyst（数据分析师）：冲突仲裁、零 exec() 确定性定量计算、安全 ECharts/KG 与商业洞察"""

import json
import time
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig

from app.agents.deep_research.agents.base import BaseResearchAgent, emit_stream_event
from app.agents.deep_research.evidence_engine import compile_evidence_snapshot
from app.agents.deep_research.state import ResearchPhase, ResearchState


class DataAnalyst(BaseResearchAgent):
    """数据分析师 Agent：安全替代原项目高危 exec() CodeWizard"""

    name = "DataAnalyst"
    role = "数据分析师"

    async def run(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        start = time.perf_counter()
        emit_stream_event(
            {
                "type": "research_step",
                "content": {
                    "step_type": "analyzing",
                    "title": "📊 分析阶段",
                    "subtitle": f"{self.name} 核验指标与构建图表",
                    "status": "running",
                },
            }
        )

        # 确定性计算引擎：权威仲裁 + 精确算术 + 安全 ECharts/知识图谱（绝不篡改数值）
        snapshot = compile_evidence_snapshot(
            query=state.get("query", ""),
            raw_evidence=list(state.get("raw_evidence") or []),
            allowed_kb=state.get("allowed_kb"),
            kb_ids=state.get("kb_ids"),
        )

        insights: List[str] = list(snapshot["insights"])
        mode = "deterministic"

        # 在线模式：基于核验后的证据额外提炼商业洞察（仅追加文字洞察，不动确定性数值）
        if self.has_llm() and snapshot["unique_evidence"]:
            evidence_preview = "\n".join(
                f"- [{e.get('id')}] {str(e.get('text') or e.get('content') or '')[:200]}"
                for e in snapshot["unique_evidence"][:8]
            )
            parsed = await self.invoke_llm_json(
                system_prompt=(
                    "你是资深行业数据分析师。请严格基于给定核验指标与独立证据提炼 2~4 条简洁商业洞察。"
                    "禁止编造未出现的数据。仅返回 JSON：{\"insights\": [\"...\"]}。"
                ),
                user_prompt=(
                    f"课题：{state.get('query', '')}\n"
                    f"已核验指标：{json.dumps(snapshot['computed_metrics'], ensure_ascii=False)}\n"
                    f"证据摘要：\n{evidence_preview}"
                ),
                temperature=0.2,
            )
            if parsed and isinstance(parsed.get("insights"), list):
                llm_insights = [str(i).strip() for i in parsed["insights"] if str(i).strip()]
                if llm_insights:
                    insights.extend(llm_insights[:4])
                    mode = "hybrid_llm"

        snapshot["insights"] = insights

        emit_stream_event(
            {
                "type": "knowledge_graph",
                "content": {
                    "graph": snapshot["knowledge_graph"],
                    "stats": {"entities_count": len(snapshot["knowledge_graph"]["nodes"])},
                },
            }
        )
        emit_stream_event({"type": "charts", "content": {"charts": snapshot["charts"]}})
        emit_stream_event(
            {
                "type": "research_step",
                "content": {
                    "step_type": "analyzing",
                    "title": "📊 分析阶段",
                    "subtitle": "分析与图表已完成",
                    "status": "completed",
                    "stats": {
                        "charts_count": len(snapshot["charts"]),
                        "entities_count": len(snapshot["knowledge_graph"]["nodes"]),
                    },
                },
            }
        )

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="analyze_and_visualize",
            summary=(
                f"生成 {len(snapshot['charts'])} 张安全 ECharts 图表、"
                f"{len(snapshot['knowledge_graph']['nodes'])} 个图谱节点与 {len(insights)} 条洞察"
            ),
            duration_ms=duration_ms,
            mode=mode,
        )
        return {
            "phase": ResearchPhase.WRITING.value,
            "logs": self.append_log(state, log_entry),
            **snapshot,
        }
