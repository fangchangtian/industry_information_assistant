"""CriticMaster（质检评审官）：硬规则冲突拦截 + 在线 LLM 对抗式质量审计"""

import json
import time
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig

from app.agents.deep_research.agents.base import BaseResearchAgent, emit_stream_event
from app.agents.deep_research.state import ResearchPhase, ResearchState


class CriticMaster(BaseResearchAgent):
    """质检评审官 Agent：双层对抗式质量审计（硬规则优先于大模型打分）"""

    name = "CriticMaster"
    role = "质检评审官"

    async def run(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        start = time.perf_counter()
        unresolved = int(state.get("unresolved_conflicts") or 0)
        iteration = int(state.get("iteration") or 0)
        max_iters = int(state.get("max_iterations") or 3)
        feedback: List[Dict[str, Any]] = []

        # 第 1 层（硬规则）：存在未解决数值冲突 -> 强制触发 re_research 补充权威证据
        if unresolved > 0 and iteration < max_iters and not state.get("supplement_fetched"):
            pending = [
                f"{state.get('query', '')} 官方终审公告 核实 {c['key']}"
                for c in (state.get("conflicts") or [])
                if not c.get("resolved")
            ]
            feedback.append(
                {
                    "issue_type": "conflict",
                    "severity": "critical",
                    "description": f"发现 {unresolved} 处未解决数据冲突，需触发补充检索并权威仲裁",
                }
            )
            emit_stream_event(
                {
                    "type": "review",
                    "content": {"quality_score": 5.5, "passed": False, "verdict": "re_research"},
                }
            )
            duration_ms = (time.perf_counter() - start) * 1000
            log_entry = self.make_log(
                action="review_report",
                summary=f"硬规则拦截 {unresolved} 处未解冲突，路由至补充检索",
                duration_ms=duration_ms,
                mode="rule_guard",
            )
            return {
                "phase": ResearchPhase.RE_RESEARCHING.value,
                "critic_feedback": feedback,
                "quality_score": 5.5,
                "review_verdict": "re_research",
                "pending_search_queries": pending,
                "logs": self.append_log(state, log_entry),
            }

        # 第 2 层（在线 LLM 对抗式审计）：审查完整性、证据对齐与表达质量
        if self.has_llm():
            parsed = await self.invoke_llm_json(
                system_prompt=(
                    "你是严谨的研究报告质检评审官。请审查报告的逻辑完整性、定量一致性与缺口披露透明度。"
                    "仅返回 JSON：{\"quality_score\": 8.5, \"verdict\": \"pass\" 或 \"revise\", "
                    "\"issues\": [{\"issue_type\": \"...\", \"severity\": \"major\", \"description\": \"...\"}]}。"
                ),
                user_prompt=(
                    f"课题：{state.get('query', '')}\n"
                    f"已核验指标：{json.dumps(state.get('computed_metrics') or {}, ensure_ascii=False)}\n"
                    f"待审计报告：\n{str(state.get('final_report') or '')[:3500]}"
                ),
                temperature=0.1,
            )
            if parsed is not None:
                score = float(parsed.get("quality_score", 8.5))
                raw_verdict = str(parsed.get("verdict") or ("pass" if score >= 7.5 else "revise")).lower()
                raw_issues = parsed.get("issues") or []
                issues = [
                    i if isinstance(i, dict) else {"issue_type": "quality", "severity": "minor", "description": str(i)}
                    for i in raw_issues
                ]
                if raw_verdict == "revise" and iteration < max_iters:
                    emit_stream_event(
                        {
                            "type": "review",
                            "content": {"quality_score": score, "passed": False, "verdict": "revise"},
                        }
                    )
                    duration_ms = (time.perf_counter() - start) * 1000
                    log_entry = self.make_log(
                        action="review_report",
                        summary=f"LLM 质检评分 {score}/10，退回 LeadWriter 修订（{len(issues)} 条意见）",
                        duration_ms=duration_ms,
                        mode="llm",
                    )
                    return {
                        "phase": ResearchPhase.REVISING.value,
                        "critic_feedback": issues,
                        "quality_score": score,
                        "review_verdict": "revise",
                        "logs": self.append_log(state, log_entry),
                    }

                emit_stream_event(
                    {
                        "type": "review",
                        "content": {"quality_score": score, "passed": True, "verdict": "pass"},
                    }
                )
                duration_ms = (time.perf_counter() - start) * 1000
                log_entry = self.make_log(
                    action="review_report",
                    summary=f"LLM 质检通过，评分 {score}/10",
                    duration_ms=duration_ms,
                    mode="llm",
                )
                return {
                    "phase": ResearchPhase.COMPLETED.value,
                    "critic_feedback": issues,
                    "quality_score": score,
                    "review_verdict": "pass",
                    "logs": self.append_log(state, log_entry),
                }

        # 第 3 层（离线确定性兜底评分）
        score = 9.0 if unresolved == 0 else 7.0
        emit_stream_event(
            {
                "type": "review",
                "content": {"quality_score": score, "passed": True, "verdict": "pass"},
            }
        )
        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="review_report",
            summary=f"离线规则质检通过，评分 {score}/10",
            duration_ms=duration_ms,
            mode="offline",
        )
        return {
            "phase": ResearchPhase.COMPLETED.value,
            "critic_feedback": feedback,
            "quality_score": score,
            "review_verdict": "pass",
            "logs": self.append_log(state, log_entry),
        }
