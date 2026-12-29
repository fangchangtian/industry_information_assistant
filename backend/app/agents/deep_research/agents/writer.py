"""LeadWriter（首席撰稿人）：基于核验指标、证据缺口与评审意见撰写/修订研报"""

import json
import time
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig

from app.agents.deep_research.agents.architect import build_default_outline
from app.agents.deep_research.agents.base import BaseResearchAgent, emit_stream_event
from app.agents.deep_research.state import ResearchPhase, ResearchState


class LeadWriter(BaseResearchAgent):
    """首席撰稿人 Agent：负责初稿撰稿 (`run`) 与评审驱动修订 (`revise`)"""

    name = "LeadWriter"
    role = "首席撰稿人"

    @staticmethod
    def _build_audit_appendix(state: ResearchState) -> str:
        dedup_groups = state.get("dedup_groups") or []
        conflicts = state.get("conflicts") or []
        gaps = state.get("evidence_gaps") or []
        excluded_ids = state.get("excluded_ids") or []

        lines = ["## 证据治理与审计摘要\n"]
        if dedup_groups:
            lines.append(f"- 同源转载去重：{dedup_groups}")
        if conflicts:
            for cf in conflicts:
                status_txt = (
                    f"已由 {cf['resolution_source']} 裁定为 {cf['resolved_value']}"
                    if cf.get("resolved")
                    else "尚未解决，待补充权威证据"
                )
                lines.append(f"- 冲突 [{cf['key']}] ({cf['source_ids']}): {status_txt}")
        if gaps:
            lines.append(f"- 不可得缺口：{', '.join(g['topic'] for g in gaps)}")
        if excluded_ids:
            lines.append(f"- 已按知识库白名单排除越权来源：{len(excluded_ids)} 条")
        return "\n".join(lines) if len(lines) > 1 else ""

    @staticmethod
    def _compose_deterministic_sections(
        outline: List[Dict[str, Any]],
        state: ResearchState,
    ) -> Dict[str, str]:
        metrics = state.get("computed_metrics") or {}
        gaps = state.get("evidence_gaps") or []
        unique_ev = state.get("unique_evidence") or []
        failed_sections = state.get("failed_sections") or []

        draft_sections: Dict[str, str] = {}
        for sec in outline:
            sid = str(sec.get("id") or "")
            title = str(sec.get("title") or sid)
            if sid in failed_sections:
                content = f"本章节（{title}）因外部检索超时/故障暂未采集到完整数据，已隔离失败避免影响其余章节。"
            elif "公共" in title and "私人" not in title and "2024" in title and metrics.get("public_2024") is not None:
                content = f"经同源转载去重核验，2024 年末公共充电桩基数为 **{metrics['public_2024']} 台**。"
            elif "公共" in title and "2025" in title and metrics.get("public_2025") is not None:
                resolved_note = (
                    f"（冲突已由权威来源 {', '.join(state.get('resolution_sources') or [])} 裁定确认）"
                    if state.get("resolution_sources")
                    else ""
                )
                content = (
                    f"2025 年末公共充电桩规模为 **{metrics['public_2025']} 台**，"
                    f"较 2024 年增长 **{metrics.get('public_growth_percent')}%**{resolved_note}。"
                )
            elif "私人" in title and "合计" not in title and metrics.get("private_2024") is not None:
                content = (
                    f"私人充电桩由 2024 年末 **{metrics['private_2024']} 台** 增至 "
                    f"2025 年末 **{metrics['private_2025']} 台**，"
                    f"同比增长 **{metrics.get('private_growth_percent')}%**。"
                )
            elif "合计" in title and metrics.get("total_2024") is not None:
                content = (
                    f"公共桩与私人桩合计由 2024 年末 **{metrics['total_2024']} 台** 增至 "
                    f"2025 年末 **{metrics['total_2025']} 台**，"
                    f"同比合计增长 **{metrics.get('total_growth_percent_rounded')}%**。"
                )
            elif "缺口" in title or "分区" in title:
                if gaps:
                    gap_desc = "；".join(f"**{g['topic']}**不可得（{g['detail']}）" for g in gaps)
                    content = f"当前证据存在明确缺口：{gap_desc}。"
                else:
                    content = "当前未发现显式数据缺口。"
            else:
                snippets = [
                    f"- [{e.get('id')}] {str(e.get('text') or e.get('content') or '')[:180]}"
                    for e in unique_ev[:4]
                ]
                content = "\n".join(snippets) if snippets else "暂无直接命中的独立证据。"

            draft_sections[sid] = content
        return draft_sections

    async def run(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        start = time.perf_counter()
        query = str(state.get("query") or "深度研究报告")
        outline = list(state.get("outline") or []) or build_default_outline(query)
        draft_sections = self._compose_deterministic_sections(outline, state)

        for sec in outline:
            sid = str(sec.get("id") or "")
            title = str(sec.get("title") or sid)
            emit_stream_event(
                {
                    "type": "section_content",
                    "content": {
                        "section_id": sid,
                        "section_title": title,
                        "content": draft_sections[sid],
                    },
                }
            )

        report_parts: List[str] = [f"# {query}\n"]
        for sec in outline:
            sid = str(sec.get("id") or "")
            title = str(sec.get("title") or sid)
            report_parts.append(f"## {title}\n\n{draft_sections[sid]}\n")

        appendix = self._build_audit_appendix(state)
        if appendix:
            report_parts.append(appendix + "\n")
        deterministic_report = "\n".join(report_parts).strip()

        final_report = deterministic_report
        mode = "deterministic"

        # 在线模式：由 LLM 基于核验指标与证据生成高质量深度研报正文，保留审计附录
        if self.has_llm():
            ev_text = "\n".join(
                f"- [{e.get('id')}] {str(e.get('text') or e.get('content') or '')[:220]}"
                for e in (state.get("unique_evidence") or [])[:12]
            )
            llm_report = await self.invoke_llm_text(
                system_prompt=(
                    "你是资深行业研究首席撰稿人。请严格基于给定大纲、已核验数值、证据清单和缺口信息撰写 Markdown 报告。"
                    "严禁引用被排除来源或编造数字；若存在信息缺口（如分区明细不可得），必须明确声明。"
                ),
                user_prompt=(
                    f"课题：{query}\n"
                    f"大纲：{json.dumps(outline, ensure_ascii=False)}\n"
                    f"核验指标：{json.dumps(state.get('computed_metrics') or {}, ensure_ascii=False)}\n"
                    f"信息缺口：{json.dumps(state.get('evidence_gaps') or [], ensure_ascii=False)}\n"
                    f"失败章节：{state.get('failed_sections') or []}\n"
                    f"独立证据：\n{ev_text}"
                ),
                temperature=0.3,
            )
            if llm_report:
                final_report = f"{llm_report}\n\n{appendix}".strip() if appendix else llm_report
                mode = "llm"

        emit_stream_event(
            {
                "type": "report_draft",
                "content": {
                    "content": final_report,
                    "word_count": len(final_report),
                    "references_count": len(state.get("references") or []),
                },
            }
        )

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="write_report",
            summary=f"完成 {len(outline)} 个章节撰稿，报告总字数 {len(final_report)}",
            duration_ms=duration_ms,
            mode=mode,
        )
        return {
            "phase": ResearchPhase.REVIEWING.value,
            "draft_sections": draft_sections,
            "final_report": final_report,
            "logs": self.append_log(state, log_entry),
        }

    async def revise(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        """根据 CriticMaster 评审反馈定向修订报告"""
        start = time.perf_counter()
        current_report = str(state.get("final_report") or "")
        feedback = list(state.get("critic_feedback") or [])
        revised_report = current_report
        mode = "deterministic"

        if self.has_llm():
            llm_revised = await self.invoke_llm_text(
                system_prompt=(
                    "你是资深行业研究首席撰稿人。请严格按照质检评审官的修改意见修订现有 Markdown 报告，"
                    "保留全部经核验的准确数值与证据缺口说明，直接输出修订后的完整报告。"
                ),
                user_prompt=(
                    f"评审意见：{json.dumps(feedback, ensure_ascii=False)}\n"
                    f"原报告：\n{current_report}"
                ),
                temperature=0.2,
            )
            if llm_revised:
                revised_report = llm_revised
                mode = "llm"
        elif feedback:
            notes = "\n".join(f"- {fb.get('description', fb)}" for fb in feedback)
            revised_report = f"{current_report}\n\n### 质检修订补充说明\n{notes}"

        emit_stream_event(
            {
                "type": "revision_complete",
                "content": {"changes_count": max(1, len(feedback))},
            }
        )
        emit_stream_event(
            {
                "type": "report_draft",
                "content": {
                    "content": revised_report,
                    "word_count": len(revised_report),
                    "references_count": len(state.get("references") or []),
                },
            }
        )

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry = self.make_log(
            action="revise_report",
            summary=f"根据 {len(feedback)} 条评审意见完成修订，新字数 {len(revised_report)}",
            duration_ms=duration_ms,
            mode=mode,
        )
        return {
            "phase": ResearchPhase.REVIEWING.value,
            "iteration": int(state.get("iteration") or 0) + 1,
            "final_report": revised_report,
            "logs": self.append_log(state, log_entry),
        }
