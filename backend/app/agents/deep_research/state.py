"""LangGraph 多智能体深度研究全局状态定义 (ResearchState)"""

from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict


class ResearchPhase(str, Enum):
    """研究阶段状态机"""

    INIT = "init"
    PLANNING = "planning"
    RESEARCHING = "researching"
    ANALYZING = "analyzing"
    WRITING = "writing"
    REVIEWING = "reviewing"
    RE_RESEARCHING = "re_researching"
    REVISING = "revising"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class ResearchState(TypedDict, total=False):
    """LangGraph 全局共享状态（全部字段 JSON 可序列化，支持检查点断点续传）"""

    # 基础与配置
    query: str
    session_id: str
    user_id: Optional[str]
    phase: str
    iteration: int
    max_iterations: int
    search_web: bool
    search_local: bool
    kb_ids: Optional[List[str]]
    allowed_kb: Optional[str]
    cancelled: bool

    # 规划输出 (ChiefArchitect)
    outline: List[Dict[str, Any]]
    research_questions: List[str]
    key_entities: List[str]

    # 证据采集与完整性治理 (DeepScout + EvidenceEngine)
    raw_evidence: List[Dict[str, Any]]
    filtered_evidence: List[Dict[str, Any]]
    excluded_ids: List[str]
    dedup_groups: List[List[str]]
    unique_evidence: List[Dict[str, Any]]
    facts: List[Dict[str, Any]]
    numeric_claims: List[Dict[str, Any]]
    conflicts: List[Dict[str, Any]]
    unresolved_conflicts: int
    resolution_sources: List[str]
    evidence_gaps: List[Dict[str, Any]]
    supplement_fetched: bool
    pending_search_queries: List[str]

    # 容错调度统计
    failed_sections: List[str]
    successful_sections: int
    total_attempts: int
    section_errors: Dict[str, str]

    # 定量分析与可视化 (DataAnalyst)
    computed_metrics: Dict[str, Any]
    canonical_claims: Dict[str, Dict[str, Any]]
    data_points: List[Dict[str, Any]]
    charts: List[Dict[str, Any]]
    knowledge_graph: Dict[str, Any]
    insights: List[str]

    # 写作输出 (LeadWriter)
    draft_sections: Dict[str, str]
    final_report: str
    references: List[Dict[str, Any]]

    # 审核反馈 (CriticMaster)
    critic_feedback: List[Dict[str, Any]]
    quality_score: float
    review_verdict: str

    # 执行日志
    logs: List[Dict[str, Any]]
    errors: List[str]


def create_initial_state(
    query: str,
    session_id: str,
    user_id: Optional[str] = None,
    search_web: bool = True,
    search_local: bool = False,
    kb_ids: Optional[List[str]] = None,
    allowed_kb: Optional[str] = None,
    max_iterations: int = 3,
    preset_outline: Optional[List[Dict[str, Any]]] = None,
) -> ResearchState:
    """构建初始化 ResearchState"""
    return ResearchState(
        query=query,
        session_id=session_id,
        user_id=user_id,
        phase=ResearchPhase.INIT.value,
        iteration=0,
        max_iterations=max_iterations,
        search_web=search_web,
        search_local=search_local,
        kb_ids=kb_ids,
        allowed_kb=allowed_kb,
        cancelled=False,
        outline=list(preset_outline) if preset_outline else [],
        research_questions=[],
        key_entities=[],
        raw_evidence=[],
        filtered_evidence=[],
        excluded_ids=[],
        dedup_groups=[],
        unique_evidence=[],
        facts=[],
        numeric_claims=[],
        conflicts=[],
        unresolved_conflicts=0,
        resolution_sources=[],
        evidence_gaps=[],
        supplement_fetched=False,
        pending_search_queries=[],
        failed_sections=[],
        successful_sections=0,
        total_attempts=0,
        section_errors={},
        computed_metrics={},
        canonical_claims={},
        data_points=[],
        charts=[],
        knowledge_graph={"nodes": [], "edges": []},
        insights=[],
        draft_sections={},
        final_report="",
        references=[],
        critic_feedback=[],
        quality_score=0.0,
        review_verdict="",
        logs=[],
        errors=[],
    )
