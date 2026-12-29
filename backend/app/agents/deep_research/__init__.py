"""LangGraph 多智能体深度研究模块统一出口"""

from app.agents.deep_research.agents import (
    BaseResearchAgent,
    ChiefArchitect,
    CriticMaster,
    DataAnalyst,
    DeepScout,
    LeadWriter,
)
from app.agents.deep_research.evidence_engine import (
    arbitrate_conflicts,
    build_references,
    build_safe_charts_and_kg,
    compile_evidence_snapshot,
    compute_verified_metrics,
    deduplicate_same_origin,
    detect_conflicts,
    detect_evidence_gaps,
    extract_numeric_claims,
    filter_evidence_by_kb,
)
from app.agents.deep_research.graph import DeepResearchGraph
from app.agents.deep_research.scheduler import (
    SectionExecutionReport,
    execute_sections_with_resilience,
)
from app.agents.deep_research.state import (
    ResearchPhase,
    ResearchState,
    create_initial_state,
)

__all__ = [
    "DeepResearchGraph",
    "BaseResearchAgent",
    "ChiefArchitect",
    "DeepScout",
    "DataAnalyst",
    "LeadWriter",
    "CriticMaster",
    "ResearchPhase",
    "ResearchState",
    "create_initial_state",
    "SectionExecutionReport",
    "execute_sections_with_resilience",
    "filter_evidence_by_kb",
    "deduplicate_same_origin",
    "extract_numeric_claims",
    "detect_conflicts",
    "arbitrate_conflicts",
    "compute_verified_metrics",
    "detect_evidence_gaps",
    "build_safe_charts_and_kg",
    "build_references",
    "compile_evidence_snapshot",
]
