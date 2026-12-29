"""深度研究 5 大具象 Agent 统一出口"""

from app.agents.deep_research.agents.analyst import DataAnalyst
from app.agents.deep_research.agents.architect import ChiefArchitect, build_default_outline
from app.agents.deep_research.agents.base import BaseResearchAgent, emit_stream_event, extract_json_dict
from app.agents.deep_research.agents.critic import CriticMaster
from app.agents.deep_research.agents.scout import DeepScout
from app.agents.deep_research.agents.writer import LeadWriter

__all__ = [
    "BaseResearchAgent",
    "ChiefArchitect",
    "DeepScout",
    "DataAnalyst",
    "LeadWriter",
    "CriticMaster",
    "build_default_outline",
    "emit_stream_event",
    "extract_json_dict",
]
