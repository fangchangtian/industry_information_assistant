"""Prompt 模板统一导出出口"""

from app.agents.prompts.react_prompts import (
    build_react_system_prompt,
    build_synthesis_system_prompt,
)

__all__ = [
    "build_react_system_prompt",
    "build_synthesis_system_prompt",
]
