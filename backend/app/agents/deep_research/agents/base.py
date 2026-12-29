"""
多智能体深度研究 Agent 抽象基类 (BaseResearchAgent)

统一封装：
1. LangGraph `get_stream_writer()` 安全 SSE 推送 (`emit_stream_event`)；
2. 懒加载 `openai.AsyncOpenAI` 客户端（无可用 API Key 时自动返回 None 触发平滑降级）；
3. 健壮 JSON 解析 (`extract_json_dict`) 与 LLM 文本/JSON 统一调用异常隔离；
4. 标准化执行轨迹日志 (`make_log`)。
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from openai import AsyncOpenAI

from app.agents.deep_research.state import ResearchState
from app.core.config import Settings, get_settings

logger = logging.getLogger("app.agents.deep_research.agents")


def emit_stream_event(event: Dict[str, Any]) -> None:
    """安全调用 LangGraph 原生 stream writer（非流式 run_sync 下静默跳过）"""
    try:
        writer = get_stream_writer()
        writer(event)
    except RuntimeError:
        pass


def _is_usable_api_key(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.startswith("your-")


def extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """健壮解析 LLM 返回的 JSON 对象（兼容纯 JSON 与 Markdown 代码块）"""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    block = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", raw)
    if block:
        try:
            parsed = json.loads(block.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    obj = re.search(r"\{[\s\S]*\}", raw)
    if obj:
        try:
            parsed = json.loads(obj.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class BaseResearchAgent(ABC):
    """深度研究具象 Agent 统一抽象基类"""

    name: str = "BaseAgent"
    role: str = "基础智能体"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        async_llm_client: Optional[Any] = None,
        model: Optional[str] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._async_llm_client = async_llm_client
        self.model = model or self.settings.default_llm_model

    def has_llm(self) -> bool:
        """判断是否具备可用的在线大模型客户端"""
        return self._async_llm_client is not None or _is_usable_api_key(self.settings.dashscope_api_key)

    def get_llm_client(self) -> Optional[Any]:
        if self._async_llm_client is not None:
            return self._async_llm_client
        if not _is_usable_api_key(self.settings.dashscope_api_key):
            return None
        self._async_llm_client = AsyncOpenAI(
            api_key=self.settings.dashscope_api_key,
            base_url=self.settings.dashscope_base_url,
            timeout=45.0,
        )
        return self._async_llm_client

    async def invoke_llm_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> Optional[str]:
        """调用在线 LLM 获取文本（异常时记录日志并返回 None 触发降级）"""
        client = self.get_llm_client()
        if client is None:
            return None
        try:
            resp = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            content = resp.choices[0].message.content if resp.choices else ""
            return (content or "").strip() or None
        except Exception as exc:
            logger.warning("[%s] LLM 文本调用失败，已平滑降级离线逻辑: %s", self.name, exc)
            return None

    async def invoke_llm_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> Optional[Dict[str, Any]]:
        """调用在线 LLM 并解析 JSON 对象"""
        text = await self.invoke_llm_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        if not text:
            return None
        parsed = extract_json_dict(text)
        if parsed is None:
            logger.warning("[%s] LLM 返回无法解析为 JSON，已降级离线逻辑", self.name)
        return parsed

    def make_log(
        self,
        action: str,
        summary: str,
        duration_ms: float,
        mode: str = "offline",
    ) -> Dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": self.name,
            "role": self.role,
            "action": action,
            "summary": summary,
            "mode": mode,
            "duration_ms": round(duration_ms, 2),
        }

    def append_log(self, state: ResearchState, log_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        logs = list(state.get("logs") or [])
        logs.append(log_entry)
        return logs

    @abstractmethod
    async def run(self, state: ResearchState, config: RunnableConfig) -> Dict[str, Any]:
        """执行当前 Agent 的核心职责并返回 ResearchState 增量字典"""
