"""
统一 Agent 工具抽象基类与注册中心 (ToolRegistry)

设计目标：
1. 标准化所有工具的入参 Schema、执行上下文 (`ToolContext`) 与输出信封 (`ToolResult`)；
2. 原生导出 OpenAI Function Calling 格式，为第 6 关 ReAct 对话与第 7 关 LangGraph 多智能体复用；
3. 在注册中心统一完成耗时统计 (`latency_ms`)、未知工具保护与异常隔离，杜绝单工具故障掀翻主流程。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import time
from typing import Any, Dict, List, Optional
import uuid

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

logger = logging.getLogger("app.agents.tools")

#“宏观工作流用 LangGraph 管状态与跳转，微观工具箱与 LLM 调用用纯 Python + 原生 OpenAI 协议自建底座”

#只在服务端内存内部流转，不需要转成 JSON 发给前端或大模型
@dataclass
class ToolContext:
    """单次工具调用的运行时上下文（由路由层或 Agent 控制器注入）"""

    user_id: Optional[uuid.UUID] = None
    db: Optional[Session] = None
    kb_ids: Optional[List[str]] = None
    session_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict) #可能放任意运行时对象，不可序列化

#Pydantic 默认会尝试为所有字段构建校验器和 JSON Schema
#需要转成 JSON 发给前端或大模型
class ToolResult(BaseModel):
    """统一工具执行输出信封"""

    tool_name: str
    success: bool
    data: Any = None
    summary: str = ""
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
    latency_ms: float = 0.0
    cached: bool = False

#禁止直接实例化基类本身
#强制所有子类必须实现指定方法
class BaseTool(ABC):
    """Agent 工具抽象基类"""

    name: str = ""
    description: str = ""
    parameters_schema: Dict[str, Any] = {"type": "object", "properties": {}}

    @abstractmethod
    async def execute(self, params: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        """执行工具核心逻辑"""

    def to_openai_tool(self) -> Dict[str, Any]:
        """导出为标准 OpenAI Function Calling 工具描述"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """统一工具注册与调度中心"""

    def __init__(self) -> None:
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if not tool.name:
            raise ValueError("工具 name 不能为空")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters_schema,
            }
            for tool in self._tools.values()
        ]

    def get_openai_tools(self, names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if names is None:
            return [tool.to_openai_tool() for tool in self._tools.values()]
        return [self._tools[n].to_openai_tool() for n in names if n in self._tools]

    #所有工具执行的统一安全调度入口（相当于工具层的“网关/中间件”）。
    #拿到大模型输出的工具名和参数后，不会直接调用具体工具的 tool.execute()，而是统一调 await registry.invoke(name, params, ctx)
    async def invoke(
        self,#self 指的就是当前调用 invoke 方法的那个 ToolRegistry（工具注册中心）实例对象本身。
        name: str,
        params: Optional[Dict[str, Any]],
        ctx: ToolContext,
    ) -> ToolResult:
        """安全调度工具：统一计时、异常隔离并返回结构化 ToolResult"""
        start = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"未注册的工具: {name}",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        try:
            result = await tool.execute(params or {}, ctx)
            result.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return result
        except Exception as exc:
            logger.exception("工具 [%s] 执行异常: %s", name, exc)
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"工具执行异常: {exc}",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )
