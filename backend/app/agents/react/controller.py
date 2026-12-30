"""
ReAct 智能对话控制器与异步 SSE 流式网关 (Native Function Calling + Offline Fallback)

核心工程亮点：
1. **流式零长连接**：绝不长期占用 FastAPI `Depends(get_db)`；每次工具调用（含 `asyncio.gather` 并行调用）
   及可选落库均从 `session_factory()` 获取独立短生命周期 `Session`，彻底消灭连接池耗尽与并发冲突；
2. **原生异步 Function Calling ReAct 循环**：使用 `openai.AsyncOpenAI`，支持多轮并行工具调用与观察回填，
   达到 `max_steps` 时自动触发 `stream=True` 综合总结；
3. **无 Key 离线高可用降级**：未配置 `DASHSCOPE_API_KEY` 时启用确定性启发式 ReAct 多工具编排，
   真实检索知识库 / Text2SQL / 股票快照 / 联网搜索与附件并拼装带 `##编号$$` 引用的流式回答；
4. **100% 兼容前端 SSE 协议**：单行 JSON 帧 (`event: message` + `thinking: true/false` + `documents`)
   与结尾 `event: end` + `data: [DONE]`。
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple
import uuid

from openai import AsyncOpenAI
from sqlalchemy.orm import Session, sessionmaker

from app.agents.prompts import build_react_system_prompt, build_synthesis_system_prompt
from app.agents.react.context import AssembledChatContext
from app.agents.tools import (
    ToolContext,
    ToolRegistry,
    ToolResult,
    build_default_tool_registry,
    find_companies_in_query,
)
from app.core.config import Settings, get_settings
from app.infra.database import get_session_factory
from app.infra.redis_client import RedisCache, get_redis_cache
from app.schemas.chat import ChatReferenceDocument, ChatRequest
from app.schemas.session import MessageCreate
from app.services.session_service import append_session_message

logger = logging.getLogger("app.agents.react.controller")

MAX_TOOL_OBSERVATION_CHARS = 3000

_STATS_INTENT_KEYWORDS = (
    "市场规模", "规模", "增长", "增速", "趋势", "同比", "营收", "利润", "市值",
    "毛利率", "市占率", "份额", "排名", "行业", "统计", "政策", "法规", "条例",
    "销量", "渗透率", "充电桩", "智慧交通", "新能源", "动力电池", "对比", "多少",
)
_STOCK_INTENT_KEYWORDS = ("股价", "股票", "行情", "涨跌", "开盘", "收盘", "财报", "市值")


def format_sse(event: str, data: Any) -> str:
    """编码标准单行 SSE 事件帧"""
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _is_usable_api_key(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.startswith("your-")


def _normalize_ref_source(raw_source: str) -> str:
    if raw_source in ("knowledge_base", "knowledge"):
        return "knowledge"
    if raw_source in ("web", "bocha", "serper"):
        return "web"
    if raw_source == "database":
        return "database"
    if raw_source in ("stock", "juhe_api", "local_company_data"):
        return "stock"
    return raw_source or "web"


def _chunk_text_for_stream(text: str, chunk_size: int = 36) -> List[str]:
    """将完整文本切分为平滑的流式片段（保留换行与原有字符）"""
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _truncate_observation(obs_text: str, max_chars: int = MAX_TOOL_OBSERVATION_CHARS) -> str:
    if len(obs_text) <= max_chars:
        return obs_text
    return obs_text[:max_chars] + f"\n...(已截断，原长 {len(obs_text)} 字符)"


def _format_tool_observation_for_llm(result: ToolResult) -> str:
    """将 ToolResult 压缩为适合回填给 LLM `role=tool` 的 JSON 字符串"""
    if not result.success:
        return json.dumps({"success": False, "error": result.error or "工具执行失败"}, ensure_ascii=False)

    payload: Dict[str, Any] = {
        "success": True,
        "summary": result.summary,
    }
    if result.sources:
        payload["sources"] = [
            {
                "title": s.get("title", ""),
                "url": s.get("url", ""),
                "snippet": str(s.get("snippet") or s.get("content") or "")[:360],
                "source": s.get("source", ""),
            }
            for s in result.sources[:6]
        ]
    # 针对 Text2SQL 与股票，附带结构化核心数据行
    if result.tool_name == "text2sql_query" and isinstance(result.data, dict):
        payload["sql"] = result.data.get("sql", "")
        payload["columns"] = result.data.get("columns", [])
        payload["rows"] = (result.data.get("data") or [])[:15]
    elif result.tool_name == "stock_query" and isinstance(result.data, dict):
        payload["data"] = result.data.get("data")
        payload["source"] = result.data.get("source")
    elif result.tool_name == "knowledge_search" and isinstance(result.data, dict):
        hits = result.data.get("results") or []
        payload["chunks"] = [
            {
                "filename": h.get("filename"),
                "kb_id": h.get("knowledge_base_id"),
                "content": str(h.get("content") or "")[:400],
                "score": h.get("score"),
            }
            for h in hits[:5]
        ]
    return _truncate_observation(json.dumps(payload, ensure_ascii=False))


class ReActChatController:
    """支持原生 Function Calling 与离线启发式降级的 ReAct 流式对话控制器"""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        settings: Optional[Settings] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        redis_cache: Optional[RedisCache] = None,
        async_llm_client: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tool_registry = tool_registry or build_default_tool_registry()
        self._session_factory = session_factory
        self.redis_cache = redis_cache or get_redis_cache()
        self._async_llm_client = async_llm_client

    def _get_session_factory(self) -> sessionmaker[Session]:
        return self._session_factory or get_session_factory()

    def _get_async_llm_client(self) -> Optional[Any]:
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

    def _resolve_enabled_tools(self, request: ChatRequest) -> List[str]:
        enabled: List[str] = []
        if request.enable_react:
            enabled.extend(["text2sql_query", "stock_query"])
        if request.search_knowledge:
            enabled.append("knowledge_search")
        if request.search_web:
            enabled.append("web_search")
        return [name for name in enabled if self.tool_registry.get(name) is not None]

    async def _invoke_tool_isolated(
        self,
        tool_name: str,
        params: Dict[str, Any],
        user_id: uuid.UUID,
        kb_ids: Optional[List[str]],
        session_id: Optional[str],
    ) -> ToolResult:
        """为每次工具调用分配独立短生命周期 SQLAlchemy Session（支持并行安全执行）"""
        factory = self._get_session_factory()
        with factory() as tool_db:
            ctx = ToolContext(
                user_id=user_id,
                db=tool_db,
                kb_ids=kb_ids,
                session_id=session_id,
            )
            return await self.tool_registry.invoke(tool_name, params, ctx)

    @staticmethod
    def _collect_references(
        result: ToolResult,
        collected: List[ChatReferenceDocument],
        seen_keys: Set[str],
    ) -> None:
        if not result.success or not result.sources:
            return
        for src in result.sources:
            link = str(src.get("url") or "")
            title = str(src.get("title") or result.tool_name)
            content = str(src.get("content") or src.get("snippet") or "").strip()
            dedup_key = f"{link}|{title}|{content[:80]}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            collected.append(
                ChatReferenceDocument(
                    id=len(collected) + 1,
                    title=title,
                    link=link,
                    content=content or title,
                    source=_normalize_ref_source(str(src.get("source") or result.tool_name)),
                )
            )

    def _plan_offline_tools(self, request: ChatRequest, enabled_tools: List[str]) -> List[Tuple[str, Dict[str, Any]]]:
        """无 Key 离线模式的确定性 ReAct 工具规划器"""
        q = request.question.strip()
        planned: List[Tuple[str, Dict[str, Any]]] = []

        if "knowledge_search" in enabled_tools:
            params: Dict[str, Any] = {"query": q, "top_k": 5, "mode": "hybrid"}
            if request.kb_ids is not None:
                params["kb_ids"] = request.kb_ids
            planned.append(("knowledge_search", params))

        if "text2sql_query" in enabled_tools and any(kw in q for kw in _STATS_INTENT_KEYWORDS):
            intent = "trend" if "趋势" in q else ("comparison" if any(k in q for k in ("对比", "排名")) else "stats")
            planned.append(("text2sql_query", {"question": q, "intent": intent}))

        if "stock_query" in enabled_tools:
            companies = find_companies_in_query(q)
            if companies:
                planned.append(("stock_query", {"query": companies[0][0]}))
            elif any(kw in q for kw in _STOCK_INTENT_KEYWORDS):
                planned.append(("stock_query", {"query": q}))

        if "web_search" in enabled_tools and (
            _is_usable_api_key(self.settings.bocha_api_key)
            or _is_usable_api_key(self.settings.serper_api_key)
        ):
            planned.append(("web_search", {"query": q, "count": 5}))

        return planned

    def _build_offline_answer(
        self,
        question: str,
        assembled_ctx: AssembledChatContext,
        results: List[ToolResult],
        collected_refs: List[ChatReferenceDocument],
    ) -> str:
        """严格基于真实工具观察、附件正文与长期记忆生成结构化离线回复"""
        sections: List[str] = [f"关于「{question}」，基于当前已检索到的多源信息整理如下：\n"]

        if assembled_ctx.memory_context:
            sections.append(f"### 历史记忆关联\n{assembled_ctx.memory_context.strip()}\n")

        if assembled_ctx.attachment_filenames:
            att_preview = assembled_ctx.attachment_context.replace("=== 用户上传的附件内容 ===", "").replace(
                "=== 附件内容结束 ===", ""
            ).strip()
            sections.append(
                f"### 已结合上传附件（{', '.join(assembled_ctx.attachment_filenames)}）\n"
                f"{att_preview[:1500]}\n"
            )

        for res in results:
            if not res.success:
                continue
            if res.tool_name == "text2sql_query" and isinstance(res.data, dict) and res.data.get("data"):
                rows = res.data["data"][:8]
                lines = [f"### 行业数据库查询结果（共 {res.data.get('row_count', len(rows))} 条）"]
                for row in rows:
                    kv = " | ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
                    lines.append(f"- {kv}")
                ref_idx = next((r.id for r in collected_refs if r.source == "database"), None)
                if ref_idx:
                    lines.append(f"来源：##{ref_idx}$$")
                sections.append("\n".join(lines) + "\n")

            elif res.tool_name == "knowledge_search" and res.sources:
                lines = ["### 私有知识库检索命中"]
                for src in res.sources[:3]:
                    snippet = str(src.get("content") or src.get("snippet") or "")[:240]
                    ref_idx = next(
                        (r.id for r in collected_refs if r.link == src.get("url") and r.title == src.get("title")),
                        None,
                    )
                    marker = f" ##{ref_idx}$$" if ref_idx else ""
                    lines.append(f"- **{src.get('title', '知识文档')}**：{snippet}{marker}")
                sections.append("\n".join(lines) + "\n")

            elif res.tool_name == "stock_query" and isinstance(res.data, dict):
                ref_idx = next((r.id for r in collected_refs if r.source == "stock"), None)
                marker = f" ##{ref_idx}$$" if ref_idx else ""
                sections.append(f"### 上市公司行情/快照\n- {res.summary}{marker}\n")

            elif res.tool_name == "web_search" and res.sources:
                lines = ["### 联网搜索摘要"]
                for src in res.sources[:3]:
                    ref_idx = next((r.id for r in collected_refs if r.link == src.get("url")), None)
                    marker = f" ##{ref_idx}$$" if ref_idx else ""
                    lines.append(f"- **{src.get('title', '网页')}**：{str(src.get('snippet') or '')[:180]}{marker}")
                sections.append("\n".join(lines) + "\n")

        if len(sections) == 1:
            sections.append(
                "当前未命中知识库、行业数据库或联网搜索结果。\n"
                "提示：当前处于离线降级模式（未配置 `DASHSCOPE_API_KEY`），如需开放式大模型推理请配置密钥后重试。"
            )
        else:
            sections.append("> 说明：当前回复由离线启发式 ReAct 引擎基于真实工具与附件证据整理。")

        return "\n".join(sections)

    def _persist_turn_if_requested(
        self,
        request: ChatRequest,
        user_id: uuid.UUID,
        assembled_ctx: AssembledChatContext,
        thinking_text: str,
        answer_text: str,
        collected_refs: List[ChatReferenceDocument],
    ) -> None:
        if not request.persist_messages or assembled_ctx.session_uuid is None:
            return
        factory = self._get_session_factory()
        with factory() as db:
            if not assembled_ctx.user_question_already_persisted:
                append_session_message(
                    db=db,
                    session_id=str(assembled_ctx.session_uuid),
                    user_id=user_id,
                    data=MessageCreate(role="user", content=request.question),
                    cache=self.redis_cache,
                )
            if answer_text.strip():
                refs_payload = (
                    {"references": [r.model_dump() for r in collected_refs]}
                    if collected_refs
                    else None
                )
                append_session_message(
                    db=db,
                    session_id=str(assembled_ctx.session_uuid),
                    user_id=user_id,
                    data=MessageCreate(
                        role="assistant",
                        content=answer_text,
                        thinking=thinking_text or None,
                        references_data=refs_payload,
                    ),
                    cache=self.redis_cache,
                )

    async def stream_chat(
        self,
        user_id: uuid.UUID,
        request: ChatRequest,
        assembled_ctx: AssembledChatContext,
    ) -> AsyncGenerator[str, None]:
        """执行 ReAct 推理并输出 100% 兼容前端协议的 SSE 事件流"""
        enabled_tools = self._resolve_enabled_tools(request)
        collected_refs: List[ChatReferenceDocument] = []
        seen_ref_keys: Set[str] = set()
        thinking_parts: List[str] = []
        answer_parts: List[str] = []

        def emit_thinking(text: str) -> str:
            thinking_parts.append(text)
            return format_sse("message", {"role": "assistant", "content": text, "thinking": True})

        def emit_answer(text: str) -> str:
            answer_parts.append(text)
            return format_sse("message", {"role": "assistant", "content": text, "thinking": False})

        try:
            if assembled_ctx.attachment_notices:
                yield emit_thinking("[附件上下文] " + "；".join(assembled_ctx.attachment_notices) + "\n")

            client = self._get_async_llm_client()
            if client is not None:
                async for frame in self._run_online_react(
                    client=client,
                    user_id=user_id,
                    request=request,
                    assembled_ctx=assembled_ctx,
                    enabled_tools=enabled_tools,
                    collected_refs=collected_refs,
                    seen_ref_keys=seen_ref_keys,
                    emit_thinking=emit_thinking,
                    emit_answer=emit_answer,
                ):
                    yield frame
            else:
                async for frame in self._run_offline_react(
                    user_id=user_id,
                    request=request,
                    assembled_ctx=assembled_ctx,
                    enabled_tools=enabled_tools,
                    collected_refs=collected_refs,
                    seen_ref_keys=seen_ref_keys,
                    emit_thinking=emit_thinking,
                    emit_answer=emit_answer,
                ):
                    yield frame

            # 发送引用资料（兼容前端 target.reference = json.documents）
            if collected_refs:
                yield format_sse(
                    "message",
                    {"documents": [r.model_dump() for r in collected_refs]},
                )

            # 按需落库（默认 False，防止与前端自行落库重复）
            self._persist_turn_if_requested(
                request=request,
                user_id=user_id,
                assembled_ctx=assembled_ctx,
                thinking_text="".join(thinking_parts),
                answer_text="".join(answer_parts),
                collected_refs=collected_refs,
            )

            yield format_sse("end", "[DONE]")

        except asyncio.CancelledError:
            logger.info("客户端断开 SSE 连接，已取消流式生成 (user_id=%s)", user_id)
            raise
        except Exception as exc:
            logger.exception("ReAct 流式对话执行异常: %s", exc)
            yield format_sse("error", {"role": "error", "content": str(exc)})
            yield format_sse("end", "[DONE]")

    async def _run_online_react(
        self,
        client: Any,
        user_id: uuid.UUID,
        request: ChatRequest,
        assembled_ctx: AssembledChatContext,
        enabled_tools: List[str],
        collected_refs: List[ChatReferenceDocument],
        seen_ref_keys: Set[str],
        emit_thinking: Any,
        emit_answer: Any,
    ) -> AsyncGenerator[str, None]:
        """在线原生 OpenAI Function Calling ReAct 循环"""
        sys_prompt = build_react_system_prompt(
            memory_context=assembled_ctx.memory_context,
            attachment_context=assembled_ctx.attachment_context,
            enabled_tools=enabled_tools,
        )
        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(assembled_ctx.history_messages)
        messages.append({"role": "user", "content": request.question})

        openai_tools = self.tool_registry.get_openai_tools(enabled_tools) if enabled_tools else []
        session_id_str = str(assembled_ctx.session_uuid) if assembled_ctx.session_uuid else None
        finished = False

        for step in range(1, request.max_steps + 1):
            kwargs: Dict[str, Any] = {
                "model": self.settings.default_llm_model,
                "messages": messages,
                "temperature": 0.2,
            }
            if openai_tools:
                kwargs["tools"] = openai_tools
                kwargs["tool_choice"] = "auto"

            response = await client.chat.completions.create(**kwargs)
            assistant_msg = response.choices[0].message

            reasoning = getattr(assistant_msg, "reasoning_content", None)
            if reasoning:
                yield emit_thinking(f"{reasoning}\n")

            tool_calls = getattr(assistant_msg, "tool_calls", None) or []
            if not tool_calls:
                final_content = (assistant_msg.content or "").strip()
                if final_content:
                    for piece in _chunk_text_for_stream(final_content):
                        yield emit_answer(piece)
                finished = True
                break

            # 推送思考/行动帧
            action_labels: List[str] = []
            parsed_calls: List[Tuple[str, str, Dict[str, Any]]] = []
            assistant_tc_payload: List[Dict[str, Any]] = []
            for tc in tool_calls:
                tc_id = getattr(tc, "id", "") or f"call_{step}_{len(parsed_calls)}"
                fn = getattr(tc, "function", None)
                fn_name = getattr(fn, "name", "")
                raw_args = getattr(fn, "arguments", "{}") or "{}"
                try:
                    params = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    params = {}
                parsed_calls.append((tc_id, fn_name, params))
                action_labels.append(f"{fn_name}({json.dumps(params, ensure_ascii=False)})")
                assistant_tc_payload.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": raw_args if isinstance(raw_args, str) else json.dumps(params, ensure_ascii=False)},
                    }
                )

            yield emit_thinking(f"[第 {step} 步] 调用工具：{'; '.join(action_labels)}\n")

            # 并行隔离执行所有工具调用
            results: List[ToolResult] = await asyncio.gather(
                *[
                    self._invoke_tool_isolated(
                        tool_name=fn_name,
                        params=params,
                        user_id=user_id,
                        kb_ids=request.kb_ids,
                        session_id=session_id_str,
                    )
                    for _, fn_name, params in parsed_calls
                ]
            )

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": assistant_tc_payload,
                }
            )

            for (tc_id, fn_name, _), res in zip(parsed_calls, results):
                self._collect_references(res, collected_refs, seen_ref_keys)
                status_icon = "成功" if res.success else "失败"
                obs_preview = res.summary or res.error or ""
                yield emit_thinking(f"[观察:{fn_name}] {status_icon}（{res.latency_ms:.0f}ms）{obs_preview}\n")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": _format_tool_observation_for_llm(res),
                    }
                )

        # 若跑满 max_steps 仍未直接产出回答，执行一次流式综合总结
        if not finished:
            yield emit_thinking("[综合总结] 已完成工具检索，正在生成最终回答...\n")
            refs_text = "\n".join(
                f"[{r.id}] ({r.source}) {r.title}: {r.content[:400]}" for r in collected_refs
            )
            synth_prompt = build_synthesis_system_prompt(
                memory_context=assembled_ctx.memory_context,
                attachment_context=assembled_ctx.attachment_context,
                references_text=refs_text,
            )
            synth_messages = [
                {"role": "system", "content": synth_prompt},
                *assembled_ctx.history_messages,
                {"role": "user", "content": request.question},
            ]
            stream = await client.chat.completions.create(
                model=self.settings.default_llm_model,
                messages=synth_messages,
                stream=True,
                temperature=0.3,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    yield emit_thinking(rc)
                txt = getattr(delta, "content", None)
                if txt:
                    yield emit_answer(txt)

    async def _run_offline_react(
        self,
        user_id: uuid.UUID,
        request: ChatRequest,
        assembled_ctx: AssembledChatContext,
        enabled_tools: List[str],
        collected_refs: List[ChatReferenceDocument],
        seen_ref_keys: Set[str],
        emit_thinking: Any,
        emit_answer: Any,
    ) -> AsyncGenerator[str, None]:
        """无 Key 离线启发式 ReAct 多工具编排模式"""
        planned = self._plan_offline_tools(request, enabled_tools)
        session_id_str = str(assembled_ctx.session_uuid) if assembled_ctx.session_uuid else None

        if planned:
            plan_desc = ", ".join(name for name, _ in planned)
            yield emit_thinking(f"[离线 ReAct · 规划] 识别到相关工具：{plan_desc}\n")
            results: List[ToolResult] = await asyncio.gather(
                *[
                    self._invoke_tool_isolated(
                        tool_name=name,
                        params=params,
                        user_id=user_id,
                        kb_ids=request.kb_ids,
                        session_id=session_id_str,
                    )
                    for name, params in planned
                ]
            )
            for res in results:
                self._collect_references(res, collected_refs, seen_ref_keys)
                status_icon = "成功" if res.success else "跳过/失败"
                yield emit_thinking(f"[观察:{res.tool_name}] {status_icon}（{res.latency_ms:.0f}ms）{res.summary or res.error or ''}\n")
        else:
            yield emit_thinking("[离线 ReAct] 未触发外部工具，直接结合上下文与附件回复。\n")
            results = []

        answer = self._build_offline_answer(
            question=request.question,
            assembled_ctx=assembled_ctx,
            results=results,
            collected_refs=collected_refs,
        )
        for piece in _chunk_text_for_stream(answer, chunk_size=48):
            yield emit_answer(piece)
