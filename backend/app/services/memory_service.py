"""
高可用长期记忆服务 (MemoryService)

重构设计亮点（双路降级高可用架构）：
1. 懒加载 LLM 客户端：未配置 `DASHSCOPE_API_KEY` 时绝不在启动阶段抛 `OpenAIError` 崩溃；
2. 双模对话总结：
   - 在线模式：调用百炼大模型输出结构化 JSON（摘要、关键洞察、用户偏好、主题标签）；
   - 降级模式：当未配 Key 或外部接口超时时，自动使用本地启发式规则提炼用户提问与助手核心结论；
3. 双路记忆检索（Milvus 隔离集合语义召回 + PostgreSQL 关键词相关性兜底）：
   - Milvus 集合统一带 `rebuild_` 隔离前缀（`rebuild_long_term_memories`），并对 `user_id` 做严格 UUID 校验防注入；
   - 若 Milvus 未启动或尚未向量化，无缝回退到 PostgreSQL `long_term_memories` 做用户级关键词匹配评分召回，确保 100% 在线可用！
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AppException, NotFoundException
from app.models.chat import ChatMessage, LongTermMemory
from app.schemas.memory import (
    MemoryListResponse,
    MemoryResponse,
    MemorySearchResult,
)
from app.services.session_service import get_owned_session_or_404
from app.utils.identifiers import parse_uuid_or_400
from app.utils.text_utils import estimate_token_count

logger = logging.getLogger("app.memory")

#把 SQLAlchemy ORM 模型 LongTermMemory 转换为接口层的 Pydantic 响应对象。
def to_memory_response(mem: LongTermMemory) -> MemoryResponse:
    return MemoryResponse(
        id=str(mem.id),
        session_id=str(mem.session_id) if mem.session_id else None,
        summary=mem.summary,
        key_insights=mem.key_insights,
        token_count=mem.token_count,
        created_at=mem.created_at,
    )


def _is_usable_api_key(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.startswith("your-")


def _extract_tokens(text: str) -> List[str]:
    """轻量中英文切词（提取连续英文数字词与中文双字 bigram / 关键词）"""
    lowered = text.lower()
    words = re.findall(r"[a-z0-9_]{2,}", lowered)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", lowered)
    cjk_tokens: List[str] = []
    for run in cjk_runs:
        if len(run) <= 4:
            cjk_tokens.append(run)
        else:
            cjk_tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return words + cjk_tokens


class MemoryService:
    """长期记忆核心服务"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def collection_name(self) -> str:
        return f"{self.settings.milvus_collection_prefix}long_term_memories"

    def _heuristic_summarize(self, messages: List[ChatMessage]) -> Dict[str, Any]:
        """本地高可用兜底总结器：无需外部 LLM API 即可提炼可读摘要与关键洞察"""
        user_msgs = [m.content.strip() for m in messages if m.role == "user" and m.content.strip()]
        assistant_msgs = [m.content.strip() for m in messages if m.role == "assistant" and m.content.strip()]

        first_q = user_msgs[0][:80] if user_msgs else "行业咨询对话"
        last_a = assistant_msgs[-1][:120] if assistant_msgs else "暂无助手回复"
        summary = f"用户围绕“{first_q}”展开了 {len(messages)} 轮交流；核心结论：{last_a}"

        insights: List[str] = []
        for q in user_msgs[:3]:
            insights.append(f"关注问题：{q[:100]}")
        for a in assistant_msgs[:2]:
            first_line = a.splitlines()[0].strip()
            if first_line:
                insights.append(f"核心要点：{first_line[:120]}")

        # 提取高频词作为主题标签
        freq: Dict[str, int] = {}
        for m in messages:
            for tok in _extract_tokens(m.content):
                if len(tok) >= 2:
                    freq[tok] = freq.get(tok, 0) + 1
        top_topics = [k for k, _ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:5]]

        return {
            "summary": summary,
            "key_insights": insights[:5],
            "user_preferences": {
                "interests": top_topics[:3],
                "communication_style": "专业结构化",
                "focus_areas": top_topics[:3],
            },
            "topics": top_topics,
        }

    def summarize_conversation(self, messages: List[ChatMessage]) -> Dict[str, Any]:
        """优先使用百炼大模型总结对话，未配置密钥或调用异常时自动无缝回退本地提炼"""
        if not _is_usable_api_key(self.settings.dashscope_api_key):
            return self._heuristic_summarize(messages)

        conversation_text = "\n".join(
            f"{'用户' if m.role == 'user' else '助手'}: {m.content}" for m in messages
        )
        if len(conversation_text) > 30000:
            conversation_text = conversation_text[:30000] + "\n...(已截断)"

        prompt = (
            "请分析以下行业助手对话，并严格输出合法 JSON（不要包含 Markdown 代码块标记）：\n"
            f"对话内容：\n{conversation_text}\n\n"
            'JSON 结构：{"summary": "2-3句总结", "key_insights": ["洞察1", "洞察2"], '
            '"user_preferences": {"interests": [], "communication_style": "", "focus_areas": []}, '
            '"topics": ["主题1"]}'
        )

        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.settings.dashscope_api_key,
                base_url=self.settings.dashscope_base_url,
                timeout=20.0,
            )
            resp = client.chat.completions.create(
                model=self.settings.default_llm_model,
                messages=[
                    {"role": "system", "content": "你是一个严谨的对话记忆提炼助手，只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )
            raw = (resp.choices[0].message.content or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("summary"):
                return parsed
        except Exception as exc:
            logger.warning("LLM 总结长期记忆降级为本地提炼: %s", exc)

        return self._heuristic_summarize(messages)

    def _generate_embedding(self, text: str) -> Optional[List[float]]:
        """调用百炼 Embedding 生成向量（不可用时返回 None 触发关系库降级）"""
        if not text or not _is_usable_api_key(self.settings.dashscope_api_key):
            return None
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.settings.dashscope_api_key,
                base_url=self.settings.dashscope_base_url,
                timeout=10.0,
            )
            resp = client.embeddings.create(
                model=self.settings.embedding_model,
                input=text[:6000],
                dimensions=self.settings.embedding_dim,
            )
            return list(resp.data[0].embedding)
        except Exception as exc:
            logger.warning("记忆向量化调用降级: %s", exc)
            return None
        
    #将已经提取出来的结构化长期记忆，拆分成多个记忆片段，调用 Embedding 模型将其转换成向量，最后写入 Milvus，
    #采用的是 PostgreSQL 主存储 + Milvus 向量检索的设计。按照代码注释，Milvus 写入失败不会影响已经完成的 PostgreSQL 记忆存储。
    def _try_sync_to_milvus(
        self,
        memory_id: str, #	PostgreSQL 中长期记忆记录的 ID
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        summary_data: Dict[str, Any], #	已经提取好的结构化记忆
    ) -> List[str]:
        """尝试将记忆切片同步写入隔离的 Milvus 集合（Milvus 未启动时静默返回空列表）"""
        if not _is_usable_api_key(self.settings.dashscope_api_key):
            return []

        try:
            from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility
            #懒加载
            connections.connect(
                alias="default",
                host=self.settings.milvus_host,
                port=str(self.settings.milvus_port),
                timeout=2.0,
            )

            #判断“表”是否存在
            if not utility.has_collection(self.collection_name):
                fields = [
                    FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
                    FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="memory_type", dtype=DataType.VARCHAR, max_length=32),
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                    FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=8192),
                    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.settings.embedding_dim),
                ]
                schema = CollectionSchema(fields=fields, description="Rebuild long-term memories")
                col = Collection(name=self.collection_name, schema=schema)
                col.create_index(
                    field_name="vector",
                    #IVF_FLAT 会先把相似的向量聚成一堆堆“簇（分桶）”，加快查找速度。
                    #params: {"nlist": 128}：代表把整个向量空间划分成 128 个聚类桶（相当于把书分成 128 个章节目录）。
                    index_params={"metric_type": "COSINE", "index_type": "IVF_FLAT", "params": {"nlist": 128}},
                )
            else:
                #拿着这份图纸在 Milvus 里真正把表创建出来。
                col = Collection(self.collection_name)

            #入库前的数据加工与组装
            entries: List[tuple[str, str, str]] = [] #summary_data，将拆解成待向量化的三元组列表 entries
            if summary_data.get("summary"):
                entries.append((f"{memory_id}_summary", "summary", str(summary_data["summary"])))
            for idx, item in enumerate(summary_data.get("key_insights") or []):
                if item:
                    entries.append((f"{memory_id}_insight_{idx}", "insight", str(item)))
            topics = summary_data.get("topics") or []
            if topics:
                entries.append((f"{memory_id}_topics", "topics", "用户关注的主题: " + ", ".join(map(str, topics))))

            #把前面拆好的纯文本切片（entries），逐条调大模型接口翻译成“数字向量”
            docs = []
            for doc_id, mem_type, text_val in entries:
                vec = self._generate_embedding(text_val)
                if vec:
                    docs.append(
                        {
                            "id": doc_id,
                            "user_id": str(user_id),
                            "session_id": str(session_id),
                            "memory_type": mem_type,
                            "content": text_val[:65535],
                            "metadata": json.dumps({"memory_id": memory_id}, ensure_ascii=False)[:8192],
                            "vector": vec,
                        }
                    )

            if not docs:
                return []

            col.load()
            col.insert(
                [
                    [d["id"] for d in docs],
                    [d["user_id"] for d in docs],
                    [d["session_id"] for d in docs],
                    [d["memory_type"] for d in docs],
                    [d["content"] for d in docs],
                    [d["metadata"] for d in docs],
                    [d["vector"] for d in docs],
                ]
            )
            col.flush()
            return [d["id"] for d in docs]
        except Exception as exc:
            logger.warning("Milvus 记忆向量同步跳过（已安全落库 PG）: %s", exc)
            return []

    def create_memory_from_session(
        self,
        db: Session,
        user_id: uuid.UUID,
        session_id: str,
    ) -> MemoryResponse:
        """从指定会话提炼并持久化长期记忆"""
        #去数据库里查出指定的聊天会话对象，同时一次性完成“格式校验 + 存在性检查 + 归属权防越权校验”，任何一项不过关就直接中断报错
        session = get_owned_session_or_404(db, session_id, user_id)
        #使用 SQLAlchemy 2.0 语法构造了一条查询语句
        msg_stmt = (
            select(ChatMessage) #查哪张表
            .where(ChatMessage.session_id == session.id) #过滤条件
            .order_by(ChatMessage.message_seq.asc()) #按发送时间“从早到晚”排好序
        )
        messages = list(db.execute(msg_stmt).scalars().all())
        if not messages:
            raise AppException("当前会话没有消息，无法提炼记忆", status_code=400, code="EMPTY_SESSION")

        summary_data = self.summarize_conversation(messages)
        total_tokens = sum(estimate_token_count(m.content) for m in messages)

        memory = LongTermMemory(
            user_id=user_id,
            session_id=session.id,
            summary=str(summary_data.get("summary") or f"对话包含 {len(messages)} 条消息"),
            key_insights=summary_data,
            milvus_ids=[],
            token_count=total_tokens,
        )
        db.add(memory)
        db.commit()
        db.refresh(memory)

        milvus_ids = self._try_sync_to_milvus(
            memory_id=str(memory.id),
            user_id=user_id,
            session_id=session.id,
            summary_data=summary_data,
        )
        if milvus_ids:
            memory.milvus_ids = milvus_ids
            db.add(memory)
            db.commit()
            db.refresh(memory)

        return to_memory_response(memory)

    def list_memories(
        self,
        db: Session,
        user_id: uuid.UUID,
        limit: int = 20,
        offset: int = 0,
    ) -> MemoryListResponse:
        """分页列出当前用户的长期记忆"""
        total_stmt = select(func.count(LongTermMemory.id)).where(LongTermMemory.user_id == user_id)
        total = db.execute(total_stmt).scalar() or 0

        items_stmt = (
            select(LongTermMemory)
            .where(LongTermMemory.user_id == user_id)
            .order_by(LongTermMemory.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        rows = db.execute(items_stmt).scalars().all()
        return MemoryListResponse(
            memories=[to_memory_response(m) for m in rows],
            total=total,
        )

    #安全设计模式的“记忆版安全门卫”——刚才那个负责守卫“聊天会话”，而这个函数专门守卫“单条长期记忆（LongTermMemory）”。
    def get_owned_memory_or_404(self, db: Session, memory_id: str, user_id: uuid.UUID) -> LongTermMemory:
        mem_uuid = parse_uuid_or_400(memory_id, "记忆ID")
        stmt = select(LongTermMemory).where(
            LongTermMemory.id == mem_uuid,
            LongTermMemory.user_id == user_id,
        )
        mem = db.execute(stmt).scalar_one_or_none()
        if mem is None:
            raise NotFoundException("记忆不存在")
        #返回的是一个 LongTermMemory 类的实例是数据库 ORM 对象，不是直接返回前端用的 MemoryResponse
        #只有它身上有 milvus_ids 内部账本，MemoryResponse 为了整洁和隐藏底层细节，删掉了 milvus_ids 字段
        #delete_memory 必须读取 mem.milvus_ids 才知道要去 Milvus 里清理哪些向量。
        return mem

    def delete_memory(self, db: Session, memory_id: str, user_id: uuid.UUID) -> None:
        """删除长期记忆（同步尝试清理 Milvus 向量）"""
        mem = self.get_owned_memory_or_404(db, memory_id, user_id)
        #如果只在类初始化 __init__ 时连一次，会失去“运行期动态自愈”的能力：
        #启动 FastAPI 后端时，运维忘了开 Milvus 容器
        #等 Milvus 一启动，下一次请求进来执行 connections.connect(...) 时立刻就能自动连上并缓存住长连接，无需重启 FastAPI 后端，
        if mem.milvus_ids:
            try:
                from pymilvus import Collection, connections, utility
                # 表面上每次都调用了这行代码，但在 pymilvus 底层，
                # 它并不会每次重新建立网络连接，而是直接复用已有的 gRPC 长连接（幂等操作）
                connections.connect(
                    alias="default", #alias="default" 的底层连接缓存机制（不会重复握手）
                    host=self.settings.milvus_host,
                    port=str(self.settings.milvus_port),
                    timeout=2.0,
                )
                if utility.has_collection(self.collection_name):
                    col = Collection(self.collection_name)
                    #检查整个 ID 字符串，从头到尾只能由“字母、数字、下划线 _、连字符 -”组成
                    #锁死了注入可能
                    safe_ids = [i for i in mem.milvus_ids if re.fullmatch(r"[A-Za-z0-9_-]+", str(i))]
                    if safe_ids:
                        quoted = ", ".join(f'"{i}"' for i in safe_ids)
                        col.delete(f"id in [{quoted}]")
            except Exception as exc:
                logger.warning("清理 Milvus 记忆向量跳过: %s", exc)

        db.delete(mem)
        db.commit()

    def _search_via_milvus(self, user_id: uuid.UUID, query: str, top_k: int) -> List[MemorySearchResult]:
        """优先尝试通过 Milvus 向量语义检索"""
        query_vec = self._generate_embedding(query)
        if not query_vec:
            return []
        try:
            from pymilvus import Collection, connections, utility

            connections.connect(
                alias="default",
                host=self.settings.milvus_host,
                port=str(self.settings.milvus_port),
                timeout=2.0,
            )
            if not utility.has_collection(self.collection_name):
                return []

            col = Collection(self.collection_name)
            col.load()
            # user_id 是强类型 uuid.UUID，杜绝布尔表达式注入
            expr = f'user_id == "{str(user_id)}"'
            hits_list = col.search(
                data=[query_vec],
                anns_field="vector",
                param={"metric_type": "COSINE", "params": {"nprobe": 10}}, #意思就是搜索时只挑最接近的 10 个桶进去比对，速度直接提升十倍以上
                limit=top_k,
                expr=expr,
                output_fields=["id", "session_id", "memory_type", "content"],
            )
            results: List[MemorySearchResult] = []
            for hits in hits_list:
                for hit in hits:
                    results.append(
                        MemorySearchResult(
                            id=str(hit.entity.get("id") or ""),
                            session_id=hit.entity.get("session_id"),
                            memory_type=str(hit.entity.get("memory_type") or "summary"),
                            content=str(hit.entity.get("content") or ""),
                            score=round(float(hit.score), 4),
                        )
                    )
            return results
        except Exception as exc:
            logger.warning("Milvus 记忆检索不可用，自动切换至 PG 关键词检索: %s", exc)
            return []

    def _search_via_postgres_fallback(
        self,
        db: Session,
        user_id: uuid.UUID,
        query: str,
        top_k: int,
    ) -> List[MemorySearchResult]:
        """PostgreSQL 本地分词打分兜底检索（确保离线/无向量库时记忆召回依然精准可用）"""
        stmt = (
            select(LongTermMemory)
            .where(LongTermMemory.user_id == user_id)
            .order_by(LongTermMemory.created_at.desc())
            .limit(100)
        )
        memories = list(db.execute(stmt).scalars().all())
        if not memories:
            return []

        query_lower = query.strip().lower()
        query_tokens = set(_extract_tokens(query_lower))

        candidates: List[MemorySearchResult] = []
        for mem in memories:
            sess_str = str(mem.session_id) if mem.session_id else None
            entries: List[tuple[str, str, str]] = [(f"{mem.id}_summary", "summary", mem.summary)]
            if isinstance(mem.key_insights, dict):
                for idx, ins in enumerate(mem.key_insights.get("key_insights") or []):
                    if ins:
                        entries.append((f"{mem.id}_insight_{idx}", "insight", str(ins)))
                topics = mem.key_insights.get("topics") or []
                if topics:
                    entries.append(
                        (f"{mem.id}_topics", "topics", "用户关注的主题: " + ", ".join(map(str, topics)))
                    )

            for entry_id, mem_type, content in entries:
                content_lower = content.lower()
                score = 0.0
                if query_lower and query_lower in content_lower:
                    score += 0.6
                if query_tokens:
                    doc_tokens = set(_extract_tokens(content_lower))
                    overlap = len(query_tokens & doc_tokens)
                    if overlap > 0:
                        score += 0.4 * (overlap / len(query_tokens))
                if score > 0:
                    candidates.append(
                        MemorySearchResult(
                            id=entry_id,
                            session_id=sess_str,
                            memory_type=mem_type,
                            content=content,
                            score=round(min(score, 1.0), 4),
                        )
                    )

        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:top_k]

    def search_memories(
        self,
        db: Session,
        user_id: uuid.UUID,
        query: str,
        top_k: int = 5,
    ) -> List[MemorySearchResult]:
        """混合高可用记忆召回：优先 Milvus 向量语义检索，未命中或离线时无缝回退 PG 关键词召回"""
        vector_hits = self._search_via_milvus(user_id=user_id, query=query, top_k=top_k)
        if vector_hits:
            return vector_hits
        return self._search_via_postgres_fallback(db=db, user_id=user_id, query=query, top_k=top_k)

    def build_memory_context(
        self,
        db: Session,
        user_id: uuid.UUID,
        current_query: str,
        max_memories: int = 3,
    ) -> str:
        """拼装可注入大模型 System Prompt 的个性化长期记忆上下文"""
        hits = self.search_memories(db=db, user_id=user_id, query=current_query, top_k=max_memories)
        if not hits:
            return ""

        seen = set()
        lines = ["[相关历史记忆]"]
        for item in hits:
            if not item.content or item.content in seen:
                continue
            seen.add(item.content)
            if item.memory_type == "summary":
                lines.append(f"- 历史对话摘要: {item.content}")
            elif item.memory_type == "insight":
                lines.append(f"- 相关知识点: {item.content}")
            else:
                lines.append(f"- {item.content}")

        if len(lines) == 1:
            return ""
        lines.append("")
        return "\n".join(lines)


_memory_service: Optional[MemoryService] = None


def get_memory_service() -> MemoryService:
    global _memory_service
    if _memory_service is None:
        _memory_service = MemoryService()
    return _memory_service
