"""
会话级临时附件双路混合检索服务 (Session-Scoped Attachment Hybrid RAG Service)

职责边界（与 `rag_service.py` / `attachment_service.py` 解耦）：
- `attachment_service.py`：负责附件上传安全校验、磁盘落盘、全文抽取切片入库与删除生命周期；
- `rag_service.py`：负责持久化正式知识库 (`KnowledgeBase` / `DocumentChunk`) 的混合检索；
- `attachment_rag_service.py`（本模块）：专职负责**单次对话挂载的会话级临时附件**上下文检索与组装，
  可被 ReAct 对话、DeepResearch 深度研究多智能体或附件专用 Tool 跨模块单向复用。

核心能力：
1. **防越权 IDOR 过滤**：查询严格绑定 `ChatAttachment.user_id == user_id` 且 `status == "completed"`；
2. **注水式公平预算分配 (Water-filling Fair Allocation)**：短附件按真实字数无损分配并让渡富余额度，
   多份超长附件均分剩余预算，彻底杜绝末尾附件被 `break` 静默饿死；
3. **双轨智能装配**：
   - 短附件（`<= 分配预算`）：全文无损直通，零检索损耗；
   - 超长附件（`> 分配预算`）：自动启用【隔离集合 `rebuild_attachment_chunks` 向量语义路 + Okapi BM25 词法路
     + RRF 倒数秩融合 + 可选 `gte-rerank` 精排】（无关键词宽泛总结自动切换为首/中/尾均匀结构化采样，
     历史未预切片记录自动内存懒切分兜底），并产出对大模型与前端用户双向透明的状态提示。
"""

from collections import Counter
from dataclasses import dataclass, field
import logging
import math
from typing import Dict, List, Optional, Tuple
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.infra.embedding_client import EmbeddingService, get_embedding_service
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store
from app.models.chat import ChatAttachment, ChatAttachmentChunk
from app.services.rag_service import RRF_K, tokenize_for_bm25
from app.utils.text_utils import split_text_semantically

logger = logging.getLogger("app.attachment_rag")

MAX_SINGLE_ATTACHMENT_CHARS = 8000
MAX_TOTAL_ATTACHMENT_CHARS = 20000


@dataclass
class AttachmentContextResult:
    """会话级临时附件上下文构建结果（纯内存值对象）"""

    context_text: str = ""
    filenames: List[str] = field(default_factory=list)
    notices: List[str] = field(default_factory=list)


def allocate_attachment_budgets(
    lengths: List[int],
    max_single: int = MAX_SINGLE_ATTACHMENT_CHARS,
    max_total: int = MAX_TOTAL_ATTACHMENT_CHARS,
) -> List[int]:
    """
    注水式公平预算分配（Water-filling Fair Allocation）：
    1. 按附件长度从小到大遍历，短附件按真实长度无损分配，并将富余额度自动让渡给同批次长附件；
    2. 多份超长附件均分剩余总预算，确保每份附件都能参与对话，彻底消除末尾附件被 `break` 饿死的问题。
    """
    if not lengths:
        return []

    quotas = [0] * len(lengths)
    remaining_pool = max_total
    remaining_files = len(lengths)

    for idx, length in sorted(enumerate(lengths), key=lambda item: item[1]):
        fair_share = remaining_pool // max(1, remaining_files)
        cap = min(max_single, fair_share, remaining_pool)
        alloc = max(0, min(length, cap))
        quotas[idx] = alloc
        remaining_pool = max(0, remaining_pool - alloc)
        remaining_files -= 1

    return quotas


def score_attachment_chunks_bm25(
    filename: str,
    chunks: List[Tuple[int, str]],
    query: str,
) -> List[Tuple[int, float]]:
    """对单个长附件内的切片执行标准 Okapi BM25 ($k_1=1.5, b=0.75$) 评分，返回 [(chunk_index, score), ...]"""
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens or not chunks:
        return []

    n_docs = len(chunks)
    doc_tfs: List[Counter[str]] = []
    doc_lens: List[int] = []
    df_counter: Counter[str] = Counter()
    unique_q = set(query_tokens)

    for _, chunk_text in chunks:
        toks = tokenize_for_bm25(f"{filename} {chunk_text}")
        tf = Counter(toks)
        doc_tfs.append(tf)
        doc_lens.append(max(1, len(toks)))
        for qt in unique_q:
            if qt in tf:
                df_counter[qt] += 1

    avgdl = sum(doc_lens) / n_docs
    k1 = 1.5
    b = 0.75
    query_lower = query.strip().lower()
    scored: List[Tuple[int, float]] = []

    for pos, (chunk_idx, chunk_text) in enumerate(chunks):
        tf = doc_tfs[pos]
        dl = doc_lens[pos]
        score = 0.0
        for qt in query_tokens:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            df = df_counter.get(qt, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((f * (k1 + 1.0)) / denom)

        if len(query_lower) >= 2 and query_lower in chunk_text.lower():
            score += 1.5

        if score > 0:
            scored.append((chunk_idx, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def sample_structural_chunk_indices(total_chunks: int, target_count: int) -> List[int]:
    """当用户提问为宽泛总结（如“总结这份报告”）无精确词命中时，均匀采样【首段 + 中段 + 尾段结论】切片下标"""
    if total_chunks <= 0 or target_count <= 0:
        return []
    if target_count >= total_chunks:
        return list(range(total_chunks))
    if target_count == 1:
        return [0]
    step = (total_chunks - 1) / (target_count - 1)
    sampled: List[int] = []
    for i in range(target_count):
        idx = int(round(i * step))
        if idx not in sampled:
            sampled.append(idx)
    return sampled


class AttachmentRAGService:
    """会话级临时附件双路混合检索与上下文构建服务"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_service: Optional[EmbeddingService] = None,
        milvus_store: Optional[MilvusVectorStore] = None,
        max_single_chars: int = MAX_SINGLE_ATTACHMENT_CHARS,
        max_total_chars: int = MAX_TOTAL_ATTACHMENT_CHARS,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or get_embedding_service()
        self.milvus_store = milvus_store or get_milvus_store()
        self.max_single_chars = max_single_chars
        self.max_total_chars = max_total_chars

    def _assemble_long_attachment_block(
        self,
        filename: str,
        raw_len: int,
        chunks: List[Tuple[int, str]],
        query: str,
        char_budget: int,
        vector_hits: List[Dict[str, object]],
    ) -> Tuple[str, str]:
        """针对单个超长附件执行会话级 Hybrid RAG 检索并在预算内拼装高信息密度上下文"""
        total_chunks = len(chunks)
        chunk_map: Dict[int, str] = {c_idx: c_text for c_idx, c_text in chunks}

        # 1. 向量语义路排名（按 chunk_index 去重保序）
        vec_ranked_indices: List[int] = []
        for hit in vector_hits:
            c_idx = int(hit.get("chunk_index", -1))  # type: ignore[arg-type]
            if c_idx in chunk_map and c_idx not in vec_ranked_indices:
                vec_ranked_indices.append(c_idx)

        # 2. BM25 词法路排名
        bm25_scored = score_attachment_chunks_bm25(filename=filename, chunks=chunks, query=query)
        bm25_ranked_indices = [c_idx for c_idx, _ in bm25_scored]

        # 3. 双路融合决策 (Hybrid RRF / 单路 / 首中尾结构化采样)
        if vec_ranked_indices and bm25_ranked_indices:
            mode_used = "hybrid_rrf"
            rrf_scores: Dict[int, float] = {}
            for rank, c_idx in enumerate(vec_ranked_indices, start=1):
                rrf_scores[c_idx] = rrf_scores.get(c_idx, 0.0) + 1.0 / (RRF_K + rank)
            for rank, c_idx in enumerate(bm25_ranked_indices, start=1):
                rrf_scores[c_idx] = rrf_scores.get(c_idx, 0.0) + 1.0 / (RRF_K + rank)
            ranked_indices = [
                c_idx for c_idx, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
            ]
        elif vec_ranked_indices:
            mode_used = "vector"
            ranked_indices = vec_ranked_indices
        elif bm25_ranked_indices:
            mode_used = "bm25"
            ranked_indices = bm25_ranked_indices
        else:
            mode_used = "structure_sampling"
            est_slots = max(2, char_budget // 550)
            ranked_indices = sample_structural_chunk_indices(total_chunks, est_slots)

        # 4. 可选交叉编码器 Rerank 精排（仅在非结构采样且候选 > 1 时触发）
        if mode_used != "structure_sampling" and len(ranked_indices) > 1 and query.strip():
            candidate_indices = ranked_indices[:15]
            reranked = self.embedding_service.rerank(
                query=query,
                documents=[chunk_map[idx] for idx in candidate_indices],
                top_n=len(candidate_indices),
            )
            if reranked:
                mode_used = f"{mode_used}+rerank"
                refined = [
                    candidate_indices[orig_pos]
                    for orig_pos, _ in reranked
                    if 0 <= orig_pos < len(candidate_indices)
                ]
                for idx in ranked_indices:
                    if idx not in refined:
                        refined.append(idx)
                ranked_indices = refined

        # 5. 在 char_budget 内贪心装载高相关片段，并在预算充裕时保留首段导览锚点
        selected: List[Tuple[int, str, str]] = []
        selected_set = set()
        used_chars = 0

        reserve_for_intro = 0
        if 0 in chunk_map and 0 not in ranked_indices[:3] and char_budget >= 1800:
            reserve_for_intro = min(len(chunk_map[0]) + 40, char_budget // 4)

        effective_hit_budget = max(300, char_budget - reserve_for_intro)

        for c_idx in ranked_indices:
            c_text = chunk_map.get(c_idx, "")
            if not c_text or c_idx in selected_set:
                continue
            tag = "结构采样" if mode_used == "structure_sampling" else "高相关命中"
            entry_overhead = 32
            if used_chars + len(c_text) + entry_overhead <= effective_hit_budget:
                selected.append((c_idx, tag, c_text))
                selected_set.add(c_idx)
                used_chars += len(c_text) + entry_overhead
            elif not selected:
                trim_len = max(120, effective_hit_budget - entry_overhead - 20)
                clipped = c_text[:trim_len] + "...(片段内截断)"
                selected.append((c_idx, tag, clipped))
                selected_set.add(c_idx)
                used_chars += len(clipped) + entry_overhead
                break

        if 0 in chunk_map and 0 not in selected_set:
            intro_text = chunk_map[0]
            remaining = char_budget - used_chars - 36
            if remaining >= 160:
                if len(intro_text) > remaining:
                    intro_text = intro_text[: remaining - 15] + "...(导览截断)"
                selected.append((0, "文档首段导览", intro_text))
                selected_set.add(0)

        snippet_lines = [
            f"[片段 {c_idx + 1}/{total_chunks} | {label}]\n{text}"
            for c_idx, label, text in selected
        ]
        header = (
            f"--- {filename} [会话级RAG检索 | 全文共 {raw_len} 字符 / {total_chunks} 个切片，"
            f"已按当前问题召回 {len(selected)} 个核心片段（模式: {mode_used}）] ---"
        )
        footer = (
            f"[提示：以上为《{filename}》按问题相关性检索出的核心片段；"
            f"未列出的其余 {max(0, total_chunks - len(selected))} 个切片与当前问题相关度较低]"
        )
        block = f"{header}\n" + "\n\n".join(snippet_lines) + f"\n{footer}"
        notice = (
            f"《{filename}》（全文 {raw_len} 字符 / {total_chunks} 段）已启用会话级 RAG 检索（{mode_used}），"
            f"精准召回 {len(selected)} 个相关片段"
        )
        return block, notice

    def build_attachment_context(
        self,
        db: Session,
        user_id: uuid.UUID,
        attachment_ids: Optional[List[str]],
        current_query: str = "",
    ) -> AttachmentContextResult:
        """
        严格限定 `user_id` 构建当前对话轮次的临时附件上下文（零 N+1 批量查询）：
        - 短附件：直接全文无损注入；
        - 长附件（或多文件超出总窗口预算）：启用会话级 Hybrid RAG 检索高相关片段，并返回双向透明提示。
        """
        if not attachment_ids:
            return AttachmentContextResult()

        parsed_uuids: List[uuid.UUID] = []
        for raw_id in attachment_ids:
            try:
                parsed_uuids.append(uuid.UUID(str(raw_id).strip()))
            except (ValueError, TypeError):
                continue

        if not parsed_uuids:
            return AttachmentContextResult()

        stmt = (
            select(ChatAttachment)
            .where(
                ChatAttachment.id.in_(parsed_uuids),
                ChatAttachment.user_id == user_id,
                ChatAttachment.status == "completed",
            )
            .order_by(ChatAttachment.created_at.asc())
        )
        rows = list(db.execute(stmt).scalars().all())
        if not rows:
            return AttachmentContextResult()

        valid_items: List[Tuple[ChatAttachment, str]] = []
        for att in rows:
            content = (att.content_text or "").strip()
            if content:
                valid_items.append((att, content))

        if not valid_items:
            return AttachmentContextResult()

        lengths = [len(content) for _, content in valid_items]
        quotas = allocate_attachment_budgets(
            lengths,
            max_single=self.max_single_chars,
            max_total=self.max_total_chars,
        )

        # 一次性批量拉取所有超长附件的持久化切片与向量召回（零 N+1 查询）
        rag_att_ids = [
            att.id
            for (att, content), quota in zip(valid_items, quotas)
            if len(content) > quota
        ]

        persisted_chunks_map: Dict[uuid.UUID, List[Tuple[int, str]]] = {}
        vector_hits_map: Dict[str, List[Dict[str, object]]] = {}

        if rag_att_ids:
            chunk_stmt = (
                select(ChatAttachmentChunk)
                .where(
                    ChatAttachmentChunk.attachment_id.in_(rag_att_ids),
                    ChatAttachmentChunk.user_id == user_id,
                )
                .order_by(
                    ChatAttachmentChunk.attachment_id.asc(),
                    ChatAttachmentChunk.chunk_index.asc(),
                )
            )
            for c_row in db.execute(chunk_stmt).scalars().all():
                persisted_chunks_map.setdefault(c_row.attachment_id, []).append(
                    (c_row.chunk_index, c_row.content)
                )

            if current_query.strip() and self.embedding_service.is_configured:
                q_vec = self.embedding_service.embed_query(current_query)
                if q_vec:
                    raw_vec_hits = self.milvus_store.search_attachment_chunks(
                        user_id=user_id,
                        query_vector=q_vec,
                        attachment_ids=rag_att_ids,
                        top_k=max(20, len(rag_att_ids) * 15),
                    )
                    for h in raw_vec_hits:
                        aid_key = str(h.get("attachment_id", ""))
                        vector_hits_map.setdefault(aid_key, []).append(h)

        blocks: List[str] = []
        filenames: List[str] = []
        notices: List[str] = []

        for (att, content), quota in zip(valid_items, quotas):
            if quota <= 0:
                continue

            filenames.append(att.filename)
            raw_len = len(content)

            # 路径 A：短附件 -> 全文无损注入
            if raw_len <= quota:
                blocks.append(f"--- {att.filename} [完整全文 | 共 {raw_len} 字符] ---\n{content}")
                notices.append(f"《{att.filename}》（{raw_len} 字符）已完整加载全文")
                continue

            # 路径 B：超长附件 -> 会话级临时 RAG 检索（若历史记录/单测直插未预切片，自动内存懒切分兜底）
            att_chunks = persisted_chunks_map.get(att.id)
            if not att_chunks:
                lazy_pieces = split_text_semantically(
                    content,
                    chunk_size=self.settings.rag_chunk_size,
                    chunk_overlap=self.settings.rag_chunk_overlap,
                )
                att_chunks = list(enumerate(lazy_pieces)) if lazy_pieces else [(0, content)]

            att_vec_hits = vector_hits_map.get(str(att.id), [])
            rag_block, rag_notice = self._assemble_long_attachment_block(
                filename=att.filename,
                raw_len=raw_len,
                chunks=att_chunks,
                query=current_query,
                char_budget=quota,
                vector_hits=att_vec_hits,
            )
            blocks.append(rag_block)
            notices.append(rag_notice)

        if not blocks:
            return AttachmentContextResult()

        assembled_text = (
            "=== 用户上传的附件内容 ===\n"
            + "\n\n".join(blocks)
            + "\n=== 附件内容结束 ==="
        )
        return AttachmentContextResult(
            context_text=assembled_text,
            filenames=filenames,
            notices=notices,
        )


_attachment_rag_service: Optional[AttachmentRAGService] = None


def get_attachment_rag_service() -> AttachmentRAGService:
    """获取 `AttachmentRAGService` 全局懒加载单例"""
    global _attachment_rag_service
    if _attachment_rag_service is None:
        _attachment_rag_service = AttachmentRAGService()
    return _attachment_rag_service
