"""
知识库管理与双路混合检索 RAG 引擎 (Knowledge & Hybrid RAG Service)

核心架构亮点：
1. 后台入库流水线采用**同步函数 `def process_kb_document_task`**，由 FastAPI 调度至工作线程池执行，
   彻底消除原项目在 `async def` 协程里阻塞事件循环的重大并发事故；
2. 零外部付费依赖即可本地解析入库 PDF / Word / Excel / Markdown / TXT / CSV（支持 UTF-8 与 GB18030 中文编码）；
3. **双路混合检索 (Dense Vector + Sparse Okapi BM25) + RRF 倒数秩融合 + 可选交叉编码器 Rerank**：
   - 向量语义路：捕捉同义改写与抽象语义；
   - BM25 词法路（基于 `jieba` 搜索分词 + 数字年份型号保留）：精准命中地区、年份、法规号与专有名词；
   - RRF 融合：$\text{score}_{RRF}(d) = \frac{1}{60 + r_{vec}(d)} + \frac{1}{60 + r_{bm25}(d)}$；
   - 严格支持 `kb_ids` 知识库授权白名单过滤，杜绝跨知识库干扰项污染（完美契合 D17 `allowed_kb` 隔离要求！）。
"""

# --- Python 标准库 ---
from collections import Counter  # 词频统计与文档频率统计（用于 BM25 检索）
import logging  # 日志记录
import math  # 对数计算（用于 BM25 的 IDF 公式）
import os  # 文件存在性检查与物理文件删除
from pathlib import Path  # 跨平台路径拼接
import re  # 正则匹配（用于 BM25 英文/数字词元提取与字符过滤）
from typing import Dict, List, Optional, Tuple  # 类型注解
import uuid  # 强类型 UUID，用于租户/资源主键标识与防注入

# --- 第三方框架依赖 ---
from fastapi import UploadFile  # FastAPI 异步上传文件对象
from sqlalchemy import func, select  # SQLAlchemy 2.0 查询构造器与聚合函数（如 COUNT）
from sqlalchemy.exc import IntegrityError  # 捕获数据库唯一约束/完整性冲突异常
from sqlalchemy.orm import Session, sessionmaker  # 同步数据库会话与会话工厂（供后台线程独立建会话）

# --- 项目内部模块 ---
from app.core.config import Settings, get_settings  # 全局配置项（上传目录、大小限制、分块参数等）
from app.core.exceptions import AppException, NotFoundException  # 统一业务异常（自动映射 HTTP 状态码）
from app.infra.embedding_client import EmbeddingService, get_embedding_service  # 向量化与 Rerank 客户端
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store  # 统一多租户 Milvus 向量存储适配器
from app.models.base import utc_now  # 统一的 UTC 时间戳生成函数
from app.models.knowledge import Document, DocumentChunk, KnowledgeBase  # 知识库相关 ORM 模型
from app.schemas.knowledge import (  # Pydantic v2 请求/响应数据契约
    ChunkInfo,
    DocumentChunksResponse,
    DocumentResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
    KnowledgeBaseWithDocuments,
    RAGChunkHit,
    RAGRetrieveRequest,
    RAGRetrieveResponse,
)
from app.utils.document_parser import extract_text_from_file  # 多格式本地文档正文解析器
from app.utils.file_utils import save_upload_file_stream  # 上传文件流式校验与安全落盘工具
from app.utils.identifiers import parse_uuid_or_400  # 字符串 UUID 安全解析（非法格式直接返回 400）
from app.utils.text_utils import estimate_token_count, split_text_semantically  # Token 估算与递归语义分块

# 专属日志记录器，便于在日志系统中按 "app.rag" 过滤知识库与检索链路日志
logger = logging.getLogger("app.rag")

# RRF（倒数秩融合，Reciprocal Rank Fusion）平滑常数 k，学术与工程界通用经验值为 60：
# 公式为 1 / (k + rank)，增大 k 可以平滑头部排名（如第 1 名与第 2 名）之间的分差，
# 防止单一路召回结果过度主导排序，从而更平衡地融合向量语义路与 BM25 词法路。
RRF_K = 60


# ==================== 数据模型 -> 响应 Schema 转换 ====================
# 将 SQLAlchemy ORM 对象转换为 Pydantic 响应对象：
# 1. 隔离数据库内部字段、敏感信息（如服务器本地 file_path、内部 user_id）及 ORM 关联对象，只暴露前端所需字段；
# 2. 将 uuid.UUID 主键/外键显式序列化为 str，确保 JSON 契约稳定。

def to_kb_response(kb: KnowledgeBase, doc_count: Optional[int] = None) -> KnowledgeBaseResponse:
    """将 KnowledgeBase ORM 实例转换为前端摘要响应 Schema。

    Args:
        kb: 知识库 ORM 对象。
        doc_count: 可选的实时聚合文档数。传入时优先使用该值，以消除表中冗余计数
            字段 `document_count` 可能出现的并发漂移；未传时回退至 ORM 字段值。
    """
    actual_count = kb.document_count if doc_count is None else doc_count
    return KnowledgeBaseResponse(
        id=str(kb.id),
        name=kb.name,
        description=kb.description,
        # 空值兜底为 0 并强转 int，保证响应契约字段类型严格一致
        document_count=int(actual_count or 0),
        created_at=kb.created_at,
        updated_at=kb.updated_at,
    )


def to_doc_response(doc: Document) -> DocumentResponse:
    """将 Document ORM 实例转换为文档元数据响应 Schema（隐藏本地物理路径 `file_path`）。"""
    return DocumentResponse(
        id=str(doc.id),
        knowledge_base_id=str(doc.knowledge_base_id),
        filename=doc.filename,
        file_type=doc.file_type,
        file_size=doc.file_size,
        status=doc.status,
        # 切片数量空值兜底为 0
        chunk_count=int(doc.chunk_count or 0),
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


# ==================== 知识库与文档生命周期管理 ====================

def get_owned_kb_or_404(db: Session, kb_id: str | uuid.UUID, user_id: uuid.UUID) -> KnowledgeBase:
    """校验知识库存在且归属于指定用户，否则抛出 404（非法 UUID 格式抛出 400）。

    安全设计：查询条件同时绑定 `KnowledgeBase.id` 与 `KnowledgeBase.user_id`，
    对他人的知识库统一返回 404 而非 403，避免向恶意调用方泄露该 ID 是否真实存在。
    """
    # 如果传入的已是 UUID 对象则直接使用；如果是字符串，则先做格式校验并转换（非法直接抛 400）
    kb_uuid = kb_id if isinstance(kb_id, uuid.UUID) else parse_uuid_or_400(kb_id, "知识库ID")
    # 构建带租户隔离条件的查询语句
    stmt = select(KnowledgeBase).where(
        KnowledgeBase.id == kb_uuid,
        KnowledgeBase.user_id == user_id,  # 实现了数据所有权校验，防止用户通过修改知识库 ID 越权访问其他用户的数据
    )
    # scalar_one_or_none()：期待最多命中 1 条记录，命中则返回 ORM 对象，未命中返回 None（多于 1 条抛异常）
    kb = db.execute(stmt).scalar_one_or_none()
    if kb is None:
        raise NotFoundException("知识库不存在")
    return kb


def get_owned_doc_or_404(
    db: Session,
    kb_id: str | uuid.UUID,
    doc_id: str | uuid.UUID,
    user_id: uuid.UUID,
) -> Tuple[KnowledgeBase, Document]:
    """双重校验知识库与文档的归属关系，返回 `(知识库对象, 文档对象)`。

    1. 先复用 `get_owned_kb_or_404` 确保目标知识库归属当前用户；
    2. 再校验文档存在且确实隶属于该知识库，防止跨知识库拼接 doc_id 越权操作。
    """
    kb = get_owned_kb_or_404(db, kb_id, user_id)
    doc_uuid = doc_id if isinstance(doc_id, uuid.UUID) else parse_uuid_or_400(doc_id, "文档ID")
    stmt = select(Document).where(
        Document.id == doc_uuid,
        Document.knowledge_base_id == kb.id,
    )
    doc = db.execute(stmt).scalar_one_or_none()
    if doc is None:
        raise NotFoundException("文档不存在")
    return kb, doc


def list_user_knowledge_bases(db: Session, user_id: uuid.UUID) -> List[KnowledgeBaseResponse]:
    """单条聚合 SQL 查询用户全部知识库及真实文档数（零 N+1，彻底消除计数漂移）"""
    stmt = (
        # 同时查询知识库主体与聚合统计列（按主键/文档 ID 计数并命名为 real_doc_count）
        select(KnowledgeBase, func.count(Document.id).label("real_doc_count"))
        # LEFT OUTER JOIN：确保即使某个知识库下尚无任何文档（0 篇），也会保留在结果集中而非被过滤掉
        .outerjoin(Document, Document.knowledge_base_id == KnowledgeBase.id)
        # 多租户隔离：仅查询当前登录用户的知识库
        .where(KnowledgeBase.user_id == user_id)
        # 按知识库主键分组，配合 func.count(Document.id) 计算每个库的真实文档数（NULL 不计入，空库为 0）
        .group_by(KnowledgeBase.id)
        # 按最近更新时间倒序排列，最近活跃的知识库排在最前面
        .order_by(KnowledgeBase.updated_at.desc())
    )
    # rows 中每个元素为 (KnowledgeBase 实例, real_doc_count 整数) 二元组
    rows = db.execute(stmt).all()
    return [to_kb_response(kb, count) for kb, count in rows]


def create_user_knowledge_base(
    db: Session,
    user_id: uuid.UUID,
    data: KnowledgeBaseCreate,
) -> KnowledgeBaseResponse:
    """为当前用户创建新知识库（采用“应用层查重 + 数据库联合唯一约束”双层并发防护）。"""
    # 第一层防线：应用层预检同一用户下是否已存在同名知识库，快速返回友好业务错误
    dup_stmt = select(KnowledgeBase).where(
        KnowledgeBase.user_id == user_id,
        KnowledgeBase.name == data.name,
    )
    if db.execute(dup_stmt).scalar_one_or_none() is not None:
        raise AppException("已存在同名知识库", status_code=400, code="KB_NAME_EXISTS")

    # 构造新知识库 ORM 对象，初始文档计数为 0
    kb = KnowledgeBase(
        user_id=user_id,
        name=data.name,
        description=data.description,
        document_count=0,
    )
    db.add(kb)
    try:
        db.commit()
    except IntegrityError:
        # 第二层防线：高并发下两个同名创建请求可能同时通过上方 SELECT 查重，
        # 此时依赖数据库表上的 (user_id, name) 联合唯一约束 uq_knowledge_bases_user_name 兜底拦截，
        # 必须先 rollback() 清理当前失效事务，再转化为统一 400 业务异常返回。
        db.rollback()
        raise AppException("已存在同名知识库", status_code=400, code="KB_NAME_EXISTS")
    # 回读数据库生成的字段（如默认主键 id、created_at、updated_at 等）
    db.refresh(kb)
    return to_kb_response(kb, 0)


def get_knowledge_base_detail(
    db: Session,
    kb_id: str,
    user_id: uuid.UUID,
) -> KnowledgeBaseWithDocuments:
    """获取单个知识库的完整详情及其文档列表（文档按创建时间倒序）。"""
    # 校验归属权限
    kb = get_owned_kb_or_404(db, kb_id, user_id)
    # 单独查询该知识库下的文档列表，按创建时间倒序（最新上传在前）
    doc_stmt = (
        select(Document)
        .where(Document.knowledge_base_id == kb.id)
        .order_by(Document.created_at.desc())
    )
    docs = list(db.execute(doc_stmt).scalars().all())
    return KnowledgeBaseWithDocuments(
        id=str(kb.id),
        name=kb.name,
        description=kb.description,
        # 直接使用本次查出的真实文档列表长度 len(docs)，避免冗余计数漂移
        document_count=len(docs),
        created_at=kb.created_at,
        updated_at=kb.updated_at,
        documents=[to_doc_response(d) for d in docs],
    )


def update_user_knowledge_base(
    db: Session,
    kb_id: str,
    user_id: uuid.UUID,
    data: KnowledgeBaseUpdate,
) -> KnowledgeBaseResponse:
    """
    修改知识库名称或描述（支持部分更新：`None` 表示不修改对应字段）。
    得益于统一集合 + UUID 标量过滤架构，重命名知识库无需迁移任何 Milvus 向量，所有历史切片 100% 保持有效！
    """
    kb = get_owned_kb_or_404(db, kb_id, user_id)

    # 仅在调用方传入了新名称且与当前名称不同时，才执行同名冲突校验并更新
    if data.name is not None and data.name != kb.name:
        dup_stmt = select(KnowledgeBase).where(
            KnowledgeBase.user_id == user_id,
            KnowledgeBase.name == data.name,
            KnowledgeBase.id != kb.id,  # 排除知识库自身 ID，防止与自己冲突
        )
        if db.execute(dup_stmt).scalar_one_or_none() is not None:
            raise AppException("已存在同名知识库", status_code=400, code="KB_NAME_EXISTS")
        kb.name = data.name

    # 描述字段同样采用部分更新语义（传入 "" 空字符串时会清空描述，传入 None 则保留原值）
    if data.description is not None:
        kb.description = data.description

    kb.updated_at = utc_now()
    db.add(kb)
    try:
        db.commit()
    except IntegrityError:
         # 并发重命名冲突兜底回滚
        db.rollback()
        raise AppException("已存在同名知识库", status_code=400, code="KB_NAME_EXISTS")
    db.refresh(kb)

    # 提交后实时聚合统计该知识库的真实文档数，确保返回字段准确 
    doc_count = db.execute(
        select(func.count(Document.id)).where(Document.knowledge_base_id == kb.id)
    ).scalar() or 0
    return to_kb_response(kb, doc_count)


def delete_user_knowledge_base(
    db: Session,
    kb_id: str,
    user_id: uuid.UUID,
    milvus_store: Optional[MilvusVectorStore] = None,
) -> None:
    """删除知识库：按“磁盘物理文件 -> PostgreSQL 记录级联 -> Milvus 向量”三端顺序彻底清理，杜绝幽灵切片。"""
    kb = get_owned_kb_or_404(db, kb_id, user_id)
    # 1. 先清理磁盘上保存的所有原始上传文件（必须在 db.delete(kb) 级联删除文档元数据之前获取文件路径）
    for doc in kb.documents:
        if doc.file_path and os.path.exists(doc.file_path):
            try:
                os.remove(doc.file_path)
            except OSError:
                # 物理文件已丢失或无权限删除时静默容错，不阻断数据库与向量库主流程清理
                pass

    # 提前暂存 UUID：ORM 对象在 commit() 后会过期，直接访问 kb.id 会触发额外 SQL 刷新甚至报错
    target_kb_id = kb.id
    # 2. 删除 PostgreSQL 中的知识库主记录（触发 ORM cascade="all, delete-orphan" 及外键 ON DELETE CASCADE，
    #    自动级联删除关联的 documents 与 document_chunks 行）
    db.delete(kb)
    db.commit()

    # 3. 清理 Milvus 中该知识库下的全部向量（放在 PG commit 之后，避免 PG 回滚导致向量被误删）
    store = milvus_store or get_milvus_store()
    store.delete_by_kb_id(target_kb_id)


async def save_kb_document_upload(
    db: Session,
    kb_id: str,
    upload_file: UploadFile,
    user_id: uuid.UUID,
    settings: Optional[Settings] = None,
) -> Document:
    """异步流式接收上传文档、校验大小与扩展名，并写入 `pending` 状态记录以便接口快速返回。

    采用 `async def` 配合流式分块写盘，避免将大文件一次性读入内存导致 OOM；
    解析、分块、向量化等 CPU/IO 密集型步骤由路由层通过 `BackgroundTasks` 调度至
    `process_kb_document_task` 在工作线程池异步执行。
    """
    cfg = settings or get_settings()
    # 先校验目标知识库归属权，防止向他人知识库恶意上传文件
    kb = get_owned_kb_or_404(db, kb_id, user_id)

    # 按知识库 UUID 划分独立存储子目录，实现磁盘文件物理隔离，避免不同库同名文件冲突
    storage_dir = Path(cfg.knowledge_upload_dir) / str(kb.id)
    # 流式落盘并执行安全文件名消毒、扩展名白名单校验、大小上限检查
    safe_name, file_type, dest_path, written_bytes = await save_upload_file_stream(
        upload_file=upload_file,
        dest_dir=storage_dir,
        max_size_mb=cfg.max_upload_size_mb,
    )

    # 写入初始文档元数据，状态机起点为 "pending"（待后台解析）
    doc = Document(
        knowledge_base_id=kb.id,
        user_id=user_id,
        filename=safe_name,
        file_type=file_type,
        file_size=written_bytes,
        file_path=str(dest_path),
        status="pending",
        chunk_count=0,
    )
    db.add(doc)
    # 同步递增知识库冗余文档计数并刷新更新时间（保证列表页最近活跃排序及时置顶）
    kb.document_count = (kb.document_count or 0) + 1
    kb.updated_at = utc_now()
    db.add(kb)
    db.commit()
    db.refresh(doc)
    return doc


def process_kb_document_task(
    document_id: uuid.UUID,
    session_factory: sessionmaker[Session],
    settings: Optional[Settings] = None,
    embedding_service: Optional[EmbeddingService] = None,
    milvus_store: Optional[MilvusVectorStore] = None,
) -> None:
    """
    后台线程池任务（同步 `def`，绝不阻塞主事件循环！）：
    1. 本地提取多格式文档正文；
    2. 递归语义分块 (`split_text_semantically`)；
    3. 切片落库 PostgreSQL (`document_chunks`) 作为持久化真相源；
    4. 若配置了 Embedding + Milvus，则批量向量化并同步写入隔离集合 `rebuild_knowledge_chunks`。

    并发与事务说明：
    - 必须声明为普通同步 `def` 而非 `async def`：FastAPI 会将同步后台任务放入工作线程池执行，
      避免 PDF 解析、正则切词与同步 Embedding HTTP 调用卡死 asyncio 主事件循环。
    - 必须传入 `session_factory` 而非复用请求级 `Session`：请求响应返回后依赖注入的会话即会关闭，
      后台线程必须自行开启并管理独立的数据库会话与事务生命周期。
    - 状态机流转：`pending` -> `processing` -> `completed` / `failed`。
    """
    cfg = settings or get_settings()
    embed_svc = embedding_service or get_embedding_service()
    vec_store = milvus_store or get_milvus_store()

    # 使用上下文管理器创建并自动回收后台任务专属数据库会话
    with session_factory() as db:
        doc = db.get(Document, document_id)
        if doc is None:
            # 防御性检查：若文档在后台任务启动前已被用户删除，直接安全退出
            return

        # 先独立提交 "processing" 状态，让前端轮询能够立即看到“解析中”进度
        doc.status = "processing"
        db.commit()

        try:
            # 校验待解析物理文件仍然存在（防止磁盘被手动清理或写入失败）
            if not doc.file_path or not os.path.exists(doc.file_path):
                raise FileNotFoundError(f"待解析文件不存在: {doc.file_path}")

            # 阶段 1：按扩展名自动分发解析器（PDF / Word / Excel / MD / TXT / CSV），提取全文
            full_text = extract_text_from_file(doc.file_path, doc.filename)
            # 阶段 2：按配置的分块长度与重叠窗口执行递归语义切分（尽量保留段落/句子完整性）
            text_chunks = split_text_semantically(
                full_text,
                chunk_size=cfg.rag_chunk_size,
                chunk_overlap=cfg.rag_chunk_overlap,
            )
            if not text_chunks:
                raise ValueError("文档提取内容为空，未生成有效切片")

            # 阶段 3：构造并暂存 DocumentChunk ORM 行（先在当前事务中 add，保证 PG 为持久化真相源）
            chunk_rows: List[DocumentChunk] = []
            for idx, content in enumerate(text_chunks):
                row = DocumentChunk(
                    # 提前在应用层生成 UUID，确保 PG 主键与 Milvus 向量记录的 id 严格一致
                    id=uuid.uuid4(),
                    document_id=doc.id,
                    knowledge_base_id=doc.knowledge_base_id,
                    user_id=doc.user_id,
                    chunk_index=idx,
                    content=content,
                    token_count=estimate_token_count(content),
                    metadata_json={"filename": doc.filename},
                )
                db.add(row)
                chunk_rows.append(row)

            # 阶段 4：尝试批量生成向量并同步写入 Milvus
            # 优雅降级设计：embed_texts() 在未配置 Key 或 API 异常时内部返回 None；
            # insert_chunks() 在 Milvus 不可达时内部捕获异常跳过。因此均不会中断 PG 切片落库与 BM25 检索。
            vectors = embed_svc.embed_texts([c.content for c in chunk_rows])
            if vectors and len(vectors) == len(chunk_rows):
                milvus_records = [
                    {
                        "id": str(c.id),  # 与 PostgreSQL document_chunks.id 一一对应
                        "user_id": str(c.user_id),  # 多租户隔离过滤字段
                        "kb_id": str(c.knowledge_base_id),  # 知识库白名单过滤字段
                        "doc_id": str(c.document_id),  # 支持按文档精确清理向量
                        "filename": doc.filename,
                        "chunk_index": c.chunk_index,
                        "content": c.content,
                        "vector": vec,
                    }
                    for c, vec in zip(chunk_rows, vectors)
                ]
                vec_store.insert_chunks(milvus_records)

            # 全部阶段顺利完成，更新文档统计并置为 "completed"（清空历史错误信息）
            doc.chunk_count = len(chunk_rows)
            doc.status = "completed"
            doc.error_message = None
            doc.updated_at = utc_now()
        except Exception as exc:
            # 记录完整堆栈日志以便排障，并将文档状态置为 "failed" 同时保留错误原因供前端展示
            logger.exception("知识库文档后台入库失败 (doc_id=%s): %s", document_id, exc)
            doc.status = "failed"
            doc.error_message = str(exc)
            doc.updated_at = utc_now()

        # 统一提交最终状态（成功则切片与 "completed" 同事务提交；失败则写入 "failed" 与错误信息）
        db.add(doc)
        db.commit()


def list_kb_documents(db: Session, kb_id: str, user_id: uuid.UUID) -> List[DocumentResponse]:
    """查询指定知识库下的全部文档列表（按创建时间倒序排列）。"""
    kb = get_owned_kb_or_404(db, kb_id, user_id)
    stmt = (
        select(Document)
        .where(Document.knowledge_base_id == kb.id)
        .order_by(Document.created_at.desc())
    )
    docs = db.execute(stmt).scalars().all()
    return [to_doc_response(d) for d in docs]


def get_kb_document_chunks(
    db: Session,
    kb_id: str,
    doc_id: str,
    user_id: uuid.UUID,
) -> DocumentChunksResponse:
    """直接从 PostgreSQL `document_chunks` 索引读取切片，秒级稳定且无需依赖 Milvus 在线"""
    # 双重校验知识库与文档归属权
    _, doc = get_owned_doc_or_404(db, kb_id, doc_id, user_id)
    # 仅允许读取已完成解析入库的文档切片，避免展示半成品数据或误报“0 切片”
    if doc.status != "completed":
        raise AppException("文档尚未处理完成", status_code=400, code="DOCUMENT_NOT_READY")

    # 按 chunk_index 升序还原文档原始阅读顺序
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index.asc())
    )
    rows = list(db.execute(stmt).scalars().all())
    return DocumentChunksResponse(
        document_id=str(doc.id),
        filename=doc.filename,
        chunk_count=len(rows),
        chunks=[ChunkInfo(index=r.chunk_index, content=r.content) for r in rows],
    )


def delete_kb_document(
    db: Session,
    kb_id: str,
    doc_id: str,
    user_id: uuid.UUID,
    milvus_store: Optional[MilvusVectorStore] = None,
) -> None:
    """删除单个文档：同步删除磁盘原文件 + PG 文档与切片记录 + Milvus 向量，并校准知识库计数。"""
    kb, doc = get_owned_doc_or_404(db, kb_id, doc_id, user_id)
    # 1. 删除磁盘原始文件（文件缺失或 OS 异常时容错忽略）
    if doc.file_path and os.path.exists(doc.file_path):
        try:
            os.remove(doc.file_path)
        except OSError:
            pass

    # 提前保存 doc.id，防止 db.commit() 后对象过期
    target_doc_id = doc.id
    # 2. 删除 PG 文档记录（级联删除关联 document_chunks）并递减知识库计数（max(..., 0) 防止减为负数）
    db.delete(doc)
    kb.document_count = max((kb.document_count or 1) - 1, 0)
    kb.updated_at = utc_now()
    db.add(kb)
    db.commit()

    # 3. 同步清理 Milvus 中该文档对应的全部向量切片，杜绝已删文档仍被召回
    store = milvus_store or get_milvus_store()
    store.delete_by_doc_id(target_doc_id)


# ==================== 双路混合检索与 RRF 重排引擎 (Hybrid RAG) ====================

def tokenize_for_bm25(text: str) -> List[str]:
    """
    中英文混合搜索分词：
    优先使用 `jieba.lcut_for_search` 做细粒度中文切词，并叠加字母数字词元（如 2025、1200、IRR、W3），
    过滤纯空白与单标点符号。
    """
    if not text:
        return []
    # 统一转小写，确保英文词元（如 IRR/irr、ESG/esg）大小写不敏感匹配
    lowered = text.lower()
    tokens: List[str] = []
    try:
        # 延迟导入 jieba，避免未安装或启动阶段产生额外加载开销
        import jieba

        # 搜索引擎模式分词：在精确模式基础上对长词再次切分，显著提升 BM25 词法召回率
        for tok in jieba.lcut_for_search(lowered):
            cleaned = tok.strip()
            # 仅保留至少含有一个中文字符、英文字母或数字的词元，过滤纯标点与空白
            if cleaned and re.search(r"[\u4e00-\u9fffa-z0-9]", cleaned):
                tokens.append(cleaned)
    except ImportError:
        # 无 jieba 环境时的优雅降级方案：抽取连续中文片段，同时生成单字（unigram）和相邻双字（bigram）
        cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
        for run in cjk_runs:
            tokens.extend(list(run))
            if len(run) >= 2:
                tokens.extend(run[i : i + 2] for i in range(len(run) - 1))

    # 补充完整的英文/数字标识（支持带小数点的数字如 3.14、2025.1），防止关键型号、年份、指标值被分词器切碎
    for alnum in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", lowered):
        tokens.append(alnum)
    return tokens


def _run_bm25_search(
    db: Session,
    user_id: uuid.UUID,
    query: str,
    kb_uuids: Optional[List[uuid.UUID]],
    top_k: int,
) -> List[RAGChunkHit]:
    """
    在当前用户授权的 `DocumentChunk` 范围内执行标准 Okapi BM25 ($k_1=1.5, b=0.75$) 检索。

    算法公式拆解：
    - IDF(q) = ln(1 + (N - df(q) + 0.5) / (df(q) + 0.5))  # 平滑逆文档频率，恒为非负
    - score(D, Q) = Σ_q IDF(q) * [ f(q,D) * (k1 + 1) ] / [ f(q,D) + k1 * (1 - b + b * dl / avgdl) ]
      其中：
      - k1 = 1.5 控制词频饱和速率（同一词反复出现时得分边际递减）；
      - b  = 0.75 控制文档长度归一化强度（抑制超长切片因词多天然占优）。
    """
    # 若显式传入空知识库白名单，直接早退返回空结果，避免全库扫描
    if kb_uuids is not None and len(kb_uuids) == 0:
        return []

    # 阶段 1：联表拉取当前租户授权范围内的全部切片正文与所属文档文件名
    stmt = (
        select(DocumentChunk, Document.filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.user_id == user_id)
    )
    # 叠加知识库 ID 白名单过滤条件（None 表示检索该用户全部知识库）
    if kb_uuids is not None:
        stmt = stmt.where(DocumentChunk.knowledge_base_id.in_(kb_uuids))

    rows = db.execute(stmt).all()
    if not rows:
        return []

    # 阶段 2：对查询词分词
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    # 阶段 3：遍历候选切片，预计算词频 tf、文档长度 dl 以及查询词的文档频率 df
    n_docs = len(rows)  # 语料总切片数 N
    doc_term_freqs: List[Counter[str]] = []  # 每个切片对应的词频 Counter
    doc_lens: List[int] = []  # 每个切片分词后的 token 长度 dl
    df_counter: Counter[str] = Counter()  # 包含某个查询词的切片数量 df(q)

    unique_q_terms = set(query_tokens)  # 去重后的查询词集合，确保 df 对同一切片只计数 1 次
    for chunk_obj, filename in rows:
        # 将文件名也纳入检索域，搜报告标题或机构简称同样能命中！
        combined_tokens = tokenize_for_bm25(f"{filename} {chunk_obj.content}")
        tf = Counter(combined_tokens)
        doc_term_freqs.append(tf)
        # 长度下限保护为 1，防止极端空分词导致除零或 avgdl 为 0
        doc_lens.append(max(1, len(combined_tokens)))
        for q_term in unique_q_terms:
            if q_term in tf:
                df_counter[q_term] += 1

    # 平均切片长度 avgdl 及标准 Okapi BM25 超参数
    avgdl = sum(doc_lens) / n_docs
    k1 = 1.5  # 词频饱和参数（常用经验范围 1.2 ~ 2.0）
    b = 0.75  # 文档长度归一化系数（0 表示不惩罚长文档，1 表示完全按长度比例惩罚）

    # 阶段 4：逐切片累加 BM25 得分
    scored_hits: List[RAGChunkHit] = []
    query_lower = query.strip().lower()

    for idx, (chunk_obj, filename) in enumerate(rows):
        tf = doc_term_freqs[idx]
        dl = doc_lens[idx]
        score = 0.0
        for q_term in query_tokens:
            # 该查询词在当前切片中出现的频次 f(q, D)
            f = tf.get(q_term, 0)
            if f == 0:
                continue
            df = df_counter.get(q_term, 0)
            # Lucene/Okapi 平滑 IDF：外层加 1.0 确保高频词也不会出现负分
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            # 长度归一化分母
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((f * (k1 + 1.0)) / denom)

        # 精确子串短语命中加分（例如连续短语“2025年末在用公共充电桩”），弥补词袋模型丢失语序信息的不足
        if len(query_lower) >= 2 and query_lower in chunk_obj.content.lower():
            score += 1.5

        if score > 0:
            scored_hits.append(
                RAGChunkHit(
                    chunk_id=str(chunk_obj.id),
                    document_id=str(chunk_obj.document_id),
                    knowledge_base_id=str(chunk_obj.knowledge_base_id),
                    filename=filename,
                    chunk_index=chunk_obj.chunk_index,
                    content=chunk_obj.content,
                    score=round(score, 4),
                    bm25_score=round(score, 4),
                )
            )

    # 阶段 5：按最终得分降序排列，截断返回前 top_k 条候选
    scored_hits.sort(key=lambda h: h.score, reverse=True)
    return scored_hits[:top_k]


class HybridRAGService:
    """多租户双路混合检索与重排服务"""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        milvus_store: Optional[MilvusVectorStore] = None,
    ) -> None:
        # 支持依赖注入（方便单元测试替换 Mock 对象），未传时默认使用全局单例
        self.embedding_service = embedding_service or get_embedding_service()
        self.milvus_store = milvus_store or get_milvus_store()

    def retrieve(
        self,
        db: Session,
        user_id: uuid.UUID,
        request: RAGRetrieveRequest,
    ) -> RAGRetrieveResponse:
        """
        执行知识库检索，完整流水线分为 7 步：
        1. 校验并过滤用户请求的 `kb_ids`（仅允许访问属于该 `user_id` 的知识库，越权 ID 自动剔除）；
        2. 计算扩大后的粗排候选池大小 `recall_pool_k`；
        3. 按 `mode` 执行向量语义路召回（Embedding + Milvus）；
        4. 按 `mode` 执行 BM25 词法路召回（且 `vector` 路无结果时自动降级兜底）；
        5. 执行融合策略决策（双路 RRF 融合 / 单路直出 / BM25 降级）；
        6. 可选执行百炼 `gte-rerank` 交叉编码器精排（失败时保留上一步排序）；
        7. 截断返回最终 `top_k` 条切片。
        """
        # --- 步骤 1：多租户知识库授权白名单校验 ---
        # kb_uuids=None 表示不限制知识库（检索当前用户全部知识库）
        kb_uuids: Optional[List[uuid.UUID]] = None
        if request.kb_ids is not None:
            parsed_ids = [parse_uuid_or_400(kid, "知识库ID") for kid in request.kb_ids]
            # 显式传入空列表时，直接返回空结果集（mode_used="empty_kb_filter"）
            if not parsed_ids:
                return RAGRetrieveResponse(query=request.query, mode_used="empty_kb_filter", total=0, results=[])
            # 仅保留真正属于当前用户的知识库 ID，严防跨租户越权检索
            owned_stmt = select(KnowledgeBase.id).where(
                KnowledgeBase.user_id == user_id,
                KnowledgeBase.id.in_(parsed_ids),
            )
            kb_uuids = list(db.execute(owned_stmt).scalars().all())
            # 若传入的 ID 全部不属于当前用户（或已删除），直接返回空结果（mode_used="unauthorized_kb_filtered"）
            if not kb_uuids:
                return RAGRetrieveResponse(query=request.query, mode_used="unauthorized_kb_filtered", total=0, results=[])

        # --- 步骤 2：扩大粗排召回池 ---
        # 双路融合与后续 Rerank 精排需要更丰富的候选池，取 3 倍 top_k 与 15 的较大值
        recall_pool_k = max(request.top_k * 3, 15)

        # --- 步骤 3：向量语义路召回 (Dense Vector) ---
        vector_hits: List[RAGChunkHit] = []
        if request.mode in ("hybrid", "vector"):
            # 未配置 API Key 或接口异常时 embed_query() 返回 None，自动跳过向量路
            q_vec = self.embedding_service.embed_query(request.query)
            if q_vec:
                # 底层 search_chunks() 会基于 user_id 和 kb_ids 执行强类型标量过滤，异常时返回 []
                raw_vec_hits = self.milvus_store.search_chunks(
                    user_id=user_id,
                    query_vector=q_vec,
                    top_k=recall_pool_k,
                    kb_ids=kb_uuids,
                )
                vector_hits = [
                    RAGChunkHit(
                        chunk_id=h["chunk_id"],
                        document_id=h["document_id"],
                        knowledge_base_id=h["knowledge_base_id"],
                        filename=h["filename"],
                        chunk_index=h["chunk_index"],
                        content=h["content"],
                        score=round(h["score"], 4),
                        vector_score=round(h["score"], 4),
                    )
                    for h in raw_vec_hits
                ]

        # --- 步骤 4：BM25 词法路召回 (Sparse Okapi BM25) ---
        # 在 hybrid/bm25 模式下正常执行；在 vector 模式下若向量路为空（例如 Milvus/Embedding 不可用）也自动触发兜底
        bm25_hits: List[RAGChunkHit] = []
        if request.mode in ("hybrid", "bm25") or (request.mode == "vector" and not vector_hits):
            bm25_hits = _run_bm25_search(
                db=db,
                user_id=user_id,
                query=request.query,
                kb_uuids=kb_uuids,
                top_k=recall_pool_k,
            )

        # --- 步骤 5：双路结果融合决策 ---
        if vector_hits and bm25_hits and request.mode == "hybrid":
            # 双路均有命中：执行 RRF（倒数秩融合），按 1-based 排名累加 1 / (RRF_K + rank)
            mode_used = "hybrid_rrf"
            merged_map: Dict[str, RAGChunkHit] = {}  # 按 chunk_id 去重并保留各路原始得分
            rrf_scores: Dict[str, float] = {}  # 累加 RRF 综合分

            # 先计入向量路排名贡献
            for rank, hit in enumerate(vector_hits, start=1):
                merged_map[hit.chunk_id] = hit
                rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)

            # 再计入 BM25 路排名贡献；两路均命中的切片会合并保留 vector_score 与 bm25_score
            for rank, hit in enumerate(bm25_hits, start=1):
                if hit.chunk_id in merged_map:
                    merged_map[hit.chunk_id].bm25_score = hit.bm25_score
                else:
                    merged_map[hit.chunk_id] = hit
                rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)

            candidates = list(merged_map.values())
            for c in candidates:
                # 保留 6 位小数，避免 RRF 分数（量级约 0.01~0.03）因四舍五入过粗导致排序并列
                c.score = round(rrf_scores[c.chunk_id], 6)
            candidates.sort(key=lambda c: c.score, reverse=True)
        elif vector_hits:
            # 仅向量路有结果（纯 vector 模式或 BM25 无命中）
            mode_used = "vector"
            candidates = vector_hits
        else:
            # 仅 BM25 有结果（或双路均为空）：区分主动请求 bm25 与其他模式的自动降级
            mode_used = "bm25" if request.mode == "bm25" else "bm25_fallback"
            candidates = bm25_hits

        # --- 步骤 6：可选交叉编码器 Rerank 精排 ---
        # 仅在开启精排且候选数大于 1 时调用外部模型；不可用时 rerank() 返回 None，自动保留步骤 5 的排序
        if request.enable_rerank and len(candidates) > 1:
            reranked = self.embedding_service.rerank(
                query=request.query,
                documents=[c.content for c in candidates],
                top_n=request.top_k,
            )
            if reranked:
                mode_used = f"{mode_used}+rerank"
                refined: List[RAGChunkHit] = []
                for orig_idx, rel_score in reranked:
                    # 下标越界防御：避免外部接口返回异常 index 导致 IndexError
                    if 0 <= orig_idx < len(candidates):
                        item = candidates[orig_idx]
                        # 记录精排原始分，并以相关性分数覆盖最终 score
                        item.rerank_score = round(rel_score, 4)
                        item.score = round(rel_score, 4)
                        refined.append(item)
                candidates = refined

        # --- 步骤 7：按 top_k 截断并封装响应 ---
        final_results = candidates[: request.top_k]
        return RAGRetrieveResponse(
            query=request.query,
            mode_used=mode_used,
            total=len(final_results),
            results=final_results,
        )


# 模块级懒加载单例缓存，避免重复实例化服务适配器对象
_hybrid_rag_service: Optional[HybridRAGService] = None


def get_hybrid_rag_service() -> HybridRAGService:
    """获取 `HybridRAGService` 全局懒加载单例。"""
    global _hybrid_rag_service
    if _hybrid_rag_service is None:
        _hybrid_rag_service = HybridRAGService()
    return _hybrid_rag_service
