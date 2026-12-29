"""
知识库管理与混合检索 RAG 路由 (/knowledge-bases/*)

端点清单（100% 对齐现有前端 `frontend/src/api/knowledge.ts` 并新增混合检索调试端点）：
- GET    /knowledge-bases                              -> 获取当前用户知识库列表（单次聚合 SQL，零 N+1）
- POST   /knowledge-bases                              -> 创建新知识库（天然支持中文名与特殊字符）
- POST   /knowledge-bases/retrieve                     -> 执行双路混合检索 (Vector + BM25 + RRF + Rerank)
- GET    /knowledge-bases/{kb_id}                      -> 获取知识库详情（含文档列表）
- PUT    /knowledge-bases/{kb_id}                      -> 修改知识库名称/描述（不破坏任何向量索引）
- DELETE /knowledge-bases/{kb_id}                      -> 删除知识库（同步清理物理文件、Milvus 向量与 PG 切片）
- POST   /knowledge-bases/{kb_id}/documents            -> 上传文档并在后台线程池切片入库
- GET    /knowledge-bases/{kb_id}/documents            -> 获取知识库文档列表（前端轮询状态使用）
- GET    /knowledge-bases/{kb_id}/documents/{doc_id}/chunks -> 查看文档切片列表（前端 ChunksDrawer 使用）
- DELETE /knowledge-bases/{kb_id}/documents/{doc_id}   -> 删除单个文档及其全部切片与向量
"""

from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, File, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.infra.database import get_db, get_session_factory
from app.core.deps import get_current_user_required
from app.models.user import User
from app.schemas.knowledge import (
    DocumentChunksResponse,
    DocumentResponse,
    DocumentUploadResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
    KnowledgeBaseWithDocuments,
    RAGRetrieveRequest,
    RAGRetrieveResponse,
)
from app.infra.embedding_client import EmbeddingService, get_embedding_service
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store
from app.services.rag_service import (
    HybridRAGService,
    create_user_knowledge_base,
    delete_kb_document,
    delete_user_knowledge_base,
    get_hybrid_rag_service,
    get_kb_document_chunks,
    get_knowledge_base_detail,
    list_kb_documents,
    list_user_knowledge_bases,
    process_kb_document_task,
    save_kb_document_upload,
    update_user_knowledge_base,
)

router = APIRouter(prefix="/knowledge-bases", tags=["Knowledge Bases & RAG"])


@router.get("", response_model=List[KnowledgeBaseResponse])
async def get_knowledge_bases(
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> List[KnowledgeBaseResponse]:
    return list_user_knowledge_bases(db=db, user_id=current_user.id)


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
async def create_knowledge_base(
    kb_data: KnowledgeBaseCreate,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    return create_user_knowledge_base(db=db, user_id=current_user.id, data=kb_data)


@router.post("/retrieve", response_model=RAGRetrieveResponse)
async def retrieve_from_knowledge_bases(
    request: RAGRetrieveRequest,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    rag_service: HybridRAGService = Depends(get_hybrid_rag_service),
) -> RAGRetrieveResponse:
    """支持 `kb_ids` 授权过滤的双路混合检索 (Vector + BM25 + RRF + Rerank)"""
    return rag_service.retrieve(db=db, user_id=current_user.id, request=request)


@router.get("/{kb_id}", response_model=KnowledgeBaseWithDocuments)
async def get_knowledge_base(
    kb_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> KnowledgeBaseWithDocuments:
    return get_knowledge_base_detail(db=db, kb_id=kb_id, user_id=current_user.id)


@router.put("/{kb_id}", response_model=KnowledgeBaseResponse)
async def update_knowledge_base(
    kb_id: str,
    kb_data: KnowledgeBaseUpdate,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    return update_user_knowledge_base(db=db, kb_id=kb_id, user_id=current_user.id, data=kb_data)


@router.delete("/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_base(
    kb_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    milvus_store: MilvusVectorStore = Depends(get_milvus_store),
) -> Response:
    delete_user_knowledge_base(
        db=db,
        kb_id=kb_id,
        user_id=current_user.id,
        milvus_store=milvus_store,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{kb_id}/documents", response_model=DocumentUploadResponse)
async def upload_document_to_kb(
    kb_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    milvus_store: MilvusVectorStore = Depends(get_milvus_store),
) -> DocumentUploadResponse:
    doc = await save_kb_document_upload(
        db=db,
        kb_id=kb_id,
        upload_file=file,
        user_id=current_user.id,
    )
    background_tasks.add_task(
        process_kb_document_task,
        doc.id,
        get_session_factory(),
        None,
        embedding_service,
        milvus_store,
    )
    return DocumentUploadResponse(
        status="success",
        id=str(doc.id),
        filename=doc.filename,
        process_status="pending",
        message="文档已上传，正在后台解析与切片入库",
    )


@router.get("/{kb_id}/documents", response_model=List[DocumentResponse])
async def get_documents_in_kb(
    kb_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> List[DocumentResponse]:
    return list_kb_documents(db=db, kb_id=kb_id, user_id=current_user.id)


@router.get("/{kb_id}/documents/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
    kb_id: str,
    doc_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
) -> DocumentChunksResponse:
    return get_kb_document_chunks(db=db, kb_id=kb_id, doc_id=doc_id, user_id=current_user.id)


@router.delete("/{kb_id}/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document_in_kb(
    kb_id: str,
    doc_id: str,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db),
    milvus_store: MilvusVectorStore = Depends(get_milvus_store),
) -> Response:
    delete_kb_document(
        db=db,
        kb_id=kb_id,
        doc_id=doc_id,
        user_id=current_user.id,
        milvus_store=milvus_store,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
