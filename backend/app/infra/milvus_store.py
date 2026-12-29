"""
统一多租户隔离的 Milvus 向量存储适配器 (MilvusVectorStore)

彻底修复原项目 `milvus_service.py` 的三大架构硬伤：
1. 告别用知识库中文名拼集合名 (`kb_新能源汽车研报` 直接导致 Milvus 报错崩溃 & 重命名丢数据 & 同名跨用户串库)：
   统一采用单集合 `rebuild_knowledge_chunks` + 强类型标量过滤 (`user_id`, `kb_id`, `doc_id`)！
2. 懒加载连接 + 超时保护：绝不在 import 或初始化时因 Milvus 未启动而拖垮整个后端进程；
3. 完整的删除闭环：提供 `delete_by_doc_id` 与 `delete_by_kb_id`，删文档/删知识库同步清理向量，杜绝“幽灵切片”。
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from app.core.config import Settings, get_settings

logger = logging.getLogger("app.milvus")


def _validate_uuid_str(val: str | uuid.UUID) -> str:
    """严格校验 UUID 格式，从根源杜绝 Milvus 布尔过滤表达式注入"""
    return str(val if isinstance(val, uuid.UUID) else uuid.UUID(str(val)))


class MilvusVectorStore:
    """高可用多租户知识库向量存储封装"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def collection_name(self) -> str:
        return f"{self.settings.milvus_collection_prefix}knowledge_chunks"

    @property
    def attachment_collection_name(self) -> str:
        """会话级临时附件专用向量集合（与正式知识库物理隔离，杜绝跨源串库污染）"""
        return f"{self.settings.milvus_collection_prefix}attachment_chunks"

    def _connect(self) -> None:
        from pymilvus import connections

        connections.connect(
            alias="default",
            host=self.settings.milvus_host,
            port=str(self.settings.milvus_port),
            timeout=2.0,
        )

    def _ensure_collection(self):
        from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

        self._connect()
        if utility.has_collection(self.collection_name):
            col = Collection(self.collection_name)
            col.load()
            return col

        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="kb_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.settings.embedding_dim),
        ]
        schema = CollectionSchema(fields=fields, description="Unified multi-tenant knowledge chunks")
        col = Collection(name=self.collection_name, schema=schema)
        col.create_index(
            field_name="vector",
            index_params={
                "metric_type": "COSINE",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128},
            },
        )
        col.load()
        logger.info("已自动创建并加载隔离向量集合: %s", self.collection_name)
        return col

    def insert_chunks(self, records: List[Dict[str, Any]]) -> int:
        """
        批量写入文档切片向量。
        每条 record 需包含: id, user_id, kb_id, doc_id, filename, chunk_index, content, vector
        """
        if not records:
            return 0
        try:
            col = self._ensure_collection()
            data = [
                [_validate_uuid_str(r["id"]) for r in records],
                [_validate_uuid_str(r["user_id"]) for r in records],
                [_validate_uuid_str(r["kb_id"]) for r in records],
                [_validate_uuid_str(r["doc_id"]) for r in records],
                [str(r["filename"])[:512] for r in records],
                [int(r["chunk_index"]) for r in records],
                [str(r["content"])[:65535] for r in records],
                [r["vector"] for r in records],
            ]
            col.insert(data)
            col.flush()
            return len(records)
        except Exception as exc:
            logger.warning("Milvus 写入切片向量跳过（切片已持久化至 PG）: %s", exc)
            return 0

    def search_chunks(
        self,
        user_id: str | uuid.UUID,
        query_vector: List[float],
        top_k: int = 10,
        kb_ids: Optional[List[str | uuid.UUID]] = None,
    ) -> List[Dict[str, Any]]:
        """按租户与授权知识库白名单执行向量相似度检索"""
        try:
            from pymilvus import Collection, utility

            self._connect()
            if not utility.has_collection(self.collection_name):
                return []

            safe_user = _validate_uuid_str(user_id)
            clauses = [f'user_id == "{safe_user}"']
            if kb_ids is not None:
                if len(kb_ids) == 0:
                    return []
                quoted_kbs = ", ".join(f'"{_validate_uuid_str(kid)}"' for kid in kb_ids)
                clauses.append(f"kb_id in [{quoted_kbs}]")

            expr = " and ".join(clauses)
            col = Collection(self.collection_name)
            col.load()

            results = col.search(
                data=[query_vector],
                anns_field="vector",
                param={"metric_type": "COSINE", "params": {"nprobe": 16}},
                limit=top_k,
                expr=expr,
                output_fields=["id", "kb_id", "doc_id", "filename", "chunk_index", "content"],
            )

            hits_out: List[Dict[str, Any]] = []
            for hits in results:
                for hit in hits:
                    hits_out.append(
                        {
                            "chunk_id": str(hit.entity.get("id")),
                            "knowledge_base_id": str(hit.entity.get("kb_id")),
                            "document_id": str(hit.entity.get("doc_id")),
                            "filename": str(hit.entity.get("filename")),
                            "chunk_index": int(hit.entity.get("chunk_index", 0)),
                            "content": str(hit.entity.get("content", "")),
                            "score": float(hit.score),
                        }
                    )
            return hits_out
        except Exception as exc:
            logger.warning("Milvus 向量检索不可用，自动降级至 BM25 词法路: %s", exc)
            return []

    def delete_by_doc_id(self, doc_id: str | uuid.UUID) -> bool:
        """按文档 UUID 清理向量切片"""
        try:
            from pymilvus import Collection, utility

            self._connect()
            if not utility.has_collection(self.collection_name):
                return True
            safe_doc = _validate_uuid_str(doc_id)
            col = Collection(self.collection_name)
            col.delete(f'doc_id == "{safe_doc}"')
            return True
        except Exception as exc:
            logger.warning("清理文档 Milvus 向量跳过 (doc_id=%s): %s", doc_id, exc)
            return False

    def delete_by_kb_id(self, kb_id: str | uuid.UUID) -> bool:
        """按知识库 UUID 批量清理该库下全部向量切片"""
        try:
            from pymilvus import Collection, utility

            self._connect()
            if not utility.has_collection(self.collection_name):
                return True
            safe_kb = _validate_uuid_str(kb_id)
            col = Collection(self.collection_name)
            col.delete(f'kb_id == "{safe_kb}"')
            return True
        except Exception as exc:
            logger.warning("清理知识库 Milvus 向量跳过 (kb_id=%s): %s", kb_id, exc)
            return False

    # ==================== 会话级临时附件向量存储 (隔离集合) ====================

    def _ensure_attachment_collection(self):
        from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

        self._connect()
        if utility.has_collection(self.attachment_collection_name):
            col = Collection(self.attachment_collection_name)
            col.load()
            return col

        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="attachment_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.settings.embedding_dim),
        ]
        schema = CollectionSchema(fields=fields, description="Session-scoped temporary attachment chunks")
        col = Collection(name=self.attachment_collection_name, schema=schema)
        col.create_index(
            field_name="vector",
            index_params={
                "metric_type": "COSINE",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128},
            },
        )
        col.load()
        logger.info("已自动创建并加载临时附件向量集合: %s", self.attachment_collection_name)
        return col

    def insert_attachment_chunks(self, records: List[Dict[str, Any]]) -> int:
        """
        批量写入会话级临时附件切片向量。
        每条 record 需包含: id, user_id, session_id, attachment_id, filename, chunk_index, content, vector
        """
        if not records:
            return 0
        try:
            col = self._ensure_attachment_collection()
            data = [
                [_validate_uuid_str(r["id"]) for r in records],
                [_validate_uuid_str(r["user_id"]) for r in records],
                [_validate_uuid_str(r["session_id"]) for r in records],
                [_validate_uuid_str(r["attachment_id"]) for r in records],
                [str(r["filename"])[:512] for r in records],
                [int(r["chunk_index"]) for r in records],
                [str(r["content"])[:65535] for r in records],
                [r["vector"] for r in records],
            ]
            col.insert(data)
            col.flush()
            return len(records)
        except Exception as exc:
            logger.warning("Milvus 写入临时附件切片向量跳过（切片已持久化至 PG）: %s", exc)
            return 0

    def search_attachment_chunks(
        self,
        user_id: str | uuid.UUID,
        query_vector: List[float],
        attachment_ids: List[str | uuid.UUID],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """按租户与指定附件 ID 白名单执行向量相似度检索"""
        if not attachment_ids:
            return []
        try:
            from pymilvus import Collection, utility

            self._connect()
            if not utility.has_collection(self.attachment_collection_name):
                return []

            safe_user = _validate_uuid_str(user_id)
            quoted_atts = ", ".join(f'"{_validate_uuid_str(aid)}"' for aid in attachment_ids)
            expr = f'user_id == "{safe_user}" and attachment_id in [{quoted_atts}]'

            col = Collection(self.attachment_collection_name)
            col.load()

            results = col.search(
                data=[query_vector],
                anns_field="vector",
                param={"metric_type": "COSINE", "params": {"nprobe": 16}},
                limit=top_k,
                expr=expr,
                output_fields=["id", "session_id", "attachment_id", "filename", "chunk_index", "content"],
            )

            hits_out: List[Dict[str, Any]] = []
            for hits in results:
                for hit in hits:
                    hits_out.append(
                        {
                            "chunk_id": str(hit.entity.get("id")),
                            "session_id": str(hit.entity.get("session_id")),
                            "attachment_id": str(hit.entity.get("attachment_id")),
                            "filename": str(hit.entity.get("filename")),
                            "chunk_index": int(hit.entity.get("chunk_index", 0)),
                            "content": str(hit.entity.get("content", "")),
                            "score": float(hit.score),
                        }
                    )
            return hits_out
        except Exception as exc:
            logger.warning("临时附件 Milvus 向量检索不可用，自动降级至 BM25 词法路: %s", exc)
            return []

    def delete_by_attachment_id(self, attachment_id: str | uuid.UUID) -> bool:
        """按附件 UUID 清理临时附件向量切片"""
        try:
            from pymilvus import Collection, utility

            self._connect()
            if not utility.has_collection(self.attachment_collection_name):
                return True
            safe_att = _validate_uuid_str(attachment_id)
            col = Collection(self.attachment_collection_name)
            col.delete(f'attachment_id == "{safe_att}"')
            return True
        except Exception as exc:
            logger.warning("清理附件 Milvus 向量跳过 (attachment_id=%s): %s", attachment_id, exc)
            return False

    def delete_attachments_by_session_id(self, session_id: str | uuid.UUID) -> bool:
        """按会话 UUID 批量清理该会话下全部临时附件向量切片"""
        try:
            from pymilvus import Collection, utility

            self._connect()
            if not utility.has_collection(self.attachment_collection_name):
                return True
            safe_sess = _validate_uuid_str(session_id)
            col = Collection(self.attachment_collection_name)
            col.delete(f'session_id == "{safe_sess}"')
            return True
        except Exception as exc:
            logger.warning("清理会话附件 Milvus 向量跳过 (session_id=%s): %s", session_id, exc)
            return False

    def check_health(self) -> Tuple[bool, float, str]:
        """探测 Milvus 连通性与延迟"""
        start = time.perf_counter()
        try:
            from pymilvus import utility

            self._connect()
            _ = utility.list_collections()
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return True, latency_ms, "connected"
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return False, latency_ms, str(exc)


_milvus_store: Optional[MilvusVectorStore] = None


def get_milvus_store() -> MilvusVectorStore:
    global _milvus_store
    if _milvus_store is None:
        _milvus_store = MilvusVectorStore()
    return _milvus_store
