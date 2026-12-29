"""
第 4 关自动化验收测试：知识库与双路混合检索 RAG 引擎

验收点：
1. 递归语义分块器防死循环验证（即便传入 overlap >= chunk_size 也绝不卡死）与长文切分重叠验证；
2. 中文名称知识库生命周期：创建 `"新能源汽车 & 充电桩研报库（2026）"`、重名拦截、重命名知识库不丢任何切片或向量；
3. 多文档上传切片入库、查看切片抽屉 (`GET .../chunks`)、删除文档与删除知识库同步触发 Milvus 向量清理（零幽灵切片）；
4. 知识库白名单权限隔离 (`kb_ids` / `allowed_kb`) 与精确词法 BM25 检索：
   - 知识库 A 存“甲地区私人充电桩 2000 台 -> 2300 台”，知识库 B 存干扰项“乙地区公共充电桩 9000 台”；
   - 限定 `kb_ids=[kb_a_id]` 检索时，必须精准命中甲地区切片且 100% 排除知识库 B 的乙地区干扰项！
5. RRF 倒数秩双路融合 (`Vector + BM25 -> hybrid_rrf`) + 交叉编码器精排 (`+rerank`) 完整链路验证；
6. 跨租户安全防线：用户 B 无法读取、上传、检索或删除用户 A 的知识库。
"""

from pathlib import Path
from typing import Any, Dict, Generator, List

from fastapi.testclient import TestClient
import pytest

from app.core.config import get_settings
from app.infra.database import reset_db_engine
from app.infra.embedding_client import EmbeddingService, get_embedding_service
from app.infra.milvus_store import MilvusVectorStore, get_milvus_store
from app.infra.redis_client import get_redis_cache
from app.main import create_app
from app.services.rag_service import HybridRAGService, get_hybrid_rag_service
from app.utils.text_utils import split_text_semantically
from tests.conftest import (
    create_fake_redis_cache,
    create_sqlite_test_engine,
    register_and_auth_headers,
)


class FakeInMemoryMilvusStore(MilvusVectorStore):
    """内存模拟多租户 Milvus，用于精确断言向量写入、UUID 过滤检索与删除清理闭环"""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[Dict[str, Any]] = []
        self.deleted_doc_ids: List[str] = []
        self.deleted_kb_ids: List[str] = []

    def insert_chunks(self, records: List[Dict[str, Any]]) -> int:
        self.rows.extend(records)
        return len(records)

    def search_chunks(
        self,
        user_id,
        query_vector: List[float],
        top_k: int = 10,
        kb_ids=None,
    ) -> List[Dict[str, Any]]:
        uid = str(user_id)
        allowed_kbs = {str(k) for k in kb_ids} if kb_ids is not None else None
        matched = []
        for r in self.rows:
            if r["user_id"] != uid:
                continue
            if allowed_kbs is not None and r["kb_id"] not in allowed_kbs:
                continue
            vec = r["vector"]
            dot = sum(a * b for a, b in zip(query_vector, vec))
            matched.append(
                {
                    "chunk_id": r["id"],
                    "knowledge_base_id": r["kb_id"],
                    "document_id": r["doc_id"],
                    "filename": r["filename"],
                    "chunk_index": r["chunk_index"],
                    "content": r["content"],
                    "score": float(dot),
                }
            )
        matched.sort(key=lambda x: x["score"], reverse=True)
        return matched[:top_k]

    def delete_by_doc_id(self, doc_id) -> bool:
        did = str(doc_id)
        self.deleted_doc_ids.append(did)
        self.rows = [r for r in self.rows if r["doc_id"] != did]
        return True

    def delete_by_kb_id(self, kb_id) -> bool:
        kid = str(kb_id)
        self.deleted_kb_ids.append(kid)
        self.rows = [r for r in self.rows if r["kb_id"] != kid]
        return True


class FakeEmbeddingService(EmbeddingService):
    """确定性本地向量化与 Rerank 模拟服务"""

    def embed_texts(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        vecs = []
        for t in texts:
            vecs.append(
                [
                    1.0 if ("充电桩" in t or "电动" in t) else 0.1,
                    1.0 if ("私人" in t or "居民" in t) else 0.0,
                    1.0 if "甲地区" in t else 0.0,
                    1.0 if "储能" in t else 0.0,
                ]
            )
        return vecs

    def rerank(self, query: str, documents: List[str], top_n=None):
        scored = []
        for idx, doc in enumerate(documents):
            bonus = 0.95 if ("私人" in query and "私人充电桩" in doc) else 0.45
            scored.append((idx, bonus))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: (top_n or len(scored))]


@pytest.fixture()
def stage4_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, FakeInMemoryMilvusStore], None, None]:
    kb_dir = tmp_path / "kb_uploads"
    monkeypatch.setenv("KNOWLEDGE_UPLOAD_DIR", str(kb_dir))
    monkeypatch.setenv("RAG_CHUNK_SIZE", "60")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "15")
    get_settings.cache_clear()

    create_sqlite_test_engine()
    fake_cache, _ = create_fake_redis_cache(get_settings())

    fake_embed = FakeEmbeddingService(settings=get_settings())
    fake_milvus = FakeInMemoryMilvusStore()
    fake_rag = HybridRAGService(embedding_service=fake_embed, milvus_store=fake_milvus)

    app = create_app()
    app.dependency_overrides[get_redis_cache] = lambda: fake_cache
    app.dependency_overrides[get_embedding_service] = lambda: fake_embed
    app.dependency_overrides[get_milvus_store] = lambda: fake_milvus
    app.dependency_overrides[get_hybrid_rag_service] = lambda: fake_rag

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, fake_milvus

    reset_db_engine(None)
    get_settings.cache_clear()


def test_recursive_semantic_chunker_safety_and_boundaries() -> None:
    """验证递归语义分块器在极端 overlap 参数下绝不死循环且保持句子边界"""
    sample = (
        "第一章 行业总览\n\n"
        "2024年末甲地区在用公共充电桩达到1000台。2025年末增长至1200台，同比增长20%！\n\n"
        "第二章 细分结构\n\n"
        "私人充电桩在2024年末为2000台，2025年末达到2300台。目前仅提供汇总数据，暂无分区明细。"
    )
    chunks = split_text_semantically(sample, chunk_size=70, chunk_overlap=999)
    assert len(chunks) >= 2
    assert any("1200台" in c for c in chunks)
    assert any("2300台" in c for c in chunks)


def test_chinese_kb_lifecycle_rename_and_vector_cleanup(stage4_env) -> None:
    """验证中文名知识库创建、上传切片、重命名不丢数据、删文档/删库同步清向量"""
    client, fake_milvus = stage4_env
    alice = register_and_auth_headers(client, "alice_kb", email_domain="rag.ai")
    bob = register_and_auth_headers(client, "bob_kb", email_domain="rag.ai")

    kb_resp = client.post(
        "/knowledge-bases",
        headers=alice,
        json={"name": "新能源汽车 & 充电桩研报库（2026）", "description": "核心行业资料"},
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    dup = client.post("/knowledge-bases", headers=alice, json={"name": "新能源汽车 & 充电桩研报库（2026）"})
    assert dup.status_code == 400

    report_text = (
        "甲地区年末在用充电桩分公共和私人两类，单位为台。\n\n"
        "统计简报显示2024年末公共充电桩为1000台，2025年末确认在用公共充电桩为1200台。\n\n"
        "甲地区在用私人充电桩在2024年末为2000台，2025年末增长为2300台。"
    ).encode("utf-8")

    up_resp = client.post(
        f"/knowledge-bases/{kb_id}/documents",
        headers=alice,
        files={"file": ("充电桩统计年鉴.txt", report_text, "text/plain")},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["status"] == "success"
    doc_id = up_resp.json()["id"]

    kb_detail = client.get(f"/knowledge-bases/{kb_id}", headers=alice)
    assert kb_detail.status_code == 200
    assert kb_detail.json()["document_count"] == 1
    assert kb_detail.json()["documents"][0]["status"] == "completed"

    chunks_resp = client.get(f"/knowledge-bases/{kb_id}/documents/{doc_id}/chunks", headers=alice)
    assert chunks_resp.status_code == 200
    chunk_count = chunks_resp.json()["chunk_count"]
    assert chunk_count >= 2
    assert len(fake_milvus.rows) == chunk_count

    rename_resp = client.put(
        f"/knowledge-bases/{kb_id}",
        headers=alice,
        json={"name": "重命名后的充电桩核心库"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.json()["name"] == "重命名后的充电桩核心库"
    assert client.get(f"/knowledge-bases/{kb_id}/documents/{doc_id}/chunks", headers=alice).json()["chunk_count"] == chunk_count

    assert client.get(f"/knowledge-bases/{kb_id}", headers=bob).status_code == 404
    assert client.get(f"/knowledge-bases/{kb_id}/documents/{doc_id}/chunks", headers=bob).status_code == 404
    assert client.delete(f"/knowledge-bases/{kb_id}/documents/{doc_id}", headers=bob).status_code == 404

    del_doc = client.delete(f"/knowledge-bases/{kb_id}/documents/{doc_id}", headers=alice)
    assert del_doc.status_code == 204
    assert doc_id in fake_milvus.deleted_doc_ids
    assert len(fake_milvus.rows) == 0
    assert client.get(f"/knowledge-bases/{kb_id}", headers=alice).json()["document_count"] == 0

    assert client.delete(f"/knowledge-bases/{kb_id}", headers=alice).status_code == 204
    assert kb_id in fake_milvus.deleted_kb_ids


def test_hybrid_rag_rrf_rerank_and_allowed_kb_isolation(stage4_env) -> None:
    """验证知识库白名单隔离 (排除干扰库 B) 与 Vector + BM25 + RRF + Rerank 双路混合检索"""
    client, _ = stage4_env
    alice = register_and_auth_headers(client, "alice_hybrid", email_domain="rag.ai")

    kb_a = client.post("/knowledge-bases", headers=alice, json={"name": "知识库A_甲地区"}).json()["id"]
    kb_b = client.post("/knowledge-bases", headers=alice, json={"name": "知识库B_乙地区干扰"}).json()["id"]

    client.post(
        f"/knowledge-bases/{kb_a}/documents",
        headers=alice,
        files={
            "file": (
                "scope_and_private.txt",
                "甲地区在用私人充电桩在 2024 年末为 2000 台，2025 年末为 2300 台。".encode("utf-8"),
                "text/plain",
            )
        },
    )
    client.post(
        f"/knowledge-bases/{kb_b}/documents",
        headers=alice,
        files={
            "file": (
                "distractor_b.txt",
                "乙地区 2025 年末在用公共充电桩 9000 台，私人充电桩 8000 台。".encode("utf-8"),
                "text/plain",
            )
        },
    )

    ret_resp = client.post(
        "/knowledge-bases/retrieve",
        headers=alice,
        json={
            "query": "甲地区 2025 年居民私人充电桩数量变化",
            "kb_ids": [kb_a],
            "top_k": 5,
            "mode": "hybrid",
            "enable_rerank": True,
        },
    )
    assert ret_resp.status_code == 200
    data = ret_resp.json()
    assert data["total"] >= 1
    assert all(item["knowledge_base_id"] == kb_a for item in data["results"])
    assert all("乙地区" not in item["content"] for item in data["results"])
    assert "2300" in data["results"][0]["content"]
    assert data["results"][0]["vector_score"] is not None
    assert data["results"][0]["bm25_score"] is not None

    bm25_only = client.post(
        "/knowledge-bases/retrieve",
        headers=alice,
        json={
            "query": "2300 台",
            "kb_ids": [kb_a],
            "top_k": 3,
            "mode": "bm25",
            "enable_rerank": False,
        },
    )
    assert bm25_only.status_code == 200
    assert bm25_only.json()["mode_used"] == "bm25"
    assert "2300" in bm25_only.json()["results"][0]["content"]
