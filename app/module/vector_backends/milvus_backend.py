"""Milvus 向量后端。

依赖：pip install pymilvus

存储结构：
  - 集合名：可配置，默认 rag_vectors
  - 字段：chunk_id (VARCHAR, PK), embedding (FLOAT_VECTOR)
  - 索引：IVF_FLAT + COSINE
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from app.module.vector_backends.base import VectorBackend

logger = logging.getLogger(__name__)


class MilvusVectorBackend(VectorBackend):
    """Milvus 向量存储后端。"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        user: str = "",
        password: str = "",
        collection: str = "rag_vectors",
        dim: int = 4096,
        metric_type: str = "COSINE",
        **kwargs,
    ) -> None:
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._collection_name = collection
        self._dim = dim
        self._metric_type = metric_type
        self._alias = f"rag_{collection}"
        self._ready = False

    @property
    def name(self) -> str:
        return "milvus"

    def _ensure_connection(self):
        """懒连接 Milvus。"""
        if self._ready:
            return
        try:
            from pymilvus import connections

            connections.connect(
                alias=self._alias,
                host=self._host,
                port=self._port,
                user=self._user,
                password=self._password,
            )
            self._ready = True
            logger.info("Milvus 连接成功: %s:%d", self._host, self._port)
        except ImportError:
            raise ImportError(
                "Milvus 后端需要安装 pymilvus: pip install pymilvus"
            )
        except Exception as e:
            logger.error("Milvus 连接失败: %s", e)
            raise

    # ---------- 建集合 ----------

    def ensure_schema(self) -> None:
        """确保 Milvus 集合存在（幂等）。"""
        self._ensure_connection()
        try:
            from pymilvus import (
                Collection,
                CollectionSchema,
                DataType,
                FieldSchema,
                utility,
            )

            if utility.has_collection(self._collection_name, using=self._alias):
                logger.info("Milvus 集合 %s 已存在", self._collection_name)
                return

            fields = [
                FieldSchema(
                    name="chunk_id",
                    dtype=DataType.VARCHAR,
                    max_length=256,
                    is_primary=True,
                ),
                FieldSchema(
                    name="embedding",
                    dtype=DataType.FLOAT_VECTOR,
                    dim=self._dim,
                ),
            ]
            schema = CollectionSchema(fields, description="RAG 向量存储")
            collection = Collection(self._collection_name, schema, using=self._alias)

            # 创建 IVF_FLAT 索引
            index_params = {
                "metric_type": self._metric_type,
                "index_type": "IVF_FLAT",
                "params": {"nlist": 1024},
            }
            collection.create_index("embedding", index_params)
            collection.load()
            logger.info(
                "Milvus 集合 %s 创建完成 (dim=%d, metric=%s)",
                self._collection_name, self._dim, self._metric_type,
            )
        except ImportError:
            raise ImportError("Milvus 后端需要安装 pymilvus: pip install pymilvus")

    # ---------- 写入 ----------

    def insert(self, chunk_id: str, vector: List[float]) -> None:
        self.batch_insert([(chunk_id, vector)])

    def batch_insert(self, entries: List[Tuple[str, List[float]]]) -> None:
        if not entries:
            return
        self._ensure_connection()

        from pymilvus import Collection

        collection = Collection(self._collection_name, using=self._alias)
        chunk_ids = [e[0] for e in entries]
        embeddings = [e[1] for e in entries]
        collection.insert([chunk_ids, embeddings])
        collection.flush()
        logger.info("Milvus 写入 %d 条向量", len(entries))

    # ---------- 删除 ----------

    def delete(self, chunk_id: str) -> None:
        self._ensure_connection()
        from pymilvus import Collection

        collection = Collection(self._collection_name, using=self._alias)
        collection.delete(f'chunk_id == "{chunk_id}"')

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Milvus 不存储 doc_id，此操作为 no-op。
        实际删除由 ChunkTextStore 侧的 doc_id 关联完成。
        """
        logger.debug("Milvus 不支持按 doc_id 删除，跳过: %s", doc_id)

    def delete_batch(self, chunk_ids: List[str]) -> None:
        if not chunk_ids:
            return
        self._ensure_connection()
        from pymilvus import Collection

        collection = Collection(self._collection_name, using=self._alias)
        expr = " || ".join(f'chunk_id == "{cid}"' for cid in chunk_ids)
        collection.delete(expr)
        logger.info("Milvus 批量删除 %d 条向量", len(chunk_ids))

    # ---------- 检索 ----------

    def search(
        self, query_vector: List[float], top_k: int
    ) -> List[Tuple[str, float]]:
        self._ensure_connection()
        from pymilvus import Collection

        collection = Collection(self._collection_name, using=self._alias)
        collection.load()

        search_params = {
            "metric_type": self._metric_type,
            "params": {"nprobe": 10},
        }
        results = collection.search(
            data=[query_vector],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["chunk_id"],
        )

        hits: List[Tuple[str, float]] = []
        for result in results:
            for hit in result:
                cid = hit.entity.get("chunk_id")
                score = float(hit.score)
                # Milvus COSINE 返回的是 distance（越小越近），转换为相似度
                if self._metric_type == "COSINE":
                    score = float(hit.score)  # pymilvus 已做转换
                hits.append((cid, score))
        return hits

    # ---------- 清空 ----------

    def clear(self) -> None:
        self._ensure_connection()
        from pymilvus import Collection, utility

        if utility.has_collection(self._collection_name, using=self._alias):
            utility.drop_collection(self._collection_name, using=self._alias)
            logger.info("Milvus 集合 %s 已删除", self._collection_name)
        self.ensure_schema()
