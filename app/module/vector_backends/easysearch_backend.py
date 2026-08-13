"""Easysearch 向量后端。

基于 INFINI Easysearch 的 knn_dense_float_vector 字段类型
与 knn_nearest_neighbors 查询，实现向量存储与检索。

依赖：pip install "elasticsearch>=8.0,<9"

存储结构：
  - 索引名：可配置，默认 rag_vectors
  - 文档结构：{chunk_id, doc_id, embedding (knn_dense_float_vector)}
  - 检索：knn_nearest_neighbors + 原始向量
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from app.module.vector_backends.base import VectorBackend

logger = logging.getLogger(__name__)


class EasysearchVectorBackend(VectorBackend):
    """Easysearch 向量存储后端。使用 knn_dense_float_vector + knn_nearest_neighbors。"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        user: str = "",
        password: str = "",
        index: str = "rag_vectors",
        dim: int = 4096,
        index_model: str = "lsh",
        similarity: str = "cosine",
        lsh_L: int = 99,
        lsh_k: int = 1,
        candidates: int = 100,
        **kwargs,
    ) -> None:
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._index = index
        self._dim = dim
        self._index_model = index_model
        self._similarity = similarity
        self._lsh_L = lsh_L
        self._lsh_k = lsh_k
        self._candidates = candidates
        self._client: Optional[object] = None

    @property
    def name(self) -> str:
        return "easysearch"

    def _get_client(self):
        """懒连接 Easysearch。"""
        if self._client is not None:
            return self._client
        try:
            from elasticsearch import Elasticsearch
        except ImportError:
            raise ImportError(
                "Easysearch 后端需要安装 elasticsearch: pip install 'elasticsearch>=8.0,<9'"
            )

        auth = (self._user, self._password) if self._user and self._password else None
        self._client = Elasticsearch(
            hosts=[{"host": self._host, "port": self._port, "scheme": "http"}],
            basic_auth=auth,
            request_timeout=30,
        )

        if not self._client.ping():
            raise ConnectionError(
                f"Easysearch 连接失败: {self._host}:{self._port}"
            )
        logger.info(
            "Easysearch 连接成功: %s:%d",
            self._host, self._port,
        )
        return self._client

    # ---------- 建索引 ----------

    def ensure_schema(self) -> None:
        """确保索引存在（幂等）。使用 knn_dense_float_vector 字段类型。"""
        es = self._get_client()

        if es.indices.exists(index=self._index):
            # 检查已有索引的维度是否匹配
            try:
                existing = es.indices.get_mapping(index=self._index)
                props = existing[self._index]["mappings"]["properties"]
                knn_config = props.get("embedding", {}).get("knn", {})
                existing_dim = knn_config.get("dims", 0)
                if existing_dim and existing_dim != self._dim:
                    logger.warning(
                        "Easysearch 索引 %s 维度不匹配 (当前 %d, 索引 %d)，将删除重建",
                        self._index, self._dim, existing_dim,
                    )
                    es.indices.delete(index=self._index)
            except Exception:
                pass
            if es.indices.exists(index=self._index):
                logger.info("Easysearch 索引 %s 已存在 (dim=%d)", self._index, existing_dim)
                return

        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "embedding": {
                        "type": "knn_dense_float_vector",
                        "knn": {
                            "dims": self._dim,
                            "model": self._index_model,
                            "similarity": self._similarity,
                            "L": self._lsh_L,
                            "k": self._lsh_k,
                        },
                    },
                }
            },
        }
        es.indices.create(index=self._index, body=mapping)
        logger.info(
            "Easysearch 索引 %s 创建完成 (dim=%d, model=%s, similarity=%s)",
            self._index, self._dim, self._index_model, self._similarity,
        )

    # ---------- 写入 ----------

    def insert(self, chunk_id: str, vector: List[float]) -> None:
        self.batch_insert([(chunk_id, vector)])

    def batch_insert(self, entries: List[Tuple[str, List[float]]]) -> None:
        if not entries:
            return

        # 维度校验
        for chunk_id, embedding in entries:
            if len(embedding) != self._dim:
                raise ValueError(
                    f"向量维度不匹配：chunk_id={chunk_id} 维度 {len(embedding)}，"
                    f"索引 dim={self._dim}"
                )

        es = self._get_client()
        from elasticsearch.helpers import bulk, BulkIndexError

        actions = [
            {
                "_op_type": "index",
                "_index": self._index,
                "_id": chunk_id,
                "_source": {
                    "chunk_id": chunk_id,
                    "doc_id": "",
                    "embedding": embedding,
                },
            }
            for chunk_id, embedding in entries
        ]

        try:
            success, errors = bulk(es, actions, request_timeout=60)
        except BulkIndexError as e:
            errors_detail = e.errors[:3] if e.errors else []
            logger.error(
                "Easysearch BulkIndexError: %s, first errors=%s",
                e, errors_detail,
            )
            raise RuntimeError(f"Easysearch 批量写入异常: {e}") from e
        except Exception as e:
            logger.exception("Easysearch 批量写入异常")
            raise RuntimeError(f"Easysearch 批量写入异常: {e}") from e

        if errors:
            first_err = errors[0] if errors else {}
            logger.error(
                "Easysearch 批量写入失败: %d/%d 条 | 首条详情: %s",
                len(errors), len(entries),
                {k: str(v)[:500] for k, v in first_err.items()},
            )
            raise RuntimeError(
                f"Easysearch 批量写入失败: {len(errors)}/{len(entries)} 条。"
                f"首条错误: {first_err.get('index', first_err)}"
            )

        logger.info("Easysearch 写入 %d 条向量", success)

        # 刷新索引使新数据立即可检索
        try:
            es.indices.refresh(index=self._index)
        except Exception:
            pass

    # ---------- 删除 ----------

    def delete(self, chunk_id: str) -> None:
        es = self._get_client()
        try:
            es.delete(index=self._index, id=chunk_id, ignore=[404])
        except Exception:
            pass

    def delete_by_doc_id(self, doc_id: str) -> None:
        es = self._get_client()
        try:
            es.delete_by_query(
                index=self._index,
                body={"query": {"term": {"doc_id": doc_id}}},
                ignore=[404],
            )
        except Exception:
            pass

    def delete_batch(self, chunk_ids: List[str]) -> None:
        if not chunk_ids:
            return
        es = self._get_client()
        from elasticsearch.helpers import bulk

        actions = [
            {"_op_type": "delete", "_index": self._index, "_id": cid}
            for cid in chunk_ids
        ]
        try:
            bulk(es, actions)
        except Exception:
            # 静默忽略删除失败（chunk 可能已不存在）
            pass
        logger.info("Easysearch 批量删除 %d 条向量", len(chunk_ids))

    # ---------- 检索 ----------

    def search(
        self, query_vector: List[float], top_k: int
    ) -> List[Tuple[str, float]]:
        """knn_nearest_neighbors 向量检索。"""
        es = self._get_client()

        body = {
            "_source": ["chunk_id", "doc_id"],
            "size": top_k,
            "query": {
                "knn_nearest_neighbors": {
                    "field": "embedding",
                    "vec": {"values": query_vector},
                    "model": self._index_model,
                    "similarity": self._similarity,
                    "candidates": self._candidates,
                }
            },
        }
        resp = es.search(index=self._index, body=body)

        hits: List[Tuple[str, float]] = []
        for hit in resp["hits"]["hits"]:
            cid = hit["_source"]["chunk_id"]
            score = float(hit["_score"])
            hits.append((cid, score))
        return hits

    # ---------- 清空 ----------

    def clear(self) -> None:
        es = self._get_client()
        if es.indices.exists(index=self._index):
            es.indices.delete(index=self._index)
            logger.info("Easysearch 索引 %s 已删除", self._index)
        self.ensure_schema()
