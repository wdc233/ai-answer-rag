"""图向量索引 — 实体与三元组向量存储（跟随配置的向量后端）。

图谱构建时，为每个 Entity 和 Triple 生成 embedding，写入**配置指定**的向量后端
（starrocks | milvus | easysearch）的两个独立集合：
  - `rag_graph_entity`：实体向量，行 ID = entity_id
  - `rag_graph_triple`：三元组向量，行 ID = triple_id（source_target_label）

检索阶段（GraphRetriever）通过向量相似度召回实体/三元组；三元组端点
通过 Neo4j 按 triple_id 反查（向量后端只存 (id, vector)，不存元数据）。
"""
from __future__ import annotations

import logging
from typing import List, Optional

from app.module.vector_backends import VectorBackend

logger = logging.getLogger(__name__)

ENTITY_COLLECTION = "rag_graph_entity"
TRIPLE_COLLECTION = "rag_graph_triple"


class GraphVectorStore:
    """实体/三元组向量索引，包装两个 VectorBackend 实例（entity / triple）。"""

    def __init__(
        self,
        entity_backend: VectorBackend,
        triple_backend: VectorBackend,
    ) -> None:
        self._entity = entity_backend
        self._triple = triple_backend

    @property
    def backend_name(self) -> str:
        """向量后端名称：starrocks | milvus | easysearch。"""
        return self._entity.name

    # ---------- 生命周期 ----------

    def ensure_schema(self) -> None:
        """确保实体/三元组向量集合存在（幂等）。"""
        self._entity.ensure_schema()
        self._triple.ensure_schema()
        logger.info(
            "图向量索引集合就绪：%s / %s（后端 %s）",
            ENTITY_COLLECTION, TRIPLE_COLLECTION, self.backend_name,
        )

    # ---------- 写入 ----------

    def save_entities(self, entities: List[dict], file_id: str = "") -> None:
        """写入实体向量。实体字典需含 id 及调用方生成的 _vec。

        file_id 仅为兼容签名（向量后端不按文件存储）。
        """
        entries = [
            (e["id"], [float(x) for x in e["_vec"]])
            for e in entities if e.get("id") and e.get("_vec")
        ]
        if entries:
            self._entity.batch_insert(entries)
            logger.debug("图实体向量写入：%d 条", len(entries))

    def save_triples(self, relations: List[dict], file_id: str = "") -> None:
        """写入三元组向量。关系字典需含 source/target/label 及 _vec。

        triple_id 与 Neo4j 写入约定一致：source_target_label。
        """
        entries = []
        for r in relations:
            if not r.get("_vec"):
                continue
            triple_id = (
                f"{r.get('source', '')}_{r.get('target', '')}_{r.get('label', '')}"
            )
            entries.append((triple_id, [float(x) for x in r["_vec"]]))
        if entries:
            self._triple.batch_insert(entries)
            logger.debug("图三元组向量写入：%d 条", len(entries))

    # ---------- 检索 ----------

    def search_entities(
        self, query_vector: List[float], top_k: int = 10
    ) -> List[dict]:
        """按相似度检索实体向量，返回 [{entity_id, score}]，score 降序。"""
        return [
            {"entity_id": cid, "score": float(s)}
            for cid, s in self._entity.search(query_vector, top_k)
        ]

    def search_triples(
        self, query_vector: List[float], top_k: int = 10
    ) -> List[dict]:
        """按相似度检索三元组向量，返回 [{triple_id, score}]。"""
        return [
            {"triple_id": cid, "score": float(s)}
            for cid, s in self._triple.search(query_vector, top_k)
        ]

    # ---------- 删除 / 清空 ----------

    def delete_entities(self, entity_ids: List[str]) -> None:
        """按实体 ID 删除实体向量。"""
        if entity_ids:
            self._entity.delete_batch(entity_ids)

    def delete_triples(self, triple_ids: List[str]) -> None:
        """按 triple_id 删除三元组向量。"""
        if triple_ids:
            self._triple.delete_batch(triple_ids)

    def clear(self) -> None:
        """清空实体/三元组向量集合。"""
        self._entity.clear()
        self._triple.clear()
