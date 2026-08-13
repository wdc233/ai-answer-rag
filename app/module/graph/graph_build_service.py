"""图谱构建编排服务。

驱动完整的图谱构建流程：
  Chunk 获取 → LLM 抽取 → Neo4j 写入 → 图向量索引 → 标记完成
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.config import Settings
from app.module.chunk_store import ChunkTextStore
from app.module.graph.extractor import GraphExtractor, LLMGraphExtractor
from app.module.graph.graph_vector_store import GraphVectorStore
from app.module.graph.neo4j_client import Neo4jClient
from app.module.vector_backends import VectorBackend

logger = logging.getLogger(__name__)


class GraphBuildService:
    """图谱构建编排服务。

    支持指定文件目录或全量构建，支持 dry-run 预览。
    """

    def __init__(
        self,
        cfg: Settings,
        chunk_store: ChunkTextStore,
        neo4j_client: Neo4jClient,
        vector_backend: Optional[VectorBackend] = None,
        graph_vector_store: Optional[GraphVectorStore] = None,
        extractor: Optional[GraphExtractor] = None,
    ) -> None:
        self._cfg = cfg
        self._chunk_store = chunk_store
        self._neo4j = neo4j_client
        self._vector_backend = vector_backend
        self._graph_vec = graph_vector_store
        self._extractor = extractor
        self._model_name = "unknown"
        self._embed_fn = None

    def _get_extractor(self) -> GraphExtractor:
        if self._extractor is not None:
            return self._extractor
        from app.module.llm import build_llm

        if self._cfg.graph_extractor_model:
            llm = build_llm(self._cfg)
            self._model_name = self._cfg.graph_extractor_model
        else:
            llm = build_llm(self._cfg)
            self._model_name = self._cfg.llm_model

        self._extractor = LLMGraphExtractor(llm, self._model_name)
        logger.info("图谱抽取器就绪 | model=%s", self._model_name)
        return self._extractor

    # ---------- 构建 ----------

    def build(
        self,
        file_dir: Optional[str] = None,
        batch_size: Optional[int] = None,
        dry_run: bool = False,
        force_rebuild: bool = False,
    ) -> Dict[str, Any]:
        """触发图谱构建。

        Args:
            file_dir: 文件目录（相对 docs/），None 为全量
            batch_size: 每批处理 Chunk 数，None 取配置默认值
            dry_run: 仅预览，不实际写入
            force_rebuild: 是否重建已处理的 Chunk

        Returns:
            {"status": "started", "file_dir": ..., "estimated_chunks": ..., ...}
            或 dry_run 时返回预览信息
        """
        batch = batch_size or self._cfg.graph_extractor_batch_size

        # 获取待处理 Chunks
        if force_rebuild:
            self._chunk_store.reset_all_graph_indexed()
            logger.info("已重置所有 Chunk 的 graph_indexed 标记")

        pending_count = self._chunk_store.count_graph_pending()
        if pending_count == 0:
            return {
                "status": "completed",
                "file_dir": file_dir or "<all>",
                "message": "没有待构建的 Chunk",
                "estimated_chunks": 0,
                "dry_run": dry_run,
            }

        if dry_run:
            return {
                "status": "preview",
                "file_dir": file_dir or "<all>",
                "estimated_chunks": pending_count,
                "batch_size": batch,
                "dry_run": True,
            }

        extractor = self._get_extractor()

        # 图向量索引表就绪
        if self._graph_vec:
            try:
                self._graph_vec.ensure_schema()
            except Exception:
                logger.warning("图向量索引表初始化失败，跳过向量写入", exc_info=True)
                self._graph_vec = None

        processed = 0
        failed = 0
        entities_total = 0
        relations_total = 0

        while True:
            chunk_ids = self._chunk_store.list_graph_pending(limit=batch)
            if not chunk_ids:
                break

            records = self._chunk_store.get_by_chunk_ids(chunk_ids)
            if not records:
                break

            for rec in records:
                try:
                    chunk_id = rec["chunk_id"]
                    content = rec["content"]
                    file_path = rec["metadata"].get("file_path", rec["metadata"].get("relative_path", "")) if rec.get("metadata") else ""

                    # 1. LLM 抽取
                    result = extractor.extract(
                        content,
                        {
                            "chunk_id": chunk_id,
                            "file_id": rec["doc_id"],
                            "file_name": file_path,
                        },
                    )
                    entities = result.get("entities", [])
                    relations = result.get("relations", [])

                    if not entities:
                        # 无实体，仍标记为已处理
                        self._chunk_store.mark_graph_indexed(chunk_id)
                        processed += 1
                        continue

                    # 2. 写入 Neo4j
                    self._neo4j.write_chunk_graph(
                        chunk_id=chunk_id,
                        file_id=rec["doc_id"],
                        entities=entities,
                        relations=relations,
                    )

                    # 3. 写入图向量索引（实体/三元组向量）
                    if self._graph_vec:
                        self._index_graph_entities(
                            entities, relations, chunk_id, rec["doc_id"]
                        )

                    # 4. 标记完成
                    self._chunk_store.mark_graph_indexed(chunk_id)
                    processed += 1
                    entities_total += len(entities)
                    relations_total += len(relations)

                    logger.debug(
                        "Chunk 图谱构建完成: %s, entities=%d, relations=%d",
                        chunk_id, len(entities), len(relations),
                    )

                except Exception:
                    failed += 1
                    logger.exception("Chunk 图谱构建失败: %s", rec.get("chunk_id", "?"))

        result = {
            "status": "completed",
            "file_dir": file_dir or "<all>",
            "processed": processed,
            "failed": failed,
            "entities_extracted": entities_total,
            "relations_extracted": relations_total,
            "dry_run": dry_run,
        }
        logger.info(
            "图谱构建完成: processed=%d, failed=%d, entities=%d, relations=%d",
            processed, failed, entities_total, relations_total,
        )
        return result

    # ---------- 向量索引 ----------

    def _index_graph_entities(
        self,
        entities: list,
        relations: list,
        chunk_id: str,
        file_id: str,
    ) -> None:
        """将实体和三元组向量写入图向量索引（供 PPR 种子权重检索）。

        实体文本 = name + label
        三元组文本 = text 描述

        Args:
            entities: [{"id", "name", "label", ...}, ...]
            relations: [{"source", "target", "label", "text", ...}, ...]
            chunk_id: 来源 Chunk ID
            file_id: 来源文件 ID
        """
        if not self._graph_vec:
            return
        try:
            embed = self._get_embed_fn()

            # 1. 实体向量
            e_texts = [
                (e.get("name", "") + " " + e.get("label", "")).strip()
                for e in entities
            ]
            e_vecs = embed.get_text_embedding_batch(e_texts) if e_texts else []
            for e, vec in zip(entities, e_vecs):
                e["_vec"] = [float(x) for x in vec]

            # 2. 三元组向量
            t_texts = [r.get("text", "") for r in relations]
            t_vecs = embed.get_text_embedding_batch(t_texts) if t_texts else []
            for r, vec in zip(relations, t_vecs):
                r["_vec"] = [float(x) for x in vec]

            self._graph_vec.save_entities(entities, file_id=file_id)
            self._graph_vec.save_triples(relations, file_id=file_id)
            logger.debug(
                "图向量索引写入: entities=%d, triples=%d, chunk=%s",
                len(entities), len(relations), chunk_id,
            )
        except Exception:
            logger.exception(
                "图向量索引写入失败 chunk=%s（不影响 Neo4j 图谱）", chunk_id
            )

    def _get_embed_fn(self):
        """惰性构建 embedding 函数。"""
        if self._embed_fn is None:
            from app.module.llm import build_embedding

            self._embed_fn = build_embedding(self._cfg)
        return self._embed_fn

    # ---------- 删除 ----------

    def delete_file_graph(self, file_id: str) -> None:
        """删除某文件的图谱数据（含向量索引）。"""
        self._neo4j.delete_by_file_id(file_id)
        if self._graph_vec:
            try:
                entity_ids, triple_ids = self._file_graph_vector_ids(file_id)
                self._graph_vec.delete_entities(entity_ids)
                self._graph_vec.delete_triples(triple_ids)
                if entity_ids or triple_ids:
                    logger.debug(
                        "文件图向量索引清理: entities=%d, triples=%d",
                        len(entity_ids), len(triple_ids),
                    )
            except Exception:
                logger.warning("文件图向量索引清理失败: %s", file_id, exc_info=True)
        logger.info("已删除文件图谱: %s", file_id)

    def _file_graph_vector_ids(self, file_id: str) -> tuple[list, list]:
        """查询某文件涉及的实体 ID 与三元组 ID（用于清理图向量索引）。"""
        entity_ids: list = []
        triple_ids: list = []
        with self._neo4j._get_driver().session(
            database=self._neo4j._database
        ) as session:
            res = session.run(
                """
                MATCH (c:Chunk)-[m:MENTIONS {file_id: $file_id}]->(e:Entity)
                RETURN DISTINCT e.entity_id AS id
                """,
                file_id=file_id,
            )
            entity_ids = [r["id"] for r in res]

            res = session.run(
                """
                MATCH (s:Entity)-[r:RELATION {file_id: $file_id}]->(t:Entity)
                RETURN DISTINCT r.triple_id AS id
                """,
                file_id=file_id,
            )
            triple_ids = [r["id"] for r in res]
        return entity_ids, triple_ids

    def reset(self) -> Dict[str, Any]:
        """重置：清空 Neo4j + 图向量索引，并重置所有 Chunk 标记。"""
        self._neo4j.delete_all()
        if self._graph_vec:
            try:
                self._graph_vec.clear()
            except Exception:
                logger.warning("图向量索引清空失败", exc_info=True)
        self._chunk_store.reset_all_graph_indexed()
        return {"status": "reset", "message": "图谱已重置"}

    # ---------- 状态 ----------

    def status(self) -> Dict[str, Any]:
        """查询图谱构建状态。"""
        pending = self._chunk_store.count_graph_pending()
        neo4j_stats = {}
        try:
            neo4j_stats = self._neo4j.count_stats()
        except Exception:
            neo4j_stats = {"error": "Neo4j 不可用"}

        return {
            "pending_chunks": pending,
            "neo4j_stats": neo4j_stats,
        }
