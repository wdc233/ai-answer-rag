"""Neo4j 图库客户端。

管理 Neo4j 连接，提供 Chunk/Entity/Relation 的 CRUD 操作。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Neo4j 连接管理与图数据读写。"""

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "neo4j",
        database: str = "neo4j",
    ) -> None:
        self._uri = uri
        self._user = user
        self._password = password
        self._database = database
        self._driver: Optional[Any] = None

    # ---------- 连接 ----------

    def _get_driver(self):
        """懒连接 Neo4j。"""
        if self._driver is not None:
            return self._driver
        try:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(
                self._uri,
                auth=(self._user, self._password),
                connection_timeout=5.0,  # 秒；Neo4j 不可用时快速失败，避免请求挂起
            )
            # 验证连接成功后才缓存，避免不可达时留下脏连接
            driver.verify_connectivity()
            self._driver = driver
            logger.info("Neo4j 连接成功: %s", self._uri)
            return self._driver
        except ImportError:
            raise ImportError(
                "Neo4j 需要安装 neo4j 驱动: pip install neo4j"
            )

    def close(self) -> None:
        """关闭连接。"""
        if self._driver:
            self._driver.close()
            self._driver = None

    @property
    def available(self) -> bool:
        """检查 Neo4j 是否可用。"""
        try:
            self._get_driver()
            return True
        except Exception:
            return False

    # ---------- 写入 ----------

    def write_chunk_graph(
        self,
        chunk_id: str,
        file_id: str,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
    ) -> None:
        """将一个 Chunk 的实体和关系写入 Neo4j。

        Args:
            chunk_id: 来源 Chunk ID
            file_id: 来源文件 ID
            entities: [{"id": "e1", "name": "实体名", "normalized_name": "...",
                        "label": "Product", "attributes": {}}, ...]
            relations: [{"source": "e1", "target": "e2",
                         "label": "PART_OF", "text": "关系描述"}, ...]
        """
        driver = self._get_driver()

        with driver.session(database=self._database) as session:
            # 1. MERGE Chunk 节点
            session.run(
                """
                MERGE (c:Chunk {chunk_id: $chunk_id})
                SET c.file_id = $file_id
                """,
                chunk_id=chunk_id,
                file_id=file_id,
            )

            # 2. MERGE Entity + MENTIONS 边
            for ent in entities:
                raw_attrs = ent.get("attributes", {})
                attrs_str = json.dumps(raw_attrs, ensure_ascii=False) if isinstance(raw_attrs, dict) else str(raw_attrs)
                session.run(
                    """
                    MERGE (e:Entity {entity_id: $entity_id})
                    SET e.name = $name,
                        e.normalized_name = $normalized_name,
                        e.label = $label,
                        e.attributes = $attributes
                    WITH e
                    MATCH (c:Chunk {chunk_id: $chunk_id})
                    MERGE (c)-[:MENTIONS {file_id: $file_id}]->(e)
                    """,
                    entity_id=ent["id"],
                    name=ent.get("name", ""),
                    normalized_name=ent.get("normalized_name", ent.get("name", "")),
                    label=ent.get("label", "Concept"),
                    attributes=attrs_str,
                    chunk_id=chunk_id,
                    file_id=file_id,
                )

            # 3. MERGE RELATION 边
            for rel in relations:
                try:
                    session.run(
                        """
                        MATCH (s:Entity {entity_id: $source_id})
                        MATCH (t:Entity {entity_id: $target_id})
                        MERGE (s)-[r:RELATION {triple_id: $triple_id}]->(t)
                        SET r.relation_type = $rel_type,
                            r.text = $text,
                            r.chunk_id = $chunk_id,
                            r.file_id = $file_id
                        """,
                        source_id=rel["source"],
                        target_id=rel["target"],
                        rel_type=rel.get("label", "RELATED_TO"),
                        text=rel.get("text", ""),
                        triple_id=rel.get("source", "") + "_" + rel.get("target", "") + "_" + rel.get("label", ""),
                        chunk_id=chunk_id,
                        file_id=file_id,
                    )
                except Exception as e:
                    logger.warning(
                        "Neo4j 关系写入失败 source=%s target=%s: %s",
                        rel.get("source"), rel.get("target"), e,
                    )

    # ---------- 删除 ----------

    def delete_by_file_id(self, file_id: str) -> None:
        """删除指定文件的所有图谱数据。"""
        driver = self._get_driver()
        with driver.session(database=self._database) as session:
            session.run(
                """
                MATCH (c:Chunk {file_id: $file_id})
                OPTIONAL MATCH (c)-[m:MENTIONS]->(e:Entity)
                DETACH DELETE c, e
                """,
                file_id=file_id,
            )

    def delete_all(self) -> None:
        """清空所有图谱数据。"""
        driver = self._get_driver()
        with driver.session(database=self._database) as session:
            session.run("MATCH (n) DETACH DELETE n")
            logger.info("Neo4j 所有节点与关系已清空")

    # ---------- 查询 ----------

    def get_neighbor_chunks(
        self, entity_ids: List[str], limit: int = 20
    ) -> List[str]:
        """通过实体查找关联的相邻 Chunk。

        Args:
            entity_ids: 实体 ID 列表
            limit: 返回的最大 Chunk 数

        Returns:
            chunk_id 列表
        """
        driver = self._get_driver()
        with driver.session(database=self._database) as session:
            result = session.run(
                """
                MATCH (e:Entity)-[:MENTIONS]-(c:Chunk)
                WHERE e.entity_id IN $entity_ids
                RETURN DISTINCT c.chunk_id AS chunk_id
                LIMIT $limit
                """,
                entity_ids=entity_ids,
                limit=limit,
            )
            return [record["chunk_id"] for record in result]

    # ---------- 统计 ----------

    def count_stats(self) -> Dict[str, int]:
        """返回图谱统计信息。"""
        driver = self._get_driver()
        with driver.session(database=self._database) as session:
            result = session.run(
                """
                MATCH (n)
                RETURN labels(n)[0] AS label, count(*) AS cnt
                """
            )
            stats = {}
            for record in result:
                stats[record["label"]] = record["cnt"]
            return stats
