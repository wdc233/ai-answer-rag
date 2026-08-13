"""Chunk 文本存储 — 统一存储到 StarRocks 关系表。

将 Chunk 的完整文本、元数据存入 StarRocks rag_chunks 表，
向量数据存放于独立的后端向量库。检索时通过 chunk_id 关联查询。
"""
from __future__ import annotations

import base64
import json
import logging
import random
import uuid
from typing import List, Optional

import pymysql
import requests as _requests

from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores.utils import node_to_metadata_dict

logger = logging.getLogger(__name__)

# Stream Load 超时（秒）
_STREAM_LOAD_TIMEOUT = 300

# 建表 DDL
_RAG_CHUNKS_DDL = """
CREATE TABLE IF NOT EXISTS `rag_chunks` (
    chunk_id    VARCHAR(256) NOT NULL,
    doc_id      VARCHAR(256) NOT NULL,
    chunk_index INT,
    content     VARCHAR(1048576),
    metadata    JSON,
    content_hash VARCHAR(64),
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
)
ENGINE = OLAP
DUPLICATE KEY (chunk_id)
DISTRIBUTED BY HASH(chunk_id) BUCKETS 8
PROPERTIES ("replication_num" = "3")
"""

# 图谱索引跟踪表 — 独立于 rag_chunks，使用 PRIMARY KEY 以支持 DELETE
_RAG_GRAPH_INDEXED_DDL = """
CREATE TABLE IF NOT EXISTS `rag_graph_indexed` (
    chunk_id    VARCHAR(256) NOT NULL,
    indexed_at  DATETIME DEFAULT CURRENT_TIMESTAMP
)
ENGINE = OLAP
PRIMARY KEY (chunk_id)
DISTRIBUTED BY HASH(chunk_id) BUCKETS 8
PROPERTIES ("replication_num" = "3")
"""


class ChunkTextStore:
    """Chunk 文本在 StarRocks 中的存储与查询。

    使用 Stream Load 批量写入，通过 MySQL 协议查询与删除。
    """

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        table: str = "rag_chunks",
        fe_nodes: Optional[List[str]] = None,
        stream_load_batch_size: int = 50,
        stream_load_batch_interval: float = 1.0,
    ) -> None:
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._database = database
        self._table = table
        self._fe_nodes = fe_nodes or []
        self._batch_size = max(1, stream_load_batch_size)
        self._batch_interval = stream_load_batch_interval

    @property
    def table(self) -> str:
        return self._table

    # ---------- 连接 ----------

    def _connect(self) -> pymysql.connections.Connection:
        return pymysql.connect(
            host=self._host,
            port=self._port,
            user=self._user,
            password=self._password,
            database=self._database,
            charset="utf8mb4",
            autocommit=True,
        )

    def _fe_nodes_list(self) -> List[str]:
        if self._fe_nodes:
            return self._fe_nodes
        return [f"{self._host}:8030"]

    # ---------- 建表 ----------

    def ensure_schema(self) -> None:
        """确保 rag_chunks 表存在（幂等）。"""
        conn = pymysql.connect(
            host=self._host,
            port=self._port,
            user=self._user,
            password=self._password,
            charset="utf8mb4",
            autocommit=True,
        )
        try:
            with conn.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{self._database}`")
        finally:
            conn.close()

        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(_RAG_CHUNKS_DDL)
                cur.execute(_RAG_GRAPH_INDEXED_DDL)
            logger.info("Chunk 文本表 %s.%s 已就绪", self._database, self._table)
        finally:
            conn.close()

    # ---------- 写入 ----------

    def save_batch(
        self,
        nodes: List[BaseNode],
        content_hash: Optional[str] = None,
    ) -> List[str]:
        """批量写入 Chunk 文本数据。

        Args:
            nodes: LlamaIndex BaseNode 列表
            content_hash: 内容哈希（可选，用于增量去重）

        Returns:
            写入的 chunk_id 列表
        """
        if not nodes:
            return []

        all_ids: List[str] = []
        all_rows: List[str] = []

        for node in nodes:
            node_id = node.node_id
            all_ids.append(node_id)
            metadata = node_to_metadata_dict(
                node, remove_text=True, flat_metadata=False
            )
            row = {
                "chunk_id": node_id,
                "doc_id": node.ref_doc_id or "",
                "chunk_index": metadata.get("chunk_index", 0),
                "content": node.get_content(metadata_mode="none"),
                "metadata": metadata,
                "content_hash": content_hash or "",
            }
            all_rows.append(json.dumps(row, ensure_ascii=False))

        auth_value = "Basic " + base64.b64encode(
            f"{self._user}:{self._password}".encode()
        ).decode()

        batches = [
            all_rows[i:i + self._batch_size]
            for i in range(0, len(all_rows), self._batch_size)
        ]
        total_batches = len(batches)
        run_id = uuid.uuid4().hex

        logger.info(
            "Chunk 文本写入开始：共 %d 行，分 %d 批（每批 %d 行），批间隔 %.1fs",
            len(all_rows), total_batches, self._batch_size, self._batch_interval,
        )

        candidates = self._fe_nodes_list()[:]
        random.shuffle(candidates)

        for batch_idx, batch_rows in enumerate(batches):
            body = "\n".join(batch_rows).encode("utf-8")
            label = f"chunk_text_{run_id}_{batch_idx}"
            headers = {
                "Content-Type": "text/plain; charset=utf-8",
                "format": "json",
                "strip_outer_array": "false",
                "columns": "chunk_id,doc_id,chunk_index,content,metadata,content_hash",
                "label": label,
                "ignore_duplicate": "true",
                "Expect": "100-continue",
                "Authorization": auth_value,
            }

            last_err: Optional[Exception] = None
            for node_addr in candidates:
                url = f"http://{node_addr}/api/{self._database}/{self._table}/_stream_load"
                try:
                    resp = _requests.put(
                        url, data=body, headers=headers,
                        allow_redirects=False, timeout=_STREAM_LOAD_TIMEOUT,
                    )
                    if resp.status_code in (302, 307):
                        redirect_url = resp.headers.get("Location", "")
                        resp = _requests.put(
                            redirect_url, data=body, headers=headers,
                            allow_redirects=False, timeout=_STREAM_LOAD_TIMEOUT,
                        )
                    resp.raise_for_status()
                    result = resp.json()
                    status = result.get("Status", "")
                    if status not in ("Success", "Publish Timeout"):
                        raise RuntimeError(
                            f"Stream Load 失败 label={label} status={status} "
                            f"msg={result.get('Message', '')} "
                            f"error_url={result.get('ErrorURL', '')}"
                        )
                    logger.info(
                        "Chunk 文本 批次 %d/%d 完成：%d 行，fe=%s, loaded=%s",
                        batch_idx + 1, total_batches, len(batch_rows),
                        node_addr, result.get("NumberLoadedRows"),
                    )
                    last_err = None
                    break
                except Exception as e:
                    logger.warning(
                        "Chunk 文本 批次 %d 节点 %s 失败，尝试下一个: %s",
                        batch_idx + 1, node_addr, e,
                    )
                    last_err = e

            if last_err is not None:
                raise RuntimeError(
                    f"Chunk 文本 批次 {batch_idx + 1}/{total_batches} "
                    f"所有 FE 节点均失败，label={label}"
                ) from last_err

            if batch_idx < total_batches - 1 and self._batch_interval > 0:
                import time
                time.sleep(self._batch_interval)

        logger.info("Chunk 文本写入全部完成：共 %d 行", len(all_rows))
        return all_ids

    # ---------- 查询 ----------

    def get_by_chunk_ids(self, chunk_ids: List[str]) -> List[dict]:
        """按 chunk_id 列表批量查询文本。

        返回：
            [{"chunk_id": ..., "doc_id": ..., "chunk_index": ...,
              "content": ..., "metadata": ..., ...}, ...]
        """
        if not chunk_ids:
            return []

        # pymysql 参数化 IN
        placeholders = ",".join(["%s"] * len(chunk_ids))
        sql = f"""
            SELECT chunk_id, doc_id, chunk_index, content, metadata,
                   content_hash, created_at, updated_at
            FROM `{self._table}`
            WHERE chunk_id IN ({placeholders})
        """

        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, chunk_ids)
                records = cur.fetchall()
        finally:
            conn.close()

        results: List[dict] = []
        for row in records:
            meta = row[4]
            if not isinstance(meta, dict):
                try:
                    meta = json.loads(meta) if meta else {}
                except (json.JSONDecodeError, TypeError):
                    meta = {}
            results.append({
                "chunk_id": row[0],
                "doc_id": row[1],
                "chunk_index": row[2],
                "content": row[3],
                "metadata": meta,
                "content_hash": row[5],
                "created_at": row[6],
                "updated_at": row[7],
            })
        return results

    # ---------- 图谱标记 ----------

    def list_graph_pending(self, limit: int = 100) -> List[str]:
        """获取待构建图谱的 chunk_id 列表（未在 rag_graph_indexed 表中）。"""
        sql = f"""
            SELECT c.chunk_id
            FROM `{self._table}` c
            LEFT JOIN `rag_graph_indexed` g ON c.chunk_id = g.chunk_id
            WHERE g.chunk_id IS NULL
            LIMIT %s
        """
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (limit,))
                return [row[0] for row in cur.fetchall()]
        finally:
            conn.close()

    def mark_graph_indexed(self, chunk_id: str) -> None:
        """标记 Chunk 为已构建图谱（插入 rag_graph_indexed 跟踪表）。"""
        sql = "INSERT INTO `rag_graph_indexed` (chunk_id) VALUES (%s)"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (chunk_id,))
        finally:
            conn.close()

    def reset_all_graph_indexed(self) -> None:
        """重置所有 Chunk 的图谱构建标记（清空 rag_graph_indexed 表）。"""
        sql = "TRUNCATE TABLE `rag_graph_indexed`"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()

    def count_graph_pending(self) -> int:
        """统计待构建图谱的 Chunk 数量。"""
        sql = f"""
            SELECT COUNT(*)
            FROM `{self._table}` c
            LEFT JOIN `rag_graph_indexed` g ON c.chunk_id = g.chunk_id
            WHERE g.chunk_id IS NULL
        """
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone()
                return row[0] if row else 0
        finally:
            conn.close()

    def count_by_doc_id(self, doc_id: str) -> int:
        """统计某文档的 Chunk 数。"""
        sql = f"SELECT COUNT(*) FROM `{self._table}` WHERE doc_id = %s"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
                row = cur.fetchone()
                return row[0] if row else 0
        finally:
            conn.close()

    # ---------- 删除 ----------

    def delete_by_chunk_ids(self, chunk_ids: List[str]) -> None:
        """按 chunk_id 列表批量删除。"""
        if not chunk_ids:
            return
        placeholders = ",".join(["%s"] * len(chunk_ids))
        sql = f"DELETE FROM `{self._table}` WHERE chunk_id IN ({placeholders})"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, chunk_ids)
        finally:
            conn.close()

    def delete_by_doc_id(self, doc_id: str) -> None:
        """按文档 ID 删除所有 Chunk。"""
        sql = f"DELETE FROM `{self._table}` WHERE doc_id = %s"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
        finally:
            conn.close()

    def clear(self) -> None:
        """清空文本表。"""
        sql = f"TRUNCATE TABLE `{self._table}`"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()
