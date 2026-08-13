"""StarRocks 纯向量后端。

仅存储 (chunk_id, embedding)，文本由 ChunkTextStore 管理。
使用 ARRAY<FLOAT> + HNSW 向量索引 + approx_cosine_similarity() 检索。
"""
from __future__ import annotations

import base64
import json
import logging
import random
import time
import uuid
from typing import List, Tuple, Optional

import pymysql
import requests as _requests

from app.module.vector_backends.base import VectorBackend

logger = logging.getLogger(__name__)

_STREAM_LOAD_TIMEOUT = 300

_VECTOR_DDL = """
CREATE TABLE IF NOT EXISTS `{table}` (
    chunk_id    VARCHAR(256) NOT NULL,
    doc_id      VARCHAR(256) NOT NULL,
    embedding   ARRAY<FLOAT> NOT NULL,
    INDEX idx_vec (embedding) USING VECTOR (
        "index_type" = "hnsw",
        "metric_type" = "{metric_type}",
        "dim" = "{dim}",
        "M" = "16",
        "efconstruction" = "40"
    )
)
ENGINE = OLAP
DUPLICATE KEY (chunk_id)
DISTRIBUTED BY HASH(chunk_id) BUCKETS 8
PROPERTIES ("replication_num" = "3")
"""


class StarRocksVectorBackend(VectorBackend):
    """StarRocks 纯向量存储后端。"""

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        table: str = "rag_vectors_sr",
        dim: int = 4096,
        metric_type: str = "cosine_similarity",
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
        self._dim = dim
        self._metric_type = metric_type
        self._fe_nodes = fe_nodes or []
        self._batch_size = max(1, stream_load_batch_size)
        self._batch_interval = stream_load_batch_interval

    @property
    def name(self) -> str:
        return "starrocks"

    # ---------- 连接 ----------

    def _connect(self, with_db: bool = True) -> pymysql.connections.Connection:
        return pymysql.connect(
            host=self._host,
            port=self._port,
            user=self._user,
            password=self._password,
            database=self._database if with_db else None,
            charset="utf8mb4",
            autocommit=True,
        )

    def _fe_nodes_list(self) -> List[str]:
        return self._fe_nodes if self._fe_nodes else [f"{self._host}:8030"]

    # ---------- 建表 ----------

    def ensure_schema(self) -> None:
        """确保向量表与 HNSW 索引存在（幂等）。"""
        # 建库
        conn = self._connect(with_db=False)
        try:
            with conn.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{self._database}`")
        finally:
            conn.close()

        # 建表
        ddl = _VECTOR_DDL.format(
            table=self._table,
            metric_type=self._metric_type,
            dim=self._dim,
        )
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(ddl)
            logger.info("StarRocks 向量表 %s.%s 已就绪", self._database, self._table)
        finally:
            conn.close()

    # ---------- 写入 ----------

    def insert(self, chunk_id: str, vector: List[float]) -> None:
        """写入单条向量。"""
        self.batch_insert([(chunk_id, vector)])

    def batch_insert(self, entries: List[Tuple[str, List[float]]]) -> None:
        """通过 Stream Load 批量写入向量。"""
        if not entries:
            return

        all_rows: List[str] = []
        for chunk_id, embedding in entries:
            if len(embedding) != self._dim:
                raise ValueError(
                    f"向量维度不匹配：chunk_id={chunk_id} 维度 {len(embedding)}，"
                    f"配置 dim={self._dim}"
                )
            row = {
                "chunk_id": chunk_id,
                "doc_id": "",
                "embedding": [float(x) for x in embedding],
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
        candidates = self._fe_nodes_list()[:]
        random.shuffle(candidates)

        logger.info(
            "SR 向量 Stream Load：共 %d 行，分 %d 批（每批 %d 行）",
            len(all_rows), total_batches, self._batch_size,
        )

        for batch_idx, batch_rows in enumerate(batches):
            body = "\n".join(batch_rows).encode("utf-8")
            label = f"sr_vec_{run_id}_{batch_idx}"
            headers = {
                "Content-Type": "text/plain; charset=utf-8",
                "format": "json",
                "strip_outer_array": "false",
                "columns": "chunk_id,doc_id,embedding",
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
                            f"SR 向量 Stream Load 失败 label={label} status={status} "
                            f"msg={result.get('Message', '')}"
                        )
                    logger.info(
                        "SR 向量 批次 %d/%d 完成：%d 行，fe=%s",
                        batch_idx + 1, total_batches, len(batch_rows), node_addr,
                    )
                    last_err = None
                    break
                except Exception as e:
                    logger.warning("SR 向量 批次 %d 节点 %s 失败: %s", batch_idx + 1, node_addr, e)
                    last_err = e

            if last_err is not None:
                raise RuntimeError(
                    f"SR 向量 批次 {batch_idx + 1}/{total_batches} 所有节点均失败"
                ) from last_err

            if batch_idx < total_batches - 1 and self._batch_interval > 0:
                time.sleep(self._batch_interval)

        logger.info("SR 向量 Stream Load 全部完成：共 %d 行", len(all_rows))

    # ---------- 删除 ----------

    def delete(self, chunk_id: str) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM `{self._table}` WHERE chunk_id = %s", (chunk_id,)
                )
        finally:
            conn.close()

    def delete_by_doc_id(self, doc_id: str) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM `{self._table}` WHERE doc_id = %s", (doc_id,)
                )
        finally:
            conn.close()

    def delete_batch(self, chunk_ids: List[str]) -> None:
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

    # ---------- 检索 ----------

    def search(
        self, query_vector: List[float], top_k: int
    ) -> List[Tuple[str, float]]:
        """HNSW 近似余弦相似度检索。"""
        emb_str = "[" + ",".join(str(float(x)) for x in query_vector) + "]"

        if self._metric_type == "l2_distance":
            score_fn = "approx_l2_distance"
            order = "ASC"
        else:
            score_fn = "approx_cosine_similarity"
            order = "DESC"

        fn_call = f"{score_fn}({emb_str}, embedding)"
        sql = f"""
            SELECT chunk_id, {fn_call} AS score
            FROM `{self._table}`
            ORDER BY {fn_call} {order}
            LIMIT {int(top_k)}
        """

        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                records = cur.fetchall()
        finally:
            conn.close()

        return [(row[0], float(row[1])) for row in records]

    # ---------- 清空 ----------

    def clear(self) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE `{self._table}`")
        finally:
            conn.close()
