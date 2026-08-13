"""Image 索引存储 — 图片元数据与 OCR 文本的 StarRocks 存取。

与 ChunkTextStore 模式一致：Stream Load 批量写入，pymysql 查询与删除。
rag_images 表存储图片引用，text/vector 由 ChunkTextStore 和 VectorBackend 分别管理。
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

logger = logging.getLogger(__name__)

_STREAM_LOAD_TIMEOUT = 300

_RAG_IMAGES_DDL = """
CREATE TABLE IF NOT EXISTS `rag_images` (
    image_id     VARCHAR(128) NOT NULL,
    doc_id       VARCHAR(256) NOT NULL,
    chunk_id     VARCHAR(256),
    minio_path   VARCHAR(512),
    ocr_text     VARCHAR(65536),
    image_metadata JSON,
    content_hash VARCHAR(64),
    created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
)
ENGINE = OLAP
DUPLICATE KEY (image_id)
DISTRIBUTED BY HASH(image_id) BUCKETS 8
PROPERTIES ("replication_num" = "3")
"""


class ImageIndexStore:
    """StarRocks rag_images 表操作。

    使用 Stream Load 批量写入图片元数据，pymysql 查询与删除。
    构造函数参数与 ChunkTextStore 一致。
    """

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        table: str = "rag_images",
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
        """确保 rag_images 表存在（幂等）。"""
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
                cur.execute(_RAG_IMAGES_DDL)
            logger.info("图片索引表 %s.%s 已就绪", self._database, self._table)
        finally:
            conn.close()

    # ---------- 写入 ----------

    def save_batch(self, records: List[dict]) -> List[str]:
        """批量写入图片记录。

        Args:
            records: 每项包含 image_id, doc_id, chunk_id, minio_path,
                     ocr_text, image_metadata (dict), content_hash

        Returns:
            写入的 image_id 列表
        """
        if not records:
            return []

        all_ids: List[str] = []
        all_rows: List[str] = []

        for rec in records:
            image_id = rec["image_id"]
            all_ids.append(image_id)
            row = {
                "image_id": image_id,
                "doc_id": rec.get("doc_id", ""),
                "chunk_id": rec.get("chunk_id", ""),
                "minio_path": rec.get("minio_path", ""),
                "ocr_text": rec.get("ocr_text", ""),
                "image_metadata": rec.get("image_metadata", {}),
                "content_hash": rec.get("content_hash", ""),
            }
            all_rows.append(json.dumps(row, ensure_ascii=False))

        auth_value = "Basic " + base64.b64encode(
            f"{self._user}:{self._password}".encode()
        ).decode()

        batches = [
            all_rows[i : i + self._batch_size]
            for i in range(0, len(all_rows), self._batch_size)
        ]
        total_batches = len(batches)
        run_id = uuid.uuid4().hex

        logger.info(
            "图片索引写入：共 %d 行，分 %d 批（每批 %d 行）",
            len(all_rows), total_batches, self._batch_size,
        )

        candidates = self._fe_nodes_list()[:]
        random.shuffle(candidates)

        for batch_idx, batch_rows in enumerate(batches):
            body = "\n".join(batch_rows).encode("utf-8")
            label = f"img_idx_{run_id}_{batch_idx}"
            headers = {
                "Content-Type": "text/plain; charset=utf-8",
                "format": "json",
                "strip_outer_array": "false",
                "columns": "image_id,doc_id,chunk_id,minio_path,ocr_text,image_metadata,content_hash",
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
                            f"msg={result.get('Message', '')}"
                        )
                    logger.info(
                        "图片索引 批次 %d/%d 完成：%d 行，fe=%s",
                        batch_idx + 1, total_batches, len(batch_rows), node_addr,
                    )
                    last_err = None
                    break
                except Exception as e:
                    logger.warning(
                        "图片索引 批次 %d 节点 %s 失败: %s",
                        batch_idx + 1, node_addr, e,
                    )
                    last_err = e

            if last_err is not None:
                raise RuntimeError(
                    f"图片索引 批次 {batch_idx + 1}/{total_batches} 所有 FE 节点均失败"
                ) from last_err

            if batch_idx < total_batches - 1 and self._batch_interval > 0:
                import time
                time.sleep(self._batch_interval)

        logger.info("图片索引写入全部完成：共 %d 行", len(all_rows))
        return all_ids

    # ---------- 查询 ----------

    def get_by_doc_id(self, doc_id: str) -> List[dict]:
        """按文档 ID 查询所有图片。"""
        sql = f"""
            SELECT image_id, doc_id, chunk_id, minio_path, ocr_text,
                   image_metadata, content_hash, created_at
            FROM `{self._table}`
            WHERE doc_id = %s
        """
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
                records = cur.fetchall()
        finally:
            conn.close()
        return self._row_to_dicts(records)

    def get_by_chunk_ids(self, chunk_ids: List[str]) -> List[dict]:
        """按 chunk_id 列表批量查询图片。"""
        if not chunk_ids:
            return []
        placeholders = ",".join(["%s"] * len(chunk_ids))
        sql = f"""
            SELECT image_id, doc_id, chunk_id, minio_path, ocr_text,
                   image_metadata, content_hash, created_at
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
        return self._row_to_dicts(records)

    def get_by_image_ids(self, image_ids: List[str]) -> List[dict]:
        """按 image_id 列表查询。"""
        if not image_ids:
            return []
        placeholders = ",".join(["%s"] * len(image_ids))
        sql = f"""
            SELECT image_id, doc_id, chunk_id, minio_path, ocr_text,
                   image_metadata, content_hash, created_at
            FROM `{self._table}`
            WHERE image_id IN ({placeholders})
        """
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, image_ids)
                records = cur.fetchall()
        finally:
            conn.close()
        return self._row_to_dicts(records)

    def search_by_ocr_text(self, keyword: str, limit: int = 10) -> List[dict]:
        """OCR 文本关键词搜索（LIKE 匹配）。"""
        sql = f"""
            SELECT image_id, doc_id, chunk_id, minio_path, ocr_text,
                   image_metadata, content_hash, created_at
            FROM `{self._table}`
            WHERE ocr_text LIKE %s
            LIMIT %s
        """
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (f"%{keyword}%", limit))
                records = cur.fetchall()
        finally:
            conn.close()
        return self._row_to_dicts(records)

    # ---------- 删除 ----------

    def delete_by_doc_id(self, doc_id: str) -> None:
        """按文档 ID 批量删除。"""
        sql = f"DELETE FROM `{self._table}` WHERE doc_id = %s"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
        finally:
            conn.close()

    def clear(self) -> None:
        """清空图片索引表。"""
        sql = f"TRUNCATE TABLE `{self._table}`"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()

    def count_by_doc_id(self, doc_id: str) -> int:
        """统计某文档的图片数。"""
        sql = f"SELECT COUNT(*) FROM `{self._table}` WHERE doc_id = %s"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
                row = cur.fetchone()
                return row[0] if row else 0
        finally:
            conn.close()

    # ---------- 内部方法 ----------

    @staticmethod
    def _row_to_dicts(records) -> List[dict]:
        results: List[dict] = []
        for row in records:
            meta = row[5]
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except (json.JSONDecodeError, TypeError):
                    meta = {}
            if meta is None:
                meta = {}
            results.append({
                "image_id": row[0],
                "doc_id": row[1],
                "chunk_id": row[2],
                "minio_path": row[3],
                "ocr_text": row[4],
                "image_metadata": meta,
                "content_hash": row[6],
                "created_at": row[7],
            })
        return results
