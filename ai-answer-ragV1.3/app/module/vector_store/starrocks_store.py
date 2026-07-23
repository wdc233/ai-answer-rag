"""自定义 LlamaIndex VectorStore：StarRocks（ARRAY<FLOAT> + HNSW + cosine_similarity）。

通过 MySQL 协议（pymysql）读写 StarRocks，代码自动建库建表与向量索引。
批量写入使用 Stream Load（HTTP）一次推送所有行，避免逐条 INSERT 引发 BE 重启。
StarRocks 3.4+ 支持在 ARRAY<FLOAT> 列上建 HNSW 向量索引，并通过
approx_cosine_similarity() / approx_l2_distance() 做近似最近邻检索。

前置条件：StarRocks FE 需开启向量索引功能（已默认关闭）：
    ADMIN SET FRONTEND CONFIG ("enable_experimental_vector" = "true");
或在 fe.conf 中加入 enable_experimental_vector = true 并重启 FE。

查询要求（官方文档约束，否则退化为全表扫描）：
  - ORDER BY 子句必须直接写函数调用，不能用列别名。
  - ORDER BY 使用的函数参数必须与 SELECT 子句中一致（相同字面量 + 相同列名）。
  - 必须有 LIMIT 子句。
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, List

import pymysql
import requests

from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    VectorStoreQuery,
    VectorStoreQueryResult,
)
from llama_index.core.vector_stores.utils import (
    metadata_dict_to_node,
    node_to_metadata_dict,
)

logger = logging.getLogger(__name__)


class StarRocksVectorStore(BasePydanticVectorStore):
    """StarRocks 向量存储。

    表结构：
        id          VARCHAR   节点 ID（主键）
        doc_id      VARCHAR   来源文档 ID（用于按文档删除）
        chunk_text  VARCHAR   文本内容
        metadata    JSON      LlamaIndex 节点元数据
        embedding   ARRAY<FLOAT>  向量，建有 HNSW 索引
    """

    stores_text: bool = True
    flat_metadata: bool = False

    host: str
    port: int
    user: str
    password: str
    database: str
    table: str
    dim: int
    metric_type: str = "cosine_similarity"
    # Stream Load FE 节点列表，每项格式 "host:port"
    # 未配置时自动回退到 host:8030
    fe_nodes: List[str] = []
    # 分批写入：每批节点数，降低 BE 单次内存峰值
    stream_load_batch_size: int = 50
    # 批次间隔（秒），给 BE 释放内存缓冲
    stream_load_batch_interval: float = 1.0

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        table: str,
        dim: int,
        metric_type: str = "cosine_similarity",
        fe_nodes: List[str] | None = None,
        stream_load_batch_size: int = 50,
        stream_load_batch_interval: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            table=table,
            dim=dim,
            metric_type=metric_type,
            fe_nodes=fe_nodes or [],
            stream_load_batch_size=stream_load_batch_size,
            stream_load_batch_interval=stream_load_batch_interval,
            **kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        return "StarRocksVectorStore"

    @property
    def client(self) -> Any:  # LlamaIndex 接口要求
        return None

    # ---------- 连接管理 ----------
    def _connect(self, with_db: bool = True):
        return pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database if with_db else None,
            charset="utf8mb4",
            autocommit=True,
        )

    # ---------- 建库建表 ----------
    def ensure_schema(self) -> None:
        """确保数据库、表、向量索引存在（幂等）。"""
        # 1. 建库
        conn = self._connect(with_db=False)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{self.database}`"
                )
        finally:
            conn.close()

        # 2. 建表 + 向量索引
        conn = self._connect(with_db=True)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS `{self.table}` (
                        id          VARCHAR(256),
                        doc_id      VARCHAR(256),
                        chunk_text  VARCHAR(1048576),
                        metadata    JSON,
                        embedding   ARRAY<FLOAT> NOT NULL,
                        INDEX idx_vec (embedding) USING VECTOR (
                            "index_type" = "hnsw",
                            "metric_type" = "{self.metric_type}",
                            "dim" = "{self.dim}",
                            "M" = "16",
                            "efconstruction" = "40"
                        )
                    )
                    ENGINE = OLAP
                    DUPLICATE KEY (id)
                    DISTRIBUTED BY HASH(id) BUCKETS 8
                    PROPERTIES ("replication_num" = "3")
                    """
                )
            logger.info("StarRocks 表 %s 已就绪", self.table)
        finally:
            conn.close()

    def _fe_nodes(self) -> List[str]:
        """返回 FE 节点列表；未配置时回退到 host:8030。"""
        return self.fe_nodes if self.fe_nodes else [f"{self.host}:8030"]

    # ---------- 写入（Stream Load 分批） ----------
    def add(self, nodes: List[BaseNode], **kwargs: Any) -> List[str]:
        if not nodes:
            return []

        import base64
        import random
        import requests as _requests

        # 预构建所有行数据
        all_ids: List[str] = []
        all_rows: List[str] = []
        for node in nodes:
            node_id = node.node_id
            all_ids.append(node_id)
            embedding = node.get_embedding()
            if len(embedding) != self.dim:
                raise ValueError(
                    f"向量维度不匹配：节点 {node_id} 维度 {len(embedding)}，"
                    f"建表 dim={self.dim}。请检查 EMBED_DIM 配置与 embedding 模型。"
                )
            metadata = node_to_metadata_dict(
                node, remove_text=True, flat_metadata=self.flat_metadata
            )
            row = {
                "id": node_id,
                "doc_id": node.ref_doc_id or "",
                "chunk_text": node.get_content(metadata_mode="none"),
                "metadata": metadata,
                "embedding": [float(x) for x in embedding],
            }
            all_rows.append(json.dumps(row, ensure_ascii=False))

        auth_value = "Basic " + base64.b64encode(
            f"{self.user}:{self.password}".encode()
        ).decode()
        batch_size = max(1, self.stream_load_batch_size)
        batches = [all_rows[i:i + batch_size] for i in range(0, len(all_rows), batch_size)]
        total_batches = len(batches)
        run_id = uuid.uuid4().hex

        logger.info(
            "Stream Load 开始：共 %d 行，分 %d 批（每批 %d 行），批间隔 %.1fs",
            len(all_rows), total_batches, batch_size, self.stream_load_batch_interval,
        )

        candidates = self._fe_nodes()[:]
        random.shuffle(candidates)

        for batch_idx, batch_rows in enumerate(batches):
            body = "\n".join(batch_rows).encode("utf-8")
            label = f"rag_{run_id}_{batch_idx}"
            headers = {
                "Content-Type": "text/plain; charset=utf-8",
                "format": "json",
                "strip_outer_array": "false",
                "columns": "id,doc_id,chunk_text,metadata,embedding",
                "label": label,
                "ignore_duplicate": "true",
                "Expect": "100-continue",
                "Authorization": auth_value,
            }

            last_err: Exception | None = None
            for node_addr in candidates:
                url = f"http://{node_addr}/api/{self.database}/{self.table}/_stream_load"
                try:
                    resp = _requests.put(
                        url,
                        data=body,
                        headers=headers,
                        allow_redirects=False,
                        timeout=300,
                    )
                    if resp.status_code in (302, 307):
                        redirect_url = resp.headers.get("Location", "")
                        resp = _requests.put(
                            redirect_url,
                            data=body,
                            headers=headers,
                            allow_redirects=False,
                            timeout=300,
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
                        "批次 %d/%d 完成：%d 行，fe=%s, label=%s, loaded=%s",
                        batch_idx + 1, total_batches, len(batch_rows),
                        node_addr, label, result.get("NumberLoadedRows"),
                    )
                    last_err = None
                    break
                except Exception as e:
                    logger.warning("批次 %d 节点 %s 失败，尝试下一个: %s", batch_idx + 1, node_addr, e)
                    last_err = e

            if last_err is not None:
                raise RuntimeError(
                    f"批次 {batch_idx + 1}/{total_batches} 所有 FE 节点均失败，label={label}"
                ) from last_err

            # 批次间隔，最后一批不等待
            if batch_idx < total_batches - 1 and self.stream_load_batch_interval > 0:
                time.sleep(self.stream_load_batch_interval)

        logger.info("Stream Load 全部完成：共 %d 行，%d 批", len(all_rows), total_batches)
        return all_ids

    # ---------- 删除 ----------
    def delete(self, ref_doc_id: str, **kwargs: Any) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM `{self.table}` WHERE doc_id = %s",
                    (ref_doc_id,),
                )
        finally:
            conn.close()

    def clear(self) -> None:
        """清空表（重建索引时用）。"""
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE `{self.table}`")
        finally:
            conn.close()

    # ---------- 检索 ----------
    def query(
        self, query: VectorStoreQuery, **kwargs: Any
    ) -> VectorStoreQueryResult:
        if query.query_embedding is None:
            raise ValueError("query_embedding 不能为空")

        emb_str = "[" + ",".join(str(float(x)) for x in query.query_embedding) + "]"
        top_k = query.similarity_top_k

        # cosine_similarity 越大越相似，降序；l2_distance 越小越近，升序
        if self.metric_type == "l2_distance":
            score_fn = "approx_l2_distance"
            order = "ASC"
        else:
            score_fn = "approx_cosine_similarity"
            order = "DESC"

        # ORDER BY 必须直接写函数调用（不能用别名），否则 HNSW 索引不会被命中。
        # 参数顺序：(constant_array, vector_column)
        fn_call = f"{score_fn}({emb_str}, embedding)"
        sql = f"""
            SELECT id, chunk_text, metadata,
                   {fn_call} AS score
            FROM `{self.table}`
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

        nodes: List[TextNode] = []
        similarities: List[float] = []
        ids: List[str] = []
        for node_id, chunk_text, meta_json, score in records:
            if isinstance(meta_json, dict):
                metadata = meta_json
            elif meta_json:
                metadata = json.loads(meta_json)
            else:
                metadata = {}
            try:
                node = metadata_dict_to_node(metadata)
                node.set_content(chunk_text)
            except Exception:
                node = TextNode(id_=node_id, text=chunk_text, metadata=metadata)
            nodes.append(node)
            ids.append(node_id)
            similarities.append(float(score))

        return VectorStoreQueryResult(
            nodes=nodes, similarities=similarities, ids=ids
        )
