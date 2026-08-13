"""图检索器 — 向量召回种子 + 子图 PPR + RRF 融合。

检索流程（对齐 spec §6.5 与 Yuxi 设计）：
  1. 问题向量化 → 实体向量集合检索 + 三元组向量集合检索
  2. 结合向量 RAG 反馈（base_chunks）构建多源种子权重
     - 实体直接命中：1.0
     - 三元组端点实体：0.8
     - 向量检索反馈实体：0.3
  3. 从 Neo4j 提取种子实体 1-2 hop 子图（实体 + Chunk + 边）
  4. 子图上运行 Personalized PageRank（PPR），重置向量 = 种子权重
  5. 取 Chunk 节点得分 → 返回相关 Chunks
  6. 由上层进行 RRF 融合
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.module.graph.graph_vector_store import GraphVectorStore
from app.module.graph.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


def fuse_chunk_rankings(
    base_chunks: List[Dict[str, Any]],
    graph_chunks: List[Dict[str, Any]],
    vector_weight: float = 1.0,
    graph_weight: float = 0.5,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """使用 RRF（Reciprocal Rank Fusion）融合向量检索与图检索结果。

    RRF 公式：score = weight / (k + rank)

    Args:
        base_chunks: 向量检索结果，每项含 "chunk_id" 字段
        graph_chunks: 图检索结果，每项含 "chunk_id" 字段
        vector_weight: 向量检索权重
        graph_weight: 图检索权重
        rrf_k: RRF 算法的 k 参数

    Returns:
        融合后按 fusion_score 降序排列的结果列表
    """
    if not graph_chunks:
        return base_chunks

    fused: Dict[str, Dict[str, Any]] = {}
    k = float(rrf_k)

    def _merge(chunk: Dict[str, Any], rank: int, weight: float, source: str) -> None:
        chunk_id = chunk.get("chunk_id", "")
        if not chunk_id:
            return

        score = weight / (k + rank)

        if chunk_id not in fused:
            fused[chunk_id] = {**chunk, "fusion_score": 0.0, "fusion_sources": []}

        fused[chunk_id]["fusion_score"] += score
        fused[chunk_id]["fusion_sources"].append(source)

    # 向量检索结果
    for rank, chunk in enumerate(base_chunks, start=1):
        _merge(chunk, rank, vector_weight, "base")

    # 图检索结果
    for rank, chunk in enumerate(graph_chunks, start=1):
        _merge(chunk, rank, max(graph_weight, 0.0), "graph")

    return sorted(
        fused.values(),
        key=lambda item: item.get("fusion_score", 0.0),
        reverse=True,
    )


class GraphRetriever:
    """基于向量召回 + Neo4j 子图 PPR 的图检索器。"""

    def __init__(
        self,
        cfg: Settings,
        neo4j_client: Neo4jClient,
        graph_vector_store: Optional[GraphVectorStore] = None,
        embedding_fn=None,
    ) -> None:
        self._cfg = cfg
        self._neo4j = neo4j_client
        self._graph_vec = graph_vector_store
        self._embed_fn = embedding_fn
        self._damping = cfg.graph_ppr_damping
        self._top_k = cfg.graph_ppr_top_k

    @property
    def available(self) -> bool:
        """Neo4j 是否可用。"""
        return self._neo4j.available

    def retrieve(
        self,
        query_text: str,
        base_chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """执行图检索并返回相关 Chunks。

        Args:
            query_text: 用户问题原文
            base_chunks: 向量检索结果（用于种子权重反馈，含 chunk_id）

        Returns:
            图检索相关的 Chunks（含 chunk_id 和 score）
        """
        if not self.available:
            logger.info("图检索：Neo4j 不可用，跳过图增强")
            return []

        try:
            # 1. 构建多源种子权重
            seed_weights = self._build_seed_weights(query_text, base_chunks)
            if not seed_weights:
                logger.info("图检索：未匹配到实体，跳过图增强")
                return []

            # 2. 提取 1-2 hop 子图
            node_ids, node_kinds, edges = self._extract_subgraph(list(seed_weights.keys()))
            if not node_ids:
                logger.info("图检索：种子实体无相邻子图，跳过图增强")
                return []

            # 3. 子图上运行 PPR
            scores = self._run_ppr(
                node_ids, node_kinds, edges, seed_weights, damping=self._damping
            )

            # 4. 只取 Chunk 节点的得分
            chunk_items = [
                {"chunk_id": nid, "score": round(s, 6), "source": "graph"}
                for nid, s in sorted(scores.items(), key=lambda x: x[1], reverse=True)
                if node_kinds.get(nid) == "chunk"
            ][: self._top_k]

            if not chunk_items:
                logger.info("图检索：PPR 未产生相关 Chunk")
                return []

            logger.info(
                "图检索：种子实体 %d 个，PPR 返回相关 Chunk %d 个",
                len(seed_weights), len(chunk_items),
            )
            return chunk_items

        except Exception:
            logger.warning("图检索失败，返回空结果", exc_info=True)
            return []

    # ---------- 种子权重 ----------

    def _build_seed_weights(
        self,
        query_text: str,
        base_chunks: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """构建 PPR 种子权重（多源信号取最大值）。

        1. 实体向量命中 → 1.0
        2. 三元组向量命中 → 端点实体 0.8
        3. 向量 RAG 反馈 → base_chunks 内实体 0.3
        """
        weights: Dict[str, float] = {}

        # 1&2. 向量召回实体 + 三元组（三元组端点经 Neo4j 反查）
        if self._graph_vec is not None:
            try:
                qvec = self._get_embedding_fn().get_text_embedding(query_text)
                for hit in self._graph_vec.search_entities(
                    qvec, self._cfg.graph_entity_top_k
                ):
                    eid = hit["entity_id"]
                    if eid:
                        weights[eid] = max(weights.get(eid, 0.0), 1.0)
                triple_hits = self._graph_vec.search_triples(
                    qvec, self._cfg.graph_triple_top_k
                )
                if triple_hits:
                    tids = [h["triple_id"] for h in triple_hits if h.get("triple_id")]
                    endpoints = self._triple_endpoints(tids)
                    for hit in triple_hits:
                        src, tgt = endpoints.get(hit.get("triple_id"), (None, None))
                        for eid in (src, tgt):
                            if eid:
                                weights[eid] = max(weights.get(eid, 0.0), 0.8)
            except Exception as e:
                logger.warning("图向量检索失败，仅用向量RAG反馈实体: %s", e)

        # 3. 向量 RAG 反馈实体 → 0.3
        chunk_ids = [c.get("chunk_id") for c in base_chunks[:8] if c.get("chunk_id")]
        if chunk_ids:
            try:
                for eid in self._entities_in_chunks(chunk_ids):
                    weights[eid] = max(weights.get(eid, 0.0), 0.3)
            except Exception as e:
                logger.warning("向量RAG反馈实体查询失败: %s", e)

        if weights:
            top = list(weights.items())[:10]
            logger.info("图检索：种子权重 %d 个实体: %s", len(weights), top)
        return weights

    def _get_embedding_fn(self):
        """惰性构建 embedding 函数。"""
        if self._embed_fn is None:
            from app.module.llm import build_embedding

            self._embed_fn = build_embedding(self._cfg)
        return self._embed_fn

    def _triple_endpoints(self, triple_ids: List[str]) -> Dict[str, tuple]:
        """按 triple_id 查询三元组端点实体，返回 {triple_id: (source_id, target_id)}。"""
        if not triple_ids:
            return {}
        driver = self._neo4j._get_driver()
        endpoints: Dict[str, tuple] = {}
        with driver.session(database=self._neo4j._database) as session:
            result = session.run(
                """
                MATCH (s:Entity)-[r:RELATION]->(t:Entity)
                WHERE r.triple_id IN $tids
                RETURN r.triple_id AS triple_id,
                       s.entity_id AS source, t.entity_id AS target
                """,
                tids=triple_ids,
            )
            for rec in result:
                endpoints[rec["triple_id"]] = (rec["source"], rec["target"])
        return endpoints

    def _entities_in_chunks(self, chunk_ids: List[str]) -> List[str]:
        """查询这些 Chunk 关联的所有实体 ID。"""
        driver = self._neo4j._get_driver()
        eids: List[str] = []
        with driver.session(database=self._neo4j._database) as session:
            result = session.run(
                """
                MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
                WHERE c.chunk_id IN $chunk_ids
                RETURN DISTINCT e.entity_id AS entity_id
                """,
                chunk_ids=chunk_ids,
            )
            for record in result:
                eids.append(record["entity_id"])
        return eids

    # ---------- 子图提取 ----------

    def _extract_subgraph(
        self, seed_ids: List[str]
    ) -> tuple[List[str], Dict[str, str], List[tuple]]:
        """提取种子实体 1-2 hop 邻域子图。

        Returns:
            (node_ids, node_kinds, edges)
            - node_kinds: {node_id: "entity" | "chunk"}
            - edges: [(a, b)] 无向边（RELATION + MENTIONS）
        """
        driver = self._neo4j._get_driver()
        node_kinds: Dict[str, str] = {eid: "entity" for eid in seed_ids}
        edge_set = set()

        with driver.session(database=self._neo4j._database) as session:
            # 1. 种子实体 1-2 hop 实体邻居
            result = session.run(
                """
                MATCH (s:Entity)
                WHERE s.entity_id IN $seed_ids
                OPTIONAL MATCH (s)-[:RELATION*1..2]-(n:Entity)
                RETURN s.entity_id AS s, n.entity_id AS n
                """,
                seed_ids=seed_ids,
            )
            for rec in result:
                nid = rec["n"]
                if nid:
                    node_kinds[nid] = "entity"
            entity_ids = list(node_kinds.keys())

            # 2. 子图内实体 → Chunk 的 MENTIONS 边
            result = session.run(
                """
                MATCH (e:Entity)-[:MENTIONS]->(c:Chunk)
                WHERE e.entity_id IN $entity_ids
                RETURN e.entity_id AS e, c.chunk_id AS c
                """,
                entity_ids=entity_ids,
            )
            for rec in result:
                node_kinds.setdefault(rec["c"], "chunk")
                edge_set.add((rec["e"], rec["c"]))

            # 3. 子图内实体间 RELATION 边
            result = session.run(
                """
                MATCH (a:Entity)-[:RELATION]->(b:Entity)
                WHERE a.entity_id IN $entity_ids AND b.entity_id IN $entity_ids
                RETURN a.entity_id AS a, b.entity_id AS b
                """,
                entity_ids=entity_ids,
            )
            for rec in result:
                edge_set.add((rec["a"], rec["b"]))

        return list(node_kinds.keys()), node_kinds, list(edge_set)

    # ---------- PPR ----------

    def _run_ppr(
        self,
        node_ids: List[str],
        node_kinds: Dict[str, str],
        edges: List[tuple],
        seed_weights: Dict[str, float],
        damping: float = 0.85,
        iterations: int = 30,
    ) -> Dict[str, float]:
        """在子图上运行 Personalized PageRank（纯 Python 实现）。

        Args:
            node_ids: 子图所有节点 ID
            node_kinds: {node_id: kind}
            edges: 无向边列表
            seed_weights: {node_id: seed_weight}，作为重置向量
            damping: 阻尼系数
            iterations: 迭代轮数

        Returns:
            {node_id: ppr_score}
        """
        n = len(node_ids)
        if n == 0:
            return {}
        index = {nid: i for i, nid in enumerate(node_ids)}

        # 无向邻接表
        adj: List[List[int]] = [[] for _ in range(n)]
        for a, b in edges:
            ai, bi = index.get(a), index.get(b)
            if ai is None or bi is None or ai == bi:
                continue
            adj[ai].append(bi)
            adj[bi].append(ai)

        # 重置向量（归一化）
        reset = [0.0] * n
        for nid, w in seed_weights.items():
            i = index.get(nid)
            if i is not None:
                reset[i] = max(reset[i], w)
        total = sum(reset)
        if total <= 0:
            return {}
        reset = [r / total for r in reset]

        # PPR 迭代：r_new = (1-d)*reset + d * M^T r
        d = float(damping)
        r = list(reset)
        for _ in range(iterations):
            r_new = [(1 - d) * reset[i] for i in range(n)]
            for i in range(n):
                if adj[i] and r[i] > 0:
                    out = d * r[i] / len(adj[i])
                    for j in adj[i]:
                        r_new[j] += out
            r = r_new

        return {node_ids[i]: r[i] for i in range(n)}
