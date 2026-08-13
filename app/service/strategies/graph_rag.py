"""GraphRAG 策略：向量检索 + Neo4j 图检索 → RRF 融合 → Rerank → LLM 生成。

当 Neo4j 未配置时，回退为带说明的占位消息。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple
from llama_index.core.schema import TextNode

from app.config import Settings
from app.module.chunk_store import ChunkTextStore
from app.module.graph.graph_retriever import GraphRetriever, fuse_chunk_rankings
from app.module.image_index_store import ImageIndexStore
from app.module.image_storage import ImageStore
from app.module.llm import build_embedding, build_llm
from app.module.prompts import QA_PROMPT_TMPL
from app.module.rerank import OpenAILikeRerank, OpenAILikeRerankPostprocessor
from app.module.source_utils import extract_sources_from_response
from app.module.vector_backends import VectorBackend
from app.service.strategies.base import BaseStrategy, StrategyResult
from app.shared_schemas import SourceChunk

logger = logging.getLogger(__name__)


class GraphRAGPlaceholder(BaseStrategy):
    """GraphRAG 占位 —— 返回明确的 "未实现" / "未配置" 消息。"""

    def __init__(self, reason: str = "暂未实现") -> None:
        self._reason = reason

    @property
    def name(self) -> str:
        return "multi_hop"

    def execute(self, question: str) -> StrategyResult:
        _ = question
        return StrategyResult(
            answer=(
                f"该问题涉及多跳推理（multi-hop），需要跨文档关系推理能力。\n\n"
                f"**GraphRAG 策略{self._reason}**，将在后续版本中支持。"
            ),
            sources=[],
            strategy_used=self.name,
        )


class GraphRAGStrategy(BaseStrategy):
    """GraphRAG：向量检索 + 图检索增强。

    流程：
      1. 向量化问题 → 向量后端检索 (top_k)
      2. 图检索：关键词 → Neo4j 实体匹配 → PPR → 图相关 Chunks
      3. RRF 融合两路结果
      4. Rerank + LLM 生成
    """

    def __init__(
        self,
        cfg: Settings,
        vector_backend: Optional[VectorBackend] = None,
        chunk_store: Optional[ChunkTextStore] = None,
        graph_retriever: Optional[GraphRetriever] = None,
        embedding_fn=None,
        image_index_store: Optional[ImageIndexStore] = None,
        image_store: Optional[ImageStore] = None,
    ) -> None:
        self._cfg = cfg
        self._vector_backend = vector_backend
        self._chunk_store = chunk_store
        self._graph_retriever = graph_retriever
        self._image_index_store = image_index_store
        self._image_store = image_store

        # Embedding（懒初始化）
        self._embed_fn = embedding_fn
        # Rerank
        self._reranker = OpenAILikeRerankPostprocessor(
            rerank_client=OpenAILikeRerank(
                api_base=cfg.rerank_base_url,
                api_key=cfg.rerank_api_key,
                model_name=cfg.rerank_model,
            ),
            top_n=cfg.rerank_top_n,
        )
        # 融合参数
        self._vector_weight = cfg.fusion_vector_weight
        self._graph_weight = cfg.fusion_graph_weight
        self._rrf_k = cfg.fusion_rrf_k

    @property
    def name(self) -> str:
        return "multi_hop"

    @property
    def graph_available(self) -> bool:
        return (
            self._graph_retriever is not None
            and self._graph_retriever.available
        )

    def execute(self, question: str) -> StrategyResult:
        """执行 GraphRAG 检索与生成。"""
        # 向量检索
        if self._vector_backend is None or self._chunk_store is None:
            return self._fallback(question, "向量后端未配置")

        try:
            # 1. 向量化
            emb_fn = self._get_embedding_fn()
            query_vec = emb_fn.get_text_embedding(question)
        except Exception as e:
            logger.warning("向量化失败: %s", e)
            return self._fallback(question, f"向量化失败: {e}")

        try:
            # 2. 向量检索
            vec_hits = self._vector_backend.search(query_vec, self._cfg.similarity_top_k)
        except Exception as e:
            logger.warning("向量检索失败: %s", e)
            return self._fallback(question, f"向量检索失败: {e}")

        if not vec_hits:
            return StrategyResult(
                answer="未找到与问题相关的知识，请联系管理员补充知识库。",
                sources=[],
                strategy_used=self.name,
            )

        # 3. 查文本
        chunk_ids = [cid for cid, _ in vec_hits]
        score_map = {cid: score for cid, score in vec_hits}
        records = self._chunk_store.get_by_chunk_ids(chunk_ids)

        base_chunks = [
            {
                "chunk_id": rec["chunk_id"],
                "score": score_map.get(rec["chunk_id"], 0.0),
                "content": rec["content"],
            }
            for rec in records
        ]

        # 4. 图检索（如可用）
        graph_chunks: List[dict] = []
        if self.graph_available:
            try:
                graph_chunks = self._graph_retriever.retrieve(question, base_chunks)
                logger.info(
                    "GraphRAG：图检索获得 %d 个 Chunk，参与 RRF 融合",
                    len(graph_chunks),
                )
            except Exception as e:
                logger.warning("图检索失败，仅用向量结果: %s", e)

        # 5. RRF 融合
        fused = fuse_chunk_rankings(
            base_chunks,
            graph_chunks,
            vector_weight=self._vector_weight,
            graph_weight=self._graph_weight,
            rrf_k=self._rrf_k,
        )

        # 6. 组装 TextNode → Rerank
        nodes_for_rerank = self._assemble_nodes(fused, records)

        # 7. Rerank
        from llama_index.core import QueryBundle
        query_bundle = QueryBundle(query_str=question)
        reranked = self._reranker.postprocess_nodes(
            [
                _to_node_with_score(n)
                for n in nodes_for_rerank
            ],
            query_bundle=query_bundle,
        )

        # 8. LLM 生成
        answer, sources = self._generate(
            question, reranked
        )

        return StrategyResult(
            answer=answer,
            sources=sources,
            strategy_used=self.name,
        )

    # ---------- 内部方法 ----------

    def _get_embedding_fn(self):
        if self._embed_fn is not None:
            return self._embed_fn
        self._embed_fn = build_embedding(self._cfg)
        return self._embed_fn

    def _assemble_nodes(
        self,
        fused: List[dict],
        records: List[dict],
    ) -> List[dict]:
        """将融合后的 chunk 信息与 text records 组装。"""
        rec_map = {r["chunk_id"]: r for r in records}
        result = []
        seen = set()
        for chunk in fused:
            cid = chunk.get("chunk_id", "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            rec = rec_map.get(cid, {})
            result.append({
                "chunk_id": cid,
                "content": rec.get("content", chunk.get("content", "")),
                "score": chunk.get("fusion_score", chunk.get("score", 0.0)),
                "source": rec.get("metadata", {}).get("file_path", rec.get("metadata", {}).get("relative_path", "")),
            })
        return result

    def _generate(
        self,
        question: str,
        reranked_nodes: list,
    ) -> Tuple[str, List[SourceChunk]]:
        """LLM 生成答案（复用 QA_PROMPT_TMPL）。"""
        from llama_index.core.response_synthesizers import get_response_synthesizer
        from llama_index.core import PromptTemplate

        llm = build_llm(self._cfg)
        synthesizer = get_response_synthesizer(
            llm=llm,
            text_qa_template=PromptTemplate(QA_PROMPT_TMPL),
            streaming=False,
        )
        response = synthesizer.synthesize(query=question, nodes=reranked_nodes)

        sources = extract_sources_from_response(
            response,
            image_index_store=self._image_index_store,
            image_store=self._image_store,
        )

        return str(response), sources

    def _fallback(self, question: str, reason: str) -> StrategyResult:
        """回退：GraphRAG 不可用时的降级响应。"""
        _ = question
        return StrategyResult(
            answer=(
                f"该问题需要多跳推理能力，但 GraphRAG 组件未就绪（{reason}）。\n\n"
                "建议：\n"
                "- 联系管理员配置 Neo4j 图数据库\n"
                "- 或使用 `mode=simple` 进行标准问答"
            ),
            sources=[],
            strategy_used=self.name,
        )


def _to_node_with_score(node_dict: dict):
    """将 dict 转为 LlamaIndex NodeWithScore。"""
    from llama_index.core.schema import NodeWithScore

    n = TextNode(
        id_=node_dict.get("chunk_id", ""),
        text=node_dict.get("content", ""),
        metadata={"source": node_dict.get("source", "")},
    )
    return NodeWithScore(node=n, score=node_dict.get("score", 0.0))
