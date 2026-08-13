"""服务层：RAG 路由引擎。

RouterService 是所有问答入口（API / Bot）的统一路由层。
任何问答请求都必须经过 route() 方法，确保策略路由、分类降级、埋点追踪的全局一致。

路由流程：
  mode="auto" → QuestionClassifier 分类 → 按置信度路由/降级
  mode=显式值 → 跳过分类器，直接执行对应策略

支持 GraphRAG 策略的自动启用：当 NEO4J_ENABLED=true 时，
multi_hop 路由使用真实的 GraphRAGStrategy 替代占位。
"""
from __future__ import annotations

import logging
from typing import Optional

from llama_index.core import VectorStoreIndex

from app.config import Settings
from app.module.chunk_store import ChunkTextStore
from app.module.classifier import QuestionClassifier
from app.module.graph.graph_retriever import GraphRetriever
from app.module.graph.neo4j_client import Neo4jClient
from app.module.vector_backends import VectorBackend
from app.service.strategies import (
    AgenticRAGPlaceholder,
    BaseStrategy,
    GraphRAGPlaceholder,
    GraphRAGStrategy,
    StandardRAGStrategy,
    StrategyResult,
)

logger = logging.getLogger(__name__)

_VALID_MODES = frozenset({"auto", "simple", "multi_hop", "multi_turn"})


class RouterService:
    """路由引擎：分类 → 调度 → 执行。"""

    def __init__(
        self,
        index: VectorStoreIndex,
        cfg: Settings,
        vector_backend: Optional[VectorBackend] = None,
        chunk_store: Optional[ChunkTextStore] = None,
        neo4j_client: Optional[Neo4jClient] = None,
        image_index_store=None,
        image_store=None,
    ) -> None:
        self._cfg = cfg
        self._classifier = QuestionClassifier(cfg)
        self._vector_backend = vector_backend
        self._chunk_store = chunk_store
        self._neo4j_client = neo4j_client

        # StandardRAG 始终可用（分离模式直查向量后端 + 文本库）
        simple_strategy = StandardRAGStrategy(
            index, cfg,
            vector_backend=vector_backend,
            chunk_store=chunk_store,
            image_index_store=image_index_store,
            image_store=image_store,
        )

        # GraphRAG：Neo4j 可用则启用真实策略，否则占位
        if (
            cfg.neo4j_enabled
            and neo4j_client is not None
            and neo4j_client.available
            and vector_backend is not None
            and chunk_store is not None
        ):
            graph_vector_store = self._build_graph_vector_store(cfg)
            graph_retriever = GraphRetriever(
                cfg, neo4j_client, graph_vector_store=graph_vector_store
            )
            multi_hop_strategy: BaseStrategy = GraphRAGStrategy(
                cfg=cfg,
                vector_backend=vector_backend,
                chunk_store=chunk_store,
                graph_retriever=graph_retriever,
                image_index_store=image_index_store,
                image_store=image_store,
            )
            logger.info("GraphRAG 策略已启用（Neo4j）")
        else:
            reasons = []
            if not cfg.neo4j_enabled:
                reasons.append("NEO4J_ENABLED=false")
            if neo4j_client is None or not neo4j_client.available:
                reasons.append("Neo4j 不可用")
            multi_hop_strategy = GraphRAGPlaceholder(
                reason="暂未配置: " + ", ".join(reasons) if reasons else "暂未实现"
            )
            logger.info("GraphRAG 策略使用占位: %s", ", ".join(reasons) if reasons else "暂未实现")

        self._strategies: dict[str, BaseStrategy] = {
            "simple": simple_strategy,
            "multi_hop": multi_hop_strategy,
            "multi_turn": AgenticRAGPlaceholder(),
        }

    # ---- 对外方法 ----

    def route(self, question: str, mode: str = "auto") -> StrategyResult:
        """路由入口。

        Args:
            question: 用户问题
            mode: "auto" | "simple" | "multi_hop" | "multi_turn"

        Returns:
            StrategyResult: 策略执行结果
        """
        if mode not in _VALID_MODES:
            logger.warning("无效 mode=%r，降级为 auto", mode)
            mode = "auto"

        strategy_name = self._resolve_strategy(question, mode)
        strategy = self._strategies[strategy_name]

        q_short = (question or "").replace("\n", " ")[:80]
        logger.info("路由 → %s | mode=%s | question=%s", strategy_name, mode, q_short)
        try:
            result = strategy.execute(question)
        except Exception:
            # 记录定位信息后继续抛出，由 HTTP 层统一返回错误
            logger.exception(
                "策略执行异常 | strategy=%s | mode=%s | question=%s",
                strategy_name, mode, q_short,
            )
            raise
        result.strategy_used = strategy_name
        return result

    def classify(self, question: str) -> str:
        """仅分类（不执行），供 SSE 端点提前确定策略名称。

        Returns:
            策略名称："simple" | "multi_hop" | "multi_turn"
        """
        return self._resolve_strategy(question, "auto")

    def get_strategy(self, name: str) -> BaseStrategy:
        """获取指定名称的策略实例。"""
        return self._strategies[name]

    # ---- 内部 ----

    def _build_graph_vector_store(self, cfg: Settings):
        """构建图向量索引（实体/三元组向量）。失败返回 None，仅回退种子权重。"""
        try:
            from app.service.rag_service import get_graph_vector_store

            return get_graph_vector_store(cfg)
        except Exception as e:
            logger.warning("图向量索引创建失败，图检索仅用向量RAG反馈: %s", e)
            return None

    def _resolve_strategy(self, question: str, mode: str) -> str:
        """确定最终策略名称。"""
        if mode != "auto":
            return mode

        classification = self._classifier.classify(question)
        strategy_name = classification.classification

        # 置信度不足 → 降级到 simple
        if classification.confidence < self._cfg.classifier_confidence_threshold:
            logger.info(
                "分类置信度 %.3f < 阈值 %.3f，降级为 simple | reasoning=%s",
                classification.confidence,
                self._cfg.classifier_confidence_threshold,
                classification.reasoning,
            )
            strategy_name = "simple"

        return strategy_name
