"""服务层：RAG 路由引擎。

RouterService 是所有问答入口（API / Bot）的统一路由层。
任何问答请求都必须经过 route() 方法，确保策略路由、分类降级、埋点追踪的全局一致。

路由流程：
  mode="auto" → QuestionClassifier 分类 → 按置信度路由/降级
  mode=显式值 → 跳过分类器，直接执行对应策略
"""
from __future__ import annotations

import logging

from llama_index.core import VectorStoreIndex

from app.config import Settings
from app.module.classifier import QuestionClassifier
from app.service.strategies import (
    AgenticRAGPlaceholder,
    BaseStrategy,
    GraphRAGPlaceholder,
    StandardRAGStrategy,
    StrategyResult,
)

logger = logging.getLogger(__name__)

_VALID_MODES = frozenset({"auto", "simple", "multi_hop", "multi_turn"})


class RouterService:
    """路由引擎：分类 → 调度 → 执行。"""

    def __init__(self, index: VectorStoreIndex, cfg: Settings) -> None:
        self._cfg = cfg
        self._classifier = QuestionClassifier(cfg)
        self._strategies: dict[str, BaseStrategy] = {
            "simple": StandardRAGStrategy(index, cfg),
            "multi_hop": GraphRAGPlaceholder(),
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

        logger.info("路由 → %s | mode=%s", strategy_name, mode)
        result = strategy.execute(question)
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
