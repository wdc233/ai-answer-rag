"""服务层：RAG 策略包。

策略模式 —— 所有路由目标实现统一接口 BaseStrategy，
通过 RouterService 按分类结果调度。
"""
from app.service.strategies.base import BaseStrategy, StrategyResult
from app.service.strategies.standard_rag import StandardRAGStrategy
from app.service.strategies.graph_rag import GraphRAGPlaceholder, GraphRAGStrategy
from app.service.strategies.agentic_rag import AgenticRAGPlaceholder

__all__ = [
    "BaseStrategy",
    "StrategyResult",
    "StandardRAGStrategy",
    "GraphRAGPlaceholder",
    "GraphRAGStrategy",
    "AgenticRAGPlaceholder",
]
