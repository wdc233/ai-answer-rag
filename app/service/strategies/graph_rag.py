"""GraphRAG 占位策略。

问题被分类为 multi_hop 时路由到此，返回明确的 "暂未实现" 消息。
不静默降级到 Standard RAG —— 避免答非所问。
"""
from __future__ import annotations

from app.service.strategies.base import BaseStrategy, StrategyResult


class GraphRAGPlaceholder(BaseStrategy):
    """GraphRAG 占位 —— 返回明确的 "未实现" 消息，不走标准 RAG 回退。"""

    @property
    def name(self) -> str:
        return "multi_hop"

    def execute(self, question: str) -> StrategyResult:
        _ = question  # 占位不使用
        return StrategyResult(
            answer=(
                "该问题涉及多跳推理（multi-hop），"
                "需要跨文档关系推理能力。\n\n"
                "**GraphRAG 策略暂未实现**，将在后续版本中支持。"
            ),
            sources=[],
            strategy_used=self.name,
        )
