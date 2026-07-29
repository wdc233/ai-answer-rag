"""AgenticRAG 占位策略。

问题被分类为 multi_turn 时路由到此，返回明确的 "暂未实现" 消息。
不静默降级到 Standard RAG —— 避免答非所问。
"""
from __future__ import annotations

from app.service.strategies.base import BaseStrategy, StrategyResult


class AgenticRAGPlaceholder(BaseStrategy):
    """AgenticRAG 占位 —— 返回明确的 "未实现" 消息。"""

    @property
    def name(self) -> str:
        return "multi_turn"

    def execute(self, question: str) -> StrategyResult:
        _ = question  # 占位不使用
        return StrategyResult(
            answer=(
                "该问题需要多轮交互（multi-turn），"
                "需要逐步分解和工具调用能力。\n\n"
                "**AgenticRAG 策略暂未实现**，将在后续版本中支持。"
            ),
            sources=[],
            strategy_used=self.name,
        )
