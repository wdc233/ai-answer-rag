"""策略接口抽象基类。

所有 RAG 策略（StandardRAG / GraphRAG / AgenticRAG）必须实现此接口，
确保 RouterService 可统一调度。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from app.shared_schemas import SourceChunk


class StrategyResult(BaseModel):
    """所有策略的统一返回模型。"""
    answer: str = ""
    sources: list[SourceChunk] = Field(default_factory=list)
    strategy_used: str = ""  # "simple" | "multi_hop" | "multi_turn"


class BaseStrategy(ABC):
    """策略接口 —— 所有 RAG 策略必须实现此接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略名称，与路由 key 一致。"""
        ...

    @abstractmethod
    def execute(self, question: str) -> StrategyResult:
        """执行策略并返回结果。

        所有策略（包括占位策略）都必须返回 StrategyResult。
        """
        ...
