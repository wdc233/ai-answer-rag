"""StandardRAG 策略：召回 → rerank → LLM 生成（现有完整流水线）。"""
from __future__ import annotations

from llama_index.core import VectorStoreIndex

from app.shared_schemas import SourceChunk
from app.config import Settings
from app.service.rag_service import create_query_engine
from app.service.strategies.base import BaseStrategy, StrategyResult


class StandardRAGStrategy(BaseStrategy):
    """标准 RAG：复用现有 create_query_engine + engine.query()。"""

    def __init__(self, index: VectorStoreIndex, cfg: Settings) -> None:
        self._index = index
        self._cfg = cfg

    @property
    def name(self) -> str:
        return "simple"

    def execute(self, question: str) -> StrategyResult:
        engine = create_query_engine(self._index, self._cfg, streaming=False)
        response = engine.query(question)
        sources = _extract_sources(response)
        return StrategyResult(
            answer=str(response),
            sources=sources,
            strategy_used=self.name,
        )


def _extract_sources(response) -> list[SourceChunk]:
    """从 LlamaIndex 响应中提取引用来源。与 routes.py 中原有逻辑一致。"""
    sources: list[SourceChunk] = []
    for sn in getattr(response, "source_nodes", []) or []:
        sources.append(
            SourceChunk(
                text=sn.node.get_content(),
                score=float(sn.score) if sn.score is not None else 0.0,
                metadata=sn.node.metadata or {},
            )
        )
    return sources
