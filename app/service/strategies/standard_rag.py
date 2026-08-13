"""StandardRAG 策略：召回 → rerank → LLM 生成（现有完整流水线）。"""
from __future__ import annotations

import logging
from typing import Optional

from llama_index.core import VectorStoreIndex

from app.shared_schemas import SourceChunk
from app.config import Settings
from app.module.image_index_store import ImageIndexStore
from app.module.image_storage import ImageStore
from app.module.source_utils import extract_sources_from_response
from app.module.vector_backends import VectorBackend
from app.module.chunk_store import ChunkTextStore
from app.service.rag_service import create_query_engine, create_query_engine_from_backend
from app.service.strategies.base import BaseStrategy, StrategyResult

logger = logging.getLogger(__name__)


class StandardRAGStrategy(BaseStrategy):
    """标准 RAG：向量检索 → rerank → LLM 生成。

    分离模式（注入 vector_backend + chunk_store）时直查向量后端与文本库，
    不依赖 VectorStoreIndex；否则回退到传统 index.as_query_engine。
    """

    def __init__(
        self,
        index: VectorStoreIndex,
        cfg: Settings,
        vector_backend: Optional[VectorBackend] = None,
        chunk_store: Optional[ChunkTextStore] = None,
        image_index_store: Optional[ImageIndexStore] = None,
        image_store: Optional[ImageStore] = None,
    ) -> None:
        self._index = index
        self._cfg = cfg
        self._vector_backend = vector_backend
        self._chunk_store = chunk_store
        self._image_index_store = image_index_store
        self._image_store = image_store

    @property
    def name(self) -> str:
        return "simple"

    def execute(self, question: str) -> StrategyResult:
        # 分离模式（优先）：向量后端 + 文本库直查
        if self._vector_backend is not None and self._chunk_store is not None:
            try:
                query_fn = create_query_engine_from_backend(
                    self._cfg, self._vector_backend, streaming=False
                )
                response = query_fn(question)
                return self._result(response)
            except Exception as e:
                logger.warning("分离模式查询失败，回退传统引擎: %s", e)

        # 传统模式：VectorStoreIndex 查询引擎
        engine = create_query_engine(self._index, self._cfg, streaming=False)
        response = engine.query(question)
        return self._result(response)

    def _result(self, response) -> StrategyResult:
        sources = extract_sources_from_response(
            response,
            image_index_store=self._image_index_store,
            image_store=self._image_store,
        )
        return StrategyResult(
            answer=str(response),
            sources=sources,
            strategy_used=self.name,
        )
