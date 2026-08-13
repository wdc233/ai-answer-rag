"""向量存储后端抽象接口与工厂。"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List, Tuple

logger = logging.getLogger(__name__)


class VectorBackend(ABC):
    """向量存储后端统一抽象接口。

    每个向量后端（StarRocks、Milvus、Elasticsearch）需实现此接口。
    仅负责向量存储与检索，不接触 Chunk 文本（文本统一存 StarRocks rag_chunks）。
    """

    # ---- 生命周期 ----

    @abstractmethod
    def ensure_schema(self) -> None:
        """确保向量索引/集合/表存在（幂等）。"""
        ...

    # ---- 写入 ----

    @abstractmethod
    def insert(self, chunk_id: str, vector: List[float]) -> None:
        """写入单条向量。"""
        ...

    @abstractmethod
    def batch_insert(self, entries: List[Tuple[str, List[float]]]) -> None:
        """批量写入向量。每项为 (chunk_id, embedding)。"""
        ...

    # ---- 删除 ----

    @abstractmethod
    def delete(self, chunk_id: str) -> None:
        """按 chunk_id 删除单条向量。"""
        ...

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        """按文档 ID 批量删除。需要各后端在其存储中维护 doc_id ↔ chunk_id 映射。"""
        ...

    # ---- 检索 ----

    @abstractmethod
    def search(
        self, query_vector: List[float], top_k: int
    ) -> List[Tuple[str, float]]:
        """近似最近邻检索，返回 [(chunk_id, score), ...]，按 score 降序。"""
        ...

    # ---- 清空 ----

    @abstractmethod
    def clear(self) -> None:
        """清空全部数据。"""
        ...

    # ---- 标识 ----

    @property
    @abstractmethod
    def name(self) -> str:
        """后端名称：starrocks | milvus | easysearch"""
        ...

    # ---- 分组删除（可选覆盖） ----

    def delete_batch(self, chunk_ids: List[str]) -> None:
        """按 chunk_id 列表批量删除。默认逐条调用 delete()，子类可优化。"""
        for cid in chunk_ids:
            self.delete(cid)


# ============================================================================
# 工厂
# ============================================================================

class VectorBackendFactory:
    """向量后端工厂 — 注册/创建向量后端实例。"""

    _backends: dict[str, type[VectorBackend]] = {}

    @classmethod
    def register(cls, name: str, backend_cls: type[VectorBackend]) -> None:
        """注册一个后端实现类。"""
        cls._backends[name] = backend_cls
        logger.info("注册向量后端: %s → %s", name, backend_cls.__name__)

    @classmethod
    def create(cls, name: str, **kwargs) -> VectorBackend:
        """根据名称创建后端实例。

        Args:
            name: 后端名称（starrocks | milvus | easysearch）
            **kwargs: 传递给后端构造函数的参数

        Returns:
            VectorBackend 实例

        Raises:
            ValueError: 未注册的后端名称
        """
        if name not in cls._backends:
            available = list(cls._backends.keys()) or ["<none registered>"]
            raise ValueError(
                f"不支持的向量后端: {name}，可选: {available}"
            )
        return cls._backends[name](**kwargs)  # type: ignore[call-arg]

    @classmethod
    def list_backends(cls) -> List[str]:
        """返回已注册的后端名称列表。"""
        return list(cls._backends.keys())
