"""知识图谱实体关系抽取器。

提供：
  - GraphExtractor：抽象接口
  - LLMGraphExtractor：基于 LLM 的抽取实现
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any

from app.module.prompts import GRAPH_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


class GraphExtractor(ABC):
    """实体关系抽取器抽象接口。"""

    @abstractmethod
    def extract(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """从文本中抽取实体和关系。

        Args:
            text: Chunk 文本内容
            metadata: {"chunk_id": ..., "file_id": ..., "file_name": ...}

        Returns:
            {
                "entities": [{"id": "e1", "name": "...", "normalized_name": "...",
                              "label": "Product", "attributes": {}}],
                "relations": [{"source": "e1", "target": "e2", "label": "PART_OF", "text": "..."}]
            }
        """
        ...


class LLMGraphExtractor(GraphExtractor):
    """基于 LLM 的实体关系抽取器。

    使用项目中的 LLM 实例（OpenAI 兼容协议），通过 RASCEF 提示词进行抽取。
    """

    def __init__(self, llm, model_name: str = "unknown") -> None:
        """
        Args:
            llm: llama_index LLM 实例（OpenAILike）
            model_name: 模型名（用于日志）
        """
        self._llm = llm
        self._model_name = model_name

    def extract(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """LLM 实体关系抽取。"""
        prompt = GRAPH_EXTRACTION_PROMPT.format(
            text=text,
            file_name=metadata.get("file_name", "unknown"),
        )

        try:
            resp = self._llm.complete(prompt)
            raw = str(resp).strip()
            logger.debug("图谱抽取原始响应: %s", raw[:300])

            return self._parse(raw)
        except Exception:
            logger.warning(
                "图谱抽取失败 chunk_id=%s，返回空结果",
                metadata.get("chunk_id", "?"),
                exc_info=True,
            )
            return {"entities": [], "relations": []}

    def _parse(self, raw: str) -> Dict[str, Any]:
        """解析 LLM 返回的 JSON。"""
        candidates = [raw]

        # 尝试去掉代码块围栏
        if raw.startswith("```"):
            lines = raw.splitlines()
            inner = [l for l in lines if not l.startswith("```")]
            candidates.append("\n".join(inner).strip())

        for candidate in candidates:
            try:
                data = json.loads(candidate)
                entities = data.get("entities", [])
                relations = data.get("relations", [])
                if isinstance(entities, list) and isinstance(relations, list):
                    return {
                        "entities": entities,
                        "relations": relations,
                    }
            except (json.JSONDecodeError, ValueError, TypeError):
                continue

        logger.warning("图谱抽取 JSON 解析失败，返回空结果 | raw=%s", raw[:200])
        return {"entities": [], "relations": []}
