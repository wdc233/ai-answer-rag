"""OpenAI 兼容的 Rerank 客户端与 LlamaIndex 后处理器。

约定本地 rerank 服务暴露 POST /rerank：
  入参 {model, query, documents, top_n}
  返回 {"results": [{"index": i, "score": s}, ...]}
"""
import logging
import logging
from typing import Any, Dict, List, Optional

import requests as _requests
from pydantic import Field

logger = logging.getLogger(__name__)

from llama_index.core import QueryBundle
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore

logger = logging.getLogger(__name__)


class OpenAILikeRerank:
    """调用 /rerank 端点（标准 HTTP，不依赖 OpenAI SDK）。"""

    def __init__(self, api_base: str, api_key: str, model_name: str):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name

    def rerank(
        self, query: str, documents: List[str], top_n: int
    ) -> List[Dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        }
        resp = _requests.post(
            f"{self.api_base}/rerank",
            json=payload,
            headers=headers,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("results", data.get("data", []))


class OpenAILikeRerankPostprocessor(BaseNodePostprocessor):
    """用本地 rerank 服务对召回节点重新排序。"""

    rerank_client: OpenAILikeRerank = Field(...)
    top_n: int = Field(default=3)

    class Config:
        arbitrary_types_allowed = True

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        if not nodes:
            return nodes
        if query_bundle is None or not query_bundle.query_str:
            return nodes

        texts = [n.node.get_content() for n in nodes]
        logger.info("rerank 开始：候选 %d 篇，top_n=%d，模型=%s",
                    len(texts), self.top_n, self.rerank_client.model_name)
        try:
            results = self.rerank_client.rerank(
                query=query_bundle.query_str,
                documents=texts,
                top_n=min(self.top_n, len(texts)),
            )
        except Exception as e:
            logger.warning("rerank 调用失败，回退原顺序。Error: %s", e)
            return nodes[: self.top_n]

        if not results:
            logger.warning("rerank 返回空结果，回退原顺序")
            return nodes[: self.top_n]

        index_to_score = {
            r["index"]: r.get("score", r.get("relevance_score", 0.0))
            for r in results
            if "index" in r
        }
        new_nodes: List[NodeWithScore] = []
        for idx, score in sorted(
            index_to_score.items(), key=lambda x: x[1], reverse=True
        ):
            if 0 <= idx < len(nodes):
                new_nodes.append(
                    NodeWithScore(node=nodes[idx].node, score=float(score))
                )
        logger.info("rerank 完成：返回 %d 篇，scores=%s",
                    len(new_nodes),
                    [round(n.score, 4) for n in new_nodes])
        return new_nodes or nodes[: self.top_n]
