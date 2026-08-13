"""组件层：问题路由分类器。

用 LLM 对用户问题分类，判断应走哪种 RAG 策略：
  - simple：事实性、单跳 FAQ
  - multi_hop：跨文档关系推理
  - multi_turn：多轮交互、工具调用
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from app.config import Settings
from app.module.llm import build_llm

logger = logging.getLogger(__name__)

from app.module.prompts import CLASSIFIER_PROMPT

_VALID_CLASSIFICATIONS = frozenset({"simple", "multi_hop", "multi_turn"})


@dataclass
class ClassificationResult:
    """分类结果。"""
    classification: str   # "simple" | "multi_hop" | "multi_turn"
    confidence: float     # 0.0 ~ 1.0
    reasoning: str        # 简要推理


class QuestionClassifier:
    """LLM 驱动的问题分类器。"""

    def __init__(self, cfg: Settings) -> None:
        self._cfg = cfg
        self._threshold = cfg.classifier_confidence_threshold
        # 分类专用模型，为空时复用 LLM 模型
        if cfg.classifier_model:
            self._llm = build_llm_for_classifier(cfg)
            self._model_name = cfg.classifier_model
        else:
            self._llm = build_llm(cfg)
            self._model_name = cfg.llm_model
        logger.info("分类器就绪 | model=%s threshold=%.2f", self._model_name, self._threshold)

    def classify(self, question: str) -> ClassificationResult:
        """对问题进行分类。

        LLM 调用失败或返回无效结果时，回退到 simple。
        """
        try:
            prompt = CLASSIFIER_PROMPT.format(question=question)
            resp = self._llm.complete(prompt)
            raw = str(resp).strip()
            logger.debug("分类器原始响应: %s", raw[:300])
            return self._parse(raw)
        except Exception:
            logger.warning("分类器调用失败，回退 simple", exc_info=True)
            return ClassificationResult(
                classification="simple",
                confidence=0.0,
                reasoning="fallback: LLM call failed",
            )

    def _parse(self, raw: str) -> ClassificationResult:
        """解析 LLM 返回的 JSON。"""
        # 尝试直接解析
        candidates = [raw]
        # 尝试去掉可能的代码块围栏
        if raw.startswith("```"):
            lines = raw.splitlines()
            inner = [l for l in lines if not l.startswith("```")]
            candidates.append("\n".join(inner).strip())

        for candidate in candidates:
            try:
                data = json.loads(candidate)
                classification = str(data.get("classification", "")).strip().lower()
                confidence = float(data.get("confidence", 0.0))
                reasoning = str(data.get("reasoning", ""))
                if classification in _VALID_CLASSIFICATIONS:
                    return ClassificationResult(
                        classification=classification,
                        confidence=max(0.0, min(1.0, confidence)),
                        reasoning=reasoning,
                    )
            except (json.JSONDecodeError, ValueError, TypeError):
                continue

        logger.warning("分类器返回无效 JSON，回退 simple | raw=%s", raw[:200])
        return ClassificationResult(
            classification="simple",
            confidence=0.0,
            reasoning="fallback: invalid response format",
        )


def build_llm_for_classifier(cfg: Settings):
    """构造分类专用 LLM。与 build_llm 相同，仅 model 不同。"""
    from llama_index.llms.openai_like import OpenAILike

    return OpenAILike(
        model=cfg.classifier_model,
        api_base=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        is_chat_model=True,
        temperature=0.0,  # 分类任务不需要多样性
    )
