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

# ---- 分类提示词（RASCEF 框架） ----

CLASSIFIER_PROMPT = (
    "# 角色\n"
    "你是一个问题路由分类器，负责判断用户问题的复杂类型并路由到合适的处理策略。"
    "你是 RAG 问答系统的第一道关卡，你的判断直接影响后续检索质量。\n\n"
    "# 上下文\n"
    "系统有三种策略：\n\n"
    "**simple** — 标准 RAG（单跳事实查询）\n"
    "定义：问题只需从单一文档或单一知识点就能完整回答，不涉及对比、关联或推理。\n"
    "典型特征：问“是什么”、“怎么配置”、“有哪些参数”、“某个命令的用法”。\n"
    "边界：即使文档中分散在多处，只要是同一主题的事实拼接，仍属 simple。\n\n"
    "**multi_hop** — GraphRAG（多跳关系推理）\n"
    "定义：问题需要跨越两个及以上独立知识单元进行关联、对比、因果推断。\n"
    "典型特征：\n"
    "  - 对比类：“A 和 B 有什么区别/优劣/对比”\n"
    "  - 排查类：“XX 出问题了，可能是哪些原因”（需要在多个可能原因间跳转）\n"
    "  - 联动类：“A 的变更如何影响 B”、“如何在 C 中集成 D”\n"
    "  - 迁移类：“从 X 迁移到 Y 需要注意什么”（涉及两套知识体系）\n"
    "关键判定：回答这个问题，是否需要从两篇以上不同主题的文档中提取信息并【推理整合】。\n\n"
    "**multi_turn** — AgenticRAG（多轮交互/工具调用）\n"
    "定义：问题是一个开放式复杂任务，无法一次回答完整，需要逐步分解、多轮交互。\n"
    "典型特征：\n"
    "  - 规划类：“从零搭建/设计/规划 XXX”、“给我一个完整的 XXX 方案”\n"
    "  - 分步类：“帮我一步步/逐步 XXX”（暗含每步都需要追问确认）\n"
    "  - 工具需求：“查一下 XXX 然后根据结果做 YYY”（隐含工具调用链）\n"
    "关键判定：这个问题一次回答能说清楚吗？如果不能，需要多轮对话才能逐步落实 → multi_turn。\n\n"
    "# 任务\n"
    "阅读用户问题，给出分类结果，包含类别、置信度、推理依据。\n\n"
    "# 分类示例\n"
    "以下示例覆盖了各类型的典型问题和容易混淆的边界情况：\n\n"
    "示例 1:\n"
    "  问题: StarRocks 的建表语法是什么？\n"
    "  分类: simple\n"
    "  置信度: 0.98\n"
    "  推理: 单一主题的事实查询，不需要关联其他知识。\n\n"
    "示例 2:\n"
    "  问题: CDH 的 NameNode HA 如何配置？\n"
    "  分类: simple\n"
    "  置信度: 0.95\n"
    "  推理: 单个配置任务的步骤查询，不涉及跨组件对比或推理。\n\n"
    "示例 3:\n"
    "  问题: StarRocks 和 GreenPlum 的查询优化器有什么区别？\n"
    "  分类: multi_hop\n"
    "  置信度: 0.95\n"
    "  推理: 需要同时理解 StarRocks 优化器和 GreenPlum 优化器的原理，然后做对比推理——回答需要跨越两套独立的知识体系并进行整合分析。\n\n"
    "示例 4:\n"
    "  问题: 调度任务失败了，可能是哪些原因？\n"
    "  分类: multi_hop\n"
    "  置信度: 0.85\n"
    "  推理: 排查类问题需要遍历调度平台、执行引擎、数据源、网络等多个可能组件，答案需要跨多个知识点做因果推断。\n\n"
    "示例 5:\n"
    "  问题: 数据从 CDH 迁移到 CDP 需要注意什么？\n"
    "  分类: multi_hop\n"
    "  置信度: 0.90\n"
    "  推理: 涉及 CDH 和 CDP 两套平台的配置、兼容性、版本差异等多维度知识，需要关联推理。\n\n"
    "示例 6:\n"
    "  问题: 我想从零搭建一个数据中台，该从哪些组件开始，逐步帮我规划。\n"
    "  分类: multi_turn\n"
    "  置信度: 0.92\n"
    "  推理: 这是一个开放式规划任务——选择哪些组件、为什么选、如何组合、后续如何扩展，每一步都需要根据前一步的结果细化，不可能一次回答完整。\n\n"
    "示例 7:\n"
    "  问题: 帮我设计一个完整的数据治理方案，包括数据标准、质量、安全、血缘。\n"
    "  分类: multi_turn\n"
    "  置信度: 0.90\n"
    "  推理: 涉及多个子领域的设计方案，每个子领域都需要深入探讨和细化，需要多轮交互才能产出可落地方案。\n\n"
    "示例 8:\n"
    "  问题: Elasticsearch 的索引模板怎么设置？\n"
    "  分类: simple\n"
    "  置信度: 0.95\n"
    "  推理: 单一功能配置查询，只是步骤可能较多，但核心仍是单跳事实查询。\n\n"
    "示例 9（易混淆）:\n"
    "  问题: 什么是数据中台？它包含哪些组件？各组件之间如何协同工作？\n"
    "  分类: multi_hop\n"
    "  置信度: 0.80\n"
    "  推理: 前半部分看似 simple FAQ，但“各组件之间如何协同”需要理解多个组件间的数据流和依赖关系——属于关系推理，整体应走 multi_hop。\n\n"
    "# 执行步骤\n"
    "请严格按以下顺序思考，不要跳过任何一步：\n"
    "1. 识别问题中的关键实体（产品名、组件名、概念、操作），统计实体数量和它们之间的关系。\n"
    "2. 判断是否匹配 multi_turn：问题是否是开放式任务？是否存在“从零/设计/规划/方案/一步步”等规划动词？一次回答能说清楚吗？→ 如果是，则 multi_turn。\n"
    "3. 判断是否匹配 multi_hop：问题是否在【对比】两个以上事物？是否在【排查】跨组件故障？是否涉及【迁移/联动/兼容性】？答案是否需要跨越两套以上独立知识体系？→ 如果是，则 multi_hop。\n"
    "4. 以上都不满足 → simple。\n\n"
    "关键提醒：对比/排查/规划类问题即使“可能有文档覆盖”，也应走对应的复杂策略，因为标准 RAG 无法完成跨文档推理整合。\n\n"
    "# 输出格式\n"
    "直接输出 JSON 对象（不要用代码块包裹）：\n"
    '{{"classification": "simple|multi_hop|multi_turn", '
    '"confidence": 0.95, '
    '"reasoning": "基于上述步骤的推理过程"}}\n\n'
    "# 硬性约束\n"
    "- 优先检查 multi_turn 和 multi_hop 的特征是否成立，只有都不成立时才选 simple。\n"
    "- 对比、排查、规划类问题不要因为“可能某篇文档有答案”而降级为 simple。\n"
    "- 如果问题同时匹配两种复杂策略，选你最确信的那个。\n"
    "- confidence 反映你对分类的确信度，低于 0.6 的系统会自动回退 simple——所以不确定时请给低 confidence 而不是强行选 simple。\n"
    "- 推理要具体，至少提及“涉及 X 个实体/知识点”或“需要 XX 类型推理”。\n\n"
    "# 用户问题\n"
    "{question}\n"
)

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
