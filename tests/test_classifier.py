"""问题路由分类器测试。

验证 QuestionClassifier 的分类、JSON 解析、异常回退逻辑，以及 RouterService 的路由决策。

真实 LLM 测试：需要 .env 中配置的 LLM 服务可访问。
Parse / 异常测试：不依赖 LLM，通过直接调用 _parse 或 mock LLM 完成。
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from app.config import Settings, get_settings
from app.module.classifier import ClassificationResult, QuestionClassifier
from app.module.prompts import CLASSIFIER_PROMPT
from app.service.strategies.base import StrategyResult

# ============================================================================
# 真实 LLM 用的问题样本
# ============================================================================

SIMPLE_QUESTIONS = [
    "StarRocks 的建表语法是什么？",
    "CDH 的 NameNode HA 如何配置？",
    "Elasticsearch 的索引模板怎么设置？",
    "REST API 有哪些接口？",
    "如何查看 StarRocks 的版本号？",
    "GreenPlum 的 gpstop 命令怎么用？",
]

MULTI_HOP_QUESTIONS = [
    "StarRocks 和 GreenPlum 的查询优化器有什么区别？",
    "数据从 CDH 迁移到 CDP 需要注意哪些兼容性问题？",
    "调度任务失败了，StarRocks 端和调度平台端各需要排查什么？",
    "Elasticsearch 和 StarRocks 在大数据场景下的检索性能对比如何？",
    "数据血缘平台如何与 DaaS 接口发布平台联动？",
]

MULTI_TURN_QUESTIONS = [
    "我想从零搭建一个数据中台，该从哪些组件开始，逐步帮我规划",
    "帮我设计一个完整的数据治理方案，包括数据标准、质量、安全、血缘",
    "我要把现有的 CDH 集群全面升级到 CDP，帮我一步步规划迁移方案",
]

# 边缘 / 模糊问题
EDGE_QUESTIONS = [
    "hello",                       # 极短，应为 simple
    "StarRocks",                   # 单个词
    "什么是数据中台？它包含哪些组件？各组件之间如何协同？",  # 看起来像 simple 但带 multi_hop 成分
]


# ============================================================================
# 测试 ClassificationResult
# ============================================================================

class TestClassificationResult:
    """ClassificationResult 数据类基础测试。"""

    def test_create_simple(self):
        r = ClassificationResult("simple", 0.95, "测试")
        assert r.classification == "simple"
        assert r.confidence == 0.95
        assert r.reasoning == "测试"

    def test_create_multi_hop(self):
        r = ClassificationResult("multi_hop", 0.88, "跨文档比较")
        assert r.classification == "multi_hop"
        assert r.confidence == 0.88

    def test_create_multi_turn(self):
        r = ClassificationResult("multi_turn", 0.75, "开放任务")
        assert r.classification == "multi_turn"


# ============================================================================
# 测试 _parse（JSON 解析，不依赖 LLM）
# ============================================================================

class TestParse:
    """测试 QuestionClassifier._parse() JSON 解析逻辑。"""

    @staticmethod
    def _make_parser():
        """返回一个只有 _parse 可用的裸实例。"""
        obj = object.__new__(QuestionClassifier)
        obj._cfg = Settings()
        obj._threshold = 0.6
        obj._model_name = "test-model"
        return obj

    # ---- 正常 JSON ----

    def test_parse_simple(self):
        c = self._make_parser()
        r = c._parse('{"classification": "simple", "confidence": 0.98, "reasoning": "事实查询"}')
        assert r.classification == "simple"
        assert r.confidence == 0.98
        assert r.reasoning == "事实查询"

    def test_parse_multi_hop(self):
        c = self._make_parser()
        r = c._parse('{"classification": "multi_hop", "confidence": 0.85, "reasoning": "跨文档对比"}')
        assert r.classification == "multi_hop"
        assert r.confidence == 0.85

    def test_parse_multi_turn(self):
        c = self._make_parser()
        r = c._parse('{"classification": "multi_turn", "confidence": 0.75, "reasoning": "多轮规划"}')
        assert r.classification == "multi_turn"

    # ---- 容错 ----

    def test_parse_strips_code_fence(self):
        """LLM 偶尔用 ```json 包裹。"""
        c = self._make_parser()
        raw = '```json\n{"classification": "simple", "confidence": 0.99, "reasoning": "test"}\n```'
        r = c._parse(raw)
        assert r.classification == "simple"
        assert r.confidence == 0.99

    def test_parse_clamps_confidence_to_range(self):
        c = self._make_parser()
        r = c._parse('{"classification": "simple", "confidence": 1.5, "reasoning": "x"}')
        assert r.confidence == 1.0
        r = c._parse('{"classification": "simple", "confidence": -0.5, "reasoning": "x"}')
        assert r.confidence == 0.0

    def test_parse_invalid_json_fallback(self):
        c = self._make_parser()
        r = c._parse("这不是 JSON")
        assert r.classification == "simple"
        assert r.confidence == 0.0
        assert "fallback" in r.reasoning

    def test_parse_empty_string(self):
        r = self._make_parser()._parse("")
        assert r.classification == "simple"

    def test_parse_extra_whitespace(self):
        c = self._make_parser()
        r = c._parse('  \n  {"classification": "simple", "confidence": 0.99, "reasoning": "x"}  \n  ')
        assert r.classification == "simple"
        assert r.confidence == 0.99

    def test_parse_case_insensitive(self):
        c = self._make_parser()
        assert c._parse('{"classification": "SIMPLE", "confidence": 0.8, "reasoning": ""}').classification == "simple"
        assert c._parse('{"classification": "Multi_Hop", "confidence": 0.8, "reasoning": ""}').classification == "multi_hop"
        assert c._parse('{"classification": "MULTI_TURN", "confidence": 0.8, "reasoning": ""}').classification == "multi_turn"

    def test_parse_unknown_classification_fallback(self):
        r = self._make_parser()._parse('{"classification": "unknown_type", "confidence": 0.9, "reasoning": "???"}')
        assert r.classification == "simple"
        assert r.confidence == 0.0

    def test_parse_missing_confidence_defaults_zero(self):
        r = self._make_parser()._parse('{"classification": "multi_hop"}')
        assert r.classification == "multi_hop"
        assert r.confidence == 0.0


# ============================================================================
# 真实 LLM 分类测试
# ============================================================================

@pytest.mark.real_llm
class TestClassifierRealLLM:
    """使用真实 LLM 验证分类准确性。

    前提：.env 中配置的 LLM 服务可正常访问。
    如果 LLM 不可用，这些测试会失败。
    """

    @pytest.fixture(scope="class")
    def classifier(self):
        """创建真实的分类器实例（class 级别复用）。"""
        cfg = get_settings()
        return QuestionClassifier(cfg)

    # ---- simple 类 ----

    @pytest.mark.parametrize("question", SIMPLE_QUESTIONS)
    def test_simple_questions_classify_as_simple(self, classifier, question):
        """FAQ 类问题应被正确识别为 simple。"""
        result = classifier.classify(question)
        assert result.classification == "simple", (
            f"问题 [{question}] 应归为 simple，实际 {result.classification}\n"
            f"reasoning: {result.reasoning}"
        )
        assert 0.0 <= result.confidence <= 1.0
        assert result.reasoning

    # ---- multi_hop 类 ----

    @pytest.mark.parametrize("question", MULTI_HOP_QUESTIONS)
    def test_multi_hop_questions_classify_as_multi_hop(self, classifier, question):
        """跨文档关系推理问题应被识别为 multi_hop。"""
        result = classifier.classify(question)
        assert result.classification == "multi_hop", (
            f"问题 [{question}] 应归为 multi_hop，实际 {result.classification}\n"
            f"reasoning: {result.reasoning}"
        )
        assert 0.0 <= result.confidence <= 1.0
        assert result.reasoning

    # ---- multi_turn 类 ----

    @pytest.mark.parametrize("question", MULTI_TURN_QUESTIONS)
    def test_multi_turn_questions_classify_as_multi_turn(self, classifier, question):
        """开放式规划任务应被识别为 multi_turn。"""
        result = classifier.classify(question)
        assert result.classification == "multi_turn", (
            f"问题 [{question}] 应归为 multi_turn，实际 {result.classification}\n"
            f"reasoning: {result.reasoning}"
        )
        assert 0.0 <= result.confidence <= 1.0
        assert result.reasoning

    # ---- 边缘问题 ----

    @pytest.mark.parametrize("question", EDGE_QUESTIONS)
    def test_edge_questions_return_valid_result(self, classifier, question):
        """边缘问题至少返回合法的分类结果（不至于崩溃）。"""
        result = classifier.classify(question)
        assert result.classification in ("simple", "multi_hop", "multi_turn")
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.reasoning, str)


# ============================================================================
# 异常回退测试（mock LLM）
# ============================================================================

class TestClassifierFallback:
    """LLM 异常时回退逻辑测试。"""

    @staticmethod
    def _make_classifier_with_mock():
        obj = object.__new__(QuestionClassifier)
        obj._cfg = Settings()
        obj._threshold = 0.6
        obj._model_name = "mock-model"
        obj._llm = MagicMock()
        return obj

    def test_llm_exception_fallback(self):
        c = self._make_classifier_with_mock()
        c._llm.complete.side_effect = RuntimeError("LLM 挂了")
        r = c.classify("任何问题")
        assert r.classification == "simple"
        assert r.confidence == 0.0
        assert "fallback" in r.reasoning

    def test_llm_returns_garbage(self):
        c = self._make_classifier_with_mock()
        resp = MagicMock()
        resp.__str__ = lambda s: "我不知道该怎么分类，这可能是 simple 吧"
        c._llm.complete.return_value = resp
        r = c.classify("任何问题")
        assert r.classification == "simple"
        assert r.confidence == 0.0


# ============================================================================
# RouterService 路由决策测试（真实分类器 + mock 策略）
# ============================================================================

@pytest.mark.real_llm
class TestRouterServiceRealClassifier:
    """使用真实分类器的 RouterService，仅 mock 掉策略执行部分。

    这样只验证路由决策是否正确，不依赖真实的 VectorStoreIndex。
    """

    @pytest.fixture(scope="class")
    def router(self):
        """真实分类器 + mock 策略的 RouterService."""
        from app.service.router_service import RouterService

        cfg = get_settings()
        obj = object.__new__(RouterService)
        obj._cfg = cfg
        obj._classifier = QuestionClassifier(cfg)

        # mock 策略
        def _make_mock(name):
            m = MagicMock()
            m.name = name
            m.execute.return_value = StrategyResult(
                answer=f"[{name}] 策略响应",
                sources=[],
                strategy_used=name,
            )
            return m

        obj._strategies = {
            "simple": _make_mock("simple"),
            "multi_hop": _make_mock("multi_hop"),
            "multi_turn": _make_mock("multi_turn"),
        }
        return obj

    def test_auto_mode_routes_simple_question(self, router):
        """FAQ 问题 auto 模式应路由到 simple。"""
        result = router.route("StarRocks 建表语法是什么？", mode="auto")
        assert result.strategy_used == "simple", (
            f"期望路由到 simple，实际 {result.strategy_used}"
        )

    def test_auto_mode_routes_multi_hop_question(self, router):
        """关系对比问题 auto 模式应路由到 multi_hop。"""
        result = router.route("StarRocks 和 GreenPlum 查询优化器有什么区别？", mode="auto")
        assert result.strategy_used == "multi_hop", (
            f"期望路由到 multi_hop，实际 {result.strategy_used}"
        )

    def test_auto_mode_routes_multi_turn_question(self, router):
        """规划类问题 auto 模式应路由到 multi_turn。"""
        result = router.route("我想从零搭建数据中台，帮我逐步规划", mode="auto")
        assert result.strategy_used == "multi_turn", (
            f"期望路由到 multi_turn，实际 {result.strategy_used}"
        )

    def test_explicit_simple_skips_classifier(self, router):
        """显式 mode=simple 跳过分类，直接走 StandardRAG。"""
        result = router.route("A 和 B 有什么不同？", mode="simple")
        assert result.strategy_used == "simple"

    def test_explicit_multi_hop_skips_classifier(self, router):
        """显式 mode=multi_hop 跳过分类，直接走占位。"""
        result = router.route("StarRocks 建表语法", mode="multi_hop")
        assert result.strategy_used == "multi_hop"


# ============================================================================
# RouterService 纯逻辑测试（mock 分类器，不依赖 LLM）
# ============================================================================

class TestRouterServiceLogic:
    """RouterService 的降级、显式路由逻辑（mock 分类器）。"""

    @pytest.fixture
    def router(self):
        from app.service.router_service import RouterService

        cfg = Settings()
        obj = object.__new__(RouterService)
        obj._cfg = cfg
        obj._classifier = MagicMock()

        def _make_mock(name):
            m = MagicMock()
            m.name = name
            m.execute.return_value = StrategyResult(
                answer=f"[{name}]", sources=[], strategy_used=name,
            )
            return m

        obj._strategies = {
            "simple": _make_mock("simple"),
            "multi_hop": _make_mock("multi_hop"),
            "multi_turn": _make_mock("multi_turn"),
        }
        return obj

    def test_confidence_below_threshold_downgrades(self, router):
        router._classifier.classify.return_value = ClassificationResult("multi_hop", 0.40, "不确定")
        r = router.route("复杂问题", mode="auto")
        assert r.strategy_used == "simple"

    def test_invalid_mode_falls_back_to_auto(self, router):
        router._classifier.classify.return_value = ClassificationResult("simple", 0.99, "ok")
        r = router.route("问题", mode="bad_mode")
        router._classifier.classify.assert_called_once()
        assert r.strategy_used == "simple"

    def test_classify_low_confidence_returns_simple(self, router):
        router._classifier.classify.return_value = ClassificationResult("multi_hop", 0.35, "不确定")
        assert router.classify("测试") == "simple"

    def test_get_strategy(self, router):
        assert router.get_strategy("multi_hop").name == "multi_hop"


# ============================================================================
# 提示词 & 配置
# ============================================================================

class TestClassifierPrompt:
    """提示词结构完整性。"""

    def test_has_rascef_sections(self):
        for section in ["# 角色", "# 上下文", "# 任务", "# 执行步骤", "# 硬性约束", "# 用户问题"]:
            assert section in CLASSIFIER_PROMPT, f"缺少 {section}"

    def test_has_question_placeholder(self):
        assert "{question}" in CLASSIFIER_PROMPT

    def test_mentions_three_strategies(self):
        for name in ("simple", "multi_hop", "multi_turn"):
            assert name in CLASSIFIER_PROMPT, f"缺少 {name}"


class TestSettingsForClassifier:
    """分类器配置默认值。"""

    def test_defaults(self):
        s = Settings()
        assert s.classifier_confidence_threshold == 0.6
        assert s.classifier_model == ""
