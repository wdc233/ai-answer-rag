"""Bot 服务：轮询 Apache Answer 未回答问题 → RAG 检索 → 置信度判断 → 发帖。"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from llama_index.core import VectorStoreIndex

from app.config import Settings
from app.module.answer_client import AnswerClient
from app.service.rag_service import get_rag_components
from app.service.router_service import RouterService

logger = logging.getLogger(__name__)

# 持久化已处理问题 ID，避免重复回答
_STATE_FILE = Path(__file__).resolve().parents[2] / "data" / "bot_state.json"

# 同一问题已有 bot 回答时的标志（匹配 BOT_ANSWER_HEADER 前缀）
_BOT_MARKER = "以下内容由数据平台知识库 AI 辅助生成"


def _load_state() -> set[str]:
    if _STATE_FILE.exists():
        try:
            return set(json.loads(_STATE_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    return set()


def _save_state(seen: set[str]) -> None:
    _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _STATE_FILE.write_text(
        json.dumps(sorted(seen), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _already_bot_answered(answers_data: dict[str, Any]) -> bool:
    """检查回答列表中是否已有 bot 发的回答。"""
    items = answers_data.get("data", )
    if isinstance(items, dict):
        items = items.get("list", [])
    for ans in items or []:
        content = ans.get("content", "")
        if _BOT_MARKER in content:
            return True
    return False


def _query_rag(router: RouterService, question: str) -> tuple[str, float]:
    """调用 RAG 路由，返回 (answer_text, max_similarity_score)。"""
    result = router.route(question, mode="auto")
    # 取 source nodes 的最高相似度分数
    max_score = max(
        (s.score for s in result.sources if s.score is not None),
        default=0.0,
    )
    return result.answer, max_score


def run_bot(cfg: Settings, index: VectorStoreIndex) -> None:
    """启动机器人主循环（阻塞）。"""
    client = AnswerClient(cfg.answer_base_url, api_key=cfg.answer_api_key)
    if cfg.answer_api_key:
        logger.info("Apache Answer 使用 API Key 认证")
    else:
        client.login(cfg.answer_email, cfg.answer_password)

    chunk_store, vector_backend, neo4j_client = get_rag_components(cfg)
    router = RouterService(
        index, cfg,
        vector_backend=vector_backend,
        chunk_store=chunk_store,
        neo4j_client=neo4j_client,
    )
    seen: set[str] = _load_state()

    logger.info(
        "Bot 启动 | order=%s interval=%ds min_similarity=%.2f dry_run=%s",
        cfg.bot_question_order,
        cfg.bot_poll_interval,
        cfg.bot_min_similarity,
        cfg.bot_dry_run,
    )

    while True:
        try:
            _poll_once(cfg, client, router, seen)
        except Exception:
            logger.exception("轮询异常，等待下次重试")
        time.sleep(cfg.bot_poll_interval)


def _poll_once(
    cfg: Settings,
    client: AnswerClient,
    router: RouterService,
    seen: set[str],
) -> None:
    result = client.list_questions(
        order=cfg.bot_question_order,
        page=1,
        page_size=cfg.bot_page_size,
    )
    questions = result.get("data", {}).get("list", [])
    logger.info("本轮拉取 %d 个问题", len(questions))

    processed = 0
    for q in questions:
        qid: str = q.get("id", "")
        title: str = q.get("title", "")
        answer_count: int = q.get("answer_count", 0)

        if not qid or not title:
            continue

        # 跳过本次运行已处理过的
        if qid in seen:
            continue

        # 如果有回答，检查是否已有 bot 回答；无回答则直接处理
        if answer_count > 0:
            try:
                answers_data = client.get_answers(qid)
                if _already_bot_answered(answers_data):
                    seen.add(qid)
                    continue
            except Exception:
                logger.warning("获取问题 %s 的回答列表失败，跳过", qid)
                continue

        # 获取完整题目内容
        try:
            detail = client.get_question(qid)
            content: str = detail.get("data", {}).get("content", "")
        except Exception:
            logger.warning("获取问题 %s 详情失败，跳过", qid)
            continue

        question_text = f"{title}\n\n{content}".strip()

        # RAG 检索（统一走路由）
        try:
            answer_text, score = _query_rag(router, question_text)
        except Exception:
            logger.warning("RAG 检索问题 %s 失败，跳过", qid)
            continue

        logger.info(
            "问题 %s | 相似度=%.3f | 阈值=%.3f | 标题: %s",
            qid, score, cfg.bot_min_similarity, title[:60],
        )

        if score < cfg.bot_min_similarity:
            logger.info("  → 相似度不足，跳过不发帖")
            seen.add(qid)
            continue

        # 发帖
        if cfg.bot_dry_run:
            logger.info("  → [DRY RUN] 不发帖，回答预览:\n%s", answer_text[:300])
        else:
            try:
                client.post_answer(qid, answer_text)
                logger.info("  → 已发帖回答问题 %s", qid)
                processed += 1
            except Exception:
                logger.exception("  → 发帖失败，问题 %s", qid)
                continue

        seen.add(qid)

    _save_state(seen)
    logger.info("本轮结束，新发帖 %d 条，累计已处理 %d 个问题", processed, len(seen))
