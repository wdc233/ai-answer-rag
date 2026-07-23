"""自动问答机器人入口。

用法：
    python scripts/run_bot.py

前置：
    1. StarRocks 已启动并开启 enable_experimental_vector
    2. docs/ 目录下有文档且已完成索引构建（scripts/build_index.py）
    3. .env 已填写 ANSWER_EMAIL / ANSWER_PASSWORD 等 bot 配置
"""
import logging
import sys
from pathlib import Path

# 确保项目根目录在 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.service.bot_service import run_bot
from app.service.rag_service import load_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    cfg = get_settings()

    if not cfg.answer_email or not cfg.answer_password:
        logger.error("请在 .env 中配置 ANSWER_EMAIL 和 ANSWER_PASSWORD")
        sys.exit(1)

    logger.info("加载 RAG 索引...")
    index = load_index(cfg)
    logger.info("RAG 索引加载完成，启动 bot 轮询")

    run_bot(cfg, index)


if __name__ == "__main__":
    main()
