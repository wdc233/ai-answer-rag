"""配置层：从环境变量 / .env 读取所有配置。"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # 生成模型 LLM
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "qwen-plus"

    # Embedding 模型
    embed_base_url: str = "http://159.1.53.236:4000/v1"
    embed_api_key: str = "EMPTY"
    embed_model: str = "Qwen3-embedding-8b"
    embed_dim: int = 4096
    embed_batch_size: int = 4

    # Rerank 模型（POST /rerank）
    rerank_base_url: str = "http://159.1.41.215:9997"
    rerank_api_key: str = "EMPTY"
    rerank_model: str = "bge-reranker-v2-m3"

    # StarRocks
    starrocks_host: str = "127.0.0.1"
    starrocks_port: int = 9030
    starrocks_user: str = "root"
    starrocks_password: str = ""
    starrocks_database: str = "rag"
    starrocks_table: str = "rag_chunks"
    # Stream Load FE 节点列表，逗号分隔，格式 host:port
    # 例如 "192.168.1.10:8030,192.168.1.11:8030"
    # 未配置时回退到 starrocks_host:8030
    starrocks_fe_nodes: str = ""
    # Stream Load 分批写入：每批节点数（4096 维建议 50，降低 BE 内存峰值）
    stream_load_batch_size: int = 50
    # 批次间隔（秒），给 BE 释放内存缓冲，建议 0.5~2.0
    stream_load_batch_interval: float = 1.0

    # 检索参数
    similarity_top_k: int = 6
    rerank_top_n: int = 3

    # 文档目录
    docs_path: str = "./docs"

    # ===== Apache Answer 问答平台机器人 =====
    answer_base_url: str = "http://localhost:9080"
    answer_email: str = ""
    answer_password: str = ""
    answer_api_key: str = ""

    # 轮询间隔（秒）
    bot_poll_interval: int = 60
    # 最低相似度阈值（低于此值不回答）
    bot_min_similarity: float = 0.5
    # 拉取问题排序：unanswered（未回答）或 newest（最新）
    bot_question_order: str = "unanswered"
    # 每次拉取问题数
    bot_page_size: int = 20
    # dry_run=true 只打印日志，不实际发帖
    bot_dry_run: bool = False

    # ===== Wiki.js 知识库同步 =====
    wikijs_base_url: str = ""
    wikijs_api_token: str = ""

    # ===== 问题路由分类器 =====
    # 分类专用模型名称，为空时复用 llm_model
    classifier_model: str = ""
    # 最低置信度阈值，低于此值降级到 simple
    classifier_confidence_threshold: float = 0.6


@lru_cache
def get_settings() -> Settings:
    return Settings()
