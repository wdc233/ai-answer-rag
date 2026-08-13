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

    # ===== 向量后端选择 =====
    # 向量存储后端: starrocks | milvus | easysearch（兼容别名 elasticsearch）
    vector_store_backend: str = "starrocks"

    # ===== Milvus =====
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection: str = "rag_vectors"
    milvus_user: str = ""
    milvus_password: str = ""

    # ===== Easysearch（INFINI）=====
    easysearch_host: str = ""
    easysearch_port: int = 9200
    easysearch_index: str = "rag_vectors"
    easysearch_user: str = ""
    easysearch_password: str = ""
    # LSH 索引参数
    easysearch_index_model: str = "lsh"
    easysearch_similarity: str = "cosine"
    easysearch_lsh_L: int = 99
    easysearch_lsh_k: int = 1
    easysearch_candidates: int = 100

    # ===== Elasticsearch（旧配置，easysearch 未配置时 fallback）=====
    es_host: str = "localhost"
    es_port: int = 9200
    es_index: str = "rag_vectors"
    es_user: str = ""
    es_password: str = ""

    def resolve_easysearch_host(self) -> str:
        return self.easysearch_host or self.es_host

    def resolve_easysearch_port(self) -> int:
        return self.easysearch_port if self.easysearch_host else self.es_port

    def resolve_easysearch_index(self) -> str:
        return self.easysearch_index or self.es_index

    def resolve_easysearch_user(self) -> str:
        return self.easysearch_user or self.es_user

    def resolve_easysearch_password(self) -> str:
        return self.easysearch_password or self.es_password

    # ===== MinIO 图片存储 =====
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "rag-images"
    minio_secure: bool = False

    # ===== PaddleOCR =====
    ocr_lang: str = "ch"
    ocr_use_gpu: bool = False
    ocr_confidence_threshold: float = 0.5

    # ===== 多模态 LLM（Qwen3.5-35b）=====
    multimodal_llm_base_url: str = ""
    multimodal_llm_api_key: str = "EMPTY"
    multimodal_llm_model: str = "qwen3.5-35b"

    # ===== 图片处理开关 =====
    image_extraction_enabled: bool = False
    image_ocr_enabled: bool = True
    image_caption_enabled: bool = False
    image_retrieval_enabled: bool = True
    image_max_size: int = 2048
    image_top_k: int = 3

    def resolve_multimodal_base_url(self) -> str:
        """多模态 LLM URL，为空时复用 LLM URL。"""
        return self.multimodal_llm_base_url or self.llm_base_url

    def resolve_multimodal_api_key(self) -> str:
        """多模态 LLM API Key，为空时复用 LLM API Key。"""
        return self.multimodal_llm_api_key or self.llm_api_key

    # ===== Neo4j (GraphRAG) =====
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4j"
    neo4j_enabled: bool = False

    # ===== 图谱构建 =====
    # 图谱抽取专用模型，为空复用 llm_model
    graph_extractor_model: str = ""
    # 每批处理的 Chunk 数量
    graph_extractor_batch_size: int = 20
    # PPR 算法的阻尼系数
    graph_ppr_damping: float = 0.85
    # PPR 返回的最大 Chunk 数
    graph_ppr_top_k: int = 20
    # 图检索时实体/三元组向量召回数量（PPR 种子来源）
    graph_entity_top_k: int = 10
    graph_triple_top_k: int = 10

    # ===== 检索融合 =====
    # RRF 融合中向量检索的权重
    fusion_vector_weight: float = 1.0
    # RRF 融合中图检索的权重
    fusion_graph_weight: float = 0.5
    # RRF 算法的 k 参数
    fusion_rrf_k: int = 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
