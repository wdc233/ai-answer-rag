"""组件层：模型接入工厂（本地部署，OpenAI 兼容）。

集中构造 LLM 与 Embedding，供 service 层使用。
"""
from __future__ import annotations

from llama_index.core import Settings
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

from app.config import Settings as AppSettings


def build_llm(cfg: AppSettings) -> OpenAILike:
    """构造生成模型 LLM。"""
    return OpenAILike(
        model=cfg.llm_model,
        api_base=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        is_chat_model=True,
        temperature=0.1,
    )


def build_embedding(cfg: AppSettings) -> OpenAILikeEmbedding:
    """构造 Embedding 模型。"""
    return OpenAILikeEmbedding(
        model_name=cfg.embed_model,
        api_base=cfg.embed_base_url,
        api_key=cfg.embed_api_key
    )


def apply_global_models(cfg: AppSettings) -> OpenAILike:
    """将 LLM 与 Embedding 注册到 LlamaIndex 全局 Settings，并返回 LLM 实例。"""
    llm = build_llm(cfg)
    Settings.llm = llm
    Settings.embed_model = build_embedding(cfg)
    Settings.embed_batch_size = cfg.embed_batch_size
    return llm
