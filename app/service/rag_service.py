"""服务层：RAG 核心业务 —— 索引构建/加载、查询引擎装配。"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from llama_index.core import PromptTemplate, StorageContext, VectorStoreIndex

from app.config import Settings as AppSettings
from app.module.llm import apply_global_models
from app.module.prompts import QA_PROMPT_TMPL
from app.module.rerank import OpenAILikeRerank, OpenAILikeRerankPostprocessor
from app.module.vector_store import StarRocksVectorStore
from app.service.ingest_service import (
    discover_supported_files,
    ingest_documents,
    ingest_file,
    local_doc_id,
    local_relative_path,
)

logger = logging.getLogger(__name__)

_LOCAL_DOCS_STATE_FILE = Path(__file__).resolve().parents[2] / "data" / "local_docs_sync_state.json"


class LocalDocsSyncState:
    """持久化本地文档内容 hash，用于增量判断。"""

    def __init__(self, state_file: Path = _LOCAL_DOCS_STATE_FILE) -> None:
        self._file = state_file
        self.files: dict[str, dict[str, str]] = {}
        self._load()

    def _load(self) -> None:
        if not self._file.exists():
            return
        try:
            raw = json.loads(self._file.read_text(encoding="utf-8"))
            files = raw.get("files", {})
            self.files = {
                path: value if isinstance(value, dict) else {"hash": str(value)}
                for path, value in files.items()
            }
            logger.info("加载本地文档同步状态：%d 条记录", len(self.files))
        except Exception as e:
            logger.warning("本地文档状态文件损坏，将重新增量同步: %s", e)
            self.files = {}

    def save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(
            json.dumps({"files": self.files}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def needs_sync(self, relative_path: str, content_hash: str) -> bool:
        return self.files.get(relative_path, {}).get("hash") != content_hash

    def mark_synced(self, relative_path: str, content_hash: str, doc_id: str) -> None:
        self.files[relative_path] = {"hash": content_hash, "doc_id": doc_id}

    def remove(self, relative_path: str) -> None:
        self.files.pop(relative_path, None)

    def clear(self) -> None:
        self.files.clear()


def get_vector_store(cfg: AppSettings) -> StarRocksVectorStore:
    fe_nodes = [n.strip() for n in cfg.starrocks_fe_nodes.split(",") if n.strip()]
    return StarRocksVectorStore(
        host=cfg.starrocks_host,
        port=cfg.starrocks_port,
        user=cfg.starrocks_user,
        password=cfg.starrocks_password,
        database=cfg.starrocks_database,
        table=cfg.starrocks_table,
        dim=cfg.embed_dim,
        metric_type="cosine_similarity",
        fe_nodes=fe_nodes or None,
        stream_load_batch_size=cfg.stream_load_batch_size,
        stream_load_batch_interval=cfg.stream_load_batch_interval,
    )


def load_index(cfg: AppSettings) -> VectorStoreIndex:
    """从 StarRocks 加载索引（数据已由 build_index 写入）。"""
    apply_global_models(cfg)
    vector_store = get_vector_store(cfg)
    vector_store.ensure_schema()
    return VectorStoreIndex.from_vector_store(vector_store)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_index(cfg: AppSettings) -> tuple[VectorStoreIndex, int]:
    """完整摄取管道并写入 StarRocks：
    markitdown 解析 → LLM 对齐校验 → Markdown 切片 → 嵌入 → StarRocks。

    返回 (索引, 节点数)。
    """
    llm = apply_global_models(cfg)
    nodes = ingest_documents(cfg, llm)
    if not nodes:
        raise ValueError(f"{cfg.docs_path} 下没有可解析的文档")

    vector_store = get_vector_store(cfg)
    vector_store.ensure_schema()
    vector_store.clear()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    return index, len(nodes)


def build_index_incremental(
    cfg: AppSettings,
    full: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """按本地文件内容 hash 增量更新 StarRocks 向量索引。"""
    llm = apply_global_models(cfg)
    docs_dir = Path(cfg.docs_path)
    files = discover_supported_files(docs_dir)
    if not files:
        raise ValueError(f"{cfg.docs_path} 下没有可解析的文档")

    vector_store = get_vector_store(cfg)
    vector_store.ensure_schema()
    state = LocalDocsSyncState()

    current: dict[str, dict[str, Any]] = {}
    for fp in files:
        rel_path = local_relative_path(docs_dir, fp)
        current[rel_path] = {
            "path": fp,
            "hash": _file_hash(fp),
            "doc_id": local_doc_id(docs_dir, fp),
        }

    previous_files = {} if full else state.files
    deleted_paths = [rel for rel in previous_files if rel not in current]
    changed_paths = [
        rel for rel, item in current.items()
        if full or state.needs_sync(rel, item["hash"])
    ]
    skipped_count = len(current) - len(changed_paths)

    result = {
        "mode": "full" if full else "incremental",
        "changed_files": len(changed_paths),
        "deleted_files": len(deleted_paths),
        "skipped_files": skipped_count,
        "written_files": 0,
        "written_nodes": 0,
        "failed_files": 0,
        "dry_run": dry_run,
    }

    if dry_run:
        for rel in changed_paths:
            logger.info("[dry-run] 将同步: %s", rel)
        for rel in deleted_paths:
            logger.info("[dry-run] 将删除: %s", rel)
        return result

    if full:
        logger.info("全量模式：清空向量表和本地文档同步状态")
        vector_store.clear()
        state.clear()
        state.save()

    for rel in deleted_paths:
        doc_id = previous_files.get(rel, {}).get("doc_id") or current.get(rel, {}).get("doc_id")
        if doc_id:
            vector_store.delete(doc_id)
        state.remove(rel)
        logger.info("本地文档已删除，清除向量数据: %s", rel)
    if deleted_paths:
        state.save()

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    for rel in changed_paths:
        item = current[rel]
        fp = item["path"]
        doc_id = item["doc_id"]
        content_hash = item["hash"]
        try:
            if not full:
                vector_store.delete(doc_id)
            nodes = ingest_file(fp, docs_dir, llm)
            for node in nodes:
                node.metadata["content_hash"] = content_hash
            if nodes:
                VectorStoreIndex(nodes, storage_context=storage_context)
                result["written_nodes"] += len(nodes)
                result["written_files"] += 1
            else:
                logger.warning("本地文档切片为空，仅更新状态: %s", rel)
            state.mark_synced(rel, content_hash, doc_id)
            state.save()
            logger.info("本地文档同步完成：%s，节点数=%d", rel, len(nodes))
        except Exception:
            result["failed_files"] += 1
            logger.exception("本地文档同步失败: %s", rel)

    return result


def create_query_engine(index: VectorStoreIndex, cfg: AppSettings, streaming: bool):
    """创建查询引擎：召回 top_k → rerank top_n → LLM 生成。"""
    reranker = OpenAILikeRerankPostprocessor(
        rerank_client=OpenAILikeRerank(
            api_base=cfg.rerank_base_url,
            api_key=cfg.rerank_api_key,
            model_name=cfg.rerank_model,
        ),
        top_n=cfg.rerank_top_n,
    )
    query_engine = index.as_query_engine(
        similarity_top_k=cfg.similarity_top_k,
        node_postprocessors=[reranker],
        streaming=streaming,
    )
    query_engine.update_prompts(
        {"response_synthesizer:text_qa_template": PromptTemplate(QA_PROMPT_TMPL)}
    )
    return query_engine
