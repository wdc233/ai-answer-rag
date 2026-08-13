"""服务层：RAG 核心业务 —— 索引构建/加载、查询引擎装配。

支持两种模式：
  - 传统模式（默认）：文本+向量合一，存 StarRocks 单表（向后兼容）
  - 分离模式：文本存 StarRocks rag_chunks，向量存独立后端

通过 vector_store_backend 配置项切换。
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

from llama_index.core import PromptTemplate, StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode, TextNode

from app.config import Settings as AppSettings
from app.module.chunk_store import ChunkTextStore
from app.module.graph import Neo4jClient
from app.module.graph.graph_vector_store import GraphVectorStore
from app.module.image_extractor import (
    ExtractedImage,
    ImageExtractorFactory,
    extract_image_refs_from_markdown,
    preprocess_image,
)
from app.module.image_index_store import ImageIndexStore
from app.module.image_storage import ImageStore
from app.module.llm import apply_global_models, build_embedding, build_llm
from app.module.ocr import get_ocr_engine
from app.module.prompts import QA_PROMPT_TMPL
from app.module.rerank import OpenAILikeRerank, OpenAILikeRerankPostprocessor
from app.module.vector_backends import VectorBackend, VectorBackendFactory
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


# ============================================================================
# 分离模式：文本存 StarRocks + 向量存独立后端
# ============================================================================


def get_chunk_store(cfg: AppSettings) -> ChunkTextStore:
    """创建 Chunk 文本存储（读写 StarRocks rag_chunks 表）。"""
    fe_nodes = [n.strip() for n in cfg.starrocks_fe_nodes.split(",") if n.strip()]
    return ChunkTextStore(
        host=cfg.starrocks_host,
        port=cfg.starrocks_port,
        user=cfg.starrocks_user,
        password=cfg.starrocks_password,
        database=cfg.starrocks_database,
        table="rag_chunks",
        fe_nodes=fe_nodes or None,
        stream_load_batch_size=cfg.stream_load_batch_size,
        stream_load_batch_interval=cfg.stream_load_batch_interval,
    )


def get_graph_vector_store(cfg: AppSettings) -> GraphVectorStore:
    """创建图向量索引（实体/三元组向量，跟随配置的向量后端）。

    使用配置指定的后端（starrocks | milvus | easysearch），
    实体与三元组各用独立集合 rag_graph_entity / rag_graph_triple。
    """
    from app.module.graph.graph_vector_store import (
        ENTITY_COLLECTION,
        TRIPLE_COLLECTION,
    )

    entity_backend = get_vector_backend(cfg, collection=ENTITY_COLLECTION)
    triple_backend = get_vector_backend(cfg, collection=TRIPLE_COLLECTION)
    return GraphVectorStore(
        entity_backend=entity_backend,
        triple_backend=triple_backend,
    )


def get_vector_backend(
    cfg: AppSettings,
    backend_name: Optional[str] = None,
    collection: Optional[str] = None,
) -> VectorBackend:
    """根据配置创建向量后端实例。

    Args:
        cfg: 应用配置
        backend_name: 后端名称，None 则取 cfg.vector_store_backend
        collection: 集合/表/索引名覆盖（用于图谱实体/三元组独立集合），
            None 则使用该后端默认集合名

    Returns:
        VectorBackend 实例
    """
    name = backend_name or cfg.vector_store_backend

    if name == "starrocks":
        fe_nodes = [n.strip() for n in cfg.starrocks_fe_nodes.split(",") if n.strip()]
        return VectorBackendFactory.create(
            "starrocks",
            host=cfg.starrocks_host,
            port=cfg.starrocks_port,
            user=cfg.starrocks_user,
            password=cfg.starrocks_password,
            database=cfg.starrocks_database,
            table=collection or "rag_vectors_sr",
            dim=cfg.embed_dim,
            metric_type="cosine_similarity",
            fe_nodes=fe_nodes or None,
            stream_load_batch_size=cfg.stream_load_batch_size,
            stream_load_batch_interval=cfg.stream_load_batch_interval,
        )
    elif name == "milvus":
        return VectorBackendFactory.create(
            "milvus",
            host=cfg.milvus_host,
            port=cfg.milvus_port,
            user=cfg.milvus_user,
            password=cfg.milvus_password,
            collection=collection or cfg.milvus_collection,
            dim=cfg.embed_dim,
        )
    elif name == "easysearch":
        return VectorBackendFactory.create(
            "easysearch",
            host=cfg.resolve_easysearch_host(),
            port=cfg.resolve_easysearch_port(),
            user=cfg.resolve_easysearch_user(),
            password=cfg.resolve_easysearch_password(),
            index=collection or cfg.resolve_easysearch_index(),
            dim=cfg.embed_dim,
            index_model=cfg.easysearch_index_model,
            similarity=cfg.easysearch_similarity,
            lsh_L=cfg.easysearch_lsh_L,
            lsh_k=cfg.easysearch_lsh_k,
            candidates=cfg.easysearch_candidates,
        )
    elif name == "elasticsearch":
        # 兼容别名：elasticsearch → easysearch backend
        return VectorBackendFactory.create(
            "elasticsearch",
            host=cfg.resolve_easysearch_host(),
            port=cfg.resolve_easysearch_port(),
            user=cfg.resolve_easysearch_user(),
            password=cfg.resolve_easysearch_password(),
            index=collection or cfg.resolve_easysearch_index(),
            dim=cfg.embed_dim,
            index_model=cfg.easysearch_index_model,
            similarity=cfg.easysearch_similarity,
            lsh_L=cfg.easysearch_lsh_L,
            lsh_k=cfg.easysearch_lsh_k,
            candidates=cfg.easysearch_candidates,
        )
    else:
        raise ValueError(f"不支持的向量后端: {name}")


def get_neo4j_client(cfg: AppSettings) -> Neo4jClient:
    """创建 Neo4j 客户端（连接为惰性，构造时不联网）。"""
    return Neo4jClient(
        uri=cfg.neo4j_uri,
        user=cfg.neo4j_user,
        password=cfg.neo4j_password,
    )


def get_rag_components(
    cfg: AppSettings,
) -> Tuple[Optional[ChunkTextStore], Optional[VectorBackend], Optional[Neo4jClient]]:
    """构建 RAG 检索组件（文本存储 / 向量后端 / Neo4j 客户端）。

    单个组件构造失败时降级为 None（不抛异常），由 RouterService
    依据组件可用性自动启用或降级策略（如 GraphRAG 回退占位）。

    Returns:
        (chunk_store, vector_backend, neo4j_client)
    """
    chunk_store: Optional[ChunkTextStore] = None
    vector_backend: Optional[VectorBackend] = None
    neo4j_client: Optional[Neo4jClient] = None

    try:
        chunk_store = get_chunk_store(cfg)
    except Exception as e:
        logger.warning("chunk_store 创建失败，相关组件将不可用: %s", e)

    try:
        vector_backend = get_vector_backend(cfg)
    except Exception as e:
        logger.warning("vector_backend 创建失败，相关组件将不可用: %s", e)

    if cfg.neo4j_enabled:
        try:
            neo4j_client = get_neo4j_client(cfg)
        except Exception as e:
            logger.warning("neo4j_client 创建失败，GraphRAG 将不可用: %s", e)

    return chunk_store, vector_backend, neo4j_client


def _batch_embed(
    cfg: AppSettings, texts: List[str]
) -> List[List[float]]:
    """批量向量化文本。"""
    embed_model = build_embedding(cfg)
    embeddings = embed_model.get_text_embedding_batch(texts)
    return [list(e) for e in embeddings]


def _write_text_and_vectors(
    cfg: AppSettings,
    chunk_store: ChunkTextStore,
    vector_backend: VectorBackend,
    nodes: List[BaseNode],
    content_hash: Optional[str],
) -> None:
    """双写：文本 → StarRocks rag_chunks，向量 → 当前后端。"""
    if not nodes:
        return

    # 1. 写文本
    chunk_store.save_batch(nodes, content_hash=content_hash)

    # 2. 对缺少 embedding 的节点批量嵌入
    #    注意：不能用 get_embedding() —— 它在 embedding 为 None 时直接 raise ValueError，
    #    必须通过 node.embedding 属性直接检查（Pydantic field，None 时返回 None 不抛异常）。
    needs_embed = [n for n in nodes if n.embedding is None]
    if needs_embed:
        texts = [n.get_content(metadata_mode="none") for n in needs_embed]
        embeddings = _batch_embed(cfg, texts)
        for node, emb in zip(needs_embed, embeddings):
            node.embedding = emb
        logger.info("批量嵌入 %d 个节点", len(needs_embed))

    # 3. 提取向量 → 写向量后端
    entries: List[Tuple[str, List[float]]] = []
    for node in nodes:
        emb = node.embedding  # 直接属性访问，避免 get_embedding() 抛 ValueError
        if emb is None:
            logger.warning("节点 %s 缺少 embedding，跳过向量写入", node.node_id)
            continue
        entries.append((node.node_id, list(emb)))

    if entries:
        vector_backend.batch_insert(entries)


def build_index_separated(
    cfg: AppSettings, vector_backend: Optional[VectorBackend] = None
) -> tuple[VectorStoreIndex, int]:
    """分离模式：完整摄取管道。

    文本 → StarRocks rag_chunks，向量 → 当前后端。

    Returns:
        (索引, 节点数)
    """
    llm = apply_global_models(cfg)
    nodes = ingest_documents(cfg, llm)
    if not nodes:
        raise ValueError(f"{cfg.docs_path} 下没有可解析的文档")

    chunk_store = get_chunk_store(cfg)
    chunk_store.ensure_schema()

    backend = vector_backend or get_vector_backend(cfg)
    backend.ensure_schema()

    # 清空旧数据
    chunk_store.clear()
    backend.clear()

    # 双写
    _write_text_and_vectors(cfg, chunk_store, backend, nodes, content_hash=None)

    # 仍构建 VectorStoreIndex（用于兼容 LlamaIndex 查询引擎）
    vector_store = get_vector_store(cfg)
    vector_store.clear()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    return index, len(nodes)


def build_index_separated_incremental(
    cfg: AppSettings,
    vector_backend: Optional[VectorBackend] = None,
    full: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """分离模式增量索引构建。

    与 build_index_incremental 逻辑一致，但写入时分离文本与向量。
    """
    llm = apply_global_models(cfg)
    docs_dir = Path(cfg.docs_path)
    files = discover_supported_files(docs_dir)
    if not files:
        raise ValueError(f"{cfg.docs_path} 下没有可解析的文档")

    chunk_store = get_chunk_store(cfg)
    chunk_store.ensure_schema()

    backend = vector_backend or get_vector_backend(cfg)
    backend.ensure_schema()

    # 图片处理
    image_store: Optional[ImageStore] = None
    image_index_store: Optional[ImageIndexStore] = None
    if cfg.image_extraction_enabled:
        image_store = get_image_store(cfg)
        image_store.ensure_bucket()
        image_index_store = get_image_index_store(cfg)
        image_index_store.ensure_schema()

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
        "backend": backend.name,
        "changed_files": len(changed_paths),
        "deleted_files": len(deleted_paths),
        "skipped_files": skipped_count,
        "written_files": 0,
        "written_nodes": 0,
        "written_images": 0,
        "failed_files": 0,
        "dry_run": dry_run,
    }

    if dry_run:
        for rel in changed_paths:
            logger.info("[dry-run] 将同步: %s", rel)
        for rel in deleted_paths:
            logger.info("[dry-run] 将删除: %s", rel)
        return result

    # 全量清空
    if full:
        logger.info("全量模式：清空向量后端和文本表")
        chunk_store.clear()
        backend.clear()
        if image_index_store:
            image_index_store.clear()
        state.clear()
        state.save()

    # 删除已移除文件
    for rel in deleted_paths:
        doc_id = previous_files.get(rel, {}).get("doc_id") or current.get(rel, {}).get("doc_id")
        if doc_id:
            chunk_store.delete_by_doc_id(doc_id)
            backend.delete_by_doc_id(doc_id)
            if image_index_store:
                image_index_store.delete_by_doc_id(doc_id)
                if image_store:
                    image_store.delete_by_prefix(f"{doc_id}/")
        state.remove(rel)
    if deleted_paths:
        state.save()

    # 处理变更文件
    for rel in changed_paths:
        item = current[rel]
        fp = item["path"]
        doc_id = item["doc_id"]
        content_hash = item["hash"]
        try:
            if not full:
                chunk_store.delete_by_doc_id(doc_id)
                backend.delete_by_doc_id(doc_id)
                if image_index_store:
                    image_index_store.delete_by_doc_id(doc_id)
                    if image_store:
                        image_store.delete_by_prefix(f"{doc_id}/")
            nodes = ingest_file(fp, docs_dir, llm)
            for node in nodes:
                node.metadata["content_hash"] = content_hash
            if nodes:
                _write_text_and_vectors(cfg, chunk_store, backend, nodes, content_hash)
                result["written_nodes"] += len(nodes)
                result["written_files"] += 1
            else:
                logger.warning("本地文档切片为空，仅更新状态: %s", rel)

            # 处理图片
            if image_store and image_index_store and cfg.image_extraction_enabled:
                try:
                    img_records = _process_images_for_file(
                        cfg, fp, docs_dir, doc_id, image_store, image_index_store
                    )
                    if img_records:
                        image_index_store.save_batch(img_records)
                        result["written_images"] += len(img_records)
                except Exception:
                    logger.exception("图片处理失败: %s", rel)
            state.mark_synced(rel, content_hash, doc_id)
            state.save()
            logger.info("本地文档同步完成（分离模式）：%s，节点数=%d", rel, len(nodes))
        except Exception:
            result["failed_files"] += 1
            logger.exception("本地文档同步失败: %s", rel)

    return result


def retrieve_and_assemble(
    cfg: AppSettings,
    query_vector: List[float],
    top_k: int,
    vector_backend: Optional[VectorBackend] = None,
) -> List[TextNode]:
    """分离模式检索：向量后端搜 chunk_id → 查 StarRocks 取文本 → 组装 TextNode。

    Args:
        cfg: 应用配置
        query_vector: 查询向量
        top_k: 检索数量
        vector_backend: 指定后端，None 取配置默认

    Returns:
        TextNode 列表（含完整文本和元数据）
    """
    backend = vector_backend or get_vector_backend(cfg)
    chunk_store = get_chunk_store(cfg)

    # 1. 向量检索
    hits = backend.search(query_vector, top_k)
    if not hits:
        return []

    # 2. 查 StarRocks 获取文本
    chunk_ids = [cid for cid, _ in hits]
    score_map = {cid: score for cid, score in hits}
    records = chunk_store.get_by_chunk_ids(chunk_ids)

    # 3. 组装 TextNode
    nodes: List[TextNode] = []
    for rec in records:
        cid = rec["chunk_id"]
        node = TextNode(
            id_=cid,
            text=rec["content"],
            metadata={
                **(rec["metadata"] or {}),
                "chunk_id": cid,
                "doc_id": rec["doc_id"],
                "score": score_map.get(cid, 0.0),
            },
            ref_doc_id=rec["doc_id"],
        )
        nodes.append(node)

    # 按检索分数降序排列
    nodes.sort(key=lambda n: n.metadata.get("score", 0.0), reverse=True)
    return nodes


def create_query_engine_from_backend(
    cfg: AppSettings,
    vector_backend: Optional[VectorBackend] = None,
    streaming: bool = False,
):
    """分离模式查询引擎：直接使用向量后端检索，不依赖 VectorStoreIndex。

    流程：query → embedding → vector_backend.search() → ChunkTextStore.get_by_chunk_ids() → rerank → LLM。

    Args:
        cfg: 应用配置
        vector_backend: 向量后端，None 取配置默认
        streaming: 是否流式生成

    Returns:
        callable: func(question_text) → Response
    """
    backend = vector_backend or get_vector_backend(cfg)
    chunk_store = get_chunk_store(cfg)

    reranker_pp = OpenAILikeRerankPostprocessor(
        rerank_client=OpenAILikeRerank(
            api_base=cfg.rerank_base_url,
            api_key=cfg.rerank_api_key,
            model_name=cfg.rerank_model,
        ),
        top_n=cfg.rerank_top_n,
    )

    embed_model = build_embedding(cfg)
    llm = build_llm(cfg)

    def _query(question: str):
        """执行查询：embed → search → rerank → LLM。"""
        from llama_index.core import QueryBundle
        from llama_index.core.response_synthesizers import get_response_synthesizer

        # 1. 向量化
        query_embedding = embed_model.get_text_embedding(question)

        # 2. 检索
        top_k = cfg.similarity_top_k
        hits = backend.search(query_embedding, top_k)
        if not hits:
            from llama_index.core.base.response.schema import Response
            return Response(response="未找到相关文档，请联系管理员补充知识库。")

        # 3. 查文本
        chunk_ids = [cid for cid, _ in hits]
        score_map = {cid: score for cid, score in hits}
        records = chunk_store.get_by_chunk_ids(chunk_ids)

        from llama_index.core.schema import NodeWithScore
        retrieved_nodes = []
        for rec in records:
            cid = rec["chunk_id"]
            node = TextNode(
                id_=cid,
                text=rec["content"],
                metadata={**(rec["metadata"] or {}), "chunk_id": cid, "doc_id": rec["doc_id"]},
                ref_doc_id=rec["doc_id"],
            )
            retrieved_nodes.append(NodeWithScore(node=node, score=score_map.get(cid, 0.0)))

        # 按分数排序
        retrieved_nodes.sort(key=lambda n: n.score or 0.0, reverse=True)

        # 4. Rerank
        query_bundle = QueryBundle(query_str=question)
        reranked = reranker_pp.postprocess_nodes(
            retrieved_nodes, query_bundle=query_bundle
        )

        # 5. LLM 生成
        qa_template = PromptTemplate(QA_PROMPT_TMPL)
        synthesizer = get_response_synthesizer(
            llm=llm,
            text_qa_template=qa_template,
            streaming=streaming,
        )
        response = synthesizer.synthesize(query=question, nodes=reranked)
        return response

    return _query


# ============================================================================
# 图片存储工厂函数
# ============================================================================


def get_image_store(cfg: AppSettings) -> ImageStore:
    """创建 MinIO 图片存储客户端。"""
    return ImageStore(
        endpoint=cfg.minio_endpoint,
        access_key=cfg.minio_access_key,
        secret_key=cfg.minio_secret_key,
        bucket=cfg.minio_bucket,
        secure=cfg.minio_secure,
    )


def get_image_index_store(cfg: AppSettings) -> ImageIndexStore:
    """创建图片索引存储（StarRocks rag_images 表）。"""
    fe_nodes = [n.strip() for n in cfg.starrocks_fe_nodes.split(",") if n.strip()]
    return ImageIndexStore(
        host=cfg.starrocks_host,
        port=cfg.starrocks_port,
        user=cfg.starrocks_user,
        password=cfg.starrocks_password,
        database=cfg.starrocks_database,
        table="rag_images",
        fe_nodes=fe_nodes or None,
        stream_load_batch_size=cfg.stream_load_batch_size,
        stream_load_batch_interval=cfg.stream_load_batch_interval,
    )


# ============================================================================
# 图片处理 — 提取 + OCR + MinIO 上传 + StarRocks 索引
# ============================================================================


def _process_images_for_file(
    cfg: AppSettings,
    file_path: Path,
    docs_dir: Path,
    doc_id: str,
    image_store: ImageStore,
    image_index_store: ImageIndexStore,
) -> List[dict]:
    """处理单个文件的图片：提取 → OCR → MinIO 上传 → 返回待写入 records。

    支持两种图片来源：
      1. 二进制文档（PDF/DOCX/PPTX/HTML）中的嵌入图片 — 通过 ImageExtractorFactory
      2. Markdown 文件中的 ![](path) 引用 — 通过 extract_image_refs_from_markdown

    Returns:
        待写入 rag_images 的 dict 列表
    """
    records: List[dict] = []
    ext = file_path.suffix.lower()
    rel_path = str(file_path.relative_to(docs_dir))

    # ---- 二进制文档：工厂提取器 ----
    extractor = ImageExtractorFactory.get(ext)
    if extractor is not None:
        try:
            extracted = extractor.extract(file_path, docs_dir)
        except Exception:
            logger.exception("图片提取失败: %s", rel_path)
            extracted = []

        for img in extracted:
            try:
                records.append(
                    _process_single_image(
                        cfg, img, doc_id, image_store, image_index_store
                    )
                )
            except Exception:
                logger.exception("图片处理失败: %s image_id=%s", rel_path, img.image_id)

    # ---- Markdown 文件：![](path) 引用 ----
    if ext in (".md", ".txt"):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            img_paths = extract_image_refs_from_markdown(content, file_path)
        except Exception:
            logger.debug("Markdown 读取失败: %s", rel_path)
            img_paths = []

        for img_path in img_paths:
            try:
                img_data = img_path.read_bytes()
                fmt = img_path.suffix.lower().lstrip(".")
                processed, w, h = preprocess_image(img_data, cfg.image_max_size)
                import uuid as _uuid

                extracted_img = ExtractedImage(
                    image_id=_uuid.uuid4().hex,
                    data=processed,
                    format="png",
                    source_file=rel_path,
                    metadata={
                        "width": w,
                        "height": h,
                        "original_format": fmt,
                        "image_ref_path": str(img_path.relative_to(docs_dir)),
                    },
                )
                records.append(
                    _process_single_image(
                        cfg, extracted_img, doc_id, image_store, image_index_store
                    )
                )
            except Exception:
                logger.exception(
                    "Markdown 图片处理失败: %s → %s", rel_path, img_path
                )

    return records


def _process_single_image(
    cfg: AppSettings,
    img: ExtractedImage,
    doc_id: str,
    image_store: ImageStore,
    image_index_store: ImageIndexStore,
) -> dict:
    """处理单张图片：OCR → MinIO 上传 → 返回待写入 record。

    不直接写 StarRocks（调用方统一 batch save）。
    """
    # 1. OCR
    ocr_text = ""
    ocr_confidence = 0.0
    if cfg.image_ocr_enabled:
        try:
            engine = get_ocr_engine(
                lang=cfg.ocr_lang,
                use_gpu=cfg.ocr_use_gpu,
                confidence_threshold=cfg.ocr_confidence_threshold,
            )
            result = engine.recognize(img.data)
            ocr_text = result.text
            ocr_confidence = result.confidence
        except Exception:
            logger.warning(
                "OCR 失败 image_id=%s, 跳过", img.image_id, exc_info=True
            )

    # 2. MinIO 上传
    object_name = f"{doc_id}/{img.image_id}.{img.format}"
    try:
        image_store.upload(object_name, img.data, content_type=f"image/{img.format}")
    except Exception:
        logger.warning(
            "MinIO 上传失败 image_id=%s, 使用空路径", img.image_id, exc_info=True
        )
        object_name = ""

    # 3. 组装 record
    import hashlib

    content_hash = hashlib.sha256(img.data).hexdigest()[:16]

    metadata = {
        **(img.metadata or {}),
        "ocr_confidence": ocr_confidence,
        "page_number": img.page_number,
        "context_text": img.context_text[:500] if img.context_text else "",
    }

    return {
        "image_id": img.image_id,
        "doc_id": doc_id,
        "chunk_id": "",
        "minio_path": object_name,
        "ocr_text": ocr_text[:65535] if ocr_text else "",
        "image_metadata": metadata,
        "content_hash": content_hash,
    }
