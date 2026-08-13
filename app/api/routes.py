"""API 层：HTTP 路由。

接口：
  GET  /health            健康检查
  POST /chat              同步问答（返回答案 + 引用来源）
  GET  /chat/stream       SSE 流式问答
  POST /reindex           重建索引

  POST /graph/build       触发图谱构建
  GET  /graph/build/status 查询图谱构建状态
  POST /graph/build/reset 重置图谱构建状态
  POST /graph/delete      删除指定文件图谱

  GET  /vector-stores     列出已注册向量后端
  POST /vector-stores/active 切换当前向量后端
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ReindexResponse,
    SourceChunk,
)
from app.config import Settings, get_settings
from app.module.chunk_store import ChunkTextStore
from app.module.graph import GraphBuildService
from app.module.source_utils import extract_sources_from_response
from app.module.vector_backends import VectorBackendFactory
from app.service.rag_service import (
    build_index,
    create_query_engine,
    create_query_engine_from_backend,
    get_chunk_store,
    get_graph_vector_store,
    get_image_index_store,
    get_image_store,
    get_neo4j_client,
    get_rag_components,
    get_vector_backend,
)
from app.service.router_service import RouterService

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_index(request: Request):
    """从应用状态取出已加载的索引，未就绪则抛 503。"""
    index = request.app.state.rag.get("index")
    if index is None:
        error = request.app.state.rag.get("error")
        raise HTTPException(status_code=503, detail=f"索引未就绪: {error}")
    return index


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    loaded = request.app.state.rag.get("index") is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        index_loaded=loaded,
        detail=request.app.state.rag.get("error"),
    )


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    cfg = get_settings()
    router, _services = _get_router_services(request)
    result = router.route(req.question, mode=req.mode)
    return ChatResponse(
        answer=result.answer,
        sources=result.sources,
        strategy_used=result.strategy_used,
    )


def _maybe_get_image_index_store(cfg: Settings):
    """如果启用图片提取，返回 ImageIndexStore；否则 None。"""
    if not cfg.image_extraction_enabled and not cfg.image_retrieval_enabled:
        return None
    try:
        return get_image_index_store(cfg)
    except Exception:
        return None


def _maybe_get_image_store(cfg: Settings):
    """如果启用图片提取，返回 ImageStore；否则 None。"""
    if not cfg.image_extraction_enabled and not cfg.image_retrieval_enabled:
        return None
    try:
        return get_image_store(cfg)
    except Exception:
        return None


# ============================================================================
# 共享服务缓存 — RouterService 及各存储组件在启动 / 重建时构建一次，
# 避免每次请求重复构造（重复打印"就绪类"日志、重复做连通性检查）
# ============================================================================


def _build_shared_services(cfg: Settings):
    """构建共享服务组件（启动 / 重建时执行一次）。

    组件多为轻量配置对象（惰性连接）；GraphRAG/Neo4j 可用性检查在此完成一次。
    """
    chunk_store, vector_backend, neo4j_client = get_rag_components(cfg)
    image_index_store = _maybe_get_image_index_store(cfg)
    image_store = _maybe_get_image_store(cfg)
    return {
        "chunk_store": chunk_store,
        "vector_backend": vector_backend,
        "neo4j_client": neo4j_client,
        "image_index_store": image_index_store,
        "image_store": image_store,
    }


def _build_router(index, cfg: Settings, services: dict) -> RouterService:
    """构建路由服务（含 simple / multi_hop / multi_turn 策略）。"""
    return RouterService(
        index, cfg,
        vector_backend=services["vector_backend"],
        chunk_store=services["chunk_store"],
        neo4j_client=services["neo4j_client"],
        image_index_store=services["image_index_store"],
        image_store=services["image_store"],
    )


def _get_router_services(request: Request):
    """返回缓存的 (router, services)；未就绪则 503。"""
    rag = request.app.state.rag
    router = rag.get("router")
    services = rag.get("services")
    if router is None or services is None:
        error = rag.get("error")
        raise HTTPException(status_code=503, detail=f"服务未就绪: {error}")
    return router, services


@router.get("/chat/stream")
async def chat_stream(question: str, request: Request, mode: str = "auto"):
    if not question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    if mode not in ("auto", "simple", "multi_hop", "multi_turn"):
        raise HTTPException(status_code=422, detail=f"无效 mode: {mode}")

    cfg = get_settings()
    router, services = _get_router_services(request)
    index = _get_index(request)  # 供 simple 流式回退引擎使用
    vector_backend = services["vector_backend"]
    chunk_store = services["chunk_store"]
    image_index_store = services["image_index_store"]
    image_store = services["image_store"]

    q_short = question.replace("\n", " ")[:80]
    logger.info("SSE 请求 | mode=%s | question=%s", mode, q_short)

    # 预判策略名称（用于首个 SSE 事件），避免 simple 场景下分类器被调用两次
    strategy_name = router.classify(question) if mode == "auto" else mode
    logger.info("SSE 策略 → %s | mode=%s | question=%s", strategy_name, mode, q_short)

    async def event_generator():
        # 首先发送 strategy_used
        yield f"data: {json.dumps({'strategy_used': strategy_name}, ensure_ascii=False)}\n\n"

        if strategy_name == "simple":
            # 流式 RAG —— 在线程池中执行同步查询，避免阻塞事件循环
            loop = asyncio.get_event_loop()
            # 分离模式优先；失败回退传统引擎
            if vector_backend is not None and chunk_store is not None:
                try:
                    query_fn = create_query_engine_from_backend(
                        cfg, vector_backend, streaming=True
                    )
                    response = await loop.run_in_executor(None, query_fn, question)
                except Exception as e:
                    logger.warning("分离模式流式查询失败，回退传统引擎: %s", e)
                    engine = create_query_engine(index, cfg, streaming=True)
                    response = await loop.run_in_executor(None, engine.query, question)
            else:
                engine = create_query_engine(index, cfg, streaming=True)
                response = await loop.run_in_executor(None, engine.query, question)
            for token in response.response_gen:
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)
            sources = [
                s.model_dump() for s in extract_sources_from_response(
                    response,
                    image_index_store=image_index_store,
                    image_store=image_store,
                )
            ]
            yield f"data: {json.dumps({'sources': sources}, ensure_ascii=False)}\n\n"
        else:
            # 占位策略：立即返回完整消息（非流式）
            strategy = router.get_strategy(strategy_name)
            result = strategy.execute(question)
            yield f"data: {json.dumps({'token': result.answer}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'sources': []}, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/reindex", response_model=ReindexResponse)
def reindex(request: Request):
    cfg = get_settings()
    try:
        index, n_nodes = build_index(cfg)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重建索引失败: {e}")

    # 重建共享服务与路由（复用一次性的就绪日志）
    services = _build_shared_services(cfg)
    router = _build_router(index, cfg, services)
    request.app.state.rag["index"] = index
    request.app.state.rag["services"] = services
    request.app.state.rag["router"] = router
    request.app.state.rag["error"] = None
    return ReindexResponse(
        status="ok",
        documents=n_nodes,
        message=f"已重建索引，写入 {n_nodes} 个节点",
    )


# ============================================================================
# 图谱构建 API
# ============================================================================


def _get_graph_build_service(cfg: Optional[Settings] = None) -> GraphBuildService:
    """创建图谱构建服务实例。"""
    cfg = cfg or get_settings()
    chunk_store = get_chunk_store(cfg)
    chunk_store.ensure_schema()

    neo4j_client = get_neo4j_client(cfg)

    try:
        vector_backend = get_vector_backend(cfg)
    except Exception:
        vector_backend = None

    graph_vector_store = None
    try:
        graph_vector_store = get_graph_vector_store(cfg)
    except Exception:
        logger.warning("图向量索引创建失败，图谱构建将跳过向量索引", exc_info=True)

    return GraphBuildService(
        cfg=cfg,
        chunk_store=chunk_store,
        neo4j_client=neo4j_client,
        vector_backend=vector_backend,
        graph_vector_store=graph_vector_store,
    )


@router.post("/graph/build")
def graph_build(
    file_dir: Optional[str] = Query(None, description="文件目录（相对 docs/），不传为全量"),
    batch_size: Optional[int] = Query(None, description="每批处理 Chunk 数量"),
    dry_run: bool = Query(False, description="仅预览，不实际写入"),
    force_rebuild: bool = Query(False, description="重建已处理的 Chunk"),
):
    """触发图谱构建：LLM 抽取实体关系 → Neo4j 写入。

    需在配置中设置 NEO4J_ENABLED=true 并确保 Neo4j 可访问。
    """
    cfg = get_settings()
    if not cfg.neo4j_enabled:
        raise HTTPException(
            status_code=400,
            detail="GraphRAG 未启用。请在 .env 中设置 NEO4J_ENABLED=true",
        )

    try:
        service = _get_graph_build_service(cfg)
        result = service.build(
            file_dir=file_dir,
            batch_size=batch_size,
            dry_run=dry_run,
            force_rebuild=force_rebuild,
        )
        return result
    except ImportError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"图谱构建失败: {e}")


@router.get("/graph/build/status")
def graph_build_status():
    """查询图谱构建进度与 Neo4j 统计数据。"""
    cfg = get_settings()
    try:
        service = _get_graph_build_service(cfg)
        return service.status()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询图谱状态失败: {e}")


@router.post("/graph/build/reset")
def graph_build_reset():
    """重置图谱：清空 Neo4j 并重置所有 Chunk 的 graph_indexed 标记。"""
    cfg = get_settings()
    try:
        service = _get_graph_build_service(cfg)
        return service.reset()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重置图谱失败: {e}")


@router.post("/graph/delete")
def graph_delete(
    file_id: str = Query(..., description="文档 ID 或文件相对路径"),
):
    """删除指定文件的图谱数据。"""
    cfg = get_settings()
    try:
        service = _get_graph_build_service(cfg)
        service.delete_file_graph(file_id)
        return {"status": "ok", "file_id": file_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除图谱失败: {e}")


# ============================================================================
# 向量库管理 API
# ============================================================================


@router.get("/vector-stores")
def list_vector_stores():
    """返回已注册的向量后端列表及当前使用的后端。"""
    cfg = get_settings()
    return {
        "backends": VectorBackendFactory.list_backends(),
        "active": cfg.vector_store_backend,
    }


@router.post("/vector-stores/active")
def set_active_vector_store(
    backend: str = Query(..., description="后端名称: starrocks | milvus | easysearch"),
):
    """切换当前向量后端（运行时切换，不持久化到 .env）。

    注意：此操作不会迁移已有数据。新后端将开始接受新数据。
    """
    available = VectorBackendFactory.list_backends()
    if backend not in available:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的后端: {backend}，可选: {available}",
        )

    try:
        vec_backend = get_vector_backend(get_settings(), backend_name=backend)
        vec_backend.ensure_schema()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"后端 {backend} 连接失败: {e}",
        )

    return {
        "status": "ok",
        "backend": backend,
        "message": f"已切换到 {backend}（注意：此切换仅在当前进程生效，重启后恢复配置默认值）",
    }


@router.get("/vector-stores/{backend}/status")
def vector_store_status(backend: str):
    """检查指定向量后端的连通性和存储状态。"""
    available = VectorBackendFactory.list_backends()
    if backend not in available:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的后端: {backend}，可选: {available}",
        )

    try:
        vec_backend = get_vector_backend(get_settings(), backend_name=backend)
        vec_backend.ensure_schema()
        return {
            "backend": backend,
            "status": "connected",
            "name": vec_backend.name,
        }
    except Exception as e:
        return {
            "backend": backend,
            "status": "error",
            "error": str(e),
        }
