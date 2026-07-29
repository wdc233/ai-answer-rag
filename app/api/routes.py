"""API 层：HTTP 路由。

接口：
  GET  /health        健康检查
  POST /chat          同步问答（返回答案 + 引用来源）
  GET  /chat/stream   SSE 流式问答
  POST /reindex       重建索引（重新读取 docs 写入 StarRocks）
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ReindexResponse,
    SourceChunk,
)
from app.config import get_settings
from app.service.rag_service import build_index, create_query_engine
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


def _extract_sources(response) -> list[SourceChunk]:
    sources = []
    for sn in getattr(response, "source_nodes", []) or []:
        sources.append(
            SourceChunk(
                text=sn.node.get_content(),
                score=float(sn.score) if sn.score is not None else 0.0,
                metadata=sn.node.metadata or {},
            )
        )
    return sources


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
    index = _get_index(request)
    cfg = get_settings()
    router = RouterService(index, cfg)
    result = router.route(req.question, mode=req.mode)
    return ChatResponse(
        answer=result.answer,
        sources=result.sources,
        strategy_used=result.strategy_used,
    )


@router.get("/chat/stream")
async def chat_stream(question: str, request: Request, mode: str = "auto"):
    if not question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    if mode not in ("auto", "simple", "multi_hop", "multi_turn"):
        raise HTTPException(status_code=422, detail=f"无效 mode: {mode}")

    index = _get_index(request)
    cfg = get_settings()
    router = RouterService(index, cfg)

    # 预判策略名称（用于首个 SSE 事件），避免 simple 场景下分类器被调用两次
    strategy_name = router.classify(question) if mode == "auto" else mode

    async def event_generator():
        # 首先发送 strategy_used
        yield f"data: {json.dumps({'strategy_used': strategy_name}, ensure_ascii=False)}\n\n"

        if strategy_name == "simple":
            # 流式 RAG —— 在线程池中执行同步查询，避免阻塞事件循环
            engine = create_query_engine(index, cfg, streaming=True)
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(None, engine.query, question)
            for token in response.response_gen:
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)
            sources = [s.model_dump() for s in _extract_sources(response)]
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
    request.app.state.rag["index"] = index
    request.app.state.rag["error"] = None
    return ReindexResponse(
        status="ok",
        documents=n_nodes,
        message=f"已重建索引，写入 {n_nodes} 个节点",
    )
