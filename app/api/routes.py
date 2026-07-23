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
    engine = create_query_engine(index, cfg, streaming=False)
    response = engine.query(req.question)
    return ChatResponse(answer=str(response), sources=_extract_sources(response))


@router.get("/chat/stream")
async def chat_stream(question: str, request: Request):
    if not question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    index = _get_index(request)
    cfg = get_settings()
    engine = create_query_engine(index, cfg, streaming=True)

    # 在线程池中执行同步的 RAG 查询，避免阻塞事件循环
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, engine.query, question)

    async def event_generator():
        for token in response.response_gen:
            yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0)  # 让出事件循环，保证 token 及时推送
        sources = [s.model_dump() for s in _extract_sources(response)]
        yield f"data: {json.dumps({'sources': sources}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # 关闭 nginx 缓冲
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
