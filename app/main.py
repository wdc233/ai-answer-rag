"""应用入口：装配 FastAPI 应用、生命周期与路由。

安全提示：本服务默认无鉴权，仅建议在内网 / localhost 使用。
生产环境请在反向代理或中间件层增加 API Key / OAuth 等鉴权。

启动：
    uvicorn app.main:app --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import router
from app.config import get_settings
from app.service.rag_service import load_index

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 应用状态：启动时加载索引到内存
    app.state.rag = {"index": None, "error": None}
    cfg = get_settings()
    try:
        app.state.rag["index"] = load_index(cfg)
        logger.info("索引加载成功")
    except Exception as e:  # 启动失败不阻塞服务，/health 会暴露错误
        app.state.rag["error"] = str(e)
        logger.error("索引加载失败: %s", e)
    yield
    app.state.rag.clear()


app = FastAPI(title="RAG 问答助手", version="1.0.0", lifespan=lifespan)
app.include_router(router)
