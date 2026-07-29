"""API 层：请求 / 响应模型。"""
from typing import List, Optional

from pydantic import BaseModel, Field

from app.shared_schemas import SourceChunk  # noqa: F401 — re-export for backward compat


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    mode: str = Field(
        "auto",
        pattern=r"^(auto|simple|multi_hop|multi_turn)$",
        description="路由模式: auto(自动分类) | simple | multi_hop | multi_turn",
    )


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk] = []
    strategy_used: str = ""  # 实际使用的路由策略: simple | multi_hop | multi_turn


class ReindexResponse(BaseModel):
    status: str
    documents: int = Field(..., description="写入的节点（切片）数量")
    message: str


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    detail: Optional[str] = None
