"""API 层：请求 / 响应模型。"""
from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")


class SourceChunk(BaseModel):
    text: str
    score: float
    metadata: dict = {}


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk] = []


class ReindexResponse(BaseModel):
    status: str
    documents: int = Field(..., description="写入的节点（切片）数量")
    message: str


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    detail: Optional[str] = None
