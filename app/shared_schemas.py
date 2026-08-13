"""共享数据模型 —— 不依赖 app.api / app.service，避免循环导入。

放置被 app.api.schemas 和 app.service.strategies.base 同时引用的模型。
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ImageRef(BaseModel):
    """检索结果中的图片引用。"""
    image_id: str
    url: str = ""  # MinIO 预签名 URL
    ocr_text: str = ""
    metadata: dict = Field(default_factory=dict)


class SourceChunk(BaseModel):
    """引用来源片段（检索召回节点）。"""
    text: str
    score: float
    metadata: dict = Field(default_factory=dict)
    images: List[ImageRef] = Field(default_factory=list)
