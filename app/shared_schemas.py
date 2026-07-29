"""共享数据模型 —— 不依赖 app.api / app.service，避免循环导入。

放置被 app.api.schemas 和 app.service.strategies.base 同时引用的模型。
"""
from pydantic import BaseModel


class SourceChunk(BaseModel):
    """引用来源片段（检索召回节点）。"""
    text: str
    score: float
    metadata: dict = {}
