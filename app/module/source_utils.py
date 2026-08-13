"""统一源提取工具 — 消除 routes.py / standard_rag.py / graph_rag.py 中重复的 _extract_sources。

提供 extract_sources_from_response() 统一函数，集中处理 LlamaIndex Response → SourceChunk 转换，
并可选地查询关联图片。
"""
from __future__ import annotations

from typing import List, Optional

from app.shared_schemas import ImageRef, SourceChunk


def extract_sources_from_response(
    response,
    image_index_store=None,
    image_store=None,
) -> List[SourceChunk]:
    """统一从 LlamaIndex Response 中提取 SourceChunk 列表，含图片引用。

    替代分散在 routes.py / standard_rag.py / graph_rag.py 的三份重复实现。

    Args:
        response: LlamaIndex Response 对象（含 source_nodes）
        image_index_store: 可选 ImageIndexStore，用于查询关联图片
        image_store: 可选 ImageStore，用于生成预签名 URL

    Returns:
        SourceChunk 列表（含 images 字段）
    """
    sources: List[SourceChunk] = []
    for sn in getattr(response, "source_nodes", []) or []:
        node = sn.node
        metadata = node.metadata or {}
        text = node.get_content()

        # 查询关联图片
        images: List[ImageRef] = []
        if image_index_store and image_store:
            chunk_id = metadata.get("chunk_id", getattr(node, "node_id", ""))
            doc_id = metadata.get("doc_id", "")
            images = _lookup_images(
                chunk_id, doc_id, image_index_store, image_store
            )

        sources.append(
            SourceChunk(
                text=text,
                score=float(sn.score) if sn.score is not None else 0.0,
                metadata=metadata,
                images=images,
            )
        )
    return sources


def _lookup_images(
    chunk_id: str,
    doc_id: str,
    image_index_store,
    image_store,
    top_k: int = 3,
) -> List[ImageRef]:
    """按 chunk_id 和 doc_id 查询关联图片。

    优先按 chunk_id 精确匹配，回退为 doc_id 级别查找。
    """
    from app.module.image_index_store import ImageIndexStore  # noqa: F811

    records: List[dict] = []
    # 1. 按 chunk_id 精确查找
    if chunk_id:
        try:
            records = image_index_store.get_by_chunk_ids([chunk_id])
        except Exception:
            pass

    # 2. 回退：按 doc_id 查
    if not records and doc_id:
        try:
            records = image_index_store.get_by_doc_id(doc_id)
        except Exception:
            pass

    # 3. 生成 ImageRef 列表
    results: List[ImageRef] = []
    seen = set()
    for rec in records[:top_k]:
        image_id = rec.get("image_id", "")
        if image_id in seen:
            continue
        seen.add(image_id)

        minio_path = rec.get("minio_path", "")
        url = ""
        if minio_path:
            try:
                url = image_store.get_presigned_url(minio_path, expires=3600)
            except Exception:
                pass

        results.append(
            ImageRef(
                image_id=image_id,
                url=url,
                ocr_text=rec.get("ocr_text", ""),
                metadata=rec.get("image_metadata", {}) or {},
            )
        )
    return results
