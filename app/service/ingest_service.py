"""服务层：文档摄取管道。

流程：
  - .md / .txt：直接读取，跳过 markitdown 转换和 LLM 对齐
  - 其他格式（PDF/DOCX/PPTX/XLSX/HTML...）：markitdown 解析 → LLM 对齐校验
  最终统一用 MarkdownNodeParser 按 Markdown 标题结构切片。
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import BaseNode, TextNode
from markitdown import MarkItDown

from app.config import Settings as AppSettings
from app.module.prompts import ALIGN_PROMPT

logger = logging.getLogger(__name__)

# markitdown 支持的常见扩展名（不含 .md/.txt，它们直接读取）
SUPPORTED_EXTS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls",
    ".html", ".htm", ".md", ".txt", ".csv", ".json", ".xml",
}

# 直接读取、无需转换和对齐的纯文本格式
_PLAIN_TEXT_EXTS = {".md", ".txt"}
MAX_NODE_CHARS = 8000


def discover_supported_files(docs_dir: Path) -> List[Path]:
    """发现 docs 目录下支持导入的文件。"""
    return sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


def local_doc_id(docs_dir: Path, file_path: Path) -> str:
    """基于相对路径生成稳定 doc_id，用于增量删除旧 chunks。"""
    try:
        rel = file_path.resolve().relative_to(docs_dir.resolve()).as_posix()
    except ValueError:
        rel = file_path.name
    return "local_" + re.sub(r"[^a-zA-Z0-9_-]", "_", rel)[:200]


def local_relative_path(docs_dir: Path, file_path: Path) -> str:
    try:
        return file_path.resolve().relative_to(docs_dir.resolve()).as_posix()
    except ValueError:
        return file_path.name


def parse_to_markdown(file_path: Path) -> str:
    """用 markitdown 将单个文件解析为 Markdown。"""
    md = MarkItDown(enable_plugins=False)
    result = md.convert(str(file_path))
    return result.text_content or ""


def align_markdown(raw_markdown: str, llm) -> str:
    """用 LLM 对解析出的 Markdown 做对齐、校验、清洗。"""
    if not raw_markdown.strip():
        return raw_markdown
    try:
        resp = llm.complete(ALIGN_PROMPT.format(raw_markdown=raw_markdown))
        cleaned = str(resp).strip()
        # LLM 偶尔会用 ```markdown 包裹，去掉围栏
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        return cleaned or raw_markdown
    except Exception as e:  # LLM 校验失败则回退到原始解析结果
        logger.warning("LLM 对齐失败，使用原始解析结果。错误: %s", e)
        return raw_markdown


def _split_large_nodes(nodes: List[BaseNode]) -> List[BaseNode]:
    truncated_nodes: List[BaseNode] = []
    for node in nodes:
        text = node.get_content(metadata_mode="none")
        if len(text) <= MAX_NODE_CHARS:
            truncated_nodes.append(node)
            continue

        paragraphs = re.split(r"\n\n", text)
        chunk = ""
        for paragraph in paragraphs:
            candidate = f"{chunk}\n\n{paragraph}" if chunk else paragraph
            if len(candidate) > MAX_NODE_CHARS and chunk.strip():
                new_node = TextNode(
                    text=chunk.strip(),
                    metadata=node.metadata.copy(),
                    ref_doc_id=node.ref_doc_id,
                )
                new_node.relationships = node.relationships.copy()
                truncated_nodes.append(new_node)
                chunk = paragraph
            else:
                chunk = candidate
        if chunk.strip():
            new_node = TextNode(
                text=chunk.strip(),
                metadata=node.metadata.copy(),
                ref_doc_id=node.ref_doc_id,
            )
            new_node.relationships = node.relationships.copy()
            truncated_nodes.append(new_node)
    return truncated_nodes


def ingest_file(file_path: Path, docs_dir: Path, llm) -> List[BaseNode]:
    """摄取单个本地文档，返回切片后的节点列表。"""
    ext = file_path.suffix.lower()
    if ext in _PLAIN_TEXT_EXTS:
        raw_md = file_path.read_text(encoding="utf-8", errors="replace")
        if not raw_md.strip():
            logger.warning("跳过空文件: %s", file_path.name)
            return []
        logger.info("直接读取: %s", file_path.name)
        clean_md = raw_md
    else:
        logger.info("解析文档: %s", file_path.name)
        raw_md = parse_to_markdown(file_path)
        if not raw_md.strip():
            logger.warning("跳过空解析结果: %s", file_path.name)
            return []
        logger.info("LLM 对齐校验: %s", file_path.name)
        clean_md = align_markdown(raw_md, llm)

    rel_path = local_relative_path(docs_dir, file_path)
    document = Document(
        text=clean_md,
        doc_id=local_doc_id(docs_dir, file_path),
        metadata={
            "source": "local_docs",
            "file_name": file_path.name,
            "file_path": str(file_path),
            "relative_path": rel_path,
        },
    )
    parser = MarkdownNodeParser()
    nodes = parser.get_nodes_from_documents([document])
    return _split_large_nodes(nodes)


def ingest_documents(cfg: AppSettings, llm) -> List[BaseNode]:
    """摄取 docs 目录下所有文档，返回切片后的节点列表。"""
    docs_dir = Path(cfg.docs_path)
    files = discover_supported_files(docs_dir)
    if not files:
        return []

    nodes: List[BaseNode] = []
    document_count = 0
    for fp in files:
        file_nodes = ingest_file(fp, docs_dir, llm)
        if file_nodes:
            document_count += 1
            nodes.extend(file_nodes)

    logger.info("共 %d 个文档，切分为 %d 个节点", document_count, len(nodes))
    return nodes
