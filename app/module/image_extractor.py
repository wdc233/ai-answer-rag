"""图片提取器 — 从各类文档中提取嵌入图片。

工厂模式，与 VectorBackendFactory 保持一致。
支持 PDF（PyMuPDF）、DOCX（zipfile + python-docx）、PPTX（zipfile）、
HTML（BeautifulSoup）、独立图片文件、以及 Markdown ![](path) 引用解析。
"""
from __future__ import annotations

import io
import logging
import re
import uuid
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Pillow 为 markitdown 传递依赖，已安装
from PIL import Image as PILImage


# ============================================================================
# 数据结构
# ============================================================================


@dataclass
class ExtractedImage:
    """提取出的图片及其上下文信息。"""

    image_id: str  # UUID
    data: bytes  # 原始图片二进制（可能经预处理）
    format: str  # png | jpeg | gif | webp
    page_number: Optional[int] = None  # PDF 页码（0-indexed），非 PDF 为 None
    context_text: str = ""  # 图片周围的文本片段
    source_file: str = ""  # 来源文档相对路径
    metadata: dict = field(default_factory=dict)  # 尺寸、位置等附加信息


# ============================================================================
# 图片预处理
# ============================================================================


def preprocess_image(data: bytes, max_size: int = 0) -> tuple[bytes, int, int]:
    """预处理图片：等比缩放 + RGB 转换 + PNG 编码。

    返回 (processed_bytes, width, height)。
    max_size=0 表示不缩放。
    """
    img = PILImage.open(io.BytesIO(data))

    # RGBA → RGB（JPEG 兼容）
    if img.mode == "RGBA":
        background = PILImage.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # 等比缩放
    if max_size > 0:
        w, h = img.size
        longest = max(w, h)
        if longest > max_size:
            ratio = max_size / longest
            img = img.resize((int(w * ratio), int(h * ratio)), PILImage.LANCZOS)

    # 统一输出 PNG
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), img.width, img.height


# ============================================================================
# Markdown 图片引用提取
# ============================================================================

_MD_IMAGE_RE = re.compile(r"!\[.*?\]\((.*?)\)")


def extract_image_refs_from_markdown(
    md_content: str, md_file_path: Path
) -> List[Path]:
    """从 markdown 文本中提取本地图片引用，解析为绝对路径。

    返回存在的文件路径列表。远程 URL 和 data URI 会被跳过。
    """
    refs: List[Path] = []
    for match in _MD_IMAGE_RE.finditer(md_content):
        ref = match.group(1).strip()
        if not ref or ref.startswith(("http://", "https://", "data:")):
            continue
        # 相对于 markdown 文件所在目录解析
        resolved = (md_file_path.parent / ref).resolve()
        if resolved.exists() and resolved.is_file():
            refs.append(resolved)
        else:
            logger.debug("Markdown 图片引用不存在: %s → %s", ref, resolved)
    return refs


def extract_all_image_refs_from_markdown(
    md_content: str,
) -> List[str]:
    """从 markdown 文本中提取所有图片引用路径（不做本地解析）。

    返回原始引用字符串列表，供日志/统计使用。
    """
    return [m.group(1).strip() for m in _MD_IMAGE_RE.finditer(md_content)]


# ============================================================================
# 提取器抽象基类
# ============================================================================


class BaseImageExtractor(ABC):
    """图片提取器抽象基类。"""

    @abstractmethod
    def extract(self, file_path: Path, docs_dir: Path) -> List[ExtractedImage]:
        """从文件提取所有图片。"""
        ...

    @property
    @abstractmethod
    def supported_extensions(self) -> set[str]:
        """支持的文件扩展名（含点号，如 .pdf）。"""
        ...


# ============================================================================
# 工厂
# ============================================================================


class ImageExtractorFactory:
    """图片提取器工厂 — 按文件扩展名注册和查找。"""

    _registry: dict[str, BaseImageExtractor] = {}

    @classmethod
    def register(cls, extractor: BaseImageExtractor) -> None:
        for ext in extractor.supported_extensions:
            cls._registry[ext.lower()] = extractor
        logger.info(
            "注册图片提取器: %s → %s",
            extractor.supported_extensions,
            extractor.__class__.__name__,
        )

    @classmethod
    def get(cls, ext: str) -> Optional[BaseImageExtractor]:
        return cls._registry.get(ext.lower())

    @classmethod
    def list_extensions(cls) -> List[str]:
        return sorted(cls._registry.keys())


# ============================================================================
# PDF 提取器
# ============================================================================


class PdfImageExtractor(BaseImageExtractor):
    """PyMuPDF 提取 PDF 嵌入图片，含页码和上下文文本。"""

    @property
    def supported_extensions(self) -> set[str]:
        return {".pdf"}

    def extract(self, file_path: Path, docs_dir: Path) -> List[ExtractedImage]:
        try:
            import fitz  # pymupdf
        except ImportError:
            raise ImportError("PDF 图片提取需要 pymupdf: pip install pymupdf")

        doc = fitz.open(str(file_path))
        images: List[ExtractedImage] = []
        rel_path = str(file_path.relative_to(docs_dir))

        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                # 获取页面文本作为上下文
                page_text = page.get_text("text")[:500]

                # 枚举嵌入图片
                for img_index, img_info in enumerate(
                    page.get_images(full=True)
                ):
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                    except Exception:
                        logger.debug(
                            "PDF 图片提取失败 xref=%d page=%d file=%s",
                            xref, page_num, rel_path,
                        )
                        continue

                    img_bytes = base_image["image"]
                    img_ext = base_image["ext"]  # png, jpeg, etc.

                    # 预处理
                    processed, w, h = preprocess_image(img_bytes, max_size=0)

                    image_id = uuid.uuid4().hex
                    images.append(
                        ExtractedImage(
                            image_id=image_id,
                            data=processed,
                            format="png",
                            page_number=page_num,
                            context_text=page_text,
                            source_file=rel_path,
                            metadata={
                                "width": w,
                                "height": h,
                                "original_format": img_ext,
                                "xref": xref,
                                "img_index": img_index,
                            },
                        )
                    )
        finally:
            doc.close()

        logger.info(
            "PDF 图片提取完成: %s → %d 张", rel_path, len(images)
        )
        return images


# ============================================================================
# DOCX 提取器
# ============================================================================


class DocxImageExtractor(BaseImageExtractor):
    """从 DOCX 提取图片 — zipfile 直读 word/media/ + python-docx 获取上下文。"""

    @property
    def supported_extensions(self) -> set[str]:
        return {".docx"}

    def extract(self, file_path: Path, docs_dir: Path) -> List[ExtractedImage]:
        images: List[ExtractedImage] = []
        rel_path = str(file_path.relative_to(docs_dir))

        try:
            with zipfile.ZipFile(str(file_path), "r") as zf:
                media_entries = [
                    n
                    for n in zf.namelist()
                    if n.startswith("word/media/") and not n.endswith("/")
                ]

                for entry_name in media_entries:
                    try:
                        img_bytes = zf.read(entry_name)
                    except Exception:
                        continue

                    # 推断格式
                    suffix = Path(entry_name).suffix.lower()
                    fmt = suffix.lstrip(".") if suffix else "png"

                    # 预处理
                    processed, w, h = preprocess_image(img_bytes, max_size=0)

                    image_id = uuid.uuid4().hex
                    images.append(
                        ExtractedImage(
                            image_id=image_id,
                            data=processed,
                            format="png",
                            context_text="",
                            source_file=rel_path,
                            metadata={
                                "width": w,
                                "height": h,
                                "original_format": fmt,
                                "zip_entry": entry_name,
                            },
                        )
                    )
        except (zipfile.BadZipFile, Exception) as e:
            logger.warning("DOCX 图片提取失败: %s — %s", rel_path, e)
            return []

        logger.info(
            "DOCX 图片提取完成: %s → %d 张", rel_path, len(images)
        )
        return images


# ============================================================================
# PPTX 提取器
# ============================================================================


class PptxImageExtractor(BaseImageExtractor):
    """从 PPTX 提取图片 — zipfile 直读 ppt/media/。"""

    @property
    def supported_extensions(self) -> set[str]:
        return {".pptx", ".ppt"}

    def extract(self, file_path: Path, docs_dir: Path) -> List[ExtractedImage]:
        images: List[ExtractedImage] = []
        rel_path = str(file_path.relative_to(docs_dir))

        try:
            with zipfile.ZipFile(str(file_path), "r") as zf:
                media_entries = [
                    n
                    for n in zf.namelist()
                    if n.startswith("ppt/media/") and not n.endswith("/")
                ]

                for entry_name in media_entries:
                    try:
                        img_bytes = zf.read(entry_name)
                    except Exception:
                        continue

                    suffix = Path(entry_name).suffix.lower()
                    fmt = suffix.lstrip(".") if suffix else "png"

                    processed, w, h = preprocess_image(img_bytes, max_size=0)

                    image_id = uuid.uuid4().hex
                    images.append(
                        ExtractedImage(
                            image_id=image_id,
                            data=processed,
                            format="png",
                            context_text="",
                            source_file=rel_path,
                            metadata={
                                "width": w,
                                "height": h,
                                "original_format": fmt,
                                "zip_entry": entry_name,
                            },
                        )
                    )
        except (zipfile.BadZipFile, Exception) as e:
            logger.warning("PPTX 图片提取失败: %s — %s", rel_path, e)
            return []

        logger.info(
            "PPTX 图片提取完成: %s → %d 张", rel_path, len(images)
        )
        return images


# ============================================================================
# HTML 提取器
# ============================================================================


class HtmlImageExtractor(BaseImageExtractor):
    """从 HTML 提取 <img> 标签中的图片。"""

    @property
    def supported_extensions(self) -> set[str]:
        return {".html", ".htm"}

    def extract(self, file_path: Path, docs_dir: Path) -> List[ExtractedImage]:
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("HTML 图片提取需要 beautifulsoup4")

        html = file_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        images: List[ExtractedImage] = []
        rel_path = str(file_path.relative_to(docs_dir))

        for img_tag in soup.find_all("img"):
            src = img_tag.get("src", "").strip()
            alt = img_tag.get("alt", "").strip()
            if not src:
                continue

            # 处理 data URI
            if src.startswith("data:image/"):
                try:
                    header, b64 = src.split(",", 1)
                    import base64

                    img_bytes = base64.b64decode(b64)
                    fmt = header.split("/")[1].split(";")[0]
                except Exception:
                    logger.debug("HTML data URI 解析失败: %s", src[:50])
                    continue
            # 远程 URL — 尝试下载
            elif src.startswith(("http://", "https://")):
                try:
                    import requests as _requests

                    resp = _requests.get(
                        src, timeout=30, headers={"User-Agent": "RAG/1.0"}
                    )
                    resp.raise_for_status()
                    img_bytes = resp.content
                    fmt = "png"
                except Exception:
                    logger.debug("HTML 远程图片下载失败: %s", src[:120])
                    continue
            # 本地路径
            else:
                local = (file_path.parent / src).resolve()
                if not local.exists():
                    logger.debug("HTML 本地图片不存在: %s", local)
                    continue
                img_bytes = local.read_bytes()
                fmt = local.suffix.lstrip(".")

            processed, w, h = preprocess_image(img_bytes, max_size=0)

            # 上下文 = alt text + surrounding text
            context = alt
            parent_text = img_tag.parent.get_text(
                separator=" ", strip=True
            ) if img_tag.parent else ""
            if parent_text:
                context = (context + " " + parent_text)[:500]

            image_id = uuid.uuid4().hex
            images.append(
                ExtractedImage(
                    image_id=image_id,
                    data=processed,
                    format="png",
                    context_text=context,
                    source_file=rel_path,
                    metadata={
                        "width": w,
                        "height": h,
                        "original_format": fmt,
                        "alt": alt,
                    },
                )
            )

        logger.info(
            "HTML 图片提取完成: %s → %d 张", rel_path, len(images)
        )
        return images


# ============================================================================
# 独立图片文件提取器
# ============================================================================


class StandaloneImageExtractor(BaseImageExtractor):
    """处理独立图片文件（.png/.jpg/.gif 等），直接读入。"""

    _IMG_EXTS = {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
        ".tiff", ".tif", ".svg",
    }

    @property
    def supported_extensions(self) -> set[str]:
        return self._IMG_EXTS

    def extract(self, file_path: Path, docs_dir: Path) -> List[ExtractedImage]:
        rel_path = str(file_path.relative_to(docs_dir))
        img_bytes = file_path.read_bytes()
        fmt = file_path.suffix.lower().lstrip(".")

        # SVG 不预处理（矢量图），直接存
        if fmt == "svg":
            image_id = uuid.uuid4().hex
            return [
                ExtractedImage(
                    image_id=image_id,
                    data=img_bytes,
                    format="svg",
                    source_file=rel_path,
                    metadata={"original_format": "svg"},
                )
            ]

        processed, w, h = preprocess_image(img_bytes, max_size=0)

        image_id = uuid.uuid4().hex
        return [
            ExtractedImage(
                image_id=image_id,
                data=processed,
                format="png",
                source_file=rel_path,
                metadata={
                    "width": w,
                    "height": h,
                    "original_format": fmt,
                },
            )
        ]


# ============================================================================
# 注册所有内置提取器
# ============================================================================

ImageExtractorFactory.register(PdfImageExtractor())
ImageExtractorFactory.register(DocxImageExtractor())
ImageExtractorFactory.register(PptxImageExtractor())
ImageExtractorFactory.register(HtmlImageExtractor())
ImageExtractorFactory.register(StandaloneImageExtractor())
