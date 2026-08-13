"""OCR 文字提取 — PaddleOCR 封装。

使用 PaddleOCR 进行中文/英文图片文字识别。
单例懒初始化，避免重复加载模型（首次加载需 2~5 秒，数百 MB）。
"""
from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from PIL import Image as PILImage

logger = logging.getLogger(__name__)


@dataclass
class OcrLine:
    """单行 OCR 结果。"""

    text: str
    confidence: float
    box: List[List[float]] = field(default_factory=list)  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]


@dataclass
class OcrResult:
    """OCR 识别整体结果。"""

    text: str  # 完整文本（行间 \n 分隔）
    confidence: float  # 平均置信度
    lines: List[OcrLine] = field(default_factory=list)
    processing_time_ms: float = 0.0


class OcrEngine:
    """PaddleOCR 封装 — 单例懒初始化。

    用法：
        engine = OcrEngine(lang="ch", use_gpu=False, confidence_threshold=0.5)
        result = engine.recognize(image_bytes)
    """

    def __init__(
        self,
        lang: str = "ch",
        use_gpu: bool = False,
        confidence_threshold: float = 0.5,
    ) -> None:
        self._lang = lang
        self._use_gpu = use_gpu
        self._threshold = confidence_threshold
        self._ocr: Optional[object] = None

    @property
    def ocr(self):
        """懒初始化 PaddleOCR（首次调用时加载模型）。"""
        if self._ocr is None:
            logger.info(
                "PaddleOCR 初始化中: lang=%s gpu=%s", self._lang, self._use_gpu
            )
            from paddleocr import PaddleOCR  # type: ignore[import-untyped]

            self._ocr = PaddleOCR(
                lang=self._lang,
                use_angle_cls=True,
                use_gpu=self._use_gpu,
                show_log=False,
            )
            logger.info("PaddleOCR 初始化完成")
        return self._ocr

    def recognize(self, image_data: bytes) -> OcrResult:
        """对单张图片执行 OCR。

        Args:
            image_data: 图片二进制数据

        Returns:
            OcrResult，含完整文本、逐行结果、置信度、耗时
        """
        t0 = time.perf_counter()

        img = PILImage.open(io.BytesIO(image_data))
        img_array = np.array(img)

        try:
            raw = self.ocr.ocr(img_array, cls=True)
        except Exception:
            logger.warning("PaddleOCR 识别异常", exc_info=True)
            return OcrResult(text="", confidence=0.0)

        lines: List[OcrLine] = []
        total_conf = 0.0
        count = 0

        if raw and raw[0]:
            for line_info in raw[0]:
                text = str(line_info[1][0]).strip()
                conf = float(line_info[1][1])
                box = line_info[0]

                if conf >= self._threshold and text:
                    lines.append(
                        OcrLine(text=text, confidence=conf, box=box)
                    )
                    total_conf += conf
                    count += 1

        full_text = "\n".join(l.text for l in lines)
        avg_conf = total_conf / count if count > 0 else 0.0
        elapsed = (time.perf_counter() - t0) * 1000

        logger.debug(
            "OCR 完成: %d 行, avg_conf=%.2f, time=%.0fms",
            count,
            avg_conf,
            elapsed,
        )
        return OcrResult(
            text=full_text,
            confidence=avg_conf,
            lines=lines,
            processing_time_ms=elapsed,
        )

    def recognize_batch(self, images: List[bytes]) -> List[OcrResult]:
        """批量 OCR（逐张处理，PaddleOCR 内部已做批优化）。"""
        return [self.recognize(data) for data in images]


# 模块级单例（懒初始化）
_ocr_engine: Optional[OcrEngine] = None


def get_ocr_engine(
    lang: str = "ch",
    use_gpu: bool = False,
    confidence_threshold: float = 0.5,
) -> OcrEngine:
    """获取模块级 OcrEngine 单例。

    首次调用时创建并初始化（触发模型加载），后续复用。
    """
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = OcrEngine(
            lang=lang,
            use_gpu=use_gpu,
            confidence_threshold=confidence_threshold,
        )
    return _ocr_engine
