"""多模态 LLM 客户端 — Qwen3.5-35b via OpenAI-compatible API。

用于图片描述/分析，作为 OCR 的补充。
使用 OpenAI Python SDK 直调（与 OpenAILikeRerank 模式一致）。
"""
from __future__ import annotations

import base64
import logging
from typing import List, Optional

from app.config import Settings

logger = logging.getLogger(__name__)


class MultimodalLLM:
    """OpenAI-compatible 多模态 LLM 客户端。

    支持 vision (image_url content part)，用于图片描述和带图片的问答。
    """

    def __init__(self, cfg: Settings) -> None:
        self._base_url = cfg.resolve_multimodal_base_url()
        self._api_key = cfg.resolve_multimodal_api_key()
        self._model = cfg.multimodal_llm_model

        if not self._base_url:
            logger.info("多模态 LLM 未配置 base_url，describe_image 将不可用")

    @property
    def available(self) -> bool:
        return bool(self._base_url)

    def describe_image(
        self,
        image_data: bytes,
        image_format: str = "png",
        prompt: Optional[str] = None,
    ) -> str:
        """对单张图片生成文字描述。

        Args:
            image_data: 图片二进制
            image_format: 图片格式（png/jpeg）
            prompt: 自定义提示词，None 使用默认

        Returns:
            图片描述文字，失败返回空字符串
        """
        if not self.available:
            logger.warning("多模态 LLM 不可用，跳过图片描述")
            return ""

        try:
            from openai import OpenAI  # type: ignore[import-untyped]
        except ImportError:
            logger.warning("openai 库未安装，无法使用多模态 LLM")
            return ""

        if prompt is None:
            from app.module.prompts import IMAGE_DESCRIPTION_PROMPT
            prompt = IMAGE_DESCRIPTION_PROMPT

        b64_image = base64.b64encode(image_data).decode("utf-8")
        data_uri = f"data:image/{image_format};base64,{b64_image}"

        try:
            client = OpenAI(base_url=self._base_url, api_key=self._api_key)
            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": data_uri},
                            },
                        ],
                    }
                ],
                max_tokens=200,
                temperature=0.1,
            )
            description = response.choices[0].message.content or ""
            logger.debug(
                "图片描述完成: %d chars, model=%s", len(description), self._model
            )
            return description.strip()
        except Exception:
            logger.warning("多模态 LLM 图片描述失败", exc_info=True)
            return ""

    def answer_with_images(
        self,
        question: str,
        context_text: str,
        images: List[bytes],
        image_formats: Optional[List[str]] = None,
    ) -> str:
        """带图片的问答 — 将图片和文本上下文一起发送给多模态 LLM。

        Args:
            question: 用户问题
            context_text: 检索到的文本上下文
            images: 图片二进制列表
            image_formats: 对应图片格式列表，None 默认全部为 png

        Returns:
            LLM 回答文本
        """
        if not self.available or not images:
            return ""

        try:
            from openai import OpenAI  # type: ignore[import-untyped]
        except ImportError:
            return ""

        formats = image_formats or ["png"] * len(images)

        from app.module.prompts import IMAGE_AWARE_QA_PROMPT_TMPL

        prompt = IMAGE_AWARE_QA_PROMPT_TMPL.format(
            question=question, context_str=context_text
        )

        # 构建多模态消息：文本 + 多张图片
        content_parts: list = [{"type": "text", "text": prompt}]
        for img_data, fmt in zip(images, formats):
            b64 = base64.b64encode(img_data).decode("utf-8")
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/{fmt};base64,{b64}"},
            })

        try:
            client = OpenAI(base_url=self._base_url, api_key=self._api_key)
            response = client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": content_parts}],
                max_tokens=1024,
                temperature=0.1,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception:
            logger.warning("多模态 LLM 问答失败", exc_info=True)
            return ""


def get_multimodal_llm(cfg: Settings) -> MultimodalLLM:
    """获取 MultimodalLLM 实例。"""
    return MultimodalLLM(cfg)
