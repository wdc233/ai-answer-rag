"""Apache Answer 平台 HTTP 客户端。

负责：登录（token 管理）、拉取问题列表、获取问题详情、发布回答。
"""
from __future__ import annotations

import logging
import re
from typing import Any

import requests

logger = logging.getLogger(__name__)

# 发出回答时附加的标注头尾（便于区分机器人内容）
BOT_ANSWER_HEADER = "> **以下内容由数据平台知识库 AI 辅助生成，仅供参考，请结合实际情况判断。**\n\n"
BOT_ANSWER_FOOTER = "\n\n---\n> *本回答基于现有文档知识库自动生成，如有疑问请联系平台管理员。*"


def _md_to_html(md: str) -> str:
    """将 Markdown 简单转换为 HTML（避免引入额外依赖）。
    Apache Answer 接收 html 字段用于存储/展示，传入基本 HTML 即可。
    """
    try:
        import markdown
        return markdown.markdown(md, extensions=["fenced_code", "tables"])
    except ImportError:
        # markdown 包未安装时退回简单处理：段落换行
        paragraphs = re.split(r"\n{2,}", md.strip())
        return "".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in paragraphs)


class AnswerClient:
    """Apache Answer REST 客户端。"""

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._token: str | None = None
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})
        if api_key:
            self._session.headers.update({"Authorization": api_key})

    # ---------- 认证 ----------

    def login(self, email: str, password: str) -> None:
        """登录并缓存 access_token（邮箱登录，token 会覆盖 api_key）。"""
        resp = self._post(
            "/answer/api/v1/user/login/email",
            json={"e_mail": email, "pass": password},
            auth=False,
        )
        token = resp.get("data", {}).get("access_token")
        if not token:
            raise RuntimeError(f"登录失败，响应：{resp}")
        self._token = token
        self._session.headers.update({"Authorization": token})
        logger.info("Apache Answer 邮箱登录成功")

    def ensure_login(self, email: str, password: str) -> None:
        """token 不存在时自动登录。"""
        if not self._token:
            self.login(email, password)

    # ---------- 问题 ----------

    def list_questions(
        self,
        order: str = "unanswered",
        page: int = 1,
        page_size: int = 20,
        tag: str = "",
    ) -> dict[str, Any]:
        """拉取问题列表。

        order 合法值：newest / active / hot / score / unanswered / recommend / frequent
        """
        params: dict[str, Any] = {
            "page": page,
            "page_size": page_size,
            "order": order,
        }
        if tag:
            params["tag"] = tag
        return self._get("/answer/api/v1/question/page", params=params)

    def get_question(self, question_id: str) -> dict[str, Any]:
        """获取单个问题详情（含完整 content）。"""
        return self._get("/answer/api/v1/question/info", params={"id": question_id})

    def get_answers(self, question_id: str) -> dict[str, Any]:
        """获取问题已有回答列表（用于判断是否已有 bot 回答）。"""
        return self._get(
            "/answer/api/v1/answer/page",
            params={
                "question_id": question_id,
                "order": "default",
                "page": 1,
                "page_size": 50,
            },
        )

    # ---------- 回答 ----------

    def post_answer(self, question_id: str, content: str) -> dict[str, Any]:
        """发布回答，content 为 Markdown 字符串。"""
        body = content
        if not body.startswith(BOT_ANSWER_HEADER.strip()):
            body = BOT_ANSWER_HEADER + body + BOT_ANSWER_FOOTER
        return self._post(
            "/answer/api/v1/answer",
            json={
                "question_id": question_id,
                "content": body,
                "html": _md_to_html(body),
            },
        )

    # ---------- 内部 HTTP ----------

    def _get(self, path: str, params: dict | None = None) -> dict[str, Any]:
        url = self.base_url + path
        resp = self._session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        self._check_code(data, f"GET {path}")
        return data

    def _post(
        self,
        path: str,
        json: dict | None = None,
        auth: bool = True,
    ) -> dict[str, Any]:
        url = self.base_url + path
        headers: dict[str, str] = {}
        if not auth:
            headers["Authorization"] = ""
        resp = self._session.post(url, json=json, headers=headers, timeout=30)
        if not resp.ok:
            logger.error("POST %s 失败 %d: %s", path, resp.status_code, resp.text[:500])
        resp.raise_for_status()
        data = resp.json()
        self._check_code(data, f"POST {path}")
        return data

    @staticmethod
    def _check_code(data: dict, ctx: str) -> None:
        code = data.get("code", 0)
        if code not in (0, 200):
            raise RuntimeError(
                f"{ctx} 返回错误 code={code} "
                f"reason={data.get('reason')} msg={data.get('msg')} data={data.get('data')}"
            )
