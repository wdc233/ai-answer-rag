"""Wiki.js GraphQL HTTP 客户端。

认证：Authorization: Bearer <API_TOKEN>
端点：POST /graphql
"""
from __future__ import annotations

import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)

_LIST_QUERY = """
query {
  pages {
    list(orderBy: UPDATED) {
      id
      path
      title
      updatedAt
      createdAt
      isPublished
    }
  }
}
"""

_SINGLE_QUERY = """
query ($id: Int!) {
  pages {
    single(id: $id) {
      id
      path
      title
      content
      updatedAt
      description
      tags {
        tag
      }
    }
  }
}
"""


class WikiClientError(Exception):
    pass


class WikiClient:
    def __init__(self, base_url: str, api_token: str, timeout: int = 30) -> None:
        self._endpoint = base_url.rstrip("/") + "/graphql"
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
            }
        )

    def _gql(self, query: str, variables: dict[str, Any] | None = None) -> dict:
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables
        resp = self._session.post(self._endpoint, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        if "errors" in data:
            raise WikiClientError(f"GraphQL 错误: {data['errors']}")
        return data.get("data", {})

    def list_pages(self) -> list[dict]:
        """返回全量页面列表（不含内容），每项含 id/path/title/updatedAt/isPublished。"""
        data = self._gql(_LIST_QUERY)
        pages = data.get("pages", {}).get("list", [])
        return [p for p in pages if p.get("isPublished", True)]

    def get_page(self, page_id: int) -> dict:
        """获取单页完整内容（Markdown）。"""
        data = self._gql(_SINGLE_QUERY, {"id": page_id})
        page = data.get("pages", {}).get("single")
        if page is None:
            raise WikiClientError(f"页面 {page_id} 不存在或无权访问")
        return page
