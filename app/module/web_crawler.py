"""通用文档站网页爬虫。

URL 收集策略（按优先级自动选择）：
  1. Sitemap：尝试 /sitemap.xml，解析所有 <loc>，按 url_prefix 过滤（推荐）
  2. 侧边栏解析：从入口页 HTML 提取侧边栏链接（适用于服务端渲染的文档站）

页面抓取：
  - 提取正文 HTML，用 markitdown 转为 Markdown，保留标题层级
"""
from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET

import requests
from markitdown import MarkItDown

logger = logging.getLogger(__name__)

# 抓取时的 User-Agent，模拟普通浏览器避免被拒
_UA = (
    "Mozilla/5.0 (compatible; RAG-doc-crawler/1.0; +https://github.com/)"
)

# 各文档站侧边栏容器的 CSS 选择器（按优先级依次尝试）
_NAV_SELECTORS = [
    "nav.theme-doc-sidebar-container",  # Docusaurus v2/v3
    "aside.sidebar",
    "nav[aria-label='Docs sidebar']",
    "nav[aria-label='docs']",
    ".sidebar",
    "#sidebar",
    "nav",
]

# 正文容器选择器
_CONTENT_SELECTORS = [
    "article.theme-doc-markdown",  # Docusaurus
    "article",
    "main .markdown",
    "main",
    ".content",
    "#content",
]


class PageInfo:
    """单页抓取结果。"""

    __slots__ = ("url", "title", "markdown", "content_hash")

    def __init__(self, url: str, title: str, markdown: str) -> None:
        self.url = url
        self.title = title
        self.markdown = markdown
        self.content_hash = hashlib.md5(markdown.encode()).hexdigest()


class WebCrawler:
    """从入口 URL 出发，爬取同域下的文档树。

    Args:
        entry_url:      文档入口页，爬取范围限定在 url_prefix 内
        url_prefix:     限制爬取范围的 URL 前缀；None 时自动取入口 URL 路径前两段
        exclude_pattern: 正则表达式，匹配的 URL 会被过滤掉（例如过滤版本化路径）
        request_delay:  每次请求后等待秒数（礼貌爬取）
        timeout:        单次 HTTP 请求超时（秒）
        max_pages:      最多抓取页数，0 表示不限
    """

    def __init__(
        self,
        entry_url: str,
        url_prefix: str | None = None,
        exclude_pattern: str | None = None,
        request_delay: float = 0.5,
        timeout: int = 30,
        max_pages: int = 0,
    ) -> None:
        import re as _re
        self.entry_url = entry_url.rstrip("/") + "/"
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_pages = max_pages
        self._exclude_re = _re.compile(exclude_pattern) if exclude_pattern else None

        parsed = urlparse(entry_url)
        self.base_origin = f"{parsed.scheme}://{parsed.netloc}"

        if url_prefix:
            self.url_prefix = url_prefix
        else:
            parts = parsed.path.strip("/").split("/")
            prefix_parts = parts[:2] if len(parts) >= 2 else parts[:1]
            self.url_prefix = self.base_origin + "/" + "/".join(prefix_parts) + "/"

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _UA, "Accept-Language": "zh-CN,zh;q=0.9"})
        self._md_converter = MarkItDown(enable_plugins=False)

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def collect_urls(self) -> list[str]:
        """收集文档页面 URL 列表。优先从 sitemap 获取，失败则解析侧边栏。"""
        urls = self._collect_from_sitemap()
        if urls:
            logger.info("sitemap 模式：共 %d 个页面（前缀: %s）", len(urls), self.url_prefix)
            return urls

        logger.info("sitemap 不可用，回退到侧边栏解析模式")
        return self._collect_from_sidebar()

    def _collect_from_sitemap(self) -> list[str]:
        """解析 /sitemap.xml，返回匹配 url_prefix 的 URL 列表。"""
        sitemap_url = self.base_origin + "/sitemap.xml"
        try:
            resp = self._get(sitemap_url)
        except Exception as e:
            logger.debug("sitemap 请求失败: %s", e)
            return []

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as e:
            logger.debug("sitemap 解析失败: %s", e)
            return []

        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        all_locs = [el.text.strip() for el in root.findall("sm:url/sm:loc", ns) if el.text]

        # 按 url_prefix 过滤，并去掉分类索引页（以 / 结尾且下面还有子页面的目录页通常内容稀薄）
        filtered = [u for u in all_locs if u.startswith(self.url_prefix)]
        if self._exclude_re:
            before = len(filtered)
            filtered = [u for u in filtered if not self._exclude_re.search(u)]
            logger.info("exclude_pattern 过滤掉 %d 个 URL", before - len(filtered))
        return filtered

    def _collect_from_sidebar(self) -> list[str]:
        """从入口页解析侧边栏链接（服务端渲染文档站的 fallback）。"""
        try:
            resp = self._get(self.entry_url)
        except Exception as e:
            logger.error("无法获取入口页 %s: %s", self.entry_url, e)
            return []

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(resp.text, "html.parser")
        nav = self._find_nav(soup)
        if nav is None:
            logger.warning("未找到侧边栏，回退：提取入口页内所有同域文档链接")
            nav = soup

        urls: OrderedDict[str, None] = OrderedDict()
        for a in nav.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#") or href.startswith("javascript"):
                continue
            full = urljoin(self.entry_url, href).split("#")[0]
            full = full.rstrip("/") + "/"
            if full.startswith(self.url_prefix):
                urls[full] = None

        urls[self.entry_url] = None
        result = list(urls.keys())
        logger.info("侧边栏共发现 %d 个文档页面", len(result))
        return result

    def fetch_page(self, url: str) -> PageInfo | None:
        """抓取单页并转为 Markdown，失败返回 None。"""
        try:
            resp = self._get(url)
        except Exception as e:
            logger.error("抓取失败 %s: %s", url, e)
            return None

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(resp.text, "html.parser")

        # 提取标题
        title = ""
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)
        elif soup.title:
            title = soup.title.get_text(strip=True)

        # 提取正文 HTML
        content_el = self._find_content(soup)
        if content_el is None:
            logger.warning("未找到正文区域: %s", url)
            content_el = soup.body or soup

        # 去掉正文内的导航/页脚干扰
        for tag in content_el.find_all(["nav", "footer", "aside", "script", "style"]):
            tag.decompose()

        html_fragment = str(content_el)

        # markitdown 转 Markdown（传 HTML 字符串）
        markdown = self._html_to_markdown(html_fragment, url)
        if not markdown.strip():
            logger.warning("转换结果为空: %s", url)
            return None

        return PageInfo(url=url, title=title, markdown=markdown)

    def crawl_all(self) -> list[PageInfo]:
        """抓取全部页面，返回 PageInfo 列表（保持侧边栏顺序）。"""
        urls = self.collect_urls()
        if self.max_pages > 0:
            urls = urls[: self.max_pages]

        results: list[PageInfo] = []
        for i, url in enumerate(urls, 1):
            logger.info("[%d/%d] 抓取: %s", i, len(urls), url)
            page = self.fetch_page(url)
            if page:
                results.append(page)
            if self.request_delay > 0 and i < len(urls):
                time.sleep(self.request_delay)

        logger.info("共成功抓取 %d / %d 页", len(results), len(urls))
        return results

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _get(self, url: str) -> requests.Response:
        resp = self._session.get(url, timeout=self.timeout, allow_redirects=True)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        return resp

    def _find_nav(self, soup):
        for sel in _NAV_SELECTORS:
            el = soup.select_one(sel)
            if el:
                return el
        return None

    def _find_content(self, soup):
        for sel in _CONTENT_SELECTORS:
            el = soup.select_one(sel)
            if el:
                return el
        return None

    def _html_to_markdown(self, html: str, source_url: str) -> str:
        """将 HTML 片段转为 Markdown（借助 markitdown）。"""
        import tempfile
        import os

        # markitdown 通过文件路径工作，写临时 .html 文件再转换
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", delete=False, encoding="utf-8"
        ) as f:
            f.write(f"<!-- source: {source_url} -->\n{html}")
            tmp_path = f.name
        try:
            result = self._md_converter.convert(tmp_path)
            return result.text_content or ""
        except Exception as e:
            logger.warning("markitdown 转换失败 (%s): %s", source_url, e)
            # 降级：简单提取文本
            from bs4 import BeautifulSoup
            return BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
        finally:
            os.unlink(tmp_path)
