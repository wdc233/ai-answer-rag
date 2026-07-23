"""网页文档站 → StarRocks 向量知识库同步脚本。

支持所有基于 Docusaurus / VuePress / GitBook 等框架的官方文档站。
首次运行全量抓取，后续根据内容 hash 增量同步（无需服务端 ETag）。

URL 收集策略（自动选择）：
  优先解析 /sitemap.xml；失败则从入口页侧边栏提取链接。

用法：
    # 同步 StarRocks 最新版文档（sitemap 自动过滤版本号，只取无版本号路径）
    python scripts/sync_web_docs.py \\
        --url https://docs.starrocks.io/docs/introduction/StarRocks_intro/ \\
        --name starrocks-latest

    # 同步指定版本（例如 3.5）
    python scripts/sync_web_docs.py \\
        --url https://docs.starrocks.io/docs/3.5/introduction/StarRocks_intro/ \\
        --prefix https://docs.starrocks.io/docs/3.5/ \\
        --name starrocks-3.5

    # 强制全量重建
    python scripts/sync_web_docs.py --url ... --full

    # 只预览，不写库（测试时加 --max-pages 5 更快）
    python scripts/sync_web_docs.py --url ... --dry-run --max-pages 5

    # 礼貌爬取间隔（默认 0.5 秒）
    python scripts/sync_web_docs.py --url ... --delay 1.0
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import Document, StorageContext, VectorStoreIndex  # noqa: E402
from llama_index.core.node_parser import MarkdownNodeParser  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.module.llm import apply_global_models  # noqa: E402
from app.module.web_crawler import WebCrawler  # noqa: E402
from app.service.rag_service import get_vector_store  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MAX_RETRIES = 3
RETRY_DELAY = 5


# ---------- 状态管理 ----------

class SyncState:
    """持久化 {url: content_hash} 映射，用于增量判断。"""

    def __init__(self, state_file: Path) -> None:
        self._file = state_file
        self.pages: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self._file.exists():
            try:
                raw = json.loads(self._file.read_text(encoding="utf-8"))
                self.pages = raw.get("pages", {})
                logger.info("加载同步状态：%d 条记录", len(self.pages))
            except Exception as e:
                logger.warning("状态文件损坏，将全量同步: %s", e)
                self.pages = {}

    def save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(
            json.dumps({"pages": self.pages}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def needs_sync(self, url: str, content_hash: str) -> bool:
        return self.pages.get(url) != content_hash

    def mark_synced(self, url: str, content_hash: str) -> None:
        self.pages[url] = content_hash

    def remove(self, url: str) -> None:
        self.pages.pop(url, None)


# ---------- 工具函数 ----------

def _url_to_doc_id(url: str) -> str:
    """将 URL 转为稳定的向量库文档 ID。"""
    # 去掉 scheme 和尾部斜杠，用下划线替换非字母数字字符
    key = url.split("://", 1)[-1].rstrip("/")
    import re
    return "web_" + re.sub(r"[^a-zA-Z0-9_-]", "_", key)[:200]


def _build_nodes(page_info, source_name: str) -> list:
    """将 PageInfo 转为 LlamaIndex 节点列表（MarkdownNodeParser 切片）。"""
    doc = Document(
        text=page_info.markdown,
        doc_id=_url_to_doc_id(page_info.url),
        metadata={
            "source": source_name,
            "url": page_info.url,
            "title": page_info.title,
            "content_hash": page_info.content_hash,
        },
    )
    parser = MarkdownNodeParser()
    return parser.get_nodes_from_documents([doc])


def _fetch_with_retry(crawler: WebCrawler, url: str):
    """抓取单页，失败自动重试，全部失败返回 None。"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            page = crawler.fetch_page(url)
            if page is not None:
                return page
            logger.error("抓取页面内容为空，第 %d/%d 次: %s", attempt, MAX_RETRIES, url)
        except Exception as e:
            logger.error("抓取异常（第 %d/%d 次）%s: %s", attempt, MAX_RETRIES, url, e)
        if attempt < MAX_RETRIES:
            logger.info("等待 %ds 后重试...", RETRY_DELAY)
            time.sleep(RETRY_DELAY)
    logger.error("页面已跳过，%d 次重试全部失败: %s", MAX_RETRIES, url)
    return None


def _sync_page(page_info, vector_store, state: SyncState, source_name: str, dry_run: bool) -> bool:
    """将单页写入向量库，返回是否成功。"""
    nodes = _build_nodes(page_info, source_name)
    if not nodes:
        logger.warning("切片结果为空，跳过: %s", page_info.url)
        state.mark_synced(page_info.url, page_info.content_hash)
        state.save()
        return True

    if dry_run:
        logger.info("[dry-run] %s → %d 个节点", page_info.url, len(nodes))
        return True

    doc_id = _url_to_doc_id(page_info.url)
    vector_store.delete(doc_id)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage_context)

    state.mark_synced(page_info.url, page_info.content_hash)
    state.save()
    logger.info("已写入 %d 节点: %s", len(nodes), page_info.url)
    return True


# ---------- 主流程 ----------

def sync_web_docs(
    entry_url: str,
    name: str | None = None,
    url_prefix: str | None = None,
    exclude_pattern: str | None = None,
    full: bool = False,
    dry_run: bool = False,
    delay: float = 0.5,
    max_pages: int = 0,
) -> None:
    cfg = get_settings()
    apply_global_models(cfg)

    # 用 name 或域名作为状态文件名，隔离不同文档站
    if not name:
        name = urlparse(entry_url).netloc.replace(".", "_")
    state_file = DATA_DIR / f"web_sync_{name}.json"
    source_name = name

    vector_store = get_vector_store(cfg)
    vector_store.ensure_schema()

    state = SyncState(state_file)

    if full and not dry_run:
        logger.info("全量模式：清空状态")
        state.pages.clear()
        state.save()

    crawler = WebCrawler(
        entry_url=entry_url,
        url_prefix=url_prefix,
        exclude_pattern=exclude_pattern,
        request_delay=delay,
        max_pages=max_pages,
    )
    urls = crawler.collect_urls()
    if not urls:
        logger.error("未找到任何文档页面，退出")
        sys.exit(1)

    # 检测已删除页面（在状态中但不在当前 URL 列表里）
    current_url_set = set(urls)
    deleted_urls = [u for u in state.pages if u not in current_url_set]
    if deleted_urls and not dry_run:
        for u in deleted_urls:
            vector_store.delete(_url_to_doc_id(u))
            state.remove(u)
            logger.info("已删除: %s", u)
        state.save()

    cnt_ok = cnt_fail = cnt_skip = 0

    for i, url in enumerate(urls, 1):
        logger.info("[%d/%d] 处理: %s", i, len(urls), url)

        # 增量：先抓取计算 hash，再决定是否写库
        page = _fetch_with_retry(crawler, url)
        if page is None:
            cnt_fail += 1
            continue

        if not full and not state.needs_sync(url, page.content_hash):
            logger.debug("无变更，跳过: %s", url)
            cnt_skip += 1
            continue

        ok = _sync_page(page, vector_store, state, source_name, dry_run)
        if ok:
            cnt_ok += 1
        else:
            cnt_fail += 1

        if delay > 0 and i < len(urls):
            time.sleep(delay)

    print(
        f"\n同步完成 — 成功: {cnt_ok}  失败: {cnt_fail}  "
        f"无变更跳过: {cnt_skip}  删除: {len(deleted_urls)}"
    )
    if cnt_fail:
        print(f"{cnt_fail} 个页面同步失败，请查看日志排查原因。")
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="网页文档站 → StarRocks 向量知识库同步")
    parser.add_argument("--url", required=True, metavar="URL",
                        help="文档入口页 URL（例如某章节首页）")
    parser.add_argument("--name", default=None, metavar="NAME",
                        help="文档源名称，用于状态文件和 metadata.source；默认取域名")
    parser.add_argument("--prefix", default=None, metavar="URL_PREFIX",
                        help="限制爬取范围的 URL 前缀；默认取入口 URL 路径前两段")
    parser.add_argument("--exclude", default=None, metavar="REGEX",
                        help="过滤 URL 的正则表达式（例如过滤旧版本：'/docs/3\\\\.[0-9]+/'）")
    parser.add_argument("--full", action="store_true",
                        help="强制全量同步（忽略内容 hash，重写所有页面）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印计划，不写入向量库")
    parser.add_argument("--delay", type=float, default=0.5, metavar="SECS",
                        help="每页请求间隔（秒），默认 0.5，建议 0.3~2.0")
    parser.add_argument("--max-pages", type=int, default=0, metavar="N",
                        help="最多抓取页数（0 = 不限，用于测试）")
    args = parser.parse_args()

    sync_web_docs(
        entry_url=args.url,
        name=args.name,
        url_prefix=args.prefix,
        exclude_pattern=args.exclude,
        full=args.full,
        dry_run=args.dry_run,
        delay=args.delay,
        max_pages=args.max_pages,
    )


if __name__ == "__main__":
    main()
