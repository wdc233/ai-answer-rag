"""Wiki.js → StarRocks 向量知识库同步脚本。

首次运行全量同步，后续按 updatedAt 增量同步。
失败页面自动重试（最多 MAX_RETRIES 次），重试全部失败则记录日志并继续。

用法：
    python scripts/sync_wiki.py                # 增量同步
    python scripts/sync_wiki.py --full         # 强制全量（清空重建）
    python scripts/sync_wiki.py --dry-run      # 只打印计划，不写库
    python scripts/sync_wiki.py --page-id 42   # 只同步指定页面（调试）
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

# 允许从项目根直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import Document, StorageContext, VectorStoreIndex  # noqa: E402
from llama_index.core.node_parser import MarkdownNodeParser  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.module.llm import apply_global_models  # noqa: E402
from app.module.wiki_client import WikiClient, WikiClientError  # noqa: E402
from app.service.ingest_service import align_markdown  # noqa: E402
from app.service.rag_service import get_vector_store  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

STATE_FILE = Path(__file__).resolve().parents[1] / "data" / "wiki_sync_state.json"
MAX_RETRIES = 3
RETRY_DELAY = 5  # 秒

# 过滤规则：首页（path 为 "/" 或 "home"，title 为 "Home"）
_SKIP_PATHS = {"/", "home"}
_SKIP_TITLES = {"home"}
 
# ---------- 状态管理 ----------

class SyncState:
    def __init__(self) -> None:
        # pages: {str(page_id): updatedAt_str}
        self.pages: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if STATE_FILE.exists():
            try:
                raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                self.pages = raw.get("pages", {})
                logger.info("加载同步状态：%d 条记录", len(self.pages))
            except Exception as e:
                logger.warning("状态文件损坏，将重新全量同步: %s", e)
                self.pages = {}

    def save(self) -> None:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(
            json.dumps({"pages": self.pages}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def needs_sync(self, page_id: int, updated_at: str) -> bool:
        return self.pages.get(str(page_id)) != updated_at

    def mark_synced(self, page_id: int, updated_at: str) -> None:
        self.pages[str(page_id)] = updated_at

    def remove(self, page_id: int) -> None:
        self.pages.pop(str(page_id), None)


# ---------- 工具函数 ----------

def _should_skip(page: dict) -> bool:
    path = (page.get("path") or "").strip("/").lower()
    title = (page.get("title") or "").strip().lower()
    return path in _SKIP_PATHS or title in _SKIP_TITLES


def _page_doc_id(page_id: int) -> str:
    return f"wikijs_{page_id}"


def _build_nodes(page: dict, llm) -> list:
    """Markdown 对齐 → MarkdownNodeParser 切片，返回 BaseNode 列表。"""
    raw_md = page.get("content") or ""
    if not raw_md.strip():
        return []

    tags = [t.get("tag", "") for t in (page.get("tags") or [])]
    clean_md = align_markdown(raw_md, llm)

    doc = Document(
        text=clean_md,
        doc_id=_page_doc_id(page["id"]),
        metadata={
            "source": "wikijs",
            "wiki_id": str(page["id"]),
            "path": page.get("path", ""),
            "title": page.get("title", ""),
            "updated_at": page.get("updatedAt", ""),
            "description": page.get("description", ""),
            "tags": ",".join(tags),
        },
    )
    parser = MarkdownNodeParser()
    return parser.get_nodes_from_documents([doc])


def _fetch_with_retry(client: WikiClient, page_id: int) -> dict | None:
    """拉取单页内容，失败自动重试，全部失败返回 None。"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return client.get_page(page_id)
        except WikiClientError as e:
            logger.error("拉取页面 %d 失败（第 %d/%d 次）: %s", page_id, attempt, MAX_RETRIES, e)
        except Exception as e:
            logger.error("拉取页面 %d 网络异常（第 %d/%d 次）: %s", page_id, attempt, MAX_RETRIES, e)
        if attempt < MAX_RETRIES:
            logger.info("等待 %ds 后重试...", RETRY_DELAY)
            time.sleep(RETRY_DELAY)
    logger.error("页面 %d 已跳过：%d 次重试全部失败", page_id, MAX_RETRIES)
    return None


def _sync_page(
    page_meta: dict,
    client: WikiClient,
    vector_store,
    llm,
    state: SyncState,
    dry_run: bool,
) -> bool:
    """同步单页，返回是否成功。"""
    page_id = page_meta["id"]
    title = page_meta.get("title", "")

    page = _fetch_with_retry(client, page_id)
    if page is None:
        return False

    nodes = _build_nodes(page, llm)
    if not nodes:
        logger.warning("页面 %d [%s] 切片结果为空，跳过", page_id, title)
        state.mark_synced(page_id, page_meta["updatedAt"])
        state.save()
        return True

    if dry_run:
        logger.info("[dry-run] 页面 %d [%s]：将写入 %d 个节点", page_id, title, len(nodes))
        return True

    doc_id = _page_doc_id(page_id)
    # 先删除旧 chunks（新增页面时 doc_id 不存在，delete 是幂等的）
    vector_store.delete(doc_id)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage_context)

    state.mark_synced(page_id, page_meta["updatedAt"])
    state.save()
    logger.info("页面 %d [%s] 同步完成，写入 %d 个节点", page_id, title, len(nodes))
    return True


# ---------- 主流程 ----------

def sync_wiki(
    full: bool = False,
    dry_run: bool = False,
    only_page_id: int | None = None,
) -> None:
    cfg = get_settings()

    if not cfg.wikijs_base_url or not cfg.wikijs_api_token:
        logger.error("请在 .env 中配置 WIKIJS_BASE_URL 和 WIKIJS_API_TOKEN")
        sys.exit(1)

    llm = apply_global_models(cfg)
    vector_store = get_vector_store(cfg)
    vector_store.ensure_schema()

    client = WikiClient(cfg.wikijs_base_url, cfg.wikijs_api_token)
    state = SyncState()

    if full and not dry_run:
        logger.info("全量模式：清空向量表")
        vector_store.clear()
        state.pages.clear()
        state.save()

    # 拉取全量页面列表
    logger.info("拉取 Wiki.js 页面列表...")
    try:
        all_pages = client.list_pages()
    except Exception as e:
        logger.error("拉取页面列表失败: %s", e)
        sys.exit(1)

    logger.info("共 %d 个已发布页面", len(all_pages))

    if only_page_id is not None:
        all_pages = [p for p in all_pages if p["id"] == only_page_id]
        if not all_pages:
            logger.error("未找到 page_id=%d", only_page_id)
            sys.exit(1)

    # 检测 Wiki 中已删除的页面
    wiki_ids = {str(p["id"]) for p in all_pages}
    deleted_ids = [pid for pid in state.pages if pid not in wiki_ids]
    if deleted_ids and not dry_run:
        for pid in deleted_ids:
            vector_store.delete(_page_doc_id(int(pid)))
            state.remove(int(pid))
            logger.info("页面 %s 在 Wiki 中已删除，清除对应向量数据", pid)
        state.save()

    # 统计
    cnt_skip_filter = cnt_skip_unchanged = cnt_ok = cnt_fail = 0

    for page_meta in all_pages:
        page_id = page_meta["id"]
        title = page_meta.get("title", "")

        if _should_skip(page_meta):
            logger.debug("过滤首页: %d [%s]", page_id, title)
            cnt_skip_filter += 1
            continue

        updated_at = page_meta.get("updatedAt", "")
        if not full and not state.needs_sync(page_id, updated_at):
            logger.debug("无变更，跳过: %d [%s]", page_id, title)
            cnt_skip_unchanged += 1
            continue

        logger.info("同步页面 %d [%s]...", page_id, title)
        ok = _sync_page(page_meta, client, vector_store, llm, state, dry_run)
        if ok:
            cnt_ok += 1
        else:
            cnt_fail += 1

    print(
        f"\n✅ 同步完成 — 成功: {cnt_ok}  失败: {cnt_fail}  "
        f"无变更跳过: {cnt_skip_unchanged}  过滤: {cnt_skip_filter}  "
        f"删除: {len(deleted_ids)}"
    )
    if cnt_fail:
        print(f"⚠️  {cnt_fail} 个页面同步失败，请查看日志排查原因。")
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wiki.js → StarRocks 向量知识库同步")
    parser.add_argument("--full", action="store_true", help="强制全量同步（清空重建）")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不写入向量库")
    parser.add_argument("--page-id", type=int, default=None, metavar="ID", help="只同步指定页面 ID")
    args = parser.parse_args()

    sync_wiki(full=args.full, dry_run=args.dry_run, only_page_id=args.page_id)


if __name__ == "__main__":
    main()
