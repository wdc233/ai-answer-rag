"""GitHub 仓库 Markdown 文档 → StarRocks 向量知识库同步脚本。

策略：
  - 用 Git Trees API（1 次请求）获取仓库文件树，筛出目标路径下的 .md 文件
  - 用 raw.githubusercontent.com 下载文件内容（不消耗 API 配额）
  - 以 git blob SHA 作增量 key：SHA 未变则跳过，避免重复嵌入
  - 支持 GitHub Token（--token）：未认证 60 次/小时，认证 5000 次/小时

用法：
    # 同步 StarRocks 中文文档（docs/zh 目录，main 分支）
    python scripts/sync_github_docs.py \\
        --repo StarRocks/starrocks \\
        --path docs/zh \\
        --name starrocks-zh

    # 指定分支
    python scripts/sync_github_docs.py \\
        --repo StarRocks/starrocks \\
        --path docs/zh \\
        --branch branch-3.5 \\
        --name starrocks-zh-3.5

    # 使用 GitHub Token（推荐，避免速率限制）
    python scripts/sync_github_docs.py \\
        --repo StarRocks/starrocks \\
        --path docs/zh \\
        --token ghp_xxxxxxxxxxxx

    # 强制全量重建
    python scripts/sync_github_docs.py --repo ... --path ... --full

    # 预览，不写库
    python scripts/sync_github_docs.py --repo ... --path ... --dry-run --max-files 10
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402
from llama_index.core import Document, StorageContext, VectorStoreIndex  # noqa: E402
from llama_index.core.node_parser import MarkdownNodeParser  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.module.llm import apply_global_models  # noqa: E402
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

_GITHUB_API = "https://api.github.com"
_RAW_BASE = "https://raw.githubusercontent.com"


# ---------- GitHub 客户端 ----------

class GitHubClient:
    def __init__(self, token: str | None = None, timeout: int = 30) -> None:
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "Accept": "application/vnd.github+json",
            "User-Agent": "RAG-doc-crawler/1.0",
        })
        if token:
            self._session.headers["Authorization"] = f"Bearer {token}"

    def get_tree(self, repo: str, branch: str) -> list[dict]:
        """用 Git Trees API 递归拿全部文件列表，返回 blob 条目列表。

        每条含：path / sha / size
        """
        url = f"{_GITHUB_API}/repos/{repo}/git/trees/{branch}?recursive=1"
        resp = self._session.get(url, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        if data.get("truncated"):
            logger.warning("文件树被截断（仓库过大），部分文件可能遗漏")
        return [t for t in data.get("tree", []) if t.get("type") == "blob"]

    def get_raw(self, repo: str, branch: str, path: str) -> str:
        """从 raw.githubusercontent.com 下载文件内容（不消耗 API 配额）。"""
        url = f"{_RAW_BASE}/{repo}/{branch}/{path}"
        resp = self._session.get(url, timeout=self._timeout)
        resp.raise_for_status()
        resp.encoding = "utf-8"
        return resp.text

    def check_rate_limit(self) -> dict:
        resp = self._session.get(f"{_GITHUB_API}/rate_limit", timeout=10)
        return resp.json().get("rate", {})


# ---------- 状态管理 ----------

class SyncState:
    """持久化 {file_path: git_blob_sha}，SHA 不变即跳过。"""

    def __init__(self, state_file: Path) -> None:
        self._file = state_file
        self.files: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self._file.exists():
            try:
                raw = json.loads(self._file.read_text(encoding="utf-8"))
                self.files = raw.get("files", {})
                logger.info("加载同步状态：%d 条记录", len(self.files))
            except Exception as e:
                logger.warning("状态文件损坏，将全量同步: %s", e)
                self.files = {}

    def save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(
            json.dumps({"files": self.files}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def needs_sync(self, path: str, sha: str) -> bool:
        return self.files.get(path) != sha

    def mark_synced(self, path: str, sha: str) -> None:
        self.files[path] = sha

    def remove(self, path: str) -> None:
        self.files.pop(path, None)


# ---------- 工具函数 ----------

def _path_to_doc_id(repo: str, branch: str, path: str) -> str:
    """将 repo/branch/path 转为稳定的向量库文档 ID。"""
    import re
    key = f"{repo}/{branch}/{path}"
    return "gh_" + re.sub(r"[^a-zA-Z0-9_-]", "_", key)[:200]


def _build_nodes(content: str, repo: str, branch: str, file_path: str, source_name: str) -> list:
    doc_id = _path_to_doc_id(repo, branch, file_path)
    # 从路径派生标题（去掉目录前缀和扩展名）
    title = Path(file_path).stem.replace("_", " ")
    doc = Document(
        text=content,
        doc_id=doc_id,
        metadata={
            "source": source_name,
            "repo": repo,
            "branch": branch,
            "file_path": file_path,
            "title": title,
            "github_url": f"https://github.com/{repo}/blob/{branch}/{file_path}",
        },
    )
    parser = MarkdownNodeParser()
    return parser.get_nodes_from_documents([doc])


def _fetch_with_retry(client: GitHubClient, repo: str, branch: str, path: str) -> str | None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return client.get_raw(repo, branch, path)
        except requests.HTTPError as e:
            logger.error("下载失败（第 %d/%d 次）%s: %s", attempt, MAX_RETRIES, path, e)
        except Exception as e:
            logger.error("网络异常（第 %d/%d 次）%s: %s", attempt, MAX_RETRIES, path, e)
        if attempt < MAX_RETRIES:
            logger.info("等待 %ds 后重试...", RETRY_DELAY)
            time.sleep(RETRY_DELAY)
    logger.error("已跳过，%d 次重试全部失败: %s", MAX_RETRIES, path)
    return None


def _sync_file(
    file_entry: dict,
    client: GitHubClient,
    repo: str,
    branch: str,
    vector_store,
    state: SyncState,
    source_name: str,
    dry_run: bool,
) -> bool:
    path = file_entry["path"]
    sha = file_entry["sha"]

    content = _fetch_with_retry(client, repo, branch, path)
    if content is None:
        return False

    if not content.strip():
        logger.warning("空文件，跳过: %s", path)
        state.mark_synced(path, sha)
        state.save()
        return True

    nodes = _build_nodes(content, repo, branch, path, source_name)
    if not nodes:
        logger.warning("切片结果为空，跳过: %s", path)
        state.mark_synced(path, sha)
        state.save()
        return True

    if dry_run:
        logger.info("[dry-run] %s → %d 个节点", path, len(nodes))
        return True

    doc_id = _path_to_doc_id(repo, branch, path)
    vector_store.delete(doc_id)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage_context)

    state.mark_synced(path, sha)
    state.save()
    logger.info("已写入 %d 节点: %s", len(nodes), path)
    return True


# ---------- 主流程 ----------

def sync_github_docs(
    repo: str,
    path_prefix: str,
    branch: str = "main",
    name: str | None = None,
    token: str | None = None,
    full: bool = False,
    dry_run: bool = False,
    max_files: int = 0,
) -> None:
    cfg = get_settings()
    apply_global_models(cfg)

    if not name:
        # 默认名：repo 最后一段 + path 最后一段，例如 starrocks_zh
        repo_part = repo.split("/")[-1].lower()
        path_part = path_prefix.strip("/").split("/")[-1].lower()
        name = f"{repo_part}_{path_part}"
    state_file = DATA_DIR / f"github_sync_{name}.json"
    source_name = name

    vector_store = get_vector_store(cfg)
    vector_store.ensure_schema()

    client = GitHubClient(token=token)

    # 检查速率限制
    rate = client.check_rate_limit()
    logger.info("GitHub API 速率：%s/%s（未认证每小时 60 次，认证 5000 次）",
                rate.get("remaining", "?"), rate.get("limit", "?"))
    if int(rate.get("remaining", 1)) < 2:
        logger.error("API 速率已耗尽，请稍后或使用 --token 提升配额")
        sys.exit(1)

    state = SyncState(state_file)

    if full and not dry_run:
        logger.info("全量模式：清空状态")
        state.files.clear()
        state.save()

    # 一次请求拿全部文件树
    logger.info("获取仓库文件树：%s@%s", repo, branch)
    try:
        all_blobs = client.get_tree(repo, branch)
    except Exception as e:
        logger.error("获取文件树失败: %s", e)
        sys.exit(1)

    # 筛选目标路径下的 .md 文件
    prefix = path_prefix.strip("/") + "/"
    md_files = [
        b for b in all_blobs
        if b["path"].startswith(prefix) and b["path"].endswith(".md")
    ]
    logger.info("共发现 %d 个 .md 文件（路径前缀: %s）", len(md_files), prefix)

    if not md_files:
        logger.error("未找到任何 .md 文件，检查 --repo 和 --path 参数")
        sys.exit(1)

    if max_files > 0:
        md_files = md_files[:max_files]
        logger.info("--max-files 限制，只处理前 %d 个文件", max_files)

    # 检测已删除文件
    current_paths = {f["path"] for f in md_files}
    deleted = [p for p in state.files if p not in current_paths]
    if deleted and not dry_run:
        for p in deleted:
            vector_store.delete(_path_to_doc_id(repo, branch, p))
            state.remove(p)
            logger.info("已删除: %s", p)
        state.save()

    cnt_ok = cnt_fail = cnt_skip = 0

    for i, file_entry in enumerate(md_files, 1):
        path = file_entry["path"]
        sha = file_entry["sha"]

        if not full and not state.needs_sync(path, sha):
            logger.debug("SHA 未变，跳过: %s", path)
            cnt_skip += 1
            continue

        logger.info("[%d/%d] 同步: %s", i, len(md_files), path)
        ok = _sync_file(file_entry, client, repo, branch, vector_store, state, source_name, dry_run)
        if ok:
            cnt_ok += 1
        else:
            cnt_fail += 1

    print(
        f"\n同步完成 — 成功: {cnt_ok}  失败: {cnt_fail}  "
        f"SHA未变跳过: {cnt_skip}  删除: {len(deleted)}"
    )
    if cnt_fail:
        print(f"{cnt_fail} 个文件同步失败，请查看日志排查原因。")
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Markdown 文档 → StarRocks 向量知识库同步")
    parser.add_argument("--repo", required=True, metavar="OWNER/REPO",
                        help="GitHub 仓库，例如 StarRocks/starrocks")
    parser.add_argument("--path", required=True, metavar="PATH",
                        help="仓库内的文档目录，例如 docs/zh")
    parser.add_argument("--branch", default="main", metavar="BRANCH",
                        help="分支名，默认 main")
    parser.add_argument("--name", default=None, metavar="NAME",
                        help="文档源名称，用于状态文件隔离；默认取 repo+path 末段")
    parser.add_argument("--token", default=None, metavar="TOKEN",
                        help="GitHub Personal Access Token（推荐，配额从 60→5000 次/小时）")
    parser.add_argument("--full", action="store_true",
                        help="强制全量同步（忽略 SHA，重写所有文件）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印计划，不写入向量库")
    parser.add_argument("--max-files", type=int, default=0, metavar="N",
                        help="最多处理文件数（0 = 不限，用于测试）")
    args = parser.parse_args()

    sync_github_docs(
        repo=args.repo,
        path_prefix=args.path,
        branch=args.branch,
        name=args.name,
        token=args.token,
        full=args.full,
        dry_run=args.dry_run,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    main()
