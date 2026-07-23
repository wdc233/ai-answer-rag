"""从 GitHub 仓库下载指定目录下的 .md 文件到本地目录。

不需要 git，直接用 GitHub API + raw 内容接口。

用法：
    python scripts/download_github_docs.py \\
        --repo StarRocks/starrocks \\
        --path docs/zh \\
        --branch branch-3.5 \\
        --out docs/starrocks-zh-3.5

    # 系统代理无效时手动指定（例如 Clash 默认端口 7890）
    python scripts/download_github_docs.py \\
        --repo StarRocks/starrocks --path docs/zh \\
        --branch branch-3.5 --out docs/starrocks-zh-3.5 \\
        --proxy http://127.0.0.1:7890

    # 使用 GitHub Token（未认证 60 次/小时，认证 5000 次/小时；下载文件本身不限）
    python scripts/download_github_docs.py \\
        --repo StarRocks/starrocks --path docs/zh \\
        --branch branch-3.5 --out docs/starrocks-zh-3.5 \\
        --token ghp_xxxx
"""
import argparse
import sys
import time
from pathlib import Path

import requests

_GITHUB_API = "https://api.github.com"
_RAW_BASE = "https://raw.githubusercontent.com"


def _proxies(proxy: str | None) -> dict | None:
    if proxy:
        return {"http": proxy, "https": proxy}
    return None


def get_md_files(repo: str, branch: str, path_prefix: str, token: str | None, proxy: str | None = None) -> list[dict]:
    """用 Git Trees API 一次请求拿全部文件列表。"""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "doc-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    url = f"{_GITHUB_API}/repos/{repo}/git/trees/{branch}?recursive=1"
    resp = requests.get(url, headers=headers, timeout=30, proxies=_proxies(proxy))
    resp.raise_for_status()
    data = resp.json()
    if data.get("truncated"):
        print("警告：文件树被截断，部分文件可能遗漏")

    prefix = path_prefix.strip("/") + "/"
    return [
        t for t in data.get("tree", [])
        if t.get("type") == "blob"
        and t["path"].startswith(prefix)
        and t["path"].endswith(".md")
    ]


def download_file(repo: str, branch: str, path: str, token: str | None, proxy: str | None = None, timeout: int = 30) -> str:
    headers = {"User-Agent": "doc-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{_RAW_BASE}/{repo}/{branch}/{path}"
    resp = requests.get(url, headers=headers, timeout=timeout, proxies=_proxies(proxy))
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.text


def main() -> None:
    parser = argparse.ArgumentParser(description="从 GitHub 下载文档目录到本地")
    parser.add_argument("--repo", required=True, help="仓库，例如 StarRocks/starrocks")
    parser.add_argument("--path", required=True, help="仓库内目录，例如 docs/zh")
    parser.add_argument("--branch", default="main", help="分支名，默认 main")
    parser.add_argument("--out", required=True, help="本地输出目录，例如 docs/starrocks-zh-3.5")
    parser.add_argument("--token", default=None, help="GitHub Token（可选，提升 API 速率限制）")
    parser.add_argument("--proxy", default=None, metavar="URL",
                        help="HTTP 代理，例如 http://127.0.0.1:7890")
    parser.add_argument("--delay", type=float, default=0.05, help="每文件下载间隔秒数，默认 0.05")
    args = parser.parse_args()

    out_dir = Path(args.out)
    prefix = args.path.strip("/")

    print(f"获取文件列表：{args.repo}@{args.branch}/{prefix}")
    if args.proxy:
        print(f"使用代理：{args.proxy}")
    try:
        files = get_md_files(args.repo, args.branch, prefix, args.token, args.proxy)
    except Exception as e:
        print(f"获取文件列表失败: {e}")
        sys.exit(1)

    print(f"共 {len(files)} 个 .md 文件，开始下载到 {out_dir}/")

    ok = fail = skip = 0
    for i, f in enumerate(files, 1):
        path = f["path"]
        rel = path[len(prefix):].lstrip("/")
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists():
            skip += 1
            print(f"[{i}/{len(files)}] 已存在，跳过: {rel}")
            continue

        for attempt in range(1, 4):
            try:
                content = download_file(args.repo, args.branch, path, args.token, args.proxy)
                dest.write_text(content, encoding="utf-8")
                print(f"[{i}/{len(files)}] OK  {rel}  ({len(content)} 字节)")
                ok += 1
                break
            except Exception as e:
                print(f"[{i}/{len(files)}] 失败（第{attempt}/3次）{rel}: {e}")
                if attempt < 3:
                    time.sleep(5)
                else:
                    fail += 1

        if args.delay > 0:
            time.sleep(args.delay)

    print(f"\n完成 — 下载: {ok}  跳过(已存在): {skip}  失败: {fail}")
    print(f"文件保存在: {out_dir.resolve()}")
    if fail:
        sys.exit(2)


if __name__ == "__main__":
    main()
