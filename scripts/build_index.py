"""命令行构建索引：
markitdown 解析 → LLM 对齐校验 → Markdown 切片 → 嵌入 → 写入 StarRocks。

默认按本地文件内容 hash 增量更新；使用 --full 可强制清空重建。

用法：
    python scripts/build_index.py
    python scripts/build_index.py --full
    python scripts/build_index.py --dry-run
"""
import argparse
import sys
from pathlib import Path

# 允许从项目根直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.service.rag_service import build_index_incremental  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="构建本地文档向量索引到 StarRocks")
    parser.add_argument(
        "--full",
        action="store_true",
        help="强制全量重建：清空向量表后重新导入全部本地文档",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印增量计划，不写入 StarRocks",
    )
    args = parser.parse_args()

    cfg = get_settings()
    docs_path = Path(cfg.docs_path)
    if not docs_path.exists():
        print(f"❌ 文档目录不存在: {docs_path}")
        sys.exit(1)

    mode = "全量重建" if args.full else "增量更新"
    if args.dry_run:
        mode += "（dry-run）"

    print(f"📂 文档目录: {docs_path}")
    print(f"   模式: {mode}")
    print("   管道: markitdown 解析 → LLM 对齐校验 → Markdown 切片 → 嵌入 → StarRocks Stream Load")
    print(f"   LLM: {cfg.llm_model}")
    print(f"   embedding: {cfg.embed_model} (dim={cfg.embed_dim})")
    print(f"   StarRocks: {cfg.starrocks_host}:{cfg.starrocks_port}/{cfg.starrocks_database}.{cfg.starrocks_table}")

    try:
        result = build_index_incremental(cfg, full=args.full, dry_run=args.dry_run)
    except ValueError as e:
        print(f"❌ {e}")
        sys.exit(1)

    print(
        "\n索引构建完成 — "
        f"模式: {result['mode']}  "
        f"新增/修改: {result['changed_files']}  "
        f"删除: {result['deleted_files']}  "
        f"跳过: {result['skipped_files']}  "
        f"写入文件: {result['written_files']}  "
        f"写入节点: {result['written_nodes']}  "
        f"失败: {result['failed_files']}"
    )
    if result["failed_files"]:
        print(f"❌ {result['failed_files']} 个文件导入失败，请查看日志排查原因。")
        sys.exit(2)
    print("✅ 索引构建完成。")


if __name__ == "__main__":
    main()
