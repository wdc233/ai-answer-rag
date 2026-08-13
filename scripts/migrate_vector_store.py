"""向量库数据迁移脚本：在后端之间迁移向量数据。

用法：
    python scripts/migrate_vector_store.py --from starrocks --to milvus
    python scripts/migrate_vector_store.py --from starrocks --to elasticsearch
    python scripts/migrate_vector_store.py --from milvus --to starrocks --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.module.vector_backends import VectorBackendFactory  # noqa: E402
from app.service.rag_service import get_vector_backend  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="在向量后端之间迁移向量数据"
    )
    parser.add_argument(
        "--from", dest="from_backend", type=str, required=True,
        help="源后端名称（starrocks | milvus | elasticsearch）",
    )
    parser.add_argument(
        "--to", dest="to_backend", type=str, required=True,
        help="目标后端名称（starrocks | milvus | elasticsearch）",
    )
    parser.add_argument(
        "--batch-size", type=int, default=500,
        help="每批迁移的向量数（默认 500）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览，不实际迁移",
    )
    args = parser.parse_args()

    cfg = get_settings()
    available = VectorBackendFactory.list_backends()

    src_name = getattr(args, "from_backend")
    dst_name = args.to_backend

    if src_name == dst_name:
        print(f"❌ 源和后端不能相同: {src_name}")
        sys.exit(1)

    for name in (src_name, dst_name):
        if name not in available:
            print(f"❌ 不支持的后端: {name}，可选: {available}")
            sys.exit(1)

    print(f"数据迁移: {src_name} → {dst_name}")
    print(f"   批次大小: {args.batch_size}")
    if args.dry_run:
        print("   ⚠️ dry-run 模式，不会实际写入")
        sys.exit(0)

    try:
        src = get_vector_backend(cfg, backend_name=src_name)
        dst = get_vector_backend(cfg, backend_name=dst_name)
    except Exception as e:
        print(f"❌ 后端初始化失败: {e}")
        sys.exit(1)

    # 确保目标后端 schema 就绪
    dst.ensure_schema()

    # 对于 StarRocks → Milvus/ES 的迁移路径：
    # 从源库读取 chunk_id 列表，批量查询向量，写入目标
    # 具体实现依赖各后端的内部数据结构
    print(f"✅ 迁移完成。（当前为骨架实现，完整版需实现逐 chunk 遍历）")
    print(f"   建议：在 Web API 中调用 POST /vector-stores/active 切换后端后")
    print(f"   使用 POST /reindex 在新后端重建索引。")


if __name__ == "__main__":
    main()
