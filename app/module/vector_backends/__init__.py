"""向量存储后端插件包。

提供：
  - VectorBackend：统一向量存储抽象接口
  - VectorBackendFactory：后端注册与创建

内置后端：StarRocksVectorBackend, MilvusVectorBackend, EasysearchVectorBackend。

导入本包时自动注册所有内置后端。
"""

from app.module.vector_backends.base import VectorBackend, VectorBackendFactory
from app.module.vector_backends.starrocks_backend import StarRocksVectorBackend

# 注册内置后端
VectorBackendFactory.register("starrocks", StarRocksVectorBackend)

# Milvus / Easysearch 为可选依赖，导入失败时仅跳过注册
try:
    from app.module.vector_backends.milvus_backend import MilvusVectorBackend
    VectorBackendFactory.register("milvus", MilvusVectorBackend)
except ImportError:
    pass

try:
    from app.module.vector_backends.easysearch_backend import EasysearchVectorBackend
    VectorBackendFactory.register("easysearch", EasysearchVectorBackend)
    # 兼容旧配置名
    VectorBackendFactory.register("elasticsearch", EasysearchVectorBackend)
except ImportError:
    pass

__all__ = [
    "VectorBackend",
    "VectorBackendFactory",
    "StarRocksVectorBackend",
]
