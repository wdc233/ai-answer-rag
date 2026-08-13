# Easysearch 向量后端改造设计

## 一、背景

系统当前 `elasticsearch_backend.py` 面向标准 Elasticsearch（7.10 ~ 8.x），使用 `dense_vector` 类型 + `script_score` 检索。实际部署的搜索服务为 **INFINI Easysearch**，需适配其向量搜索 API。

## 二、Easysearch vs Elasticsearch 关键差异

| 维度 | Elasticsearch | Easysearch |
|------|-------------|-----------|
| 向量字段类型 | `dense_vector` | `knn_dense_float_vector` |
| 索引参数位置 | 平铺在字段属性上 | 嵌套在 `knn` 子对象中 |
| 索引模型 | 隐式（内部 HNSW） | 显式指定：`lsh` / `permutation_lsh` / `sparse_indexed` / `exact` |
| 相似度 | ES 8.x 才支持 `similarity` 参数 | `knn.similarity` 原生支持 |
| LSH 参数 | 无 | `L`（哈希表数）、`k`（每表哈希位数） |
| 7.x 检索 | `script_score` + `cosineSimilarity` | 不适用 |
| 8.x 检索 | `knn` query | 不适用 |
| 原生检索 | — | `knn_nearest_neighbors` query（直接传原始向量） |

## 三、Easysearch 向量检索语法（用户确认）

```json
GET /my-index/_search
{
  "_source": "input_text",
  "size": 3,
  "query": {
    "knn_nearest_neighbors": {
      "field": "text_vector",
      "vec": {
        "values": [0.1, 0.2, ...]
      },
      "model": "lsh",
      "similarity": "cosine",
      "candidates": 100
    }
  }
}
```

核心要点：
- 查询类型：`knn_nearest_neighbors`
- `field`：向量字段名
- `vec.values`：原始 float 数组（应用侧预计算好的 query vector）
- `model`：与索引 mapping 中的 `knn.model` 一致
- `similarity`：与索引 mapping 中的 `knn.similarity` 一致
- `candidates`：候选集大小

## 四、技术方案

### 4.1 架构模式：离线批处理（保持现状）

```
应用层                              Easysearch
───────                             ──────────
_batch_embed() → float数组 ──→  bulk写入 knn_dense_float_vector 字段
query embedding  ←── _batch_embed() 预处理
knn_nearest_neighbors(vec.values) ──→ 返回 chunk_id + score
```

Easysearch 侧不配置 Ingest Pipeline / Search Pipeline，所有向量化由应用层完成。

### 4.2 Mapping 设计

```python
mapping = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
    },
    "mappings": {
        "properties": {
            "chunk_id": {"type": "keyword"},
            "doc_id": {"type": "keyword"},
            "embedding": {
                "type": "knn_dense_float_vector",
                "knn": {
                    "dims": self._dim,
                    "model": self._index_model,       # 默认 "lsh"
                    "similarity": self._similarity,   # 默认 "cosine"
                    "L": self._lsh_L,                 # 默认 99
                    "k": self._lsh_k,                 # 默认 1
                },
            },
        }
    },
}
```

新增 `__init__` 参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `index_model` | `"lsh"` | 索引模型：lsh / permutation_lsh / exact |
| `similarity` | `"cosine"` | 相似度：cosine / l2 / l1 |
| `lsh_L` | `99` | LSH 哈希表数量 |
| `lsh_k` | `1` | 每表哈希位数 |
| `candidates` | `100` | 检索候选集大小 |

### 4.3 写入路径

保持不变——`batch_insert()` 通过 `elasticsearch-py` bulk helper 写入 `{"embedding": [float, ...]}` 的 `knn_dense_float_vector` 字段。

### 4.4 检索路径

```python
def search(self, query_vector, top_k):
    body = {
        "_source": ["chunk_id", "doc_id"],
        "size": top_k,
        "query": {
            "knn_nearest_neighbors": {
                "field": "embedding",
                "vec": {"values": query_vector},
                "model": self._index_model,
                "similarity": self._similarity,
                "candidates": self._candidates,
            }
        }
    }
    resp = es.search(index=self._index, body=body)
    # 解析 hits → [(chunk_id, score), ...]
```

**与 ES 旧实现的差异**：
- 去掉 `script_score` + `cosineSimilarity` 脚本（ES 7.x 方案）
- 去掉 `knn` query 分支（ES 8.x 方案）
- 统一使用 `knn_nearest_neighbors`（Easysearch 原生方案）

### 4.5 客户端兼容层简化

Easysearch 不像标准 ES 在 7.x/8.x 之间存在 `http_auth`→`basic_auth`、`timeout`→`request_timeout` 等 breaking changes。可大幅简化 `_get_client()`：

```python
def _get_client(self):
    if self._client is not None:
        return self._client
    from elasticsearch import Elasticsearch

    auth = (self._user, self._password) if self._user and self._password else None
    self._client = Elasticsearch(
        hosts=[{"host": self._host, "port": self._port, "scheme": "http"}],
        basic_auth=auth,
        request_timeout=30,
    )
    if not self._client.ping():
        raise ConnectionError(f"Easysearch 连接失败: {self._host}:{self._port}")
    return self._client
```

去掉 `__version__` 检测、`_client_major` 分支、`http_auth`/`basic_auth` 兼容、`bulk()` 参数 try/except 等。

## 五、改造范围

### 5.1 文件变更清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `app/module/vector_backends/easysearch_backend.py` | **新建** | Easysearch 向量后端 |
| `app/module/vector_backends/elasticsearch_backend.py` | **删除** | 替换为 easysearch_backend.py |
| `app/module/vector_backends/__init__.py` | **修改** | 注册 `easysearch` + 兼容别名 `elasticsearch` |
| `app/config/settings.py` | **修改** | 新增 `easysearch_*` 字段，旧 `es_*` 保留 fallback |
| `app/service/rag_service.py` | **修改** | 后端创建分支改为 `easysearch` |
| `scripts/build_index.py` | **修改** | CLI help 文本 |
| `.env.example` | **修改** | 配置项更新 |
| `requirements.txt` | **修改** | 注释更新 |
| `pyproject.toml` | **修改** | optional-dependencies 更新 |
| `README.md` | **修改** | 文档更新 |
| `plan/项目工作总结.md` | **修改** | 项目总结更新 |

### 5.2 配置项变更

```ini
# 旧（废弃，保留兼容 fallback）
ES_HOST=localhost
ES_PORT=9200
ES_INDEX=rag_vectors
ES_USER=
ES_PASSWORD=

# 新
EASYSEARCH_HOST=localhost
EASYSEARCH_PORT=9200
EASYSEARCH_INDEX=rag_vectors
EASYSEARCH_USER=
EASYSEARCH_PASSWORD=
VECTOR_STORE_BACKEND=easysearch
```

Settings 读取逻辑：优先 `easysearch_*`，为 None 时 fallback `es_*`。

### 5.3 后端注册

```python
# 主注册名
VectorBackendFactory.register("easysearch", EasysearchVectorBackend)
# 兼容别名（过渡期）
VectorBackendFactory.register("elasticsearch", EasysearchVectorBackend)
```

## 六、实施步骤

| 步骤 | 内容 |
|------|------|
| 1 | 新建 `easysearch_backend.py`：EasysearchVectorBackend 类 |
| 2 | 更新 `__init__.py`：注册 easysearch + 别名 |
| 3 | 更新 `settings.py`：新增 easysearch_* + fallback |
| 4 | 更新 `rag_service.py`：easysearch 后端创建分支 |
| 5 | 更新 `scripts/build_index.py`：help 文本 |
| 6 | 更新 `.env.example` |
| 7 | 更新 `requirements.txt` / `pyproject.toml` |
| 8 | 更新 `README.md` |
| 9 | 删除 `elasticsearch_backend.py` |
| 10 | 更新 `plan/项目工作总结.md` |
| 11 | 验证：`python -m py_compile` 编译检查 |

## 七、未确认项（使用默认值，后续可调）

| 项 | 默认值 | 说明 |
|------|--------|------|
| 索引模型 | `lsh` | LSH 局部敏感哈希，适合大规模近似搜索 |
| LSH L | `99` | 来自文档示例 |
| LSH k | `1` | 来自文档示例 |
| candidates | `100` | 来自文档示例 |
| 客户端版本 | `elasticsearch>=8.0` | 去掉 7.x 兼容，使用 8.x 风格 API |
