# RAG 问答助手

基于 RAG（检索增强生成）的智能问答助手。模型层全部对接**本地部署**的大模型（OpenAI 兼容协议），向量库使用自部署的 **StarRocks**（HNSW 向量索引）。

## 架构

```
文档(docs/) ──markitdown解析──> Markdown ──LLM对齐校验──> 干净Markdown
     │
     └──Markdown标题切片──> Embedding(本地) ──> StarRocks (ARRAY<FLOAT> + HNSW)
                                                      │
用户提问 ──> Embedding ──> StarRocks ANN 召回 top_k ──> Rerank(本地) top_n ──> LLM(本地) 生成答案
```

- **RAG 框架**：LlamaIndex（0.12.x）
- **文档摄取**：markitdown 统一解析为 Markdown → 本地 LLM 对齐校验清洗 → `MarkdownNodeParser` 按标题结构切片
- **LLM / Embedding / Rerank**：本地部署，均通过 `URL + API Key` 接入（OpenAI 兼容）
- **向量库**：StarRocks（余弦相似度 + HNSW），自定义 `StarRocksVectorStore`
- **接口**：FastAPI（同步 / SSE 流式 / 重建索引）
- **评测**：ragas

## 目录结构

分层架构：`api` 只管 HTTP，`service` 编排业务，`module` 提供可复用组件，`config` 集中配置。

```
app/
├── main.py                        应用入口：装配 FastAPI + 生命周期 + 路由
├── api/                           接口层
│   ├── routes.py                  路由：/chat, /chat/stream, /reindex, /health
│   └── schemas.py                 请求/响应模型
├── config/                        配置层
│   └── settings.py                配置中心（读 .env）
├── module/                        组件层（可复用基础设施）
│   ├── llm.py                     LLM / Embedding 工厂（本地模型接入）
│   ├── rerank.py                  OpenAI 兼容 Rerank 客户端 + 后处理器
│   ├── prompts.py                 提示词模板（问答 + 文档清洗）
│   └── vector_store/
│       └── starrocks_store.py     自定义 StarRocks 向量库
└── service/                       业务编排层
    ├── rag_service.py             索引构建/加载、查询引擎装配
    ├── ingest_service.py          文档摄取：markitdown 解析 → LLM 对齐校验 → Markdown 切片
    └── eval_service.py            ragas 评测
scripts/build_index.py             命令行构建索引
docs/                              知识库文档（放入你的文档）
tests/eval_dataset.jsonl           评测样例
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的本地模型服务地址与 StarRocks 连接信息：

```bash
cp .env.example .env
```

关键配置：

| 配置 | 说明 |
|------|------|
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | 生成模型（`/v1/chat/completions`） |
| `EMBED_BASE_URL` / `EMBED_API_KEY` / `EMBED_MODEL` | 向量模型（`/v1/embeddings`） |
| `EMBED_DIM` | 向量维度，必须与模型实际输出一致（当前 **1536**） |
| `RERANK_BASE_URL` / `RERANK_API_KEY` / `RERANK_MODEL` | 重排模型（`POST /rerank`） |
| `STARROCKS_*` | StarRocks 连接（MySQL 协议，默认端口 9030） |
| `SIMILARITY_TOP_K` / `RERANK_TOP_N` | 召回数量 / 重排后保留数量 |

> Rerank 服务接口约定：`POST /rerank`，入参 `{model, query, documents, top_n}`，返回 `{"results": [{"index": i, "score": s}, ...]}`。

### 3. 放入文档并构建索引

把文档（PDF / DOCX / TXT / Markdown）放到 `docs/`，然后：

```bash
python scripts/build_index.py
```

脚本会依次执行：**markitdown 解析 → LLM 对齐校验清洗 → Markdown 标题切片 → 嵌入 → 写入 StarRocks**，并自动在 StarRocks 中建库、建表、创建 HNSW 向量索引。

### 4. 启动服务

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

### 5. 调用

同步问答：

```bash
curl -X POST http://127.0.0.1:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Starrocks如何通过快照恢复集群"}'
```

流式问答（SSE）：

```bash
curl -N -G --data-urlencode "question=Starrocks如何通过快照恢复集群？" "http://127.0.0.1:8080/chat/stream"
```

重建索引：

```bash
curl -X POST http://127.0.0.1:8080/reindex
```

### 6. 评测（可选）

编辑 `tests/eval_dataset.jsonl`，填入真实问题与标准答案，然后：

```bash
python -m app.service.eval_service
```

## 接口一览

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查，含索引加载状态 |
| POST | `/chat` | 同步问答，返回答案 + 引用来源 |
| GET | `/chat/stream` | SSE 流式问答 |
| POST | `/reindex` | 重新读取 docs 并重建索引 |

## 安全提示

⚠️ **本服务默认无鉴权**，仅建议在内网 / localhost 环境运行。生产环境部署时请务必：

- 在反向代理（Nginx）或 FastAPI 中间件层增加 **API Key / OAuth 鉴权**
- 限制 StarRocks 与模型服务的网络访问范围
- 不要将 `.env`、`Key.json` 等含密钥文件提交到版本库（已在 `.gitignore` 中）

## StarRocks 版本说明

向量索引功能需 **StarRocks 3.4+**（已在 3.5 验证）。

**首次使用必须开启 FE 配置**（默认关闭）：

```sql
ADMIN SET FRONTEND CONFIG ("enable_experimental_vector" = "true");
```

永久生效需在 `fe.conf` 中加入 `enable_experimental_vector = true` 并重启 FE。

建表使用 `ARRAY<FLOAT>` 列 + `USING VECTOR` HNSW 索引，检索使用 `approx_cosine_similarity()`。查询 SQL 的 `ORDER BY` 必须直接写函数调用（不能用别名），否则 HNSW 索引不生效，退化为全表扫描。若你的版本在向量函数名或索引属性上有差异，请相应调整 `app/module/vector_store/starrocks_store.py`。
