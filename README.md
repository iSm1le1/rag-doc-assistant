# RAG Doc Assistant

基于 **FastAPI + 混合检索（BM25 + 向量检索 + RRF 融合 + Rerank 重排）+ SSE 流式输出** 的轻量级 AI 知识库问答系统。支持多格式技术文档解析、原文页码引用溯源，以及离线检索评测。

## 系统架构

```mermaid
flowchart LR
    A[上传文档 .md / .txt / .pdf] --> B[文本清洗与 Overlap 切片]
    B --> C[BM25 倒排索引]
    B --> D[Vector 向量索引]
    Q[用户提问] --> C
    Q --> D
    C --> E[RRF 倒数排名融合]
    D --> E
    E --> F[Rerank 重排]
    F --> G[Prompt 约束 + LLM / 离线摘要]
    G --> H[SSE 流式输出 + 原文引用溯源]
```

## 核心特性

1. **文档解析与元数据保留**（`app/services/parser.py`）
   - 支持 `.md`、`.txt`、`.pdf` 文档解析，优先在段落与句末边界切分，保留可配置的 `chunk_size` 与 `overlap`。
   - 每个切片绑定 `doc_id`、`filename`、`page`、`chunk_index`，为回答溯源提供精确锚点。
2. **双路混合检索与重排**（`app/services/retriever.py`）
   - **BM25 检索**：纯 Python 实现 Okapi BM25，支持中英文混合分词（英文词元 + 中文单字/双字 bigram）。
   - **Vector 检索**：支持接入 OpenAI 兼容 Embedding API，并在未配置远程 Key 时自动降级为确定性本地特征哈希向量索引，保证无外部依赖即可运行与测试。
   - **RRF 融合 + Rerank**：通过 Reciprocal Rank Fusion（`k=60`）融合多路召回结果，并结合词元覆盖率与短语精确匹配进行重排。
3. **SSE 流式问答与防幻觉溯源**（`app/services/llm.py`）
   - 基于 FastAPI `StreamingResponse` 实现 `text/event-stream` 流式输出（先推送 `citations` 事件，再逐 token 推送 `token` 事件）。
   - System Prompt 强制模型仅依据参考片段作答并标注 `[来源: 文件名#页码]`；未配置 `LLM_API_KEY` 时支持离线检索摘要模式。
4. **量化检索评测**（`eval/eval_retrieval.py`）
   - 内置示例技术文档与测试集，支持一键对比 `BM25 only`、`Vector only`、`Hybrid (RRF)` 与 `Hybrid + Rerank` 的 `Recall@3` 与 `MRR@3`。

## 目录结构

```text
rag-doc-assistant/
├── app/
│   ├── main.py              # FastAPI 应用入口与路由
│   ├── config.py            # 环境变量与检索参数配置
│   ├── models.py            # Pydantic 数据模型
│   └── services/
│       ├── parser.py        # 文档解析与 Overlap 切片
│       ├── retriever.py     # BM25 / Vector / RRF / Rerank 检索引擎
│       ├── store.py         # 知识库持久化与索引同步
│       └── llm.py           # LLM 调用与 SSE 流式生成
├── static/index.html        # 极简单页 Web 交互界面
├── eval/
│   ├── sample_docs/         # 内置 AI 技术示例文档
│   ├── dataset.json         # 检索评测问答集
│   └── eval_retrieval.py    # Recall@3 / MRR@3 评测脚本
├── tests/                   # pytest 单元测试
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## 快速启动

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. （可选）配置大模型 API（不配置也可在离线检索模式下运行）
cp .env.example .env

# 3. 启动服务
uvicorn app.main:app --reload --port 8000
```

启动后访问 `http://127.0.0.1:8000` 即可在网页端上传文档并进行流式问答（API 文档位于 `/docs`）。

## 测试与评测

```bash
# 运行单元测试
python -m pytest -v

# 运行检索对比评测
python eval/eval_retrieval.py
```

在内置示例文档（6 个切片、5 条评测问题）上的运行结果：

```text
Strategy           | Recall@3 |    MRR@3
-----------------------------------------
BM25 only          |  100.0% |   1.0000
Vector only        |  100.0% |   1.0000
Hybrid (RRF)       |  100.0% |   1.0000
Hybrid + Rerank    |  100.0% |   1.0000
```
