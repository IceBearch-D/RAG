# Hybrid RAG Retrieval System

一个面向企业知识库问答的原生 Python RAG 项目。项目重点是可解释的检索链路，而不是隐藏在大型框架中的黑盒调用：中文 BM25、Dense Retrieval、RRF、Multi-Query、Parent-Child、Cross-Encoder、Citation、Metadata Filter、Query Router、标准 Retrieval Evaluation 和 Trace 都可以独立观察与实验。

项目不使用 LangChain。默认运行模式为本地 Ollama；在线 GLM 模式通过环境变量显式开启。

## Project Goals

- 对 PDF、DOCX、TXT、Markdown、Excel 文档进行解析和入库。
- 同时建立 Chroma Dense Index 与中文分词 BM25 Sparse Index。
- 使用 RRF 融合不同分数尺度的召回结果，再进行可选 Cross-Encoder 精排。
- 保留 filename、page、section、document_id、chunk_id 等来源信息。
- 用标准 IR 指标和可重复的消融实验比较不同检索组件。
- 用请求级 Trace 观察检索、重排和生成的延迟。

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Parser]
    B --> C[Chunking]
    C --> D[Dense Index\nChromaDB]
    C --> E[Sparse Index\nBM25 + jieba]

    Q[User Query] --> R[Query Router]
    R --> W[Contextual Rewrite / MultiQuery]
    W --> D
    W --> E
    D --> F[RRF Fusion]
    E --> F
    F --> P[Parent Mapping]
    P --> X[Cross-Encoder Reranker]
    X --> G[Prompt Construction]
    G --> L[LLM Generation]
    L --> S[Answer + Real Sources]
```

## Retrieval Pipeline

默认请求链路为：

```text
Query
 → Trace ID
 → Metadata Filter / Router
 → Contextual Rewrite
 → MultiQuery
 → Dense Retrieval + BM25 Retrieval
 → RRF by chunk_id
 → Parent Document Mapping
 → Cross-Encoder Reranker
 → Prompt with [Source N]
 → LLM Generation
 → Answer and Sources
```

Dense 和 BM25 的原始分数不会直接相加。RRF 使用：

```text
RRF(d) = Σ 1 / (RRF_K + rank_i(d))
```

每条候选保留 `dense_rank`、`sparse_rank`、`rrf_score`、`document_id`、`chunk_id` 和 provenance。中文 BM25 使用轻量 `jieba` 分词，部署成本低且不需要额外服务。

## Evaluation Framework

评测数据推荐使用真实人工标注的 ID：

```json
{
  "question": "什么是 Data Connector？",
  "ground_truth": "...",
  "relevant_doc_ids": ["stable-document-id"],
  "relevant_chunk_ids": ["parent-or-child-chunk-id"]
}
```

`HitRate@K`、`Recall@K`、`Precision@K`、`MRR`、`NDCG@K` 均基于 Relevant ID 确定性计算，不调用 LLM。`Answer Relevance` 和 `Faithfulness` 属于独立的 Generation Evaluation，可选使用 LLM Judge。

评测 K 默认是 `1 / 3 / 5 / 10`，配置位于 `src/config.py`。数据集模板见 [`docs/eval_dataset.template.json`](docs/eval_dataset.template.json)。不要把 Retriever 返回结果自动当成 Ground Truth。

运行标准评测：

```powershell
python src/evaluate.py --skip-generation
```

报告写入 `evaluation_reports/`，包含 JSON、CSV，并在对应实现启用时生成 Markdown 摘要。该目录属于运行产物，不提交到 Git。

## Ablation Experiment

同一数据集、Embedding Model 和 K 下，通过配置开关比较：

| Pipeline | Components |
| --- | --- |
| P0 | Dense |
| P1 | BM25 |
| P2 | Dense + BM25 + RRF |
| P3 | P2 + MultiQuery |
| P4 | P3 + Parent-Child |
| P5 | P4 + Cross-Encoder Reranker |

```powershell
python src/evaluate.py --skip-generation
```

实验会记录 Retrieval Metrics、平均检索延迟；开启生成评测时还会记录 Faithfulness、Answer Relevance 和响应延迟。代码不会假设 P5 一定最好，应以实际输出判断模块是否有效。

## Trace and Latency

每次请求生成 `trace_id`，当前代码会在 `NativeRAGChain.last_trace` 中保留 Query、改写问题、Router 决策和 Metadata Filter，并在日志中关联该 ID：

```text
rewrite → multi_query → dense → bm25 → rrf → parent_mapping
→ reranker → prompt → generation → total
```

Retriever 还会记录候选 ID、rank、score 和 RRF 结果，UI 会显示 trace_id 和来源。完整的逐阶段 JSON Trace 持久化、统一 start/end/latency schema 仍属于后续工程化工作；当前日志不会记录 API Key。

## Citation and Metadata Filtering

Context 使用真实 Retriever 来源编号：

```text
[Source 1]
filename: audit.pdf
page: 12
content: ...
```

UI 的 Sources 直接来自 Retriever 输出，不解析或相信 LLM 自己生成的引用编号。

显式 metadata filter 示例：

```python
retriever.retrieve_documents(
    "审计报告中的高风险项",
    metadata_filter={"filename": "audit.pdf", "file_type": "pdf"},
)
```

Dense 使用 Chroma `where`，BM25 在候选进入排序前使用相同字段过滤。自动识别只处理高置信文件名；年份目前只记录日志，不虚构不存在的业务 metadata。

## Incremental Document Lifecycle

`store_db/document_registry.json` 记录稳定文件级 `document_id`、原始文件 hash、版本和更新时间。

```text
Create  → 建立 Registry / Chroma / BM25 / DocStore
Update  → hash 变化时保留 document_id，version + 1，只重建该文件
No-op   → hash 未变化时跳过 Embedding 和索引重建
Delete  → 同步删除 Chroma、BM25、DocStore、Registry
Reindex → 从 Chroma 重建 BM25，并运行 integrity check
```

检查或修复：

```python
from ingest import check_integrity, rebuild_indexes

print(check_integrity())
print(check_integrity(repair=True))
print(rebuild_indexes())
```

如果 Chroma 本身损坏，应从原始文档重新入库；BM25 重建要求 Chroma 仍可读。

## Local Setup

### 1. Create environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure

```powershell
Copy-Item .env.example .env
```

默认使用本地 Ollama，不需要 API Key。启动 Ollama 并准备模型：

```powershell
ollama pull deepseek-r1:8b
ollama pull nomic-embed-text
```

如果使用在线 GLM，在 `.env` 中设置：

```text
USE_ONLINE_LLM=true
USE_ONLINE_EMBEDDING=true
GLM_API_KEY=your-real-key
```

不要提交 `.env`。

### 3. Start UI

```powershell
streamlit run src/app.py
```

在 UI 中上传文档即可建立或更新知识库。`docs/` 下的文件是示例资料，可以保留并用于人工验证；`chroma_db/`、`store_db/`、`logs/` 是本地运行产物，不应提交。

## Tests

测试不启动模型、Ollama 或 Chroma：

```powershell
python -m unittest discover -s src -p "test_*.py"
```

当前核心测试覆盖：

- RRF 按 `chunk_id` 合并、去重并保留两路 rank；
- Metadata page/file type 匹配；
- 本地默认配置不要求 API Key。

需要真实检索验证时，再单独启动 Ollama、准备模型和本地知识库；这类测试不应混入快速单元测试。

## Benchmark Results

仓库当前不内置经过完整运行的 Benchmark 数值，因此不在 README 中虚构 Recall、MRR、延迟或“提升百分比”。完成标注数据集和固定实验环境后，将 `evaluation_reports/*.md` 中的真实结果粘贴到这里，并同时注明：

- 数据集版本和标注规则；
- Embedding、Reranker、LLM 版本；
- K、Top-K 和硬件环境；
- 是否包含生成阶段和缓存；
- 每个 Pipeline 的失败样本与延迟。

## Project Review Boundary

可以准确展示的技术点：

- Chroma Dense + 中文 BM25 + RRF Hybrid Retrieval；
- MultiQuery、Parent-Child 和 Cross-Encoder 的可配置消融框架；
- ID-based Retrieval Evaluation：Recall@K、HitRate@K、MRR、NDCG@K；
- provenance 保留、Citation 展示和 Metadata Filtering；
- rule-based Adaptive Query Router；
- 请求级 Trace、Latency Profiling 和增量索引生命周期管理；
- 原生 Python/Ollama 实现，不依赖 LangChain。

暂时不应写成确定结论的内容：

- “Hybrid Retrieval 一定提升召回率”；
- “Reranker 一定提升效果”；
- “MultiQuery 降低延迟”或任何固定百分比；
- “生产级高可用”“分布式索引”“事务性重建”；
- 没有人工标注和实际报告支持的 Benchmark 数字。

## Related Documents

- [`RAG_WORKFLOW.md`](RAG_WORKFLOW.md)：早期流程说明
- [`LOGGING.md`](LOGGING.md)：日志设计说明
- [`docs/eval_dataset.template.json`](docs/eval_dataset.template.json)：ID 标注格式模板
