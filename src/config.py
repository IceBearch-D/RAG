"""项目集中配置和环境变量入口。

本文件定义模型、Ollama/在线服务、Chroma、DocStore、BM25、RRF、评测、
Router 和日志配置。默认关闭在线服务并使用本地 Ollama，因此本地开发不
需要 API Key；如果存在 ``.env``，会先由 ``python-dotenv`` 加载，再由
环境变量覆盖默认值。

配置模块只保存参数，不创建数据库、模型或网络连接。新增配置时应同步
更新 ``.env.example`` 和 README，避免代码、文档与部署方式不一致。
"""
import os

try:
    from dotenv import load_dotenv
except ImportError:  # 允许仅运行纯配置/逻辑测试
    def load_dotenv(*args, **kwargs):
        return False


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def _env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


USE_ONLINE_LLM = _env_bool("USE_ONLINE_LLM", False)
USE_ONLINE_EMBEDDING = _env_bool("USE_ONLINE_EMBEDDING", False)
GLM_API_KEY = os.getenv("GLM_API_KEY", "")
GLM_LLM_MODEL = os.getenv("GLM_LLM_MODEL", "glm-4.7-flash")
GLM_EMBEDDING_MODEL = os.getenv("GLM_EMBEDDING_MODEL", "embedding-3")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-r1:8b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
STORE_DIR = os.path.join(BASE_DIR, "store_db")
COLLECTION_NAME = "advanced_rag_collection"

PARENT_CHUNK_SIZE = 1000
PARENT_CHUNK_OVERLAP = 100
CHILD_CHUNK_SIZE = 200
CHILD_CHUNK_OVERLAP = 50

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
TOP_K_RETRIEVAL = 10
TOP_K_RERANK = 3
BM25_ENABLED = _env_bool("BM25_ENABLED", True)
DENSE_TOP_K = 10
BM25_TOP_K = 10
RRF_K = 60
RRF_CANDIDATE_COUNT = 20
RERANK_TOP_K = TOP_K_RERANK
BM25_INDEX_PATH = os.path.join(STORE_DIR, "bm25_index.json")
DOCUMENT_REGISTRY_PATH = os.path.join(STORE_DIR, "document_registry.json")

EVAL_K_VALUES = [1, 3, 5, 10]
EVAL_OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation_reports")
EVAL_DATASET_PATH = os.path.join(BASE_DIR, "docs", "eval_dataset.json")
EVAL_RUN_GENERATION = True
ABLATION_PIPELINES = {
    "P0 Dense": {"use_dense": True, "use_sparse": False, "use_multi_query": False, "use_parent_child": False, "use_reranker": False},
    "P1 BM25": {"use_dense": False, "use_sparse": True, "use_multi_query": False, "use_parent_child": False, "use_reranker": False},
    "P2 Dense + BM25 + RRF": {"use_dense": True, "use_sparse": True, "use_multi_query": False, "use_parent_child": False, "use_reranker": False},
    "P3 P2 + MultiQuery": {"use_dense": True, "use_sparse": True, "use_multi_query": True, "use_parent_child": False, "use_reranker": False},
    "P4 P3 + ParentChild": {"use_dense": True, "use_sparse": True, "use_multi_query": True, "use_parent_child": True, "use_reranker": False},
    "P5 P4 + CrossEncoder": {"use_dense": True, "use_sparse": True, "use_multi_query": True, "use_parent_child": True, "use_reranker": True},
}

METADATA_FILTER_ENABLED = True
AUTO_METADATA_FILTER_ENABLED = True
METADATA_FILTER_FIELDS = {"filename", "file_type", "document_id", "page", "section", "upload_time"}
ADAPTIVE_ROUTER_ENABLED = _env_bool("ADAPTIVE_ROUTER_ENABLED", True)
FIXED_RETRIEVAL_PIPELINE = {
    "use_dense": True,
    "use_sparse": True,
    "use_multi_query": True,
    "use_parent_child": True,
    "use_reranker": True,
}

LOG = True
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
