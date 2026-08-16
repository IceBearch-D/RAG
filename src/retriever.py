"""带 provenance 的 Dense、BM25、RRF 和 Reranker 检索器。

``AdvancedRetriever`` 从 Chroma 查询 Dense candidates，从本地 JSON BM25
索引查询 Sparse candidates，再按 ``chunk_id`` 去重并使用 Reciprocal Rank
Fusion 合并。候选随后可以映射到 DocStore 中的 parent 文档，并交给
Cross-Encoder 精排。

对外主要接口是 ``retrieve_ranked_candidates`` 和兼容接口
``retrieve_documents``。返回对象是 ``RetrievedDocument``，同时保留内容、
document_id、chunk_id、parent_id、filename、page、rank、RRF score 和
rerank score，供评测、Citation、Trace 和消融实验复用。

本模块的构造函数会连接 Chroma 并加载 Cross-Encoder，因此测试纯排序逻辑
时应 mock 外部依赖，避免下载模型或访问本地数据库。
"""
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import chromadb
import jieba
import ollama
from sentence_transformers import CrossEncoder

from config import *
from logger import logger


def tokenize_for_bm25(text):
    """Use the same jieba tokenization rule for query and indexed text."""
    return [t.strip().lower() for t in jieba.lcut(text) if t.strip()]


@dataclass
class RetrievedDocument:
    """Retriever 到生成层之间传递的最小 provenance 数据结构。"""
    content: str
    document_id: str
    chunk_id: str
    filename: str = ""
    page: str = ""
    section: str = ""
    parent_id: str = ""
    retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: Optional[float] = None

    @property
    def text(self):
        return self.content

    @property
    def doc_id(self):
        return self.document_id

    def __getitem__(self, key):
        aliases = {"text": "content", "doc_id": "document_id"}
        return getattr(self, aliases.get(key, key))

    def get(self, key, default=None):
        try:
            return self[key]
        except AttributeError:
            return default


class AdvancedRetriever:
    def __init__(self):
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        self.collection = self.chroma_client.get_or_create_collection(name=COLLECTION_NAME)
        self.docstore_path = os.path.join(STORE_DIR, "docstore.json")
        self.docstore = self._load_json(self.docstore_path, {})
        self.cross_encoder = CrossEncoder(RERANKER_MODEL, max_length=512)

    @staticmethod
    def _load_json(path, default):
        if not os.path.exists(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return default

    def _generate_multi_queries(self, question):
        prompt = ("根据用户问题生成 3 个不同表达的查询，每个查询单独一行，"
                  "不要输出解释。\n原始问题: " + question)
        content = ""
        fallback = False
        if USE_ONLINE_LLM:
            try:
                from zai import ZhipuAiClient
                client = ZhipuAiClient(api_key=GLM_API_KEY)
                response = client.chat.completions.create(model=GLM_LLM_MODEL, messages=[{"role": "user", "content": prompt}])
                content = response.choices[0].message.content
            except Exception as e:
                logger.warning(f"在线 LLM 调用失败，切换本地 Ollama: {e}")
                fallback = True
        if not USE_ONLINE_LLM or fallback:
            content = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])["message"]["content"]
        return list(dict.fromkeys([q.strip() for q in content.splitlines() if q.strip()] + [question]))

    def _embed_queries(self, queries):
        if USE_ONLINE_EMBEDDING:
            try:
                from zai import ZhipuAiClient
                response = ZhipuAiClient(api_key=GLM_API_KEY).embeddings.create(model=GLM_EMBEDDING_MODEL, input=queries)
                return [item.embedding for item in response.data]
            except Exception as e:
                logger.warning(f"在线 Embedding 调用失败，切换本地 Ollama: {e}")
        return [ollama.embeddings(model=EMBEDDING_MODEL, prompt=q)["embedding"] for q in queries]

    def _resolve_metadata_filter(self, question, metadata_filter=None):
        """合并显式 filter 和高置信自动 filter；不推断未建模的业务字段。"""
        explicit = metadata_filter or {}
        if not isinstance(explicit, dict):
            raise TypeError("metadata_filter must be a dict")
        resolved = {}
        for key, value in explicit.items():
            if key not in METADATA_FILTER_FIELDS:
                logger.warning(f"忽略不支持的 metadata filter 字段: {key}")
                continue
            if key in {"page", "document_id"}:
                value = str(value)
            if key == "file_type":
                value = str(value).lower().lstrip(".")
            resolved[key] = value

        detected_years = re.findall(r"(?<!\d)(20\d{2})(?!\d)", question or "")
        detected_filename = re.search(
            r"(?<![\w\u4e00-\u9fff])([\w\u4e00-\u9fff.-]+\.(?:pdf|docx?|xlsx?|txt|md))(?![\w])",
            question or "", flags=re.IGNORECASE
        )
        if AUTO_METADATA_FILTER_ENABLED:
            if detected_filename and "filename" not in resolved:
                filename = detected_filename.group(1)
                resolved["filename"] = filename
                resolved.setdefault("file_type", filename.rsplit(".", 1)[-1].lower())
            if detected_years:
                logger.info(f"自动识别到年份 {detected_years}，但当前 metadata 没有可靠 document_year 字段，未生成年份过滤条件")
        logger.info(f"Metadata filter resolved: {resolved or '{}'}")
        return resolved

    @staticmethod
    def _metadata_matches(item, metadata_filter):
        for key, expected in metadata_filter.items():
            actual = item.get(key)
            if key == "document_id":
                actual = item.get("document_id", item.get("doc_id"))
            if isinstance(expected, (list, tuple, set)):
                expected_values = {str(value) for value in expected}
                actual_values = {part.strip() for part in str(actual or "").split(",")}
                if not actual_values.intersection(expected_values):
                    return False
            elif key == "page":
                if str(expected) not in {part.strip() for part in str(actual or "").split(",")}:
                    return False
            elif str(actual or "").lower() != str(expected).lower():
                return False
        return True

    @staticmethod
    def _chroma_where(metadata_filter):
        clauses = []
        for key, value in metadata_filter.items():
            chroma_key = key
            if isinstance(value, (list, tuple, set)):
                condition = {"$in": [str(item) for item in value]}
            else:
                condition = str(value) if key in {"page", "document_id"} else value
            clauses.append({chroma_key: condition})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def _dense_retrieve(self, queries, metadata_filter=None):
        """Query Chroma and keep the best Dense rank for each chunk ID."""
        results_by_id = {}
        for query, embedding in zip(queries, self._embed_queries(queries)):
            query_kwargs = {"query_embeddings": [embedding], "n_results": DENSE_TOP_K,
                            "include": ["documents", "metadatas", "distances"]}
            where = self._chroma_where(metadata_filter or {})
            if where:
                query_kwargs["where"] = where
            result = self.collection.query(**query_kwargs)
            ids, docs = (result.get("ids") or [[]])[0], (result.get("documents") or [[]])[0]
            metas = (result.get("metadatas") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            logger.info(f"Dense 召回 [{query}] 共 {len(ids)} 条")
            for rank, (chunk_id, doc, meta) in enumerate(zip(ids, docs, metas), 1):
                if chunk_id not in results_by_id or rank < results_by_id[chunk_id]["dense_rank"]:
                    results_by_id[chunk_id] = {"chunk_id": chunk_id, "text": doc, "meta": meta or {},
                                               "dense_rank": rank, "dense_distance": distances[rank - 1] if rank <= len(distances) else None}
                logger.debug(f"Dense 结果 chunk={chunk_id} rank={rank}")
        return results_by_id

    def _bm25_retrieve(self, queries, metadata_filter=None):
        """Filter the sparse index before scoring and return BM25 ranks."""
        raw_index = self._load_json(BM25_INDEX_PATH, {"documents": {}}).get("documents", {})
        index = {chunk_id: item for chunk_id, item in raw_index.items()
                 if self._metadata_matches(item, metadata_filter or {})}
        if not index:
            logger.warning("BM25 索引为空，请先重新入库文档")
            return {}
        n = len(index)
        avg_len = sum(len(x.get("tokens", [])) for x in index.values()) / max(n, 1)
        df = Counter(t for x in index.values() for t in set(x.get("tokens", [])))
        best = {}
        for query in queries:
            scored = []
            for chunk_id, item in index.items():
                tokens, counts = item.get("tokens", []), Counter(item.get("tokens", []))
                score = 0.0
                for token in tokenize_for_bm25(query):
                    if counts[token] == 0:
                        continue
                    idf = math.log(1 + (n - df[token] + 0.5) / (df[token] + 0.5))
                    norm = 1 - 0.75 + 0.75 * len(tokens) / max(avg_len, 1)
                    score += idf * counts[token] * 2.0 / (counts[token] + 1.2 * norm)
                if score > 0:
                    scored.append((score, chunk_id, item))
            scored.sort(key=lambda x: (-x[0], x[1]))
            logger.info(f"BM25 召回 [{query}] 共 {min(len(scored), BM25_TOP_K)} 条")
            for rank, (score, chunk_id, item) in enumerate(scored[:BM25_TOP_K], 1):
                if chunk_id not in best or rank < best[chunk_id]["sparse_rank"]:
                    best[chunk_id] = {"chunk_id": chunk_id, "text": item["text"],
                                      "meta": {"doc_id": item.get("doc_id", item.get("document_id", "")), "document_id": item.get("document_id", item.get("doc_id", "")), "parent_id": item.get("parent_id", item.get("doc_id", item.get("document_id", ""))),
                                               "filename": item.get("filename", ""), "page": item.get("page", ""),
                                               "section": item.get("section", "")},
                                      "sparse_rank": rank, "bm25_score": score}
                logger.debug(f"BM25 结果 chunk={chunk_id} rank={rank} score={score:.6f}")
        return best

    def _rrf_fuse(self, dense, sparse):
        """Merge by chunk_id; RRF combines ranks, not incompatible raw scores."""
        fused = {}
        for source in (dense, sparse):
            for chunk_id, item in source.items():
                candidate = fused.setdefault(chunk_id, {"chunk_id": chunk_id, "text": item["text"], "meta": item["meta"]})
                candidate.update({k: v for k, v in item.items() if k not in ("chunk_id", "text", "meta")})
        for item in fused.values():
            item["rrf_score"] = (1 / (RRF_K + item["dense_rank"]) if "dense_rank" in item else 0) + (1 / (RRF_K + item["sparse_rank"]) if "sparse_rank" in item else 0)
        ranked = sorted(fused.values(), key=lambda x: (-x["rrf_score"], x["chunk_id"]))[:RRF_CANDIDATE_COUNT]
        logger.info(f"RRF 排序结果: {len(ranked)} 条候选")
        for x in ranked:
            logger.info(f"RRF chunk={x['chunk_id']} dense_rank={x.get('dense_rank', '-')} sparse_rank={x.get('sparse_rank', '-')} score={x['rrf_score']:.6f}")
        return ranked

    def _parent_child_retrieve(self, queries):
        dense = self._dense_retrieve(queries)
        sparse = self._bm25_retrieve(queries) if BM25_ENABLED else {}
        fused = self._rrf_fuse(dense, sparse) if BM25_ENABLED else sorted(dense.values(), key=lambda x: x["dense_rank"])[:RRF_CANDIDATE_COUNT]
        self.docstore = self._load_json(self.docstore_path, {})
        parents = {}
        for item in fused:
            parent_id = item["meta"].get("doc_id")
            if parent_id in self.docstore and parent_id not in parents:
                parents[parent_id] = {"id": parent_id, "text": self.docstore[parent_id], "chunk_id": item["chunk_id"], "rrf_score": item.get("rrf_score", 0)}
        return list(parents.values())

    def _rerank(self, question, candidates):
        if not candidates:
            return []
        scores = self.cross_encoder.predict([[question, x["text"]] for x in candidates])
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        for score, item in ranked[:RERANK_TOP_K]:
            logger.info(f"Reranker 最终结果 parent={item['id']} score={float(score):.6f} chunk={item['chunk_id']}")
        return [item["text"] for score, item in ranked[:RERANK_TOP_K]]

    def retrieve_ranked_candidates(self, question, use_dense=True, use_sparse=True,
                                   use_multi_query=True, use_parent_child=True,
                                   use_reranker=False, top_k=None, metadata_filter=None):
        """返回带稳定 ID 的候选结果，供 Retrieval Evaluation 和消融实验使用。"""
        # Apply filters during both recall paths; post-filtering would distort Top-K.
        metadata_filter = self._resolve_metadata_filter(question, metadata_filter) if METADATA_FILTER_ENABLED else {}
        queries = self._generate_multi_queries(question) if use_multi_query else [question]
        dense = self._dense_retrieve(queries, metadata_filter) if use_dense else {}
        sparse = self._bm25_retrieve(queries, metadata_filter) if use_sparse else {}

        # A single active path is useful for Dense/BM25 ablation baselines.
        if dense and sparse:
            ranked = self._rrf_fuse(dense, sparse)
        else:
            single_route = dense or sparse
            ranked = sorted(single_route.values(), key=lambda x: (
                x.get("dense_rank", x.get("sparse_rank", 10 ** 9)), x["chunk_id"]
            ))[:(top_k or RRF_CANDIDATE_COUNT)]

        self.docstore = self._load_json(self.docstore_path, {})
        candidates = []
        seen_parent_ids = set()
        for item in ranked:
            meta = item.get("meta", {})
            parent_id = meta.get("parent_id", meta.get("doc_id"))
            if use_parent_child:
                if parent_id not in self.docstore or parent_id in seen_parent_ids:
                    continue
                seen_parent_ids.add(parent_id)
                text = self.docstore[parent_id]
            else:
                text = item["text"]
            rrf_score = item.get("rrf_score")
            retrieval_score = rrf_score if rrf_score is not None else item.get("bm25_score")
            candidates.append(RetrievedDocument(
                content=text,
                document_id=meta.get("document_id", parent_id or ""),
                chunk_id=item["chunk_id"],
                filename=meta.get("filename", ""),
                page=str(meta.get("page", "") or ""),
                section=meta.get("section", "") or "",
                parent_id=parent_id or "",
                retrieval_score=retrieval_score,
                dense_rank=item.get("dense_rank"),
                sparse_rank=item.get("sparse_rank"),
                rrf_score=rrf_score,
            ))

        if use_reranker and candidates:
            scores = self.cross_encoder.predict([[question, x.content] for x in candidates])
            for candidate, score in zip(candidates, scores):
                candidate.rerank_score = float(score)
            candidates.sort(key=lambda x: x.rerank_score, reverse=True)

        return candidates[:(top_k or RRF_CANDIDATE_COUNT)]

    def retrieve_documents(self, question, top_k=None, metadata_filter=None):
        """生产链路使用的结构化检索入口，保留完整 provenance。"""
        candidates = self.retrieve_ranked_candidates(
            question,
            use_dense=True,
            use_sparse=BM25_ENABLED,
            use_multi_query=True,
            use_parent_child=True,
            use_reranker=True,
            top_k=top_k or RRF_CANDIDATE_COUNT,
            metadata_filter=metadata_filter,
        )
        return candidates[:RERANK_TOP_K]

    def retrieve_context(self, question, metadata_filter=None):
        """兼容旧入口，但不再返回纯字符串；返回结构化 RetrievedDocument 列表。"""
        return self.retrieve_documents(question, metadata_filter=metadata_filter)
