"""Retriever 核心纯逻辑单元测试。

测试 RRF 是否按 chunk_id 合并并保留 dense/sparse rank，以及 metadata page
和 file_type 的匹配规则。文件顶部注入轻量模块 stub，确保测试不会加载
Cross-Encoder、Embedding、Chroma 或真实本地索引。
"""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# These tests exercise pure ranking/filter logic only. Keep them independent
# from optional runtime packages and model downloads.
sys.modules.setdefault("chromadb", types.ModuleType("chromadb"))
sys.modules.setdefault("ollama", types.ModuleType("ollama"))
jieba_stub = types.ModuleType("jieba")
jieba_stub.lcut = lambda text: list(text)
sys.modules.setdefault("jieba", jieba_stub)
st_stub = types.ModuleType("sentence_transformers")
st_stub.CrossEncoder = object
sys.modules.setdefault("sentence_transformers", st_stub)


class RetrieverLogicTests(unittest.TestCase):
    def test_rrf_merges_by_chunk_id_and_keeps_ranks(self):
        from retriever import AdvancedRetriever

        dense = {
            "chunk-a": {"chunk_id": "chunk-a", "text": "A", "meta": {}, "dense_rank": 1},
            "chunk-b": {"chunk_id": "chunk-b", "text": "B", "meta": {}, "dense_rank": 2},
        }
        sparse = {
            "chunk-a": {"chunk_id": "chunk-a", "text": "A", "meta": {}, "sparse_rank": 1},
            "chunk-c": {"chunk_id": "chunk-c", "text": "C", "meta": {}, "sparse_rank": 2},
        }

        ranked = AdvancedRetriever._rrf_fuse(None, dense, sparse)
        self.assertEqual([item["chunk_id"] for item in ranked], ["chunk-a", "chunk-b", "chunk-c"])
        self.assertEqual(ranked[0]["dense_rank"], 1)
        self.assertEqual(ranked[0]["sparse_rank"], 1)
        self.assertGreater(ranked[0]["rrf_score"], ranked[1]["rrf_score"])

    def test_metadata_page_match_supports_comma_separated_pages(self):
        from retriever import AdvancedRetriever

        self.assertTrue(
            AdvancedRetriever._metadata_matches(
                {"file_type": "pdf", "page": "2,3"},
                {"file_type": "PDF", "page": 3},
            )
        )


if __name__ == "__main__":
    unittest.main()
