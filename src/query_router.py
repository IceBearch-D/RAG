"""轻量、可解释的自适应检索路由器。

``QueryRouter`` 只使用规则和正则，不为分类额外调用 LLM。它根据文件名、
显式 metadata filter、关键词/编号、问题长度和分析型词语，将 Query 分为
``METADATA``、``COMPLEX``、``EXACT_KEYWORD`` 或 ``SEMANTIC``，并返回一组
检索组件开关。返回结果还带有判断原因、metadata filter 和 trace_id，便于
评测 Router 的误判、延迟和召回影响。
"""
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

from logger import logger


@dataclass
class QueryRoute:
    route: str
    reason: str
    pipeline_options: Dict[str, bool]
    metadata_filter: Dict[str, object] = field(default_factory=dict)
    trace_id: Optional[str] = None


class QueryRouter:
    """Rule-based router; no additional LLM call is made."""

    _filename_pattern = re.compile(
        r"(?<![\w\u4e00-\u9fff])([\w\u4e00-\u9fff.-]+\.(?:pdf|docx?|xlsx?|txt|md))(?![\w])",
        flags=re.IGNORECASE,
    )
    _exact_pattern = re.compile(r"(?:[A-Za-z]{2,}[-_]?\d+|\d{3,}|[A-Za-z0-9_-]{6,})")
    _complex_terms = ("为什么", "如何", "怎样", "步骤", "比较", "区别", "分别", "以及", "同时", "分析", "原因")
    _metadata_terms = ("只检索", "仅检索", "指定文件", "文件中", "哪份文件", "第几页", "章节", "页码")

    def __init__(self, enabled=True):
        self.enabled = enabled

    @staticmethod
    def _full_pipeline():
        return {"use_dense": True, "use_sparse": True, "use_multi_query": True,
                "use_parent_child": True, "use_reranker": True}

    @staticmethod
    def _extract_filename_filter(question):
        match = QueryRouter._filename_pattern.search(question or "")
        if not match:
            return {}
        filename = match.group(1)
        return {"filename": filename, "file_type": filename.rsplit(".", 1)[-1].lower()}

    def route(self, question, metadata_filter=None, trace_id=None):
        """Return an explainable route and Retriever component switches."""
        explicit_filter = dict(metadata_filter or {})
        filename_filter = self._extract_filename_filter(question)
        resolved_filter = {**filename_filter, **explicit_filter}

        if not self.enabled:
            result = QueryRoute("FIXED", "router_disabled", self._full_pipeline(), resolved_filter, trace_id)
        elif explicit_filter or filename_filter or any(term in question for term in self._metadata_terms):
            result = QueryRoute(
                "METADATA", "explicit filter, filename, or metadata-oriented wording",
                {"use_dense": True, "use_sparse": True, "use_multi_query": False,
                 "use_parent_child": True, "use_reranker": True},
                 resolved_filter, trace_id
            )
        elif len(question or "") >= 35 or sum(term in question for term in self._complex_terms) >= 2:
            result = QueryRoute(
                "COMPLEX", "long query or multiple analytical/question operators",
                self._full_pipeline(), resolved_filter, trace_id
            )
        elif self._exact_pattern.search(question or "") or len((question or "").split()) <= 3:
            result = QueryRoute(
                "EXACT_KEYWORD", "identifier, error code, number, or short keyword query",
                {"use_dense": False, "use_sparse": True, "use_multi_query": False,
                 "use_parent_child": False, "use_reranker": False},
                 resolved_filter, trace_id
            )
        else:
            result = QueryRoute(
                "SEMANTIC", "default conceptual question",
                {"use_dense": True, "use_sparse": False, "use_multi_query": False,
                 "use_parent_child": True, "use_reranker": True},
                 resolved_filter, trace_id
            )

        logger.info(
            f"trace_id={trace_id or '-'} router route={result.route} reason={result.reason} "
            f"metadata_filter={result.metadata_filter} options={result.pipeline_options}"
        )
        return result
