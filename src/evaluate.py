"""检索评测、生成评测和 RAG 消融实验入口。

本模块将 Retrieval Evaluation 与 Generation Evaluation 分开：
``HitRate@K``、``Recall@K``、``Precision@K``、``MRR`` 和 ``NDCG@K``
只根据人工标注的 document/chunk ID 确定性计算；Answer Relevance 与
Faithfulness 属于可选的 LLM-as-a-Judge 生成层评测。

模块还根据 ``config.ABLATION_PIPELINES`` 运行 Dense、BM25、Hybrid、
MultiQuery、Parent-Child 和 Reranker 组合，输出 JSON、CSV 和 Markdown
报告。它不会把 Retriever 返回结果自动当作 Ground Truth。
"""
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime

import ollama

from config import *
from logger import logger
from query_router import QueryRouter
from retriever import AdvancedRetriever


EVAL_RELEVANCE_PROMPT = """请只输出 0 或 1。判断回答是否直接且正确回答问题。
问题：{question}
回答：{answer}
评分："""
EVAL_FAITHFULNESS_PROMPT = """请只输出 0 或 1。判断回答中的信息是否都能被给定上下文支持，没有幻觉。
上下文：{context}
回答：{answer}
评分："""


def llm_judge(prompt):
    response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0.0})
    match = re.search(r"\b([01])\b", response["message"]["content"].strip())
    return int(match.group(1)) if match else 0


def generate_answer(question, context):
    prompt = f"请使用上下文回答问题；如果上下文没有答案，请说不知道。\n上下文：\n{context}\n问题：{question}"
    response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0.0})
    return re.sub(r"<think>.*?</think>", "", response["message"]["content"], flags=re.DOTALL).strip()


def _labels(example):
    return set(example.get("relevant_doc_ids") or []), set(example.get("relevant_chunk_ids") or [])


def _is_relevant(candidate, doc_ids, chunk_ids):
    return candidate.get("doc_id") in doc_ids or candidate.get("chunk_id") in chunk_ids


def metric_at_k(ranked_candidates, example, k):
    """Compute deterministic IR metrics from manually labeled IDs only."""
    """计算单个 Query 的二值 relevance 指标；按标签粒度去重。"""
    doc_ids, chunk_ids = _labels(example)
    relevant_count = len(doc_ids) if doc_ids else len(chunk_ids)
    if not relevant_count:
        return None
    identity_field = "doc_id" if doc_ids else "chunk_id"
    unique_candidates, seen = [], set()
    for candidate in ranked_candidates:
        identity = candidate.get(identity_field)
        if identity in seen:
            continue
        seen.add(identity)
        unique_candidates.append(candidate)
    top = unique_candidates[:k]
    relevance = [_is_relevant(item, doc_ids, chunk_ids) for item in top]
    hits = sum(relevance)
    first_rank = next((index + 1 for index, value in enumerate(relevance) if value), None)
    dcg = sum(1.0 / math.log2(index + 2) for index, value in enumerate(relevance) if value)
    ideal_hits = min(relevant_count, k)
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    return {
        f"HitRate@{k}": 1.0 if hits else 0.0,
        f"Recall@{k}": hits / relevant_count,
        f"Precision@{k}": hits / k,
        "MRR": 1.0 / first_rank if first_rank else 0.0,
        f"NDCG@{k}": dcg / idcg if idcg else 0.0,
    }


def _average_metric_rows(rows):
    if not rows:
        return {}
    names = rows[0].keys()
    return {name: sum(row[name] for row in rows) / len(rows) for name in names}


def evaluate_pipeline(retriever, dataset, pipeline_options, run_generation=False, adaptive_router=False):
    """Run one configured pipeline and aggregate quality and latency results."""
    """一次检索同时产出指标、检索延迟及可选生成延迟，避免重复测量。"""
    metric_rows = []
    query_rows = []
    retrieval_latencies, response_latencies = [], []
    relevance_scores, faithfulness_scores = [], []
    router = QueryRouter(enabled=True) if adaptive_router else None

    for example in dataset:
        response_start = time.perf_counter()
        route = router.route(example["question"]) if router else None
        active_options = route.pipeline_options if route else pipeline_options
        active_filter = route.metadata_filter if route else None
        candidates = retriever.retrieve_ranked_candidates(
            example["question"], **active_options, top_k=max(EVAL_K_VALUES),
            metadata_filter=active_filter
        )
        retrieval_latency_ms = (time.perf_counter() - response_start) * 1000
        retrieval_latencies.append(retrieval_latency_ms)

        query_row = {"question": example["question"], "retrieval_latency_ms": retrieval_latency_ms}
        if route:
            query_row["route"] = route.route
        doc_ids, chunk_ids = _labels(example)
        if doc_ids or chunk_ids:
            query_metrics = {}
            for k in EVAL_K_VALUES:
                query_metrics.update(metric_at_k(candidates, example, k))
            metric_rows.append(query_metrics)
            query_row.update(query_metrics)
        else:
            query_row["annotation_status"] = "missing_relevant_ids"

        if run_generation:
            context = "\n\n".join(item["text"] for item in candidates)
            answer = generate_answer(example["question"], context)
            response_latency_ms = (time.perf_counter() - response_start) * 1000
            response_latencies.append(response_latency_ms)
            relevance_scores.append(llm_judge(EVAL_RELEVANCE_PROMPT.format(question=example["question"], answer=answer)))
            faithfulness_scores.append(llm_judge(EVAL_FAITHFULNESS_PROMPT.format(context=context, answer=answer)))
            query_row["total_response_latency_ms"] = response_latency_ms
        query_rows.append(query_row)

    retrieval = {
        "annotated_queries": len(metric_rows),
        "total_queries": len(dataset),
        "metrics": _average_metric_rows(metric_rows),
        "avg_retrieval_latency_ms": sum(retrieval_latencies) / len(retrieval_latencies) if retrieval_latencies else None,
        "per_query": query_rows,
    }
    generation = {
        "Answer Relevance": sum(relevance_scores) / len(relevance_scores) if relevance_scores else None,
        "Faithfulness": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else None,
        "avg_total_response_latency_ms": sum(response_latencies) / len(response_latencies) if response_latencies else None,
    }
    return {"retrieval": retrieval, "generation": generation}


def _flat_result_row(pipeline, result):
    row = {"Pipeline": pipeline}
    retrieval = result["retrieval"]
    row.update(retrieval["metrics"])
    row.update({
        "annotated_queries": retrieval["annotated_queries"],
        "total_queries": retrieval["total_queries"],
        "avg_retrieval_latency_ms": retrieval["avg_retrieval_latency_ms"],
    })
    row.update(result["generation"])
    return row


def save_reports(report):
    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(EVAL_OUTPUT_DIR, f"ablation_{stamp}.json")
    csv_path = os.path.join(EVAL_OUTPUT_DIR, f"ablation_{stamp}.csv")
    md_path = os.path.join(EVAL_OUTPUT_DIR, f"ablation_{stamp}.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    rows = [_flat_result_row(name, result) for name, result in report["pipelines"].items()]
    fields = sorted({field for row in rows for field in row})
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    display_fields = ["Pipeline", "HitRate@5", "Recall@5", "MRR", "NDCG@5", "avg_retrieval_latency_ms", "Answer Relevance", "Faithfulness", "avg_total_response_latency_ms"]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# RAG Retrieval Ablation Report\n\n")
        f.write("| " + " | ".join(display_fields) + " |\n")
        f.write("| " + " | ".join(["---"] * len(display_fields)) + " |\n")
        for row in rows:
            values = ["" if row.get(field) is None else f"{row[field]:.4f}" if isinstance(row[field], float) else str(row[field]) for field in display_fields]
            f.write("| " + " | ".join(values) + " |\n")
    return json_path, csv_path, md_path


def run_ablation(dataset_path=EVAL_DATASET_PATH, run_generation=EVAL_RUN_GENERATION):
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    retriever = AdvancedRetriever()
    report = {
        "dataset": dataset_path,
        "k_values": EVAL_K_VALUES,
        "embedding_model": EMBEDDING_MODEL if not USE_ONLINE_EMBEDDING else GLM_EMBEDDING_MODEL,
        "run_generation": run_generation,
        "pipelines": {},
    }
    for pipeline, options in ABLATION_PIPELINES.items():
        logger.info(f"开始 Ablation Pipeline: {pipeline}")
        result = evaluate_pipeline(retriever, dataset, options, run_generation=run_generation)
        report["pipelines"][pipeline] = result
        row = _flat_result_row(pipeline, result)
        logger.info(
            f"{pipeline} | Recall@5={row.get('Recall@5')} | HitRate@5={row.get('HitRate@5')} | "
            f"MRR={row.get('MRR')} | NDCG@5={row.get('NDCG@5')} | "
            f"retrieval_ms={row.get('avg_retrieval_latency_ms')}"
        )
    paths = save_reports(report)
    logger.info(f"Ablation 报告已保存: JSON={paths[0]}, CSV={paths[1]}, Markdown={paths[2]}")
    return report


def run_router_comparison(dataset_path=EVAL_DATASET_PATH, run_generation=False):
    """在同一数据集和 K 下比较固定完整链路与 Adaptive Router。"""
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    retriever = AdvancedRetriever()
    report = {
        "dataset": dataset_path,
        "k_values": EVAL_K_VALUES,
        "comparison": "Fixed Pipeline vs Adaptive Pipeline",
        "pipelines": {},
    }
    fixed = evaluate_pipeline(retriever, dataset, FIXED_RETRIEVAL_PIPELINE, run_generation=run_generation)
    adaptive = evaluate_pipeline(retriever, dataset, FIXED_RETRIEVAL_PIPELINE, run_generation=run_generation, adaptive_router=True)
    report["pipelines"]["Fixed Pipeline"] = fixed
    report["pipelines"]["Adaptive Pipeline"] = adaptive
    for name, result in report["pipelines"].items():
        row = _flat_result_row(name, result)
        logger.info(
            f"{name} | Recall@5={row.get('Recall@5')} | HitRate@5={row.get('HitRate@5')} | "
            f"MRR={row.get('MRR')} | NDCG@5={row.get('NDCG@5')} | retrieval_ms={row.get('avg_retrieval_latency_ms')}"
        )
    paths = save_reports(report)
    logger.info(f"Router comparison 报告已保存: JSON={paths[0]}, CSV={paths[1]}, Markdown={paths[2]}")
    return report


# 兼容此前的评测入口；实际执行统一走 P0-P5 Ablation Framework。
def run_evaluation(dataset_path=EVAL_DATASET_PATH, run_generation=EVAL_RUN_GENERATION):
    return run_ablation(dataset_path=dataset_path, run_generation=run_generation)


if __name__ == "__main__":
    if "--router-comparison" in sys.argv:
        run_router_comparison(run_generation="--skip-generation" not in sys.argv)
    else:
        run_ablation(run_generation="--skip-generation" not in sys.argv)
