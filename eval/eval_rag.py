"""Avaliação REAL (EVAL) do componente RAG: roteamento, extração de filtros, estatísticas e busca FAISS.

Não utiliza mocks: aciona o CSV real (data/prf_es_clean.csv), o modelo SentenceTransformer
(tardellirs/brazembed-pt-br-retrieval) e o índice FAISS real (data/rag_cache/).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from backend import rag
from eval.metrics import (
    expected_keywords_recall,
    expected_numbers_recall,
    filter_compliance,
    filter_exact_match,
    hit_rate_at_k,
    normalize_text,
    precision_at_k,
    reciprocal_rank,
)

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


def retrieve_with_route(question: str, top_k: int = rag.TOP_K) -> dict[str, Any]:
    """Executa exatamente a lógica de roteamento e recuperação de backend/rag.py sem acionar o LLM."""
    t0 = time.perf_counter()
    filters = rag.parse_filters(question)
    q = rag._norm(question)
    is_count = bool(rag.COUNT_RE.search(q)) and (bool(rag.DOMAIN_RE.search(q)) or any(filters.values()))
    is_ranking = bool(rag.RANKING_RE.search(q))

    route = "semantic"
    chunks: list[dict[str, Any]] = []
    if is_count:
        stats = rag._stats_context(question, filters)
        if stats:
            chunks = [stats]
            route = "count"
    elif is_ranking:
        ranking = rag._ranking_context(question, filters)
        if ranking:
            chunks = [ranking]
            route = "ranking"

    if not chunks:
        chunks = rag.search_chunks(question, top_k=top_k)
        route = "semantic"

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "route": route,
        "filters": filters,
        "chunks": chunks,
        "context": "\n\n".join(c["texto"] for c in chunks),
        "sources": list(dict.fromkeys(c["fonte"] for c in chunks)),
        "latency_ms": latency_ms,
    }


def _chunk_is_relevant(chunk: dict[str, Any], case: dict[str, Any]) -> bool:
    """Determina relevância objetiva de um chunk FAISS contra filtros e termos de referência."""
    expected_filters = case.get("expected_filters", {})
    for key, vals in expected_filters.items():
        if vals and chunk.get(key) not in vals:
            return False

    terms = case.get("relevance_terms", [])
    if not terms:
        return True
    text_norm = normalize_text(chunk.get("texto", ""))
    return all(normalize_text(term) in text_norm for term in terms)


def run_rag_eval(dataset_path: Path = DATASET_PATH, top_k: int = rag.TOP_K) -> dict[str, Any]:
    """Executa a avaliação completa do pipeline de recuperação RAG real."""
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = data["cases"]

    # Pré-carrega o pipeline real (para separar tempo de cold start da latência por query)
    t_load = time.perf_counter()
    pipeline = rag._get_pipeline()
    load_time_s = round(time.perf_counter() - t_load, 2)

    per_case: list[dict[str, Any]] = []
    routing_hits: list[float] = []
    filter_matches: list[float] = []
    context_num_recalls: list[float] = []
    context_kw_recalls: list[float] = []
    semantic_p_at_k: list[float] = []
    semantic_hit_at_k: list[float] = []
    semantic_mrr: list[float] = []
    semantic_filter_comp: list[float] = []
    out_of_scope_empty_rates: list[float] = []
    latencies: list[float] = []

    for case in cases:
        res = retrieve_with_route(case["question"], top_k=top_k)
        latencies.append(res["latency_ms"])

        route_ok = float(res["route"] == case["expected_route"])
        routing_hits.append(route_ok)

        f_match = filter_exact_match(res["filters"], case["expected_filters"])
        filter_matches.append(f_match)

        entry: dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_route": case["expected_route"],
            "actual_route": res["route"],
            "route_correct": bool(route_ok),
            "expected_filters": case["expected_filters"],
            "actual_filters": res["filters"],
            "filter_exact_match": bool(f_match),
            "num_chunks": len(res["chunks"]),
            "latency_ms": res["latency_ms"],
        }

        if case["category"] in ("count", "ranking"):
            num_rec = expected_numbers_recall(res["context"], case.get("expected_numbers", []))
            kw_rec = expected_keywords_recall(res["context"], case.get("expected_keywords", []))
            entry["context_number_recall"] = num_rec
            entry["context_keyword_recall"] = kw_rec
            if num_rec is not None:
                context_num_recalls.append(num_rec)
            if kw_rec is not None:
                context_kw_recalls.append(kw_rec)

        elif case["category"] == "semantic":
            relevances = [_chunk_is_relevant(ch, case) for ch in res["chunks"]]
            p_k = precision_at_k(relevances, k=top_k)
            h_k = hit_rate_at_k(relevances, k=top_k)
            rr = reciprocal_rank(relevances)
            f_comp = filter_compliance(res["chunks"], case["expected_filters"])
            entry.update(
                {
                    "precision_at_k": round(p_k, 4),
                    "hit_at_k": round(h_k, 4),
                    "reciprocal_rank": round(rr, 4),
                    "filter_compliance": round(f_comp, 4),
                }
            )
            semantic_p_at_k.append(p_k)
            semantic_hit_at_k.append(h_k)
            semantic_mrr.append(rr)
            semantic_filter_comp.append(f_comp)

        elif case["category"] == "out_of_scope":
            empty_ctx = float(len(res["chunks"]) == 0)
            entry["returned_empty_context"] = bool(empty_ctx)
            out_of_scope_empty_rates.append(empty_ctx)

        per_case.append(entry)

    def _mean(values: list[float]) -> float | None:
        return round(float(sum(values) / len(values)), 4) if values else None

    summary = {
        "total_cases": len(cases),
        "index_total_vectors": int(pipeline["index"].ntotal),
        "embedding_model": rag.EMBEDDING_MODEL,
        "top_k": top_k,
        "pipeline_load_seconds": load_time_s,
        "mean_query_latency_ms": _mean(latencies),
        "routing_accuracy": _mean(routing_hits),
        "filter_exact_match_rate": _mean(filter_matches),
        "structured_context_number_recall": _mean(context_num_recalls),
        "structured_context_keyword_recall": _mean(context_kw_recalls),
        "semantic_precision_at_k": _mean(semantic_p_at_k),
        "semantic_hit_rate_at_k": _mean(semantic_hit_at_k),
        "semantic_mrr": _mean(semantic_mrr),
        "semantic_filter_compliance": _mean(semantic_filter_comp),
        "out_of_scope_empty_context_rate": _mean(out_of_scope_empty_rates),
    }

    return {"status": "completed", "summary": summary, "cases": per_case}


if __name__ == "__main__":
    result = run_rag_eval()
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
