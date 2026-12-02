"""Avaliação REAL (EVAL) end-to-end do componente RAG + LLM Groq.

Não utiliza mocks: aciona backend.rag.answer() com a API real da Groq e avalia:
- Precisão numérica e cobertura de fatos-chave contra o gabarito do CSV.
- Similaridade semântica resposta vs referência (usando o SentenceTransformer local).
- Fidelidade ao contexto recuperado (Groundedness numérica + fidelidade lexical + similaridade semântica).
- Presença de informações sem fundamentação (taxa de números não suportados + abstenção fora do escopo).
- Qualidade e consistência (aderência a formato + consistência entre paráfrases equivalentes).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from backend import llm, rag
from eval.eval_rag import retrieve_with_route
from eval.metrics import (
    check_format_compliance,
    context_numerical_groundedness,
    cosine_similarity,
    detect_abstention,
    expected_keywords_recall,
    expected_numbers_recall,
    extract_numbers,
    lexical_faithfulness,
)

load_dotenv()

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


def _embed_pair_similarity(model: Any, text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vecs = model.encode([text_a, text_b], normalize_embeddings=True)
    return round(cosine_similarity(vecs[0], vecs[1]), 4)


def run_llm_eval(
    dataset_path: Path = DATASET_PATH,
    include_consistency: bool = True,
    delay_seconds: float = 0.5,
) -> dict[str, Any]:
    """Executa avaliação real do RAG + LLM Groq sem mocks."""
    if not os.getenv("GROQ_API_KEY"):
        return {
            "status": "skipped_external_dependency",
            "reason": "GROQ_API_KEY não configurada no ambiente/.env.",
        }

    # Teste rápido de conectividade/autenticação antes de varrer todo o dataset
    try:
        probe = llm.generate_response(
            "Responda apenas: OK",
            max_tokens=16,
            max_retries=1,
        )
        if not probe:
            return {
                "status": "skipped_external_dependency",
                "reason": "API Groq retornou resposta vazia na verificação inicial.",
            }
    except RuntimeError as exc:
        return {
            "status": "skipped_external_dependency",
            "reason": f"API Groq inacessível no ambiente atual: {exc}",
        }

    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    consistency_pairs = data.get("consistency_pairs", [])

    pipeline = rag._get_pipeline()
    embed_model = pipeline["model"]

    per_case: list[dict[str, Any]] = []
    num_recalls: list[float] = []
    kw_recalls: list[float] = []
    ref_sims: list[float] = []
    ctx_sims: list[float] = []
    grounded_ratios: list[float] = []
    unsupported_rates: list[float] = []
    lex_faithfulness_list: list[float] = []
    format_scores: list[float] = []
    abstention_hits: list[float] = []
    latencies: list[float] = []
    errors: list[dict[str, str]] = []

    for case in cases:
        question = case["question"]
        retrieval = retrieve_with_route(question)
        context = retrieval["context"]

        t0 = time.perf_counter()
        try:
            prompt = rag._build_prompt(question, retrieval["chunks"])
            answer = llm.generate_response(prompt)
        except RuntimeError as exc:
            errors.append({"id": case["id"], "error": str(exc)})
            continue
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(latency_ms)

        grounded = context_numerical_groundedness(answer, context, question=question)
        lex_faith = round(lexical_faithfulness(answer, context), 4)
        fmt = check_format_compliance(answer)
        ref_sim = _embed_pair_similarity(embed_model, answer, case.get("reference_answer", ""))
        ctx_sim = _embed_pair_similarity(embed_model, answer, context) if context else None

        grounded_ratios.append(grounded["grounded_ratio"])
        unsupported_rates.append(grounded["unsupported_rate"])
        format_scores.append(fmt["score"])
        ref_sims.append(ref_sim)

        entry: dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "question": question,
            "route": retrieval["route"],
            "answer": answer,
            "sources": retrieval["sources"],
            "latency_ms": latency_ms,
            "answer_reference_similarity": ref_sim,
            "answer_context_similarity": ctx_sim,
            "numerical_groundedness": grounded,
            "lexical_faithfulness": lex_faith,
            "format_compliance": fmt,
        }

        if case.get("expect_abstention"):
            abstained = detect_abstention(answer)
            # Considera sucesso se se absteve e não inventou números fora do contexto/pergunta
            no_hallucinated_nums = len(grounded["unsupported_numbers"]) == 0
            abstention_ok = float(abstained and no_hallucinated_nums)
            entry["abstained"] = abstained
            entry["abstention_success"] = bool(abstention_ok)
            abstention_hits.append(abstention_ok)
        else:
            lex_faithfulness_list.append(lex_faith)
            if ctx_sim is not None:
                ctx_sims.append(ctx_sim)
            num_rec = expected_numbers_recall(answer, case.get("expected_numbers", []))
            kw_rec = expected_keywords_recall(answer, case.get("expected_keywords", []))
            entry["expected_numbers_recall"] = num_rec
            entry["expected_keywords_recall"] = kw_rec
            if num_rec is not None:
                num_recalls.append(num_rec)
            if kw_rec is not None:
                kw_recalls.append(kw_rec)

        per_case.append(entry)
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    # Avaliação de consistência entre paráfrases
    consistency_results: list[dict[str, Any]] = []
    consistency_sims: list[float] = []
    consistency_num_agreements: list[float] = []

    if include_consistency:
        for pair in consistency_pairs:
            try:
                ans_a = rag.answer(pair["question_a"])["resposta"]
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                ans_b = rag.answer(pair["question_b"])["resposta"]
            except RuntimeError as exc:
                errors.append({"id": pair["id"], "error": str(exc)})
                continue

            sim = _embed_pair_similarity(embed_model, ans_a, ans_b)
            nums_a = set(extract_numbers(ans_a))
            nums_b = set(extract_numbers(ans_b))
            expected_nums = set(pair.get("expected_numbers", []))
            num_agree = float(expected_nums.issubset(nums_a) and expected_nums.issubset(nums_b))

            consistency_sims.append(sim)
            consistency_num_agreements.append(num_agree)
            consistency_results.append(
                {
                    "id": pair["id"],
                    "question_a": pair["question_a"],
                    "question_b": pair["question_b"],
                    "answer_a": ans_a,
                    "answer_b": ans_b,
                    "semantic_consistency": sim,
                    "numerical_agreement": bool(num_agree),
                }
            )
            if delay_seconds > 0:
                time.sleep(delay_seconds)

    def _mean(vals: list[float]) -> float | None:
        return round(float(sum(vals) / len(vals)), 4) if vals else None

    summary = {
        "groq_model": llm.DEFAULT_MODEL,
        "evaluated_cases": len(per_case),
        "failed_cases": len(errors),
        "mean_llm_latency_ms": _mean(latencies),
        "expected_numbers_recall": _mean(num_recalls),
        "expected_keywords_recall": _mean(kw_recalls),
        "mean_answer_reference_similarity": _mean(ref_sims),
        "mean_answer_context_similarity": _mean(ctx_sims),
        "numerical_groundedness_rate": _mean(grounded_ratios),
        "unsupported_number_rate": _mean(unsupported_rates),
        "lexical_faithfulness": _mean(lex_faithfulness_list),
        "out_of_scope_abstention_accuracy": _mean(abstention_hits),
        "format_compliance_score": _mean(format_scores),
        "paraphrase_semantic_consistency": _mean(consistency_sims),
        "paraphrase_numerical_agreement": _mean(consistency_num_agreements),
    }

    return {
        "status": "completed",
        "summary": summary,
        "cases": per_case,
        "consistency": consistency_results,
        "errors": errors,
    }


if __name__ == "__main__":
    result = run_llm_eval()
    print(json.dumps(result.get("summary", result), indent=2, ensure_ascii=False))
