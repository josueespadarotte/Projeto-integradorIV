"""Execução da suíte de avaliação (EVAL) via pytest.

Para rodar todas as avaliações de IA:
    pytest -m eval -v -s
"""
from __future__ import annotations

import pytest

from eval.eval_llm import run_llm_eval
from eval.eval_ml import run_ml_eval
from eval.eval_rag import run_rag_eval

pytestmark = pytest.mark.eval


def test_eval_rag_qualidade_recuperacao():
    """Valida métricas objetivas do pipeline RAG real (SentenceTransformer + FAISS + roteamento)."""
    result = run_rag_eval()
    assert result["status"] == "completed"
    s = result["summary"]

    assert s["routing_accuracy"] >= 0.90
    assert s["filter_exact_match_rate"] >= 0.90
    assert s["structured_context_number_recall"] >= 0.95
    assert s["semantic_filter_compliance"] == 1.0
    assert s["semantic_hit_rate_at_k"] >= 0.80
    assert s["semantic_mrr"] >= 0.70


def test_eval_ml_metricas_modelo_risco():
    """Valida execução real da avaliação do modelo de ML (RandomForest salvo e XGBoost)."""
    result = run_ml_eval()
    assert result["status"] == "completed"

    rf = result["saved_model"]["metrics"]
    assert rf["support_total"] > 0
    assert rf["roc_auc"] is not None and rf["roc_auc"] > 0.5
    assert "matrix" in rf["confusion_matrix"]


@pytest.mark.groq
def test_eval_llm_end_to_end():
    """Avaliação real end-to-end com LLM Groq (pula graciosamente se API inacessível)."""
    result = run_llm_eval()
    if result["status"] != "completed":
        pytest.skip(result.get("reason", "Dependência externa Groq indisponível."))

    s = result["summary"]
    assert s["evaluated_cases"] > 0
    assert s["expected_numbers_recall"] is not None and s["expected_numbers_recall"] >= 0.85
    assert s["numerical_groundedness_rate"] >= 0.90
    assert s["format_compliance_score"] >= 0.90
