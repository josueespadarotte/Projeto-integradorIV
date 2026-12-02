"""Testes unitários das métricas de avaliação (eval/metrics.py)."""
from __future__ import annotations

import numpy as np
import pytest

from eval import metrics

pytestmark = pytest.mark.unit


def test_extract_numbers_normaliza_separador_milhar():
    nums = metrics.extract_numbers("Foram 7.804 acidentes e 10.127 registros na BR-101 em 2023.")
    assert nums == ["7804", "10127", "101", "2023"]


def test_metricas_recuperacao_precision_hit_mrr():
    relevances = [False, True, True, False, False]
    assert metrics.precision_at_k(relevances, k=5) == pytest.approx(0.4)
    assert metrics.hit_rate_at_k(relevances, k=5) == 1.0
    assert metrics.reciprocal_rank(relevances) == pytest.approx(0.5)

    assert metrics.precision_at_k([False, False], k=2) == 0.0
    assert metrics.hit_rate_at_k([False, False], k=2) == 0.0
    assert metrics.reciprocal_rank([False, False]) == 0.0


def test_filter_exact_match_e_compliance():
    expected = {"municipio": ["serra"], "br": ["101"], "ano": ["2023"]}
    assert metrics.filter_exact_match(expected, expected) == 1.0
    assert metrics.filter_exact_match({"municipio": [], "br": ["101"], "ano": ["2023"]}, expected) == 0.0

    chunks = [
        {"municipio": "serra", "br": "101", "ano": "2023"},
        {"municipio": "viana", "br": "101", "ano": "2023"},
    ]
    assert metrics.filter_compliance(chunks, expected) == pytest.approx(0.5)


def test_numerical_groundedness_detecta_alucinacao_numerica():
    contexto = "Total de acidentes na BR-101: 7804. Total de mortos: 474."
    pergunta = "Quantos acidentes ocorreram na BR-101?"

    # Resposta fiel
    ok = metrics.context_numerical_groundedness(
        "Na BR-101 ocorreram 7.804 acidentes e 474 mortos.",
        contexto,
        question=pergunta,
    )
    assert ok["grounded_ratio"] == 1.0
    assert ok["unsupported_numbers"] == []

    # Resposta com número inventado (9999)
    aluc = metrics.context_numerical_groundedness(
        "Na BR-101 ocorreram 7.804 acidentes e 9.999 feridos.",
        contexto,
        question=pergunta,
    )
    assert aluc["unsupported_numbers"] == ["9999"]
    assert aluc["unsupported_rate"] > 0.0


def test_lexical_faithfulness_e_abstention():
    ctx = "Em Serra em 2023 houve atropelamento de pedestre na rodovia."
    assert metrics.lexical_faithfulness("Em Serra houve atropelamento de pedestre.", ctx) > 0.8
    assert metrics.lexical_faithfulness("Bolo de cenoura com cobertura de chocolate.", ctx) == 0.0

    assert metrics.detect_abstention("Não sei responder, pois o contexto não contém essa informação.") is True
    assert metrics.detect_abstention("Foram registrados 7.804 acidentes na BR-101.") is False


def test_format_compliance_detecta_vazamento_de_arquivo():
    ok = metrics.check_format_compliance("Na BR-101 foram registrados 7.804 acidentes no período.")
    assert ok["score"] == 1.0
    assert ok["no_file_leak"] is True

    vazou = metrics.check_format_compliance("Conforme prf_es_clean.csv#linha_1, houve 1 acidente.")
    assert vazou["no_file_leak"] is False
    assert vazou["score"] < 1.0


def test_cosine_similarity():
    a = np.array([1.0, 0.0], dtype="float32")
    b = np.array([1.0, 0.0], dtype="float32")
    c = np.array([0.0, 1.0], dtype="float32")
    assert metrics.cosine_similarity(a, b) == pytest.approx(1.0)
    assert metrics.cosine_similarity(a, c) == pytest.approx(0.0)


def test_compute_ml_metrics_e_matriz_confusao():
    y_true = [0, 0, 0, 1, 1, 1]
    y_pred = [0, 0, 1, 0, 1, 1]
    y_proba = [0.1, 0.2, 0.7, 0.4, 0.8, 0.9]

    res = metrics.compute_ml_metrics(y_true, y_pred, y_proba)
    assert res["confusion_matrix"]["matrix"] == [[2, 1], [1, 2]]
    assert res["precision_pos"] == pytest.approx(2 / 3, abs=1e-4)
    assert res["recall_pos"] == pytest.approx(2 / 3, abs=1e-4)
    assert res["f1_pos"] == pytest.approx(2 / 3, abs=1e-4)
    assert res["roc_auc"] is not None and res["roc_auc"] > 0.5
    assert res["pr_auc"] is not None and res["pr_auc"] > 0.5
