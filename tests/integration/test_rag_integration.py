"""Testes de integração reais do pipeline RAG local (CSV + SentenceTransformer + FAISS).

Executados apenas quando explicitamente solicitados via:
    pytest -m "integration and not groq" -v
Não realizam chamadas à API externa da Groq.
"""
from __future__ import annotations

import pytest

from backend import rag

pytestmark = pytest.mark.integration


def test_csv_real_e_estatisticas_br101():
    assert rag.CSV_ACCIDENTS.exists(), "CSV real data/prf_es_clean.csv não encontrado."
    filters = rag.parse_filters("Quantos acidentes ocorreram na BR-101?")
    assert filters["br"] == ["101"]

    stats = rag._stats_context("Quantos acidentes ocorreram na BR-101?", filters)
    assert stats is not None
    assert "Total de acidentes:" in stats["texto"]
    assert "Total de mortos:" in stats["texto"]


def test_ranking_real_municipios():
    filters = rag.parse_filters("Quais municípios têm mais acidentes?")
    ranking = rag._ranking_context("Quais municípios têm mais acidentes?", filters)
    assert ranking is not None
    assert "SERRA:" in ranking["texto"]


def test_busca_vetorial_real_sentence_transformer_faiss():
    """Aciona SentenceTransformer + FAISS reais (cache local) e verifica filtro de metadados."""
    chunks_path, index_path = rag._get_cache_paths()
    if not chunks_path.exists() or not index_path.exists():
        pytest.skip("Cache FAISS local ausente. Execute `python -m backend.rag` primeiro.")

    results = rag.search_chunks("acidentes com atropelamento em Serra na BR-101 em 2023", top_k=5)
    assert len(results) > 0
    for chunk in results:
        assert chunk.get("municipio") == "serra"
        assert chunk.get("br") == "101"
        assert chunk.get("ano") == "2023"
        assert "texto" in chunk and "fonte" in chunk
