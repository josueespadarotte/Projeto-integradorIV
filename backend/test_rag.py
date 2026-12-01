import pandas as pd
from backend import rag


def test_norm_removes_accents_and_lowercases():
    assert rag._norm("  Vitória - ES  ") == "vitoria - es"
    assert rag._norm("São Mateus") == "sao mateus"


def test_parse_filters_extracts_municipio_br_and_year_range(monkeypatch):
    df_fake = pd.DataFrame({"_mun": ["vitoria", "sao mateus", "serra"]})
    monkeypatch.setattr(rag, "_get_df", lambda: df_fake)

    filtros = rag.parse_filters(
        "Quantos acidentes ocorreram em São Mateus na BR-101 entre 2022 e 2024?"
    )
    assert filtros["municipio"] == ["sao mateus"]
    assert filtros["br"] == ["101"]
    assert filtros["ano"] == ["2022", "2023", "2024"]


def test_ranking_context_dynamic_categories(monkeypatch):
    df_fake = pd.DataFrame(
        {
            "_mun": ["vitoria", "vitoria", "serra"],
            "_ano": ["2023", "2023", "2023"],
            "_br": ["101", "101", "262"],
            "municipio": ["VITORIA", "VITORIA", "SERRA"],
            "horario": ["18:10:00", "18:45:00", "08:00:00"],
            "condicao_metereologica": ["Céu Claro", "Céu Claro", "Chuva"],
            "tipo_pista": ["Dupla", "Dupla", "Simples"],
            "causa_acidente": ["Falta de Atenção", "Falta de Atenção", "Velocidade"],
            "tipo_acidente": ["Colisão", "Colisão", "Capotamento"],
            "br": [101, 101, 262],
            "dia_semana": ["Sexta", "Sexta", "Segunda"],
            "fase_dia": ["Plena Noite", "Plena Noite", "Pleno dia"],
            "classificacao_acidente": ["Com Vítimas Feridas", "Com Vítimas Feridas", "Sem Vítimas"],
        }
    )
    monkeypatch.setattr(rag, "_get_df", lambda: df_fake)
    filtros_vazios = {"municipio": [], "br": [], "ano": []}

    res_pista = rag._ranking_context("Qual tipo de pista tem mais acidentes?", filtros_vazios)
    assert res_pista is not None
    assert "Dupla" in res_pista["texto"]

    res_clima = rag._ranking_context("Qual clima tem mais acidentes?", filtros_vazios)
    assert res_clima is not None
    assert "Céu Claro" in res_clima["texto"]


def test_answer_returns_fallback_when_no_context(monkeypatch):
    """Garante comportamento seguro quando o RAG não encontra contexto."""
    monkeypatch.setattr(rag, "parse_filters", lambda q: {"municipio": [], "br": [], "ano": []})
    monkeypatch.setattr(rag, "search_chunks", lambda q, top_k=5: [])

    result = rag.answer("Pergunta completamente fora da base")
    assert "Não encontrei informação suficiente" in result["resposta"]
    assert result["fontes"] == []


def test_answer_uses_mocked_llm(monkeypatch):
    """Valida o fluxo do answer() interceptando a chamada real ao Groq."""
    monkeypatch.setattr(rag, "parse_filters", lambda q: {"municipio": [], "br": ["101"], "ano": []})
    monkeypatch.setattr(
        rag,
        "_stats_context",
        lambda q, f: {"texto": "Total de acidentes: 10.", "fonte": "prf_es_clean.csv"},
    )
    monkeypatch.setattr(rag, "generate_response", lambda prompt: "Foram 10 acidentes na BR-101.")

    result = rag.answer("Quantos acidentes ocorreram na BR-101?")
    assert result["resposta"] == "Foram 10 acidentes na BR-101."
    assert result["fontes"] == ["prf_es_clean.csv"]