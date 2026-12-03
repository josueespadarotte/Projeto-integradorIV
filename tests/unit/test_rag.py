"""Testes unitários do pipeline RAG (backend/rag.py) com SentenceTransformer, FAISS e Groq mockados."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from backend import llm, rag

pytestmark = pytest.mark.unit


def test_guardrail_bloqueia_sentence_transformer_real():
    """Confirma que o modelo pesado de embeddings não pode ser carregado em testes unitários."""
    with pytest.raises(AssertionError, match="SentenceTransformer real"):
        rag._load_model()


def test_norm_remove_acentos_e_espacos():
    assert rag._norm("  São Mateus  ") == "sao mateus"
    assert rag._norm("Vitória - ES") == "vitoria - es"


def test_load_accidents_com_arquivo_temporario(monkeypatch, sample_csv_path: Path):
    accidents = rag._load_accidents(sample_csv_path)

    assert len(accidents) == 6
    assert accidents[0]["municipio"] == "serra"
    assert accidents[0]["ano"] == "2022"
    assert accidents[0]["br"] == "101"
    assert accidents[0]["fonte"] == "prf_es_clean.csv#linha_1"

    monkeypatch.setattr(rag, "CSV_ACCIDENTS", sample_csv_path)
    assert len(rag.load_documents()) == 6


def test_load_arquivos_inexistentes_retorna_lista_vazia(tmp_path: Path):
    assert rag._load_accidents(tmp_path / "inexistente.csv") == []


def test_chunk_documents_preserva_metadados():
    docs = [
        {
            "texto": "A" * 600 + ". " + "B" * 300,
            "fonte": "prf_es_clean.csv#linha_1",
            "municipio": "serra",
            "ano": "2023",
            "br": "101",
        }
    ]
    chunks = rag.chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch["municipio"] == "serra"
        assert ch["ano"] == "2023"
        assert ch["br"] == "101"
        assert ch["fonte"] == f"prf_es_clean.csv#linha_1#chunk_{idx}"


def test_parse_filters_extrai_municipio_br_e_intervalo_anos(mock_rag_env):
    f1 = rag.parse_filters("Quantos acidentes em São Mateus na BR-101 de 2022 a 2024?")
    assert f1["municipio"] == ["sao mateus"]
    assert f1["br"] == ["101"]
    assert f1["ano"] == ["2022", "2023", "2024"]

    f2 = rag.parse_filters("Ocorrências na BR 262 em Domingos Martins em 2025")
    assert f2["municipio"] == ["domingos martins"]
    assert f2["br"] == ["262"]
    assert f2["ano"] == ["2025"]


def test_matches_aplica_todos_os_filtros():
    item = {"municipio": "serra", "br": "101", "ano": "2023"}
    assert rag._matches(item, {"municipio": ["serra"], "br": ["101"], "ano": ["2023"]}) is True
    assert rag._matches(item, {"municipio": ["serra"], "br": ["262"], "ano": []}) is False
    assert rag._matches(item, {"municipio": [], "br": [], "ano": []}) is True


def test_build_e_load_index_from_cache_com_mock_embeddings(
    monkeypatch,
    tmp_path: Path,
    sample_csv_path: Path,
    mock_sentence_transformer,
):
    cache_dir = tmp_path / "rag_cache"
    monkeypatch.setattr(rag, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(rag, "CSV_ACCIDENTS", sample_csv_path)

    chunks = rag.chunk_documents(rag.load_documents())
    built_chunks, built_index = rag._build_index(chunks, mock_sentence_transformer)

    assert len(built_chunks) == len(chunks)
    assert built_index.ntotal == len(chunks)
    assert len(mock_sentence_transformer.encode_calls) == 1

    loaded = rag._load_index_from_cache()
    assert loaded is not None
    loaded_chunks, loaded_index = loaded
    assert len(loaded_chunks) == len(chunks)
    assert loaded_index.ntotal == len(chunks)


def test_load_index_from_cache_retorna_none_quando_corrompido(monkeypatch, tmp_path: Path):
    cache_dir = tmp_path / "corrompido"
    monkeypatch.setattr(rag, "CACHE_DIR", cache_dir)
    chunks_path, index_path = rag._get_cache_paths()
    chunks_path.write_text("{json invalido", encoding="utf-8")
    index_path.write_bytes(b"dados-invalidos")

    assert rag._load_index_from_cache() is None


def test_get_pipeline_usa_cache_e_reutiliza_singleton(monkeypatch, mock_sentence_transformer):
    fake_index = MagicMock(name="FakeCachedFaiss")
    fake_chunks = [{"texto": "chunk teste", "fonte": "doc#chunk_0"}]

    load_model_mock = MagicMock(return_value=mock_sentence_transformer)
    load_cache_mock = MagicMock(return_value=(fake_chunks, fake_index))
    monkeypatch.setattr(rag, "_load_model", load_model_mock)
    monkeypatch.setattr(rag, "_load_index_from_cache", load_cache_mock)

    p1 = rag._get_pipeline()
    p2 = rag._get_pipeline()

    assert p1 is p2
    assert p1["model"] is mock_sentence_transformer
    assert p1["index"] is fake_index
    load_model_mock.assert_called_once()
    load_cache_mock.assert_called_once()


def test_get_pipeline_lanca_erro_quando_sem_documentos(monkeypatch, tmp_path: Path, mock_sentence_transformer):
    monkeypatch.setattr(rag, "_load_model", lambda: mock_sentence_transformer)
    monkeypatch.setattr(rag, "_load_index_from_cache", lambda: None)
    monkeypatch.setattr(rag, "CSV_ACCIDENTS", tmp_path / "ausente.csv")

    with pytest.raises(RuntimeError, match="Nenhum chunk foi gerado"):
        rag._get_pipeline()


def test_stats_context_calcula_totais_exatos(mock_rag_env):
    filters = {"municipio": ["serra"], "br": ["101"], "ano": []}
    stats = rag._stats_context("Quantos acidentes em Serra na BR-101?", filters)

    assert stats is not None
    assert "Total de acidentes: 2." in stats["texto"]
    assert "Acidentes com pelo menos 1 morto: 2." in stats["texto"]
    assert "Total de mortos: 3." in stats["texto"]
    assert "Total de feridos graves: 1." in stats["texto"]
    assert "Total de feridos leves: 1." in stats["texto"]
    assert stats["fonte"] == "prf_es_clean.csv (estatísticas calculadas com pandas)"


def test_stats_context_retorna_none_quando_filtro_sem_resultados(mock_rag_env):
    filters = {"municipio": ["serra"], "br": ["262"], "ano": ["2025"]}
    assert rag._stats_context("Quantos acidentes?", filters) is None


@pytest.mark.parametrize(
    ("pergunta", "esperado"),
    [
        ("Quais as causas mais frequentes de acidentes?", "Velocidade Incompatível: 3"),
        ("Qual o horário mais perigoso nas rodovias?", "18: 3 ocorrências"),
        ("Qual condição de clima mais comum nos acidentes?", "Chuva: 2"),
        ("Qual rodovia BR tem mais acidentes?", "101: 4"),
        ("Quais municípios têm mais acidentes?", "SERRA: 2"),
    ],
)
def test_ranking_context_por_dimensao(mock_rag_env, pergunta, esperado):
    filters = {"municipio": [], "br": [], "ano": []}
    ranking = rag._ranking_context(pergunta, filters)
    assert ranking is not None
    assert esperado in ranking["texto"]
    assert ranking["fonte"] == "prf_es_clean.csv (ranking calculado dinamicamente)"


def test_search_chunks_respeita_filtros_e_usa_faiss_mockado(mock_rag_env):
    # Com filtro (Serra), deve buscar na base inteira e retornar apenas chunks de Serra
    results = rag.search_chunks("acidentes de atropelamento em Serra", top_k=3)
    assert len(results) == 2
    assert all(r["municipio"] == "serra" for r in results)
    assert mock_rag_env["index"].search_calls[-1]["k"] == mock_rag_env["index"].ntotal


def test_search_chunks_sem_filtro_usa_top_k_e_ignora_indice_menos_um(monkeypatch, mock_rag_env):
    mock_index = MagicMock()
    mock_index.ntotal = 2
    mock_index.search.return_value = (
        np.array([[0.9, -1.0]], dtype="float32"),
        np.array([[0, -1]], dtype="int64"),
    )
    chunks = [
        {"texto": "Acidente com colisão traseira na rodovia", "fonte": "doc1#chunk_0"},
        {"texto": "Acidente com capotamento na rodovia", "fonte": "doc2#chunk_0"},
    ]
    monkeypatch.setattr(
        rag,
        "_pipeline",
        {"model": mock_rag_env["model"], "chunks": chunks, "index": mock_index},
    )

    results = rag.search_chunks("acidentes causados por ingestão de álcool", top_k=2)

    assert len(results) == 1
    assert results[0]["fonte"] == "doc1#chunk_0"
    mock_index.search.assert_called_once()
    assert mock_index.search.call_args.args[1] == 2


def test_answer_pergunta_vazia(mock_rag_env):
    res = rag.answer("   ")
    assert res == {"resposta": "Pergunta vazia.", "fontes": []}
    assert mock_rag_env["llm_state"]["prompts"] == []


def test_answer_rota_contagem_envia_estatisticas_ao_llm_mockado(monkeypatch, mock_rag_env):
    monkeypatch.setattr(rag, "USE_TOOL_CALLING", False)
    res = rag.answer("Quantos acidentes ocorreram na BR-101?")
    assert res["resposta"] == mock_rag_env["llm_state"]["return_value"]
    assert res["fontes"] == ["prf_es_clean.csv (estatísticas calculadas com pandas)"]
    assert len(mock_rag_env["llm_state"]["prompts"]) == 1
    prompt = mock_rag_env["llm_state"]["prompts"][0]
    assert "Total de acidentes: 4." in prompt
    assert "Total de mortos: 3." in prompt


def test_answer_rota_ranking_envia_ranking_ao_llm_mockado(monkeypatch, mock_rag_env):
    monkeypatch.setattr(rag, "USE_TOOL_CALLING", False)
    res = rag.answer("Quais são as principais causas mais frequentes de acidentes?")
    assert res["fontes"] == ["prf_es_clean.csv (ranking calculado dinamicamente)"]
    prompt = mock_rag_env["llm_state"]["prompts"][0]
    assert "Velocidade Incompatível: 3 ocorrências" in prompt


def test_answer_rota_semantica_usa_faiss_mockado_e_deduplica_fontes(monkeypatch, mock_rag_env):
    monkeypatch.setattr(rag, "USE_TOOL_CALLING", False)
    chunks_duplicados = [
        {"texto": "Acidente com capotamento por ingestão de álcool", "fonte": "prf_es_clean.csv#linha_4#chunk_0"},
        {"texto": "Acidente com capotamento continuação", "fonte": "prf_es_clean.csv#linha_4#chunk_0"},
    ]
    monkeypatch.setattr(rag, "search_chunks", lambda q, top_k=rag.TOP_K: chunks_duplicados)

    res = rag.answer("Houve registros de capotamento causados por álcool?")
    assert res["fontes"] == ["prf_es_clean.csv#linha_4#chunk_0"]
    assert "Acidente com capotamento por ingestão de álcool" in mock_rag_env["llm_state"]["prompts"][0]


def test_answer_function_calling_executa_tool_pandas_real_sobre_csv_sintetico(
    monkeypatch,
    mock_rag_env,
    mock_groq_client,
):
    monkeypatch.setattr(rag, "USE_TOOL_CALLING", True)

    tc = MagicMock()
    tc.id = "call_stats_1"
    tc.type = "function"
    tc.function = MagicMock()
    tc.function.name = "get_summary_stats"
    tc.function.arguments = '{"filters": {"br": ["101"]}}'

    first_msg = MagicMock()
    first_msg.content = ""
    first_msg.tool_calls = [tc]
    first_comp = MagicMock()
    first_comp.choices = [MagicMock(message=first_msg)]
    first_comp.usage = None

    final_msg = MagicMock()
    final_msg.content = "Foram registrados 4 acidentes e 3 mortos na BR-101."
    final_msg.tool_calls = None
    final_comp = MagicMock()
    final_comp.choices = [MagicMock(message=final_msg)]
    final_comp.usage = None

    mock_groq_client.chat.completions.create.side_effect = [first_comp, final_comp]

    res = rag.answer("Quantos acidentes e mortos ocorreram na BR-101?")

    assert res["resposta"] == "Foram registrados 4 acidentes e 3 mortos na BR-101."
    assert res["fontes"] == ["prf_es_clean.csv (estatísticas agregadas - get_summary_stats)"]
    # Valida que o resultado real em Pandas foi enviado de volta ao LLM
    second_call_messages = mock_groq_client.chat.completions.create.call_args_list[1].kwargs["messages"]
    import json

    tool_msg = second_call_messages[-1]
    assert tool_msg["role"] == "tool"
    payload = json.loads(tool_msg["content"])
    assert payload["total_acidentes"] == 4
    assert payload["totais"]["mortos"] == 3


def test_answer_faz_fallback_classico_quando_tool_call_error(monkeypatch, mock_rag_env):
    monkeypatch.setattr(rag, "USE_TOOL_CALLING", True)

    def _raise_tool_err(*args, **kwargs):
        raise llm.ToolCallError("tool_use_failed")

    monkeypatch.setattr(rag, "generate_with_tools", _raise_tool_err)

    res = rag.answer("Quantos acidentes ocorreram na BR-101?")
    assert res["resposta"] == mock_rag_env["llm_state"]["return_value"]
    assert res["fontes"] == ["prf_es_clean.csv (estatísticas calculadas com pandas)"]
