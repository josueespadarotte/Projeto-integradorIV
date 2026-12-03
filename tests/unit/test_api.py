"""Testes unitários completos da API FastAPI (backend/main.py) com dependências de IA mockadas."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_lifespan_carrega_pipeline_mockado(api_client):
    """Ao iniciar a aplicação via TestClient context manager, o lifespan aciona _get_pipeline."""
    api_client.pipeline_mock.assert_called_once()


def test_health_retorna_ok(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   \t\n  "},
        {"question": "a" * 501},
    ],
)
def test_chat_rejeita_payloads_invalidos_com_422(api_client, payload):
    response = api_client.post("/chat", json=payload)
    assert response.status_code == 422
    api_client.responder_mock.assert_not_called()


def test_chat_remove_espacos_extras_e_retorna_fontes(api_client):
    response = api_client.post(
        "/chat",
        json={"question": "   Quantos acidentes ocorreram na BR-101?   "},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Foram registrados 4 acidentes na BR-101 segundo o contexto."
    assert body["sources"] == ["prf_es_clean.csv (estatísticas calculadas com pandas)"]
    api_client.responder_mock.assert_called_once_with("Quantos acidentes ocorreram na BR-101?")


def test_chat_retorna_502_quando_ia_lanca_runtime_error(api_client):
    api_client.responder_mock.side_effect = RuntimeError("Muitas requisições à API.")
    response = api_client.post("/chat", json={"question": "Quais as causas mais comuns?"})
    assert response.status_code == 502
    assert "Erro no componente de IA" in response.json()["detail"]


def test_chat_retorna_502_quando_resposta_vazia(api_client):
    api_client.responder_mock.return_value = {"resposta": "   ", "fontes": []}
    response = api_client.post("/chat", json={"question": "Quais as causas mais comuns?"})
    assert response.status_code == 502
    assert "resposta vazia" in response.json()["detail"].lower()


def test_chat_retorna_500_em_erro_inesperado(api_client):
    api_client.responder_mock.side_effect = ValueError("Falha interna inesperada")
    response = api_client.post("/chat", json={"question": "Quais as causas mais comuns?"})
    assert response.status_code == 500
    assert "Erro interno" in response.json()["detail"]


def test_chat_converte_fontes_none_para_lista_vazia(api_client):
    api_client.responder_mock.return_value = {"resposta": "Sem fontes disponíveis.", "fontes": None}
    response = api_client.post("/chat", json={"question": "Houve acidentes na BR-262 em 2025?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Sem fontes disponíveis.", "sources": []}
