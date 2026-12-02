"""Testes básicos da API preservados no diretório backend/ com mocks de IA.

Antes da refatoração, test_chat_valid_question acionava o pipeline real (CSV + LLM Groq).
Agora todos os testes utilizam a fixture api_client (definida em conftest.py), garantindo
execução offline, determinística e sem consumo de créditos da API Groq.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_health_check(api_client):
    """Garante que a API está online e respondendo."""
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_empty_question(api_client):
    """Garante que o Pydantic bloqueie perguntas vazias antes de bater na IA (Erro 422)."""
    response = api_client.post("/chat", json={"question": ""})
    assert response.status_code == 422
    api_client.responder_mock.assert_not_called()


def test_chat_valid_question(api_client):
    """Garante que o chat responde corretamente a uma pergunta válida (Status 200) sem chamar a Groq."""
    pergunta = "Quantos acidentes ocorreram na BR-101?"
    response = api_client.post("/chat", json={"question": pergunta})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert isinstance(data["sources"], list)
    assert data["answer"] == "Foram registrados 4 acidentes na BR-101 segundo o contexto."
    api_client.responder_mock.assert_called_once_with(pergunta)
