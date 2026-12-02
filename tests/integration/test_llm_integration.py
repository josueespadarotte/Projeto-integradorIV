"""Testes de integração reais com a API externa Groq.

Executados apenas sob demanda explícita:
    pytest -m groq -v
Consome créditos/quota da API Groq e requer GROQ_API_KEY válida + acesso à internet.
"""
from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from backend import llm, main

load_dotenv()

pytestmark = [pytest.mark.integration, pytest.mark.groq]


@pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="GROQ_API_KEY não configurada no ambiente.")
def test_groq_generate_response_real():
    prompt = (
        "Contexto:\n"
        "Total de acidentes na BR-101 no registro de exemplo: 10.\n\n"
        "Pergunta: Quantos acidentes constam no contexto?\n\n"
        "Resposta:"
    )
    resposta = llm.generate_response(prompt, max_tokens=128)
    assert isinstance(resposta, str)
    assert len(resposta.strip()) > 0
    assert "10" in resposta


@pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="GROQ_API_KEY não configurada no ambiente.")
def test_endpoint_chat_end_to_end_real():
    with TestClient(main.app) as client:
        response = client.post(
            "/chat",
            json={"question": "Quantos acidentes ocorreram na BR-101?"},
        )
    assert response.status_code == 200
    body = response.json()
    assert len(body["answer"].strip()) > 0
    assert isinstance(body["sources"], list) and len(body["sources"]) > 0
