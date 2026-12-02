"""Testes unitários do módulo backend/llm.py com cliente Groq totalmente mockado."""
from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, RateLimitError

from backend import llm

pytestmark = pytest.mark.unit


def _make_rate_limit_error() -> RateLimitError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("rate limit", response=response, body=None)


def _make_auth_error() -> AuthenticationError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(401, request=request)
    return AuthenticationError("invalid key", response=response, body=None)


def _make_connection_error() -> APIConnectionError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return APIConnectionError(request=request)


def test_guardrail_bloqueia_groq_real_sem_mock(monkeypatch):
    """Confirma que testes unitários não conseguem instanciar o cliente Groq real por acidente."""
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-test")
    with pytest.raises(AssertionError, match="cliente Groq real"):
        llm._get_client()


def test_get_client_sem_api_key_lanca_runtime_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm._get_client()


def test_get_client_cria_e_reutiliza_singleton(monkeypatch):
    fake_cls = MagicMock(name="GroqClass")
    fake_instance = MagicMock(name="GroqInstance")
    fake_cls.return_value = fake_instance

    monkeypatch.setenv("GROQ_API_KEY", "chave-teste-mock")
    monkeypatch.setattr(llm, "Groq", fake_cls)

    c1 = llm._get_client()
    c2 = llm._get_client()

    assert c1 is fake_instance
    assert c2 is fake_instance
    fake_cls.assert_called_once_with(
        api_key="chave-teste-mock",
        timeout=llm.REQUEST_TIMEOUT,
        max_retries=0,
    )


def test_generate_response_prompt_vazio_nao_chama_api(mock_groq_client):
    assert llm.generate_response("") == ""
    assert llm.generate_response("   \n  ") == ""
    mock_groq_client.chat.completions.create.assert_not_called()


def test_generate_response_sucesso_envia_parametros_corretos(mock_groq_client):
    mock_groq_client.chat.completions.create.return_value.choices[0].message.content = (
        "  Foram registrados 4 acidentes na BR-101.  "
    )

    result = llm.generate_response(
        "Contexto: 4 acidentes.\nPergunta: Quantos?",
        model="modelo-teste",
        temperature=0.2,
        max_tokens=512,
    )

    assert result == "Foram registrados 4 acidentes na BR-101."
    mock_groq_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_groq_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "modelo-teste"
    assert call_kwargs["temperature"] == 0.2
    assert call_kwargs["max_tokens"] == 512
    assert len(call_kwargs["messages"]) == 2
    assert call_kwargs["messages"][0]["role"] == "system"
    assert call_kwargs["messages"][1]["role"] == "user"
    assert "4 acidentes" in call_kwargs["messages"][1]["content"]


def test_generate_response_retry_em_rate_limit_e_sucesso(mock_groq_client, monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(llm.time, "sleep", sleep_mock)

    sucesso = mock_groq_client.chat.completions.create.return_value
    mock_groq_client.chat.completions.create.side_effect = [
        _make_rate_limit_error(),
        sucesso,
    ]

    result = llm.generate_response("Qual o total?", max_retries=3)

    assert result == "Resposta simulada pelo mock da API Groq."
    assert mock_groq_client.chat.completions.create.call_count == 2
    sleep_mock.assert_called_once_with(2)


def test_generate_response_falha_apos_esgotar_rate_limit_retries(mock_groq_client, monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(llm.time, "sleep", sleep_mock)
    mock_groq_client.chat.completions.create.side_effect = _make_rate_limit_error()

    with pytest.raises(RuntimeError, match="Muitas requisições"):
        llm.generate_response("Qual o total?", max_retries=3)

    assert mock_groq_client.chat.completions.create.call_count == 3
    assert [call.args[0] for call in sleep_mock.call_args_list] == [2, 4]


def test_generate_response_erro_autenticacao_nao_faz_retry(mock_groq_client):
    mock_groq_client.chat.completions.create.side_effect = _make_auth_error()

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.generate_response("Qual o total?", max_retries=3)

    assert mock_groq_client.chat.completions.create.call_count == 1


def test_generate_response_erro_conexao(mock_groq_client):
    mock_groq_client.chat.completions.create.side_effect = _make_connection_error()

    with pytest.raises(RuntimeError, match="conectar à API da Groq"):
        llm.generate_response("Qual o total?")


def test_generate_response_erro_generico(mock_groq_client):
    mock_groq_client.chat.completions.create.side_effect = ValueError("resposta malformada")

    with pytest.raises(RuntimeError, match="Falha ao consultar o modelo"):
        llm.generate_response("Qual o total?")
