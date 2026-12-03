"""Testes unitários do módulo backend/llm.py com cliente Groq totalmente mockado."""
from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, BadRequestError, RateLimitError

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


def _make_bad_request_error() -> BadRequestError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return BadRequestError("tool_use_failed", response=response, body=None)


def _make_tool_call(call_id: str, name: str, arguments: str) -> MagicMock:
    tc = MagicMock()
    tc.id = call_id
    tc.type = "function"
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


def _make_completion(content: str | None = "", tool_calls: list[MagicMock] | None = None) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    choice = MagicMock()
    choice.message = msg
    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 25
    usage.total_tokens = 125
    comp = MagicMock()
    comp.choices = [choice]
    comp.usage = usage
    return comp


def test_generate_with_tools_executa_tool_e_retorna_resposta_final(mock_groq_client):
    tc = _make_tool_call("call_1", "get_summary_stats", '{"filters": {"br": ["101"]}}')
    mock_groq_client.chat.completions.create.side_effect = [
        _make_completion("", tool_calls=[tc]),
        _make_completion("Foram registrados 4 acidentes na BR-101.", tool_calls=None),
    ]

    executor = MagicMock(
        return_value=({"total_acidentes": 4}, ["prf_es_clean.csv (get_summary_stats)"])
    )
    res = llm.generate_with_tools(
        question="Quantos acidentes na BR-101?",
        tools=[{"type": "function", "function": {"name": "get_summary_stats"}}],
        tool_executor=executor,
        system_prompt="Sistema de teste.",
    )

    assert res["answer"] == "Foram registrados 4 acidentes na BR-101."
    assert res["sources"] == ["prf_es_clean.csv (get_summary_stats)"]
    assert len(res["tool_calls"]) == 1
    executor.assert_called_once_with("get_summary_stats", {"filters": {"br": ["101"]}})
    assert mock_groq_client.chat.completions.create.call_count == 2


def test_generate_with_tools_trata_json_invalido_sem_falhar(mock_groq_client):
    tc = _make_tool_call("call_bad", "get_ranking", "{json invalido")
    mock_groq_client.chat.completions.create.side_effect = [
        _make_completion("", tool_calls=[tc]),
        _make_completion("Não foi possível consultar.", tool_calls=None),
    ]
    executor = MagicMock()

    res = llm.generate_with_tools(
        question="Ranking?",
        tools=[],
        tool_executor=executor,
        system_prompt="Sistema.",
    )

    assert res["answer"] == "Não foi possível consultar."
    executor.assert_not_called()
    second_call_messages = mock_groq_client.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert second_call_messages[-1]["role"] == "tool"
    assert "Argumentos JSON inválidos" in second_call_messages[-1]["content"]


def test_generate_with_tools_respeita_max_iterations_e_sintetiza_final(mock_groq_client):
    tc = _make_tool_call("call_loop", "get_summary_stats", "{}")
    mock_groq_client.chat.completions.create.side_effect = [
        _make_completion("", tool_calls=[tc]),
        _make_completion("Síntese final após limite.", tool_calls=None),
    ]
    executor = MagicMock(return_value=({"total_acidentes": 6}, ["fonte_1"]))

    res = llm.generate_with_tools(
        question="Resumo geral",
        tools=[{"type": "function", "function": {"name": "get_summary_stats"}}],
        tool_executor=executor,
        system_prompt="Sistema.",
        max_iterations=1,
    )

    assert res["answer"] == "Síntese final após limite."
    assert res["sources"] == ["fonte_1"]
    assert mock_groq_client.chat.completions.create.call_args_list[1].kwargs["tool_choice"] == "none"


def test_generate_with_tools_bad_request_lanca_tool_call_error(mock_groq_client):
    mock_groq_client.chat.completions.create.side_effect = _make_bad_request_error()

    with pytest.raises(llm.ToolCallError, match="Function Calling"):
        llm.generate_with_tools(
            question="Quantos acidentes?",
            tools=[],
            tool_executor=MagicMock(),
            system_prompt="Sistema.",
        )


def test_rate_limit_usa_fallback_model_quando_configurado(mock_groq_client, monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(llm.time, "sleep", sleep_mock)
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "llama-3.3-70b-versatile")

    sucesso = _make_completion("Resposta via fallback.", tool_calls=None)
    mock_groq_client.chat.completions.create.side_effect = [
        _make_rate_limit_error(),
        sucesso,
    ]

    result = llm.generate_response("Qual o total?", model="openai/gpt-oss-120b", max_retries=1)

    assert result == "Resposta via fallback."
    assert mock_groq_client.chat.completions.create.call_count == 2
    assert mock_groq_client.chat.completions.create.call_args_list[0].kwargs["model"] == "openai/gpt-oss-120b"
    assert mock_groq_client.chat.completions.create.call_args_list[1].kwargs["model"] == "llama-3.3-70b-versatile"
