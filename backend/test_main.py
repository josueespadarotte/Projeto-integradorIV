import asyncio

from fastapi.testclient import TestClient

from backend import main

client = TestClient(main.app)


def test_health_check():
    """Garante que a API está online e respondendo."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_empty_question():
    """Garante que o Pydantic bloqueie perguntas vazias antes de bater na IA (Erro 422)."""
    response = client.post("/chat", json={"question": ""})
    assert response.status_code == 422


def test_chat_valid_question(monkeypatch):
    """Garante que a API serializa corretamente a resposta do componente RAG."""
    monkeypatch.setattr(
        main,
        "responder",
        lambda question: {"resposta": "Resposta de teste.", "fontes": ["fonte.txt"]},
    )
    response = client.post("/chat", json={"question": "Quantos acidentes ocorreram na BR-101?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Resposta de teste.", "sources": ["fonte.txt"]}


def test_chat_llm_timeout(monkeypatch):
    def timeout(question):
        raise main.LLMTimeoutError("Tempo limite excedido.")

    monkeypatch.setattr(main, "responder", timeout)
    response = client.post("/chat", json={"question": "Qual o risco de acidentes?"})
    assert response.status_code == 504
    assert response.json()["detail"] == "Tempo limite excedido."


def test_chat_rejects_invalid_rag_response(monkeypatch):
    monkeypatch.setattr(main, "responder", lambda question: {"resposta": None, "fontes": []})
    response = client.post("/chat", json={"question": "Qual o risco de acidentes?"})
    assert response.status_code == 502


def test_chat_rejects_empty_answer_or_invalid_sources(monkeypatch):
    monkeypatch.setattr(main, "responder", lambda question: {"resposta": "   ", "fontes": []})
    resp_empty = client.post("/chat", json={"question": "Qual o risco de acidentes?"})
    assert resp_empty.status_code == 502

    monkeypatch.setattr(main, "responder", lambda question: {"resposta": "ok", "fontes": [123]})
    resp_bad_src = client.post("/chat", json={"question": "Qual o risco de acidentes?"})
    assert resp_bad_src.status_code == 502


def test_chat_prompt_validation_error_returns_400(monkeypatch):
    def invalid_prompt(question):
        raise main.PromptValidationError("O prompt excede o limite de caracteres.")

    monkeypatch.setattr(main, "responder", invalid_prompt)
    response = client.post("/chat", json={"question": "Pergunta válida"})
    assert response.status_code == 400
    assert "excede o limite" in response.json()["detail"]


def test_lifespan_defers_rag_loading_by_default(monkeypatch):
    monkeypatch.delenv("RAG_PRELOAD", raising=False)
    monkeypatch.setattr(
        main,
        "_get_pipeline",
        lambda: (_ for _ in ()).throw(AssertionError("RAG must not preload")),
    )

    async def run_lifespan():
        async with main.lifespan(main.app):
            pass

    asyncio.run(run_lifespan())


def test_chat_whitespace_only_question():
    """Bloqueia pergunta contendo apenas espaços em branco (422)."""
    response = client.post("/chat", json={"question": "     "})
    assert response.status_code == 422


def test_chat_question_too_long():
    """Bloqueia pergunta que excede o limite de 500 caracteres (422)."""
    response = client.post("/chat", json={"question": "a" * 501})
    assert response.status_code == 422


def test_chat_runtime_error_returns_502(monkeypatch):
    """Garante que falhas de execução do componente de IA retornem 502."""
    def fail(question):
        raise RuntimeError("Falha simulada na API Groq")

    monkeypatch.setattr(main, "responder", fail)
    response = client.post("/chat", json={"question": "Quantos acidentes na BR-101?"})
    assert response.status_code == 502
    assert "Falha simulada na API Groq" in response.json()["detail"]


def test_chat_unexpected_error_returns_500_without_leaking_details(monkeypatch):
    """Garante que exceções inesperadas retornem 500 sem vazar stack trace ou mensagem interna."""
    def crash(question):
        raise ValueError("segredo_interno_stacktrace")

    monkeypatch.setattr(main, "responder", crash)
    response = client.post("/chat", json={"question": "Quantos acidentes na BR-101?"})
    assert response.status_code == 500
    assert "segredo_interno_stacktrace" not in response.text


def test_normalize_origin():
    assert main._normalize_origin("*") == "*"
    assert main._normalize_origin("https://app.onrender.com/") == "https://app.onrender.com"
    assert main._normalize_origin("app.onrender.com") == "https://app.onrender.com"
