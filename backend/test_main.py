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