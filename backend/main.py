from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .llm import LLMTimeoutError, PromptValidationError
from .rag import _get_pipeline, answer as responder

load_dotenv()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("backend")


# ---------------------------------------------------------------------------
# Modelos Pydantic
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Pergunta em linguagem natural sobre acidentes rodoviários ou normas de trânsito.",
        examples=["Quantos acidentes fatais ocorreram no Espírito Santo em 2023?"],
    )

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("A pergunta não pode ser vazia.")
        return v


class ChatResponse(BaseModel):
    answer: str = Field(..., description="Resposta gerada pela IA com base nos dados recuperados.")
    sources: List[str] = Field(
        default_factory=list,
        description="Trechos ou documentos que serviram de base para a resposta.",
    )


class HealthResponse(BaseModel):
    status: str = Field(default="ok", description="Estado da API.")


# ---------------------------------------------------------------------------
# Aplicação e Carregamento Antecipado (Startup)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("RAG_PRELOAD", "false").lower() in {"1", "true", "yes"}:
        logger.info("Iniciando carregamento antecipado do pipeline RAG...")
        _get_pipeline()
        logger.info("Pipeline RAG carregado e pronto para consultas.")
    else:
        logger.info("Carregamento do RAG adiado até a primeira consulta.")
    yield


app = FastAPI(
    title="Assistente de Acidentes Rodoviários",
    description=(
        "Backend do assistente conversacional baseado em RAG + Groq. "
        "Recebe perguntas em linguagem natural e responde com base nos dados "
        "de acidentes da PRF-ES e nas normas do Código de Trânsito Brasileiro."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _normalize_origin(origin: str) -> str:
    origin = origin.strip().rstrip("/")
    if origin == "*" or "://" in origin:
        return origin
    return f"https://{origin}"


cors_origins = [
    _normalize_origin(origin)
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
] or ["*"]

# Credenciais só são habilitadas quando a origem é explícita (evita wildcard + credentials).
allow_credentials = "*" not in cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Infraestrutura"],
    summary="Verificação de saúde",
    description="Retorna se a API está funcionando.",
)
def health() -> HealthResponse:
    return HealthResponse()


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Inteligência Artificial"],
    summary="Consulta em linguagem natural",
    description=(
        "Recebe uma pergunta em linguagem natural, aciona o pipeline RAG + LLM "
        "e devolve a resposta junto com as fontes utilizadas."
    ),
    responses={
        400: {"description": "Prompt inválido ou acima do limite permitido."},
        422: {"description": "Pergunta ausente, vazia ou acima de 500 caracteres."},
        502: {"description": "Falha no componente de IA ou resposta vazia."},
        504: {"description": "A consulta à API do modelo excedeu o tempo limite."},
    },
)
def chat(payload: ChatRequest) -> ChatResponse:
    started_at = time.monotonic()
    try:
        result = responder(payload.question)
        if not isinstance(result, dict):
            raise RuntimeError("O componente RAG retornou um formato inválido.")

        answer_text = result.get("resposta")
        sources = result.get("fontes", [])
        if not isinstance(answer_text, str) or not isinstance(sources, list):
            raise RuntimeError("O componente RAG retornou um formato inválido.")
        if not all(isinstance(source, str) for source in sources):
            raise RuntimeError("O componente RAG retornou fontes em formato inválido.")
        answer_text = answer_text.strip()
    except PromptValidationError as exc:
        logger.warning("Prompt rejeitado em /chat: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMTimeoutError as exc:
        logger.warning("Tempo limite excedido ao processar /chat: %s", exc)
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Falha ao processar /chat")
        raise HTTPException(status_code=502, detail=f"Erro no componente de IA: {exc}") from exc
    except Exception as exc:
        logger.exception("Erro inesperado em /chat")
        raise HTTPException(status_code=500, detail="Erro interno ao processar a pergunta.") from exc

    if not answer_text:
        raise HTTPException(
            status_code=502,
            detail="O componente de IA retornou uma resposta vazia.",
        )

    elapsed_ms = (time.monotonic() - started_at) * 1000
    logger.info("/chat processado em %.1f ms (fontes=%d)", elapsed_ms, len(sources))
    return ChatResponse(answer=answer_text, sources=sources)


# ---------------------------------------------------------------------------
# Execução direta: python -m backend.main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )
