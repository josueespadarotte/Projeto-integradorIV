import json
import logging
import os
import time
from typing import Any, Callable

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)

logger = logging.getLogger("backend.llm")

# Carrega as variáveis do arquivo .env (se existir).
load_dotenv()

# Configuração
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "").strip()
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "1024"))
REQUEST_TIMEOUT = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30.0"))

_client: Groq | None = None


class ToolCallError(RuntimeError):
    """Erro retornado pela API Groq durante o protocolo de Function Calling."""


def _call_chat_completion(
    client: Groq,
    *,
    max_retries: int = 3,
    is_tool_call: bool = False,
    **kwargs: Any,
) -> Any:
    """Executa client.chat.completions.create com retry para rate limit e tratamento de erros."""
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(**kwargs)

            usage = getattr(completion, "usage", None)
            if usage:
                logger.info(
                    "Uso de tokens -> Prompt: %d | Resposta: %d | Total: %d",
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.total_tokens,
                )
            return completion

        except RateLimitError as e:
            fallback = os.getenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL).strip()
            current_model = kwargs.get("model")
            if attempt < max_retries - 1:
                retry_after = None
                resp = getattr(e, "response", None)
                headers = getattr(resp, "headers", None)
                if headers and headers.get("retry-after"):
                    try:
                        retry_after = float(headers["retry-after"])
                    except (TypeError, ValueError):
                        retry_after = None

                # Se a janela de espera da Groq for grande (>15s) e houver modelo reserva, troca imediatamente
                if retry_after is not None and retry_after > 15 and fallback and current_model != fallback:
                    logger.warning(
                        "Rate limit alto (%.1fs) em '%s'. Alternando para modelo fallback '%s'.",
                        retry_after,
                        current_model,
                        fallback,
                    )
                    kwargs["model"] = fallback
                    continue

                wait_time = (
                    min(retry_after, 10.0)
                    if retry_after is not None and retry_after > 0
                    else (attempt + 1) * 2
                )
                logger.warning(
                    "Rate limit atingido no Groq. Tentando novamente em %s segundos...",
                    wait_time,
                )
                time.sleep(wait_time)
            elif fallback and current_model != fallback:
                logger.warning(
                    "Rate limit esgotado em '%s'. Tentando última chamada com modelo fallback '%s'.",
                    current_model,
                    fallback,
                )
                fallback_kwargs = {**kwargs, "model": fallback}
                try:
                    return client.chat.completions.create(**fallback_kwargs)
                except RateLimitError as fallback_err:
                    logger.error("Fallback '%s' também atingiu rate limit.", fallback)
                    raise RuntimeError("Muitas requisições à API. Tente novamente mais tarde.") from fallback_err
            else:
                logger.error("Falha após %d tentativas devido a rate limit.", max_retries)
                raise RuntimeError("Muitas requisições à API. Tente novamente mais tarde.") from e

        except AuthenticationError as e:
            raise RuntimeError("Chave da API Groq inválida ou sem permissão (GROQ_API_KEY).") from e

        except APIConnectionError as e:  # inclui timeout
            raise RuntimeError("Não foi possível conectar à API da Groq (conexão ou timeout).") from e

        except BadRequestError as e:
            logger.warning("Requisição rejeitada pela API do Groq: %s", e)
            if is_tool_call:
                raise ToolCallError(f"Falha no protocolo de Function Calling: {e}") from e
            raise RuntimeError("Falha ao consultar o modelo de linguagem.") from e

        except Exception as e:
            logger.exception("Falha ao chamar a API do Groq.")
            raise RuntimeError("Falha ao consultar o modelo de linguagem.") from e

    return None


def _get_client() -> Groq:
    """Retorna o cliente Groq, criando-o na primeira chamada."""
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "A variável de ambiente GROQ_API_KEY não foi encontrada. "
            "Adicione-a ao arquivo .env na raiz do projeto."
        )

    _client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT, max_retries=0)
    logger.info("Cliente Groq inicializado com sucesso.")
    return _client


# ---------------------------------------------------------------------------
# Função pública usada pelo rag.py
# ---------------------------------------------------------------------------
def generate_response(
    prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_retries: int = 3,
) -> str:
    """
    Envia o prompt para o modelo do Groq e retorna o texto da resposta.
    Implementa retry (espera) em caso de rate limit.
    """
    if not prompt or not prompt.strip():
        return ""

    client = _get_client()
    completion = _call_chat_completion(
        client,
        max_retries=max_retries,
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Você é um assistente especializado na análise de "
                    "acidentes viários registrados na base de dados da PRF-ES. "
                    "Responda sempre em português do Brasil, de forma "
                    "clara e objetiva, com base apenas nos dados fornecidos."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if completion is None:
        return ""
    response_text = completion.choices[0].message.content or ""
    return response_text.strip()


def generate_with_tools(
    question: str,
    tools: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], tuple[dict[str, Any], list[str]]],
    system_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_retries: int = 3,
    max_iterations: int = 4,
) -> dict[str, Any]:
    """Executa o loop de Function Calling (Groq) acionando tools locais até sintetizar a resposta."""
    if not question or not question.strip():
        return {"answer": "", "sources": [], "tool_calls": []}

    client = _get_client()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question.strip()},
    ]
    sources: list[str] = []
    executed_calls: list[dict[str, Any]] = []

    for _ in range(max_iterations):
        completion = _call_chat_completion(
            client,
            max_retries=max_retries,
            is_tool_call=True,
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if completion is None:
            return {"answer": "", "sources": sources, "tool_calls": executed_calls}

        msg = completion.choices[0].message
        raw_tool_calls = getattr(msg, "tool_calls", None) or []

        if not raw_tool_calls:
            return {
                "answer": (msg.content or "").strip(),
                "sources": sources,
                "tool_calls": executed_calls,
            }

        assistant_calls: list[dict[str, Any]] = []
        for tc in raw_tool_calls:
            assistant_calls.append(
                {
                    "id": tc.id,
                    "type": getattr(tc, "type", "function") or "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
            )
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": assistant_calls,
            }
        )

        for tc in raw_tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                result_payload: dict[str, Any] = {
                    "erro": f"Argumentos JSON inválidos para '{fn_name}': {exc}"
                }
                tool_sources: list[str] = []
                executed_calls.append({"name": fn_name, "arguments": raw_args})
            else:
                logger.info("Executando tool '%s' com args=%s", fn_name, parsed_args)
                result_payload, tool_sources = tool_executor(fn_name, parsed_args)
                executed_calls.append({"name": fn_name, "arguments": parsed_args})

            for src in tool_sources:
                if src not in sources:
                    sources.append(src)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": fn_name,
                    "content": json.dumps(result_payload, ensure_ascii=False, separators=(",", ":")),
                }
            )

    # Limite de iterações atingido: solicita síntese final usando os dados já coletados
    final_completion = _call_chat_completion(
        client,
        max_retries=max_retries,
        is_tool_call=True,
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="none",
        temperature=temperature,
        max_tokens=max_tokens,
    )
    final_text = (
        (final_completion.choices[0].message.content or "").strip()
        if final_completion is not None
        else ""
    )
    return {"answer": final_text, "sources": sources, "tool_calls": executed_calls}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_prompt = (
        "Contexto:\n"
        "[Fonte: prf_es_clean.csv#linha_1]\n"
        "Acidente em 2023-05-10, na rodovia BR-101, km 45, "
        "município de Vitória. Mortos: 0, feridos leves: 2.\n\n"
        "Pergunta: Houve acidente na BR-101 em Vitória?\n\n"
        "Resposta (com citação de fontes):"
    )

    print("Prompt de teste enviado:\n", test_prompt)
    print("-" * 60)
    print("Resposta do modelo:\n")
    print(generate_response(test_prompt))