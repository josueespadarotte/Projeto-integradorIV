"""Fixtures reutilizáveis e isolamento de dependências de IA para a suíte de testes."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import llm, main, rag


# ---------------------------------------------------------------------------
# Fakes leves e determinísticos para SentenceTransformer e FAISS
# ---------------------------------------------------------------------------
class FakeSentenceTransformer:
    """Stub determinístico de SentenceTransformer para testes unitários offline.

    Gera embeddings L2-normalizados baseados em hashing de tokens, sem carregar
    pesos neurais nem acessar rede/HuggingFace.
    """

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.encode_calls: list[dict[str, Any]] = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        norm = unicodedata.normalize("NFKD", str(text))
        norm = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
        return re.findall(r"[a-z0-9]+", norm)

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        self.encode_calls.append(
            {
                "texts": list(texts),
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        vectors = np.zeros((len(texts), self.dim), dtype="float32")
        for row_idx, text in enumerate(texts):
            tokens = self._tokenize(text)
            if not tokens:
                vectors[row_idx, 0] = 1.0
                continue
            for token in tokens:
                digest = hashlib.md5(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[row_idx, bucket] += sign
            if normalize_embeddings:
                norm = float(np.linalg.norm(vectors[row_idx]))
                if norm > 0:
                    vectors[row_idx] /= norm
                else:
                    vectors[row_idx, 0] = 1.0
        return vectors


class FakeFaissIndex:
    """Índice vetorial leve em memória com a mesma interface usada pelo backend/rag.py."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.empty((0, dim), dtype="float32")
        self.search_calls: list[dict[str, Any]] = []

    @property
    def ntotal(self) -> int:
        return int(self._vectors.shape[0])

    def add(self, embeddings: np.ndarray) -> None:
        arr = np.asarray(embeddings, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self._vectors = np.vstack([self._vectors, arr]) if self.ntotal else arr.copy()

    def search(self, query_embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_embeddings, dtype="float32")
        self.search_calls.append({"k": k, "query_shape": q.shape})
        if self.ntotal == 0 or k <= 0:
            scores = np.full((q.shape[0], max(k, 0)), -1.0, dtype="float32")
            indices = np.full((q.shape[0], max(k, 0)), -1, dtype="int64")
            return scores, indices

        sims = q @ self._vectors.T
        order = np.argsort(-sims, axis=1)
        k_eff = min(k, self.ntotal)

        scores = np.full((q.shape[0], k), -1.0, dtype="float32")
        indices = np.full((q.shape[0], k), -1, dtype="int64")
        for row in range(q.shape[0]):
            top_idx = order[row, :k_eff]
            indices[row, :k_eff] = top_idx
            scores[row, :k_eff] = sims[row, top_idx]
        return scores, indices


# ---------------------------------------------------------------------------
# Isolamento automático entre testes
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def reset_backend_singletons():
    """Garante isolamento total resetando caches/singletons globais antes e depois de cada teste."""
    rag._pipeline = None
    rag._df_cache = None
    llm._client = None
    yield
    rag._pipeline = None
    rag._df_cache = None
    llm._client = None


@pytest.fixture(autouse=True)
def guard_external_ai_in_unit_tests(request, monkeypatch):
    """Impede chamadas reais à API Groq e carregamento do SentenceTransformer em testes unitários.

    Testes marcados com @pytest.mark.integration ou @pytest.mark.eval ficam livres para
    acionar os componentes reais quando explicitamente solicitados.
    """
    is_real_test = (
        request.node.get_closest_marker("integration") is not None
        or request.node.get_closest_marker("eval") is not None
    )
    if is_real_test:
        return

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def _blocked_groq(*args, **kwargs):
        raise AssertionError(
            "Tentativa de instanciar cliente Groq real durante teste unitário! "
            "Use a fixture mock_groq_client ou monkeypatch."
        )

    def _blocked_load_model():
        raise AssertionError(
            "Tentativa de carregar SentenceTransformer real durante teste unitário! "
            "Use a fixture mock_sentence_transformer ou mock_rag_env."
        )

    monkeypatch.setattr(llm, "Groq", _blocked_groq)
    monkeypatch.setattr(rag, "_load_model", _blocked_load_model)


# ---------------------------------------------------------------------------
# Dados sintéticos de referência para testes unitários
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_accidents_df() -> pd.DataFrame:
    """Pequeno conjunto determinístico compatível com o esquema de data/prf_es_clean.csv."""
    return pd.DataFrame(
        [
            {
                "data_inversa": "2022-03-15",
                "dia_semana": "terça-feira",
                "horario": "08:30:00",
                "uf": "ES",
                "br": 101,
                "km": 265.0,
                "municipio": "SERRA",
                "causa_acidente": "Velocidade Incompatível",
                "tipo_acidente": "Colisão traseira",
                "classificacao_acidente": "Com Vítimas Fatais",
                "fase_dia": "Pleno dia",
                "condicao_metereologica": "Chuva",
                "tipo_pista": "Dupla",
                "mortos": 1,
                "feridos_leves": 1,
                "feridos_graves": 0,
            },
            {
                "data_inversa": "2023-07-20",
                "dia_semana": "quinta-feira",
                "horario": "18:15:00",
                "uf": "ES",
                "br": 101,
                "km": 270.5,
                "municipio": "SERRA",
                "causa_acidente": "Velocidade Incompatível",
                "tipo_acidente": "Atropelamento de Pedestre",
                "classificacao_acidente": "Com Vítimas Fatais",
                "fase_dia": "Anoitecer",
                "condicao_metereologica": "Céu Claro",
                "tipo_pista": "Dupla",
                "mortos": 2,
                "feridos_leves": 0,
                "feridos_graves": 1,
            },
            {
                "data_inversa": "2023-11-05",
                "dia_semana": "domingo",
                "horario": "18:45:00",
                "uf": "ES",
                "br": 262,
                "km": 15.0,
                "municipio": "VIANA",
                "causa_acidente": "Ultrapassagem Indevida",
                "tipo_acidente": "Colisão frontal",
                "classificacao_acidente": "Com Vítimas Feridas",
                "fase_dia": "Plena Noite",
                "condicao_metereologica": "Nublado",
                "tipo_pista": "Simples",
                "mortos": 0,
                "feridos_leves": 2,
                "feridos_graves": 1,
            },
            {
                "data_inversa": "2024-01-12",
                "dia_semana": "sexta-feira",
                "horario": "14:20:00",
                "uf": "ES",
                "br": 101,
                "km": 140.0,
                "municipio": "LINHARES",
                "causa_acidente": "Ingestão de Álcool pelo Condutor",
                "tipo_acidente": "Capotamento",
                "classificacao_acidente": "Sem Vítimas",
                "fase_dia": "Pleno dia",
                "condicao_metereologica": "Céu Claro",
                "tipo_pista": "Simples",
                "mortos": 0,
                "feridos_leves": 0,
                "feridos_graves": 0,
            },
            {
                "data_inversa": "2024-09-02",
                "dia_semana": "segunda-feira",
                "horario": "18:10:00",
                "uf": "ES",
                "br": 101,
                "km": 68.0,
                "municipio": "SAO MATEUS",
                "causa_acidente": "Ausência de reação do condutor",
                "tipo_acidente": "Saída de leito carroçável",
                "classificacao_acidente": "Com Vítimas Feridas",
                "fase_dia": "Anoitecer",
                "condicao_metereologica": "Chuva",
                "tipo_pista": "Simples",
                "mortos": 0,
                "feridos_leves": 1,
                "feridos_graves": 0,
            },
            {
                "data_inversa": "2025-02-18",
                "dia_semana": "terça-feira",
                "horario": "07:05:00",
                "uf": "ES",
                "br": 262,
                "km": 42.0,
                "municipio": "DOMINGOS MARTINS",
                "causa_acidente": "Velocidade Incompatível",
                "tipo_acidente": "Tombamento",
                "classificacao_acidente": "Com Vítimas Feridas",
                "fase_dia": "Pleno dia",
                "condicao_metereologica": "Nevoeiro/Neblina",
                "tipo_pista": "Simples",
                "mortos": 0,
                "feridos_leves": 0,
                "feridos_graves": 2,
            },
        ]
    )


@pytest.fixture
def sample_csv_path(tmp_path: Path, sample_accidents_df: pd.DataFrame) -> Path:
    """Grava o DataFrame sintético em CSV temporário."""
    csv_file = tmp_path / "prf_es_clean.csv"
    sample_accidents_df.to_csv(csv_file, index=False)
    return csv_file


@pytest.fixture
def sample_norms_dir(tmp_path: Path) -> Path:
    """Cria diretório temporário com textos simulados de normas de trânsito."""
    norms_dir = tmp_path / "normas"
    norms_dir.mkdir(parents=True, exist_ok=True)
    (norms_dir / "ctb_velocidade.txt").write_text(
        "Art. 61 do CTB: Em rodovias de pista dupla sem sinalização, a velocidade máxima "
        "é de 110 km/h para automóveis e 90 km/h para os demais veículos.",
        encoding="utf-8",
    )
    (norms_dir / "ctb_alcool.txt").write_text(
        "Art. 165 do CTB: Dirigir sob a influência de álcool é infração gravíssima "
        "sujeita a multa e suspensão do direito de dirigir.",
        encoding="utf-8",
    )
    return norms_dir


# ---------------------------------------------------------------------------
# Fixtures de Mocks para Componentes de IA
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_sentence_transformer() -> FakeSentenceTransformer:
    """Instância determinística de embeddings sem modelo pesado."""
    return FakeSentenceTransformer(dim=32)


@pytest.fixture
def mock_groq_client(monkeypatch) -> MagicMock:
    """Mock completo do cliente Groq SDK sem chamadas de rede nem consumo de créditos."""
    client = MagicMock(name="MockGroqClient")
    message = MagicMock()
    message.content = "Resposta simulada pelo mock da API Groq."
    choice = MagicMock()
    choice.message = message
    usage = MagicMock()
    usage.prompt_tokens = 120
    usage.completion_tokens = 30
    usage.total_tokens = 150

    completion = MagicMock()
    completion.choices = [choice]
    completion.usage = usage
    client.chat.completions.create.return_value = completion

    monkeypatch.setattr(llm, "_client", client)
    return client


@pytest.fixture
def mock_llm_generate(monkeypatch) -> dict[str, Any]:
    """Substitui backend.rag.generate_response por um mock que registra os prompts enviados."""
    state: dict[str, Any] = {
        "prompts": [],
        "return_value": "Resposta gerada pelo mock do LLM com base no contexto.",
    }

    def _fake_generate(prompt: str, **kwargs: Any) -> str:
        state["prompts"].append(prompt)
        return state["return_value"]

    monkeypatch.setattr(rag, "generate_response", _fake_generate)
    return state


@pytest.fixture
def mock_rag_env(
    monkeypatch,
    sample_csv_path: Path,
    sample_norms_dir: Path,
    mock_sentence_transformer: FakeSentenceTransformer,
    mock_llm_generate: dict[str, Any],
) -> dict[str, Any]:
    """Configura um ambiente RAG completo e 100% isolado (CSV sintético, FakeEmbeddings, FakeFAISS, MockLLM)."""
    monkeypatch.setattr(rag, "CSV_ACCIDENTS", sample_csv_path)
    monkeypatch.setattr(rag, "NORMS_DIR", sample_norms_dir)

    docs = rag.load_documents()
    chunks = rag.chunk_documents(docs)
    embeddings = mock_sentence_transformer.encode(
        [c["texto"] for c in chunks],
        normalize_embeddings=True,
    )
    index = FakeFaissIndex(dim=embeddings.shape[1])
    index.add(embeddings)

    pipeline = {"model": mock_sentence_transformer, "chunks": chunks, "index": index}
    monkeypatch.setattr(rag, "_pipeline", pipeline)

    return {
        "pipeline": pipeline,
        "model": mock_sentence_transformer,
        "chunks": chunks,
        "index": index,
        "llm_state": mock_llm_generate,
        "csv_path": sample_csv_path,
    }


@pytest.fixture
def api_client(monkeypatch):
    """TestClient da API FastAPI com pipeline RAG e função responder totalmente mockados."""
    pipeline_mock = MagicMock(name="MockPipeline")
    responder_mock = MagicMock(
        name="MockResponder",
        return_value={
            "resposta": "Foram registrados 4 acidentes na BR-101 segundo o contexto.",
            "fontes": ["prf_es_clean.csv (estatísticas calculadas com pandas)"],
        },
    )

    monkeypatch.setattr(main, "_get_pipeline", pipeline_mock)
    monkeypatch.setattr(main, "responder", responder_mock)

    with TestClient(main.app) as client:
        client.pipeline_mock = pipeline_mock  # type: ignore[attr-defined]
        client.responder_mock = responder_mock  # type: ignore[attr-defined]
        yield client
