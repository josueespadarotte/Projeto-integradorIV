"""Testes unitários do contrato de inferência do modelo de predição de risco (ML)."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit


def _montar_entrada_risco(colunas_treino: list[str], clima: str, pista: str, hora: int) -> pd.DataFrame:
    """Reproduz a montagem de vetor de features utilizada no simulador de risco (frontend/app.py)."""
    entrada = pd.DataFrame(columns=colunas_treino)
    entrada.loc[0] = 0
    if "hora_inteira" in entrada.columns:
        entrada.loc[0, "hora_inteira"] = hora
    col_clima = f"condicao_metereologica_{clima}"
    if col_clima in entrada.columns:
        entrada.loc[0, col_clima] = 1
    col_pista = f"tipo_pista_{pista}"
    if col_pista in entrada.columns:
        entrada.loc[0, col_pista] = 1
    return entrada


def test_montagem_entrada_alinhada_as_colunas_de_treino():
    colunas = [
        "condicao_metereologica_Céu Claro",
        "condicao_metereologica_Nublado",
        "tipo_pista_Simples",
        "tipo_pista_Múltipla",
    ]
    entrada = _montar_entrada_risco(colunas, clima="Nublado", pista="Simples", hora=22)

    assert list(entrada.columns) == colunas
    assert entrada.shape == (1, 4)
    assert entrada.loc[0, "condicao_metereologica_Nublado"] == 1
    assert entrada.loc[0, "condicao_metereologica_Céu Claro"] == 0
    assert entrada.loc[0, "tipo_pista_Simples"] == 1
    assert entrada.loc[0, "tipo_pista_Múltipla"] == 0


def test_predicao_com_modelo_mockado_retorna_classe_e_probabilidade():
    colunas = ["condicao_metereologica_Nublado", "tipo_pista_Simples"]
    modelo_mock = MagicMock()
    modelo_mock.predict.return_value = np.array([1])
    modelo_mock.predict_proba.return_value = np.array([[0.22, 0.78]])

    entrada = _montar_entrada_risco(colunas, clima="Nublado", pista="Simples", hora=20)
    pred = int(modelo_mock.predict(entrada)[0])
    proba = modelo_mock.predict_proba(entrada)[0]

    assert pred in (0, 1)
    assert pred == 1
    assert pytest.approx(float(proba.sum()), abs=1e-6) == 1.0
    assert 0.0 <= float(proba[1]) <= 1.0
    modelo_mock.predict.assert_called_once()
    modelo_mock.predict_proba.assert_called_once()
