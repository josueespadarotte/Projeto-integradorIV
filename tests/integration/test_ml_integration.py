"""Testes de integração reais do modelo de ML de predição de risco (models/*.pkl)."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.integration

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "modelo_risco_acidente.pkl"
COLS_PATH = BASE_DIR / "models" / "colunas_treino.pkl"


def test_artefatos_ml_carregam_e_predizem_corretamente():
    assert MODEL_PATH.exists(), "Modelo treinado não encontrado em models/."
    assert COLS_PATH.exists(), "Arquivo de colunas de treino não encontrado em models/."

    modelo = joblib.load(MODEL_PATH)
    colunas = joblib.load(COLS_PATH)

    assert len(colunas) > 0
    assert hasattr(modelo, "predict")
    assert hasattr(modelo, "predict_proba")
    assert hasattr(modelo, "feature_importances_")
    assert len(modelo.feature_importances_) == len(colunas)

    entrada = pd.DataFrame(np.zeros((1, len(colunas)), dtype=int), columns=colunas)
    if "tipo_pista_Simples" in entrada.columns:
        entrada.loc[0, "tipo_pista_Simples"] = 1
    if "condicao_metereologica_Céu Claro" in entrada.columns:
        entrada.loc[0, "condicao_metereologica_Céu Claro"] = 1

    pred = int(modelo.predict(entrada)[0])
    proba = modelo.predict_proba(entrada)[0]

    assert pred in (0, 1)
    assert len(proba) == 2
    assert pytest.approx(float(proba.sum()), abs=1e-6) == 1.0
