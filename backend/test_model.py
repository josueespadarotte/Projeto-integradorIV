import json
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def test_ml_model_files_exist():
    """Garante que os artefatos de Machine Learning e metadados existem na pasta models/."""
    assert (MODELS_DIR / "modelo_risco_acidente.pkl").exists()
    assert (MODELS_DIR / "colunas_treino.pkl").exists()
    assert (MODELS_DIR / "model_metadata.json").exists()
    assert (MODELS_DIR / "MODEL_CARD.md").exists()


def test_ml_model_loads_and_predicts():
    """Valida carregamento dos .pkl e predição com entrada compatível."""
    modelo = joblib.load(MODELS_DIR / "modelo_risco_acidente.pkl")
    colunas = joblib.load(MODELS_DIR / "colunas_treino.pkl")

    assert isinstance(colunas, list)
    assert len(colunas) > 0
    assert len(modelo.feature_importances_) == len(colunas)

    entrada = pd.DataFrame(columns=colunas)
    entrada.loc[0] = 0

    pred = modelo.predict(entrada)
    assert len(pred) == 1
    assert int(pred[0]) in (0, 1)

    if hasattr(modelo, "predict_proba"):
        proba = modelo.predict_proba(entrada)
        assert proba.shape == (1, 2)
        assert 0.0 <= proba[0][1] <= 1.0


def test_ml_model_features_match_simulator_without_leakage():
    """Garante presença de hora/clima/pista completos e ausência de vazamento pós-acidente."""
    colunas = joblib.load(MODELS_DIR / "colunas_treino.pkl")

    assert "hora_inteira" in colunas
    assert "condicao_metereologica_Chuva" in colunas
    assert "tipo_pista_Dupla" in colunas
    assert "tipo_pista_Simples" in colunas
    assert not any(c.startswith("causa_acidente_") for c in colunas)


def test_ml_model_varies_predictions_across_scenarios():
    """Garante que o simulador responde a mudanças de clima, pista e horário produzindo 0 e 1."""
    modelo = joblib.load(MODELS_DIR / "modelo_risco_acidente.pkl")
    colunas = joblib.load(MODELS_DIR / "colunas_treino.pkl")

    classes = set()
    probs = set()
    for clima, pista, hora in [
        ("Nublado", "Múltipla", 12),
        ("Céu Claro", "Dupla", 14),
        ("Chuva", "Simples", 2),
        ("Chuva", "Simples", 22),
    ]:
        entrada = pd.DataFrame(columns=colunas)
        entrada.loc[0] = 0
        entrada.loc[0, "hora_inteira"] = hora
        entrada.loc[0, f"condicao_metereologica_{clima}"] = 1
        entrada.loc[0, f"tipo_pista_{pista}"] = 1
        classes.add(int(modelo.predict(entrada)[0]))
        probs.add(round(float(modelo.predict_proba(entrada)[0][1]), 4))

    assert classes == {0, 1}
    assert len(probs) >= 3


def test_ml_model_metadata_records_valid_metrics():
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    tm = meta["test_metrics"]
    assert tm["pr_auc"] > tm["baseline_pr_auc_prevalencia"]
    assert tm["roc_auc"] > 0.5
    assert sum(tm["confusion_matrix"].values()) == meta["dataset"]["test_rows"]
