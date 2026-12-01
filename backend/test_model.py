from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def test_ml_model_files_exist():
    """Garante que os artefatos de Machine Learning existem na pasta models/."""
    assert (MODELS_DIR / "modelo_risco_acidente.pkl").exists()
    assert (MODELS_DIR / "colunas_treino.pkl").exists()


def test_ml_model_loads_and_predicts():
    """Valida carregamento dos .pkl e predição com entrada compatível."""
    modelo = joblib.load(MODELS_DIR / "modelo_risco_acidente.pkl")
    colunas = joblib.load(MODELS_DIR / "colunas_treino.pkl")

    assert isinstance(colunas, list)
    assert len(colunas) > 0

    entrada = pd.DataFrame(columns=colunas)
    entrada.loc[0] = 0

    pred = modelo.predict(entrada)
    assert len(pred) == 1
    assert int(pred[0]) in (0, 1)

    if hasattr(modelo, "predict_proba"):
        proba = modelo.predict_proba(entrada)
        assert proba.shape == (1, 2)
        assert 0.0 <= proba[0][1] <= 1.0