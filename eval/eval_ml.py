"""Avaliação REAL (EVAL) do modelo de ML de predição de risco de acidentes.

Avalia:
1. O modelo persistido em models/modelo_risco_acidente.pkl (RandomForestClassifier)
   reproduzindo fielmente o pré-processamento e split de notebooks/03_modelagem.ipynb.
2. Comparação com XGBClassifier (também treinado em notebooks/03_modelagem.ipynb)
   no mesmo conjunto de teste, preservando integralmente os artefatos salvos.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from eval.metrics import compute_ml_metrics

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "prf_es_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "modelo_risco_acidente.pkl"
COLS_PATH = BASE_DIR / "models" / "colunas_treino.pkl"

FEATURES = ["condicao_metereologica", "fase_dia", "tipo_pista", "causa_acidente"]


def _prepare_dataset(csv_path: Path, expected_columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Reproduz o pré-processamento de notebooks/03_modelagem.ipynb alinhado às colunas salvas."""
    df = pd.read_csv(csv_path)
    y = df["classificacao_acidente"].isin(["Com Vítimas Fatais", "Lesões Graves"]).astype(int)
    X_encoded = pd.get_dummies(df[FEATURES], drop_first=True)
    # Garante alinhamento exato com models/colunas_treino.pkl
    X_aligned = X_encoded.reindex(columns=expected_columns, fill_value=0)
    return X_aligned, y


def run_ml_eval(
    csv_path: Path = CSV_PATH,
    model_path: Path = MODEL_PATH,
    cols_path: Path = COLS_PATH,
) -> dict[str, Any]:
    """Executa avaliação real do modelo salvo (RandomForest) e baseline XGBoost."""
    if not csv_path.exists() or not model_path.exists() or not cols_path.exists():
        return {
            "status": "skipped_missing_artifacts",
            "reason": "Verifique data/prf_es_clean.csv, models/modelo_risco_acidente.pkl e models/colunas_treino.pkl.",
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        saved_model = joblib.load(model_path)
        colunas_treino = joblib.load(cols_path)

    X, y = _prepare_dataset(csv_path, colunas_treino)

    # Split idêntico ao notebook 03_modelagem.ipynb (80% treino / 20% teste, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1. Avaliação do modelo persistido (RandomForest)
    rf_pred = saved_model.predict(X_test)
    rf_proba = saved_model.predict_proba(X_test)[:, 1]
    rf_metrics = compute_ml_metrics(y_test, rf_pred, rf_proba)

    # Top 10 features mais importantes do modelo persistido
    top_features = (
        pd.DataFrame(
            {"feature": colunas_treino, "importance": saved_model.feature_importances_}
        )
        .sort_values("importance", ascending=False)
        .head(10)
        .to_dict(orient="records")
    )
    for item in top_features:
        item["importance"] = round(float(item["importance"]), 4)

    # 2. Avaliação comparativa com XGBoost (mesma configuração do notebook 03_modelagem.ipynb)
    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0
    xgb_model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    xgb_metrics = compute_ml_metrics(y_test, xgb_pred, xgb_proba)

    return {
        "status": "completed",
        "dataset": {
            "rows_total": int(len(X)),
            "features_count": int(X.shape[1]),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "split": "80/20 (random_state=42, conforme notebooks/03_modelagem.ipynb)",
            "positive_class_definition": "classificacao_acidente in ['Com Vítimas Fatais', 'Lesões Graves']",
            "positive_class_rate_total": round(float(y.mean()), 4),
        },
        "saved_model": {
            "artifact": str(model_path.relative_to(BASE_DIR)),
            "estimator": type(saved_model).__name__,
            "metrics": rf_metrics,
            "top_10_features": top_features,
        },
        "xgboost_comparison": {
            "estimator": "XGBClassifier",
            "scale_pos_weight": round(scale_pos_weight, 4),
            "metrics": xgb_metrics,
        },
    }


if __name__ == "__main__":
    result = run_ml_eval()
    print(json.dumps(result, indent=2, ensure_ascii=False))
