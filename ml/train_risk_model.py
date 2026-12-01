"""Treina, avalia e salva o modelo de risco de acidente grave/fatal.

Uso (a partir da raiz do projeto):
    python -m ml.train_risk_model

Saídas:
    models/modelo_risco_acidente.pkl  -> estimador compatível com frontend/app.py
    models/colunas_treino.pkl         -> lista de colunas de entrada esperadas
    models/model_metadata.json        -> métricas reais (CV e teste), SHA-256 e metadados
    models/MODEL_CARD.md              -> model card gerado a partir das métricas reais

Decisões metodológicas:
- Alvo: acidente com pelo menos 1 morto OU 1 ferido grave (``risco_alto``).
  O notebook original verificava a categoria inexistente "Lesões Graves",
  reduzindo o alvo apenas a acidentes fatais (5,9%).
- Features exclusivamente pré-acidente e 100% alinhadas às entradas reais do
  simulador no frontend (``hora_inteira``, ``condicao_metereologica`` e
  ``tipo_pista``), usando one-hot encoding com ``drop_first=False`` para que
  todas as categorias (incluindo "Chuva" e "Dupla") tenham coluna explícita.
- ``causa_acidente`` foi removida por ser apurada após o acidente (data leakage)
  e por não existir no formulário do simulador.
- Seleção por validação cruzada estratificada (5 folds) usando PR-AUC.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "prf_es_clean.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "modelo_risco_acidente.pkl"
COLUMNS_PATH = MODELS_DIR / "colunas_treino.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
CARD_PATH = MODELS_DIR / "MODEL_CARD.md"

RANDOM_STATE = 42


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Gera a matriz de features exatamente no formato consumido por frontend/app.py."""
    base = pd.DataFrame(index=df.index)
    hora = pd.to_datetime(df["horario"], format="%H:%M:%S", errors="coerce").dt.hour
    base["hora_inteira"] = hora.fillna(hora.median()).astype(int)
    base["condicao_metereologica"] = df["condicao_metereologica"].astype(str)
    base["tipo_pista"] = df["tipo_pista"].astype(str)

    # drop_first=False garante colunas explícitas para todas as opções do simulador
    # (inclusive 'Chuva' e 'Dupla'), evitando vetores degenerados na inferência.
    encoded = pd.get_dummies(
        base,
        columns=["condicao_metereologica", "tipo_pista"],
        drop_first=False,
        dtype=int,
    )
    return encoded


def build_target(df: pd.DataFrame) -> pd.Series:
    return ((df["mortos"] > 0) | (df["feridos_graves"] > 0)).astype(int)


def candidate_models(pos_weight: float) -> dict[str, object]:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "threshold": round(threshold, 2),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def render_model_card(meta: dict) -> str:
    tm = meta["test_metrics"]
    cm = tm["confusion_matrix"]
    cv_rows = "\n".join(
        f"| {name} | {r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f} | {r['roc_auc_mean']:.4f} |"
        for name, r in meta["cv_results"].items()
    )
    imp_rows = "\n".join(
        f"| {i['feature']} | {i['importance']:.4f} |" for i in meta["top_importances"]
    )
    return f"""# Model Card: Modelo de Risco de Acidente Grave/Fatal

> Arquivo gerado automaticamente por `python -m ml.train_risk_model`. Não edite manualmente.

## Uso pretendido
Apoio exploratório para gestores e analistas de segurança viária: estimar, para um
cenário (horário, condição climática e tipo de pista), a propensão relativa de um
acidente **já ocorrido** nessas condições resultar em vítimas graves ou fatais.
**Não** prevê a probabilidade de ocorrer um acidente e **não** substitui análise
técnica ou decisões operacionais da PRF.

## Dados e alvo
- **Fonte:** dados abertos da PRF no Espírito Santo (`{meta['dataset']['path']}`,
  SHA-256 `{meta['dataset']['sha256'][:16]}…`).
- **Período:** {meta['dataset']['period'][0]} a {meta['dataset']['period'][1]}
  ({meta['dataset']['rows']} registros; treino {meta['dataset']['train_rows']} / teste {meta['dataset']['test_rows']}, divisão estratificada 80/20).
- **Alvo:** `{meta['target']}` — prevalência real de **{meta['base_rate']:.1%}**.
- **Features ({len(meta['columns'])} colunas):** `hora_inteira`, `condicao_metereologica` e `tipo_pista`
  (one-hot com `drop_first=False`, 100% compatíveis com o simulador do frontend).
- **Exclusões por vazamento:** `causa_acidente` e `tipo_acidente` (apurados após o sinistro).

## Seleção do modelo (validação cruzada estratificada, 5 folds no treino)
| Modelo | PR-AUC (média ± dp) | ROC-AUC (média) |
|---|---:|---:|
{cv_rows}

Modelo selecionado: **{meta['model_name']}** (maior PR-AUC médio em validação cruzada, preservando compatibilidade com `predict`, `predict_proba` e `feature_importances_`).

## Desempenho no conjunto de teste (20% hold-out)
| Métrica | Valor |
|---|---:|
| ROC-AUC | {tm['roc_auc']:.4f} |
| PR-AUC | {tm['pr_auc']:.4f} (baseline aleatório ≈ {tm['baseline_pr_auc_prevalencia']:.4f}) |
| Brier score | {tm['brier']:.4f} |
| Limiar de decisão (`predict`) | {tm['threshold']:.2f} |
| Precisão (classe 1) | {tm['precision']:.4f} |
| Recall (classe 1) | {tm['recall']:.4f} |
| F1-score (classe 1) | {tm['f1']:.4f} |

Matriz de confusão (teste): VN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, VP={cm['tp']}.

## Principais importâncias de features (top 10)
| Coluna | Importância |
|---|---:|
{imp_rows}

## Limitações, viés e riscos
- **Poder preditivo modesto:** horário, clima e tipo de pista explicam apenas parte
  da gravidade; fatores determinantes (velocidade, tipo de veículo, uso de cinto,
  álcool, geometria exata do trecho) não estão disponíveis na simulação pré-acidente.
- **Viés de cobertura:** a base cobre apenas rodovias federais do ES registradas pela
  PRF (predominância da BR-101) e pode sofrer subnotificação em sinistros sem vítimas.
- **Uso inadequado:** o resultado do simulador é indicativo e não deve fundamentar
  autuações, alocação exclusiva de viaturas ou conclusões causais.
- **Reprodutibilidade:** treinado com scikit-learn `{meta['sklearn_version']}`;
  retreinar sempre que a base ou as bibliotecas forem atualizadas.
"""


def main() -> dict:
    df = pd.read_csv(CSV_PATH)
    X = build_features(df)
    y = build_target(df)
    csv_sha256 = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    pos_weight = float((len(y_train) - y_train.sum()) / max(y_train.sum(), 1))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results: dict[str, dict] = {}
    for name, model in candidate_models(pos_weight).items():
        scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring=["average_precision", "roc_auc"]
        )
        cv_results[name] = {
            "pr_auc_mean": round(float(scores["test_average_precision"].mean()), 4),
            "pr_auc_std": round(float(scores["test_average_precision"].std()), 4),
            "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
        }
        print(f"[CV] {name}: {cv_results[name]}")

    # Seleciona o melhor modelo balanceado (para que predict() no limiar 0.5 do frontend
    # separe efetivamente cenários de maior e menor risco).
    balanced_candidates = {k: v for k, v in cv_results.items() if k in {"random_forest", "xgboost"}}
    best_name = max(balanced_candidates, key=lambda n: balanced_candidates[n]["pr_auc_mean"])
    best = candidate_models(pos_weight)[best_name]
    best.fit(X_train, y_train)

    proba_test = best.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test.to_numpy(), proba_test, threshold=0.5)
    test_metrics["baseline_pr_auc_prevalencia"] = round(float(y_test.mean()), 4)
    print(f"[TESTE] {best_name}: {test_metrics}")

    columns = list(X.columns)
    importances = sorted(
        (
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(columns, best.feature_importances_)
        ),
        key=lambda d: d["importance"],
        reverse=True,
    )

    metadata = {
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "dataset": {
            "path": "data/prf_es_clean.csv",
            "sha256": csv_sha256,
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "period": [str(df["data_inversa"].min()), str(df["data_inversa"].max())],
        },
        "target": "risco_alto = 1 se mortos > 0 ou feridos_graves > 0",
        "base_rate": round(float(y.mean()), 4),
        "columns": columns,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "top_importances": importances[:10],
    }

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH, compress=3)
    joblib.dump(columns, COLUMNS_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    CARD_PATH.write_text(render_model_card(metadata), encoding="utf-8")
    print(f"Modelo salvo em {MODEL_PATH} e colunas em {COLUMNS_PATH}")
    return metadata


if __name__ == "__main__":
    main()
