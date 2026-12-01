# Model Card: Modelo de Risco de Acidente Grave/Fatal

> Arquivo gerado automaticamente por `python -m ml.train_risk_model`. Não edite manualmente.

## Uso pretendido
Apoio exploratório para gestores e analistas de segurança viária: estimar, para um
cenário (horário, condição climática e tipo de pista), a propensão relativa de um
acidente **já ocorrido** nessas condições resultar em vítimas graves ou fatais.
**Não** prevê a probabilidade de ocorrer um acidente e **não** substitui análise
técnica ou decisões operacionais da PRF.

## Dados e alvo
- **Fonte:** dados abertos da PRF no Espírito Santo (`data/prf_es_clean.csv`,
  SHA-256 `f271084327ae45a3…`).
- **Período:** 2022-01-01 a 2026-03-31
  (10127 registros; treino 8101 / teste 2026, divisão estratificada 80/20).
- **Alvo:** `risco_alto = 1 se mortos > 0 ou feridos_graves > 0` — prevalência real de **32.7%**.
- **Features (12 colunas):** `hora_inteira`, `condicao_metereologica` e `tipo_pista`
  (one-hot com `drop_first=False`, 100% compatíveis com o simulador do frontend).
- **Exclusões por vazamento:** `causa_acidente` e `tipo_acidente` (apurados após o sinistro).

## Seleção do modelo (validação cruzada estratificada, 5 folds no treino)
| Modelo | PR-AUC (média ± dp) | ROC-AUC (média) |
|---|---:|---:|
| random_forest | 0.3691 ± 0.0114 | 0.5457 |
| gradient_boosting | 0.3655 ± 0.0074 | 0.5425 |
| xgboost | 0.3659 ± 0.0046 | 0.5418 |

Modelo selecionado: **random_forest** (maior PR-AUC médio em validação cruzada, preservando compatibilidade com `predict`, `predict_proba` e `feature_importances_`).

## Desempenho no conjunto de teste (20% hold-out)
| Métrica | Valor |
|---|---:|
| ROC-AUC | 0.5357 |
| PR-AUC | 0.3578 (baseline aleatório ≈ 0.3268) |
| Brier score | 0.2490 |
| Limiar de decisão (`predict`) | 0.50 |
| Precisão (classe 1) | 0.3291 |
| Recall (classe 1) | 0.5030 |
| F1-score (classe 1) | 0.3978 |

Matriz de confusão (teste): VN=685, FP=679, FN=329, VP=333.

## Principais importâncias de features (top 10)
| Coluna | Importância |
|---|---:|
| hora_inteira | 0.6120 |
| tipo_pista_Simples | 0.1529 |
| tipo_pista_Dupla | 0.0735 |
| tipo_pista_Múltipla | 0.0568 |
| condicao_metereologica_Chuva | 0.0245 |
| condicao_metereologica_Nublado | 0.0228 |
| condicao_metereologica_Céu Claro | 0.0205 |
| condicao_metereologica_Sol | 0.0199 |
| condicao_metereologica_Garoa/Chuvisco | 0.0149 |
| condicao_metereologica_Ignorado | 0.0019 |

## Limitações, viés e riscos
- **Poder preditivo modesto:** horário, clima e tipo de pista explicam apenas parte
  da gravidade; fatores determinantes (velocidade, tipo de veículo, uso de cinto,
  álcool, geometria exata do trecho) não estão disponíveis na simulação pré-acidente.
- **Viés de cobertura:** a base cobre apenas rodovias federais do ES registradas pela
  PRF (predominância da BR-101) e pode sofrer subnotificação em sinistros sem vítimas.
- **Uso inadequado:** o resultado do simulador é indicativo e não deve fundamentar
  autuações, alocação exclusiva de viaturas ou conclusões causais.
- **Reprodutibilidade:** treinado com scikit-learn `1.9.1`;
  retreinar sempre que a base ou as bibliotecas forem atualizadas.
