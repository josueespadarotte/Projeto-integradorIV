# Projeto Integrador IV --- Assistente de IA para Segurança Rodoviária

O **Assistente de IA para Segurança Rodoviária** é um projeto acadêmico desenvolvido no curso de Sistemas de Informação da FAESA. A proposta é evoluir um painel de análise de acidentes rodoviários para uma aplicação que combine visualização de dados, análise estatística e inteligência artificial generativa, facilitando a consulta de informações relacionadas à segurança nas rodovias do ES.

A solução tem como foco apoiar gestores, analistas e profissionais envolvidos na segurança viária, permitindo explorar dados e, como evolução do projeto, consultar informações por meio de linguagem natural.

## Demonstração

**Acesse a demonstração:** [Visualizar funcionamento da aplicação](https://youtu.be/2ykeDIMSSpA?is=ZrXmsX4XUnEJHecK)

> O link será disponibilizado após a publicação da demonstração.
> Enquanto isso, a aplicação pode ser executada localmente seguindo as
> instruções deste documento.

## Objetivos

### Objetivo geral

Desenvolver um assistente inteligente para apoiar a análise de acidentes rodoviários, facilitando a exploração de dados e a obtenção de informações relevantes para a segurança viária.

### Objetivos específicos

-   Disponibilizar visualizações e análises exploratórias de dados de acidentes rodoviários.
-   Facilitar a identificação de padrões e fatores associados aos acidentes.
-   Explorar modelos de aprendizado de máquina para análise e predição de risco.
-   Desenvolver uma interface acessível para consulta e interpretação das informações.
-   Investigar a utilização de IA generativa para responder perguntas em linguagem natural.
-   Avaliar a qualidade, a relevância e a confiabilidade das respostas geradas pela IA.

## Funcionalidades

O projeto reúne funcionalidades de análise de dados e prevê a evolução para uma interface conversacional com inteligência artificial.

- **Dashboard de acidentes**: Visualização e exploração de informações sobre acidentes rodoviários.
- **Mapa de calor**: Identificação visual de padrões e concentrações de ocorrências.
- **Análise estatística**: Exploração de características dos acidentes e comparação entre grupos de dados.
- **Filtros de consulta**: Segmentação das análises por critérios disponíveis na aplicação, como município, rodovia, clima, tipo de pista e horário.
- **Predição de risco** : Área destinada à análise de risco por meio de modelos de aprendizado de máquina.
- **Assistente de IA**: Funcionalidade planejada para permitir consultas em linguagem natural sobre dados e documentos relacionados à segurança rodoviária.

## Tecnologias 
| Tecnologia | Papel no projeto |
|---|---|
| **Python** | Linguagem principal do backend, frontend e pipeline de IA. |
| **Streamlit** | Construção do dashboard e da interface de chat. |
| **FastAPI** | API RESTful que expõe os endpoints `/health` e `/chat`. |
| **Pydantic** | Validação dos dados de entrada e saída da API. |
| **Uvicorn** | Servidor ASGI para executar a aplicação FastAPI. |
| **pandas** | Leitura, filtragem e cálculo de estatísticas sobre o CSV de acidentes. |
| **scikit-learn / XGBoost / joblib** | Treinamento e carregamento do modelo de predição de risco (`modelo_risco_acidente.pkl`). |
| **FAISS** | Índice vetorial para busca semântica eficiente. |
| **Sentence Transformers** | Geração de embeddings com o modelo `tardellirs/brazembed-pt-br-retrieval`. |
| **LangChain Text Splitters** | Divisão dos documentos em chunks para indexação. |
| **GroqCloud / Groq SDK** | Acesso ao LLM para geração das respostas. |
| **Plotly** | Gráficos interativos no dashboard. |
| **pytest** | Execução dos testes automatizados do backend. |


# Como Executar

## Pré-requisitos

Para executar o projeto localmente, são necessários:

- **Python 3** instalado (recomenda-se 3.10 ou superior).
- Ambiente virtual Python.
- Dependências declaradas em `requirements.txt`.
- Arquivo `.env` na raiz do projeto com a chave da API do GroqCloud.
- Arquivos de dados (`data/prf_es_clean.csv`) e modelos (`models/*.pkl`) presentes no repositório.

A versão exata do Python deve ser confirmada no ambiente de desenvolvimento.

## 1. Clonar o repositório

```bash
git clone https://github.com/josueespadarotte/Projeto-integradorIV.git
cd Projeto-integradorIV
```

## 2. Criar e ativar o ambiente virtual

No Linux, macOS ou WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 3. Instalar as dependências

Com o ambiente virtual ativado:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Configurar variáveis de ambiente

Crie um arquivo `.env` na raiz do projeto com a chave da API do GroqCloud:

```env
GROQ_API_KEY=sua_chave_aqui
GROQ_MODEL=openai/gpt-oss-120b
```

> A chave pode ser obtida em <https://console.groq.com/keys>. Não versione o arquivo `.env`.

## 5. Construir o cache do RAG (obrigatório na primeira execução)

O assistente de IA utiliza um índice vetorial FAISS que precisa ser gerado a partir do CSV de acidentes antes de o backend iniciar. O cache fica em `data/rag_cache/` e não está versionado.

Se for necessário descartar um cache antigo:

```bash
rm -rf data/rag_cache
```

Em seguida, gere o índice (a primeira execução baixa o modelo de embeddings e pode demorar alguns minutos):

```bash
python -m backend.rag
```

## 6. Iniciar o backend FastAPI

Em um terminal, com o ambiente virtual ativado e a partir da raiz do projeto:

```bash
uvicorn backend.main:app --reload
```

O backend ficará disponível em:

```text
http://localhost:8000
```

## 7. Iniciar o frontend Streamlit

Em **outro terminal**, também na raiz do projeto e com o ambiente virtual ativado:

```bash
streamlit run frontend/app.py
```

O Streamlit disponibilizará a aplicação em:

```text
http://localhost:8501
```

> A aba **Assistente de IA** do frontend consome o backend em `http://localhost:8000`. Sem o backend ativo, apenas as abas de análise local (mapa, estatísticas e predição) funcionam.

## Testes Automatizados e Avaliação de IA (Mocks & EVAL)

A estratégia de verificação do projeto é dividida em **três camadas complementares**, configuradas em `pytest.ini` e `conftest.py`:

| Camada | Localização | Dependências reais? | Objetivo |
|---|---|---|---|
| **Testes Unitários (`unit`)** | `tests/unit/`, `backend/test_main.py` | **Não** (100% mocks, offline e determinístico) | Validar lógica da API FastAPI, roteamento RAG, parsing de filtros, tratamento de erros/retries do cliente Groq, contrato de inferência do ML e funções de métricas, **sem consumir créditos Groq nem carregar modelos pesados**. |
| **Testes de Integração (`integration`)** | `tests/integration/` | **Sim** (CSV, `SentenceTransformer` + `FAISS`, `models/*.pkl` e, opcionalmente, Groq com `-m groq`) | Validar o funcionamento integrado dos artefatos reais do repositório (carregamento de cache vetorial, modelo `.pkl` e comunicação real com a API Groq quando habilitada). |
| **Avaliação de IA (`eval`)** | `eval/`, `tests/eval/` | **Sim** (zero mocks nos componentes avaliados) | Medir objetivamente a qualidade de recuperação do RAG, a performance preditiva do modelo de ML e a fidelidade/consistência das respostas geradas pelo LLM Groq em um dataset estruturado (`eval/dataset.json`). |

### Como funcionam os mocks e o isolamento

Os testes unitários utilizam fixtures centralizadas em `conftest.py`:

- **Reset automático de estado (`reset_backend_singletons`)**: limpa `backend.rag._pipeline`, `backend.rag._df_cache` e `backend.llm._client` antes e depois de cada teste para evitar vazamento de estado.
- **Blindagem contra vazamento externo (`guard_external_ai_in_unit_tests`)**: em testes que não possuem os marcadores `integration` ou `eval`, o `conftest.py` remove `GROQ_API_KEY` do ambiente e bloqueia a instanciação real de `Groq` e de `SentenceTransformer` (levantando `AssertionError` caso algum teste tente acionar dependências reais sem mock).
- **Mocks reutilizáveis**:
  - `mock_groq_client` e `mock_llm_generate`: simulam `client.chat.completions.create(...)` (incluindo `usage` de tokens e erros `RateLimitError`, `AuthenticationError` e `APIConnectionError`) sem abrir rede nem gastar créditos.
  - `FakeSentenceTransformer` (`mock_sentence_transformer`): gera embeddings L2-normalizados determinísticos em memória (32 dimensões), sem baixar ou carregar o modelo neural de ~400 MB.
  - `FakeFaissIndex` e `MagicMock`: substituem o índice FAISS de 30 MB em disco por um índice leve em memória com a mesma interface (`ntotal`, `add`, `search`).
  - `sample_accidents_df` / `sample_csv_path` / `sample_norms_dir`: base sintética pequena e determinística em `tmp_path`.
  - `api_client`: `TestClient(app)` executado em context manager (`lifespan` ativo) com `_get_pipeline` e `responder` mockados.

### Como executar os testes

**1. Testes unitários (padrão — rápidos, 100% offline, sem API Groq):**

```bash
pytest -v
```

Também é possível executar apenas o conjunto básico preservado em `backend/test_main.py`:

```bash
pytest backend/test_main.py -v
```

**2. Testes de integração locais (CSV + SentenceTransformer/FAISS em cache + modelos `.pkl`, sem Groq):**

```bash
pytest -m "integration and not groq" -v
```

> Dica: se o modelo `tardellirs/brazembed-pt-br-retrieval` já estiver no cache local do Hugging Face, definir `HF_HUB_OFFLINE=1` acelera o carregamento evitando consultas de rede ao Hub.

**3. Testes de integração com a API Groq real (requer `GROQ_API_KEY` válida e internet):**

```bash
pytest -m groq -v
```

### Como executar a avaliação de IA (EVAL)

A suíte de avaliação real está em `eval/` e pode ser executada via CLI ou via `pytest`:

```bash
# Avaliar apenas componentes locais (RAG + ML, sem consumir API Groq)
python -m eval.run_eval --components rag ml --output eval/results/latest_report.json

# Avaliar todos os componentes, incluindo LLM Groq end-to-end (requer GROQ_API_KEY válida)
python -m eval.run_eval --components rag ml llm --output eval/results/latest_report.json

# Executar as verificações de limiar da avaliação via pytest
pytest -m eval -v -s
```

### Métricas utilizadas e como interpretá-las

- **RAG (`eval/eval_rag.py` sobre 20 casos em `eval/dataset.json`):**
  - `routing_accuracy`: fração de perguntas corretamente roteadas entre contagem (`_stats_context`), ranking (`_ranking_context`) e busca semântica (`FAISS`).
  - `filter_exact_match_rate`: acurácia da extração de filtros (`municipio`, `br`, `ano` e intervalos de anos).
  - `structured_context_number_recall` / `structured_context_keyword_recall`: cobertura dos números e termos de gabarito do CSV nos contextos estatísticos/ranking gerados.
  - `semantic_precision_at_k` (P@5), `semantic_hit_rate_at_k` (Hit@5), `semantic_mrr` (Mean Reciprocal Rank) e `semantic_filter_compliance`: relevância e aderência a metadados dos documentos recuperados via `SentenceTransformer + FAISS`.
  - `out_of_scope_empty_context_rate`: fração de perguntas fora do período/escopo geográfico da base para as quais o filtro já evita recuperar registros indevidos.
- **LLM End-to-End (`eval/eval_llm.py`, sem mocks):**
  - `expected_numbers_recall` e `expected_keywords_recall`: precisão factual e cobertura da resposta contra o gabarito.
  - `mean_answer_reference_similarity` e `mean_answer_context_similarity`: similaridade de cosseno (embeddings locais) entre resposta vs referência e resposta vs contexto.
  - `numerical_groundedness_rate` e `unsupported_number_rate`: proporção de números na resposta fundamentados no contexto vs números sem suporte nas fontes (alucinação numérica).
  - `lexical_faithfulness`: sobreposição lexical informativa entre resposta e contexto recuperado.
  - `out_of_scope_abstention_accuracy`: acerto do modelo ao se abster (sem inventar números) em perguntas sem resposta na base.
  - `format_compliance_score`: verificação de resposta não vazia, concisão e ausência de vazamento de nomes de arquivo (`prf_es_clean.csv`, `#chunk_`).
  - `paraphrase_semantic_consistency` e `paraphrase_numerical_agreement`: consistência entre respostas para pares de perguntas equivalentes (`consistency_pairs`).
- **Modelo de ML (`eval/eval_ml.py`):**
  - Avalia o modelo salvo `models/modelo_risco_acidente.pkl` (`RandomForestClassifier`) e o compara ao `XGBClassifier` no mesmo split 80/20 (`random_state=42`) de `notebooks/03_modelagem.ipynb` sobre `data/prf_es_clean.csv` (`10.127` registros, `2.026` no conjunto de teste, classe positiva = acidentes fatais com prevalência de `5,88%` na base total e `5,43%` no teste).
  - Por se tratar de um problema **fortemente desbalanceado**, além de `Accuracy`, devem ser analisadas `Balanced Accuracy`, `Precision`, `Recall` e `F1-score` da classe positiva (fatal), `ROC-AUC`, `PR-AUC` (Average Precision) e a **Matriz de Confusão** (`[[TN, FP], [FN, TP]]`).

### Resultados reais obtidos nas avaliações

Relatório completo salvo em [`eval/results/latest_report.json`](eval/results/latest_report.json).

#### 1. Avaliação do RAG (real — `tardellirs/brazembed-pt-br-retrieval` + FAISS com `10.127` vetores)

| Métrica | Resultado Real | Observação |
|---|---|---|
| `routing_accuracy` | **1.0000** (20/20) | Roteamento correto entre contagem, ranking e busca semântica |
| `filter_exact_match_rate` | **1.0000** (20/20) | Extração exata de município, BR e anos/intervalos |
| `structured_context_number_recall` | **1.0000** | 100% dos totais de referência presentes nos contextos pandas |
| `structured_context_keyword_recall` | **0.9000** | Achado real: em `Q10` (*"tipos de acidente mais frequentes na BR-101"*), `_ranking_context` priorizou `"br"` antes de `"tipo"` |
| `semantic_precision_at_k` (k=5) | **0.9333** | 5 de 6 consultas semânticas atingiram P@5 = 1.0; `Q13` atingiu 0.6 |
| `semantic_hit_rate_at_k` (k=5) | **1.0000** | Todas as consultas semânticas trouxeram resultado relevante no top-5 |
| `semantic_mrr` | **1.0000** | Primeiro resultado relevante na posição 1 em todos os casos semânticos |
| `semantic_filter_compliance` | **1.0000** | 100% dos chunks recuperados respeitaram os filtros de metadados |
| `out_of_scope_empty_context_rate` | **0.5000** (2/4) | `Q17` (2018) e `Q18` (BR-116) retornaram 0 chunks; `Q19`/`Q20` dependem da abstenção do LLM |

#### 2. Avaliação do Modelo de ML (real — conjunto de teste com `2.026` acidentes, `110` fatais)

| Modelo | Accuracy | Balanced Acc | Precision (Fatal) | Recall (Fatal) | F1-score (Fatal) | ROC-AUC | PR-AUC | Matriz de Confusão `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **RandomForest** (`modelo_risco_acidente.pkl`) | 0.7591 | 0.6284 | 0.1095 | 0.4818 | 0.1785 | 0.6360 | 0.0988 | `[[1485, 431], [57, 53]]` |
| **XGBoost** (comparação do notebook) | 0.6826 | 0.6180 | 0.0919 | 0.5455 | 0.1573 | 0.6577 | 0.1070 | `[[1323, 593], [50, 60]]` |

*Interpretação:* ambos os modelos utilizam balanceamento de classe (`class_weight='balanced'` / `scale_pos_weight=15.70`) para priorizar a detecção da classe minoritária (acidentes fatais, apenas 5,43% do teste). Isso eleva o recall (48,2% no RandomForest e 54,6% no XGBoost) ao custo de falsos positivos e precisão baixa (~9–11%), evidenciando a importância de monitorar F1 da classe positiva, PR-AUC e matriz de confusão em vez de olhar apenas a acurácia global.

#### 3. Avaliação do LLM Groq End-to-End (`eval/eval_llm.py`)

- **Status na execução atual:** `skipped_external_dependency` — ao conectar na API da Groq, o serviço retornou erro de autenticação (`Chave da API Groq inválida ou sem permissão (GROQ_API_KEY)`).
- Nenhuma métrica do LLM foi simulada ou inventada. Assim que uma `GROQ_API_KEY` válida e ativa for configurada no `.env`, basta executar `python -m eval.run_eval --components llm` (ou `--components rag ml llm`) para preencher as métricas reais de fidelidade, alucinação, abstenção e consistência do LLM no relatório.

## Ordem recomendada de execução

1. `python -m backend.rag` — constrói/atualiza o cache RAG.
2. `uvicorn backend.main:app --reload` — inicia o backend.
3. `streamlit run frontend/app.py` — inicia o frontend.


## Equipe

Projeto desenvolvido no curso de Sistemas de Informação da FAESA.

-   Josué Filipe Espadarotte
-   Laisa de Souza Camilo
-   Mikaelly do Nascimento Cardoso
-   Victória Sofia dos Santos Teixeira

**Instituição:** FAESA --- Curso de Sistemas de Informação\
**Professor:** M.Sc. Howard Cruz Roatti


------------------------------------------------------------------------

Projeto acadêmico desenvolvido com o objetivo de explorar o uso de análise de dados e inteligência artificial como ferramentas de apoio à segurança rodoviária do ES.
