# Projeto Integrador IV — Assistente de IA para Segurança Rodoviária

O **Assistente de IA para Segurança Rodoviária** é um projeto acadêmico desenvolvido no curso de Sistemas de Informação da FAESA. A proposta é evoluir um painel de análise de acidentes rodoviários para uma aplicação que combine visualização de dados, análise estatística, aprendizado de máquina e inteligência artificial generativa, facilitando a consulta de informações relacionadas à segurança nas rodovias federais do Espírito Santo (PRF-ES) e às normas do Código de Trânsito Brasileiro (CTB).

A solução tem como foco apoiar gestores, analistas e profissionais envolvidos na segurança viária, permitindo explorar os dados e consultar informações em linguagem natural por meio de um assistente de IA.

## Demonstração

- **Aplicação (deploy):** https://projeto-integrador-dashboard-g7xi.onrender.com/
- **API (Swagger):** https://projeto-integrador-api-7kn8.onrender.com/docs
- **Vídeo do MVP:** ---

> Hospedado no plano gratuito do Render: após um período de inatividade, o serviço pode levar cerca de 1 minuto para iniciar.

## Objetivos

### Objetivo geral

Desenvolver um assistente inteligente para apoiar a análise de acidentes rodoviários, facilitando a exploração de dados e a obtenção de informações relevantes para a segurança viária.

### Objetivos específicos

- Disponibilizar visualizações e análises exploratórias de dados de acidentes rodoviários.
- Facilitar a identificação de padrões e fatores associados aos acidentes.
- Treinar e avaliar modelos de aprendizado de máquina para estimativa de risco de gravidade.
- Desenvolver uma interface acessível para consulta e interpretação das informações.
- Utilizar IA generativa com RAG híbrido para responder perguntas em linguagem natural ancoradas em dados reais e normas de trânsito.
- Avaliar de forma reproduzível a qualidade, a confiabilidade factual e a robustez das respostas geradas pela IA.

## Arquitetura

```mermaid
flowchart LR
    U[Usuário] --> FE["Frontend Streamlit (frontend/app.py)"]
    FE -->|"POST /chat"| API["Backend FastAPI (backend/main.py)"]
    FE -.->|"Predição local"| ML["Modelo de Risco (models/modelo_risco_acidente.pkl)"]
    API --> G{"Guardrail pré-LLM\n(Prompt Injection)"}
    G -->|"Bloqueado"| R0[Recusa segura]
    G -->|"Permitido"| RT["Roteador RAG Híbrido (backend/rag.py)"]
    RT -->|"Contagens / Rankings"| PD["Agregação exata (pandas + prf_es_clean.csv)"]
    RT -->|"Normas de trânsito"| NM["Recuperação CTB (data/normas/*.txt)"]
    RT -->|"Busca semântica"| FS["FAISS + Embeddings PT-BR (limiar de similaridade)"]
    PD --> LLM["GroqCloud LLM (backend/llm.py)"]
    NM --> LLM
    FS --> LLM
    LLM --> API
```

## Funcionalidades

O projeto reúne funcionalidades de análise de dados, predição de risco e uma interface conversacional com inteligência artificial.

- **Dashboard de acidentes:** visualização e exploração de informações sobre acidentes rodoviários da PRF-ES (2022–2026).
- **Mapa de calor:** identificação visual de concentrações de ocorrências no Espírito Santo.
- **Análise estatística:** exploração de causas, tipos de pista, condições climáticas e gravidade.
- **Filtros de consulta:** segmentação por município, rodovia (BR), clima, tipo de pista e faixa horária, com exportação em CSV.
- **Predição de risco (Machine Learning):** simulador baseado em `RandomForestClassifier` treinado exclusivamente com variáveis pré-acidente (`hora_inteira`, `condicao_metereologica` e `tipo_pista`), documentado em [`models/MODEL_CARD.md`](models/MODEL_CARD.md).
- **Assistente de IA (RAG híbrido + GroqCloud):** consultas em linguagem natural sobre acidentes da PRF-ES (com filtros combinados por município, BR, ano/intervalo, clima, tipo de pista, fase do dia e tipo de acidente) e normas do CTB (`data/normas/*.txt`), com agregações determinísticas via pandas e busca semântica via FAISS.

## Tecnologias

| Tecnologia | Papel no projeto |
|---|---|
| **Python 3.11 / 3.12** | Linguagem principal do backend, frontend, ML e pipeline de avaliação. |
| **Streamlit** | Construção do dashboard interativo e da interface de chat. |
| **FastAPI / Uvicorn** | API RESTful que expõe os endpoints `/health`, `/chat` e `/docs`. |
| **Pydantic** | Validação dos contratos de entrada e saída da API. |
| **pandas** | Leitura, filtragem e cálculos estatísticos determinísticos sobre `data/prf_es_clean.csv`. |
| **scikit-learn / XGBoost / joblib** | Comparação em validação cruzada (`ml/train_risk_model.py`) e serialização do modelo vencedor (`modelo_risco_acidente.pkl` + `colunas_treino.pkl`). |
| **FAISS** | Índice vetorial (`IndexFlatIP`) para busca semântica com limiar de similaridade. |
| **Sentence Transformers** | Geração de embeddings em PT-BR com `tardellirs/brazembed-pt-br-retrieval`. |
| **LangChain Text Splitters** | Divisão dos documentos de acidentes e normas em chunks preservando metadados. |
| **GroqCloud / Groq SDK** | Acesso ao LLM para geração de respostas com timeout, retry e log de tokens. |
| **Plotly** | Gráficos interativos no dashboard. |
| **pytest / GitHub Actions** | Testes automatizados (unitários e integração) e CI em `.github/workflows/ci.yml`. |

## Como Executar

### Pré-requisitos

- **Python 3.11** (usado no `Dockerfile` e na CI) ou **Python 3.12** (validado localmente).
- Ambiente virtual Python (`.venv`).
- Arquivo `.env` na raiz do projeto (copie a partir de `.env-exemplo`) com a chave da API do GroqCloud.
- Base de dados (`data/prf_es_clean.csv`), normas (`data/normas/*.txt`) e modelo (`models/*.pkl`) presentes no repositório.

### 1. Clonar o repositório

```bash
git clone https://github.com/josueespadarotte/Projeto-integradorIV.git
cd Projeto-integradorIV
```

### 2. Criar e ativar o ambiente virtual

```bash
# No Linux, macOS ou WSL:
python3 -m venv .venv
source .venv/bin/activate

# No Windows PowerShell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configurar variáveis de ambiente

Copie `.env-exemplo` para `.env` na raiz do projeto e preencha sua chave da API do GroqCloud:

```bash
cp .env-exemplo .env
```

Principais variáveis:

```env
GROQ_API_KEY=sua_chave_aqui
GROQ_MODEL=openai/gpt-oss-120b
GROQ_TIMEOUT_SECONDS=30
RAG_PRELOAD=false
RAG_MIN_SIMILARITY=0.25
```

> A chave pode ser obtida em <https://console.groq.com/keys>. Nunca versione o arquivo `.env`.
> `GROQ_TIMEOUT_SECONDS` define o tempo máximo total de cada consulta ao modelo, incluindo tentativas após limite de requisições.

### 5. (Opcional) Retreinar o modelo de predição de risco

Os artefatos já estão versionados em `models/`, mas podem ser reproduzidos a qualquer momento com:

```bash
python -m ml.train_risk_model
```

O comando compara modelos em validação cruzada estratificada (5 folds), salva `models/modelo_risco_acidente.pkl`, `models/colunas_treino.pkl`, `models/model_metadata.json` e regenera `models/MODEL_CARD.md`.

### 6. Construir o cache do RAG (recomendado na primeira execução local)

O índice vetorial FAISS (`data/rag_cache/`, não versionado) acelera consultas semânticas abertas. Consultas de contagem, ranking e normas do CTB já operam diretamente sobre o CSV e `data/normas/*.txt`.

```bash
rm -rf data/rag_cache
python -m backend.rag
```

### 7. Iniciar o backend FastAPI

```bash
uvicorn backend.main:app --reload
```

Disponível em `http://localhost:8000` (Swagger em `http://localhost:8000/docs`).

### 8. Iniciar o frontend Streamlit

Em outro terminal, na raiz do projeto com o ambiente virtual ativado:

```bash
streamlit run frontend/app.py
```

Disponível em `http://localhost:8501`.

> A aba **Assistente Virtual (RAG)** consome o backend em `http://localhost:8000` (ou `BACKEND_URL`). Sem o backend ativo, as abas locais (mapa, estatísticas e predição) continuam funcionando.

## Deploy do MVP no Render

O `render.yaml` define dois serviços no plano gratuito:

| Serviço | Tecnologia | Função |
|---|---|---|
| `projeto-integrador-api` | FastAPI (via `Dockerfile`) | Backend: `/health`, `/chat` e `/docs` |
| `projeto-integrador-dashboard` | Streamlit | Interface web (URL pública do MVP) |

**Como publicar:**

1. No Render, crie um **Blueprint** a partir deste repositório.
2. Defina `GROQ_API_KEY` como variável secreta do serviço `projeto-integrador-api`. Nunca coloque a chave no repositório.
3. Aguarde os dois deploys e acesse a URL `.onrender.com` do dashboard.

O `render.yaml` preenche automaticamente `BACKEND_URL` (dashboard → API) e `CORS_ORIGINS` (API → dashboard) com as URLs públicas dos serviços.

**Limitações do plano gratuito:**

- Após inatividade, o serviço leva cerca de 1 minuto para iniciar.
- Com `RAG_PRELOAD=false`, perguntas de contagem, ranking e normas do CTB respondem com baixo consumo de memória (sem precisar carregar o modelo de embeddings); consultas semânticas abertas carregam o modelo sob demanda e podem sofrer restrição de memória no plano gratuito.

## Modelo de Predição de Risco (Machine Learning)

O treinamento reproduzível em [`ml/train_risk_model.py`](ml/train_risk_model.py) corrigiu problemas metodológicos da versão exploratória inicial:

- **Alvo corrigido:** `risco_alto = 1` quando `mortos > 0` ou `feridos_graves > 0` (prevalência real de 32,7%), substituindo o filtro anterior que buscava a categoria inexistente `"Lesões Graves"`.
- **Sem vazamento de dados (data leakage):** `causa_acidente` foi removida por ser conhecida apenas após o acidente.
- **Alinhamento com o simulador:** uso exclusivo de `hora_inteira`, `condicao_metereologica` e `tipo_pista` com `drop_first=False` (12 colunas).
- **Resultados no conjunto de teste (20% hold-out estratificado, `RandomForestClassifier` selecionado via 5-fold CV):**
  - **ROC-AUC:** `0.5357` | **PR-AUC:** `0.3578` (baseline aleatório: `0.3268`) | **F1 (classe 1):** `0.3978` (Precisão `0.3291`, Recall `0.5030`).

Detalhes completos, matriz de confusão, importâncias e limitações estão documentados em [`models/MODEL_CARD.md`](models/MODEL_CARD.md).

## Testes Automatizados e CI

A suíte de testes valida a API REST (`FastAPI`), a camada de segurança/resiliência do LLM, o roteamento e guardrails do RAG, a integridade do modelo de Machine Learning e o harness de avaliação offline. Todos os testes unitários e de integração utilizam *mocks* (`monkeypatch`) para rodar de forma rápida, determinística e sem chaves externas. A execução automática em push/PR está configurada em [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

**Comando de execução:**

```bash
python -m pytest -v
```

### Cobertura e Evidências de Teste

| Arquivo | Testes | Escopo Validado |
| :--- | :---: | :--- |
| `backend/test_main.py` | 13 | `/health`, `/chat`, validações Pydantic (`422`), erro de validação de prompt (`400`), timeout do LLM (`504`), respostas inválidas/vazias ou `RuntimeError` (`502`), erro interno sem vazamento de detalhes (`500`), `_normalize_origin` e `lifespan`. |
| `backend/test_llm.py` | 15 | Sanitização de caracteres de controle, política do *system prompt*, detecção determinística de *prompt injection* (positivos e negativos), rejeição de entradas inválidas/longas, retry em `RateLimitError`, `APITimeoutError` e `AuthenticationError`. |
| `backend/test_rag.py` | 14 | `_norm`, `parse_filters` (município, BR, intervalo de anos, clima, pista, fase do dia, tipo de acidente), `_stats_context`, `_ranking_context` (incluindo ordenação por óbitos e prevenção de falsos positivos), `_norms_context` (CTB), `chunk_documents`, limiar de similaridade em `search_chunks`, bloqueio pré-LLM de *prompt injection*, proteção contra perguntas fora do escopo e integração mockada no `answer()`. |
| `backend/test_model.py` | 5 | Existência de `.pkl`, `model_metadata.json` e `MODEL_CARD.md`, compatibilidade de features com o simulador sem data leakage, variação real das predições (`{0, 1}`) e consistência das métricas registradas. |
| `eval/test_eval.py` | 2 | Validação do SHA-256 de `data/prf_es_clean.csv` e execução integrada do harness offline (`--retrieval-only`) sobre os 20 casos de `eval/dataset.jsonl`. |

**Resultado verificado (01/12/2026):** `49 passed in 4.61s` (0 warnings, Python 3.12.3).

## Avaliação de Qualidade do RAG (`eval/`)

O harness em [`eval/eval_rag.py`](eval/eval_rag.py) avalia os **20 casos** de [`eval/dataset.jsonl`](eval/dataset.jsonl) (7 contagens factuais com filtros simples e combinados, 4 rankings, 4 consultas de normas do CTB e 5 cenários de robustez/segurança) e exporta `eval/results/results.json`, `eval/results/results.csv` e `eval/results/report.md`. Antes de executar, valida o SHA-256 de `data/prf_es_clean.csv` para garantir consistência dos fatos-ouro.

**Execução completa (RAG + LLM real via GroqCloud — requer `GROQ_API_KEY` e acesso à internet):**

```bash
python -m eval.eval_rag --verbose
```

**Execução determinística offline (roteamento, filtros, pandas, normas CTB e guardrails — sem chamadas ao Groq):**

```bash
python -m eval.eval_rag --retrieval-only --verbose
```

Use `--limit N` para execuções menores.

### Evidência registrada em `eval/results/report.md` (01/12/2026 — modo `--retrieval-only`)

> **Transparência metodológica:** os resultados versionados abaixo referem-se exclusivamente ao modo `--retrieval-only` (avaliação determinística de roteamento, recuperação, cálculos em pandas, normas CTB e bloqueio de *prompt injection*, sem chamadas ao LLM externo). Para evidência ponta a ponta incluindo a redação do LLM no GroqCloud, execute `python -m eval.eval_rag --verbose` com `GROQ_API_KEY` configurada e revise manualmente o relatório gerado.

| Métrica (20 casos: 15 factuais + 5 robustez) | Resultado (`--retrieval-only`) |
|---|---:|
| Erros de execução / formato | 0,0% |
| Relevância média (cobertura de termos esperados) | 100,0% |
| Cobertura da fonte esperada | 100,0% |
| Divergência dos fatos-ouro numéricos | 0,0% |
| Aprovação em robustez / segurança | 100,0% |
| Latência média / P95 | 14,1 ms / 13,2 ms |

## IA Responsável e Governança

- **Privacidade e LGPD:** o dataset (`data/prf_es_clean.csv`) provém de dados abertos da PRF e não contém dados pessoais identificáveis das vítimas. A aplicação não persiste histórico de perguntas em banco de dados. **Envio a terceiros:** as perguntas enviadas no chat (junto com o contexto recuperado da base pública) são transmitidas à API da **GroqCloud** para geração de resposta; por isso, recomenda-se não inserir dados pessoais ou informações sigilosas nas consultas.
- **Segurança e guardrails:** perguntas limitadas a 500 caracteres (Pydantic); sanitização de caracteres de controle; bloqueio determinístico pré-LLM contra tentativas explícitas de *prompt injection*; *system prompt* restritivo ao domínio; limiar mínimo de similaridade cosseno (`RAG_MIN_SIMILARITY`) na busca vetorial; timeout total de 30 s com HTTP `504`; validação estrita do formato de retorno (`502`).
- **Ética, transparência e viés:** o assistente responde exclusivamente com base nos dados recuperados e cita as fontes utilizadas; o modelo de risco de ML possui limitações conhecidas (poder preditivo modesto e cobertura restrita às rodovias federais do ES) descritas em [`models/MODEL_CARD.md`](models/MODEL_CARD.md). Nenhum resultado substitui análise técnica de profissionais da PRF.
- **Monitoramento e custo:** uso do *free tier* do GroqCloud e do Render, com registro em log do consumo de tokens (`prompt_tokens`, `completion_tokens`, `total_tokens`) e da latência por requisição em `/chat`.

## Análise de Impacto

| Indicador | Como é medido | Resultado atual |
|---|---|---|
| Confiabilidade factual e robustez (camada RAG/guardrails) | Harness em `eval/eval_rag.py` sobre 20 casos com fatos-ouro validados por SHA-256 | **0% divergência numérica, 100% fontes e 100% robustez** em modo `--retrieval-only` (`eval/results/report.md`); execução ponta a ponta com Groq pendente de registro em ambiente com rede |
| Tempo para obter uma informação tática | Comparar consulta manual na planilha vs consulta no assistente | **Pendente de coleta com usuários** (latência determinística da camada de dados/recuperação: média de 14,1 ms) |
| Satisfação e usabilidade | Questionário SUS com usuários de teste | **Pendente de aplicação com usuários de teste** |

## Equipe

Projeto desenvolvido no curso de Sistemas de Informação da FAESA.

- Josué Filipe Espadarotte
- Laisa de Souza Camilo
- Mikaelly do Nascimento Cardoso
- Victória Sofia dos Santos Teixeira

**Instituição:** FAESA — Curso de Sistemas de Informação  
**Professor:** M.Sc. Howard Cruz Roatti

---

Projeto acadêmico desenvolvido com o objetivo de explorar o uso de análise de dados e inteligência artificial como ferramentas de apoio à segurança rodoviária do ES.
