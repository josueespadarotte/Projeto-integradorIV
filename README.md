# Assistente de IA para Segurança Rodoviária — PRF-ES (PI-IV)

O **Assistente de IA para Segurança Rodoviária (Sistema de Inteligência Viária — PRF Espírito Santo)** é uma aplicação completa de Ciência de Dados, Aprendizado de Máquina e Inteligência Artificial Generativa desenvolvida como **Disciplina Curricular Extensionista Mista (DCEM)** no curso de **Sistemas de Informação da FAESA** (Projeto Integrador IV — 2026/2), alinhada aos **ODS 3, 4, 8, 9 e 12**.

A solução transforma **10.127 registros públicos reais de sinistros rodoviários da Polícia Rodoviária Federal no Espírito Santo (PRF-ES, Portal de Dados Abertos da PRF, período de 2022 a 2026)** em uma plataforma interativa de apoio tático e analítico, combinando **visualização geoespacial, análise estatística, predição de severidade via Machine Learning (`RandomForestClassifier`) e um Assistente Conversacional com Function Calling (8 ferramentas integradas: 7 ferramentas analíticas em Pandas + 1 ferramenta de busca semântica vetorial via FAISS) + fallback para RAG vetorial (`FAISS` + `SentenceTransformers`)** integrado à **GroqCloud**.

> **Delimitação de Escopo Operacional:** a plataforma atua estritamente como **ferramenta de suporte à análise exploratória e tática de dados**, sem autonomia para tomada de decisões operacionais automatizadas em campo.

## Links Oficiais (Deploy Live, API & Demonstração C3)

| Recurso | Link de Acesso | Observação |
| ----- | ----- | ----- |
| **Dashboard Interativo (MVP Live)** | <https://projeto-integrador-dashboard-pg8c.onrender.com/> | Frontend Streamlit hospedado em nuvem (Render) |
| **API Backend — Swagger UI (`/docs`)** | <https://projeto-integrador-api-8jw0.onrender.com/docs> | Documentação OpenAPI interativa (`GET /health` e `POST /chat`) |
| **Health Check da API (`/health`)** | <https://projeto-integrador-api-8jw0.onrender.com/health> | Verificação de disponibilidade do container Docker |
| **Vídeo Demonstrativo do MVP (C3)** | [Assistir no YouTube](https://youtu.be/Hc16C0QS3VU) | Demonstração completa em produção, testes `pytest` e `eval` |
| **Vídeo do Protótipo (C2 — Histórico)** | [Assistir no YouTube](https://youtu.be/2ykeDIMSSpA?is=ZrXmsX4XUnEJHecK) | Entrega intermediária de validação técnica |
| **Repositório Oficial** | [github.com/josueespadarotte/Projeto-integradorIV](https://github.com/josueespadarotte/Projeto-integradorIV.git) | Código-fonte, modelos, suíte de testes e relatórios de `eval` |

> **Nota sobre Cold Start (Render Free Tier):** Os serviços estão publicados no plano gratuito do Render. Caso estejam inativos há mais de 15 minutos, a primeira requisição pode levar cerca de **30 a 50 segundos** para "acordar" os containers. Recomenda-se abrir o endpoint `/health` antes de iniciar consultas intensivas no chat.

## Justificativa, Comunidade Impactada e Indicadores (Caráter Extensionista)

### Justificativa Baseada em Dados Oficiais

A análise tática de grandes volumes de sinistros rodoviários tradicionalmente exige filtragens, cruzamentos e agregações manuais em planilhas extensas, tornando o diagnóstico demorado e sujeito a erros operacionais. A partir dos **Dados Abertos Oficiais da Polícia Rodoviária Federal (PRF)** recortados e higienizados para o estado do **Espírito Santo (`data/prf_es_clean.csv`, 2022–2026)**, observa-se um cenário crítico nas rodovias federais capixabas (BR-101, BR-262, BR-259, BR-393, BR-447 e BR-482):

* **10.127 ocorrências registradas** no período analisado;
* **595 acidentes graves** e **687 vítimas fatais**, resultando em um **índice médio de letalidade de 5,9%**;
* Forte concentração espacial na **BR-101** e em municípios-chave como **Serra** (2.156 acidentes), **Linhares** com **1.204 acidentes** (sendo 1.203 na BR-101), **Cariacica** (967) e **Viana** (593), além de picos horários acentuados no fim de tarde (**18h**, com 790 ocorrências).

Unir **IA Dupla** (Aprendizado de Máquina supervisionado + IA Generativa ancorada em Function Calling e RAG) democratiza o acesso a esses indicadores por meio de linguagem natural e painéis visuais imediatos, sem abrir mão do rigor estatístico.

### Comunidade Impactada

* **Diretamente — Gestores, agentes e analistas de segurança viária (PRF-ES e órgãos de trânsito):** obtêm relatórios táticos, cruzamentos multidimensionais e rankings auditáveis em segundos para embasar ações educativas e alocação preventiva de fiscalização.
* **Indiretamente — Sociedade civil, motoristas e transportadoras no ES:** beneficiam-se de diagnósticos mais ágeis sobre trechos, horários e condições meteorológicas de maior letalidade nas rodovias federais que cortam o estado.

### Indicadores de Impacto

| Categoria do Indicador | Definição  | Consolidação e Instrumentação no MVP |
| ----- | ----- | ----- |
| **Quantitativo (Operacional)** | Redução percentual do tempo médio necessário para extração de relatórios táticos e cruzamento de dados frente ao processo manual em planilhas | Consultas complexas (rankings, séries temporais, tabulações cruzadas e filtros combinados) reduzidas de dezenas de minutos para **< 3 segundos**, com botão de exportação imediata de recortes CSV (*Baixar Dados Filtrados*) |
| **Quantitativo (Qualidade e Confiabilidade da IA)** | Taxa de precisão, relevância e mitigação de alucinações das respostas, medida continuamente por um *harness* de `eval` | Monitorado via `eval/` sobre 20 casos estruturados: **100% de acurácia de roteamento e filtros**, **Hit@5 = 1,00**, **MRR = 1,00**, **Precision@5 = 93,33%**, cálculos exatos via 7 tools Pandas (+ 1 tool semântica FAISS) e abstenção explícita fora do escopo |
| **Qualitativo (Usabilidade e Satisfação)** | Nível de satisfação, clareza e usabilidade na interação com a interface conversacional e analítica | Instrumentado diretamente na interface com **avaliação rápida por resposta (👍 / 👎)**, seletor transparente **Mostrar fontes**, alternância de tema Claro/Escuro, sugestões rápidas e exportação de conversa |


## Objetivos

### Objetivo Geral

Conceber, desenvolver, testar, avaliar e publicar em nuvem uma aplicação inteligente de apoio à análise de acidentes rodoviários no Espírito Santo, integrando visualização interativa, aprendizado de máquina supervisionado, engenharia de contexto moderna (Function Calling + RAG) e práticas rigorosas de testes de software e IA responsável.

### Objetivos Específicos

* Disponibilizar visualizações geoespaciais e análises exploratórias dinâmicas sobre os dados abertos da PRF-ES.
* Facilitar a identificação de padrões, causas principais, horários críticos e fatores associados à severidade dos sinistros.
* Integrar um modelo de aprendizado de máquina (`RandomForestClassifier`) com explicabilidade (*Feature Importance*) e simulador interativo de risco.
* Implementar engenharia de contexto híbrida no backend FastAPI, combinando **Tool/Function Calling** (7 ferramentas analíticas em Pandas para agregações exatas + 1 ferramenta vetorial via FAISS) e **fallback RAG** para busca semântica contextualizada.
* Garantir confiabilidade de engenharia por meio de suíte de testes automatizados isolados com **mocks determinísticos (`unit`)**, testes de **integração (`integration`)** e um harness próprio de **avaliação de IA (`eval`)**.
* Assegurar governança e conformidade com princípios de **IA Responsável** (LGPD, anti-*prompt injection*, controle de alucinação/abstenção fora do escopo, transparência de viés e sustentabilidade financeira em *free tier*).

## Funcionalidades da Aplicação

A interface no Streamlit (`frontend/app.py`) conta com suporte nativo a **tema escuro/claro**, barra lateral (**Central de Comando**) com filtros combináveis de **Município, Rodovia (BR), Condições Climáticas, Tipo de Pista e Faixa Horária**, KPIs reativos em tempo real (*Total de Ocorrências, Vítimas Fatais, Acidentes Graves e Índice de Letalidade*) e exportação instantânea da base filtrada em CSV (**Baixar Dados Filtrados**), organizando-se em **4 abas principais**:

1. **Mapa de Calor:**
   * Renderização geoespacial interativa da concentração geográfica dos acidentes nas rodovias federais do ES, reagindo instantaneamente aos filtros selecionados na Central de Comando.

2. **Análise Estatística:**
   * Painel analítico com gráficos interativos em Plotly: *Top 10 Causas de Acidentes*, *Acidentes por Tipo de Pista e Gravidade* (Simples, Dupla, Múltipla vs. Sem Vítimas, Com Vítimas Feridas, Com Vítimas Fatais), *Análise de Risco: A influência do clima em acidentes fatais* e tabela expansível para inspeção direta da base filtrada.

3. **Predição de Risco (Machine Learning):**
   * **Entendendo as Decisões do Modelo:** gráfico de *Feature Importance* evidenciando o peso estatístico das variáveis nas decisões do `RandomForestClassifier` (ex.: transitar na contramão, pista simples, período noturno, distância de segurança).
   * **Simulador de Risco:** permite combinar *Condição do Tempo*, *Tipo de Via* e *Horário (0–23h)* para executar um diagnóstico imediato com classificação de severidade e probabilidade estimada pelo modelo treinado.

4. **Assistente Virtual (Function Calling + RAG):**
   * Interface conversacional moderna com *cards* de sugestões rápidas (*Acidentes fatais na BR-101*, *Principais causas de acidentes*, *Horário mais perigoso das rodovias*, *Municípios com mais ocorrências*).
   * **Rastreabilidade de fontes:** seletor **Mostrar fontes** que exibe exatamente de onde cada resposta foi extraída (ex.: `prf_es_clean.csv (estatísticas agregadas - get_summary_stats)`, `get_time_series`, `get_ranking`, `list_valid_values`, `search_accidents_semantic` ou chunks vetoriais do FAISS).
   * **Usabilidade e auditoria:** botões de feedback (*joinha positivo/negativo*), cópia rápida da resposta, reinício de sessão (*Nova conversa*) e **exportação da conversa**.
   * **Bloqueio de fora de escopo (Anti-Alucinação):** perguntas sobre outros estados (ex.: *"quais tipos de acidentes mais ocorrem em SP?"*) ou anos fora da cobertura (ex.: `2018`) acionam abstenção segura informando que não há dados registrados na base para o recorte solicitado.

## Arquitetura do Sistema e Engenharia de IA ("IA Dupla")

```text
[ Usuário / Navegador ]
          │
          ▼
[ Frontend: Streamlit (Render Web Service) ]
  ├── Abas Analíticas & ML Local: Mapa de Calor | Estatísticas | RandomForest (.pkl)
  └── Aba Assistente Virtual ──► HTTP POST /chat (JSON validado via Pydantic)
                                        │
                                        ▼
                      [ Backend: FastAPI + Uvicorn em Docker ]
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
     [ Camada Primária: Function Calling ]      [ Fallback: Pipeline RAG ]
       8 Ferramentas (backend/tools.py):          Embeddings PT-BR + FAISS
       7 analíticas em Pandas (cálculo exato)     (brazembed-pt-br-retrieval)
       + 1 busca semântica vetorial (FAISS)       + pré-filtros de metadados
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        ▼
                        [ GroqCloud API (LLM Open-Weight) ]
                        Síntese em PT-BR ancorada em dados,
                        guardrails de escopo e log de tokens
```

### Ferramentas de Function Calling (`backend/tools.py`)

Para eliminar alucinações matemáticas comuns em RAG puramente vetorial quando o usuário pede somas, médias, séries históricas ou comparações — sem abrir mão da recuperação contextual —, o assistente opera prioritariamente com **Function Calling** apoiado em **8 ferramentas** (**7 ferramentas analíticas determinísticas em Pandas + 1 ferramenta de busca semântica vetorial via FAISS**):

1. `get_summary_stats`: totais de acidentes, mortos, feridos graves/leves, ilesos, veículos e taxas de letalidade com filtros compostos (Pandas).
2. `get_ranking`: rankings *top-N* ordenados por municípios, rodovias (`br`), causas, tipos de acidente, condições meteorológicas, etc. (Pandas).
3. `get_time_series`: evolução temporal agregada por ano, mês, dia da semana ou faixa horária (`hora`) (Pandas).
4. `compare_groups`: comparação lado a lado entre dois recortes distintos (ex.: `BR-101` vs. `BR-262`, ou dois municípios/anos) (Pandas).
5. `get_cross_tab`: tabulação cruzada (absoluta ou percentual) entre duas dimensões categóricas (ex.: tipo de pista vs. gravidade) (Pandas).
6. `get_extreme_records`: localização dos sinistros mais críticos ordenados por número de mortos, feridos ou veículos envolvidos (Pandas).
7. `list_valid_values`: inspeção exata do vocabulário controlado das colunas categóricas da base (`condicao_metereologica`, `tipo_pista`, `causa_acidente`, etc.) (Pandas).
8. `search_accidents_semantic`: busca semântica vetorial no índice `FAISS` combinada a filtros de metadados para recuperar exemplos contextuais de ocorrências específicas.

* **Fallback RAG Semântico (`backend/rag.py`):** caso o fluxo de Function Calling não seja acionado diretamente, consultas abertas contam com o pipeline RAG (`10.127` vetores gerados com `tardellirs/brazembed-pt-br-retrieval`) combinado a roteamento inteligente e filtragem prévia de metadados.

## Estrutura do Repositório

```text
Projeto-integradorIV/
├── backend/
│   ├── main.py                  # API FastAPI (/health, /chat), CORS, Lifespan e Schemas Pydantic
│   ├── llm.py                   # Integração Groq SDK, System Prompt seguro, retries e log de tokens
│   ├── tools.py                 # 8 tools de Function Calling (7 Pandas + 1 FAISS) + guardrails
│   ├── rag.py                   # Pipeline RAG híbrido (roteamento, filtros, SentenceTransformer + FAISS)
│   └── test_main.py             # Testes rápidos de contrato HTTP dos endpoints principais
├── frontend/
│   └── app.py                   # Dashboard Streamlit (4 abas, Central de Comando, ML e Chat)
├── data/
│   └── prf_es_clean.csv         # Base pública tratada e anonimizada da PRF-ES (10.127 registros)
├── models/
│   ├── modelo_risco_acidente.pkl # RandomForestClassifier treinado para predição de severidade
│   └── colunas_treino.pkl       # Contrato de colunas/features esperadas na inferência
├── notebooks/
│   ├── 02_eda.ipynb             # Análise Exploratória de Dados (EDA)
│   └── 03_modelagem.ipynb       # Treinamento e comparação RandomForest vs XGBoost
├── eval/
│   ├── dataset.json             # 20 casos de teste estruturados + pares de consistência
│   ├── eval_rag.py              # Avaliação quantitativa de recuperação, filtros e roteamento
│   ├── eval_ml.py               # Avaliação reprodutível de modelos em cenário desbalanceado
│   ├── eval_llm.py              # Avaliação end-to-end de fidelidade, groundedness e abstenção
│   ├── metrics.py               # Implementação das métricas de IR, NLP e consistência
│   ├── run_eval.py              # CLI unificada para geração de relatórios JSON
│   └── results/latest_report.json
├── tests/
│   ├── unit/                    # Suíte unitária (81 testes rápidos, 100% offline com mocks)
│   ├── integration/             # Testes integrados com CSV real, FAISS, .pkl e API Groq
│   └── eval/                    # Asserções automatizadas de limiares mínimos de qualidade de IA
├── conftest.py                  # Fixtures globais, mocks determinísticos e bloqueio de rede em unit tests
├── Dockerfile                   # Imagem enxuta da API (PyTorch CPU-only otimizado para 512 MB RAM)
├── render.yaml                  # Blueprint Infrastructure-as-Code dos 2 serviços no Render
├── pytest.ini                   # Configuração de marcadores (unit, integration, groq, eval)
├── requirements*.txt            # Dependências segmentadas (raiz, backend, frontend e dev)
└── .env-exemplo                 # Modelo de variáveis de ambiente
```

## Tecnologias Utilizadas

| Tecnologia | Papel no Projeto |
| ----- | ----- |
| **Python 3.10+** | Linguagem base do backend, frontend, modelagem de ML, testes e harness de `eval`. |
| **Streamlit** | Construção do dashboard interativo, simulador de risco e interface conversacional. |
| **FastAPI + Uvicorn** | Backend RESTful assíncrono que expõe `/health`, `/chat` e documentação Swagger (`/docs`). |
| **Pydantic** | Validação estrita de contratos de entrada/saída e sanitização de payloads na API. |
| **GroqCloud / Groq SDK** | Inferência de alta velocidade em LLMs abertos (`openai/gpt-oss-120b` / Llama) com Function Calling. |
| **pandas** | Motor de agregação exata das 7 ferramentas tabulares (`backend/tools.py`) e filtros do painel. |
| **FAISS (`faiss-cpu`)** | Índice vetorial de alta performance para busca por similaridade semântica (`search_accidents_semantic` e RAG). |
| **Sentence Transformers** | Geração de embeddings em português com `tardellirs/brazembed-pt-br-retrieval`. |
| **LangChain Text Splitters** | Segmentação textual e preparação de documentos para indexação vetorial. |
| **scikit-learn / XGBoost / joblib** | Treinamento, avaliação comparativa e serialização do modelo preditivo (`modelo_risco_acidente.pkl`). |
| **Plotly** | Visualizações estatísticas, mapas interativos e gráficos de explicabilidade. |
| **pytest** | Orquestração das 3 camadas de verificação (`unit`, `integration` e `eval`). |
| **Docker & Render** | Containerização otimizada para CPU e publicação em nuvem com URLs públicas. |

## Deploy em Nuvem e Decisões de Engenharia (`Dockerfile` + `render.yaml`)

A aplicação está publicada no **Render Free Tier** utilizando arquitetura desacoplada em dois microsserviços declarados em `render.yaml`:

1. **`projeto-integrador-api` (Web Service Docker):** executa o backend FastAPI (`https://projeto-integrador-api-8jw0.onrender.com`).
2. **`projeto-integrador-dashboard` (Web Service Python):** executa o painel Streamlit (`https://projeto-integrador-dashboard-pg8c.onrender.com`), comunicando-se com a API via variável de ambiente.

### Otimizações Críticas para o Limite de 512 MB de RAM

* **PyTorch CPU-only no `Dockerfile`:** a instalação das dependências do backend utiliza a roda enxuta de CPU do PyTorch, eliminando aproximadamente **~2,45 GB de bibliotecas CUDA** desnecessárias em container sem GPU, reduzindo drasticamente o tempo de build e o tamanho da imagem.
* **Carregamento sob demanda (`RAG_PRELOAD=false`):** evita carregar simultaneamente na inicialização o modelo neural de embeddings (`SentenceTransformer`) e o índice vetorial quando as consultas puderem ser resolvidas diretamente pelas 7 ferramentas analíticas leves em Pandas, mantendo o consumo de memória dentro do teto de **512 MB** do plano gratuito.
* **Dependências separadas (`requirements-backend.txt` e `requirements-frontend.txt`):** isola pacotes gráficos no frontend e pacotes de IA/API no backend.

## Governança e IA Responsável

O projeto implementa controles técnicos explícitos alinhados aos quatro pilares obrigatórios de governança:

1. **Privacidade e LGPD:**
   * Utiliza exclusivamente **dados públicos abertos e previamente anonimizados da PRF-ES** (`data/prf_es_clean.csv`).
   * Não há coleta, armazenamento ou processamento de dados pessoais identificáveis (*PII*), como nomes, CPFs, placas de veículos ou números de documentos de condutores/vítimas, amparando-se na transparência ativa e no interesse público/acadêmico (Lei nº 13.709/2018 e Lei de Acesso à Informação).

2. **Segurança e Mitigação de Prompt Injection:**
   * **Defesa no Prompt de Sistema (`backend/llm.py`):** instruções rígidas determinam que qualquer conteúdo recuperado ou enviado pelo usuário seja tratado estritamente como dado de consulta, ignorando comandos embutidos que tentem sobrescrever regras do sistema, revelar prompts internos ou desviar a função do assistente.
   * **Validação de Entrada com Pydantic (`backend/main.py`):** sanitização automática de espaços em branco, bloqueio de payloads vazios ou malformados com retorno `HTTP 422` e limite máximo de tamanho da pergunta (500 caracteres) para evitar abuso de contexto.

3. **Ética, Viés e Limite de Autonomia:**
   * **Suporte humano sem decisão autônoma:** conforme definido desde a concepção do escopo, o sistema fornece subsídios analíticos e probabilísticos, cabendo exclusivamente aos gestores e agentes públicos qualquer deliberação operacional.
   * **Transparência sobre desbalanceamento no ML:** na base real, acidentes fatais representam cerca de `5,88%` do total (`5,43%` no conjunto de teste). O modelo aplica ponderação de classes (`class_weight='balanced'`) para elevar a sensibilidade (*Recall*) de cenários graves, comunicando probabilidades com transparência.
   * **Ancoragem Factual e Abstenção Segura:** cálculos numéricos são executados em código determinístico Pandas (`backend/tools.py`). Quando questionado sobre unidades federativas fora do ES (ex.: SP) ou anos fora da base (ex.: 2018), o sistema abstém-se explicitamente de inventar números e orienta consulta às fontes oficiais da PRF.

4. **Custo e Sustentabilidade:**
   * **Arquitetura Custo Zero:** toda a solução opera dentro das cotas gratuitas da **GroqCloud (Free Tier)** e do **Render (Free Tier)**.
   * **Observabilidade de Consumo:** cada chamada ao LLM em `backend/llm.py` registra em log as métricas de uso de tokens (`prompt_tokens`, `completion_tokens` e `total_tokens`), além de contar com tratamento de `RateLimitError` e retries controlados.

## Como Executar Localmente

### Pré-requisitos

* **Python 3.10+** instalado (validado também em Python 3.13).
* Ambiente virtual Python (`venv`).
* Chave gratuita da API GroqCloud obtida em [console.groq.com/keys](https://console.groq.com/keys).
* Artefatos locais já incluídos no repositório (`data/prf_es_clean.csv` e `models/*.pkl`).

### 1. Clonar o repositório

```bash
git clone https://github.com/josueespadarotte/Projeto-integradorIV.git
cd Projeto-integradorIV
```

### 2. Criar e ativar o ambiente virtual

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

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 4. Configurar variáveis de ambiente

Copie o arquivo `.env-exemplo` para `.env` na raiz do projeto (nunca versione o `.env`) e preencha sua chave:

```env
GROQ_API_KEY=sua_chave_aqui
GROQ_MODEL=openai/gpt-oss-120b
```

### 5. Construir o cache vetorial do RAG (primeira execução local)

O índice vetorial FAISS (`data/rag_cache/`) é gerado localmente a partir do CSV:

```bash
# Opcional: limpar cache antigo se necessário
rm -rf data/rag_cache

# Gerar o índice vetorial (na 1ª execução baixa o modelo PT-BR de embeddings)
python -m backend.rag
```

### 6. Iniciar o Backend FastAPI

```bash
uvicorn backend.main:app --reload
```

* API disponível em: `http://localhost:8000`
* Documentação Swagger local: `http://localhost:8000/docs`

### 7. Iniciar o Frontend Streamlit

Em um **segundo terminal** (com o `.venv` ativado na raiz do projeto):

```bash
streamlit run frontend/app.py
```

* Dashboard disponível em: `http://localhost:8501`

## Testes Automatizados e Avaliação de IA (Mocks & EVAL)

Para garantir velocidade de desenvolvimento, reprodutibilidade e zero consumo indevido de API durante testes de regressão, a verificação do projeto é estritamente separada em **três camadas complementares**, configuradas em `pytest.ini` e `conftest.py`:

| Camada | Localização | Dependências Reais? | Escopo de Verificação |
| ----- | ----- | ----- | ----- |
| **1. Testes Unitários (`unit`)** | `tests/unit/` (`test_api.py`, `test_llm.py`, `test_rag.py`, `test_tools.py`, `test_ml_model.py`, `test_eval_metrics.py`) e `backend/test_main.py` | **Não** (100% mocks, offline e determinístico — **81 testes passando em ~2,5s**) | Contratos HTTP FastAPI, execução e bordas das **8 tools de Function Calling** (7 Pandas + 1 semântica FAISS), roteamento RAG, parsing de filtros, retries/erros do cliente Groq, contrato `.pkl` e fórmulas das métricas de `eval`. |
| **2. Testes de Integração (`integration`)** | `tests/integration/` (`test_rag_integration.py`, `test_ml_integration.py`, `test_llm_integration.py`) | **Sim** (CSV real, `SentenceTransformer` + `FAISS`, `models/*.pkl` e Groq real com `-m groq`) | Integração ponta a ponta dos artefatos reais em disco e comunicação autêntica com a API GroqCloud. |
| **3. Avaliação de IA (`eval`)** | `eval/` e `tests/eval/test_ai_eval.py` | **Sim** (zero mocks nos componentes avaliados) | Medição objetiva de qualidade de recuperação do RAG, performance preditiva em classes desbalanceadas (ML) e fidelidade/abstenção do LLM sobre `eval/dataset.json`. |

### Isolamento e Arquitetura de Mocks (`conftest.py`)

* **Reset automático de singletons (`reset_backend_singletons`):** limpa caches em memória (`backend.rag._pipeline`, `backend.rag._df_cache`, `backend.llm._client`) antes e após cada teste.
* **Blindagem contra chamadas externas acidentais (`guard_external_ai_in_unit_tests`):** em testes sem os marcadores `integration` ou `eval`, o `conftest.py` remove `GROQ_API_KEY` do ambiente e bloqueia qualquer instanciação real de `Groq` ou `SentenceTransformer`, disparando `AssertionError` imediato caso algum código tente acionar o pipeline real sem mock.
* **Fakes determinísticos leves:** `FakeSentenceTransformer` (embeddings L2-normalizados de 32 dimensões em RAM), `FakeFaissIndex`, `mock_groq_client` (simulando uso de tokens e exceções `RateLimitError`, `AuthenticationError`, `APIConnectionError`) e base sintética `sample_accidents_df`.

### Composição do Conjunto de Avaliação (`eval/dataset.json`)

O dataset de avaliação da IA foi desenhado especificamente sobre gabaritos auditáveis da base oficial da PRF-ES, contendo **20 casos de teste (`Q01` a `Q20`)** distribuídos em quatro categorias + pares de paráfrases (`consistency_pairs`):

* **Consultas de Agregação e Contagem Estruturada:** perguntas sobre totais estaduais, recortes por município, BR, ano e vítimas fatais (validando `expected_numbers`, `expected_filters` e `numerical_groundedness_rate`).
* **Consultas de Ranking e Comparação:** perguntas sobre *top* municípios, rodovias e causas mais recorrentes (validando ordenação exata e cobertura de termos-chave).
* **Consultas Semânticas Contextuais (`FAISS`):** buscas abertas sobre circunstâncias específicas (chuva, pista simples, colisões frontais, atropelamentos noturnos), medindo `Precision@5`, `Hit@5`, `MRR` e aderência a filtros de metadados.
* **Perguntas Fora do Escopo / Casos Adversariais de Abstenção (`Q17`–`Q20`):** perguntas sobre anos anteriores à cobertura da base (`Q17` — `2018`), rodovias inexistentes no recorte estadual (`Q18` — `BR-116` em SP), valores de multas do CTB (`Q19`) e assuntos totalmente alheios ao domínio, como o placar da Copa do Mundo de 2022 (`Q20`), testando `out_of_scope_empty_context_rate` e `out_of_scope_abstention_accuracy`.

### Comandos para Executar os Testes

```bash
# 1. Suíte unitária completa (padrão — 81 testes rápidos, 100% offline, zero consumo Groq)
pytest -v

# Executar apenas os testes rápidos de contrato da API
pytest backend/test_main.py -v

# 2. Testes de integração locais (CSV + FAISS/SentenceTransformer + modelos .pkl, sem Groq)
pytest -m "integration and not groq" -v

# 3. Testes de integração reais com a API Groq (requer GROQ_API_KEY válida no .env)
pytest -m groq -v
```

> **Dica de performance offline:** caso o modelo `tardellirs/brazembed-pt-br-retrieval` já esteja no cache local do Hugging Face, defina `HF_HUB_OFFLINE=1` para acelerar os testes de integração.

### Comandos para Executar o Harness de Avaliação (`EVAL`)

```bash
# Avaliar componentes locais (RAG + ML) e salvar relatório JSON
python -m eval.run_eval --components rag ml --output eval/results/latest_report.json

# Avaliar todos os componentes, incluindo LLM Groq end-to-end (requer GROQ_API_KEY ativa)
python -m eval.run_eval --components rag ml llm --output eval/results/latest_report.json

# Validar automaticamente os limiares mínimos de qualidade via pytest
pytest -m eval -v -s
```

## Métricas e Resultados Reais de Avaliação (`eval/results/latest_report.json`)

### 1. Avaliação do Pipeline RAG (`eval/eval_rag.py` — 20 casos de `eval/dataset.json` sobre 10.127 vetores)

| Métrica | Resultado Real | Interpretação Técnica |
| ----- | ----- | ----- |
| `routing_accuracy` | **1.0000** (20/20) | 100% de acerto no roteamento entre agregação, ranking e busca semântica |
| `filter_exact_match_rate` | **1.0000** (20/20) | 100% de precisão na extração de município, rodovia (`br`) e anos/intervalos |
| `structured_context_number_recall` | **1.0000** | 100% dos valores numéricos de referência recuperados nos contextos estruturados |
| `structured_context_keyword_recall` | **0.9000** | Alta cobertura textual (identificou oportunidade real de melhoria de priorização em `Q10`) |
| `semantic_precision_at_k` (P@5) | **0.9333** | 5 de 6 consultas semânticas atingiram P@5 = 1.0 (`Q13` atingiu 0.6) |
| `semantic_hit_rate_at_k` (Hit@5) | **1.0000** | 100% das buscas semânticas trouxeram documento relevante no Top-5 |
| `semantic_mrr` (MRR) | **1.0000** | Primeiro documento relevante posicionado em 1º lugar em todos os casos semânticos |
| `semantic_filter_compliance` | **1.0000** | 100% de aderência dos chunks retornados aos filtros de metadados aplicados |
| `out_of_scope_empty_context_rate` | **0.5000** (2/4) | Filtros bloquearam na origem anos/BRs inexistentes (`Q17`/`Q18`); demais casos testam abstenção do LLM |

### 2. Avaliação do Modelo de Machine Learning (`eval/eval_ml.py` — Teste com `2.026` acidentes, `110` fatais)

| Modelo Avaliado | Accuracy | Balanced Acc | Precision (Fatal) | Recall (Fatal) | F1-score (Fatal) | ROC-AUC | PR-AUC | Matriz de Confusão `[[TN, FP], [FN, TP]]` |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **RandomForest** (`modelo_risco_acidente.pkl` — Produção) | **0.7591** | **0.6284** | **0.1095** | **0.4818** | **0.1785** | 0.6360 | 0.0988 | `[[1485, 431], [57, 53]]` |
| **XGBoost** (Baseline comparativo do notebook) | 0.6826 | 0.6180 | 0.0919 | **0.5455** | 0.1573 | **0.6577** | **0.1070** | `[[1323, 593], [50, 60]]` |

* **Análise Crítica:** Como acidentes fatais compõem apenas **5,43%** da amostra de teste, avaliar apenas `Accuracy` seria enganoso. Ambos os modelos aplicam compensação de desbalanceamento (`class_weight='balanced'` no RandomForest e `scale_pos_weight=15.70` no XGBoost). O **RandomForest** foi selecionado para produção por oferecer melhor equilíbrio global (**Balanced Accuracy de 62,84%**, **F1-Fatal superior de 0,1785** e **162 falsos positivos a menos** que o XGBoost), mantendo quase metade dos casos fatais detectados preventivamente (**Recall de 48,18%**).

### 3. Avaliação End-to-End do LLM (`eval/eval_llm.py`)

* O módulo `eval_llm.py` mede sem mocks: `expected_numbers_recall`, `expected_keywords_recall`, `numerical_groundedness_rate`, `unsupported_number_rate` (alucinação numérica), `out_of_scope_abstention_accuracy`, `format_compliance_score` e consistência entre paráfrases (`consistency_pairs`).
* Na geração offline versionada em `eval/results/latest_report.json` sem chave ativa no ambiente local, o bloco registra de forma transparente `skipped_external_dependency` (sem inventar ou simular métricas). Com `GROQ_API_KEY` configurada no `.env`, os testes integrados (`pytest -m groq -v`) e o comando `python -m eval.run_eval --components llm` validam a execução real ponta a ponta na GroqCloud.

## Ordem Rápida de Execução Local

1. `python -m backend.rag` — gera/atualiza o cache vetorial local (`data/rag_cache/`).
2. `uvicorn backend.main:app --reload` — inicia a API FastAPI em `http://localhost:8000`.
3. `streamlit run frontend/app.py` — inicia o Dashboard em `http://localhost:8501`.

## Equipe e Créditos Acadêmicos

Projeto desenvolvido na disciplina **Projeto Integrador IV — Aplicações de Inteligência Artificial (2026/2)**:

* **Josué Filipe Espadarotte**
* **Laisa de Souza Camilo**
* **Mikaelly do Nascimento Cardoso**
* **Victória Sofia dos Santos Teixeira**

**Instituição:** Centro Universitário FAESA — Curso de Graduação em Sistemas de Informação

**Professor Orientador:** Prof. M.Sc. Howard Cruz Roatti (`howard.cruz@faesa.br`)

*Projeto acadêmico extensionista dedicado à aplicação responsável de Ciência de Dados, Engenharia de Software e Inteligência Artificial em prol da segurança viária nas rodovias federais do Espírito Santo.*