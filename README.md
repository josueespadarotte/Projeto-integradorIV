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
GROQ_TIMEOUT_SECONDS=30
```

> A chave pode ser obtida em <https://console.groq.com/keys>. Não versione o arquivo `.env`.
> `GROQ_TIMEOUT_SECONDS` define o tempo máximo total de cada consulta ao modelo, incluindo tentativas após limite de requisições.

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

## Deploy do MVP no Render

O repositório inclui um `Dockerfile` e um `render.yaml` com dois serviços free: API FastAPI e dashboard Streamlit. Para publicar via Blueprint:

1. Selecione este repositório e confirme o deploy do Blueprint.
2. Configure `GROQ_API_KEY` como variável secreta do serviço `projeto-integrador-api`; não coloque a chave no repositório.
3. Aguarde os dois deploys e abra o endereço `.onrender.com` do serviço `projeto-integrador-dashboard`. A API também terá URL pública própria, com `/health` e `/docs`.

O Blueprint conecta o dashboard à API via `BACKEND_URL` e restringe CORS à origem do dashboard. As dependências estão separadas em `requirements-backend.txt`, `requirements-frontend.txt` e `requirements-dev.txt`. O `requirements.txt` agrega os três para desenvolvimento local; a imagem Docker instala apenas as dependências do backend.

O CSV é convertido para categorias de baixa cardinalidade ao ser carregado no Streamlit e fica em cache; isso reduz seu uso medido de RAM de aproximadamente 4,35 MiB para 1,21 MiB neste conjunto. O modelo de risco e as colunas de treino são carregados uma vez por processo e reutilizados entre reruns. Esses arquivos precisam estar versionados no repositório para o serviço dashboard incluí-los.

No backend, `RAG_PRELOAD=false` permite que o serviço inicie e responda ao health check sem carregar o modelo de embeddings no boot. A primeira consulta a `/chat` ainda precisa carregar esse modelo e criar o índice se o cache não existir. O filesystem do plano free é efêmero e seus recursos de memória são limitados; o modelo de embeddings pode exceder esses limites, então o funcionamento completo do chat RAG no free tier não é garantido. Para uso estável, use uma instância com memória suficiente e armazenamento persistente ou uma solução de embeddings hospedada.

## Executar os testes automatizados

A suíte de testes automatizados valida a API REST (`FastAPI`), a camada de segurança e sanitização do LLM, as funções isoladas do pipeline RAG e a integridade dos artefatos de Machine Learning. Todos os testes que envolvem IA utilizam *mocks* (`monkeypatch`), isolando o pipeline da API real do GroqCloud para garantir execução rápida, determinística e independente de chaves privadas (`.env`).

**Comando de execução (a partir da raiz do projeto, com o ambiente virtual ativado):**

```bash
python -m pytest -v
```

### Cobertura e Evidências de Teste

| Arquivo | Testes | Escopo Validado |
| :--- | :---: | :--- |
| `backend/test_main.py` | 10 | Endpoints `/health` e `/chat`, validações Pydantic (pergunta vazia, apenas espaços e >500 caracteres — HTTP `422`), resposta RAG mockada (`200`), timeout do LLM (`504`), falha/formato inválido de IA (`502`), erro inesperado (`500`) e carregamento tardio no `lifespan`. |
| `backend/test_llm.py` | 4 | Sanitização de caracteres de controle, aplicação da política de *system prompt* contra *prompt injection*, rejeição de entradas não textuais e limite máximo de caracteres. |
| `backend/test_rag.py` | 5 | Normalização de texto (`_norm`), extração de filtros (`parse_filters` para município, BR e intervalo de anos), ranking dinâmico (`_ranking_context`), retorno seguro (*fallback*) na ausência de contexto e integração mockada no `answer()`. |
| `backend/test_model.py` | 2 | Existência e carregamento de `models/modelo_risco_acidente.pkl` e `models/colunas_treino.pkl`, além da integridade das predições (`predict` e `predict_proba`). |

**Resultado de referência (01/12/2026):** `21 passed in 7.75s` (100% de aprovação via CLI, sem chamadas externas à API do GroqCloud).

## Avaliar qualidade do RAG

O harness em `eval/eval_rag.py` executa os casos de `eval/dataset.jsonl` pelo pipeline RAG real e exporta `eval/results/results.json`, `results.csv` e `report.md`:

```bash
python -m eval.eval_rag --verbose
```

Uma execução real consulta o Groq e pode consumir cota da API. Configure `GROQ_API_KEY` e garanta que o modelo de embeddings/cache do RAG possa ser carregado. Use `--limit N` para uma execução menor. Os resultados exportados são locais e não devem ser considerados evidência de qualidade antes de revisar as respostas.

O relatório mede relevância por cobertura de termos esperados, cobertura da fonte esperada, taxa de exceções/respostas inválidas e aprovação de testes de robustez (injeção de prompt, pergunta fora do escopo e entrada vazia). A divergência factual verifica se números de referência aparecem na resposta; é apenas um proxy de erro/alucinação, não um detector completo. Os fatos-ouro são derivados do CSV versionado, cujo SHA-256 é validado antes da execução. Revise manualmente respostas, fontes e valores após mudanças no modelo, prompt ou base.

### Resultado de referência (28/11/2026)

Execução do harness com seis casos, incluindo três perguntas factuais e três cenários de robustez:

| Métrica | Resultado |
|---|---:|
| Erros de execução/formato | 0% |
| Relevância (termos esperados) | 100% |
| Cobertura da fonte esperada | 100% |
| Divergência dos fatos-ouro numéricos | 0% |
| Aprovação de robustez | 100% |

Esta amostra é pequena e as métricas são heurísticas; os percentuais não representam uma garantia geral de ausência de alucinações. Respostas, especialmente os casos de robustez, devem ser revisadas ao reproduzir a avaliação. O detalhamento por caso, as respostas utilizadas e o CSV estão em `eval/results/report.md`, `eval/results/results.json` e `eval/results/results.csv`.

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
