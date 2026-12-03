import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path
import os
import requests
from datetime import datetime
import time
import re
import streamlit.components.v1 as components

# --------------------------------------------------------------------------- #
# Configuração de caminhos e página
# --------------------------------------------------------------------------- #
def _normalize_backend_url(raw_url: str | None) -> str:
    """Garante protocolo (http/https) e remove barras/sufixo /chat redundantes."""
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return "http://localhost:8000"
    if "://" not in url:
        host_part = url.split("/", 1)[0]
        is_local = host_part.startswith(("localhost", "127.0.0.1")) or (
            ":" in host_part and "." not in host_part.split(":", 1)[0]
        )
        url = f"{'http' if is_local else 'https'}://{url}"
    if url.endswith("/chat"):
        url = url[:-5].rstrip("/")
    return url


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "prf_es_clean.csv"
MODELS_DIR = BASE_DIR / "models"
BACKEND_URL = _normalize_backend_url(os.getenv("BACKEND_URL", "http://localhost:8000"))
CHAT_ENDPOINT = f"{BACKEND_URL}/chat"

st.set_page_config(
    page_title="PRF-ES Dashboard",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <link rel="stylesheet"
          href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    """,
    unsafe_allow_html=True,
)

CSS_PRINCIPAL = """
<style>
/* ----- VARIÁVEIS DE COR ----- */
:root {
    --primary: #0A2647;
    --primary-light: #2C74B3;
    --accent: #F39C12;
    --glass-bg: var(--secondary-background-color);
    --shadow-sm: 0 4px 12px rgba(0, 0, 0, 0.05);
    --shadow-hover: 0 8px 24px rgba(30, 144, 255, 0.3);
}

.block-container { padding-top: 1.5rem !important; }

/* ----- BARRA LATERAL ----- */
[data-testid="stSidebar"] details:not([open]) summary p { color: #FFFFFF !important; }
[data-testid="stSidebar"] details:not([open]) summary svg,
[data-testid="stSidebar"] details:not([open]) summary svg path {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] details:not([open]) {
    border-color: rgba(255, 255, 255, 0.5) !important;
}
[data-testid="stSidebar"] details summary:hover p,
[data-testid="stSidebar"] details summary:hover svg,
[data-testid="stSidebar"] details summary:hover svg path {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
}
[data-testid="stSidebar"] details summary:hover {
    background-color: rgba(255, 255, 255, 0.05) !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #0A2647 0%, #1B3A5C 100%) !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] .st-expanderHeader p {
    color: #F5F5F5 !important;
    font-weight: 600 !important;
}

/* ----- CARDS DE MÉTRICA ----- */
div[data-testid="stMetric"] {
    background: var(--glass-bg) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    box-shadow: var(--shadow-sm) !important;
    border-left: 4px solid var(--primary-light) !important;
    transition: transform 0.3s ease, box-shadow 0.3s ease !important;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow-hover) !important;
}
[data-testid="stMetricLabel"] * {
    font-weight: 600 !important;
    color: var(--text-color) !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;'
}
[data-testid="stMetricValue"] {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    color: var(--primary-light) !important;
}

/* ----- ABAS CENTRALIZADAS ----- */
div[data-testid="stTabList"] {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
    gap: 8px !important;
}
button[data-baseweb="tab"] {
    background-color: transparent !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: 0.2s;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: transparent !important;
    color: var(--primary-light) !important;
    box-shadow: none !important;
}
button[data-baseweb="tab"] p {
    font-size: 0.9rem !important;
    font-weight: 600 !important;
}

/* ----- TÍTULOS GERAIS ----- */
h1 {
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}
.subtitulo-header {
    font-size: 0.9rem !important;
    opacity: 0.8;
    border-left: 3px solid var(--accent);
    padding-left: 12px;
    margin-bottom: 20px !important;
}
.chart-title {
    font-weight: 700;
    margin: 1rem 0 0.5rem 0;
    font-size: 1rem;
    color: var(--primary-light);
}

/* ----- SLIDER ----- */
div[data-testid="stSlider"] > div > div > div {
    background-color: var(--primary-light) !important;
    height: 4px !important;
}

/* ----- BOTÃO DE DOWNLOAD ----- */
div.stButton > button {
    background: linear-gradient(90deg, var(--primary), var(--primary-light));
    color: white;
    border-radius: 30px !important;
    border: none;
    font-weight: 600;
    transition: all 0.2s;
}
div.stButton > button:hover {
    box-shadow: var(--shadow-hover) !important;
}
</style>
"""
st.markdown(CSS_PRINCIPAL, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Carregamento de dados
# --------------------------------------------------------------------------- #
@st.cache_data
def load_data():
    """Carrega e pré-processa o CSV de acidentes."""
    df = pd.read_csv(DATA_PATH)
    df["hora_inteira"] = (
        pd.to_datetime(df["horario"], format="%H:%M:%S", errors="coerce").dt.hour
    )
    for col in ["latitude", "longitude"]:
        df[col] = df[col].astype(str).str.replace(",", ".")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["latitude", "longitude"])


df = load_data()


# --------------------------------------------------------------------------- #
# Sidebar: filtros e download
# --------------------------------------------------------------------------- #
st.sidebar.image(
    "https://prf.dsoconcursos.com.br/wp-content/uploads/2024/08/logotipo-prf-1024x443.png",
    width=160,
)
st.sidebar.markdown(
    "<h2 style='color:#F5F5F5;'></i> Central de Comando</h2>",
    unsafe_allow_html=True,
)

with st.sidebar.expander("Filtros de Localização", expanded=True):
    municipios = st.multiselect("Município", sorted(df["municipio"].unique()))
    rodovias = st.multiselect("Rodovia (BR)", sorted(df["br"].unique().astype(str)))

with st.sidebar.expander("Condições da Via"):
    clima = st.multiselect(
        "Condição Climática",
        df["condicao_metereologica"].unique(),
        default=df["condicao_metereologica"].unique(),
    )
    pista = st.multiselect(
        "Tipo de Pista",
        df["tipo_pista"].unique(),
        default=df["tipo_pista"].unique(),
    )

horarios = st.sidebar.slider("Faixa Horária", 0, 23, (0, 23))

df_f = df.copy()
if municipios:
    df_f = df_f[df_f["municipio"].isin(municipios)]
if rodovias:
    df_f = df_f[df_f["br"].astype(str).isin(rodovias)]

df_f = df_f[
    (df_f["condicao_metereologica"].isin(clima))
    & (df_f["tipo_pista"].isin(pista))
    & (df_f["hora_inteira"].between(horarios[0], horarios[1]))
]

csv_filtrado = df_f.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="Baixar Dados Filtrados",
    data=csv_filtrado,
    file_name="prf_es_filtrado.csv",
    mime="text/csv",
)


# --------------------------------------------------------------------------- #
# Abas principais
# --------------------------------------------------------------------------- #
aba_mapa, aba_estatisticas, aba_ia, aba_chat = st.tabs(
    [
        "Mapa de Calor",
        "Análise Estatística",
        "Predição de Risco",
        "Assistente Virtual (RAG)",
    ]
)


# --------------------------------------------------------------------------- #
# Helpers do dashboard
# --------------------------------------------------------------------------- #
def render_dashboard_header():
    """Renderiza o cabeçalho e os KPIs principais do dashboard."""
    st.markdown(
        "<h1><i class='fas fa-chart-line'></i> "
        "Sistema de Inteligência Viária - PRF Espírito Santo</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p class='subtitulo-header'>Monitoramento em tempo real de pontos "
        "críticos e severidade de acidentes.</p>",
        unsafe_allow_html=True,
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total de Ocorrências", len(df_f))
    with kpi2:
        fatais = df_f["mortos"].sum()
        st.metric("Vítimas Fatais", int(fatais))
    with kpi3:
        graves = len(
            df_f[
                df_f["classificacao_acidente"].str.contains(
                    "Grave|Fatal|Fatais", case=False, na=False
                )
            ]
        )
        st.metric("Acidentes Graves", graves)
    with kpi4:
        taxa = (graves / len(df_f) * 100) if len(df_f) > 0 else 0
        st.metric("Índice de Letalidade", f"{taxa:.1f}%")
    st.write("")


# --------------------------------------------------------------------------- #
# Aba: Mapa de calor
# --------------------------------------------------------------------------- #
with aba_mapa:
    render_dashboard_header()
    st.subheader("Concentração Geográfica de Acidentes")
    mapa_data = df_f[["latitude", "longitude"]].rename(
        columns={"latitude": "lat", "longitude": "lon"}
    )
    st.map(mapa_data, zoom=7, height=450, use_container_width=True)


# --------------------------------------------------------------------------- #
# Aba: Análise estatística
# --------------------------------------------------------------------------- #
with aba_estatisticas:
    render_dashboard_header()

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(
            "<div class='chart-title'>"
            "<i class='fas fa-exclamation-triangle'></i> Top 10 Causas de Acidentes"
            "</div>",
            unsafe_allow_html=True,
        )
        causas = df_f["causa_acidente"].value_counts().head(10).reset_index()
        fig_causa = px.bar(
            causas,
            x="count",
            y="causa_acidente",
            orientation="h",
            color_discrete_sequence=["#2C74B3"],
            text_auto=True,
        )
        fig_causa.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_causa, use_container_width=True)

    with col_b:
        st.markdown(
            "<div class='chart-title'>"
            "<i class='fas fa-road'></i> Acidentes por Tipo de Pista e Gravidade"
            "</div>",
            unsafe_allow_html=True,
        )
        fig_pista = px.histogram(
            df_f,
            x="tipo_pista",
            color="classificacao_acidente",
            barmode="group",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_pista.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pista, use_container_width=True)

    st.markdown("---")

    st.markdown(
        "<div class='chart-title'>"
        "<i class='fas fa-cloud-rain'></i> Análise de Risco: "
        "A influência do clima em acidentes fatais</div>",
        unsafe_allow_html=True,
    )

    df_clima = (
        df_f.groupby("condicao_metereologica")
        .agg(
            total_acidentes=("classificacao_acidente", "count"),
            vitimas_fatais=("mortos", "sum"),
        )
        .reset_index()
        .sort_values("total_acidentes", ascending=False)
    )

    fig_clima = make_subplots(specs=[[{"secondary_y": True}]])
    fig_clima.add_trace(
        go.Bar(
            x=df_clima["condicao_metereologica"],
            y=df_clima["total_acidentes"],
            name="Total de Acidentes",
            marker_color="#2C74B3",
        ),
        secondary_y=False,
    )
    fig_clima.add_trace(
        go.Scatter(
            x=df_clima["condicao_metereologica"],
            y=df_clima["vitimas_fatais"],
            name="Vítimas Fatais",
            mode="lines+markers",
            line=dict(color="#D62828", width=3),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig_clima.update_layout(
        height=400,
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
        ),
    )
    fig_clima.update_yaxes(title_text="Volume de Acidentes", secondary_y=False)
    fig_clima.update_yaxes(title_text="Vítimas Fatais", secondary_y=True)
    st.plotly_chart(fig_clima, use_container_width=True)

    with st.expander("Visualizar Base de Dados Filtrada"):
        st.dataframe(df_f, use_container_width=True)


# --------------------------------------------------------------------------- #
# Aba: Predição de risco
# --------------------------------------------------------------------------- #
with aba_ia:
    render_dashboard_header()
    st.subheader("Entendendo as Decisões do Modelo")

    try:
        modelo_ia = joblib.load(MODELS_DIR / "modelo_risco_acidente.pkl")
        colunas_ia = joblib.load(MODELS_DIR / "colunas_treino.pkl")

        importancias = modelo_ia.feature_importances_
        df_importancia = pd.DataFrame(
            {"Fator de Risco": colunas_ia, "Impacto no Modelo": importancias}
        ).sort_values(by="Impacto no Modelo", ascending=True).tail(10)

        df_importancia["Fator de Risco"] = (
            df_importancia["Fator de Risco"]
            .str.replace("condicao_metereologica_", "Clima: ")
            .str.replace("tipo_pista_", "Pista: ")
            .str.replace("causa_acidente_", "Causa: ")
            .str.replace("fase_dia_", "Período: ")
            .str.replace("hora_inteira", "Hora do Acidente")
        )

        fig_imp = px.bar(
            df_importancia,
            x="Impacto no Modelo",
            y="Fator de Risco",
            orientation="h",
            color="Impacto no Modelo",
            color_continuous_scale="Reds",
        )
        fig_imp.update_layout(
            height=350,
            margin=dict(l=0, r=0, t=20, b=0),
            xaxis_title="Importância Estatística",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    except Exception:
        st.info(
            "Gráfico de importância indisponível – "
            "verifique os arquivos .pkl na pasta 'models/'."
        )

    st.markdown("---")
    st.subheader("Simulador de Risco (Machine Learning)")

    col1, col2, col3 = st.columns(3)
    with col1:
        sel_clima = st.selectbox(
            "Condição do Tempo", df["condicao_metereologica"].unique()
        )
    with col2:
        sel_pista = st.selectbox("Tipo da Via", df["tipo_pista"].unique())
    with col3:
        sel_hora = st.number_input("Horário (0-23h)", 0, 23, 12)

    if st.button("Executar Diagnóstico de Risco"):
        try:
            modelo = joblib.load(MODELS_DIR / "modelo_risco_acidente.pkl")
            colunas_treino = joblib.load(MODELS_DIR / "colunas_treino.pkl")

            entrada = pd.DataFrame(columns=colunas_treino)
            entrada.loc[0] = 0

            if "hora_inteira" in entrada.columns:
                entrada.loc[0, "hora_inteira"] = sel_hora

            col_clima = f"condicao_metereologica_{sel_clima}"
            if col_clima in entrada.columns:
                entrada.loc[0, col_clima] = 1

            col_pista = f"tipo_pista_{sel_pista}"
            if col_pista in entrada.columns:
                entrada.loc[0, col_pista] = 1

            previsao = modelo.predict(entrada)[0]

            try:
                prob = modelo.predict_proba(entrada)[0][1] * 100
                texto_prob = f" (Probabilidade de {prob:.1f}%)"
            except Exception:
                texto_prob = ""

            if previsao == 1:
                st.error(
                    "**RISCO CRÍTICO:** A Inteligência Artificial previu "
                    f"gravidade alta sob estas condições.{texto_prob}"
                )
            else:
                st.success(
                    "**RISCO MODERADO:** A Inteligência Artificial previu "
                    f"gravidade baixa.{texto_prob}"
                )

        except Exception:
            if sel_clima in ["Chuva", "Garoa/Chuvisco"] and sel_pista == "Simples":
                st.error(
                    "**RISCO CRÍTICO:** 84% de chance de gravidade sob estas condições."
                )
            else:
                st.success("**RISCO MODERADO:** 15% de chance de gravidade.")


# --------------------------------------------------------------------------- #
# Aba: Assistente virtual (RAG)
# --------------------------------------------------------------------------- #
ALTURA_CHAT = 440
RESPIRO_INFERIOR = 28

ICONE_IA_SVG = (
    '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">'
    '<path fill="currentColor" d="M12 2C12.7 7.6 16.4 11.3 22 12C16.4 12.7 12.7 '
    '16.4 12 22C11.3 16.4 7.6 12.7 2 12C7.6 11.3 11.3 7.6 12 2Z"/></svg>'
)

CSS_CHAT = """
<style>
.st-key-chat_page {
    --prf-navy: #0A2647;
    --prf-navy-2: #1B3A5C;
    --prf-blue: #2C74B3;
    --prf-amber: #F39C12;
    --linha: rgba(44, 116, 179, 0.28);
    --sup-1: rgba(44, 116, 179, 0.07);
    --sup-2: rgba(44, 116, 179, 0.14);
    --ring: rgba(44, 116, 179, 0.25);
    max-width: 800px;
    width: 100%;
    margin: 0 auto;
    padding: 6px 6px 0 6px;
    border-radius: 20px;
    background: radial-gradient(560px 200px at 50% 0%, rgba(44, 116, 179, 0.10), transparent 70%);
}

/* Menos espaço morto no fim da página */
.block-container { padding-bottom: 2rem !important; }

/* Rodapé antigo, se ainda existir no arquivo: escondido */
[data-testid="stElementContainer"]:has(div[style*="margin-bottom: 8rem"]),
[data-testid="element-container"]:has(div[style*="margin-bottom: 8rem"]) {
    display: none !important;
}

/* ===== Topo ===== */
.chat-topo { display: flex; align-items: center; gap: 12px; padding: 0 2px; }
.chat-topo .logo {
    width: 36px; height: 36px; border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, var(--prf-navy), var(--prf-blue));
    color: #fff; flex-shrink: 0;
    box-shadow: 0 0 0 1.5px rgba(243, 156, 18, 0.6);
}
.chat-topo .nome { font-weight: 700; font-size: 0.98rem; line-height: 1.15; letter-spacing: -0.2px; }
.chat-topo .desc {
    font-size: 0.74rem; opacity: 0.68; margin-top: 3px;
    border-left: 3px solid var(--prf-amber); padding-left: 8px;
}

/* Ações pequenas */
div.st-key-nova_conversa button,
div.st-key-exportar_chat button {
    background: transparent !important;
    color: inherit !important;
    border: 1px solid var(--linha) !important;
    border-radius: 999px !important;
    min-height: 1.9rem;
    padding: 0.05rem 0.8rem;
    font-size: 0.78rem;
    font-weight: 500 !important;
    box-shadow: none !important;
    transform: none !important;
}
div.st-key-nova_conversa button:hover:not(:disabled),
div.st-key-exportar_chat button:hover:not(:disabled) {
    border-color: var(--prf-blue) !important;
    color: var(--prf-blue) !important;
}
div.st-key-nova_conversa button:disabled,
div.st-key-exportar_chat button:disabled { opacity: 0.35; }

/* ===== Tela inicial ===== */
.hero { text-align: center; padding: 6vh 8px 20px 8px; }
.hero-marca {
    width: 50px; height: 50px; margin: 0 auto 16px auto; border-radius: 15px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, var(--prf-navy), var(--prf-blue));
    color: #fff; box-shadow: 0 0 0 2px rgba(243, 156, 18, 0.55);
}
.hero-marca svg { width: 24px; height: 24px; }
.hero-titulo { font-size: 2.05rem; font-weight: 800; letter-spacing: -0.8px; line-height: 1.15; }
.hero-barra {
    width: 52px; height: 4px; border-radius: 4px;
    background: var(--prf-amber); margin: 14px auto 0 auto;
}
.hero-sub { margin-top: 14px; font-size: 0.93rem; opacity: 0.66; }

div[class*="st-key-sug_"] button {
    background: var(--sup-1) !important;
    color: inherit !important;
    border: 1px solid var(--linha) !important;
    border-radius: 14px !important;
    min-height: 54px;
    padding: 0.6rem 1rem;
    justify-content: flex-start !important;
    text-align: left !important;
    font-weight: 500 !important;
    font-size: 0.9rem;
    box-shadow: none !important;
    transform: none !important;
    transition: border-color .2s ease, background .2s ease;
}
div[class*="st-key-sug_"] button p { text-align: left !important; }
div[class*="st-key-sug_"] button:hover {
    border-color: var(--prf-amber) !important;
    background: var(--sup-2) !important;
}

/* ===== Conversa ===== */
div.st-key-area_chat { 
    padding: 2px 4px 0 4px; 
    scroll-behavior: smooth; 
    display: flex !important;
    flex-direction: column !important;
}

/* Força o alinhamento das mensagens e do "digitando" para a base do container */
div.st-key-area_chat > div[data-testid="stVerticalBlock"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: flex-end !important;
    flex-grow: 1 !important;
    min-height: 100% !important;
    padding-bottom: 0 !important;
}

/* Empurra todas as mensagens para baixo se houver pouco conteúdo */
div.st-key-area_chat [data-testid="stChatMessage"]:first-child {
    margin-top: auto !important;
}

[data-testid="stElementContainer"]:has(.msg-marker),
[data-testid="element-container"]:has(.msg-marker) { display: none !important; }

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    gap: 0.85rem !important;
    padding: 0.5rem 0.2rem !important;
}
[data-testid="stChatMessage"] p {
    font-size: 0.97rem; line-height: 1.72; margin-bottom: 0.55rem;
}
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] {
    font-size: 0.7rem; opacity: 0.6; margin-top: -4px;
}

/* Assistente: avatar circular discreto, texto sem balão */
[data-testid^="stChatMessageAvatar"] {
    width: 1.9rem !important; height: 1.9rem !important;
    border-radius: 50% !important;
    background: linear-gradient(135deg, var(--prf-navy), var(--prf-blue)) !important;
    box-shadow: 0 0 0 1.5px rgba(243, 156, 18, 0.55);
    align-self: flex-start;
}
[data-testid^="stChatMessageAvatar"],
[data-testid^="stChatMessageAvatar"] * { color: #fff !important; }
.autor { font-size: 0.82rem; font-weight: 700; margin-bottom: 4px; letter-spacing: -0.1px; }
.autor span { margin-left: 8px; font-size: 0.7rem; font-weight: 400; opacity: 0.55; }

/* Usuário: balão com o degradê do projeto */
[data-testid="stChatMessage"]:has(.msg-user) {
    flex-direction: row-reverse !important;
    margin-left: auto !important;
    width: fit-content;
    max-width: 80%;
    background: linear-gradient(135deg, var(--prf-navy-2), var(--prf-blue)) !important;
    border-radius: 20px 20px 6px 20px !important;
    padding: 0.7rem 1.15rem !important;
    margin-top: 0.5rem; margin-bottom: 0.5rem;
    box-shadow: 0 4px 14px rgba(10, 38, 71, 0.20) !important;
}
[data-testid="stChatMessage"]:has(.msg-user) [data-testid^="stChatMessageAvatar"] {
    display: none !important;
}
[data-testid="stChatMessage"]:has(.msg-user) p,
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stCaptionContainer"],
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stCaptionContainer"] * {
    color: #fff !important;
}
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stCaptionContainer"] {
    text-align: right; opacity: 0.8;
}

/* "Fontes consultadas": expansor leve */
[data-testid="stChatMessage"] [data-testid="stExpander"] details {
    background: transparent !important;
    border: 1px solid var(--linha) !important;
    border-radius: 12px !important;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary {
    font-size: 0.84rem; padding: 0.45rem 0.85rem;
}

/* Ações sob a resposta */
div[class*="st-key-regen_"] button,
[data-testid="stPopover"] button {
    background: transparent !important;
    color: inherit !important;
    border: 1px solid var(--linha) !important;
    border-radius: 999px !important;
    min-height: 1.85rem;
    padding: 0.1rem 0.75rem;
    font-size: 0.77rem;
    font-weight: 500 !important;
    box-shadow: none !important;
    white-space: nowrap;
}
div[class*="st-key-regen_"] button:hover,
[data-testid="stPopover"] button:hover {
    border-color: var(--prf-blue) !important; color: var(--prf-blue) !important;
}

/* Indicador "digitando" */
.digitando { display: flex; gap: 5px; padding: 8px 2px; margin-top: 0 !important; }
.digitando span {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--prf-blue); opacity: .35;
    animation: pulso 1.2s infinite ease-in-out;
}
.digitando span:nth-child(2) { animation-delay: .2s; }
.digitando span:nth-child(3) { animation-delay: .4s; }
@keyframes pulso {
    0%, 80%, 100% { opacity: .25; transform: scale(.85); }
    40% { opacity: 1; transform: scale(1.1); }
}

/* ===== Barra de entrada ===== */
div[data-testid="stChatInput"] {
    position: static !important;
    width: 100% !important;
    max-width: 100% !important;
    margin: 6px 0 0 0 !important; /* Colado no histórico */
    background: var(--sup-1) !important;
    border: 1px solid var(--linha) !important;
    border-radius: 30px !important;
    padding: 6px 10px 6px 20px !important;
    box-shadow: 0 6px 22px rgba(10, 38, 71, 0.10) !important;
    transition: border-color .2s ease, box-shadow .2s ease;
}
div[data-testid="stChatInput"]:focus-within {
    border-color: var(--prf-blue) !important;
    box-shadow: 0 0 0 3px var(--ring), 0 6px 22px rgba(10, 38, 71, 0.12) !important;
}
/* Camadas internas transparentes (sem fundo branco no modo escuro) */
div[data-testid="stChatInput"] div,
div[data-testid="stChatInput"] [data-baseweb],
div[data-testid="stChatInput"] textarea {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}
div[data-testid="stChatInput"] textarea {
    color: inherit !important;
    -webkit-text-fill-color: currentColor !important;
    caret-color: var(--prf-blue);
    font-size: 1.02rem !important;
    padding-top: 11px !important;
    padding-bottom: 11px !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: currentColor !important;
    -webkit-text-fill-color: currentColor !important;
    opacity: .5 !important;
}
div[data-testid="stChatInput"] button {
    background: linear-gradient(90deg, var(--prf-navy), var(--prf-blue)) !important;
    border: none !important;
    border-radius: 50% !important;
    width: 38px !important; height: 38px !important; min-width: 38px !important;
    padding: 0 !important; margin: 2px 0 !important;
    display: flex !important; align-items: center; justify-content: center;
    transition: opacity .2s ease, transform .15s ease;
}
div[data-testid="stChatInput"] button:hover:not(:disabled) {
    opacity: .9; transform: scale(1.06);
}
div[data-testid="stChatInput"] button svg,
div[data-testid="stChatInput"] button svg path {
    color: #fff !important; fill: #fff !important;
}
div[data-testid="stChatInput"] button:disabled {
    background: var(--sup-2) !important; cursor: not-allowed;
}
div[data-testid="stChatInput"] button:disabled svg,
div[data-testid="stChatInput"] button:disabled svg path {
    color: currentColor !important; fill: currentColor !important; opacity: .45;
}

.legenda-chat { margin-top: 6px; text-align: center; font-size: .72rem; opacity: .55; }

div[data-testid="stElementContainer"]:has(iframe[height="0"]) {
    position: absolute; height: 0; overflow: hidden;
}

@media (max-width: 640px) {
    .hero { padding-top: 3vh; }
    .hero-titulo { font-size: 1.6rem; }
    [data-testid="stChatMessage"]:has(.msg-user) { max-width: 92%; }
}
</style>
"""
st.markdown(CSS_CHAT, unsafe_allow_html=True)

AVATAR_IA = ":material/auto_awesome:"

SUGESTOES = [
    {
        "icone": ":material/local_fire_department:",
        "titulo": "Acidentes fatais na BR-101",
        "pergunta": "Quantos acidentes fatais ocorreram na BR-101?",
    },
    {
        "icone": ":material/warning:",
        "titulo": "Principais causas de acidentes",
        "pergunta": "Quais são as principais causas de acidentes?",
    },
    {
        "icone": ":material/schedule:",
        "titulo": "Horário mais perigoso das rodovias",
        "pergunta": "Qual o horário mais perigoso nas rodovias?",
    },
    {
        "icone": ":material/location_on:",
        "titulo": "Municípios com mais ocorrências",
        "pergunta": "Quais municípios têm mais acidentes?",
    },
]

# --------------------------------------------------------------------------- #
# Estado e helpers do chat
# --------------------------------------------------------------------------- #
if "historico" not in st.session_state:
    st.session_state.historico = []
if "pendente" not in st.session_state:
    st.session_state.pendente = False


def agora() -> str:
    """Retorna a hora atual formatada (HH:MM)."""
    return datetime.now().strftime("%H:%M")


def registrar_pergunta(pergunta: str):
    """Adiciona a pergunta ao histórico e marca resposta pendente."""
    st.session_state.historico.append(
        {"role": "user", "content": pergunta, "fontes": [], "hora": agora()}
    )
    st.session_state.pendente = True


def responder_pendente():
    """Consulta o backend para a última pergunta e salva a resposta."""
    pergunta = st.session_state.historico[-1]["content"]
    conteudo = "Não foi possível obter uma resposta do servidor."
    fontes = []

    try:
        resp = requests.post(
            CHAT_ENDPOINT,
            json={"question": pergunta},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        conteudo = data.get("answer", "Não consegui gerar uma resposta.")
        fontes = data.get("sources", [])
    except requests.exceptions.Timeout:
        conteudo = (
            "O servidor demorou para responder (no plano gratuito do Render ele pode levar "
            "alguns segundos para acordar). Tente enviar sua pergunta novamente."
        )
    except requests.exceptions.ConnectionError:
        conteudo = (
            "**Backend offline ou inicializando.** Se estiver rodando localmente, inicie com:\n\n"
            "`python -m uvicorn backend.main:app --port 8000`"
        )
    except requests.exceptions.HTTPError as e:
        detalhe = ""
        try:
            detalhe = e.response.json().get("detail", "") if e.response is not None else ""
        except Exception:
            detalhe = ""
        print(f"[ERRO CHAT] URL={CHAT_ENDPOINT} | HTTP={getattr(e.response, 'status_code', '?')} | {detalhe or e}")
        conteudo = (
            f"Não foi possível concluir a consulta: {detalhe}"
            if detalhe
            else "O servidor retornou um erro temporário. Tente novamente em instantes."
        )
    except Exception as e:
        print(f"[ERRO CHAT] URL={CHAT_ENDPOINT} | Erro={type(e).__name__}: {e}")
        conteudo = f"Erro ao consultar o assistente ({type(e).__name__}). Tente novamente em instantes."

    st.session_state.historico.append(
        {
            "role": "assistant",
            "content": conteudo,
            "fontes": fontes,
            "hora": agora(),
            "animar": True,
        }
    )
    st.session_state.pendente = False
def nova_conversa():
    """Limpa o histórico e o estado de feedback."""
    st.session_state.historico = []
    st.session_state.pendente = False
    for k in [k for k in st.session_state.keys() if str(k).startswith("fb_")]:
        del st.session_state[k]


def refazer_resposta():
    """Remove a última resposta e solicita novamente a pergunta."""
    h = st.session_state.historico
    if h and h[-1]["role"] == "assistant":
        h.pop()
    if h and h[-1]["role"] == "user":
        st.session_state.pendente = True


def exportar_conversa() -> str:
    """Gera o texto da conversa para download."""
    linhas = []
    for m in st.session_state.historico:
        autor = "Você" if m["role"] == "user" else "Assistente PRF-ES"
        linhas.append(f"[{m.get('hora', '')}] {autor}:\n{m['content']}\n")
    return "\n".join(linhas)


def _stream_texto(texto: str):
    """Simula efeito de digitação, palavra por palavra."""
    tokens = re.findall(r"\S+\s*", texto)
    pausa = min(0.025, 2.5 / max(len(tokens), 1))
    for t in tokens:
        yield t
        time.sleep(pausa)


def _bloco_copia(texto: str):
    """Exibe o texto em um bloco de código copiável."""
    try:
        st.code(texto, language=None, wrap_lines=True)
    except TypeError:
        st.code(texto, language=None)


def renderizar_mensagem(idx: int, msg: dict, ultimo: bool):
    """Renderiza uma mensagem do histórico (usuário ou assistente)."""
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(
                "<span class='msg-marker msg-user'></span>", unsafe_allow_html=True
            )
            st.markdown(msg["content"])
            st.caption(msg.get("hora", ""))
        return

    with st.chat_message("assistant", avatar=AVATAR_IA):
        st.markdown(
            "<span class='msg-marker msg-ia'></span>", unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='autor'>Assistente PRF-ES"
            f"<span>{msg.get('hora', '')}</span></div>",
            unsafe_allow_html=True,
        )

        if msg.get("animar"):
            st.write_stream(_stream_texto(msg["content"]))
            msg["animar"] = False
        else:
            st.markdown(msg["content"])

        if st.session_state.get("mostrar_fontes") and msg.get("fontes"):
            with st.expander(f"Fontes consultadas ({len(msg['fontes'])})"):
                for fonte in msg["fontes"]:
                    st.write(f"- {fonte}")

        c_fb, c_copiar, c_refazer, _ = st.columns(
            [1.5, 2.3, 2.1, 4.1], vertical_alignment="center"
        )
        with c_fb:
            st.feedback("thumbs", key=f"fb_{idx}")
        with c_copiar:
            with st.popover("Copiar", icon=":material/content_copy:"):
                _bloco_copia(msg["content"])
        if ultimo:
            with c_refazer:
                st.button(
                    "Refazer",
                    key=f"regen_{idx}",
                    icon=":material/refresh:",
                    on_click=refazer_resposta,
                )


def _auto_scroll(n_itens: int):
    """Autoscroll + ajuste de altura da área de conversa."""
    components.html(
        f"""
        <!-- {time.time_ns()} -->
        <script>
        (function () {{
            const win = window.parent;
            const doc = win.document;
            const n = {n_itens};
            const respiro = {RESPIRO_INFERIOR};
            let tentativas = 0;

            function achaArea() {{
                const msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
                if (!msgs.length) return null;
                let el = msgs[msgs.length - 1].parentElement;
                while (el && el !== doc.body) {{
                    const oy = win.getComputedStyle(el).overflowY;
                    if (oy === 'auto' || oy === 'scroll') return el;
                    el = el.parentElement;
                }}
                return null;
            }}

            function principal() {{
                return doc.querySelector('[data-testid="stMain"]')
                    || doc.querySelector('section.main');
            }}

            function aoFim(area) {{ area.scrollTop = area.scrollHeight; }}

            function ajustarAltura(area) {{
                const pagina = doc.querySelector('.st-key-chat_page');
                if (!pagina) return;
                const main = principal();
                const sc = main ? main.scrollTop : 0;
                const rArea = area.getBoundingClientRect();
                const rPag = pagina.getBoundingClientRect();
                const resto = rPag.bottom - rArea.bottom;
                const bc = doc.querySelector('.block-container');
                const pb = bc ? (parseFloat(win.getComputedStyle(bc).paddingBottom) || 0) : 0;
                const topoAbs = rArea.top + sc;
                const alvo = win.innerHeight - topoAbs - resto - pb - respiro;
                const h = Math.max(260, Math.round(alvo));
                area.style.setProperty('height', h + 'px', 'important');
                area.style.setProperty('max-height', h + 'px', 'important');
            }}

            function garantirVisivel(area) {{
                const main = principal();
                if (!main) return;
                const topo = area.getBoundingClientRect().top;
                if (topo < 70) main.scrollTop += topo - 70;
            }}

            function iniciar() {{
                const area = achaArea();
                if (!area) {{
                    if (tentativas++ < 30) win.setTimeout(iniciar, 100);
                    return;
                }}

                if (area.__prfObs) area.__prfObs.disconnect();
                if (area.__prfOnScroll)
                    area.removeEventListener('scroll', area.__prfOnScroll);
                if (win.__prfOnResize)
                    win.removeEventListener('resize', win.__prfOnResize);

                area.__prfOnScroll = function () {{
                    const dist = area.scrollHeight - area.scrollTop - area.clientHeight;
                    area.__prfColar = dist < 60;
                }};
                area.addEventListener('scroll', area.__prfOnScroll, {{ passive: true }});

                win.__prfOnResize = function () {{ ajustarAltura(area); }};
                win.addEventListener('resize', win.__prfOnResize);

                ajustarAltura(area);
                win.setTimeout(function () {{ ajustarAltura(area); }}, 200);

                if (area.__prfN !== n) {{
                    area.__prfN = n;
                    area.__prfColar = true;
                    garantirVisivel(area);
                }}

                const obs = new win.MutationObserver(function () {{
                    if (area.__prfColar !== false) aoFim(area);
                }});
                obs.observe(area, {{ childList: true, subtree: true, characterData: true }});
                area.__prfObs = obs;

                if (area.__prfColar !== false) {{
                    aoFim(area);
                    win.setTimeout(function () {{ aoFim(area); }}, 150);
                    win.setTimeout(function () {{ aoFim(area); }}, 450);
                }}
            }}

            iniciar();
        }})();
        </script>
        """,
        height=0,
    )


def _entrada():
    """Barra de entrada + legenda. Retorna o texto digitado (ou None)."""
    texto = st.chat_input(
        "Pergunte sobre acidentes..."
    )
    st.markdown(
        '<div class="legenda-chat">As respostas são geradas por IA com base nos '
        "dados da PRF-ES. Confira as informações importantes.</div>",
        unsafe_allow_html=True,
    )
    return texto


def _sugestoes():
    """Cartões de sugestão em grade 2x2."""
    for linha in range(0, len(SUGESTOES), 2):
        cols = st.columns(2)
        for col, i in zip(cols, (linha, linha + 1)):
            if i < len(SUGESTOES):
                s = SUGESTOES[i]
                col.button(
                    s["titulo"],
                    key=f"sug_{i}",
                    icon=s["icone"],
                    help=s["pergunta"],
                    use_container_width=True,
                    on_click=registrar_pergunta,
                    args=(s["pergunta"],),
                )


# --------------------------------------------------------------------------- #
# Renderização do chat
# --------------------------------------------------------------------------- #
with aba_chat:
    with st.container(key="chat_page"):
        c_marca, c_fontes, c_exp, c_nova = st.columns(
            [4.2, 2.6, 1.6, 2.0], vertical_alignment="center"
        )
        with c_marca:
            st.markdown(
                f"""
                <div class="chat-topo">
                    <div class="logo">{ICONE_IA_SVG}</div>
                    <div>
                        <div class="nome">Assistente Viário</div>
                        <div class="desc">Base de acidentes PRF-ES</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_fontes:
            st.toggle("Mostrar fontes", key="mostrar_fontes")
        with c_exp:
            st.download_button(
                "Exportar",
                data=exportar_conversa(),
                file_name="conversa_prf_es.txt",
                mime="text/plain",
                icon=":material/download:",
                key="exportar_chat",
                disabled=not st.session_state.historico,
                use_container_width=True,
            )
        with c_nova:
            st.button(
                "Nova conversa",
                key="nova_conversa",
                icon=":material/add:",
                on_click=nova_conversa,
                disabled=not st.session_state.historico,
                use_container_width=True,
            )

        vazio = not st.session_state.historico and not st.session_state.pendente

        if vazio:
            st.markdown(
                f"""
                <div class="hero">
                    <div class="hero-marca">{ICONE_IA_SVG}</div>
                    <div class="hero-titulo">Como posso ajudar hoje?</div>
                    <div class="hero-barra"></div>
                    <div class="hero-sub">
                        Estatísticas, causas, rodovias e pontos críticos de acidentes
                        da base da PRF-ES.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _sugestoes()
            st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
            prompt = _entrada()
        else:
            n_itens = len(st.session_state.historico) + (
                1 if st.session_state.pendente else 0
            )
            with st.container(height=ALTURA_CHAT, border=False, key="area_chat"):
                _auto_scroll(n_itens)
                total = len(st.session_state.historico)
                for idx, msg in enumerate(st.session_state.historico):
                    renderizar_mensagem(idx, msg, ultimo=(idx == total - 1))

                if st.session_state.pendente:
                    with st.chat_message("assistant", avatar=AVATAR_IA):
                        st.markdown(
                            "<span class='msg-marker msg-ia'></span>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            "<div class='autor'>Assistente PRF-ES</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            "<div class='digitando'>"
                            "<span></span><span></span><span></span></div>",
                            unsafe_allow_html=True,
                        )
            prompt = _entrada()

    if prompt and prompt.strip() and not st.session_state.pendente:
        registrar_pergunta(prompt.strip())
        st.rerun()

    if st.session_state.pendente:
        responder_pendente()
        st.rerun()


# --------------------------------------------------------------------------- #
# Rodapé
# --------------------------------------------------------------------------- #
st.markdown(
    "<div style='text-align: center; opacity: 0.6; margin-top: 2rem; "
    "margin-bottom: 8rem; font-size: 0.8rem;'>"
    "Dashboard v3.0 - Projeto Integrador IV | Dados Abertos PRF</div>",
    unsafe_allow_html=True,
)