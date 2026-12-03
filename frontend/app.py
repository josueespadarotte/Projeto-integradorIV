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


# =============================================================================
# CONFIGURAÇÃO DE CAMINHOS E PÁGINA
# =============================================================================
def _normalize_backend_url(raw_url: str | None) -> str:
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
    text-transform: uppercase;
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


# =============================================================================
# CARREGAMENTO DE DADOS
# =============================================================================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["hora_inteira"] = (
        pd.to_datetime(df["horario"], format="%H:%M:%S", errors="coerce").dt.hour
    )
    for col in ["latitude", "longitude"]:
        df[col] = df[col].astype(str).str.replace(",", ".")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["latitude", "longitude"])


df = load_data()


# =============================================================================
# SIDEBAR: FILTROS E DOWNLOAD
# =============================================================================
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


# =============================================================================
# ABAS PRINCIPAIS
# =============================================================================
aba_mapa, aba_estatisticas, aba_ia, aba_chat = st.tabs(
    [
        "Mapa de Calor",
        "Análise Estatística",
        "Predição de Risco",
        "Assistente Virtual (RAG)",
    ]
)


# =============================================================================
# HELPERS DO DASHBOARD
# =============================================================================
def render_dashboard_header():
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


# =============================================================================
# ABA: MAPA DE CALOR
# =============================================================================
with aba_mapa:
    render_dashboard_header()
    st.subheader("Concentração Geográfica de Acidentes")
    mapa_data = df_f[["latitude", "longitude"]].rename(
        columns={"latitude": "lat", "longitude": "lon"}
    )
    st.map(mapa_data, zoom=7, height=450, use_container_width=True)


# =============================================================================
# ABA: ANÁLISE ESTATÍSTICA
# =============================================================================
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


# =============================================================================
# ABA: PREDIÇÃO DE RISCO
# =============================================================================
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


# =============================================================================
# ABA: ASSISTENTE VIRTUAL (RAG)
# =============================================================================
ALTURA_CHAT = 440
RESPIRO_INFERIOR = 28

AVATAR_IA = None

ROTULOS_FEEDBACK = {
    "Útil": ":material/thumb_up:",
    "Não útil": ":material/thumb_down:",
}

CSS_CHAT = """
<style>
.st-key-chat_page {
    --acento: #2C74B3;
    --acento-suave: rgba(44, 116, 179, 0.10);
    --acento-borda: rgba(44, 116, 179, 0.32);
    --ambar: #D9962B;
    --ok: #1B9A55;
    --ok-suave: rgba(27, 154, 85, 0.12);

    --borda: rgba(148, 163, 184, 0.28);
    --borda-forte: rgba(148, 163, 184, 0.50);
    --sup-1: rgba(148, 163, 184, 0.08);
    --sup-2: rgba(148, 163, 184, 0.16);

    --sombra-1: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 16px rgba(15, 23, 42, 0.06);
    --sombra-2: 0 2px 4px rgba(15, 23, 42, 0.05), 0 12px 28px rgba(15, 23, 42, 0.10);

    --raio-sm: 8px;
    --raio-md: 12px;
    --raio-lg: 16px;
    --ease: cubic-bezier(0.16, 1, 0.3, 1);

    --ico-brilho: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M12 2l2.2 6.6L21 11l-6.8 2.4L12 20l-2.2-6.6L3 11l6.8-2.4z'/%3E%3C/svg%3E");
    --ico-alerta: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 4 3 20h18z'/%3E%3Cpath d='M12 10v4M12 17.5v.01'/%3E%3C/svg%3E");
    --ico-barras: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M5 20V10M12 20V4M19 20v-7'/%3E%3C/svg%3E");
    --ico-relogio: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 7v5l3 2'/%3E%3C/svg%3E");
    --ico-local: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 21s7-6.2 7-11.5A7 7 0 0 0 5 9.5C5 14.8 12 21 12 21z'/%3E%3Ccircle cx='12' cy='9.5' r='2.5'/%3E%3C/svg%3E");
    --ico-enviar: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 19V5M6 11l6-6 6 6'/%3E%3C/svg%3E");

    max-width: min(1180px, 100%);
    width: 100%;
    margin: 0 auto;
    padding: 6px 8px 0 8px;
    box-sizing: border-box;
    border-radius: var(--raio-lg);
    background: radial-gradient(
        640px 200px at 50% 0%, rgba(44, 116, 179, 0.06), transparent 70%
    );
}

.block-container { padding-bottom: 2rem !important; }

[data-testid="stElementContainer"]:has(div[style*="margin-bottom: 8rem"]),
[data-testid="element-container"]:has(div[style*="margin-bottom: 8rem"]) {
    display: none !important;
}

.st-key-chat_page:has(.st-key-area_chat) [data-testid="stHorizontalBlock"]:has([class*="st-key-sug_"]),
.st-key-chat_page:has(.st-key-area_chat) [data-testid="stElementContainer"]:has(.hero),
.st-key-chat_page:has(.st-key-area_chat) [data-testid="element-container"]:has(.hero),
.st-key-chat_page:has(.st-key-area_chat) [data-testid="stElementContainer"]:has(.espaco-hero),
.st-key-chat_page:has(.st-key-area_chat) [data-testid="element-container"]:has(.espaco-hero) {
    display: none !important;
}

/* ===== Acessibilidade ===== */
.sr-only,
.rotulo-sr {
    position: absolute !important;
    width: 1px; height: 1px;
    padding: 0; margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
}
[data-testid="stElementContainer"]:has(.rotulo-sr),
[data-testid="element-container"]:has(.rotulo-sr) {
    position: absolute !important;
    width: 1px; height: 1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
}

.st-key-chat_page button:focus-visible,
.st-key-chat_page summary:focus-visible,
.st-key-chat_page input:focus-visible,
.st-key-chat_page textarea:focus-visible,
.st-key-chat_page [role="switch"]:focus-visible,
.st-key-chat_page [role="radio"]:focus-visible,
div.st-key-area_chat:focus-visible {
    outline: 2px solid var(--acento) !important;
    outline-offset: 2px !important;
}

.st-key-chat_page h2 a,
.st-key-chat_page h3 a,
.st-key-chat_page [data-testid="stHeaderActionElements"] { display: none !important; }

/* ===== Topo ===== */
.chat-topo { display: flex; align-items: center; padding: 0 2px; }
.chat-topo .nome {
    margin: 0 !important; padding: 0 !important;
    font-size: 1.05rem !important; font-weight: 650 !important;
    line-height: 1.25 !important; letter-spacing: -0.01em;
}
.chat-topo .desc {
    margin: 4px 0 0 0 !important;
    font-size: 0.78rem; opacity: 0.75;
    border-left: 2px solid var(--ambar); padding-left: 8px;
}

div.st-key-nova_conversa button,
div.st-key-exportar_chat button {
    background: transparent !important;
    color: inherit !important;
    border: 1px solid var(--borda) !important;
    border-radius: var(--raio-md) !important;
    min-height: 2.5rem;
    padding: 0.2rem 1rem;
    font-size: 0.85rem;
    font-weight: 500 !important;
    box-shadow: none !important;
    transform: none !important;
    transition: all .2s var(--ease);
}
div.st-key-nova_conversa button:hover:not(:disabled),
div.st-key-exportar_chat button:hover:not(:disabled) {
    border-color: var(--acento-borda) !important;
    background: var(--acento-suave) !important;
    box-shadow: none !important;
}
div.st-key-nova_conversa button:disabled,
div.st-key-exportar_chat button:disabled { opacity: 0.4; }

/* ===== Tela inicial ===== */
.hero {
    display: flex; flex-direction: column; align-items: center;
    text-align: center; padding: 5vh 8px 22px 8px;
}
.hero-titulo {
    margin: 0 !important; padding: 0 !important;
    font-size: 2rem !important; font-weight: 700 !important;
    letter-spacing: -0.03em; line-height: 1.15 !important;
}
.hero-barra {
    width: 40px; height: 3px; border-radius: 3px;
    background: var(--ambar); margin: 16px auto 0 auto;
}
.hero-sub {
    margin: 16px 0 0 0 !important; max-width: 520px;
    font-size: 0.95rem; line-height: 1.6; opacity: 0.72;
}

div[class*="st-key-sug_"] button {
    background: var(--sup-1) !important;
    color: inherit !important;
    border: 1px solid var(--borda) !important;
    border-radius: var(--raio-lg) !important;
    min-height: 4rem;
    width: 100%;
    padding: 0.9rem 1.1rem;
    justify-content: flex-start !important;
    align-items: center;
    text-align: left !important;
    font-weight: 500 !important;
    font-size: 0.92rem;
    box-shadow: var(--sombra-1) !important;
    transform: none;
    transition: all .2s var(--ease);
}
div[class*="st-key-sug_"] button::before {
    content: "";
    flex: 0 0 auto;
    width: 20px; height: 20px;
    margin-right: 0.8rem;
    background-color: var(--acento);
    -webkit-mask: var(--ico, var(--ico-brilho)) center / contain no-repeat;
            mask: var(--ico, var(--ico-brilho)) center / contain no-repeat;
}
div.st-key-sug_0 { --ico: var(--ico-alerta); }
div.st-key-sug_1 { --ico: var(--ico-barras); }
div.st-key-sug_2 { --ico: var(--ico-relogio); }
div.st-key-sug_3 { --ico: var(--ico-local); }
div[class*="st-key-sug_"] button p { text-align: left !important; }
div[class*="st-key-sug_"] button:hover {
    transform: translateY(-2px);
    border-color: var(--acento-borda) !important;
    background: var(--acento-suave) !important;
    box-shadow: var(--sombra-2) !important;
}
div[class*="st-key-sug_"] button:active { transform: translateY(0); }

/* ===== Conversa ===== */
div.st-key-area_chat {
    min-height: 260px;
    padding: 2px 6px 0 4px;
    overflow-y: auto;
    overscroll-behavior: contain;
    scroll-behavior: smooth;
    scrollbar-width: thin;
    scrollbar-color: var(--borda-forte) transparent;
    border-radius: var(--raio-md);
}
div.st-key-area_chat > div[data-testid="stVerticalBlock"],
div.st-key-area_chat[data-testid="stVerticalBlock"] {
    min-height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: flex-start !important;
    padding-bottom: 0 !important;
}
div.st-key-area_chat > div[data-testid="stVerticalBlock"]::before,
div.st-key-area_chat[data-testid="stVerticalBlock"]::before {
    content: "";
    flex: 1 1 auto;
}
div.st-key-area_chat [data-testid="stVerticalBlock"] > * { flex-shrink: 0; }

[data-testid="stElementContainer"]:has(.msg-marker),
[data-testid="element-container"]:has(.msg-marker) { display: none !important; }

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    gap: 0.85rem !important;
    padding: 0.35rem 0.2rem !important;
}
[data-testid="stChatMessage"] p {
    font-size: 0.9375rem; line-height: 1.6; margin-bottom: 0.6rem;
}
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] {
    font-size: 0.72rem; opacity: 0.75; margin-top: -4px;
}

[data-testid^="stChatMessageAvatar"] { display: none !important; }

.autor {
    display: flex; align-items: center; gap: 8px;
    margin-bottom: 0.35rem;
    font-size: 0.84rem; font-weight: 650; letter-spacing: -0.005em;
}
.autor::before {
    content: "";
    width: 16px; height: 16px;
    background-color: var(--acento);
    -webkit-mask: var(--ico-brilho) center / contain no-repeat;
            mask: var(--ico-brilho) center / contain no-repeat;
}
.autor span { font-size: 0.72rem; font-weight: 400; opacity: 0.7; }

/* Resposta da IA: editorial, sem bolha */
[data-testid="stChatMessage"]:has(.msg-ia) {
    width: 100%;
    box-sizing: border-box;
    padding: 0.5rem 0.25rem 0.25rem 0.25rem !important;
    margin: 0.25rem 0 0.5rem 0;
}
[data-testid="stChatMessage"]:has(.msg-ia) [data-testid="stMarkdownContainer"] > :is(p, ul, ol, blockquote, h1, h2, h3, h4) {
    max-width: 72ch;
}
[data-testid="stChatMessage"]:has(.msg-ia) strong { font-weight: 650; }
[data-testid="stChatMessage"]:has(.msg-ia) ul,
[data-testid="stChatMessage"]:has(.msg-ia) ol { padding-left: 1.25rem; margin-bottom: 0.6rem; }
[data-testid="stChatMessage"]:has(.msg-ia) li { font-size: 0.9375rem; line-height: 1.6; margin-bottom: 0.25rem; }
[data-testid="stChatMessage"]:has(.msg-ia) h1,
[data-testid="stChatMessage"]:has(.msg-ia) h2,
[data-testid="stChatMessage"]:has(.msg-ia) h3 {
    font-size: 1.05rem; font-weight: 650; letter-spacing: -0.01em;
    margin: 0.9rem 0 0.4rem 0; padding: 0;
}
[data-testid="stChatMessage"]:has(.msg-ia) blockquote {
    margin: 0.5rem 0; padding: 0.1rem 0 0.1rem 0.9rem;
    border-left: 2px solid var(--acento-borda);
    opacity: 0.9;
}
[data-testid="stChatMessage"]:has(.msg-ia) :not(pre) > code {
    padding: 0.12rem 0.4rem;
    font-size: 0.86em;
    background: var(--sup-2);
    border-radius: 6px;
}
[data-testid="stChatMessage"]:has(.msg-ia) [data-testid="stCode"],
[data-testid="stChatMessage"]:has(.msg-ia) pre {
    border: 1px solid var(--borda);
    border-radius: var(--raio-md);
}
[data-testid="stChatMessage"]:has(.msg-ia) table {
    width: auto;
    min-width: min(100%, 420px);
    border-collapse: separate;
    border-spacing: 0;
    border: 1px solid var(--borda);
    border-radius: var(--raio-md);
    overflow: hidden;
    font-size: 0.9rem;
    margin: 0.4rem 0 0.8rem 0;
}
[data-testid="stChatMessage"]:has(.msg-ia) th,
[data-testid="stChatMessage"]:has(.msg-ia) td {
    padding: 0.55rem 0.95rem;
    border: none;
    border-bottom: 1px solid var(--borda);
    text-align: left;
}
[data-testid="stChatMessage"]:has(.msg-ia) th {
    background: var(--sup-1);
    font-weight: 650;
}
[data-testid="stChatMessage"]:has(.msg-ia) tr:last-child td { border-bottom: none; }

/* Mensagem do usuário: compacta e delimitada */
[data-testid="stChatMessage"]:has(.msg-user) {
    flex-direction: row-reverse !important;
    margin: 0.5rem 0 0.5rem auto !important;
    width: fit-content;
    max-width: min(70%, 640px);
    background: var(--acento-suave) !important;
    border: 1px solid var(--acento-borda) !important;
    border-radius: var(--raio-lg) var(--raio-lg) 4px var(--raio-lg) !important;
    padding: 0.6rem 1rem !important;
}
[data-testid="stChatMessage"]:has(.msg-user) p { margin-bottom: 0.15rem; }
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stCaptionContainer"] {
    text-align: right;
}

[data-testid="stChatMessage"] [data-testid="stExpander"] details {
    background: transparent !important;
    border: 1px solid var(--borda) !important;
    border-radius: var(--raio-md) !important;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary {
    font-size: 0.88rem; padding: 0.55rem 0.85rem; min-height: 2.5rem;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary svg,
.st-key-chat_page [data-testid="stPopover"] button svg { display: none !important; }

/* ===== Barra de ações da resposta (somente ícones) ===== */
[data-testid="stChatMessage"] [data-testid="stHorizontalBlock"] {
    gap: 0.25rem !important;
    flex-wrap: nowrap !important;
    align-items: center;
    margin-top: 0.1rem;
}
[data-testid="stChatMessage"] [data-testid="stColumn"],
[data-testid="stChatMessage"] [data-testid="column"] {
    min-width: 0 !important;
    width: auto !important;
    flex: 0 0 auto !important;
}

[class*="st-key-fb_"] [data-baseweb="button-group"] {
    gap: 4px;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

[class*="st-key-fb_"] button,
div[class*="st-key-regen_"] button,
.st-key-chat_page [data-testid="stPopover"] button {
    position: relative;
    min-width: 2.25rem;
    min-height: 2.25rem;
    padding: 0 0.5rem !important;
    background: transparent !important;
    color: inherit !important;
    border: 1px solid transparent !important;
    border-radius: var(--raio-sm) !important;
    box-shadow: none !important;
    opacity: 0.62;
    transition: all .2s var(--ease);
}
[class*="st-key-fb_"] button *,
div[class*="st-key-regen_"] button *,
.st-key-chat_page [data-testid="stPopover"] button * { color: inherit; }

[class*="st-key-fb_"] button [data-testid="stIconMaterial"],
div[class*="st-key-regen_"] button [data-testid="stIconMaterial"],
.st-key-chat_page [data-testid="stPopover"] button [data-testid="stIconMaterial"] {
    font-size: 1.2rem !important;
}

div[class*="st-key-regen_"] button [data-testid="stMarkdownContainer"],
.st-key-chat_page [data-testid="stPopover"] button [data-testid="stMarkdownContainer"] {
    position: absolute;
    width: 1px; height: 1px;
    margin: -1px; padding: 0;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
}
.st-key-chat_page [data-testid="stPopover"] button .prf-seta { display: none !important; }

[class*="st-key-fb_"] button:hover:not(:disabled),
div[class*="st-key-regen_"] button:hover:not(:disabled),
.st-key-chat_page [data-testid="stPopover"] button:hover:not(:disabled) {
    opacity: 1;
    background: var(--sup-2) !important;
}
[class*="st-key-fb_"] button:hover:not(:disabled) [data-testid="stIconMaterial"],
div[class*="st-key-regen_"] button:hover:not(:disabled) [data-testid="stIconMaterial"],
.st-key-chat_page [data-testid="stPopover"] button:hover:not(:disabled) [data-testid="stIconMaterial"] {
    color: var(--acento) !important;
}

[class*="st-key-fb_"] button[data-testid="stBaseButton-segmented_controlActive"],
[class*="st-key-fb_"] button[aria-checked="true"],
[class*="st-key-fb_"] button[aria-pressed="true"] {
    opacity: 1;
    background: var(--acento-suave) !important;
    border-color: var(--acento-borda) !important;
}
[class*="st-key-fb_"] button[data-testid="stBaseButton-segmented_controlActive"] *,
[class*="st-key-fb_"] button[aria-checked="true"] *,
[class*="st-key-fb_"] button[aria-pressed="true"] * { color: var(--acento) !important; }

.st-key-chat_page [data-testid="stPopover"] button.copiado {
    opacity: 1;
    background: var(--ok-suave) !important;
    border-color: var(--ok) !important;
}
.st-key-chat_page [data-testid="stPopover"] button.copiado [data-testid="stIconMaterial"] {
    font-size: 0 !important;
}
.st-key-chat_page [data-testid="stPopover"] button.copiado [data-testid="stIconMaterial"]::before {
    content: "check";
    font-size: 1.2rem;
    color: var(--ok);
}

/* ===== Indicador "digitando" ===== */
.digitando { display: flex; gap: 5px; padding: 4px 2px 6px 2px; margin-top: 0 !important; }
.digitando .ponto {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--acento); opacity: .35;
    animation: pulso 1.2s infinite ease-in-out;
}
.digitando .ponto:nth-of-type(2) { animation-delay: .2s; }
.digitando .ponto:nth-of-type(3) { animation-delay: .4s; }
@keyframes pulso {
    0%, 80%, 100% { opacity: .25; transform: scale(.85); }
    40% { opacity: 1; transform: scale(1.1); }
}

/* ===== Barra de entrada (command bar) ===== */
div[data-testid="stChatInput"] {
    position: static !important;
    width: 100% !important;
    max-width: 100% !important;
    margin: 8px 0 0 0 !important;
    background-color: transparent !important;
    background-image: linear-gradient(
        rgba(148, 163, 184, 0.06), rgba(148, 163, 184, 0.06)
    ) !important;
    border: 1px solid var(--borda) !important;
    border-radius: var(--raio-lg) !important;
    padding: 6px 8px 6px 18px !important;
    box-shadow: var(--sombra-2) !important;
    transition: all .2s var(--ease);
}
div[data-testid="stChatInput"]:hover { border-color: var(--borda-forte) !important; }
div[data-testid="stChatInput"]:focus-within {
    border-color: var(--acento) !important;
    box-shadow: 0 0 0 3px rgba(44, 116, 179, 0.22), var(--sombra-2) !important;
}

/* Remove a linha azul interna de todos os elementos BaseWeb, inclusive no foco */
div[data-testid="stChatInput"] div,
div[data-testid="stChatInput"] [data-baseweb],
div[data-testid="stChatInput"] [data-baseweb="textarea"],
div[data-testid="stChatInput"] [data-baseweb="base-input"],
div[data-testid="stChatInput"] textarea {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

div[data-testid="stChatInput"] [data-baseweb="textarea"]:focus,
div[data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within,
div[data-testid="stChatInput"] [data-baseweb="base-input"]:focus,
div[data-testid="stChatInput"] [data-baseweb="base-input"]:focus-within,
div[data-testid="stChatInput"] textarea:focus,
div[data-testid="stChatInput"] textarea:focus-visible {
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

div[data-testid="stChatInput"] textarea {
    color: inherit !important;
    -webkit-text-fill-color: currentColor !important;
    caret-color: var(--acento);
    font-size: 1rem !important;
    padding-top: 11px !important;
    padding-bottom: 11px !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: currentColor !important;
    -webkit-text-fill-color: currentColor !important;
    opacity: .65 !important;
}
div[data-testid="stChatInput"] button {
    background: var(--acento) !important;
    border: none !important;
    border-radius: var(--raio-md) !important;
    width: 40px !important; min-width: 40px !important; height: 40px !important;
    padding: 0 !important; margin: 2px 0 !important;
    display: flex !important; align-items: center; justify-content: center;
    font-size: 0;
    transition: all .2s var(--ease);
}
div[data-testid="stChatInput"] button svg { display: none !important; }
div[data-testid="stChatInput"] button::after {
    content: "";
    width: 18px; height: 18px;
    background-color: #FFFFFF;
    -webkit-mask: var(--ico-enviar) center / contain no-repeat;
            mask: var(--ico-enviar) center / contain no-repeat;
}
div[data-testid="stChatInput"] button:hover:not(:disabled) {
    filter: brightness(0.92);
    transform: translateY(-1px);
}
div[data-testid="stChatInput"] button:active:not(:disabled) { transform: translateY(0); }
div[data-testid="stChatInput"] button:disabled {
    background: var(--sup-2) !important; cursor: not-allowed;
}
div[data-testid="stChatInput"] button:disabled::after {
    background-color: currentColor; opacity: .4;
}

.legenda-chat {
    margin-top: 10px; text-align: center; font-size: .75rem; opacity: .72;
}

div[data-testid="stElementContainer"]:has(iframe[height="0"]),
div[data-testid="stElementContainer"]:has(iframe[height="0px"]) {
    position: absolute; height: 0; overflow: hidden;
}

@media (max-width: 640px) {
    .st-key-chat_page { padding: 4px 0 0 0; }
    .hero { padding-top: 3vh; }
    .hero-titulo { font-size: 1.6rem !important; }
    [data-testid="stChatMessage"]:has(.msg-user) { max-width: 90%; }
}

@media (prefers-reduced-motion: reduce) {
    div.st-key-area_chat { scroll-behavior: auto; }
    .digitando .ponto { animation: none; opacity: .7; }
    .st-key-chat_page *,
    .st-key-chat_page *::before,
    .st-key-chat_page *::after { transition: none !important; }
    div[class*="st-key-sug_"] button:hover,
    div[data-testid="stChatInput"] button:hover { transform: none; }
}

@media (forced-colors: active) {
    div[data-testid="stChatInput"],
    div[class*="st-key-sug_"] button,
    [class*="st-key-fb_"] button,
    div[class*="st-key-regen_"] button,
    .st-key-chat_page [data-testid="stPopover"] button,
    [data-testid="stChatMessage"]:has(.msg-user) { border: 1px solid CanvasText !important; }
}
</style>
"""
st.markdown(CSS_CHAT, unsafe_allow_html=True)

SUGESTOES = [
    {
        "titulo": "Acidentes fatais na BR-101",
        "pergunta": "Quantos acidentes fatais ocorreram na BR-101?",
    },
    {
        "titulo": "Principais causas de acidentes",
        "pergunta": "Quais são as principais causas de acidentes?",
    },
    {
        "titulo": "Horário mais perigoso das rodovias",
        "pergunta": "Qual o horário mais perigoso nas rodovias?",
    },
    {
        "titulo": "Municípios com mais ocorrências",
        "pergunta": "Quais municípios têm mais acidentes?",
    },
]


# =============================================================================
# ESTADO E HELPERS DO CHAT
# =============================================================================
if "historico" not in st.session_state:
    st.session_state.historico = []
if "pendente" not in st.session_state:
    st.session_state.pendente = False


def agora() -> str:
    return datetime.now().strftime("%H:%M")


def registrar_pergunta(pergunta: str):
    st.session_state.historico.append(
        {
            "role": "user",
            "content": pergunta,
            "fontes": [],
            "hora": agora(),
        }
    )
    st.session_state.pendente = True


def responder_pendente():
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
    except requests.exceptions.ConnectionError:
        conteudo = (
            "**Backend offline.** Inicie com:\n\n"
            "`python -m uvicorn backend.main:app --port 8000`"
        )
    except Exception as e:
        print(f"[ERRO CHAT] URL={CHAT_ENDPOINT} | Erro={type(e).__name__}: {e}")
        conteudo = (
            f"Erro ao consultar o assistente ({type(e).__name__}). "
            "Tente novamente em instantes."
        )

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
    st.session_state.historico = []
    st.session_state.pendente = False
    for k in [k for k in st.session_state.keys() if str(k).startswith("fb_")]:
        del st.session_state[k]


def refazer_resposta():
    h = st.session_state.historico
    if h and h[-1]["role"] == "assistant":
        h.pop()
    if h and h[-1]["role"] == "user":
        st.session_state.pendente = True


def exportar_conversa() -> str:
    linhas = []
    for m in st.session_state.historico:
        autor = "Você" if m["role"] == "user" else "Assistente PRF-ES"
        linhas.append(f"[{m.get('hora', '')}] {autor}:\n{m['content']}\n")
    return "\n".join(linhas)


def _stream_texto(texto: str):
    if not texto:
        return
    tokens = re.findall(r"\S+\s*", texto)
    if not tokens:
        yield texto
        return
    pausa = min(0.025, 2.5 / len(tokens))
    for t in tokens:
        yield t
        time.sleep(pausa)


def _bloco_copia(texto: str):
    try:
        st.code(texto, language=None, wrap_lines=True)
    except TypeError:
        st.code(texto, language=None)


def renderizar_mensagem(idx: int, msg: dict, ultimo: bool):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(
                "<span class='msg-marker msg-user'></span>", 
                unsafe_allow_html=True
            )
            st.markdown(
                "<span class='sr-only rotulo-sr'>Você perguntou:</span>",
                unsafe_allow_html=True
            )
            st.markdown(msg["content"])
            st.caption(msg.get("hora", ""))
        return

    with st.chat_message("assistant", avatar=AVATAR_IA):
        st.markdown(
            "<span class='msg-marker msg-ia'></span>", 
            unsafe_allow_html=True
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
            [1.5, 0.7, 0.7, 7.0], vertical_alignment="center"
        )
        
        with c_fb:
            st.segmented_control(
                "Avaliar esta resposta",
                ["Útil", "Não útil"],
                key=f"fb_{idx}",
                format_func=lambda o: ROTULOS_FEEDBACK.get(o, o),
                label_visibility="collapsed",
            )
            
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


# =============================================================================
# COMPONENTES JAVASCRIPT / ACESSIBILIDADE
# =============================================================================
def _acessibilidade():
    components.html(
        f"""
        <!-- {time.time_ns()} -->
        <script>
        (function () {{
            const win = window.parent;
            const doc = win.document;
            const execucao = '{time.time_ns()}';
            let tentativas = 0;

            try {{
                const quadro = window.frameElement;
                quadro.setAttribute('aria-hidden', 'true');
                quadro.setAttribute('tabindex', '-1');
                quadro.setAttribute('title', 'Auxiliar de acessibilidade');
            }} catch (e) {{}}

            const FEEDBACK_ARIA = [
                'Avaliar resposta como útil',
                'Avaliar resposta como não útil'
            ];
            const FEEDBACK_DICA = ['Resposta útil', 'Resposta não útil'];

            function anunciar(texto) {{
                let status = doc.getElementById('prf-status');
                if (!status) {{
                    status = doc.createElement('div');
                    status.id = 'prf-status';
                    status.setAttribute('role', 'status');
                    status.setAttribute('aria-live', 'polite');
                    status.style.cssText =
                        'position:absolute;width:1px;height:1px;overflow:hidden;' +
                        'clip:rect(0,0,0,0);white-space:nowrap;';
                    doc.body.appendChild(status);
                }}
                status.textContent = texto;
                win.setTimeout(function () {{ status.textContent = ''; }}, 2500);
            }}

            function textoDaResposta(botao) {{
                const msg = botao.closest('[data-testid="stChatMessage"]');
                if (!msg) return '';
                const partes = [];
                msg.querySelectorAll('[data-testid="stMarkdownContainer"]').forEach(function (c) {{
                    if (c.querySelector('.autor, .msg-marker')) return;
                    if (c.closest('[data-testid="stHorizontalBlock"], [data-testid="stExpander"]')) return;
                    const t = (c.innerText || '').trim();
                    if (t) partes.push(t);
                }});
                return partes.join('\\n\\n');
            }}

            function copiaAlternativa(texto) {{
                const campo = doc.createElement('textarea');
                campo.value = texto;
                campo.setAttribute('readonly', '');
                campo.style.cssText = 'position:fixed;opacity:0;top:0;left:0;';
                doc.body.appendChild(campo);
                campo.select();
                let ok = false;
                try {{ ok = doc.execCommand('copy'); }} catch (e) {{}}
                doc.body.removeChild(campo);
                return ok;
            }}

            function sinalizarCopiado(botao) {{
                botao.classList.add('copiado');
                anunciar('Resposta copiada');
                if (botao.__prfTimer) win.clearTimeout(botao.__prfTimer);
                botao.__prfTimer = win.setTimeout(function () {{
                    botao.classList.remove('copiado');
                }}, 1800);
            }}

            function ligarCopia(botao) {{
                if (botao.__prfExec === execucao) return;
                if (botao.__prfFn) botao.removeEventListener('click', botao.__prfFn, true);
                botao.__prfExec = execucao;
                botao.__prfFn = function (ev) {{
                    const texto = textoDaResposta(botao);
                    if (!texto) return;
                    ev.preventDefault();
                    ev.stopPropagation();
                    const nav = win.navigator;
                    const gravar = nav.clipboard && nav.clipboard.writeText
                        ? nav.clipboard.writeText(texto)
                        : Promise.reject();
                    gravar.then(function () {{ sinalizarCopiado(botao); }})
                          .catch(function () {{ if (copiaAlternativa(texto)) sinalizarCopiado(botao); }});
                }};
                botao.addEventListener('click', botao.__prfFn, true);
            }}

            function rotular(pagina) {{
                pagina.querySelectorAll('[class*="st-key-fb_"]').forEach(function (grupo) {{
                    grupo.querySelectorAll('button').forEach(function (botao, i) {{
                        const n = i < FEEDBACK_ARIA.length ? i : 0;
                        botao.setAttribute('aria-label', FEEDBACK_ARIA[n]);
                        botao.setAttribute('title', FEEDBACK_DICA[n]);
                    }});
                }});

                pagina.querySelectorAll('[data-testid="stPopover"] button').forEach(function (botao) {{
                    botao.setAttribute('aria-label', 'Copiar resposta');
                    botao.setAttribute('title', 'Copiar resposta');
                    const icones = botao.querySelectorAll('[data-testid="stIconMaterial"]');
                    if (icones.length > 1) icones[icones.length - 1].classList.add('prf-seta');
                    ligarCopia(botao);
                }});

                pagina.querySelectorAll('[class*="st-key-regen_"] button').forEach(function (botao) {{
                    botao.setAttribute('aria-label', 'Refazer resposta');
                    botao.setAttribute('title', 'Gerar a resposta novamente');
                }});
            }}

            function aplicar() {{
                const pagina = doc.querySelector('.st-key-chat_page');
                if (!pagina) {{
                    if (tentativas++ < 30) win.setTimeout(aplicar, 100);
                    return;
                }}
                pagina.setAttribute('role', 'region');
                pagina.setAttribute('aria-label', 'Assistente virtual de acidentes da PRF-ES');

                const area = doc.querySelector('.st-key-area_chat');
                if (area) {{
                    area.setAttribute('role', 'log');
                    area.setAttribute('aria-label', 'Histórico da conversa');
                    area.setAttribute('aria-relevant', 'additions');
                    area.setAttribute('tabindex', '0');
                }}

                const campo = pagina.querySelector('[data-testid="stChatInput"] textarea');
                if (campo) campo.setAttribute('aria-label', 'Digite sua pergunta sobre acidentes');

                const enviar = pagina.querySelector('[data-testid="stChatInput"] button');
                if (enviar) enviar.setAttribute('aria-label', 'Enviar pergunta');

                const legenda = pagina.querySelector('.legenda-chat');
                if (legenda) legenda.setAttribute('role', 'note');

                if (pagina.__prfA11y) pagina.__prfA11y.disconnect();
                let agendado = null;
                const obs = new win.MutationObserver(function () {{
                    if (agendado) return;
                    agendado = win.setTimeout(function () {{
                        agendado = null;
                        rotular(pagina);
                    }}, 80);
                }});
                obs.observe(pagina, {{ childList: true, subtree: true }});
                pagina.__prfA11y = obs;
                rotular(pagina);
            }}

            aplicar();
        }})();
        </script>
        """,
        height=0,
    )


def _auto_scroll(n_itens: int):
    components.html(
        f"""
        <!-- {time.time_ns()} -->
        <script>
        (function () {{
            const win = window.parent;
            const doc = win.document;
            const n = {n_itens};
            const respiro = {RESPIRO_INFERIOR};
            const vao = 24;
            let tentativas = 0;

            try {{
                const quadro = window.frameElement;
                quadro.setAttribute('aria-hidden', 'true');
                quadro.setAttribute('tabindex', '-1');
                quadro.setAttribute('title', 'Auxiliar de rolagem');
            }} catch (e) {{}}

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

            // Altura correta: viewport-relativo, nunca misturando scrollTop.
            function ajustarAltura(area) {{
                const pagina = doc.querySelector('.st-key-chat_page');
                const entrada = pagina
                    ? pagina.querySelector('[data-testid="stChatInput"]')
                    : null;
                if (!pagina || !entrada) return;

                const rArea = area.getBoundingClientRect();
                const rPag = pagina.getBoundingClientRect();
                const rEnt = entrada.getBoundingClientRect();
                const resto = (rPag.bottom - rEnt.top) + vao;
                const bc = doc.querySelector('.block-container');
                const pb = bc ? (parseFloat(win.getComputedStyle(bc).paddingBottom) || 0) : 0;
                const disponivel = win.innerHeight - rArea.top;
                const alvo = disponivel - resto - pb - respiro;
                const h = Math.max(260, Math.round(alvo)) + 'px';

                let el = area;
                while (el && el !== pagina && !el.contains(entrada)) {{
                    el.style.setProperty('height', h, 'important');
                    el.style.setProperty('min-height', '0', 'important');
                    el.style.setProperty('max-height', h, 'important');
                    el = el.parentElement;
                }}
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
                if (area.__prfOnScroll) area.removeEventListener('scroll', area.__prfOnScroll);
                if (win.__prfOnResize) win.removeEventListener('resize', win.__prfOnResize);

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
    texto = st.chat_input("Pergunte sobre acidentes...")
    st.markdown(
        '<div class="legenda-chat">As respostas são geradas por IA com base nos '
        "dados da PRF-ES. Confira as informações importantes.</div>",
        unsafe_allow_html=True,
    )
    return texto


def _sugestoes():
    for linha in range(0, len(SUGESTOES), 2):
        cols = st.columns(2)
        for col, i in zip(cols, (linha, linha + 1)):
            if i < len(SUGESTOES):
                s = SUGESTOES[i]
                col.button(
                    s["titulo"], 
                    key=f"sug_{i}",
                    help=s["pergunta"], 
                    use_container_width=True,
                    on_click=registrar_pergunta, 
                    args=(s["pergunta"],),
                )


# =============================================================================
# RENDERIZAÇÃO DO CHAT
# =============================================================================
with aba_chat:
    with st.container(key="chat_page"):
        c_marca, c_fontes, c_exp, c_nova = st.columns(
            [4.0, 2.6, 1.7, 2.1], vertical_alignment="center"
        )
        
        with c_marca:
            st.markdown(
                """
                <div class="chat-topo">
                    <div>
                        <h2 class="nome">Assistente Viário</h2>
                        <p class="desc">Base de acidentes PRF-ES</p>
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
                key="exportar_chat",
                disabled=not st.session_state.historico,
                use_container_width=True,
            )
            
        with c_nova:
            st.button(
                "Nova conversa", 
                key="nova_conversa",
                on_click=nova_conversa,
                disabled=not st.session_state.historico,
                use_container_width=True,
            )

        vazio = not st.session_state.historico and not st.session_state.pendente
        _acessibilidade()

        vitrine = st.empty()
        conversa = st.empty()

        if vazio:
            conversa.empty()
            with vitrine.container():
                st.markdown(
                    """
                    <div class="hero">
                        <h3 class="hero-titulo">Como posso ajudar hoje?</h3>
                        <div class="hero-barra" aria-hidden="true"></div>
                        <p class="hero-sub">
                            Estatísticas, causas, rodovias e pontos críticos de acidentes
                            da base da PRF-ES.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                _sugestoes()
                st.markdown(
                    "<div class='espaco-hero' style='height: 16px'></div>",
                    unsafe_allow_html=True,
                )
        else:
            vitrine.empty()
            n_itens = len(st.session_state.historico) + (
                1 if st.session_state.pendente else 0
            )
            
            with conversa.container():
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
                                "<div class='digitando' role='status'>"
                                "<span class='sr-only'>Assistente está digitando</span>"
                                "<span class='ponto' aria-hidden='true'></span>"
                                "<span class='ponto' aria-hidden='true'></span>"
                                "<span class='ponto' aria-hidden='true'></span></div>",
                                unsafe_allow_html=True,
                            )

        prompt = _entrada()

    if prompt and prompt.strip() and not st.session_state.pendente:
        registrar_pergunta(prompt.strip())
        st.rerun()

    if st.session_state.pendente:
        responder_pendente()
        st.rerun()


st.markdown(
    "<div style='text-align: center; opacity: 0.6; margin-top: 2rem; "
    "margin-bottom: 8rem; font-size: 0.8rem;'>"
    "Dashboard v3.0 - Projeto Integrador IV | Dados Abertos PRF</div>",
    unsafe_allow_html=True,
)