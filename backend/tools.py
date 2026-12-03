"""Ferramentas genéricas de agregação em Pandas para Function Calling sobre a base PRF-ES."""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger("backend.tools")

# ---------------------------------------------------------------------------
# Constantes de domínio
# ---------------------------------------------------------------------------
MESES_PT = {
    1: "Janeiro",
    2: "Fevereiro",
    3: "Março",
    4: "Abril",
    5: "Maio",
    6: "Junho",
    7: "Julho",
    8: "Agosto",
    9: "Setembro",
    10: "Outubro",
    11: "Novembro",
    12: "Dezembro",
}

DIAS_SEMANA_ORDEM = [
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
]

VALID_GROUP_BY = (
    "municipio",
    "br",
    "causa_acidente",
    "tipo_acidente",
    "condicao_metereologica",
    "tipo_pista",
    "fase_dia",
    "dia_semana",
    "classificacao_acidente",
    "tracado_via",
    "uso_solo",
    "sentido_via",
    "delegacia",
    "uop",
    "hora",
    "mes",
    "ano",
    "ano_mes",
    "trecho_km",
)

VALID_METRICS = (
    "acidentes",
    "mortos",
    "feridos",
    "feridos_graves",
    "feridos_leves",
    "ilesos",
    "pessoas",
    "veiculos",
    "taxa_letalidade",
)

VALID_AGGS = ("count", "sum", "mean", "max")

VALID_GRANULARITIES = ("ano", "mes", "ano_mes", "dia_semana", "hora")

VALID_COMPARE_DIMENSIONS = (
    "municipio",
    "br",
    "ano",
    "mes",
    "dia_semana",
    "fase_dia",
    "condicao_metereologica",
    "tipo_pista",
    "tipo_acidente",
    "causa_acidente",
    "classificacao_acidente",
    "tracado_via",
    "uso_solo",
    "sentido_via",
    "delegacia",
    "uop",
)

VALID_SORT_BY = (
    "mortos",
    "feridos",
    "feridos_graves",
    "feridos_leves",
    "pessoas",
    "veiculos",
    "data_inversa",
    "km",
)

VALID_LIST_COLUMNS = (
    "municipio",
    "br",
    "causa_acidente",
    "tipo_acidente",
    "condicao_metereologica",
    "tipo_pista",
    "fase_dia",
    "dia_semana",
    "classificacao_acidente",
    "tracado_via",
    "uso_solo",
    "sentido_via",
    "delegacia",
    "uop",
    "ano",
)

_TEXT_NORM_COLS = (
    "municipio",
    "dia_semana",
    "fase_dia",
    "condicao_metereologica",
    "tipo_pista",
    "tipo_acidente",
    "causa_acidente",
    "classificacao_acidente",
    "tracado_via",
    "uso_solo",
    "sentido_via",
    "delegacia",
    "uop",
)

# Cache sincronizado com a instância de DataFrame retornada por backend.rag._get_df()
_last_raw_df: pd.DataFrame | None = None
_prepared_df_cache: pd.DataFrame | None = None


def reset_cache() -> None:
    """Limpa o cache interno do DataFrame preparado (usado em testes)."""
    global _last_raw_df, _prepared_df_cache
    _last_raw_df = None
    _prepared_df_cache = None


def _norm(text: Any) -> str:
    """Remove acentos, converte para minúsculas e normaliza espaços."""
    norm = unicodedata.normalize("NFKD", str(text))
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    return re.sub(r"\s+", " ", norm).strip()


def _clean_br(value: Any) -> str:
    """Normaliza código de rodovia ('BR-101', '101.0', 101 -> '101')."""
    text = str(value).strip().upper()
    text = re.sub(r"^BR[-\s]*", "", text)
    text = re.sub(r"\.0$", "", text)
    return text.strip()


def _ensure_list(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        items = [v for v in value if v is not None and str(v).strip() != ""]
        return items or None
    if str(value).strip() == "":
        return None
    return [value]


def _format_trecho_km(br_val: Any, km_val: Any) -> str:
    if pd.isna(km_val):
        return f"BR-{br_val} (km não informado)"
    bucket = int(float(km_val) // 10) * 10
    return f"BR-{br_val} (km {bucket} a {bucket + 10})"


# ---------------------------------------------------------------------------
# Preparação e carregamento do DataFrame
# ---------------------------------------------------------------------------
def prepare_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Cria colunas derivadas e normalizadas para filtragem e agregação seguras."""
    df = raw_df.copy()

    # Preserva número de linha 1-indexado original do CSV
    df["_linha_csv"] = range(1, len(df) + 1)

    # Datas e componentes temporais
    datas = pd.to_datetime(df["data_inversa"], errors="coerce")
    df["_data"] = datas
    df["_ano"] = datas.dt.year.astype("Int64")
    df["_mes"] = datas.dt.month.astype("Int64")
    df["_ano_mes"] = df["data_inversa"].astype(str).str.slice(0, 7)

    if "horario" in df.columns:
        df["_hora"] = pd.to_datetime(
            df["horario"], format="%H:%M:%S", errors="coerce"
        ).dt.hour.astype("Int64")
    else:
        df["_hora"] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    # Rodovia e quilometragem
    df["_br"] = df["br"].map(_clean_br)
    if "km" in df.columns:
        df["_km_num"] = pd.to_numeric(
            df["km"].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
    else:
        df["_km_num"] = pd.Series(float("nan"), index=df.index)

    df["_trecho_km"] = [
        _format_trecho_km(b, k) for b, k in zip(df["_br"], df["_km_num"])
    ]

    # Métricas numéricas garantidas
    for col in ("mortos", "feridos_leves", "feridos_graves", "feridos", "ilesos", "pessoas", "veiculos", "ignorados"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "feridos" in df.columns:
        df["_feridos"] = df["feridos"]
    else:
        leves = df["feridos_leves"] if "feridos_leves" in df.columns else 0
        graves = df["feridos_graves"] if "feridos_graves" in df.columns else 0
        df["_feridos"] = leves + graves

    df["_fatal"] = df["mortos"] > 0

    # Colunas de texto normalizadas (sem acento e minúsculas)
    for col in _TEXT_NORM_COLS:
        if col in df.columns:
            df[f"_norm_{col}"] = df[col].fillna("").map(_norm)

    # Alias compatível com backend/rag.py
    if "_norm_municipio" in df.columns:
        df["_mun"] = df["_norm_municipio"]

    return df


def get_dataframe(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Retorna o DataFrame preparado, sincronizado com backend.rag._get_df()."""
    global _last_raw_df, _prepared_df_cache

    if df is not None:
        return df if "_linha_csv" in df.columns and "_km_num" in df.columns else prepare_df(df)

    if __package__:
        from . import rag
    else:
        import rag  # type: ignore[no-redef]

    raw_df = rag._get_df()
    if _prepared_df_cache is None or _last_raw_df is not raw_df:
        _prepared_df_cache = prepare_df(raw_df)
        _last_raw_df = raw_df
    return _prepared_df_cache


# ---------------------------------------------------------------------------
# Modelo unificado de filtros
# ---------------------------------------------------------------------------
class AccidentFilters(BaseModel):
    """Filtros combináveis aceitos por todas as ferramentas analíticas."""

    model_config = ConfigDict(extra="ignore")

    municipio: list[str] | None = Field(default=None, description="Lista de municípios (ex.: ['Serra', 'Linhares']).")
    br: list[str] | None = Field(default=None, description="Lista de rodovias BR (ex.: ['101', '262']).")
    ano: list[int] | None = Field(default=None, description="Lista de anos (ex.: [2023, 2024]).")
    mes: list[int] | None = Field(default=None, description="Lista de meses de 1 a 12.")
    data_inicio: str | None = Field(default=None, description="Data inicial no formato YYYY-MM-DD.")
    data_fim: str | None = Field(default=None, description="Data final no formato YYYY-MM-DD.")
    hora_inicio: int | None = Field(default=None, ge=0, le=23, description="Hora inicial (0 a 23).")
    hora_fim: int | None = Field(default=None, ge=0, le=23, description="Hora final (0 a 23).")
    dia_semana: list[str] | None = Field(default=None, description="Dias da semana (ex.: ['domingo', 'sábado']).")
    fase_dia: list[str] | None = Field(default=None, description="Fase do dia (Pleno dia, Plena Noite, Amanhecer, Anoitecer).")
    condicao_metereologica: list[str] | None = Field(default=None, description="Condição climática (Chuva, Céu Claro, Nublado, etc.).")
    tipo_pista: list[str] | None = Field(default=None, description="Tipo de pista (Simples, Dupla, Múltipla).")
    tipo_acidente: list[str] | None = Field(default=None, description="Tipo de acidente (busca parcial, ex.: 'Colisão frontal', 'Atropelamento').")
    causa_acidente: list[str] | None = Field(default=None, description="Causa do acidente (busca parcial, ex.: 'álcool', 'ultrapassagem').")
    classificacao_acidente: list[str] | None = Field(default=None, description="Classificação de gravidade (Com Vítimas Fatais, Com Vítimas Feridas, Sem Vítimas).")
    tracado_via: list[str] | None = Field(default=None, description="Traçado da via (busca parcial, ex.: 'Curva', 'Reta', 'Declive').")
    uso_solo: str | None = Field(default=None, description="'Sim' (área urbana) ou 'Não' (área rural).")
    sentido_via: str | None = Field(default=None, description="Sentido da via ('Crescente' ou 'Decrescente').")
    delegacia: list[str] | None = Field(default=None, description="Delegacia PRF (ex.: ['DEL01-ES']).")
    uop: list[str] | None = Field(default=None, description="Unidade Operacional PRF (ex.: ['UOP01-DEL01-ES']).")
    km_min: float | None = Field(default=None, description="Quilômetro mínimo da rodovia.")
    km_max: float | None = Field(default=None, description="Quilômetro máximo da rodovia.")
    apenas_fatais: bool | None = Field(default=None, description="True para somente acidentes com mortos (>0); False para sem mortos.")
    com_feridos: bool | None = Field(default=None, description="True para somente acidentes com feridos (>0); False para sem feridos.")

    @field_validator(
        "municipio",
        "dia_semana",
        "fase_dia",
        "condicao_metereologica",
        "tipo_pista",
        "tipo_acidente",
        "causa_acidente",
        "classificacao_acidente",
        "tracado_via",
        "delegacia",
        "uop",
        mode="before",
    )
    @classmethod
    def _coerce_str_list(cls, v: Any) -> list[str] | None:
        items = _ensure_list(v)
        return [str(x).strip() for x in items] if items is not None else None

    @field_validator("br", mode="before")
    @classmethod
    def _coerce_br_list(cls, v: Any) -> list[str] | None:
        items = _ensure_list(v)
        return [_clean_br(x) for x in items] if items is not None else None

    @field_validator("ano", "mes", mode="before")
    @classmethod
    def _coerce_int_list(cls, v: Any) -> list[int] | None:
        items = _ensure_list(v)
        return [int(x) for x in items] if items is not None else None

    @field_validator("uso_solo", mode="before")
    @classmethod
    def _coerce_uso_solo(cls, v: Any) -> str | None:
        if v is None or str(v).strip() == "":
            return None
        n = _norm(v)
        if n in ("sim", "urbano", "urbana", "area urbana", "true", "1"):
            return "Sim"
        if n in ("nao", "rural", "area rural", "false", "0"):
            return "Não"
        return str(v).strip()

    @field_validator("km_min", "km_max", mode="before")
    @classmethod
    def _coerce_float(cls, v: Any) -> float | None:
        if v is None or str(v).strip() == "":
            return None
        return float(str(v).replace(",", "."))


def _parse_filters(filters: AccidentFilters | dict[str, Any] | None) -> AccidentFilters:
    if filters is None:
        return AccidentFilters()
    if isinstance(filters, AccidentFilters):
        return filters
    return AccidentFilters.model_validate(filters)


def _match_text_series(series: pd.Series, values: list[str], mode: Literal["exact", "contains"]) -> pd.Series:
    targets = [_norm(v) for v in values if str(v).strip()]
    if not targets:
        return pd.Series(True, index=series.index)
    if mode == "exact":
        return series.isin(targets)
    pattern = "|".join(re.escape(t) for t in targets)
    return series.str.contains(pattern, regex=True, na=False)


def apply_filters(
    df: pd.DataFrame,
    filters: AccidentFilters | dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aplica todos os filtros informados sobre o DataFrame preparado."""
    f = _parse_filters(filters)
    applied = f.model_dump(exclude_none=True)
    if not applied:
        return df, {}

    mask = pd.Series(True, index=df.index)

    if f.municipio and "_norm_municipio" in df.columns:
        mask &= _match_text_series(df["_norm_municipio"], f.municipio, mode="exact")
    if f.br:
        mask &= df["_br"].isin(f.br)
    if f.ano:
        mask &= df["_ano"].isin(f.ano)
    if f.mes:
        mask &= df["_mes"].isin(f.mes)

    if f.data_inicio:
        dt_ini = pd.to_datetime(f.data_inicio, errors="coerce")
        if pd.notna(dt_ini):
            mask &= df["_data"] >= dt_ini
    if f.data_fim:
        dt_fim = pd.to_datetime(f.data_fim, errors="coerce")
        if pd.notna(dt_fim):
            mask &= df["_data"] <= dt_fim

    if f.hora_inicio is not None and f.hora_fim is not None:
        if f.hora_inicio <= f.hora_fim:
            mask &= (df["_hora"] >= f.hora_inicio) & (df["_hora"] <= f.hora_fim)
        else:
            # Intervalo noturno que cruza meia-noite (ex.: 22h às 5h)
            mask &= (df["_hora"] >= f.hora_inicio) | (df["_hora"] <= f.hora_fim)
    elif f.hora_inicio is not None:
        mask &= df["_hora"] >= f.hora_inicio
    elif f.hora_fim is not None:
        mask &= df["_hora"] <= f.hora_fim

    # Filtros textuais com match parcial/flexível (resistente a acentos e rótulos longos)
    partial_map = (
        ("dia_semana", f.dia_semana),
        ("fase_dia", f.fase_dia),
        ("condicao_metereologica", f.condicao_metereologica),
        ("tipo_pista", f.tipo_pista),
        ("tipo_acidente", f.tipo_acidente),
        ("causa_acidente", f.causa_acidente),
        ("classificacao_acidente", f.classificacao_acidente),
        ("tracado_via", f.tracado_via),
        ("delegacia", f.delegacia),
        ("uop", f.uop),
    )
    for col, vals in partial_map:
        if vals:
            norm_col = f"_norm_{col}"
            if norm_col in df.columns:
                mask &= _match_text_series(df[norm_col], vals, mode="contains")
            else:
                mask &= False

    if f.uso_solo:
        if "_norm_uso_solo" in df.columns:
            mask &= df["_norm_uso_solo"] == _norm(f.uso_solo)
        else:
            mask &= False

    if f.sentido_via:
        if "_norm_sentido_via" in df.columns:
            mask &= _match_text_series(df["_norm_sentido_via"], [f.sentido_via], mode="contains")
        else:
            mask &= False

    if f.km_min is not None:
        mask &= df["_km_num"] >= f.km_min
    if f.km_max is not None:
        mask &= df["_km_num"] <= f.km_max

    if f.apenas_fatais is True:
        mask &= df["mortos"] > 0
    elif f.apenas_fatais is False:
        mask &= df["mortos"] == 0

    if f.com_feridos is True:
        mask &= df["_feridos"] > 0
    elif f.com_feridos is False:
        mask &= df["_feridos"] == 0

    return df[mask], applied


def _resolve_dim_series(df: pd.DataFrame, dim: str) -> pd.Series | None:
    """Retorna a Series correspondente a uma dimensão de agrupamento."""
    mapping = {
        "ano": "_ano",
        "mes": "_mes",
        "ano_mes": "_ano_mes",
        "hora": "_hora",
        "br": "_br",
        "trecho_km": "_trecho_km",
    }
    col = mapping.get(dim, dim)
    if col not in df.columns:
        return None
    return df[col]


def _resolve_metric_col(df: pd.DataFrame, metric: str) -> str | None:
    if metric == "feridos":
        return "_feridos"
    if metric in df.columns:
        return metric
    return None


def _basic_metrics_block(sub: pd.DataFrame) -> dict[str, Any]:
    total = int(len(sub))
    if total == 0:
        return {
            "total_acidentes": 0,
            "acidentes_fatais": 0,
            "taxa_letalidade_pct": 0.0,
            "mortos": 0,
            "feridos": 0,
            "feridos_graves": 0,
            "feridos_leves": 0,
        }
    fatais = int(sub["_fatal"].sum())
    block: dict[str, Any] = {
        "total_acidentes": total,
        "acidentes_fatais": fatais,
        "taxa_letalidade_pct": round(fatais / total * 100, 2),
        "mortos": int(sub["mortos"].sum()),
        "feridos": int(sub["_feridos"].sum()),
        "feridos_graves": int(sub["feridos_graves"].sum()) if "feridos_graves" in sub.columns else 0,
        "feridos_leves": int(sub["feridos_leves"].sum()) if "feridos_leves" in sub.columns else 0,
        "media_mortos_por_acidente": round(float(sub["mortos"].mean()), 3),
        "media_feridos_por_acidente": round(float(sub["_feridos"].mean()), 2),
    }
    for opt in ("pessoas", "veiculos", "ilesos"):
        if opt in sub.columns:
            block[opt] = int(sub[opt].sum())
            block[f"media_{opt}_por_acidente"] = round(float(sub[opt].mean()), 2)
    return block


# ---------------------------------------------------------------------------
# Tool 1: get_summary_stats
# ---------------------------------------------------------------------------
def get_summary_stats(
    filters: AccidentFilters | dict[str, Any] | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Calcula estatísticas agregadas (totais, médias, letalidade e distribuição) para os filtros informados."""
    base_df = get_dataframe(df)
    sub, applied = apply_filters(base_df, filters)
    total_base = len(base_df)
    total = len(sub)

    if total == 0:
        return {
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_acidentes": 0,
            "total_base": int(total_base),
            "mensagem": (
                "Nenhum acidente encontrado para os filtros informados. "
                "Se tiver dúvida sobre a grafia de um município, causa ou tipo, consulte list_valid_values."
            ),
        }

    fatais = int(sub["_fatal"].sum())
    totais: dict[str, int] = {
        "mortos": int(sub["mortos"].sum()),
        "feridos": int(sub["_feridos"].sum()),
        "feridos_graves": int(sub["feridos_graves"].sum()) if "feridos_graves" in sub.columns else 0,
        "feridos_leves": int(sub["feridos_leves"].sum()) if "feridos_leves" in sub.columns else 0,
    }
    medias: dict[str, float] = {
        "mortos": round(float(sub["mortos"].mean()), 3),
        "feridos": round(float(sub["_feridos"].mean()), 2),
        "feridos_graves": round(float(sub["feridos_graves"].mean()), 2) if "feridos_graves" in sub.columns else 0.0,
        "feridos_leves": round(float(sub["feridos_leves"].mean()), 2) if "feridos_leves" in sub.columns else 0.0,
    }
    for col in ("ilesos", "pessoas", "veiculos", "ignorados"):
        if col in sub.columns:
            totais[col] = int(sub[col].sum())
            medias[col] = round(float(sub[col].mean()), 2)

    por_classe = (
        {str(k): int(v) for k, v in sub["classificacao_acidente"].value_counts().items()}
        if "classificacao_acidente" in sub.columns
        else {}
    )

    return {
        "filtros_aplicados": applied or "nenhum (base inteira)",
        "periodo": {
            "inicio": str(sub["data_inversa"].min()),
            "fim": str(sub["data_inversa"].max()),
        },
        "total_acidentes": int(total),
        "percentual_da_base": round(total / total_base * 100, 2) if total_base else 0.0,
        "acidentes_fatais": fatais,
        "taxa_letalidade_pct": round(fatais / total * 100, 2),
        "totais": totais,
        "medias_por_acidente": medias,
        "por_classificacao": por_classe,
    }


# ---------------------------------------------------------------------------
# Tool 2: get_ranking
# ---------------------------------------------------------------------------
def get_ranking(
    group_by: str,
    metric: str = "acidentes",
    agg: str = "count",
    filters: AccidentFilters | dict[str, Any] | None = None,
    top_n: int = 10,
    ascending: bool = False,
    min_acidentes: int | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Agrupa e ranqueia acidentes por qualquer dimensão e métrica numérica ou taxa de letalidade."""
    if group_by not in VALID_GROUP_BY:
        return {"erro": f"Dimensão group_by inválida: '{group_by}'. Opções: {list(VALID_GROUP_BY)}"}
    if metric not in VALID_METRICS:
        return {"erro": f"Métrica inválida: '{metric}'. Opções: {list(VALID_METRICS)}"}
    if agg not in VALID_AGGS:
        return {"erro": f"Agregação inválida: '{agg}'. Opções: {list(VALID_AGGS)}"}

    base_df = get_dataframe(df)
    sub, applied = apply_filters(base_df, filters)
    top_n = max(1, min(int(top_n), 50))

    if sub.empty:
        return {
            "dimensao": group_by,
            "metrica": metric,
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_registros_filtrados": 0,
            "ranking": [],
            "mensagem": "Nenhum acidente encontrado para os filtros informados.",
        }

    group_series = _resolve_dim_series(sub, group_by)
    if group_series is None:
        return {"erro": f"Coluna '{group_by}' indisponível no conjunto de dados atual."}

    work = sub.copy()
    work["_group"] = group_series
    work = work.dropna(subset=["_group"])

    if work.empty:
        return {
            "dimensao": group_by,
            "metrica": metric,
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_registros_filtrados": 0,
            "ranking": [],
        }

    # Piso de volume para evitar distorção em taxas (ex.: 1 acidente / 1 morto = 100%)
    if min_acidentes is None:
        effective_min = 10 if (metric == "taxa_letalidade" and len(work) >= 50) else 1
    else:
        effective_min = max(1, int(min_acidentes))

    grouped = work.groupby("_group", dropna=True)
    agg_df = pd.DataFrame(
        {
            "acidentes": grouped.size(),
            "acidentes_fatais": grouped["_fatal"].sum(),
            "mortos": grouped["mortos"].sum(),
        }
    )
    agg_df["taxa_letalidade_pct"] = (agg_df["acidentes_fatais"] / agg_df["acidentes"] * 100).round(2)

    if metric == "acidentes":
        agg_eff = "count"
        agg_df["valor"] = agg_df["acidentes"]
    elif metric == "taxa_letalidade":
        agg_eff = "rate"
        agg_df["valor"] = agg_df["taxa_letalidade_pct"]
    else:
        metric_col = _resolve_metric_col(work, metric)
        if metric_col is None:
            return {"erro": f"Métrica '{metric}' indisponível no conjunto de dados atual."}
        # Quando o modelo solicita metric="mortos" mantendo agg default="count", aplica "sum"
        agg_eff = "sum" if agg == "count" else agg
        if agg_eff == "sum":
            agg_df["valor"] = grouped[metric_col].sum()
        elif agg_eff == "mean":
            agg_df["valor"] = grouped[metric_col].mean().round(2)
        elif agg_eff == "max":
            agg_df["valor"] = grouped[metric_col].max()

    if effective_min > 1:
        filtered_agg = agg_df[agg_df["acidentes"] >= effective_min]
        # Se o piso remover todos os grupos, relaxa para 1 informando no resultado
        if filtered_agg.empty:
            effective_min = 1
        else:
            agg_df = filtered_agg

    agg_df = agg_df.sort_values(by=["valor", "acidentes"], ascending=[bool(ascending), False])
    total_filtered = int(len(work))
    top_df = agg_df.head(top_n)

    items: list[dict[str, Any]] = []
    for idx, row in top_df.iterrows():
        grupo_label: Any = idx
        if group_by == "mes":
            m_int = int(idx)
            grupo_label = f"{m_int:02d} - {MESES_PT.get(m_int, str(m_int))}"
        elif group_by == "hora":
            grupo_label = f"{int(idx):02d}h"
        elif group_by == "ano":
            grupo_label = int(idx)
        elif group_by == "br":
            grupo_label = f"BR-{idx}"
        else:
            grupo_label = str(idx)

        val = row["valor"]
        val_out: int | float = (
            int(val) if isinstance(val, (int,)) or (float(val).is_integer() and agg_eff in ("count", "sum", "max")) else round(float(val), 2)
        )
        items.append(
            {
                "grupo": grupo_label,
                "valor": val_out,
                "acidentes": int(row["acidentes"]),
                "percentual_acidentes": round(int(row["acidentes"]) / total_filtered * 100, 2),
                "mortos": int(row["mortos"]),
                "taxa_letalidade_pct": float(row["taxa_letalidade_pct"]),
            }
        )

    return {
        "dimensao": group_by,
        "metrica": metric,
        "agregacao": agg_eff,
        "ordem": "crescente" if ascending else "decrescente",
        "min_acidentes_aplicado": effective_min,
        "filtros_aplicados": applied or "nenhum (base inteira)",
        "total_registros_filtrados": total_filtered,
        "total_grupos_distintos": int(len(agg_df)),
        "ranking": items,
    }


# ---------------------------------------------------------------------------
# Tool 3: get_time_series
# ---------------------------------------------------------------------------
def get_time_series(
    granularity: str = "ano",
    metric: str = "acidentes",
    agg: str = "count",
    filters: AccidentFilters | dict[str, Any] | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Gera série temporal ordenada (ano, mês, ano_mes, dia_semana ou hora) com variações percentuais."""
    if granularity not in VALID_GRANULARITIES:
        return {"erro": f"Granularidade inválida: '{granularity}'. Opções: {list(VALID_GRANULARITIES)}"}
    if metric not in VALID_METRICS:
        return {"erro": f"Métrica inválida: '{metric}'. Opções: {list(VALID_METRICS)}"}
    if agg not in VALID_AGGS:
        return {"erro": f"Agregação inválida: '{agg}'. Opções: {list(VALID_AGGS)}"}

    base_df = get_dataframe(df)
    sub, applied = apply_filters(base_df, filters)

    if sub.empty:
        return {
            "granularidade": granularity,
            "metrica": metric,
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_registros_filtrados": 0,
            "serie": [],
            "mensagem": "Nenhum acidente encontrado para os filtros informados.",
        }

    dim_series = _resolve_dim_series(sub, granularity)
    if dim_series is None:
        return {"erro": f"Granularidade '{granularity}' indisponível no conjunto de dados."}

    work = sub.copy()
    work["_period"] = dim_series
    work = work.dropna(subset=["_period"])

    grouped = work.groupby("_period", dropna=True)
    ts = pd.DataFrame(
        {
            "acidentes": grouped.size(),
            "acidentes_fatais": grouped["_fatal"].sum(),
            "mortos": grouped["mortos"].sum(),
        }
    )
    ts["taxa_letalidade_pct"] = (ts["acidentes_fatais"] / ts["acidentes"] * 100).round(2)

    if metric == "acidentes":
        agg_eff = "count"
        ts["valor"] = ts["acidentes"]
    elif metric == "taxa_letalidade":
        agg_eff = "rate"
        ts["valor"] = ts["taxa_letalidade_pct"]
    else:
        metric_col = _resolve_metric_col(work, metric)
        if metric_col is None:
            return {"erro": f"Métrica '{metric}' indisponível no conjunto de dados."}
        agg_eff = "sum" if agg == "count" else agg
        if agg_eff == "sum":
            ts["valor"] = grouped[metric_col].sum()
        elif agg_eff == "mean":
            ts["valor"] = grouped[metric_col].mean().round(2)
        elif agg_eff == "max":
            ts["valor"] = grouped[metric_col].max()

    # Ordenação cronológica / lógica
    if granularity == "dia_semana":
        ordem = [d for d in DIAS_SEMANA_ORDEM if d in ts.index]
        restantes = [d for d in ts.index if d not in ordem]
        ts = ts.loc[ordem + restantes]
    else:
        ts = ts.sort_index()

    serie: list[dict[str, Any]] = []
    prev_val: float | None = None
    for idx, row in ts.iterrows():
        raw_val = float(row["valor"])
        val_out: int | float = (
            int(raw_val) if raw_val.is_integer() and agg_eff in ("count", "sum", "max") else round(raw_val, 2)
        )
        var_abs: int | float | None = None
        var_pct: float | None = None
        if prev_val is not None:
            diff = raw_val - prev_val
            var_abs = int(diff) if diff.is_integer() and agg_eff in ("count", "sum", "max") else round(diff, 2)
            if prev_val != 0:
                var_pct = round(diff / prev_val * 100, 2)
        prev_val = raw_val

        if granularity == "mes":
            m_int = int(idx)
            label = f"{m_int:02d} - {MESES_PT.get(m_int, str(m_int))}"
            periodo_val: Any = m_int
        elif granularity == "hora":
            h_int = int(idx)
            label = f"{h_int:02d}h"
            periodo_val = h_int
        elif granularity == "ano":
            periodo_val = int(idx)
            label = str(int(idx))
        else:
            periodo_val = str(idx)
            label = str(idx)

        serie.append(
            {
                "periodo": periodo_val,
                "rotulo": label,
                "valor": val_out,
                "acidentes": int(row["acidentes"]),
                "mortos": int(row["mortos"]),
                "taxa_letalidade_pct": float(row["taxa_letalidade_pct"]),
                "variacao_anterior_abs": var_abs,
                "variacao_anterior_pct": var_pct,
            }
        )

    resumo: dict[str, Any] = {}
    if serie:
        primeiro = serie[0]
        ultimo = serie[-1]
        pico = max(serie, key=lambda x: x["valor"])
        vale = min(serie, key=lambda x: x["valor"])
        diff_total = float(ultimo["valor"]) - float(primeiro["valor"])
        resumo = {
            "primeiro": {"rotulo": primeiro["rotulo"], "valor": primeiro["valor"]},
            "ultimo": {"rotulo": ultimo["rotulo"], "valor": ultimo["valor"]},
            "variacao_total_abs": int(diff_total) if diff_total.is_integer() and agg_eff in ("count", "sum", "max") else round(diff_total, 2),
            "variacao_total_pct": round(diff_total / float(primeiro["valor"]) * 100, 2) if float(primeiro["valor"]) != 0 else None,
            "pico": {"rotulo": pico["rotulo"], "valor": pico["valor"]},
            "vale": {"rotulo": vale["rotulo"], "valor": vale["valor"]},
        }

    return {
        "granularidade": granularity,
        "metrica": metric,
        "agregacao": agg_eff,
        "periodo_base": {
            "inicio": str(work["data_inversa"].min()),
            "fim": str(work["data_inversa"].max()),
        },
        "filtros_aplicados": applied or "nenhum (base inteira)",
        "total_registros_filtrados": int(len(work)),
        "resumo": resumo,
        "serie": serie,
    }


# ---------------------------------------------------------------------------
# Tool 4: compare_groups
# ---------------------------------------------------------------------------
def compare_groups(
    dimension: str,
    group_a: str | int,
    group_b: str | int,
    filters: AccidentFilters | dict[str, Any] | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compara dois valores/recortes de uma dimensão lado a lado com diferenças absolutas e percentuais."""
    if dimension not in VALID_COMPARE_DIMENSIONS:
        return {
            "erro": f"Dimensão inválida para comparação: '{dimension}'. Opções: {list(VALID_COMPARE_DIMENSIONS)}"
        }

    base_df = get_dataframe(df)
    sub_base, applied_base = apply_filters(base_df, filters)

    sub_a, _ = apply_filters(sub_base, {dimension: group_a})
    sub_b, _ = apply_filters(sub_base, {dimension: group_b})

    metrics_a = _basic_metrics_block(sub_a)
    metrics_b = _basic_metrics_block(sub_b)

    def _pct_diff(a: float, b: float) -> float | None:
        if b == 0:
            return None
        return round((a - b) / b * 100, 2)

    diff = {
        "acidentes_abs": metrics_a["total_acidentes"] - metrics_b["total_acidentes"],
        "acidentes_pct": _pct_diff(metrics_a["total_acidentes"], metrics_b["total_acidentes"]),
        "acidentes_fatais_abs": metrics_a["acidentes_fatais"] - metrics_b["acidentes_fatais"],
        "acidentes_fatais_pct": _pct_diff(metrics_a["acidentes_fatais"], metrics_b["acidentes_fatais"]),
        "mortos_abs": metrics_a["mortos"] - metrics_b["mortos"],
        "mortos_pct": _pct_diff(metrics_a["mortos"], metrics_b["mortos"]),
        "feridos_abs": metrics_a["feridos"] - metrics_b["feridos"],
        "feridos_pct": _pct_diff(metrics_a["feridos"], metrics_b["feridos"]),
        "taxa_letalidade_pp": round(metrics_a["taxa_letalidade_pct"] - metrics_b["taxa_letalidade_pct"], 2),
    }

    return {
        "dimensao": dimension,
        "filtros_base": applied_base or "nenhum (base inteira)",
        "grupo_a": {"rotulo": str(group_a), **metrics_a},
        "grupo_b": {"rotulo": str(group_b), **metrics_b},
        "diferenca_a_menos_b": diff,
    }


# ---------------------------------------------------------------------------
# Tool 5: get_cross_tab
# ---------------------------------------------------------------------------
def get_cross_tab(
    row_dim: str,
    col_dim: str,
    metric: str = "acidentes",
    normalize: str | None = None,
    filters: AccidentFilters | dict[str, Any] | None = None,
    top_rows: int = 10,
    top_cols: int = 10,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Cruza duas dimensões em tabela dinâmica (valores absolutos, percentuais ou taxa de letalidade)."""
    if row_dim not in VALID_GROUP_BY:
        return {"erro": f"row_dim inválida: '{row_dim}'. Opções: {list(VALID_GROUP_BY)}"}
    if col_dim not in VALID_GROUP_BY:
        return {"erro": f"col_dim inválida: '{col_dim}'. Opções: {list(VALID_GROUP_BY)}"}
    if row_dim == col_dim:
        return {"erro": "row_dim e col_dim devem ser dimensões diferentes."}
    if metric not in VALID_METRICS:
        return {"erro": f"Métrica inválida: '{metric}'. Opções: {list(VALID_METRICS)}"}
    if normalize not in (None, "row", "col", "all"):
        return {"erro": "normalize deve ser None, 'row', 'col' ou 'all'."}

    base_df = get_dataframe(df)
    sub, applied = apply_filters(base_df, filters)
    top_rows = max(1, min(int(top_rows), 25))
    top_cols = max(1, min(int(top_cols), 20))

    if sub.empty:
        return {
            "dimensao_linha": row_dim,
            "dimensao_coluna": col_dim,
            "metrica": metric,
            "normalizacao": normalize,
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_registros_filtrados": 0,
            "tabela": {},
            "mensagem": "Nenhum acidente encontrado para os filtros informados.",
        }

    row_s = _resolve_dim_series(sub, row_dim)
    col_s = _resolve_dim_series(sub, col_dim)
    if row_s is None or col_s is None:
        return {"erro": f"Dimensão '{row_dim}' ou '{col_dim}' indisponível no conjunto de dados."}

    work = sub.copy()
    work["_r"] = row_s
    work["_c"] = col_s
    work = work.dropna(subset=["_r", "_c"])

    if work.empty:
        return {
            "dimensao_linha": row_dim,
            "dimensao_coluna": col_dim,
            "metrica": metric,
            "normalizacao": normalize,
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_registros_filtrados": 0,
            "tabela": {},
        }

    # Seleciona as principais linhas e colunas pelo volume de acidentes
    row_order = work["_r"].value_counts().head(top_rows).index.tolist()
    col_order = work["_c"].value_counts().head(top_cols).index.tolist()

    if metric == "taxa_letalidade":
        piv = pd.pivot_table(
            work,
            index="_r",
            columns="_c",
            values="_fatal",
            aggfunc="mean",
            fill_value=0.0,
        ) * 100
        piv = piv.round(2)
        norm_applied: str | None = "taxa_letalidade_pct"
        row_totals = (work.groupby("_r")["_fatal"].mean() * 100).round(2)
    else:
        if metric == "acidentes":
            piv = pd.crosstab(work["_r"], work["_c"])
        else:
            metric_col = _resolve_metric_col(work, metric)
            if metric_col is None:
                return {"erro": f"Métrica '{metric}' indisponível no conjunto de dados."}
            piv = pd.pivot_table(
                work,
                index="_r",
                columns="_c",
                values=metric_col,
                aggfunc="sum",
                fill_value=0,
            )

        row_totals = piv.sum(axis=1)
        norm_applied = normalize
        if normalize == "row":
            denom = piv.sum(axis=1).replace(0, pd.NA)
            piv = (piv.div(denom, axis=0).fillna(0) * 100).round(2)
        elif normalize == "col":
            denom = piv.sum(axis=0).replace(0, pd.NA)
            piv = (piv.div(denom, axis=1).fillna(0) * 100).round(2)
        elif normalize == "all":
            grand_total = float(piv.values.sum())
            piv = ((piv / grand_total) * 100).round(2) if grand_total else piv.astype(float)

    piv = piv.reindex(index=row_order, columns=col_order, fill_value=0)

    def _fmt_label(dim: str, val: Any) -> str:
        if dim == "br":
            return f"BR-{val}"
        if dim == "hora":
            return f"{int(val):02d}h"
        if dim == "mes":
            m_int = int(val)
            return f"{m_int:02d} - {MESES_PT.get(m_int, str(m_int))}"
        return str(val)

    tabela: dict[str, dict[str, int | float]] = {}
    totais_linha: dict[str, int | float] = {}
    is_pct = norm_applied is not None
    for r_key in piv.index:
        r_label = _fmt_label(row_dim, r_key)
        tabela[r_label] = {}
        for c_key in piv.columns:
            c_label = _fmt_label(col_dim, c_key)
            val = piv.loc[r_key, c_key]
            tabela[r_label][c_label] = round(float(val), 2) if is_pct else int(val)
        rt = row_totals.get(r_key, 0)
        totais_linha[r_label] = round(float(rt), 2) if metric == "taxa_letalidade" else int(rt)

    return {
        "dimensao_linha": row_dim,
        "dimensao_coluna": col_dim,
        "metrica": metric,
        "normalizacao": norm_applied or "absoluto",
        "filtros_aplicados": applied or "nenhum (base inteira)",
        "total_registros_filtrados": int(len(work)),
        "tabela": tabela,
        "totais_linha": totais_linha,
    }


# ---------------------------------------------------------------------------
# Tool 6: get_extreme_records
# ---------------------------------------------------------------------------
def get_extreme_records(
    sort_by: str = "mortos",
    filters: AccidentFilters | dict[str, Any] | None = None,
    top_n: int = 5,
    ascending: bool = False,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Retorna registros individuais extremos (mais graves, mais recentes, mais veículos, etc.)."""
    if sort_by not in VALID_SORT_BY:
        return {"erro": f"Campo sort_by inválido: '{sort_by}'. Opções: {list(VALID_SORT_BY)}"}

    base_df = get_dataframe(df)
    sub, applied = apply_filters(base_df, filters)
    top_n = max(1, min(int(top_n), 20))

    if sub.empty:
        return {
            "ordenado_por": sort_by,
            "ordem": "crescente" if ascending else "decrescente",
            "filtros_aplicados": applied or "nenhum (base inteira)",
            "total_registros_filtrados": 0,
            "registros": [],
            "mensagem": "Nenhum acidente encontrado para os filtros informados.",
        }

    sort_col_map = {
        "feridos": "_feridos",
        "km": "_km_num",
        "data_inversa": "_data",
    }
    sort_col = sort_col_map.get(sort_by, sort_by)
    if sort_col not in sub.columns:
        return {"erro": f"Campo '{sort_by}' indisponível no conjunto de dados."}

    sort_cols = [sort_col]
    asc_flags = [bool(ascending)]
    if sort_col == "_data" and "horario" in sub.columns:
        sort_cols.append("horario")
        asc_flags.append(bool(ascending))
    elif "_data" in sub.columns and sort_col != "_data":
        sort_cols.append("_data")
        asc_flags.append(False)

    top_df = sub.sort_values(by=sort_cols, ascending=asc_flags, na_position="last").head(top_n)

    records: list[dict[str, Any]] = []
    for _, row in top_df.iterrows():
        rec: dict[str, Any] = {
            "linha_csv": int(row["_linha_csv"]),
            "data_inversa": str(row["data_inversa"]),
            "horario": str(row["horario"]) if "horario" in top_df.columns else None,
            "dia_semana": str(row["dia_semana"]) if "dia_semana" in top_df.columns else None,
            "br": f"BR-{row['_br']}",
            "km": round(float(row["_km_num"]), 1) if pd.notna(row["_km_num"]) else str(row.get("km", "")),
            "municipio": str(row["municipio"]),
            "tipo_acidente": str(row["tipo_acidente"]) if "tipo_acidente" in top_df.columns else None,
            "causa_acidente": str(row["causa_acidente"]) if "causa_acidente" in top_df.columns else None,
            "classificacao_acidente": str(row["classificacao_acidente"]) if "classificacao_acidente" in top_df.columns else None,
            "condicao_metereologica": str(row["condicao_metereologica"]) if "condicao_metereologica" in top_df.columns else None,
            "tipo_pista": str(row["tipo_pista"]) if "tipo_pista" in top_df.columns else None,
            "mortos": int(row["mortos"]),
            "feridos": int(row["_feridos"]),
            "feridos_graves": int(row["feridos_graves"]) if "feridos_graves" in top_df.columns else 0,
            "feridos_leves": int(row["feridos_leves"]) if "feridos_leves" in top_df.columns else 0,
        }
        for opt in ("pessoas", "veiculos", "ilesos"):
            if opt in top_df.columns:
                rec[opt] = int(row[opt])
        for opt_txt in ("tracado_via", "uso_solo", "fase_dia"):
            if opt_txt in top_df.columns:
                rec[opt_txt] = str(row[opt_txt])
        records.append(rec)

    return {
        "ordenado_por": sort_by,
        "ordem": "crescente" if ascending else "decrescente",
        "filtros_aplicados": applied or "nenhum (base inteira)",
        "total_registros_filtrados": int(len(sub)),
        "registros": records,
    }


# ---------------------------------------------------------------------------
# Tool 7: list_valid_values
# ---------------------------------------------------------------------------
def list_valid_values(
    column: str,
    search: str | None = None,
    limit: int = 25,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Lista valores válidos existentes em uma coluna da base, ordenados por frequência."""
    if column not in VALID_LIST_COLUMNS:
        return {"erro": f"Coluna inválida: '{column}'. Opções: {list(VALID_LIST_COLUMNS)}"}

    base_df = get_dataframe(df)
    limit = max(1, min(int(limit), 100))

    series = _resolve_dim_series(base_df, column)
    if series is None:
        return {"erro": f"Coluna '{column}' indisponível no conjunto de dados."}

    counts = series.dropna().value_counts()
    search_norm = _norm(search) if search else None

    values: list[dict[str, Any]] = []
    total_matching = 0
    for val, cnt in counts.items():
        val_str = str(int(val)) if column == "ano" else str(val)
        if search_norm and search_norm not in _norm(val_str):
            continue
        total_matching += 1
        if len(values) < limit:
            values.append(
                {
                    "valor": int(val) if column == "ano" else val_str,
                    "acidentes": int(cnt),
                }
            )

    return {
        "coluna": column,
        "busca": search,
        "total_distintos": int(len(counts)),
        "total_correspondentes": total_matching,
        "exibidos": len(values),
        "valores": values,
    }


# ---------------------------------------------------------------------------
# Tool complementar (busca semântica FAISS)
# ---------------------------------------------------------------------------
def search_accidents_semantic(
    query: str,
    top_k: int = 5,
) -> tuple[dict[str, Any], list[str]]:
    """Executa busca semântica vetorial (FAISS) sobre descrições individuais de acidentes."""
    if __package__:
        from . import rag
    else:
        import rag  # type: ignore[no-redef]

    top_k = max(1, min(int(top_k), 10))
    chunks = rag.search_chunks(query, top_k=top_k)
    sources = list(dict.fromkeys(c["fonte"] for c in chunks if "fonte" in c))
    result = {
        "consulta": query,
        "total_trechos": len(chunks),
        "trechos": [c["texto"] for c in chunks],
    }
    return result, sources


# ---------------------------------------------------------------------------
# Schemas JSON para Function Calling (compatível com Groq / OpenAI)
# ---------------------------------------------------------------------------
FILTERS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Filtros opcionais combináveis para recortar a base de acidentes da PRF-ES.",
    "properties": {
        "municipio": {"type": "array", "items": {"type": "string"}, "description": "Municípios do ES (ex.: ['Serra', 'Linhares', 'Cariacica'])."},
        "br": {"type": "array", "items": {"type": "string"}, "description": "Códigos das rodovias BR sem prefixo (ex.: ['101', '262'])."},
        "ano": {"type": "array", "items": {"type": "integer"}, "description": "Anos de ocorrência (ex.: [2022, 2023, 2024])."},
        "mes": {"type": "array", "items": {"type": "integer"}, "description": "Meses de 1 a 12."},
        "data_inicio": {"type": "string", "description": "Data inicial YYYY-MM-DD."},
        "data_fim": {"type": "string", "description": "Data final YYYY-MM-DD."},
        "hora_inicio": {"type": "integer", "description": "Hora inicial (0-23)."},
        "hora_fim": {"type": "integer", "description": "Hora final (0-23). Suporta intervalos noturnos (ex.: 22 a 5)."},
        "dia_semana": {"type": "array", "items": {"type": "string"}, "description": "Dias da semana (ex.: ['domingo', 'sexta-feira'])."},
        "fase_dia": {"type": "array", "items": {"type": "string"}, "description": "Fase do dia: 'Pleno dia', 'Plena Noite', 'Anoitecer', 'Amanhecer'."},
        "condicao_metereologica": {"type": "array", "items": {"type": "string"}, "description": "Clima: 'Céu Claro', 'Nublado', 'Chuva', 'Garoa/Chuvisco', 'Nevoeiro/Neblina', 'Sol', 'Vento'."},
        "tipo_pista": {"type": "array", "items": {"type": "string"}, "description": "Tipo de pista: 'Simples', 'Dupla', 'Múltipla'."},
        "tipo_acidente": {"type": "array", "items": {"type": "string"}, "description": "Tipo de acidente (busca parcial, ex.: ['Colisão frontal'], ['Atropelamento'])."},
        "causa_acidente": {"type": "array", "items": {"type": "string"}, "description": "Causa do acidente (busca parcial, ex.: ['álcool'], ['velocidade'], ['ultrapassagem'])."},
        "classificacao_acidente": {"type": "array", "items": {"type": "string"}, "description": "Gravidade: 'Com Vítimas Fatais', 'Com Vítimas Feridas', 'Sem Vítimas'."},
        "tracado_via": {"type": "array", "items": {"type": "string"}, "description": "Traçado da via (busca parcial, ex.: ['Curva'], ['Reta'], ['Declive'])."},
        "uso_solo": {"type": "string", "enum": ["Sim", "Não"], "description": "'Sim' para área urbana, 'Não' para área rural."},
        "sentido_via": {"type": "string", "enum": ["Crescente", "Decrescente"], "description": "Sentido da rodovia."},
        "delegacia": {"type": "array", "items": {"type": "string"}, "description": "Delegacia PRF (ex.: ['DEL01-ES'])."},
        "uop": {"type": "array", "items": {"type": "string"}, "description": "Unidade Operacional PRF."},
        "km_min": {"type": "number", "description": "Quilômetro inicial da rodovia."},
        "km_max": {"type": "number", "description": "Quilômetro final da rodovia."},
        "apenas_fatais": {"type": "boolean", "description": "True para apenas acidentes com mortos (>0); False para sem mortos."},
        "com_feridos": {"type": "boolean", "description": "True para apenas acidentes com feridos (>0); False para sem feridos."},
    },
}

PANDAS_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_summary_stats",
            "description": (
                "Calcula estatísticas exatas de acidentes (total, acidentes fatais, taxa de letalidade, "
                "mortos, feridos graves/leves, pessoas, veículos, médias e classificação) para qualquer "
                "combinação de filtros."
            ),
            "parameters": {
                "type": "object",
                "properties": {"filters": FILTERS_JSON_SCHEMA},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ranking",
            "description": (
                "Agrupa e ranqueia acidentes por uma dimensão (município, BR, causa, tipo, clima, "
                "tipo de pista, fase do dia, dia da semana, hora, mês, ano, trecho_km/pontos críticos, etc.) "
                "ordenando por quantidade de acidentes, mortos, feridos, veículos, pessoas ou taxa de letalidade."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "enum": list(VALID_GROUP_BY), "description": "Dimensão para agrupar."},
                    "metric": {"type": "string", "enum": list(VALID_METRICS), "description": "Métrica para ranquear (padrão: 'acidentes')."},
                    "agg": {"type": "string", "enum": list(VALID_AGGS), "description": "Função de agregação para métricas numéricas (padrão: 'count' para acidentes, 'sum' para vítimas/veículos)."},
                    "filters": FILTERS_JSON_SCHEMA,
                    "top_n": {"type": "integer", "description": "Quantidade de itens no ranking (1 a 50, padrão 10)."},
                    "ascending": {"type": "boolean", "description": "False para maiores valores (padrão); True para menores ('menos acidentes', 'mais seguro')."},
                    "min_acidentes": {"type": "integer", "description": "Mínimo de acidentes por grupo (útil em rankings de taxa_letalidade)."},
                },
                "required": ["group_by"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time_series",
            "description": (
                "Calcula série temporal ordenada cronologicamente (por ano, mês, ano_mes, dia_semana ou hora) "
                "com variação absoluta e percentual entre períodos, identificando tendências, picos e vales."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "granularity": {"type": "string", "enum": list(VALID_GRANULARITIES), "description": "Granularidade temporal."},
                    "metric": {"type": "string", "enum": list(VALID_METRICS), "description": "Métrica analisada ao longo do tempo (padrão: 'acidentes')."},
                    "agg": {"type": "string", "enum": list(VALID_AGGS), "description": "Agregação para métricas numéricas."},
                    "filters": FILTERS_JSON_SCHEMA,
                },
                "required": ["granularity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_groups",
            "description": (
                "Compara diretamente dois grupos de uma mesma dimensão (ex.: ano 2023 vs 2024, "
                "BR 101 vs 262, pista Simples vs Dupla, Chuva vs Céu Claro, Serra vs Linhares), "
                "retornando totais, letalidade e diferença absoluta e percentual."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dimension": {"type": "string", "enum": list(VALID_COMPARE_DIMENSIONS), "description": "Dimensão comparada."},
                    "group_a": {"type": "string", "description": "Primeiro grupo (A)."},
                    "group_b": {"type": "string", "description": "Segundo grupo (B)."},
                    "filters": FILTERS_JSON_SCHEMA,
                },
                "required": ["dimension", "group_a", "group_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cross_tab",
            "description": (
                "Cruza duas dimensões simultaneamente em tabela dinâmica (ex.: condição climática x gravidade, "
                "tipo de pista x tipo de acidente, BR x fase do dia), com opção de percentuais por linha, coluna ou total."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "row_dim": {"type": "string", "enum": list(VALID_GROUP_BY), "description": "Dimensão das linhas."},
                    "col_dim": {"type": "string", "enum": list(VALID_GROUP_BY), "description": "Dimensão das colunas."},
                    "metric": {"type": "string", "enum": list(VALID_METRICS), "description": "Métrica nas células (padrão: 'acidentes')."},
                    "normalize": {"type": "string", "enum": ["row", "col", "all"], "description": "Opcional: normaliza valores em percentual por linha ('row'), coluna ('col') ou total ('all')."},
                    "filters": FILTERS_JSON_SCHEMA,
                    "top_rows": {"type": "integer", "description": "Máximo de linhas exibidas (padrão 10)."},
                    "top_cols": {"type": "integer", "description": "Máximo de colunas exibidas (padrão 10)."},
                },
                "required": ["row_dim", "col_dim"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_extreme_records",
            "description": (
                "Retorna os registros individuais mais extremos de acidentes (ex.: acidente com mais mortos, "
                "com mais veículos envolvidos, com mais feridos, ou os mais recentes/antigos)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sort_by": {"type": "string", "enum": list(VALID_SORT_BY), "description": "Campo de ordenação (padrão: 'mortos')."},
                    "filters": FILTERS_JSON_SCHEMA,
                    "top_n": {"type": "integer", "description": "Quantidade de registros retornados (1 a 20, padrão 5)."},
                    "ascending": {"type": "boolean", "description": "False para maiores/mais recentes (padrão); True para menores/mais antigos."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_valid_values",
            "description": (
                "Lista os valores reais existentes em uma coluna categórica da base (ordenados por frequência), "
                "opcionalmente filtrados por termo de busca. Use para descobrir grafias exatas de causas, "
                "tipos de acidente, municípios ou traçados da via."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string", "enum": list(VALID_LIST_COLUMNS), "description": "Nome da coluna."},
                    "search": {"type": "string", "description": "Termo parcial opcional para buscar nos valores."},
                    "limit": {"type": "integer", "description": "Máximo de valores retornados (padrão 25)."},
                },
                "required": ["column"],
            },
        },
    },
]

SEMANTIC_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_accidents_semantic",
        "description": (
            "Realiza busca semântica vetorial (FAISS) para recuperar relatos/exemplos específicos de "
            "acidentes da base quando a pergunta for aberta ou descritiva (ex.: 'relate casos de ...'). "
            "Para contagens, rankings, comparações ou séries temporais, prefira as ferramentas estatísticas."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Texto descritivo da consulta incluindo município, BR ou ano se houver."},
                "top_k": {"type": "integer", "description": "Quantidade de trechos a recuperar (1 a 10, padrão 5)."},
            },
            "required": ["query"],
        },
    },
}

ALL_TOOLS_SCHEMA: list[dict[str, Any]] = PANDAS_TOOLS_SCHEMA + [SEMANTIC_TOOL_SCHEMA]


# ---------------------------------------------------------------------------
# Dispatcher seguro para Function Calling
# ---------------------------------------------------------------------------
def execute_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Executa uma tool pelo nome com validação segura e retorna (resultado_json, fontes)."""
    args = dict(arguments or {})

    try:
        if name == "get_summary_stats":
            res = get_summary_stats(filters=args.get("filters"), df=df)
            return res, ["prf_es_clean.csv (estatísticas agregadas - get_summary_stats)"]

        if name == "get_ranking":
            group_by = args.get("group_by")
            if not group_by:
                return {"erro": "Parâmetro obrigatório 'group_by' ausente."}, []
            res = get_ranking(
                group_by=group_by,
                metric=args.get("metric", "acidentes"),
                agg=args.get("agg", "count"),
                filters=args.get("filters"),
                top_n=args.get("top_n", 10),
                ascending=args.get("ascending", False),
                min_acidentes=args.get("min_acidentes"),
                df=df,
            )
            return res, [f"prf_es_clean.csv (ranking por {group_by} - get_ranking)"]

        if name == "get_time_series":
            granularity = args.get("granularity", "ano")
            res = get_time_series(
                granularity=granularity,
                metric=args.get("metric", "acidentes"),
                agg=args.get("agg", "count"),
                filters=args.get("filters"),
                df=df,
            )
            return res, [f"prf_es_clean.csv (série temporal por {granularity} - get_time_series)"]

        if name == "compare_groups":
            dimension = args.get("dimension")
            group_a = args.get("group_a")
            group_b = args.get("group_b")
            if not dimension or group_a is None or group_b is None:
                return {"erro": "Parâmetros obrigatórios: 'dimension', 'group_a' e 'group_b'."}, []
            res = compare_groups(
                dimension=dimension,
                group_a=group_a,
                group_b=group_b,
                filters=args.get("filters"),
                df=df,
            )
            return res, [f"prf_es_clean.csv (comparação por {dimension} - compare_groups)"]

        if name == "get_cross_tab":
            row_dim = args.get("row_dim")
            col_dim = args.get("col_dim")
            if not row_dim or not col_dim:
                return {"erro": "Parâmetros obrigatórios: 'row_dim' e 'col_dim'."}, []
            res = get_cross_tab(
                row_dim=row_dim,
                col_dim=col_dim,
                metric=args.get("metric", "acidentes"),
                normalize=args.get("normalize"),
                filters=args.get("filters"),
                top_rows=args.get("top_rows", 10),
                top_cols=args.get("top_cols", 10),
                df=df,
            )
            return res, [f"prf_es_clean.csv (tabela cruzada {row_dim} x {col_dim} - get_cross_tab)"]

        if name == "get_extreme_records":
            sort_by = args.get("sort_by", "mortos")
            res = get_extreme_records(
                sort_by=sort_by,
                filters=args.get("filters"),
                top_n=args.get("top_n", 5),
                ascending=args.get("ascending", False),
                df=df,
            )
            sources = [f"prf_es_clean.csv (registros por {sort_by} - get_extreme_records)"]
            for rec in res.get("registros", []):
                sources.append(f"prf_es_clean.csv#linha_{rec['linha_csv']}")
            return res, list(dict.fromkeys(sources))

        if name == "list_valid_values":
            column = args.get("column")
            if not column:
                return {"erro": "Parâmetro obrigatório 'column' ausente."}, []
            res = list_valid_values(
                column=column,
                search=args.get("search"),
                limit=args.get("limit", 25),
                df=df,
            )
            return res, [f"prf_es_clean.csv (valores válidos de {column} - list_valid_values)"]

        if name == "search_accidents_semantic":
            query = args.get("query")
            if not query:
                return {"erro": "Parâmetro obrigatório 'query' ausente."}, []
            return search_accidents_semantic(query=str(query), top_k=args.get("top_k", 5))

        return {"erro": f"Ferramenta desconhecida: '{name}'."}, []
    except Exception as exc:
        logger.warning("Erro ao executar tool '%s' com args=%s: %s", name, args, exc)
        return {"erro": f"Falha ao executar '{name}': {exc}"}, []
