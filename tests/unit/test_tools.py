"""Testes unitários das 7 ferramentas genéricas em Pandas (backend/tools.py)."""
from __future__ import annotations

import pandas as pd
import pytest

from backend import tools

pytestmark = pytest.mark.unit


@pytest.fixture
def rich_accidents_df() -> pd.DataFrame:
    """DataFrame sintético completo (com todas as colunas usadas pelas 7 tools)."""
    return pd.DataFrame(
        [
            {
                "data_inversa": "2022-03-15",
                "dia_semana": "terça-feira",
                "horario": "08:30:00",
                "uf": "ES",
                "br": 101,
                "km": "265,5",
                "municipio": "SERRA",
                "causa_acidente": "Velocidade Incompatível",
                "tipo_acidente": "Colisão traseira",
                "classificacao_acidente": "Com Vítimas Fatais",
                "fase_dia": "Pleno dia",
                "sentido_via": "Crescente",
                "condicao_metereologica": "Chuva",
                "tipo_pista": "Dupla",
                "tracado_via": "Reta",
                "uso_solo": "Sim",
                "pessoas": 3,
                "mortos": 1,
                "feridos_leves": 1,
                "feridos_graves": 0,
                "ilesos": 1,
                "ignorados": 0,
                "feridos": 1,
                "veiculos": 2,
                "delegacia": "DEL01-ES",
                "uop": "UOP01-DEL01-ES",
            },
            {
                "data_inversa": "2023-07-20",
                "dia_semana": "quinta-feira",
                "horario": "23:15:00",
                "uf": "ES",
                "br": 101,
                "km": "268,2",
                "municipio": "SERRA",
                "causa_acidente": "Velocidade Incompatível",
                "tipo_acidente": "Atropelamento de Pedestre",
                "classificacao_acidente": "Com Vítimas Fatais",
                "fase_dia": "Plena Noite",
                "sentido_via": "Decrescente",
                "condicao_metereologica": "Céu Claro",
                "tipo_pista": "Dupla",
                "tracado_via": "Reta;Em Obras",
                "uso_solo": "Sim",
                "pessoas": 4,
                "mortos": 2,
                "feridos_leves": 0,
                "feridos_graves": 1,
                "ilesos": 1,
                "ignorados": 0,
                "feridos": 1,
                "veiculos": 1,
                "delegacia": "DEL01-ES",
                "uop": "UOP01-DEL01-ES",
            },
            {
                "data_inversa": "2023-11-05",
                "dia_semana": "domingo",
                "horario": "02:45:00",
                "uf": "ES",
                "br": 262,
                "km": "15,0",
                "municipio": "VIANA",
                "causa_acidente": "Ultrapassagem Indevida",
                "tipo_acidente": "Colisão frontal",
                "classificacao_acidente": "Com Vítimas Fatais",
                "fase_dia": "Plena Noite",
                "sentido_via": "Crescente",
                "condicao_metereologica": "Chuva",
                "tipo_pista": "Simples",
                "tracado_via": "Curva;Declive",
                "uso_solo": "Não",
                "pessoas": 6,
                "mortos": 3,
                "feridos_leves": 1,
                "feridos_graves": 2,
                "ilesos": 0,
                "ignorados": 0,
                "feridos": 3,
                "veiculos": 2,
                "delegacia": "DEL02-ES",
                "uop": "UOP01-DEL02-ES",
            },
            {
                "data_inversa": "2024-01-12",
                "dia_semana": "sexta-feira",
                "horario": "14:20:00",
                "uf": "ES",
                "br": 101,
                "km": "140,0",
                "municipio": "LINHARES",
                "causa_acidente": "Ingestão de Álcool pelo Condutor",
                "tipo_acidente": "Capotamento",
                "classificacao_acidente": "Sem Vítimas",
                "fase_dia": "Pleno dia",
                "sentido_via": "Crescente",
                "condicao_metereologica": "Céu Claro",
                "tipo_pista": "Simples",
                "tracado_via": "Reta",
                "uso_solo": "Não",
                "pessoas": 1,
                "mortos": 0,
                "feridos_leves": 0,
                "feridos_graves": 0,
                "ilesos": 1,
                "ignorados": 0,
                "feridos": 0,
                "veiculos": 1,
                "delegacia": "DEL04-ES",
                "uop": "UOP01-DEL04-ES",
            },
            {
                "data_inversa": "2024-09-02",
                "dia_semana": "segunda-feira",
                "horario": "18:10:00",
                "uf": "ES",
                "br": 101,
                "km": "68,4",
                "municipio": "SAO MATEUS",
                "causa_acidente": "Ausência de reação do condutor",
                "tipo_acidente": "Saída de leito carroçável",
                "classificacao_acidente": "Com Vítimas Feridas",
                "fase_dia": "Anoitecer",
                "sentido_via": "Decrescente",
                "condicao_metereologica": "Chuva",
                "tipo_pista": "Simples",
                "tracado_via": "Curva",
                "uso_solo": "Não",
                "pessoas": 2,
                "mortos": 0,
                "feridos_leves": 1,
                "feridos_graves": 0,
                "ilesos": 1,
                "ignorados": 0,
                "feridos": 1,
                "veiculos": 1,
                "delegacia": "DEL04-ES",
                "uop": "UOP02-DEL04-ES",
            },
            {
                "data_inversa": "2024-11-18",
                "dia_semana": "segunda-feira",
                "horario": "18:30:00",
                "uf": "ES",
                "br": 262,
                "km": "42,0",
                "municipio": "DOMINGOS MARTINS",
                "causa_acidente": "Velocidade Incompatível",
                "tipo_acidente": "Tombamento",
                "classificacao_acidente": "Com Vítimas Feridas",
                "fase_dia": "Anoitecer",
                "sentido_via": "Decrescente",
                "condicao_metereologica": "Nevoeiro/Neblina",
                "tipo_pista": "Simples",
                "tracado_via": "Curva;Aclive",
                "uso_solo": "Não",
                "pessoas": 5,
                "mortos": 0,
                "feridos_leves": 1,
                "feridos_graves": 2,
                "ilesos": 2,
                "ignorados": 0,
                "feridos": 3,
                "veiculos": 4,
                "delegacia": "DEL02-ES",
                "uop": "UOP01-DEL02-ES",
            },
        ]
    )


# ---------------------------------------------------------------------------
# 1. get_summary_stats e filtros unificados
# ---------------------------------------------------------------------------
def test_get_summary_stats_base_completa(rich_accidents_df):
    res = tools.get_summary_stats(df=rich_accidents_df)
    assert res["total_acidentes"] == 6
    assert res["percentual_da_base"] == 100.0
    assert res["acidentes_fatais"] == 3
    assert res["taxa_letalidade_pct"] == 50.0
    assert res["totais"]["mortos"] == 6
    assert res["totais"]["feridos"] == 9
    assert res["totais"]["veiculos"] == 11
    assert res["periodo"] == {"inicio": "2022-03-15", "fim": "2024-11-18"}


def test_get_summary_stats_filtros_combinados_e_normalizados(rich_accidents_df):
    # Aceita BR com prefixo, acento ausente, string simples em vez de lista e aliases de uso_solo
    res = tools.get_summary_stats(
        filters={
            "br": "BR-101",
            "municipio": "Serra",
            "uso_solo": "urbano",
            "apenas_fatais": True,
            "km_min": "265,0",
            "km_max": 270,
        },
        df=rich_accidents_df,
    )
    assert res["total_acidentes"] == 2
    assert res["totais"]["mortos"] == 3


def test_filtros_intervalo_noturno_e_busca_parcial(rich_accidents_df):
    # Intervalo noturno cruzando meia-noite: 22h até 5h (pega 23:15 e 02:45)
    res_noite = tools.get_summary_stats(
        filters={"hora_inicio": 22, "hora_fim": 5},
        df=rich_accidents_df,
    )
    assert res_noite["total_acidentes"] == 2
    assert res_noite["totais"]["mortos"] == 5

    # Match parcial sem acento em causa_acidente e tracado_via
    res_alcool = tools.get_summary_stats(
        filters={"causa_acidente": "alcool"},
        df=rich_accidents_df,
    )
    assert res_alcool["total_acidentes"] == 1

    res_curva = tools.get_summary_stats(
        filters={"tracado_via": "curva"},
        df=rich_accidents_df,
    )
    assert res_curva["total_acidentes"] == 3


def test_get_summary_stats_sem_resultados_e_df_minimo(sample_accidents_df):
    # Funciona mesmo sem colunas opcionais (pessoas, veiculos, tracado_via, etc.)
    res = tools.get_summary_stats(filters={"municipio": "São Mateus"}, df=sample_accidents_df)
    assert res["total_acidentes"] == 1
    assert res["totais"]["feridos"] == 1

    vazio = tools.get_summary_stats(filters={"ano": [2018]}, df=sample_accidents_df)
    assert vazio["total_acidentes"] == 0
    assert "mensagem" in vazio


# ---------------------------------------------------------------------------
# 2. get_ranking
# ---------------------------------------------------------------------------
def test_get_ranking_por_causa_e_por_mortos(rich_accidents_df):
    r_count = tools.get_ranking(group_by="causa_acidente", top_n=3, df=rich_accidents_df)
    assert r_count["ranking"][0]["grupo"] == "Velocidade Incompatível"
    assert r_count["ranking"][0]["valor"] == 3

    # metric='mortos' com agg default='count' deve somar mortos automaticamente
    r_mortos = tools.get_ranking(group_by="municipio", metric="mortos", top_n=2, df=rich_accidents_df)
    assert r_mortos["agregacao"] == "sum"
    assert r_mortos["ranking"][0]["grupo"] in ("SERRA", "VIANA")
    assert r_mortos["ranking"][0]["valor"] == 3


def test_get_ranking_trecho_km_letalidade_e_ordem_crescente(rich_accidents_df):
    r_trecho = tools.get_ranking(group_by="trecho_km", filters={"br": ["101"]}, df=rich_accidents_df)
    assert r_trecho["ranking"][0]["grupo"] == "BR-101 (km 260 a 270)"
    assert r_trecho["ranking"][0]["acidentes"] == 2

    r_let = tools.get_ranking(
        group_by="tipo_pista",
        metric="taxa_letalidade",
        min_acidentes=2,
        df=rich_accidents_df,
    )
    assert r_let["ranking"][0]["grupo"] == "Dupla"
    assert r_let["ranking"][0]["valor"] == 100.0

    r_asc = tools.get_ranking(group_by="br", ascending=True, df=rich_accidents_df)
    assert r_asc["ordem"] == "crescente"
    assert r_asc["ranking"][0]["grupo"] == "BR-262"
    assert r_asc["ranking"][0]["valor"] == 2


def test_get_ranking_parametro_invalido(rich_accidents_df):
    err = tools.get_ranking(group_by="coluna_inexistente", df=rich_accidents_df)
    assert "erro" in err


# ---------------------------------------------------------------------------
# 3. get_time_series
# ---------------------------------------------------------------------------
def test_get_time_series_ano_e_variacao(rich_accidents_df):
    ts = tools.get_time_series(granularity="ano", metric="acidentes", df=rich_accidents_df)
    periodos = [item["periodo"] for item in ts["serie"]]
    assert periodos == [2022, 2023, 2024]
    assert [item["valor"] for item in ts["serie"]] == [1, 2, 3]
    assert ts["serie"][1]["variacao_anterior_pct"] == 100.0
    assert ts["serie"][2]["variacao_anterior_pct"] == 50.0
    assert ts["resumo"]["pico"]["rotulo"] == "2024"
    assert ts["resumo"]["vale"]["rotulo"] == "2022"


def test_get_time_series_dia_semana_ordenado(rich_accidents_df):
    ts = tools.get_time_series(granularity="dia_semana", metric="acidentes", df=rich_accidents_df)
    ordem = [item["periodo"] for item in ts["serie"]]
    assert ordem == ["segunda-feira", "terça-feira", "quinta-feira", "sexta-feira", "domingo"]


# ---------------------------------------------------------------------------
# 4. compare_groups
# ---------------------------------------------------------------------------
def test_compare_groups_pista_simples_vs_dupla(rich_accidents_df):
    comp = tools.compare_groups(
        dimension="tipo_pista",
        group_a="Dupla",
        group_b="Simples",
        df=rich_accidents_df,
    )
    assert comp["grupo_a"]["total_acidentes"] == 2
    assert comp["grupo_a"]["taxa_letalidade_pct"] == 100.0
    assert comp["grupo_b"]["total_acidentes"] == 4
    assert comp["grupo_b"]["taxa_letalidade_pct"] == 25.0
    assert comp["diferenca_a_menos_b"]["acidentes_abs"] == -2
    assert comp["diferenca_a_menos_b"]["taxa_letalidade_pp"] == 75.0


def test_compare_groups_anos_com_filtro_base(rich_accidents_df):
    comp = tools.compare_groups(
        dimension="ano",
        group_a=2024,
        group_b=2023,
        filters={"br": "101"},
        df=rich_accidents_df,
    )
    assert comp["grupo_a"]["total_acidentes"] == 2
    assert comp["grupo_b"]["total_acidentes"] == 1
    assert comp["diferenca_a_menos_b"]["acidentes_pct"] == 100.0


# ---------------------------------------------------------------------------
# 5. get_cross_tab
# ---------------------------------------------------------------------------
def test_get_cross_tab_absoluto_e_normalizado(rich_accidents_df):
    ct = tools.get_cross_tab(
        row_dim="tipo_pista",
        col_dim="classificacao_acidente",
        df=rich_accidents_df,
    )
    assert ct["normalizacao"] == "absoluto"
    assert ct["tabela"]["Dupla"]["Com Vítimas Fatais"] == 2
    assert ct["tabela"]["Simples"]["Com Vítimas Feridas"] == 2

    ct_row = tools.get_cross_tab(
        row_dim="tipo_pista",
        col_dim="classificacao_acidente",
        normalize="row",
        df=rich_accidents_df,
    )
    assert ct_row["tabela"]["Dupla"]["Com Vítimas Fatais"] == 100.0
    assert ct_row["tabela"]["Simples"]["Com Vítimas Feridas"] == 50.0

    ct_let = tools.get_cross_tab(
        row_dim="tipo_pista",
        col_dim="condicao_metereologica",
        metric="taxa_letalidade",
        df=rich_accidents_df,
    )
    assert ct_let["normalizacao"] == "taxa_letalidade_pct"
    assert ct_let["tabela"]["Dupla"]["Chuva"] == 100.0

    err = tools.get_cross_tab(row_dim="br", col_dim="br", df=rich_accidents_df)
    assert "erro" in err


# ---------------------------------------------------------------------------
# 6. get_extreme_records
# ---------------------------------------------------------------------------
def test_get_extreme_records_mortos_veiculos_e_data(rich_accidents_df):
    top_mortos = tools.get_extreme_records(sort_by="mortos", top_n=2, df=rich_accidents_df)
    assert len(top_mortos["registros"]) == 2
    assert top_mortos["registros"][0]["mortos"] == 3
    assert top_mortos["registros"][0]["municipio"] == "VIANA"
    assert top_mortos["registros"][0]["linha_csv"] == 3

    top_veic = tools.get_extreme_records(sort_by="veiculos", top_n=1, df=rich_accidents_df)
    assert top_veic["registros"][0]["veiculos"] == 4
    assert top_veic["registros"][0]["municipio"] == "DOMINGOS MARTINS"

    mais_antigo = tools.get_extreme_records(sort_by="data_inversa", top_n=1, ascending=True, df=rich_accidents_df)
    assert mais_antigo["registros"][0]["data_inversa"] == "2022-03-15"


# ---------------------------------------------------------------------------
# 7. list_valid_values
# ---------------------------------------------------------------------------
def test_list_valid_values_frequencia_e_busca_sem_acento(rich_accidents_df):
    res = tools.list_valid_values(column="causa_acidente", search="alcool", df=rich_accidents_df)
    assert res["exibidos"] == 1
    assert res["valores"][0]["valor"] == "Ingestão de Álcool pelo Condutor"
    assert res["valores"][0]["acidentes"] == 1

    muns = tools.list_valid_values(column="municipio", limit=2, df=rich_accidents_df)
    assert muns["total_distintos"] == 5
    assert muns["exibidos"] == 2
    assert muns["valores"][0] == {"valor": "SERRA", "acidentes": 2}


# ---------------------------------------------------------------------------
# Dispatcher e schemas JSON
# ---------------------------------------------------------------------------
def test_execute_tool_despacha_todas_as_7_tools_e_trata_erros(rich_accidents_df):
    cases = [
        ("get_summary_stats", {"filters": {"br": ["101"]}}),
        ("get_ranking", {"group_by": "municipio", "top_n": 3}),
        ("get_time_series", {"granularity": "ano"}),
        ("compare_groups", {"dimension": "br", "group_a": "101", "group_b": "262"}),
        ("get_cross_tab", {"row_dim": "tipo_pista", "col_dim": "classificacao_acidente"}),
        ("get_extreme_records", {"sort_by": "mortos", "top_n": 2}),
        ("list_valid_values", {"column": "condicao_metereologica"}),
    ]
    for name, args in cases:
        payload, sources = tools.execute_tool(name, args, df=rich_accidents_df)
        assert "erro" not in payload, f"Tool {name} falhou: {payload}"
        assert len(sources) >= 1

    err_unknown, src_unknown = tools.execute_tool("tool_inexistente", {}, df=rich_accidents_df)
    assert "erro" in err_unknown and src_unknown == []

    err_missing, _ = tools.execute_tool("get_ranking", {}, df=rich_accidents_df)
    assert "erro" in err_missing


def test_schemas_json_das_tools_sao_validos():
    assert len(tools.PANDAS_TOOLS_SCHEMA) == 7
    assert len(tools.ALL_TOOLS_SCHEMA) == 8
    nomes = [t["function"]["name"] for t in tools.ALL_TOOLS_SCHEMA]
    assert nomes == [
        "get_summary_stats",
        "get_ranking",
        "get_time_series",
        "compare_groups",
        "get_cross_tab",
        "get_extreme_records",
        "list_valid_values",
        "search_accidents_semantic",
    ]
    for schema in tools.ALL_TOOLS_SCHEMA:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"
