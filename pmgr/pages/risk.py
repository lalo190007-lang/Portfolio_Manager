"""Página Técnico — concentración/exposición y escenarios históricos de estrés."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr.data import (
    fetch_history,
    fetch_live_prices,
    get_profiles,
)
from pmgr.insights import (
    SCENARIOS,
    concentration_stats,
    country_label,
    exposure_by,
    historical_stress,
    portfolio_risk,
    sector_label,
    weights_from_values,
)
from pmgr.theme import (
    C_BLUE,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_RED,
    C_TEXT2,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_TEXT,
    kpi_card,
    section,
)

_CONC_WARN = 0.40        # un sector/país por encima de esto se marca


def current_weights_live(hdf: pd.DataFrame) -> dict:
    """Pesos actuales por valor de mercado (precios en vivo)."""
    prices = fetch_live_prices(tuple(sorted(hdf["Ticker"].astype(str).tolist())))
    vals = {str(r["Ticker"]): float(r["Shares"]) * float(prices.get(r["Ticker"], {}).get("price", 0) or 0)
            for _, r in hdf.iterrows()}
    return weights_from_values(vals)


def _exposure_bar(s: pd.Series, title: str) -> go.Figure:
    s = s.sort_values()
    fig = go.Figure(go.Bar(
        x=s.values * 100, y=list(s.index), orientation="h",
        marker=dict(color=[C_ORANGE if v > _CONC_WARN else C_BLUE for v in s.values], cornerradius=3),
        text=[f"{v:.0%}" for v in s.values], textposition="outside",
        textfont=dict(size=10, family=FONT_MONO_NAME, color=C_TEXT2),
        hovertemplate="<b>%{y}</b><br>%{x:.1f}% del portafolio<extra></extra>", cliponaxis=False))
    lay = dict(PLOTLY_LAYOUT)
    lay.update({"height": max(180, 38 * len(s) + 70), "hovermode": "closest", "showlegend": False,
                "margin": dict(t=36, b=20, l=8, r=48),
                "title": dict(text=title, font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0)})
    fig.update_layout(**lay)
    fig.update_xaxes(ticksuffix="%", range=[0, max(100 * float(s.max()) * 1.18, 10)])
    fig.update_yaxes(tickfont=dict(size=10, color=C_TEXT2), automargin=True)
    return fig


def render_concentration(hdf: pd.DataFrame, returns_df: pd.DataFrame, bench: str, rf: float) -> None:
    section("CONCENTRACIÓN Y EXPOSICIÓN")
    w = current_weights_live(hdf)
    if len(w) < 1:
        st.caption("Sin precios para calcular tus pesos.")
        return
    cs = concentration_stats(w)
    bench_r = returns_df[bench] if bench in returns_df.columns else None
    rk = portfolio_risk(w, returns_df, bench_r, rf)
    top_t = max(w, key=w.get)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Posiciones efectivas", f"{cs['n_eff']:.1f}",
                 f"de {cs['n']} · {cs['top3']:.0%} en las 3 mayores",
                 accent=C_GREEN if cs["n_eff"] >= 0.6 * cs["n"] else C_ORANGE)
    with k2:
        kpi_card("Mayor posición", f"{top_t} {cs['top1']:.0%}", "del valor del portafolio",
                 accent=C_RED if cs["top1"] > 0.30 else "")
    with k3:
        ac = rk["avg_corr"]
        kpi_card("Correlación media", f"{ac:.2f}" if np.isfinite(ac) else "—",
                 "entre tus posiciones (ponderada)",
                 accent=(C_RED if ac > 0.6 else C_GREEN if ac < 0.4 else C_GOLD) if np.isfinite(ac) else "")
    with k4:
        dr = rk["div_ratio"]
        kpi_card("Ratio de diversificación", f"{dr:.2f}" if np.isfinite(dr) else "—",
                 "1.0 = nada diversificado; más alto es mejor",
                 accent=(C_GREEN if dr > 1.3 else C_GOLD) if np.isfinite(dr) else "")
    st.caption(
        "**Posiciones efectivas** = cuántas posiciones del mismo tamaño tendrían tu mismo nivel de "
        "concentración (1 / suma de pesos²). Si tienes 12 pero solo 6 efectivas, unas pocas mandan. "
        + (f"Cobertura de datos para el riesgo: {rk['covered']:.0%} del portafolio." if rk["covered"] < 0.999 else ""))

    with st.spinner("Consultando sectores y países…"):
        prof = get_profiles(list(w))
    if not prof:
        st.caption("⚠️ No pude consultar los sectores en Yahoo Finance en este momento; vuelve a intentarlo en un rato.")
        return
    sec = exposure_by(w, {t: sector_label(prof.get(t)) for t in w})
    cty = exposure_by(w, {t: country_label(prof.get(t)) for t in w})
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_exposure_bar(sec, "Por sector"), width="stretch", config=PLOTLY_CONFIG)
    with c2:
        st.plotly_chart(_exposure_bar(cty, "Por país de la empresa"), width="stretch", config=PLOTLY_CONFIG)
    alerts = [f"**{k}** pesa **{v:.0%}**" for k, v in list(sec.items()) + list(cty.items())
              if v > _CONC_WARN and not str(k).startswith("Fondos/ETF") and k != "Sin clasificar"]
    if alerts:
        st.warning("Concentración alta (más de 40 %): " + " · ".join(alerts) + ". "
                   "Si ese grupo cae, arrastra una parte grande de tu portafolio.")
    st.caption("Los fondos/ETF se agrupan por su categoría porque no se desglosa su contenido; "
               "un ETF de tecnología suma riesgo de tecnología aunque aquí aparezca aparte.")


def _betas(tickers: list, returns_df: pd.DataFrame, bench: str) -> dict:
    out = {}
    if bench not in returns_df.columns:
        return out
    for t in tickers:
        if t in returns_df.columns:
            j = returns_df[[t, bench]].dropna()
            if len(j) > 30 and j[bench].var() > 0:
                out[t] = float(max(0.1, min(j[t].cov(j[bench]) / j[bench].var(), 3.0)))
    return out


def render_historical_stress(hdf: pd.DataFrame, tickers: list, bench: str, returns_df: pd.DataFrame) -> None:
    section("ESCENARIOS HISTÓRICOS — ¿QUÉ HABRÍA PASADO?")
    st.caption(
        "Aplica tus pesos actuales a tramos reales del mercado (del máximo al mínimo del S&P 500). "
        "Si un activo ya existía, se usan sus rendimientos reales; si no existía (acciones recientes), "
        "se estima con su beta × lo que hizo el benchmark. Los pesos se mantienen constantes. "
        "El pasado no garantiza el futuro: es una referencia de qué tan fuerte puede doler.")
    w = current_weights_live(hdf)
    if not w:
        st.caption("Sin precios para calcular tus pesos.")
        return
    names = [s[0] for s in SCENARIOS]
    sel = st.multiselect("Escenarios", names, default=names, key="hist_stress_sel")
    if not sel:
        return
    betas = _betas(list(w), returns_df, bench)
    rows, detail = [], {}
    for name, a, b in SCENARIOS:
        if name not in sel:
            continue
        with st.spinner(f"Descargando {name}…"):
            px_s = fetch_history(list(w) + [bench], a, b)
        res = historical_stress(w, px_s, bench, betas)
        if not res.get("ok"):
            rows.append({"Escenario": name, "Período": f"{a} → {b}", "Benchmark": np.nan,
                         "Portafolio": np.nan, "Vs benchmark": np.nan, "Peor caída": np.nan,
                         "Estimados": "sin datos"})
            continue
        detail[name] = res
        rows.append({"Escenario": name, "Período": f"{a} → {b}", "Benchmark": res["bench"] * 100,
                     "Portafolio": res["portfolio"] * 100,
                     "Vs benchmark": (res["portfolio"] - res["bench"]) * 100,
                     "Peor caída": res["maxdd"] * 100,
                     "Estimados": f"{res['n_proxy']} de {len(res['detail'])}"})
    tbl = pd.DataFrame(rows)
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "Benchmark": st.column_config.NumberColumn(f"{bench}", format="%+.1f%%"),
        "Portafolio": st.column_config.NumberColumn("Tu portafolio", format="%+.1f%%"),
        "Vs benchmark": st.column_config.NumberColumn("Diferencia", format="%+.1f pts",
                                                      help="Negativo = tu portafolio habría caído más que el índice"),
        "Peor caída": st.column_config.NumberColumn("Peor caída en el tramo", format="%.1f%%"),
        "Estimados": st.column_config.TextColumn("Activos estimados", help="Los que no existían en ese tramo y se estimaron con su beta"),
    })
    if not detail:
        st.caption("Sin datos para los escenarios elegidos (¿Yahoo está limitando las descargas?).")
        return
    pick = st.selectbox("Ver detalle por posición de:", list(detail), key="hist_stress_pick")
    d = detail[pick]["detail"].copy()
    d["Aporte"] = d["Peso"] * d["Rendimiento"] * 100
    d["Peso"] = d["Peso"] * 100
    d["Rendimiento"] = d["Rendimiento"] * 100
    cA, cB = st.columns([3, 2])
    with cA:
        st.dataframe(d[["Ticker", "Peso", "Método", "Rendimiento", "Aporte"]], hide_index=True, width="stretch",
                     column_config={
                         "Peso": st.column_config.NumberColumn("Peso", format="%.1f%%"),
                         "Rendimiento": st.column_config.NumberColumn("Rendimiento", format="%+.1f%%"),
                         "Aporte": st.column_config.NumberColumn("Aporte al portafolio", format="%+.1f pts",
                                                                 help="Peso × rendimiento: cuánto restó (o sumó) al total"),
                     })
    with cB:
        ds = d.sort_values("Aporte")
        fig = go.Figure(go.Bar(x=ds["Aporte"], y=ds["Ticker"], orientation="h",
                               marker=dict(color=[C_RED if v < 0 else C_GREEN for v in ds["Aporte"]], cornerradius=3),
                               hovertemplate="<b>%{y}</b> %{x:+.1f} pts<extra></extra>"))
        lay = dict(PLOTLY_LAYOUT)
        lay.update({"height": max(200, 30 * len(ds) + 60), "hovermode": "closest", "showlegend": False,
                    "margin": dict(t=24, b=24, l=8, r=12)})
        fig.update_layout(**lay)
        fig.update_xaxes(ticksuffix=" pts")
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    if detail[pick]["n_proxy"]:
        st.caption(f"{detail[pick]['n_proxy']} activo(s) no existían en ese tramo: su resultado es una estimación (beta × benchmark).")
