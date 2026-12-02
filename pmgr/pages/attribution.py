"""Página Performance — atribución de rendimiento y costo de oportunidad."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr.config import _today_mx
from pmgr.data import fetch_history
from pmgr.insights import (
    attribution,
    opportunity_cost,
)
from pmgr.theme import (
    C_BLUE,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_BLACK,
    RGB_TEXT,
    kpi_card,
    section,
    show_chart,
)


def _money(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}${abs(v):,.2f}"


def _clr(v: float) -> str:
    return C_GREEN if v >= 0 else C_RED


def render_attribution(txns: pd.DataFrame, tickers: list, bench: str, first_txn_date, px_all=None) -> None:
    """¿De dónde salió tu ganancia? Mercado + selección + tamaño de posición."""
    if txns.empty or first_txn_date is None:
        return
    section("ATRIBUCIÓN — ¿DE DÓNDE SALIÓ TU GANANCIA?")
    if px_all is None:
        px_all = fetch_history(tickers + [bench], str(first_txn_date), str(_today_mx()))
    att = attribution(txns, px_all, bench)
    if att.empty:
        st.caption("Aún no hay historial suficiente para calcular la atribución.")
        return
    has_alpha = att["Alfa"].notna().any()
    total = float(att["Ganancia"].sum())
    st.caption(
        f"Separa tu ganancia en lo que habría hecho **{bench}** con ese mismo dinero en las mismas "
        "fechas (mercado) y lo que tú agregaste o perdiste con tus decisiones (alfa). Incluye "
        "posiciones cerradas y dividendos.")
    if not has_alpha:
        st.warning(f"Sin precios de {bench}: solo se muestra la ganancia por posición.")
    else:
        mkt = float(att["Mercado"].sum()); sel = float(att["Selección"].sum()); siz = float(att["Tamaño"].sum())
        k1, k2, k3, k4 = st.columns(4)
        with k1: kpi_card("Ganancia total", _money(total), "realizada + no realizada + dividendos",
                          accent=_clr(total))
        with k2: kpi_card(f"Mercado ({bench})", _money(mkt), "lo que habría dado el índice", accent=C_BLUE)
        with k3: kpi_card("Selección", _money(sel), "qué tan bien elegiste las acciones",
                          accent=_clr(sel))
        with k4: kpi_card("Tamaño de posición", _money(siz), "poner más o menos dinero en cada una",
                          accent=_clr(siz))
        fig = go.Figure(go.Waterfall(
            orientation="v", x=[f"Mercado ({bench})", "Selección", "Tamaño", "Ganancia total"],
            measure=["relative", "relative", "relative", "total"], y=[mkt, sel, siz, 0],
            text=[_money(mkt), _money(sel), _money(siz), _money(total)], textposition="outside",
            textfont=dict(size=11, family=FONT_MONO_NAME, color=C_TEXT2),
            increasing=dict(marker=dict(color=C_GREEN)), decreasing=dict(marker=dict(color=C_RED)),
            totals=dict(marker=dict(color=C_GOLD)),
            connector=dict(line=dict(color=f"rgba({RGB_TEXT},0.25)", width=1)),
            hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>"))
        lay = dict(PLOTLY_LAYOUT)
        lay.update({"height": 330, "hovermode": "closest", "showlegend": False,
                    "margin": dict(t=30, b=30, l=50, r=20)})
        fig.update_layout(**lay)
        fig.update_yaxes(tickprefix="$")
        show_chart(fig, width="stretch", config=PLOTLY_CONFIG)

        d = att.sort_values("Ganancia")
        fig2 = go.Figure()
        for col, clr in (("Mercado", C_BLUE), ("Selección", C_GOLD), ("Tamaño", C_PURPLE)):
            fig2.add_trace(go.Bar(name=col, y=d["Ticker"], x=d[col], orientation="h",
                                  marker=dict(color=clr), hovertemplate=f"<b>%{{y}}</b> {col}: %{{x:+,.2f}}<extra></extra>"))
        fig2.add_trace(go.Scatter(name="Ganancia", y=d["Ticker"], x=d["Ganancia"], mode="markers",
                                  marker=dict(color=C_TEXT, size=9, symbol="diamond", line=dict(color=C_DIM, width=1)),
                                  hovertemplate="<b>%{y}</b> ganancia: %{x:+,.2f}<extra></extra>"))
        lay2 = dict(PLOTLY_LAYOUT)
        lay2.update({"height": max(260, 34 * len(d) + 90), "barmode": "relative", "hovermode": "closest",
                     "margin": dict(t=36, b=30, l=8, r=20),
                     "legend": dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor=f"rgba({RGB_BLACK},0)"),
                     "title": dict(text="Por posición ($)", font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0)})
        fig2.update_layout(**lay2)
        fig2.update_xaxes(tickprefix="$")
        show_chart(fig2, width="stretch", config=PLOTLY_CONFIG)

    st.dataframe(
        att[["Ticker", "Estado", "Comprado", "Ganancia", "Mercado", "Alfa", "Selección", "Tamaño", "Momento"]],
        hide_index=True, width="stretch",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Estado": st.column_config.TextColumn("Estado", width="small"),
            "Comprado": st.column_config.NumberColumn("Total comprado", format="$%.2f"),
            "Ganancia": st.column_config.NumberColumn("Ganancia", format="$%+.2f"),
            "Mercado": st.column_config.NumberColumn(f"Si fuera {bench}", format="$%+.2f",
                                                     help="Lo que habría ganado el índice con tu mismo dinero y fechas"),
            "Alfa": st.column_config.NumberColumn("Alfa", format="$%+.2f",
                                                  help="Ganancia − lo que habría dado el índice"),
            "Selección": st.column_config.NumberColumn("Selección", format="$%+.2f",
                                                       help="Alfa que habrías tenido con el mismo monto en cada acción"),
            "Tamaño": st.column_config.NumberColumn("Tamaño", format="$%+.2f",
                                                    help="Alfa extra (o perdido) por haber puesto más o menos dinero que el promedio"),
            "Momento": st.column_config.NumberColumn(
                "Compras/ventas", format="$%+.2f",
                help="Tu ganancia menos lo que habrías tenido comprando todo el primer día y manteniendo. "
                     "Positivo = tus compras y ventas posteriores ayudaron."),
        })
    with st.expander("¿Cómo se calcula?"):
        st.markdown(
            f"- **Mercado:** cada compra (o venta) tuya se replica en {bench} el mismo día; es lo que ese dinero "
            "habría ganado en el índice.\n"
            "- **Alfa = Ganancia − Mercado.** Positivo: la acción le ganó al índice con tu dinero.\n"
            "- **Selección y Tamaño dividen el alfa:** *Selección* es el alfa que tendrías si hubieras puesto "
            "el mismo monto promedio en cada acción; *Tamaño* es lo que cambió por haber puesto más o menos "
            "que ese promedio (si pusiste más en las que ganaron, suma). Selección + Tamaño = Alfa.\n"
            "- **Compras/ventas** es una vista aparte (no se suma): compara con haber comprado todo el primer día.\n"
            "- Los precios son cierres ajustados por dividendos y splits; los montos, tus precios reales.")
    miss = att.attrs.get("missing") or []
    if miss:
        st.caption(f"⚠️ Sin precios para **{', '.join(miss)}**: no aparecen en esta sección.")


def render_opportunity_cost(txns: pd.DataFrame, tickers: list, bench: str, first_txn_date, px_all=None) -> None:
    """¿Cuánto costó (o ahorró) cada decisión frente a no hacer nada o a indexar?"""
    if txns.empty or first_txn_date is None:
        return
    section("COSTO DE OPORTUNIDAD")
    if px_all is None:
        px_all = fetch_history(tickers + [bench], str(first_txn_date), str(_today_mx()))
    tw = {k: v for k, v in (st.session_state.get("target_weights") or {}).items() if v > 0}
    oc = opportunity_cost(txns, px_all, bench, tw or None)
    tb, tt = oc["twin_bench"], oc["twin_target"]
    st.caption(
        f"Compara tu dinero con **el mismo dinero** (mismas aportaciones y retiros, mismas fechas) en {bench}"
        + (" y en tus pesos objetivo" if tw else "") + ", y revisa cada venta y cada compra por separado.")
    if tb is None:
        st.warning(f"Sin precios de {bench}: no se puede calcular el portafolio gemelo.")
    else:
        cols = st.columns(3 if tt else 2)
        a = tb["alpha"]
        with cols[0]:
            kpi_card("Tu portafolio hoy", f"${tb['actual_value']:,.2f}", f"neto invertido ${tb['net']:,.2f}",
                     accent=C_GOLD)
        with cols[1]:
            kpi_card(f"Con ese dinero en {bench}", f"${tb['bench_value']:,.2f}",
                     f"tú vas {_money(a)} {'arriba' if a >= 0 else 'abajo'}", accent=_clr(a))
        if tt:
            at = tt["alpha"]
            with cols[2]:
                kpi_card("Con tus pesos objetivo", f"${tt['target_value']:,.2f}",
                         f"tú vas {_money(at)} {'arriba' if at >= 0 else 'abajo'}", accent=_clr(at))
            if tt["coverage"] < 0.9:
                st.caption(f"ℹ️ Parte de tus pesos objetivo no tenía precio en las fechas tempranas "
                           f"(cobertura {tt['coverage']:.0%}); se repartió entre los demás.")
    sells, buys = oc["sells"], oc["buys"]
    t_sells, t_buys = st.tabs(["Mis ventas", "Mis compras"])
    with t_sells:
        if sells.empty:
            st.caption("Aún no has vendido nada.")
        else:
            left = float(sells["Si la conservabas"].sum())
            n_good = int((sells["Si la conservabas"] < 0).sum())
            st.markdown(
                f"<div style='font-size:0.86rem;color:{C_TEXT2};margin-bottom:8px;'>"
                f"Si hubieras conservado todo lo que vendiste, hoy tendrías "
                f"<b style='color:{C_ORANGE if left > 0 else C_GREEN};'>{_money(left)}</b> "
                f"{'más' if left >= 0 else 'menos'}. Vender fue buena idea en <b>{n_good} de {len(sells)}</b> ventas."
                f"</div>", unsafe_allow_html=True)
            show = sells.copy()
            show["Veredicto"] = np.where(show["Si la conservabas"] < 0, "Bien vendida", "Habría ganado más")
            show["Cambio"] = show["Cambio"] * 100
            st.dataframe(show[["Fecha", "Ticker", "Títulos", "Vendiste a", "Hoy", "Cambio", "Si la conservabas", "Veredicto"]],
                         hide_index=True, width="stretch", column_config={
                "Títulos": st.column_config.NumberColumn("Títulos", format="%.4f"),
                "Vendiste a": st.column_config.NumberColumn("Vendiste a", format="$%.2f"),
                "Hoy": st.column_config.NumberColumn("Precio hoy", format="$%.2f"),
                "Cambio": st.column_config.NumberColumn("Cambio desde la venta", format="%+.1f%%"),
                "Si la conservabas": st.column_config.NumberColumn(
                    "Si la conservabas", format="$%+.2f",
                    help="Positivo = dejaste de ganar eso por vender. Negativo = vender te evitó perder."),
            })
    with t_buys:
        if buys.empty:
            st.caption("Sin compras registradas.")
        else:
            tot_a = float(buys["Alfa $"].sum(skipna=True))
            n_beat = int((buys["Alfa $"] > 0).sum())
            st.markdown(
                f"<div style='font-size:0.86rem;color:{C_TEXT2};margin-bottom:8px;'>"
                f"Comparadas con {bench} desde el día de cada compra, tus compras sumaron "
                f"<b style='color:{_clr(tot_a)};'>{_money(tot_a)}</b>; "
                f"le ganaron al índice <b>{n_beat} de {len(buys)}</b>."
                f"</div>", unsafe_allow_html=True)
            show = buys.copy()
            for c in ("Rendimiento", "Benchmark"):
                show[c] = show[c] * 100
            st.dataframe(show[["Fecha", "Ticker", "Monto", "Compraste a", "Hoy", "Rendimiento", "Benchmark", "Alfa $"]],
                         hide_index=True, width="stretch", column_config={
                "Monto": st.column_config.NumberColumn("Monto", format="$%.2f"),
                "Compraste a": st.column_config.NumberColumn("Compraste a", format="$%.2f"),
                "Hoy": st.column_config.NumberColumn("Precio hoy", format="$%.2f"),
                "Rendimiento": st.column_config.NumberColumn("Rend. desde la compra", format="%+.1f%%"),
                "Benchmark": st.column_config.NumberColumn(f"{bench} mismo período", format="%+.1f%%"),
                "Alfa $": st.column_config.NumberColumn("Ganancia extra vs índice", format="$%+.2f",
                                                        help="Monto × (rendimiento de la acción − rendimiento del índice)"),
            })
    if oc["missing"]:
        st.caption(f"⚠️ Sin precios para **{', '.join(oc['missing'])}**: no entran en estos cálculos.")
