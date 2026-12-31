"""Página Performance — atribución de rendimiento y costo de oportunidad."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr import pnl as P
from pmgr.config import _today_mx
from pmgr.data import fetch_close_unadjusted, fetch_history
from pmgr.engine import build_portfolio_equity_from_transactions
from pmgr.insights import (
    attribution,
    opportunity_cost,
)
from pmgr.privacy import is_private
from pmgr.theme import (
    C_BLUE,
    C_CYAN,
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
    data_table,
    kpi_card,
    md_safe,
    money,
    section,
    show_chart,
    style_money,
)


def _money(v: float) -> str:
    return money(v, signed=True)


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
        style_money(att[["Ticker", "Estado", "Comprado", "Ganancia", "Mercado", "Alfa", "Selección", "Tamaño", "Momento"]],
                    signed=("Ganancia", "Mercado", "Alfa", "Selección", "Tamaño", "Momento"), plain=("Comprado",)),
        hide_index=True, width="stretch",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Estado": st.column_config.TextColumn("Estado", width="small"),
            "Comprado": st.column_config.NumberColumn("Total comprado"),
            "Ganancia": st.column_config.NumberColumn("Ganancia"),
            "Mercado": st.column_config.NumberColumn(f"Si fuera {bench}",
                                                     help="Lo que habría ganado el índice con tu mismo dinero y fechas"),
            "Alfa": st.column_config.NumberColumn("Alfa", help="Ganancia − lo que habría dado el índice"),
            "Selección": st.column_config.NumberColumn("Selección",
                                                       help="Alfa que habrías tenido con el mismo monto en cada acción"),
            "Tamaño": st.column_config.NumberColumn("Tamaño",
                                                    help="Alfa extra (o perdido) por haber puesto más o menos dinero que el promedio"),
            "Momento": st.column_config.NumberColumn(
                "Compras/ventas",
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


def twin_block(txns: pd.DataFrame, tickers: list, bench: str, first_txn_date, pnl: dict | None) -> dict | None:
    """Calcula UNA vez el «gemelo»: cada DEPÓSITO compra el benchmark al cierre de ese día (o el siguiente hábil) y cada
    RETIRO vende; los depósitos son los mismos de `pmgr/pnl.py` (reales o estimados). Compras, ventas y rebalanceos no
    cuentan. Lo usan las tarjetas de arriba, «Contra el índice» y las tablas de ventas y compras."""
    if txns.empty or first_txn_date is None or pnl is None:
        return None
    start = min([first_txn_date] + ([pnl["first_date"]] if pnl.get("first_date") else []))
    px_all = fetch_history(tickers + [bench], str(start), str(_today_mx()))
    tw = {k: v for k, v in (st.session_state.get("target_weights") or {}).items() if v > 0}
    bpx = px_all[bench] if bench in px_all.columns else None
    price_only = fetch_close_unadjusted(bench, str(start), str(_today_mx())) if bpx is not None else None
    oc = opportunity_cost(txns, px_all, bench, tw or None, contribs=pnl["contribs"], my_value=pnl["value"],
                          price_only=price_only if price_only is not None and not price_only.empty else None)
    return {"px_all": px_all, "oc": oc, "cmp": P.compare_twin(pnl, oc["twin_bench"]), "tw": tw, "start": start}


def _twin_chart(res: dict, twin: dict, nav: pd.Series, bench: str) -> go.Figure | None:
    """Tres líneas: aportado neto, mi portafolio (posiciones + efectivo) y el gemelo. El último punto de cada una
    se fija a las cifras de la tabla (mismo valor y mismo aportado)."""
    ser = twin.get("series")
    if ser is None or ser.empty:
        return None
    mine = P.my_value_path(res, nav, ser.index)
    net, tw = ser["net"].copy(), ser["twin"].copy()
    mine.iloc[-1], net.iloc[-1], tw.iloc[-1] = res["value"], res["net_usd"], twin["bench_value"]
    fig = go.Figure()
    for name, y, clr, dash in (("Aportado neto", net, C_DIM, "dot"), ("Mi portafolio", mine, C_GOLD, "solid"),
                               (f"Gemelo en {bench}", tw, C_CYAN, "solid")):
        fig.add_trace(go.Scatter(x=y.index, y=y.values, name=name, line=dict(color=clr, width=2, dash=dash),
                                 hovertemplate=name + ": $%{y:,.2f}<extra></extra>"))
    lay = dict(PLOTLY_LAYOUT)
    lay.update({"height": 330, "margin": dict(t=30, b=30, l=50, r=20),
                "legend": dict(orientation="h", y=1.08, x=0, bgcolor=f"rgba({RGB_BLACK},0)")})
    fig.update_layout(**lay)
    fig.update_yaxes(tickprefix="$", title_text="USD")
    return fig


def _pts(v) -> str:
    return "—" if v is None else f"{v * 100:+.2f} pts"


def _twin_rows(pnl: dict, cmp: dict, currency: str, private: bool) -> list:
    """Filas de la tabla compacta (mi portafolio · gemelo · diferencia) en la moneda elegida."""
    mxn = currency == "MXN"
    ccy = "MXN" if mxn else "USD"
    m, t, d = cmp["mine"], cmp["twin"], cmp["diff"]
    hid = "•••"
    k = (lambda a: a + "_mxn") if mxn else (lambda a: a)

    def clr(v):
        return None if v is None else (C_GREEN if v >= 0 else C_RED)

    def amt(side, key, signed=False):
        v = side.get(k(key)) if side else None
        return "—" if v is None else (hid if private else money(v, ccy, signed=signed))

    def dmoney(key):
        v = d.get(k(key)) if d else None
        return ("—", None) if v is None else ((hid if private else money(v, ccy, signed=True)), clr(v))

    def pct(side, key):
        v = side.get(k(key)) if side else None
        return "—" if v is None else f"{v:+.2%}"

    def dpct():
        v = d.get(k("pct")) if d else None
        return (_pts(v), clr(v))

    def xr(side, sub):
        x = (side or {}).get("xirr_mxn" if mxn else "xirr_usd")
        return "—" if not x else f"{x[sub]:+.2%}"

    def dxr(sub):
        x = (d or {}).get("xirr_mxn" if mxn else "xirr_usd")
        return (_pts(x[sub]), clr(x[sub])) if x else ("—", None)

    net = pnl["net_mxn"] if mxn else pnl["net_usd"]
    net_txt = "—" if net is None else (hid if private else money(net, ccy))
    return [
        ["Aportado neto", net_txt, net_txt, "—"],
        ["Valor hoy", amt(m, "value"), amt(t, "value"), dmoney("value")],
        ["P&L", amt(m, "pnl", True), amt(t, "pnl", True), dmoney("pnl")],
        ["P&L %", pct(m, "pct"), pct(t, "pct"), dpct()],
        ["XIRR anual", xr(m, "annual"), xr(t, "annual"), dxr("annual")],
        ["XIRR del período", xr(m, "period"), xr(t, "period"), dxr("period")],
    ]


def render_vs_index(blk: dict | None, pnl: dict, txns: pd.DataFrame, bench: str, currency: str) -> None:
    """Pestaña «Contra el índice»: aportado neto, tu portafolio y el gemelo en el benchmark (gráfica y UNA tabla)."""
    private = is_private()
    if blk is None:
        st.caption("Aún no hay depósitos ni compras que comparar con el índice.")
        return
    oc, cmp, tw = blk["oc"], blk["cmp"], blk["tw"]
    tb, tt = oc["twin_bench"], oc["twin_target"]
    st.caption(f"Desde tu primer depósito ({pnl['first_date']}); no cambia con el período de arriba. Cada depósito "
               f"compra {bench} al cierre de ese día y cada retiro vende; tus compras, ventas y rebalanceos no cuentan.")
    with st.expander("¿Cómo se calcula el gemelo?"):
        st.markdown(f"Es el mismo dinero (los mismos depósitos y retiros de tu P&L, reales o estimados) puesto en {bench} "
                    "el mismo día (o el siguiente día hábil). Tu valor = posiciones + efectivo, igual que en el Dashboard. "
                    "Las compras, ventas y rebalanceos son lo que hiciste con ese dinero: por eso no se replican.")
    if tb is None:
        st.warning(f"Sin precios de {bench}: no se puede calcular el portafolio gemelo (—).")
        return
    notes = [t for t in (cmp["twin_reason"], cmp["mine_reason"]) if t]
    if notes:
        st.warning("\n\n".join("• " + (P.mask_amounts(t) if private else t) for t in notes))

    if not private and cmp["twin"] is not None and tb.get("series") is not None:
        nav_ser = build_portfolio_equity_from_transactions(txns, blk["px_all"])
        fig = _twin_chart(pnl, tb, nav_ser, bench)
        if fig is not None:
            show_chart(fig, width="stretch", config=PLOTLY_CONFIG)

    data_table(["", "Mi portafolio", f"Gemelo en {bench}", "Diferencia"], _twin_rows(pnl, cmp, currency, private))
    if currency == "MXN" and pnl.get("mxn_reason") and not private:
        st.caption("En pesos: " + pnl["mxn_reason"])
    if private:
        st.caption("🕶 Modo privado: se ocultan los montos y la gráfica; los porcentajes y la XIRR se mantienen.")

    if tt:
        at = tt["alpha"]
        if tt["negative"]:
            line = "Con tus pesos objetivo el gemelo sale en negativo (—)."
        else:
            line = (f"Con tus pesos objetivo, ese mismo dinero valdría {'•••' if private else money(tt['target_value'])} USD "
                    + ("" if private else f"(tú vas {money(at, signed=True)} {'arriba' if at >= 0 else 'abajo'})") + ".")
        st.caption(md_safe(line) + (f" Cobertura de precios {tt['coverage']:.0%}: parte de los pesos no tenía precio en las fechas "
                           "tempranas y se repartió entre los demás." if tt["coverage"] < 0.9 else ""))

    dv = tb.get("dividends_value")
    base = (f"ⓘ Dividendos: el gemelo usa precios ajustados e incluye los dividendos reinvertidos de {bench}"
            + ("" if dv is None else f" (≈ {'•••' if private else money(dv)}"
               + (f", {round(dv / tb['bench_pnl'], 6) + 0.0:.0%} de su ganancia" if tb["bench_pnl"] > 0 else "") + ")") + ". ")
    if dv is None:
        base += "No se pudo obtener el precio sin ajustar para separarlos. "
    if pnl["dividends"] <= 0:
        base += ("Tu portafolio no los incluye porque no están registrados en tu log, así que tu resultado frente al "
                 "índice sale por debajo del real (vayas arriba o abajo, con tus dividendos la comparación te "
                 "favorecería más).")
    else:
        base += "Tu log sí registra dividendos; revisa que estén todos."
    st.caption(md_safe(base))


def render_sells(blk: dict | None, bench: str) -> None:
    sells = blk["oc"]["sells"] if blk else pd.DataFrame()
    if sells.empty:
        st.caption("Aún no has vendido nada.")
        return
    left = float(sells["Si la conservabas"].sum())
    n_good = int((sells["Si la conservabas"] < 0).sum())
    st.markdown(
        f"<div style='font-size:0.86rem;color:{C_TEXT2};margin-bottom:8px;'>"
        f"Si hubieras conservado todo lo que vendiste, hoy tendrías "
        f"<b style='color:{C_ORANGE if left > 0 else C_GREEN};'>{money(abs(left))}</b> "
        f"{'más' if left >= 0 else 'menos'}. Vender fue buena idea en <b>{n_good} de {len(sells)}</b> ventas."
        f"</div>", unsafe_allow_html=True)
    show = sells.copy()
    show["Veredicto"] = np.where(show["Si la conservabas"] < 0, "Bien vendida", "Habría ganado más")
    show["Cambio"] = show["Cambio"] * 100
    show = show[["Fecha", "Ticker", "Títulos", "Vendiste a", "Hoy", "Cambio", "Si la conservabas", "Veredicto"]]
    st.dataframe(style_money(show, signed=("Si la conservabas",), plain=("Vendiste a", "Hoy")),
                 hide_index=True, width="stretch", column_config={
        "Títulos": st.column_config.NumberColumn("Títulos", format="%.4f"),
        "Vendiste a": st.column_config.NumberColumn("Vendiste a"),
        "Hoy": st.column_config.NumberColumn("Precio hoy"),
        "Cambio": st.column_config.NumberColumn("Cambio desde la venta", format="%+.1f%%"),
        "Si la conservabas": st.column_config.NumberColumn(
            "Si la conservabas",
            help="Positivo = dejaste de ganar eso por vender. Negativo = vender te evitó perder."),
    })


def render_buys(blk: dict | None, bench: str) -> None:
    buys = blk["oc"]["buys"] if blk else pd.DataFrame()
    if buys.empty:
        st.caption("Sin compras registradas.")
        return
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
    show = show[["Fecha", "Ticker", "Monto", "Compraste a", "Hoy", "Rendimiento", "Benchmark", "Alfa $"]]
    st.dataframe(style_money(show, signed=("Alfa $",), plain=("Monto", "Compraste a", "Hoy")),
                 hide_index=True, width="stretch", column_config={
        "Monto": st.column_config.NumberColumn("Monto"),
        "Compraste a": st.column_config.NumberColumn("Compraste a"),
        "Hoy": st.column_config.NumberColumn("Precio hoy"),
        "Rendimiento": st.column_config.NumberColumn("Rend. desde la compra", format="%+.1f%%"),
        "Benchmark": st.column_config.NumberColumn(f"{bench} mismo período", format="%+.1f%%"),
        "Alfa $": st.column_config.NumberColumn("Ganancia extra vs índice",
                                                help="Monto × (rendimiento de la acción − rendimiento del índice)"),
    })


def render_trades_missing(blk: dict | None) -> None:
    if blk and blk["oc"]["missing"]:
        st.caption(f"⚠️ Sin precios para **{', '.join(blk['oc']['missing'])}**: no entran en estos cálculos.")
