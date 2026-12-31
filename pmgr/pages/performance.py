"""Página: performance"""

import os
import json
import warnings
import traceback
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests
from io import StringIO

from pmgr.indicators import (
    drawdown_series,
)
from pmgr.config import (
    CASH_TICKER,
    TRADING_DAYS,
    _today_dt,
    _today_mx,
)
from pmgr.data import (
    _HIST_STATUS,
    clear_history_cache,
    fetch_history,
    fetch_live_prices,
)
from pmgr.engine import (
    adjusted_transactions_df,
    build_portfolio_equity,
    build_portfolio_equity_from_transactions,
    build_twr_series,
    compute_performance_metrics,
    compute_realized_pnl,
    holdings_df,
    portfolio_pnl,
)
from pmgr import pnl as P
from pmgr.pages.pnl_panel import headline
from pmgr.pages.attribution import (
    render_attribution,
    render_buys,
    render_sells,
    render_trades_missing,
    render_vs_index,
    twin_block,
)
from pmgr.perfcalc import (
    _extreme_stats,
    _period_returns,
    compute_position_returns,
    compute_relative_metrics,
)
from pmgr.theme import (
    C_BLUE,
    C_CARD,
    C_CYAN,
    C_CYAN_LT,
    C_DIM,
    C_GOLD,
    C_GOLD_LT,
    C_GREEN,
    C_GREEN_MD,
    C_MUTED,
    C_ORANGE,
    C_PINK,
    C_PURPLE,
    C_PURPLE_LT,
    C_RED,
    C_ROSE,
    C_TEXT,
    C_TEXT2,
    C_TEXT3,
    FONT_MONO,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_BG,
    RGB_BLACK,
    RGB_RED,
    RGB_TEXT,
    data_table,
    kpi_card,
    section,
    show_chart,
    empty_state,
    loading,
    style_money,
)


_POS_COLORS = [C_BLUE, C_GREEN, C_GOLD, C_PURPLE, C_ORANGE, C_CYAN, C_ROSE,
               C_PURPLE, C_GREEN_MD, C_PINK, C_ORANGE, C_CYAN, C_GOLD_LT, C_PURPLE_LT,
               C_RED, C_CYAN_LT]


def _render_position_returns(txns: pd.DataFrame, tickers: list[str], bench: str,
                             first_txn_date) -> None:
    """Sección de Performance: rendimiento por acción a lo largo de todo el historial."""
    if txns.empty or first_txn_date is None:
        return
    px_all = fetch_history(tickers + [bench], str(first_txn_date), str(_today_mx()))
    curves, summ = compute_position_returns(txns, px_all, bench)
    if summ.empty:
        st.caption("Aún no hay historial suficiente para calcular el rendimiento por acción.")
        return
    st.caption(
        "Cuánto rindió cada acción **mientras la tuviste**, desde tu precio de compra hasta hoy "
        "(o hasta tu precio de venta), incluyendo las que ya vendiste. No depende de cuánto dinero "
        "pusiste en cada una, así que son comparables entre sí.")

    # ── Resumen ──
    n_all, n_open = len(summ), int((summ["Estado"] == "Abierta").sum())
    winners = int((summ["Rendimiento"] > 0).sum())
    best, worst = summ.iloc[0], summ.iloc[-1]
    has_bench = summ["Benchmark"].notna().any()
    beat = int((summ["Diferencia"] > 0).sum()) if has_bench else None
    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("Acciones en tu historial", f"{n_all}",
                      f"{n_open} abiertas · {n_all - n_open} cerradas")
    with k2: kpi_card("Con ganancia", f"{winners} de {n_all}", f"{winners / n_all:.0%} de aciertos",
                      accent=C_GREEN if winners * 2 >= n_all else C_RED)
    with k3: kpi_card("Mejor", f"{best['Ticker']} {best['Rendimiento']:+.0f}%",
                      f"peor: {worst['Ticker']} {worst['Rendimiento']:+.0f}%", accent=C_GREEN)
    with k4:
        if beat is not None:
            kpi_card(f"Le ganaron a {bench}", f"{beat} de {n_all}",
                     "en los mismos días que las tuviste",
                     accent=C_GREEN if beat * 2 >= n_all else C_RED)
        else:
            kpi_card(f"Vs {bench}", "—", "sin datos del benchmark")

    # ── Gráfica: una línea por acción ──
    all_t = summ["Ticker"].tolist()
    open_t = summ.loc[summ["Estado"] == "Abierta", "Ticker"].tolist()
    if "perf_pos_sel" not in st.session_state:
        st.session_state["perf_pos_sel"] = (open_t or all_t)[:12]
    st.session_state["perf_pos_sel"] = [t for t in st.session_state["perf_pos_sel"] if t in all_t]
    c_sel, c_btn, c_mode = st.columns([4, 1.2, 1.6], vertical_alignment="bottom")
    with c_btn:
        if st.button("Ver todas", key="perf_pos_all", width="stretch",
                     help="Incluye también las posiciones ya cerradas"):
            st.session_state["perf_pos_sel"] = all_t
            st.rerun()
    with c_sel:
        sel = st.multiselect("Acciones a graficar", all_t, key="perf_pos_sel",
                             format_func=lambda t: t if t in open_t else f"{t} (cerrada)")
    with c_mode:
        aligned = st.toggle("Alinear desde la compra", key="perf_pos_aligned",
                            help="Pone a todas a partir del día 0 para comparar su trayectoria "
                                 "sin importar en qué fecha las compraste.")
    if sel:
        fig = go.Figure()
        for i, t in enumerate(all_t):
            if t not in sel:
                continue
            s = curves[t] - 100.0
            clr = _POS_COLORS[i % len(_POS_COLORS)]
            closed = t not in open_t
            if aligned:
                x, y = list(range(len(s))), s.values
            else:
                # Huecos (NaN) en los días sin posición: la línea se corta si vendiste y recompraste
                full = s.reindex(px_all.index[(px_all.index >= s.index[0]) & (px_all.index <= s.index[-1])])
                x, y = full.index, full.values
            fig.add_trace(go.Scatter(
                x=x, y=y, name=f"{t} {s.iloc[-1]:+.0f}%", mode="lines", connectgaps=False,
                line=dict(color=clr, width=1.6 if closed else 2.2, dash="dot" if closed else "solid"),
                hovertemplate=f"<b>{t}</b> %{{y:+.1f}}%<extra></extra>"))
        fig.add_hline(y=0, line_width=1, line_color=f"rgba({RGB_TEXT},0.25)")
        _lay = dict(PLOTLY_LAYOUT)
        _lay.update({"height": 420, "hovermode": "x unified" if not aligned else "closest",
                     "yaxis_title": "Rendimiento desde tu compra (%)",
                     "xaxis_title": "Días de mercado en cartera" if aligned else None})
        fig.update_layout(**_lay)
        fig.update_yaxes(ticksuffix="%")
        show_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        st.caption("Línea punteada = posición ya cerrada. El número junto al ticker es su "
                   "rendimiento total.")

    # ── Tabla ──
    show = summ.copy()
    show["Desde"] = show["Desde"].astype(str)
    show["Hasta"] = show["Hasta"].apply(lambda d: "hoy" if d is None or pd.isna(d) else str(d))
    st.dataframe(
        style_money(show[["Ticker", "Estado", "Desde", "Hasta", "Días", "Rendimiento", "Benchmark",
                          "Diferencia", "Ganancia", "Invertido", "Sobre invertido"]],
                    signed=("Ganancia",), plain=("Invertido",)),
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Estado": st.column_config.TextColumn("Estado", width="small"),
            "Días": st.column_config.NumberColumn("Días", format="%d", width="small",
                                                  help="Días de mercado con la posición abierta"),
            "Rendimiento": st.column_config.NumberColumn(
                "Rendimiento", format="%+.1f%%",
                help="Lo que rindió la acción mientras la tuviste (ponderado por tiempo)"),
            "Benchmark": st.column_config.NumberColumn(
                f"{bench} mismos días", format="%+.1f%%",
                help=f"Lo que hizo {bench} exactamente en los días que tuviste la acción"),
            "Diferencia": st.column_config.NumberColumn(
                "Vs benchmark", format="%+.1f pts",
                help="Positivo = la acción le ganó al índice mientras la tuviste"),
            "Ganancia": st.column_config.NumberColumn(
                "Ganancia total", help="Realizada + no realizada + dividendos"),
            "Invertido": st.column_config.NumberColumn(
                "Total comprado", help="Suma de todas tus compras de esa acción"),
            "Sobre invertido": st.column_config.NumberColumn(
                "Ganancia / comprado", format="%+.1f%%",
                help="Ganancia total entre todo lo que compraste. Difiere del rendimiento "
                     "cuando compraste o vendiste en varias fechas."),
        },
        hide_index=True, width="stretch",
    )
    missing = [t for t in tickers if t not in px_all.columns and t != CASH_TICKER]
    if missing:
        st.caption(f"⚠️ Sin precios para **{', '.join(missing)}**: no aparecen en esta sección.")


def _render_history_error(start_dt, end_dt, tickers: list[str]) -> None:
    """Explica por qué no hay históricos y ofrece reintentar (antes: un mensaje genérico)."""
    reason = _HIST_STATUS.get("error", "")
    today = _today_mx()
    if start_dt.date() > end_dt.date():
        st.error(f"La fecha de inicio ({start_dt.date()}) es posterior a la final ({end_dt.date()}). "
                 "Corrige el período arriba.")
    elif start_dt.date() >= today:
        st.info(f"El período empieza el {start_dt.date()}: todavía no hay días de mercado que mostrar. "
                "Elige una fecha de inicio anterior o vuelve cuando cierre la primera sesión.")
    else:
        st.error("No se pudieron descargar los precios históricos de Yahoo Finance. "
                 "Suele ser un bloqueo temporal por exceso de peticiones; no afecta tus datos.")
        if reason:
            st.caption(f"Detalle técnico: {reason}")
        st.caption(f"Período pedido: {start_dt.date()} → {end_dt.date()} · {len(tickers)} tickers.")
    if st.button("↻ Reintentar descarga", key="perf_retry_hist", type="primary"):
        clear_history_cache()
        st.rerun()


def tab_performance() -> None:
    hdf = holdings_df()
    if hdf.empty:
        empty_state("Aún no hay rendimiento que medir", "Agrega tus compras en Portfolio para comparar tu portafolio contra el mercado.", "📈", "Portfolio → Nueva transacción")
        return

    bench   = st.session_state.get("benchmark", "SPY")
    rf_rate = st.session_state.get("rf_rate", 0.045)

    # Incluir TODOS los tickers que hayan aparecido en transacciones,
    # no solo los actuales. Si una acción fue vendida completamente,
    # sus precios históricos siguen siendo necesarios para calcular
    # el NAV de los períodos en que estuvo en el portafolio.
    _txns_for_tickers = adjusted_transactions_df()
    _all_txn_tickers = (
        _txns_for_tickers["Ticker"].unique().tolist()
        if not _txns_for_tickers.empty else []
    )
    tickers = list(dict.fromkeys(_all_txn_tickers + hdf["Ticker"].unique().tolist()))

    # ── Fecha de inicio: primera transacción o fallback a 1 año ──
    txns = adjusted_transactions_df()
    first_txn_date: date | None = None
    if not txns.empty:
        try:
            first_txn_date = pd.to_datetime(txns["Date"]).min().date()
        except Exception:
            first_txn_date = None

    end_dt   = _today_dt()
    default_start = first_txn_date if first_txn_date else (end_dt - timedelta(days=365)).date()

    # ── Restore saved custom date if available ───────────────
    _saved_custom = st.session_state.get("perf_custom_start")
    _use_custom   = st.session_state.get("perf_use_custom", False)
    if _saved_custom:
        try:
            _saved_custom = pd.to_datetime(_saved_custom).date()
        except Exception:
            _saved_custom = default_start

    # ── Controles: período, moneda y otros índices en una sola fila ──
    ctl_p, ctl_c, ctl_x = st.columns([1.7, 1, 1.1], vertical_alignment="bottom")
    with ctl_p:
        period_mode = st.radio(
            "Período:",
            ["Desde primera compra", "Personalizado"],
            index=1 if _use_custom else 0,
            horizontal=True, key="perf_period_mode",
            help="Aplica a Resumen, Riesgo y Calendario. Las tarjetas de arriba y «Contra el índice» miden siempre "
                 "desde tu primer depósito.",
        )
    with ctl_c:
        currency = st.radio(
            "Moneda:", ["USD", "MXN"], key="perf_ccy", horizontal=True,
            help="MXN = lo que ganaste medido en pesos: incluye la variación del tipo de cambio. "
                 "Aplica a las tarjetas de arriba y a los rendimientos.",
        )
    with ctl_x:
        with st.popover("Comparar con otros índices", width="stretch"):
            st.text_input("Benchmarks extra (coma):", placeholder="QQQ, IWM, SOXX", key="extra_bench_input",
                          help="Compara vs múltiples índices simultáneamente")

    if period_mode == "Personalizado":
        col_d1, col_d2, col_d3 = st.columns([1, 1, 1])
        with col_d1:
            custom_start = st.date_input(
                "Desde:", value=_saved_custom or default_start, key="perf_start")
        with col_d2:
            custom_end = st.date_input("Hasta:", value=_today_mx(), key="perf_end")
        with col_d3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("💾 Guardar fecha como predeterminada",
                         width="stretch", key="save_perf_date",
                         help="Guarda esta fecha de inicio para este portafolio"):
                st.session_state["perf_custom_start"] = str(custom_start)
                st.session_state["perf_use_custom"]   = True
                st.success(f"✅ Fecha guardada: {custom_start}")
        start_dt = datetime.combine(custom_start, datetime.min.time())
        end_dt   = datetime.combine(custom_end,   datetime.min.time())
    else:
        start_dt = datetime.combine(default_start, datetime.min.time())
        # Clear saved custom if user switches to "desde primera compra"
        if _use_custom:
            st.session_state["perf_use_custom"] = False

    # ── Tu dinero: cuánto pusiste y cuánto ganaste (UNA sola función: pmgr/pnl.py) ──────────────────────
    _live_now = fetch_live_prices(tuple(sorted(hdf["Ticker"].tolist())))
    _nav_now  = sum(float(r["Shares"]) * _live_now.get(r["Ticker"], {}).get("price", 0)
                    for _, r in hdf.iterrows())
    _missing_px = [r["Ticker"] for _, r in hdf.iterrows() if not _live_now.get(r["Ticker"], {}).get("price", 0)]
    pnl = portfolio_pnl(_nav_now, txns, _missing_px)
    blk = twin_block(txns, tickers, bench, first_txn_date, pnl)      # el gemelo en el índice (una sola vez)
    cmp = blk["cmp"] if blk else P.compare_twin(pnl, None)
    ccy_sel = currency

    st.caption(
        f"Período elegido: {start_dt.date()} → {end_dt.date()} ({(end_dt - start_dt).days} días); aplica a Resumen, "
        "Riesgo y Calendario."
        + (f" Las tarjetas de abajo y «Contra el índice» miden desde tu primer depósito ({pnl['first_date']}) y no "
           "cambian con el período." if pnl.get("first_date") else ""))
    headline(pnl=pnl, cmp=cmp, currency=ccy_sel, bench=bench)

    extra_benches = [t.strip().upper() for t in
                     st.session_state.get("extra_bench_input", "").split(",") if t.strip()]
    with loading("Descargando histórico…", "both"):
        all_bench_t = list(dict.fromkeys([bench] + extra_benches))
        prices_df = fetch_history(
            tickers + all_bench_t,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )

    if prices_df.empty:
        _render_history_error(start_dt, end_dt, tickers + all_bench_t)
        return
    if _HIST_STATUS.get("error") and _HIST_STATUS.get("stale"):
        st.warning("Yahoo Finance no respondió ahora; se muestran los últimos precios descargados "
                   "en esta sesión.")
    _no_px = [t for t in tickers if t not in prices_df.columns and t != CASH_TICKER]
    if _no_px:
        st.caption(f"⚠️ Sin precios históricos para **{', '.join(_no_px)}**: no se incluyen en la "
                   "curva ni en las métricas (revisa el ticker o si dejó de cotizar).")
    if bench not in prices_df.columns:
        st.caption(f"⚠️ Sin datos del benchmark **{bench}**: las comparaciones no estarán disponibles.")

    # ── Curva de equity del portafolio (basada en transacciones reales) ──
    # Usa el historial de compras/ventas para saber exactamente qué se
    # tenía en cada fecha — no los holdings actuales para todo el período.
    equity = build_portfolio_equity_from_transactions(txns, prices_df)

    if equity.empty:
        # Fallback: si no hay transacciones con fecha, usar holdings actuales
        equity = build_portfolio_equity(hdf, prices_df)

    if equity.empty:
        st.error("No hay datos suficientes para construir la curva de portafolio.")
        return

    # Normalizar a base 100 desde el primer día con datos
    base = equity.iloc[0]
    eq_norm = equity / base * 100

    bench_series = prices_df[bench].dropna() if bench in prices_df.columns else pd.Series(dtype=float)
    # Alinear benchmark al mismo punto de inicio que el portafolio
    if not bench_series.empty:
        bench_aligned = bench_series.reindex(equity.index).ffill().bfill()
        bench_norm = bench_aligned / bench_aligned.iloc[0] * 100
    else:
        bench_norm = pd.Series(dtype=float)

    # ── TWR: retorno limpio sin efecto de aportaciones ───────────
    # Usa Modified Dietz diario para eliminar los "saltos" por depósitos.
    # Todas las métricas (Sharpe, Max DD, retorno anual) usan esta serie.
    twr_series = build_twr_series(txns, prices_df)
    if twr_series.empty:
        twr_series = eq_norm   # fallback: NAV normalizado

    # Alinear TWR al índice del equity para que tengan la misma base temporal
    twr_aligned = twr_series.reindex(equity.index).ffill().bfill()

    # Retornos diarios limpios (sin efecto de depósitos)
    port_returns  = twr_aligned.pct_change().dropna()
    # Benchmark en las mismas fechas que el portafolio (antes usaba todo el rango
    # pedido, aunque tu primera compra fuera posterior)
    bench_returns = (bench_aligned.pct_change().dropna() if not bench_series.empty
                     else pd.Series(dtype=float))

    # ── Vista en pesos: (1 + r_USD)·(1 + r_tipo_de_cambio) − 1 ──
    fx_series = pd.Series(dtype=float)
    if currency == "MXN":
        _fx_df = fetch_history(["USDMXN=X"], start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
        if not _fx_df.empty:
            fx_series = _fx_df.iloc[:, 0].dropna()
        if fx_series.empty:
            st.warning("No se pudo descargar el tipo de cambio; se muestran los rendimientos en USD.")
            currency = "USD"
    if currency == "MXN":
        _fx_r = fx_series.pct_change()

        def _to_mxn(r: pd.Series) -> pd.Series:
            return (1 + r) * (1 + _fx_r.reindex(r.index).fillna(0)) - 1

        port_returns  = _to_mxn(port_returns)
        bench_returns = _to_mxn(bench_returns)
        twr_aligned   = pd.concat([pd.Series([100.0], index=twr_aligned.index[:1]),
                                   100 * (1 + port_returns).cumprod()])
        _fx_on_eq     = fx_series.reindex(equity.index).ffill().bfill()
        eq_norm       = (equity * _fx_on_eq) / float(equity.iloc[0] * _fx_on_eq.iloc[0]) * 100
        if not bench_norm.empty:
            bench_norm = bench_norm * _fx_on_eq / float(_fx_on_eq.iloc[0])
        st.caption(f"💱 Rendimientos en **pesos**: USD/MXN pasó de "
                   f"{float(_fx_on_eq.iloc[0]):.2f} a {float(_fx_on_eq.iloc[-1]):.2f} en el período.")

    port_metrics  = compute_performance_metrics(port_returns, rf_rate)
    bench_metrics = compute_performance_metrics(bench_returns, rf_rate) if not bench_returns.empty else {}


    # ── Cifras de rendimiento (TWR) del período elegido ──────────
    rel = compute_relative_metrics(port_returns, bench_returns, rf_rate)
    n_days_port  = port_metrics.get("N Días", 0)
    ann_est_port = port_metrics.get("Retorno Anual Est", False)
    port_period  = port_metrics.get("Retorno Período", 0)
    port_ann     = port_metrics.get("Retorno Anualizado", 0)
    bench_period = bench_metrics.get("Retorno Período", 0)
    bench_ann    = bench_metrics.get("Retorno Anualizado", 0)

    t_res, t_idx, t_risk, t_stk, t_cal = st.tabs(["Resumen", "Contra el índice", "Riesgo", "Por acción", "Calendario"])

    # ── Resumen: retorno del período (TWR) y gráfica contra el benchmark ──
    with t_res:
        r1, r2, r3 = st.columns(3)
        with r1:
            kpi_card("Tu portafolio · período", f"{port_period:.1%}",
                     f"anualizado{'*' if ann_est_port else ''} {port_ann:.1%}",
                     accent=C_GREEN if port_period >= 0 else C_RED)
        with r2:
            if bench_returns.empty:
                kpi_card(f"{bench} · período", "—", "sin datos del benchmark")
            else:
                kpi_card(f"{bench} · período", f"{bench_period:.1%}", f"anualizado {bench_ann:.1%}",
                         accent=C_GREEN if bench_period >= 0 else C_RED)
        with r3:
            if bench_returns.empty:
                kpi_card("Diferencia", "—", "")
            else:
                kpi_card("Diferencia", f"{(port_period - bench_period) * 100:+.1f} pts",
                         "TWR: sin el efecto de tus aportaciones",
                         accent=C_GREEN if port_period >= bench_period else C_RED)
        st.caption("TWR = rendimiento sin el efecto de tus aportaciones; el P&L de arriba sí las incluye, por eso no "
                   "coinciden." + (f" * Proyección con {n_days_port} días (menos de 1 año): usa el retorno del período."
                                   if ann_est_port else ""))
        # ── Gráfico de performance ────────────────────────────────
        section("RENDIMIENTO ACUMULADO (BASE 100)")
        with st.expander("¿Cómo se lee la gráfica?"):
            st.markdown(
                "📐 **TWR (Time-Weighted Return):** la curva azul muestra rendimiento "
                "puro — las aportaciones de capital **no** inflan la línea. "
                "Activa 'NAV Real' en la leyenda para ver el valor bruto del portafolio.")
        fig_perf = go.Figure()
        # Curva principal: TWR (suave, sin saltos por aportaciones)
        fig_perf.add_trace(go.Scatter(
            x=twr_aligned.index, y=twr_aligned.values,
            name="Tu Portafolio (TWR)",
            line=dict(color=C_BLUE, width=2.5),
            hovertemplate="%{y:.1f}<extra>Portafolio TWR</extra>",
        ))
        # Curva secundaria: NAV real (visible solo si el usuario la activa)
        fig_perf.add_trace(go.Scatter(
            x=eq_norm.index, y=eq_norm.values,
            name="NAV Real (con aportaciones)",
            line=dict(color=C_BLUE, width=1.2, dash="dot"),
            opacity=0.45,
            visible="legendonly",   # oculta por defecto, activar desde la leyenda
            hovertemplate="%{y:.1f}<extra>NAV Real</extra>",
        ))
        if not bench_norm.empty:
            fig_perf.add_trace(go.Scatter(
                x=bench_norm.index, y=bench_norm.values,
                name=bench,
                line=dict(color=C_MUTED, width=1.5, dash="dash"),
                hovertemplate="%{y:.1f}<extra>" + bench + "</extra>",
            ))
        # Extra benchmarks
        _extra_colors = [C_GOLD,C_PURPLE,C_ORANGE,C_CYAN,C_PINK]
        for _ei, _eb in enumerate(extra_benches):
            if _eb in prices_df.columns:
                _eb_s = prices_df[_eb].dropna()
                if not _eb_s.empty:
                    _eb_aligned = _eb_s.reindex(equity.index).ffill().bfill()
                    _eb_norm    = _eb_aligned / _eb_aligned.iloc[0] * 100
                    if currency == "MXN":
                        _eb_norm = _eb_norm * _fx_on_eq / float(_fx_on_eq.iloc[0])
                    fig_perf.add_trace(go.Scatter(
                        x=_eb_norm.index, y=_eb_norm.values, name=_eb,
                        line=dict(color=_extra_colors[_ei % len(_extra_colors)],
                                  width=1.5, dash="dashdot"),
                        hovertemplate="%{y:.1f}<extra>" + _eb + "</extra>",
                    ))
        perf_layout = {**PLOTLY_LAYOUT}
        perf_layout["xaxis"] = {
            **PLOTLY_LAYOUT["xaxis"],
            "rangeselector": dict(
                bgcolor=C_CARD,
                font_color=C_TEXT2,
                buttons=[
                    dict(count=1, label="1M", step="month", stepmode="backward"),
                    dict(count=6, label="6M", step="month", stepmode="backward"),
                    dict(count=1, label="YTD", step="year", stepmode="todate"),
                    dict(count=1, label="1A", step="year", stepmode="backward"),
                    dict(step="all", label="MAX"),
                ],
            ),
        }
        fig_perf.update_layout(**perf_layout, yaxis_title="Valor (Base 100)", height=420)
        show_chart(fig_perf, width="stretch", config=PLOTLY_CONFIG)

        # ── Rendimiento por periodo ──
        _pr_port  = _period_returns(twr_aligned)
        _pr_bench = _period_returns(bench_norm) if not bench_norm.empty else {}
        _pr_port.pop("Desde el inicio", None)        # ese es el «retorno del período» de las tarjetas de arriba
        _pr_bench.pop("Desde el inicio", None)
        if _pr_port:
            section("RENDIMIENTO POR PERIODO")
            _clr = lambda v: C_GREEN if v >= 0 else C_RED
            _rows_pr = []
            for _name, _pv in _pr_port.items():
                _bv = _pr_bench.get(_name)
                _rows_pr.append([_name, (f"{_pv:+.1%}", _clr(_pv)),
                                 (f"{_bv:+.1%}", _clr(_bv)) if _bv is not None else "—",
                                 ((f"{(_pv - _bv) * 100:+.1f} pts", _clr(_pv - _bv)) if _bv is not None else "—")])
            data_table(["Periodo", "Tu portafolio", bench, "Diferencia"], _rows_pr)
            st.caption("Rendimiento TWR (sin efecto de aportaciones). Solo aparecen los periodos que tu historial cubre completos.")

    # ── Contra el índice: aportado neto, mi portafolio y el gemelo ──
    with t_idx:
        render_vs_index(blk, pnl, txns, bench, ccy_sel)

    # ── Riesgo ──
    with t_risk:
        # ── Riesgo frente al benchmark: beta, alfa, correlación, capturas ──
        if rel:
            section(f"RIESGO Y RENDIMIENTO FRENTE A {bench}")

            def _fmt(v, f):
                return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)

            _beta, _alpha = rel["Beta"], rel["Alpha anual"]
            _cu, _cd = rel["Captura alcista"], rel["Captura bajista"]
            r1, r2, r3, r4, r5, r6 = st.columns(6)
            with r1: kpi_card("Beta", _fmt(_beta, ".2f"),
                              "más volátil que el índice" if _beta > 1.05 else
                              "menos volátil que el índice" if _beta < 0.95 else "similar al índice",
                              accent=C_PURPLE)
            with r2: kpi_card("Alfa anual", _fmt(_alpha, "+.1%"), "por encima de lo que explica su beta",
                              accent=C_GREEN if _alpha >= 0 else C_RED)
            with r3: kpi_card("Correlación", _fmt(rel["Correlación"], ".2f"),
                              f"R² {_fmt(rel['R²'], '.0%')} del movimiento")
            with r4: kpi_card("Tracking error", _fmt(rel["Tracking error"], ".1%"),
                              f"Info ratio {_fmt(rel['Information ratio'], '.2f')}")
            with r5: kpi_card("Captura alcista", _fmt(_cu, ".0%"), "de las subidas del índice",
                              accent=C_GREEN if not np.isnan(_cu) and _cu >= 1 else "")
            with r6: kpi_card("Captura bajista", _fmt(_cd, ".0%"), "de las caídas del índice",
                              accent=C_GREEN if not np.isnan(_cd) and _cd < 1 else C_RED)
            with st.expander("¿Cómo leerlo?"):
                st.markdown(
                    f"**Beta {_fmt(_beta, '.2f')}:** si {bench} se mueve 1%, tu portafolio se ha movido en "
                    f"promedio {_fmt(_beta, '.2f')}%. **Alfa:** rendimiento extra que no viene de simplemente "
                    f"seguir al índice. **Capturas:** lo ideal es más de 100% en las subidas y menos de 100% "
                    f"en las caídas. Calculado con {rel['N']} días.")

        # ── Drawdown ──────────────────────────────────────────────
        section("UNDERWATER — CAÍDAS DESDE MÁXIMOS")
        dd   = drawdown_series(port_returns) * 100

        bench_dd_series = pd.Series(dtype=float)
        if not bench_returns.empty:
            bench_dd_series = drawdown_series(bench_returns) * 100

        max_dd_val  = float(dd.min())
        max_dd_date = dd.idxmin()
        curr_dd_val = float(dd.iloc[-1]) if len(dd) else 0.0

        fig_dd = go.Figure()
        # Severity zones
        fig_dd.add_hrect(y0=-10, y1=0,   fillcolor=f"rgba({RGB_RED},0.04)", line_width=0)
        fig_dd.add_hrect(y0=-20, y1=-10, fillcolor=f"rgba({RGB_RED},0.08)", line_width=0)
        fig_dd.add_hrect(y0=-100,y1=-20, fillcolor=f"rgba({RGB_RED},0.13)", line_width=0)
        # Severity labels
        for lvl, lbl in [(-5,"Leve"),(-15,"Moderado"),(-30,"Severo")]:
            fig_dd.add_annotation(x=dd.index[min(5,len(dd)-1)], y=lvl,
                text=lbl, showarrow=False,
                font=dict(size=9, color=f"rgba({RGB_RED},0.4)", family=FONT_MONO_NAME),
                xanchor="left")
        # Benchmark line
        if not bench_dd_series.empty:
            fig_dd.add_trace(go.Scatter(
                x=bench_dd_series.index, y=bench_dd_series.values,
                name=bench, line=dict(color=C_MUTED, width=1.2, dash="dot"),
                hovertemplate="%{y:.1f}%<extra>" + bench + "</extra>",
            ))
        # Portfolio fill
        fig_dd.add_trace(go.Scatter(
            x=dd.index, y=dd.values,
            fill="tozeroy", name="Portafolio",
            line=dict(color=C_RED, width=2),
            fillcolor=f"rgba({RGB_RED},0.18)",
            hovertemplate="%{y:.2f}%<extra>Drawdown</extra>",
        ))
        # Max DD marker
        if max_dd_date is not None:
            fig_dd.add_annotation(
                x=max_dd_date, y=max_dd_val,
                text=f"Máx DD<br>{max_dd_val:.1f}%",
                showarrow=True, arrowhead=2, arrowcolor=C_RED, arrowsize=0.8,
                font=dict(size=10, color=C_RED, family=FONT_MONO_NAME),
                bgcolor=f"rgba({RGB_BG},0.85)", bordercolor=C_RED,
                borderwidth=1, borderpad=4, ax=30, ay=-30,
            )
        # Rango del eje Y: 50% de margen bajo el max DD real (mínimo -15% para que no se vea flat)
        _dd_floor  = min(max_dd_val * 1.5, -15.0)
        # Si también el benchmark tiene drawdowns más profundos, incluirlos
        if not bench_dd_series.empty:
            _dd_floor = min(_dd_floor, float(bench_dd_series.min()) * 1.3)
        _dd_floor  = min(_dd_floor, -5.0)   # nunca menos de -5% de margen visual

        fig_dd.update_layout(**PLOTLY_LAYOUT, height=320)
        fig_dd.update_yaxes(title_text="Caída desde máximo (%)",
                            range=[_dd_floor, 0.5],
                            ticksuffix="%",
                            showgrid=True, gridcolor=f"rgba({RGB_TEXT},0.05)")
        fig_dd.update_xaxes(showgrid=False)
        show_chart(fig_dd, width="stretch", config=PLOTLY_CONFIG)

        # Stats row
        _in_dd = curr_dd_val < -0.5
        _dd_clr = C_RED if _in_dd else C_GREEN
        st.markdown(
            f"<div style='display:flex;gap:32px;font-family:{FONT_MONO};"
            f"font-size:0.82rem;color:{C_MUTED};margin-top:-8px;margin-bottom:16px;'>"
            f"<span>DD actual: <b style='color:{_dd_clr};'>{curr_dd_val:.2f}%</b></span>"
            f"<span>{'⚠️ En drawdown' if _in_dd else '✓ En máximos'}</span>"
            f"</div>", unsafe_allow_html=True)
        # ── Beta y correlación móviles ────────────────────────────
        _both = pd.concat([port_returns.rename("p"), bench_returns.rename("b")],
                          axis=1, join="inner").dropna()
        _win = 60 if len(_both) >= 90 else (30 if len(_both) >= 50 else 0)
        if _win:
            section(f"BETA Y CORRELACIÓN MÓVILES ({_win} DÍAS)")
            _roll_beta = (_both["p"].rolling(_win).cov(_both["b"]) / _both["b"].rolling(_win).var()).dropna()
            _roll_corr = _both["p"].rolling(_win).corr(_both["b"]).dropna()
            fig_rb = go.Figure()
            fig_rb.add_trace(go.Scatter(x=_roll_beta.index, y=_roll_beta.values, name="Beta",
                                        line=dict(color=C_PURPLE, width=2),
                                        hovertemplate="Beta %{y:.2f}<extra></extra>"))
            fig_rb.add_trace(go.Scatter(x=_roll_corr.index, y=_roll_corr.values, name="Correlación",
                                        line=dict(color=C_CYAN, width=1.5, dash="dot"),
                                        hovertemplate="Correlación %{y:.2f}<extra></extra>"))
            fig_rb.add_hline(y=1, line_width=1, line_dash="dot", line_color=f"rgba({RGB_TEXT},0.25)")
            fig_rb.update_layout(**PLOTLY_LAYOUT, height=300)
            fig_rb.update_layout(legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0,
                                             bgcolor=f"rgba({RGB_BLACK},0)"))
            show_chart(fig_rb, width="stretch", config=PLOTLY_CONFIG)
            st.caption(f"Cómo ha cambiado tu exposición a {bench}. Beta arriba de 1 (línea punteada): "
                       "en ese tramo el portafolio amplificaba los movimientos del índice.")
        # ── Posiciones: beta, riesgo y aporte ─────────────────────
        section("POSICIONES — BETA, RIESGO Y APORTE")
        _realized = compute_realized_pnl(txns)["by_ticker"]
        _bench_r_full = prices_df[bench].pct_change() if bench in prices_df.columns else None
        _pos_rows, _w_beta, _w_cov = [], 0.0, 0.0
        for _, _r in hdf.iterrows():
            _t   = str(_r["Ticker"])
            _px  = float(_live_now.get(_t, {}).get("price", 0) or 0)
            _val = float(_r["Shares"]) * _px
            _w   = _val / _nav_now if _nav_now > 0 else 0.0
            _row = {"Ticker": _t, "Peso": _w * 100, "Beta": None, "Volatilidad": None,
                    "Rend. precio": None, "Tendencia": None}
            if _t in prices_df.columns:
                _s = prices_df[_t].dropna()
                _rt = _s.pct_change().dropna()
                if len(_rt) >= 20:
                    _row["Volatilidad"] = float(_rt.std() * np.sqrt(TRADING_DAYS)) * 100
                    if _bench_r_full is not None:
                        _j = pd.concat([_rt.rename("a"), _bench_r_full.rename("b")], axis=1,
                                       join="inner").dropna()
                        if len(_j) >= 20 and _j["b"].var() > 0:
                            _row["Beta"] = float(_j["a"].cov(_j["b"]) / _j["b"].var())
                            _w_beta += _w * _row["Beta"]; _w_cov += _w
                if len(_s) >= 2:
                    _row["Rend. precio"] = float(_s.iloc[-1] / _s.iloc[0] - 1) * 100
                    _tail = _s.tail(90)               # mini-gráfica: últimos ≤90 días, base 100
                    _step = max(1, len(_tail) // 45)
                    _row["Tendencia"] = [round(float(v), 2) for v in (_tail / _tail.iloc[0] * 100).iloc[::_step]]
            _unreal = _val - float(_r["Shares"]) * float(_r["AvgCost"])
            _real   = _realized.get(_t, {}).get("realized_pnl", 0.0) + _realized.get(_t, {}).get("dividends", 0.0)
            _row["Ganancia $"] = _unreal + _real
            _pos_rows.append(_row)
        if _pos_rows:
            _pos_df = pd.DataFrame(_pos_rows).sort_values("Peso", ascending=False)
            _tot_gain = _pos_df["Ganancia $"].sum()
            _pos_df["Aporte"] = (_pos_df["Ganancia $"] / abs(_tot_gain) * 100) if abs(_tot_gain) > 0.01 else 0.0
            st.dataframe(
                style_money(_pos_df[["Ticker", "Peso", "Tendencia", "Beta", "Volatilidad", "Rend. precio", "Ganancia $", "Aporte"]],
                            signed=("Ganancia $",)),
                column_config={
                    "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                    "Peso": st.column_config.ProgressColumn("Peso", format="%.1f%%", min_value=0,
                                                            max_value=float(max(_pos_df["Peso"].max(), 1))),
                    "Tendencia": st.column_config.LineChartColumn(
                        "Tendencia", width="small",
                        help="Precio de los últimos ≤90 días del período mostrado (base 100)"),
                    "Beta": st.column_config.NumberColumn(f"Beta vs {bench}", format="%.2f"),
                    "Volatilidad": st.column_config.NumberColumn("Volatilidad anual", format="%.0f%%"),
                    "Rend. precio": st.column_config.NumberColumn(
                        "Rend. del precio", format="%+.1f%%",
                        help="Cambio del precio del activo en el período mostrado (no tu rendimiento)"),
                    "Ganancia $": st.column_config.NumberColumn(
                        "Tu ganancia",
                        help="No realizada + realizada + dividendos de esa posición"),
                    "Aporte": st.column_config.NumberColumn(
                        "Aporte a la ganancia", format="%+.0f%%",
                        help="Qué parte de la ganancia total de las posiciones actuales viene de cada una"),
                },
                hide_index=True, width="stretch",
            )
            if _w_cov > 0:
                st.caption(f"Beta ponderada de tus posiciones actuales: **{_w_beta / _w_cov:.2f}**. "
                           "Puede diferir de la beta histórica de arriba, que refleja lo que tuviste "
                           "en cada momento. Beta y volatilidad se calculan con los precios del período.")
        # ── Tabla completa de métricas ────────────────────────────
        section("MÉTRICAS COMPLETAS")
        _ann_note = ""
        all_metric_labels = [
            ("Volatilidad Anual",            ".1%"),
            ("Sharpe Ratio",                 ".2f"),
            ("Sortino Ratio",                ".2f"),
            ("Calmar Ratio",                 ".2f"),
            ("Max Drawdown",                 ".1%"),
            ("Win Rate",                     ".1%"),
            ("VaR 95%",                      ".2%"),
            ("CVaR 95%",                     ".2%"),
        ]
        _label_key = {}
        rows = []
        for label, fmt in all_metric_labels:
            key = _label_key.get(label, label)
            pv   = port_metrics.get(key, 0)
            bv   = bench_metrics.get(key, 0)
            diff = pv - bv
            rows.append({
                "Métrica":    label,
                "Portafolio": f"{pv:{fmt}}",
                bench:        f"{bv:{fmt}}",
                "Diferencia": f"{diff:+{fmt}}",
            })
        _xp, _xb = _extreme_stats(port_returns), _extreme_stats(bench_returns)
        for label, fmt in [("Mejor día", ".2%"), ("Peor día", ".2%"), ("Mejor mes", ".1%"),
                           ("Peor mes", ".1%"), ("Meses positivos", ".0%")]:
            pv, bv = _xp.get(label, float("nan")), _xb.get(label, float("nan"))
            rows.append({
                "Métrica":    label,
                "Portafolio": "—" if pd.isna(pv) else f"{pv:{fmt}}",
                bench:        "—" if pd.isna(bv) else f"{bv:{fmt}}",
                "Diferencia": "—" if pd.isna(pv) or pd.isna(bv) else f"{pv - bv:+{fmt}}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ── Por acción ──
    with t_stk:
        s_ret, s_att, s_sell, s_buy = st.tabs(["Rendimiento", "Atribución", "Mis ventas", "Mis compras"])
        with s_ret:
            _render_position_returns(txns, tickers, bench, first_txn_date)
        with s_att:
            render_attribution(txns, tickers, bench, first_txn_date)
        with s_sell:
            render_sells(blk, bench)
        with s_buy:
            render_buys(blk, bench)
        render_trades_missing(blk)

    # ── Calendario ──
    with t_cal:
        # ── Retornos mensuales (heatmap) ──────────────────────────
        section("HEATMAP DE RETORNOS MENSUALES")
        monthly = (port_returns + 1).resample("ME").prod() - 1
        monthly_df = pd.DataFrame({
            "Year":  monthly.index.year,
            "Month": monthly.index.month,
            "Ret":   monthly.values,
        })
        if not monthly_df.empty:
            pivot = monthly_df.pivot(index="Year", columns="Month", values="Ret")
            month_names = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
            pivot.columns = [month_names[m-1] for m in pivot.columns]

            fig_heat = px.imshow(
                pivot,
                text_auto=".1%",
                color_continuous_scale="RdYlGn",
                zmin=-0.1, zmax=0.1,
                aspect="auto",
            )
            fig_heat.update_layout(
                **PLOTLY_LAYOUT,
                height=max(200, len(pivot) * 45 + 80),
                coloraxis_showscale=False,
            )
            show_chart(fig_heat, width="stretch", config=PLOTLY_CONFIG)
