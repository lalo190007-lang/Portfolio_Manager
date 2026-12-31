"""Página: dashboard"""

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
    max_drawdown,
)
from pmgr.alerts import (
    check_alerts,
    render_alerts_banner,
)
from pmgr.components import (
    _render_split_notice,
)
from pmgr.config import (
    _today_dt,
    is_mxn_ticker,
)
from pmgr.data import (
    fetch_events_data,
    fetch_history,
    fetch_live_prices,
    fetch_pulse_data,
    get_usd_mxn,
)
from pmgr.engine import (
    TXN_LABELS,
    _CASH_TYPES,
    _sort_txns,
    _txn_amount,
    adjusted_transactions_df,
    build_portfolio_equity_from_transactions,
    build_twr_series,
    compute_realized_pnl,
    holdings_df,
    portfolio_pnl,
    transactions_df,
)
from pmgr.pnl import mask_amounts
from pmgr.privacy import is_private
from pmgr.mktcal import (
    price_day_label,
)
from pmgr.pages.dash_widgets import (
    WINDOWS,
    calendar_html,
    monthly_returns,
    donut_html,
    hero_html,
    pnl_list_html,
    rebase_window,
)
from pmgr.notices import add_notice
from pmgr.theme import (
    C_BG,
    C_BLUE,
    C_CARD,
    C_CARD2,
    C_CYAN,
    C_CYAN_LT,
    C_DIM,
    C_GOLD,
    C_GOLD_LT,
    C_GREEN,
    C_GREEN_LT,
    C_GREEN_MD,
    C_LINE,
    C_MUTED,
    C_ORANGE,
    C_PANEL,
    C_PINK,
    C_PURPLE,
    C_PURPLE_LT,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    RGB_BLACK,
    RGB_BLUE,
    RGB_CARD2,
    RGB_GREEN,
    RGB_MUTED,
    RGB_RED,
    RGB_TEXT,
    _pl,
    section,
    show_chart,
    empty_state,
    loading,
    RGB_GOLD,
    md_safe,
)


def tab_dashboard() -> None:
    hdf = holdings_df()
    if hdf.empty:
        empty_state("Tu dashboard está vacío", "Agrega tu primera compra en Portfolio y aquí verás tu valor, tus ganancias y el pulso del mercado.", "📡", "Portfolio → Nueva transacción")
        return

    tickers = hdf["Ticker"].unique().tolist()
    bench   = st.session_state.get("benchmark", "SPY")

    # ── Cargar todos los datos en UN solo bloque ─────────────
    # fetch_pulse_data y fetch_live_prices están cacheados;
    # usar siempre tuple(sorted(...)) para que el caché se comparta
    # entre la sección de alertas y la de Market Pulse.
    _tickers_key = tuple(sorted(tickers))
    with loading("Cargando datos de mercado…", "both"):
        prices   = fetch_live_prices(tuple(sorted(tickers + [bench])))
        fx       = get_usd_mxn()
        try:
            pulse_shared = fetch_pulse_data(_tickers_key)
        except Exception:
            pulse_shared = {}
    triggered = check_alerts(hdf, prices, pulse_shared)
    render_alerts_banner(triggered)
    _render_split_notice()

    # ── Calcular posiciones ────────────────────────────────────
    rows = []
    nav = cost_total = 0.0
    for _, row in hdf.iterrows():
        t        = str(row["Ticker"])
        shares   = float(row["Shares"])
        avg_cost = float(row["AvgCost"])
        info     = prices.get(t, {})
        price    = info.get("price",      0.0)
        prev     = info.get("prev_close", 0.0)
        imp      = shares * avg_cost
        val      = shares * price
        nav        += val
        cost_total += imp
        rows.append({
            "Emisora": t, "Títulos": shares,
            "Cto. Prom.": avg_cost, "Invertido": imp,
            "Precio": price, "Valor": val,
            "P&L $": val - imp,
            "P&L %": (val - imp) / imp if imp > 0 else 0.0,
            "Var. Día %": (price - prev) / prev if prev > 0 else 0.0,
            "Var. Día $": (price - prev) * shares if (prev > 0 and price > 0) else 0.0,
        })

    df_live = pd.DataFrame(rows)
    if df_live.empty:
        st.warning("Sin datos de precios disponibles.")
        return

    df_live["Peso"]   = df_live["Valor"] / nav if nav > 0 else 0.0
    df_live = df_live.sort_values("Valor", ascending=False).reset_index(drop=True)
    tw = st.session_state.get("target_weights", {})
    df_live["Target"] = df_live["Emisora"].map(lambda t: tw.get(t, 0.0))
    df_live["Drift"]  = df_live["Peso"] - df_live["Target"]

    # ── P&L realizado (posiciones cerradas o ventas parciales) ──
    _pnl_data     = compute_realized_pnl(adjusted_transactions_df())
    _realized_map = _pnl_data["by_ticker"]
    total_realized_pnl = _pnl_data["total_realized"]

    bench_i      = prices.get(bench, {})
    bench_today  = (bench_i.get("price",0) - bench_i.get("prev_close",0)) / bench_i.get("prev_close",1) if bench_i.get("prev_close",0) > 0 else 0.0
    daily_usd    = df_live["Var. Día $"].sum()
    daily_pct    = daily_usd / (nav - daily_usd) if (nav - daily_usd) > 0 else 0.0
    unrealized_pnl = nav - cost_total
    # P&L total medido sobre APORTACIONES NETAS (depósitos − retiros), con la misma función que la barra de
    # arriba: el dinero que se recicla en un rebalanceo ya no cuenta varias veces. Valor = posiciones + efectivo.
    _missing_px = [str(r["Emisora"]) for _, r in df_live.iterrows() if not r["Precio"] or r["Precio"] <= 0]
    _pnl = portfolio_pnl(nav, adjusted_transactions_df(), _missing_px)
    total_pnl = _pnl["pnl_usd"]
    total_ret = _pnl["pct_usd"]
    _mask = mask_amounts if is_private() else (lambda t: t)       # en modo privado los avisos no llevan montos
    alpha_today  = daily_pct - bench_today

    # ── Métricas de riesgo (cached) ─────────────────────────
    @st.cache_data(ttl=900, show_spinner=False)
    def _risk(tickers_t, weights_t, bench_t, rf_t):
        """Riesgo del portafolio ACTUAL si se hubiera tenido el último año."""
        end = _today_dt(); start = end - timedelta(days=365)
        h = fetch_history(list(tickers_t) + [bench_t],
                          start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if h.empty: return {}
        tl = [t for t in tickers_t if t in h.columns]
        if not tl: return {}
        wd = dict(zip(tickers_t, weights_t))
        rets = h[tl].pct_change().iloc[1:]
        # Activos sin historia ese día (IPO reciente) no cuentan: se re-reparte su peso
        wmat = pd.DataFrame(np.tile([wd.get(t, 0) for t in tl], (len(rets), 1)),
                            index=rets.index, columns=tl).where(rets.notna(), 0.0)
        wsum = wmat.sum(axis=1)
        pr_s = ((rets.fillna(0) * wmat).sum(axis=1) / wsum.replace(0, np.nan)).dropna()
        if len(pr_s) < 5: return {}
        pr = pr_s.values
        ar = float((1+pr).prod()**(252/max(len(pr),1)) - 1)
        av = float(pr.std() * np.sqrt(252))
        # Sharpe estándar (igual que en Performance): exceso de retorno medio / volatilidad
        sh = (float(pr.mean()) * 252 - rf_t) / av if av > 0 else 0
        v95  = float(np.percentile(pr, 5))
        cv95 = float(pr[pr<=v95].mean()) if len(pr[pr<=v95]) > 0 else v95
        mdd  = max_drawdown(pd.Series(pr))
        beta = None
        if bench_t in h.columns:
            both = pd.concat([pr_s.rename("p"), h[bench_t].pct_change().rename("b")],
                             axis=1, join="inner").dropna()
            if len(both) > 30:
                bv = both["b"].var()
                beta = round(float(both["p"].cov(both["b"]) / bv), 2) if bv > 0 else None
        return {"ar":ar,"av":av,"sh":sh,"v95":v95,"cv95":cv95,"mdd":mdd,"beta":beta}

    risk = _risk(tuple(df_live["Emisora"]), tuple(df_live["Peso"]), bench,
                 float(st.session_state.get("rf_rate", 0.04)))

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 1: PORTADA — se reserva el lugar aquí y se dibuja más abajo, cuando ya existe la
    # curva de los últimos 90 días (la mini-gráfica de la portada)
    # ═══════════════════════════════════════════════════════════
    _cash = _pnl["cash"] if _pnl["contribs"] else None
    hero_ph = st.empty()

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 2: GRÁFICA RENDIMIENTO + DONUT
    # Usa transacciones reales para construir el historial correcto
    # ═══════════════════════════════════════════════════════════
    _dash_txns = adjusted_transactions_df()
    _end_dash  = _today_dt()

    # Ventana: desde primera transacción o 120 días, lo que sea más largo
    _first_txn_dash = None
    if not _dash_txns.empty:
        try:
            _first_txn_dash = pd.to_datetime(_dash_txns["Date"]).min()
        except Exception:
            _first_txn_dash = None
    _start_dash = _first_txn_dash if _first_txn_dash else (_end_dash - timedelta(days=120))
    # No más de 18 meses para que el dashboard siga siendo rápido
    if (_end_dash - _start_dash).days > 540:
        _start_dash = _end_dash - timedelta(days=540)

    # Todos los tickers que hayan aparecido en transacciones (incluidos los vendidos)
    # son necesarios para calcular el NAV histórico correcto.
    _all_txn_t = (
        _dash_txns["Ticker"].unique().tolist()
        if not _dash_txns.empty else []
    )
    _all_dash_t = list(dict.fromkeys(_all_txn_t + tickers + [bench]))
    _h_dash = fetch_history(
        _all_dash_t,
        _start_dash.strftime("%Y-%m-%d"),
        _end_dash.strftime("%Y-%m-%d"),
    )

    port_c, bench_c = None, None
    if not _h_dash.empty:
        # TWR — mismo cálculo que tab Performance, sin efecto de aportaciones
        _twr_dash = build_twr_series(_dash_txns, _h_dash)
        if not _twr_dash.empty:
            port_c = _twr_dash
        else:
            # Fallback si no hay transacciones con fecha válida
            _eq_dash = build_portfolio_equity_from_transactions(_dash_txns, _h_dash)
            if _eq_dash.empty:
                _tl = [t for t in tickers if t in _h_dash.columns]
                _wd = dict(zip(df_live["Emisora"], df_live["Peso"]))
                _w  = np.array([_wd.get(t, 0) for t in _tl])
                _w /= max(_w.sum(), 1e-9)
                _pr = _h_dash[_tl].pct_change().dropna(how="all").fillna(0)
                _eq_dash = pd.Series((_pr.values @ _w + 1).cumprod() * 100,
                                     index=_pr.index)
            if not _eq_dash.empty:
                port_c = _eq_dash / _eq_dash.iloc[0] * 100

        if bench in _h_dash.columns and port_c is not None:
            _bs = _h_dash[bench].reindex(port_c.index).ffill().bfill()
            if not _bs.empty and _bs.iloc[0] > 0:
                bench_c = _bs / _bs.iloc[0] * 100

    # ── Retornos mensuales ────────────────────────────────────
    _monthly_hero = monthly_returns(port_c)          # {year: {month: ret}}
    _monthly_bench = monthly_returns(bench_c)        # mismas fechas que el portafolio

    _mv = None
    if (df_live["Var. Día %"].abs() > 0).any():
        _b, _w = df_live.loc[df_live["Var. Día %"].idxmax()], df_live.loc[df_live["Var. Día %"].idxmin()]
        _mv = ((str(_b["Emisora"]), float(_b["Var. Día %"])), (str(_w["Emisora"]), float(_w["Var. Día %"])))
    _ctb = sorted(((str(r["Emisora"]), float(r["Var. Día $"])) for _, r in df_live.iterrows()), key=lambda x: -abs(x[1]))
    _ctb = [x for x in _ctb if abs(x[1]) >= 0.005][:4]
    hero_ph.markdown(hero_html(
        nav=nav, fx=fx, cost_total=cost_total, cash=_cash, day_label=price_day_label(), daily_usd=daily_usd,
        daily_pct=daily_pct, total_pnl=total_pnl, total_ret=total_ret, bench=bench, alpha_today=alpha_today,
        bench_today=bench_today, risk=risk, n_pos=len(df_live), movers=_mv,
        spark_values=(list(port_c.tail(90).values) if port_c is not None and len(port_c) >= 3 else None),
        contrib=_ctb,
        pnl_parts=(float(unrealized_pnl), float(total_realized_pnl), float(_pnl_data.get("total_dividends", 0.0)))
                  + ((float(_pnl["adj_effect"]),) if abs(_pnl["adj_effect"]) >= 0.005 else ()),
        pnl_est=_pnl["estimated"], pnl_reason=_pnl["reason"], cash_est=_pnl["estimated"]),
        unsafe_allow_html=True)
    if total_pnl is None:
        st.warning("**P&L total sin medir:** " + (_mask(_pnl["reason"]) or "sin aportaciones registradas") +
                   " Depósitos y retiros se capturan en Portfolio → Registrar transacción.")
    elif _pnl["flags"]:
        # fallas de datos (nivel «warn»): siguen visibles; el aviso de depósitos estimados (informativo) va en «N avisos»
        _fl = [t for lvl, t in _pnl["flags"] if lvl == "warn"]
        if _fl:
            st.caption("⚠️ " + _mask(" · ".join(_fl)))
        _fl_est = [t for lvl, t in _pnl["flags"] if lvl != "warn" and _pnl["estimated"] and "ESTIMADOS" in t]
        if _fl_est:
            add_notice("est_deposits", "⚠️ " + md_safe(_mask(" · ".join(_fl_est))))
    if _monthly_hero:
        st.markdown(calendar_html(_monthly_hero, _monthly_bench, bench), unsafe_allow_html=True)

    CHART_COLORS = [C_BLUE, C_GREEN, C_GOLD, C_PURPLE, C_ORANGE, C_PINK, C_CYAN, C_GREEN_MD,
                    C_GOLD_LT, C_PURPLE_LT, C_RED, C_CYAN_LT]
    # La curva y la dona comparten altura (crece con el número de posiciones) para que no queden huecos
    H1 = int(max(390, min(600, 100 + 31 * len(df_live))))

    # ── Barra de herramientas de la curva: rango de tiempo + resumen contra el benchmark ──
    pw = bw = ws = None
    if port_c is not None and len(port_c) > 1:
        t_rng, t_stats = st.columns([1.25, 2.4], vertical_alignment="center")
        with t_rng:
            _rng = st.radio("Rango de tiempo", WINDOWS, key="dash_range", horizontal=True,
                            label_visibility="collapsed")
        pw, bw, ws = rebase_window(port_c, bench_c, _rng)
        _sc = C_GREEN if ws["port_ret"] >= 0 else C_RED
        _stats = (f'<span class="pm-ws"><span style="color:{C_GOLD};">●</span> Portafolio'
                  f'<b style="--c:{_sc};">{ws["port_ret"]:+.1%}</b></span>')
        if ws["bench_ret"] is not None:
            _stats += (f'<span class="pm-ws"><span style="color:{C_MUTED};">┄</span> {bench}'
                       f'<b style="--c:{C_TEXT2};">{ws["bench_ret"]:+.1%}</b></span>')
            _ac = C_GREEN if ws["alpha_pts"] >= 0 else C_RED
            _stats += (f'<span class="pm-ws">Diferencia<b style="--c:{_ac};">{ws["alpha_pts"]:+.1f} pts</b></span>')
        if ws["full"]:
            _stats += '<span class="pm-ws">desde tu primera compra</span>'
        with t_stats:
            st.markdown(f'<div class="pm-wstats">{_stats}</div>', unsafe_allow_html=True)

    col_line, col_donut = st.columns([3, 2], gap="small")

    with col_line:
        if pw is not None and len(pw) > 0:
            with st.container(key="dash_twr"):
                fig_l = go.Figure()
                _all_vals = list(pw.values) + (list(bw.values) if bw is not None else [])
                _y_min, _y_max = min(_all_vals), max(_all_vals)
                _y_pad = max((_y_max - _y_min) * 0.12, 2)
                _up = float(pw.iloc[-1]) >= 100
                _lc = C_GOLD if _up else C_RED
                _rgb = RGB_GOLD if _up else RGB_RED
                if bw is not None:
                    fig_l.add_trace(go.Scatter(
                        x=bw.index, y=bw.values, name=bench, mode="lines",
                        line=dict(color=f"rgba({RGB_MUTED},0.65)", width=1.3, dash="dot"),
                        hovertemplate=f"<b>{bench}</b>: %{{y:.1f}}<extra></extra>"))
                fig_l.add_trace(go.Scatter(
                    x=pw.index, y=pw.values, name="Portafolio", mode="lines",
                    line=dict(color=_lc, width=2.6, shape="spline", smoothing=0.5),
                    fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[[0, f"rgba({_rgb},0)"],
                                                                                    [1, f"rgba({_rgb},0.32)"]]),
                    hovertemplate="Portafolio: <b>%{y:.1f}</b><extra></extra>"))
                _last = float(pw.iloc[-1])
                fig_l.add_trace(go.Scatter(x=[pw.index[-1]], y=[_last], mode="markers", showlegend=False, hoverinfo="skip",
                                           marker=dict(color=_lc, size=9, line=dict(color=C_TEXT, width=2))))
                fig_l.add_annotation(x=pw.index[-1], y=_last, text=f"<b>{_last - 100:+.1f}%</b>", showarrow=False,
                                     xanchor="left", yanchor="middle", xshift=10,
                                     font=dict(size=12, color=C_GREEN if _last >= 100 else C_RED, family=FONT_MONO_NAME))
                if len(pw) >= 10:                                     # máximo y mínimo de la ventana
                    for _lbl, _ix, _pos in (("máx", pw.idxmax(), "top"), ("mín", pw.idxmin(), "bottom")):
                        fig_l.add_annotation(x=_ix, y=float(pw[_ix]), text=f"{_lbl} {float(pw[_ix]) - 100:+.0f}%",
                                             showarrow=False, yshift=11 if _pos == "top" else -11,
                                             font=dict(size=9, color=C_DIM, family=FONT_MONO_NAME))
                fig_l.add_hline(y=100, line_width=1, line_dash="dot", line_color=f"rgba({RGB_TEXT},0.14)")
                fig_l.update_layout(height=H1, margin=dict(t=18, b=30, l=8, r=58), hovermode="x unified",
                                    showlegend=False)
                fig_l.update_xaxes(showgrid=False, zeroline=False)
                fig_l.update_yaxes(range=[_y_min - _y_pad, _y_max + _y_pad], showgrid=True, zeroline=False)
                show_chart(fig_l, width="stretch", config=PLOTLY_CONFIG)
        else:
            empty_state("Todavía no hay curva de rendimiento", "Agrega transacciones con fecha y aquí verás cómo ha evolucionado tu portafolio.", "📈")

    with col_donut:
        _donut_html = donut_html(df_live, nav, CHART_COLORS, H1 + 2)
        if _donut_html:
            st.markdown(_donut_html, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 3: P&L POR POSICIÓN (barras animadas) + DRIFT
    # ═══════════════════════════════════════════════════════════
    _pl_rows = []
    for _, r in df_live.iterrows():
        t = r["Emisora"]
        info = _realized_map.get(t, {})
        real = float(info.get("realized_pnl", 0.0)) + float(info.get("dividends", 0.0))
        unreal = float(r["P&L $"])
        _pl_rows.append({"Ticker": t, "Total": unreal + real, "Real": real, "Unreal": unreal,
                         "Base": float(r["Invertido"]) + float(info.get("cost_sold", 0.0))})
    _open_set = set(df_live["Emisora"])
    for t, info in _realized_map.items():                                  # posiciones ya cerradas
        real = float(info["realized_pnl"]) + float(info.get("dividends", 0.0))
        if t not in _open_set and info["is_closed"] and abs(real) > 0.01:
            _pl_rows.append({"Ticker": t, "Total": real, "Real": real, "Unreal": 0.0,
                             "Base": float(info.get("cost_sold", 0.0))})
    H2 = int(max(330, min(580, 110 + 27 * len(_pl_rows))))

    tb_l, _tb_r = st.columns([3, 2], gap="small")
    with tb_l:
        _pl_mode = st.radio("P&L en", ["$", "%"], key="dash_pnl_mode", horizontal=True, label_visibility="collapsed",
                            format_func=lambda m: "$  Dólares" if m == "$" else "%  Sobre lo invertido")
    col_bar, col_drift_c = st.columns([3, 2], gap="small")

    with col_bar:
        _pl_html = pnl_list_html(_pl_rows, _pl_mode, H2 + 2)
        if _pl_html:
            st.markdown(_pl_html, unsafe_allow_html=True)
        else:
            empty_state("Sin P&L que mostrar", "Cuando tengas posiciones con precio verás aquí cuánto aporta cada una.", "💹")

    with col_drift_c:
        df_dr = df_live[df_live["Drift"].abs() > 0.001]
        if tw and not df_dr.empty:
            df_dr2 = df_dr.sort_values("Drift")
            # Naranja = arriba del objetivo (sobra → vender) · Azul = abajo (falta → comprar)
            _dr_colors = [C_ORANGE if v > 0 else C_BLUE for v in df_dr2["Drift"]]
            _dr_max = float(df_dr2["Drift"].abs().max() * 100) * 1.45 + 0.5
            fig_dr = go.Figure(go.Bar(
                x=df_dr2["Drift"] * 100, y=df_dr2["Emisora"],
                orientation="h",
                marker=dict(color=_dr_colors, opacity=0.9,
                            line=dict(width=0), cornerradius=4),
                hovertemplate="<b>%{y}</b>: %{x:+.1f}pp vs objetivo<extra></extra>",
                text=[f"{v:+.1f}pp" for v in df_dr2["Drift"] * 100],
                textposition="outside", cliponaxis=False,
                textfont=dict(size=10, color=C_TEXT2, family=FONT_MONO_NAME),
            ))
            fig_dr.update_layout(
                title=dict(text=f"Drift vs objetivo · <span style='color:{C_ORANGE}'>■</span> sobra "
                                f"· <span style='color:{C_BLUE}'>■</span> falta"),
                height=H2 + 2, margin=dict(t=44, b=20, l=60, r=20),
                showlegend=False, hovermode="y unified",
            )
            fig_dr.update_xaxes(showgrid=True, zeroline=True, zerolinecolor=f"rgba({RGB_TEXT},0.25)",
                                ticksuffix="pp", range=[-_dr_max, _dr_max])
            fig_dr.update_yaxes(showgrid=False, zeroline=False)
            show_chart(fig_dr, width="stretch", config=PLOTLY_CONFIG)
        else:
            empty_state("Define tus pesos objetivo", "En Rebalanceo → Mis pesos objetivo puedes fijarlos y aquí verás cuánto te desvías de cada uno.", "🎯")

    # ═══════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 3.5: MARKET PULSE — Movimiento diario de cada acción
    # ═══════════════════════════════════════════════════════════
    # ── Refresh button + header + toggle ─────────────────────
    hdr_col, tog_col, btn_col = st.columns([4, 1, 1])
    with hdr_col:
        st.markdown(
            "<div style='font-size:0.72rem;font-weight:700;letter-spacing:1.2px;"
            f"color:var(--accent, {C_BLUE});text-transform:uppercase;"
            f"font-family:{FONT_MONO};margin:18px 0 10px;position:relative;"
            f"padding-bottom:8px;border-bottom:1px solid rgba({RGB_TEXT},0.07);'>"
            "<span class='live-dot'></span>MARKET PULSE — MOVIMIENTO DIARIO"
            "<div style='position:absolute;bottom:-1px;left:0;width:36px;height:2px;"
            f"background:linear-gradient(90deg,{C_BLUE},rgba({RGB_BLUE},0));border-radius:2px;'>"
            "</div></div>",
            unsafe_allow_html=True)
    with tog_col:
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        _pulse_table_mode = st.toggle("Tabla", key="pulse_table_mode",
                                      help="Alternar entre tarjetas y tabla compacta")
    with btn_col:
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh", key="pulse_refresh",
                     help="Actualiza los precios del Market Pulse ahora mismo"):
            fetch_pulse_data.clear()
            fetch_live_prices.clear()
            st.rerun()

    # Reusar los datos ya descargados arriba (misma cache key)
    pulse = pulse_shared if pulse_shared else fetch_pulse_data(_tickers_key)

    def _rsi_label(rsi):
        if rsi is None: return "—", C_MUTED
        if rsi >= 70:   return f"RSI {rsi:.0f} ↑ OC", C_RED
        if rsi <= 30:   return f"RSI {rsi:.0f} ↓ OS", C_GREEN
        if rsi >= 55:   return f"RSI {rsi:.0f} ▲",    C_GREEN_LT
        return             f"RSI {rsi:.0f} ▼",         C_TEXT2

    def _vol_label(vr):
        if vr is None: return ""
        if vr >= 2.0:  return f"Vol ×{vr:.1f} 🔥"
        if vr >= 1.4:  return f"Vol ×{vr:.1f} ↑"
        if vr <= 0.5:  return f"Vol ×{vr:.1f} ↓"
        return             f"Vol ×{vr:.1f}"

    # Build one HTML card per stock, in a responsive grid
    cards_html = ""
    card_w = max(1, min(4, len(tickers)))  # 1-4 columns

    for _, row_data in df_live.iterrows():
        t      = str(row_data["Emisora"])
        pd_    = pulse.get(t, {})
        chg_prev = pd_.get("change_vs_prev", pd_.get("change_1d", 0.0)) or 0.0
        chg_open = pd_.get("change_vs_open", 0.0) or 0.0
        chg1w  = pd_.get("change_1w")
        rsi    = pd_.get("rsi14")
        sma    = pd_.get("above_sma20")
        vr     = pd_.get("vol_ratio")
        spark  = pd_.get("spark_prices", [])
        price  = pd_.get("price", float(row_data["Precio"]))

        # El color sigue al número grande de la tarjeta (cambio vs cierre anterior)
        chg    = chg_prev
        clr    = C_GREEN if chg >= 0 else C_RED
        bg     = f"rgba({RGB_GREEN},0.04)" if chg >= 0 else f"rgba({RGB_RED},0.04)"
        brd    = f"rgba({RGB_GREEN},0.15)" if chg >= 0 else f"rgba({RGB_RED},0.15)"
        arr    = "▲" if chg >= 0 else "▼"

        rsi_txt, rsi_clr = _rsi_label(rsi)
        vol_txt = _vol_label(vr)

        sma_tag = ""
        if sma is True:
            sma_tag = f'<span style="color:{C_GREEN_LT};font-size:0.68rem;">↑ SMA20</span>'
        elif sma is False:
            sma_tag = f'<span style="color:{C_RED};font-size:0.68rem;">↓ SMA20</span>'

        chg1w_tag = ""
        if chg1w is not None:
            c1w = C_GREEN if chg1w >= 0 else C_RED
            chg1w_tag = (f'<span style="color:{c1w};font-size:0.72rem;'
                         f'font-family:{FONT_MONO};">1S: {chg1w:+.1%}</span>')

        # ── Mini SVG sparkline (180×54 — 50% más grande que antes) ─
        spark_svg = ""
        # Filtrar NaN/inf antes de generar el SVG (IPOs recientes pueden tener datos sucios)
        spark_clean = [v for v in spark if isinstance(v, (int, float)) and np.isfinite(v)]
        try:
            if len(spark_clean) >= 4:
                w_svg, h_svg = 180, 54
                lo, hi = min(spark_clean), max(spark_clean)
                rng = hi - lo if hi != lo else 1.0
                pts = " ".join(
                    f"{i*(w_svg/(len(spark_clean)-1)):.1f},{h_svg - (v-lo)/rng*(h_svg-4):.1f}"
                    for i, v in enumerate(spark_clean)
                )
                spark_clr = C_GREEN if chg >= 0 else C_RED
                fill_id   = f"sfill_{t.replace('-','').replace('.','')}"
                pts_fill  = (f"0,{h_svg} " + pts + f" {w_svg},{h_svg}")
                last_y    = f"{h_svg - (spark_clean[-1]-lo)/rng*(h_svg-4):.1f}"
                spark_svg = (
                    f'<svg width="100%" height="{h_svg}" viewBox="0 0 {w_svg} {h_svg}" '
                    f'preserveAspectRatio="none" '
                    f'style="display:block;margin:8px 0 4px;overflow:visible;">'
                    f'<defs><linearGradient id="{fill_id}" x1="0" y1="0" x2="0" y2="1">'
                    f'<stop offset="0%" stop-color="{spark_clr}" stop-opacity=".22"/>'
                    f'<stop offset="100%" stop-color="{spark_clr}" stop-opacity="0"/>'
                    f'</linearGradient></defs>'
                    f'<polyline points="{pts_fill}" fill="url(#{fill_id})" stroke="none"/>'
                    f'<polyline points="{pts}" fill="none" stroke="{spark_clr}" '
                    f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
                    f'<circle cx="{w_svg}" cy="{last_y}" r="3" fill="{spark_clr}" opacity=".9"/>'
                    f'</svg>'
                )
        except Exception:
            spark_svg = ""

        # ── Colores según dirección ─────────────────────────────
        prev_clr = C_GREEN if chg_prev >= 0 else C_RED
        prev_arr = "▲" if chg_prev >= 0 else "▼"
        open_clr = C_GREEN if chg_open >= 0 else C_RED
        open_arr = "▲" if chg_open >= 0 else "▼"
        has_open = pd_.get("day_open", 0) > 0
        pnl_val  = float(row_data["P&L $"])
        pnl_clr  = C_GREEN if pnl_val >= 0 else C_RED
        weight_w = min(100, int(float(row_data["Peso"]) * 100 * 4))  # scale for bar

        # RSI badge with background
        rsi_badge = ""
        if rsi is not None:
            if rsi_clr in (C_GREEN, C_GREEN_LT):
                rsi_bg = "63,191,143"
            elif rsi_clr == C_RED:
                rsi_bg = "226,103,74"
            else:
                rsi_bg = "143,139,130"
            rsi_badge = (
                f'<span style="background:rgba({rsi_bg},.12);'
                f'color:{rsi_clr};border:1px solid {rsi_clr}22;border-radius:5px;'
                f'padding:1px 7px;font-size:0.68rem;font-family:{FONT_MONO};'
                f'font-weight:700;">{rsi_txt}</span>'
            )
        vol_badge = (
            f'<span style="color:{C_MUTED};font-size:0.68rem;font-family:{FONT_MONO};'
            f'background:rgba({RGB_TEXT},0.04);border-radius:5px;padding:1px 6px;">{vol_txt}</span>'
            if vol_txt else ""
        )

        open_row = (
            f'<div style="font-size:0.68rem;color:{open_clr};font-family:{FONT_MONO};'
            f'margin-top:1px;opacity:.85;">{open_arr} {abs(chg_open):.2%} '
            f'<span style="color:{C_DIM};font-size:.6rem;">apertura</span></div>'
            if has_open else ""
        )

        badges_html = " ".join(b for b in [rsi_badge, chg1w_tag, sma_tag, vol_badge] if b)

        cards_html += (
            f'<div class="mp-card" style="background:{bg};border:1px solid {brd};border-radius:12px;'
            f'padding:16px 18px 14px;display:flex;flex-direction:column;gap:0;min-width:0;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:2px;">'
            f'<div>'
            f'<div style="font-family:{FONT_MONO};font-weight:900;font-size:0.95rem;'
            f'color:{C_TEXT};letter-spacing:0.2px;line-height:1;">{t}</div>'
            f'<div style="font-family:{FONT_MONO};font-size:1.5rem;font-weight:700;'
            f'color:{C_TEXT};line-height:1.1;margin-top:3px;letter-spacing:-1px;">'
            f'${price:,.2f}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-family:{FONT_MONO};font-size:1.3rem;font-weight:700;'
            f'color:{prev_clr};line-height:1;">{prev_arr} {abs(chg_prev):.2%}</div>'
            f'<div style="font-size:0.6rem;color:{C_DIM};margin-top:1px;font-family:{FONT_MONO};">'
            f'vs cierre anterior</div>'
            f'{open_row}'
            f'</div>'
            f'</div>'
            f'{spark_svg}'
            f'<div style="height:1px;background:rgba({RGB_TEXT},0.05);margin:4px 0;"></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:4px;">'
            f'{badges_html}'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">'
            f'<div>'
            f'<div style="font-size:0.62rem;color:{C_DIM};font-family:{FONT_MONO};'
            f'text-transform:uppercase;letter-spacing:.5px;">P&amp;L</div>'
            f'<div style="font-family:{FONT_MONO};font-weight:700;font-size:0.88rem;'
            f'color:{pnl_clr};">${pnl_val:+,.2f}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-size:0.62rem;color:{C_DIM};font-family:{FONT_MONO};'
            f'text-transform:uppercase;letter-spacing:.5px;">CARTERA</div>'
            f'<div style="font-family:{FONT_MONO};font-weight:700;font-size:0.88rem;'
            f'color:{C_TEXT2};">{float(row_data["Peso"]):.1%}</div>'
            f'</div>'
            f'</div>'
            f'<div style="height:3px;background:rgba({RGB_TEXT},0.05);border-radius:2px;margin-top:6px;overflow:hidden;">'
            f'<div style="height:100%;width:{weight_w}%;background:linear-gradient(90deg,{clr},rgba({RGB_TEXT},.1));'
            f'border-radius:2px;transition:width .4s ease;"></div>'
            f'</div>'
            f'</div>'
        )

    if _pulse_table_mode:
        # ── Modo tabla compacta ───────────────────────────────
        _tbl_rows = ""
        for _, _rd in df_live.iterrows():
            _tt   = str(_rd["Emisora"])
            _ppd  = pulse.get(_tt, {})
            _pc   = _ppd.get("change_vs_prev", _ppd.get("change_1d", 0.0)) or 0.0
            _pr   = _ppd.get("price", float(_rd["Precio"]))
            _rsi  = _ppd.get("rsi14")
            _pnl  = float(_rd["P&L $"])
            _pnlp = float(_rd["P&L %"])
            _peso = float(_rd["Peso"])
            _dc   = C_GREEN if _pc >= 0 else C_RED
            _pc_arr = "▲" if _pc >= 0 else "▼"
            _pnl_c = C_GREEN if _pnl >= 0 else C_RED
            _rsi_c = (C_RED if (_rsi or 50) >= 70 else
                      C_GREEN if (_rsi or 50) <= 30 else C_MUTED)
            _rsi_s = f"{_rsi:.0f}" if _rsi else "—"
            _tbl_rows += f"""
<tr onmouseover="this.style.background='rgba({RGB_TEXT},0.025)'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid rgba({RGB_TEXT},0.04);transition:background .15s;">
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-weight:800;
             font-size:0.88rem;color:{C_BLUE};white-space:nowrap;">{_tt}</td>
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-weight:700;
             font-size:0.88rem;color:{C_TEXT};white-space:nowrap;">${_pr:,.2f}</td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.88rem;
             font-weight:700;color:{_dc};white-space:nowrap;">
    {_pc_arr} {abs(_pc):.2%}</td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.84rem;
             font-weight:700;color:{_pnl_c};white-space:nowrap;">
    {_pnlp*100:+.2f}%</td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.84rem;
             font-weight:700;color:{_rsi_c};white-space:nowrap;">RSI {_rsi_s}</td>
  <td style="padding:10px 16px;min-width:110px;">
    <div style="display:flex;align-items:center;gap:7px;">
      <div style="flex:1;background:rgba({RGB_TEXT},0.06);border-radius:3px;height:3px;">
        <div style="width:{min(100,_peso*100*4):.0f}%;height:100%;
                    background:{C_BLUE};border-radius:3px;"></div>
      </div>
      <span style="font-size:0.74rem;color:{C_MUTED};font-family:{FONT_MONO};
                   white-space:nowrap;">{_peso:.1%}</span>
    </div>
  </td>
</tr>"""
        _th2 = (f"padding:9px 16px;text-align:left;font-family:{FONT_MONO};"
                f"font-size:0.67rem;font-weight:700;color:{C_DIM};text-transform:uppercase;"
                f"letter-spacing:.9px;border-bottom:1px solid rgba({RGB_TEXT},0.07);"
                f"background:rgba({RGB_TEXT},0.025);white-space:nowrap;")
        st.markdown(f"""
<div style="border-radius:10px;overflow:hidden;border:1px solid rgba({RGB_TEXT},0.07);
            margin-bottom:16px;">
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr>
      <th style="{_th2}">Ticker</th>
      <th style="{_th2}">Precio</th>
      <th style="{_th2}">Hoy</th>
      <th style="{_th2}">P&amp;L</th>
      <th style="{_th2}">RSI</th>
      <th style="{_th2}">Peso</th>
    </tr></thead>
    <tbody>{_tbl_rows}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)
    else:
        # ── Modo tarjetas (grid) ──────────────────────────────
        st.markdown(f"""
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
            gap:14px;margin-bottom:16px;">
  {cards_html}
</div>
""", unsafe_allow_html=True)

    # SECCIÓN 4: TABLA DE POSICIONES
    # ═══════════════════════════════════════════════════════════
    st.markdown(
        "<div style='font-size:0.72rem;font-weight:700;letter-spacing:1.2px;"
        f"color:{C_BLUE};text-transform:uppercase;font-family:{FONT_MONO};"
        "margin:20px 0 10px;position:relative;padding-bottom:8px;"
        f"border-bottom:1px solid rgba({RGB_TEXT},0.07);'>"
        "MIS POSICIONES"
        "<div style='position:absolute;bottom:-1px;left:0;width:36px;height:2px;"
        f"background:linear-gradient(90deg,{C_BLUE},rgba({RGB_BLUE},0));border-radius:2px;'>"
        "</div></div>",
        unsafe_allow_html=True)

    # ── HTML table with inline mini-sparklines ────────────────
    _rows_pos = ""
    for _, _rd in df_live.iterrows():
        _t       = str(_rd["Emisora"])
        _pd      = pulse.get(_t, {})
        _spark   = [v for v in _pd.get("spark_prices", [])
                    if isinstance(v, (int, float)) and np.isfinite(v)]
        _price   = float(_rd["Precio"])
        _pnl_pct = float(_rd["P&L %"])
        _day_pct = float(_rd["Var. Día %"])
        _peso    = float(_rd["Peso"])
        _valor   = float(_rd["Valor"])
        _pnl_usd = float(_rd["P&L $"])
        _shares  = float(_rd["Títulos"])
        _avg     = float(_rd["Cto. Prom."])
        _drift   = float(_rd.get("Drift", 0) or 0)

        _pnl_rgb  = "63,191,143" if _pnl_pct >= 0 else "226,103,74"
        _pnl_clr  = C_GREEN  if _pnl_pct >= 0 else C_RED
        _day_clr  = C_GREEN  if _day_pct >= 0 else C_RED
        _day_arr  = "▲"        if _day_pct >= 0 else "▼"
        _drclr    = (C_GREEN if _drift > 0.005 else
                     C_RED if _drift < -0.005 else C_MUTED)

        _mini = ""
        if len(_spark) >= 4:
            _ws, _hs = 80, 28
            _lo, _hi = min(_spark), max(_spark)
            _rng = _hi - _lo if _hi != _lo else 1.0
            _sc  = C_GREEN if _day_pct >= 0 else C_RED
            _fid = f"spf_{_t.replace('-','').replace('.','')}"
            _pts = " ".join(
                f"{i*(_ws/(len(_spark)-1)):.1f},{_hs-(_v-_lo)/_rng*(_hs-3):.1f}"
                for i, _v in enumerate(_spark))
            _pf  = f"0,{_hs} " + _pts + f" {_ws},{_hs}"
            _ly  = f"{_hs-(_spark[-1]-_lo)/_rng*(_hs-3):.1f}"
            _mini = (
                f'<svg width="{_ws}" height="{_hs}" viewBox="0 0 {_ws} {_hs}" '
                f'preserveAspectRatio="none">'
                f'<defs><linearGradient id="{_fid}" x1="0" y1="0" x2="0" y2="1">'
                f'<stop offset="0%" stop-color="{_sc}" stop-opacity=".18"/>'
                f'<stop offset="100%" stop-color="{_sc}" stop-opacity="0"/>'
                f'</linearGradient></defs>'
                f'<polygon points="{_pf}" fill="url(#{_fid})"/>'
                f'<polyline points="{_pts}" fill="none" stroke="{_sc}" '
                f'stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>'
                f'<circle cx="{_ws}" cy="{_ly}" r="2.5" fill="{_sc}"/>'
                f'</svg>'
            )

        _pw = min(100, _peso * 100 * 4)
        _rows_pos += f"""
<tr onmouseover="this.style.background='rgba({RGB_TEXT},0.025)'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid rgba({RGB_TEXT},0.04);transition:background .15s;">
  <td style="padding:12px 20px 12px 20px;white-space:nowrap;">
    <div style="font-family:{FONT_MONO};font-weight:800;font-size:0.88rem;
                color:{C_BLUE};background:rgba({RGB_BLUE},.1);
                border:1px solid rgba({RGB_BLUE},.2);border-radius:6px;
                padding:3px 10px;display:inline-block;">{_t}</div>
    <div style="font-size:0.67rem;color:{C_DIM};font-family:{FONT_MONO};
                margin-top:3px;">{_shares:.4f} × ${_avg:,.2f}</div>
  </td>
  <td style="padding:10px 16px;">
    {_mini if _mini else '<div style="width:80px;height:28px;background:rgba(236,232,223,0.025);border-radius:4px;"></div>'}
  </td>
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-weight:700;
             font-size:0.9rem;color:{C_TEXT};white-space:nowrap;">${_price:,.2f}</td>
  <td style="padding:10px 12px;white-space:nowrap;">
    <div style="background:rgba({_pnl_rgb},.1);color:{_pnl_clr};
                border:1px solid rgba({_pnl_rgb},.22);border-radius:20px;
                padding:3px 10px;font-family:{FONT_MONO};
                font-size:0.82rem;font-weight:700;display:inline-block;">
      {_pnl_pct*100:+.2f}%</div>
    <div style="font-size:0.68rem;color:{C_DIM};font-family:{FONT_MONO};
                margin-top:2px;">${_pnl_usd:+,.2f}</div>
  </td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.86rem;
             font-weight:700;color:{_day_clr};white-space:nowrap;">
    {_day_arr} {abs(_day_pct*100):.2f}%</td>
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-size:0.86rem;
             color:{C_TEXT};font-weight:600;white-space:nowrap;">${_valor:,.2f}</td>
  <td style="padding:10px 20px 10px 16px;min-width:130px;">
    <div style="display:flex;align-items:center;gap:8px;">
      <div style="flex:1;background:rgba({RGB_TEXT},0.06);border-radius:4px;
                  height:4px;overflow:hidden;min-width:60px;">
        <div style="width:{_pw:.0f}%;height:100%;background:{C_BLUE};border-radius:4px;"></div>
      </div>
      <span style="font-family:{FONT_MONO};font-size:0.76rem;color:{C_MUTED};
                   white-space:nowrap;min-width:38px;text-align:right;">
        {_peso*100:.1f}%</span>
    </div>
  </td>
  <td style="padding:10px 20px 10px 12px;font-family:{FONT_MONO};
             font-size:0.82rem;font-weight:600;color:{_drclr};white-space:nowrap;">
    {f'{_drift*100:+.1f}pp' if abs(_drift) > 0.001 else '—'}</td>
</tr>"""

    _th = (f"padding:10px 16px;text-align:left;font-family:{FONT_MONO};"
           f"font-size:0.67rem;font-weight:700;color:{C_DIM};text-transform:uppercase;"
           f"letter-spacing:.9px;border-bottom:1px solid rgba({RGB_TEXT},0.07);"
           f"background:rgba({RGB_TEXT},0.025);white-space:nowrap;")
    st.markdown(f"""
<div style="border-radius:20px;overflow:hidden;border:1px solid rgba({RGB_TEXT},0.07);
            margin-bottom:8px;">
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr>
      <th style="{_th}padding-left:20px;">Emisora</th>
      <th style="{_th}">Intradía</th>
      <th style="{_th}">Precio</th>
      <th style="{_th}padding-left:12px;">P&amp;L</th>
      <th style="{_th}padding-left:12px;">Hoy</th>
      <th style="{_th}">Valor</th>
      <th style="{_th}">Peso</th>
      <th style="{_th}padding-right:20px;">Drift</th>
    </tr></thead>
    <tbody>{_rows_pos}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 4.5: EARNINGS CALENDAR + DIVIDENDOS
    # ═══════════════════════════════════════════════════════════
    section("PRÓXIMOS EVENTOS")
    _evts = fetch_events_data(tuple(sorted(tickers)))
    _today = _today_dt().date()
    _col_earn, _col_div = st.columns(2, gap="small")

    with _col_earn:
        st.markdown(
            f"<div style='font-size:0.7rem;font-weight:700;color:{C_TEXT2};"
            f"letter-spacing:1px;text-transform:uppercase;font-family:{FONT_MONO};"
            "margin-bottom:10px;'>📅 Earnings</div>",
            unsafe_allow_html=True,
        )
        _earn_rows = []
        for _t, _ev in _evts.items():
            _ne = _ev.get("next_earnings")
            if _ne is None:
                continue
            try:
                _nd = _ne.date() if hasattr(_ne, "date") else _ne
                _days = (_nd - _today).days
                _earn_rows.append((_t, _nd, _days))
            except Exception:
                pass
        _earn_rows.sort(key=lambda x: x[2])
        if _earn_rows:
            for _et, _ed, _dd in _earn_rows:
                if _dd < -7:
                    continue
                if _dd < 0:
                    _clr, _badge = C_DIM, f"Hace {abs(_dd)}d"
                elif _dd == 0:
                    _clr, _badge = C_RED, "¡Hoy!"
                elif _dd <= 7:
                    _clr, _badge = C_GOLD, f"En {_dd}d"
                else:
                    _clr, _badge = C_BLUE, f"En {_dd}d"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"align-items:center;padding:8px 12px;"
                    f"background:rgba({RGB_TEXT},0.03);border-radius:10px;"
                    f"border:1px solid rgba({RGB_TEXT},0.06);margin-bottom:5px;'>"
                    f"<span style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_TEXT};font-weight:600;'>{_et}</span>"
                    f"<div style='text-align:right;'>"
                    f"<div style='font-family:{FONT_MONO};font-size:0.78rem;"
                    f"color:{_clr};font-weight:700;'>{_badge}</div>"
                    f"<div style='font-size:0.62rem;color:{C_DIM};'>"
                    f"{_ed.strftime('%d %b %Y')}</div></div></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Sin earnings próximos disponibles.")

    with _col_div:
        st.markdown(
            f"<div style='font-size:0.7rem;font-weight:700;color:{C_TEXT2};"
            f"letter-spacing:1px;text-transform:uppercase;font-family:{FONT_MONO};"
            "margin-bottom:10px;'>💰 Dividendos</div>",
            unsafe_allow_html=True,
        )
        _div_rows = [(t, e) for t, e in _evts.items() if e.get("annual_div", 0) > 0]
        _total_annual_income = 0.0
        if _div_rows:
            for _dt, _de in _div_rows:
                _dy   = _de.get("div_yield", 0) * 100
                _ann  = _de.get("annual_div", 0)
                _ex   = _de.get("next_ex_date")
                _ex_s = _ex.strftime("%d %b") if _ex else "—"
                _sh   = float(hdf.loc[hdf["Ticker"] == _dt, "Shares"].sum()) if not hdf.empty else 0
                _inc  = _sh * _ann
                _total_annual_income += _inc
                st.markdown(
                    f"<div style='padding:8px 12px;background:rgba({RGB_TEXT},0.03);"
                    f"border-radius:10px;border:1px solid rgba({RGB_TEXT},0.06);"
                    f"margin-bottom:5px;'>"
                    f"<div style='display:flex;justify-content:space-between;'>"
                    f"<span style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_TEXT};font-weight:600;'>{_dt}</span>"
                    f"<span style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_GREEN};font-weight:700;'>{_dy:.2f}%</span></div>"
                    f"<div style='display:flex;gap:14px;margin-top:3px;'>"
                    f"<span style='font-size:0.65rem;color:{C_DIM};'>${_ann:.2f}/acción</span>"
                    f"<span style='font-size:0.65rem;color:{C_DIM};'>Ex-div: {_ex_s}</span>"
                    + (f"<span style='font-size:0.65rem;color:{C_MUTED};'>Ingreso: ${_inc:.2f}/año</span>" if _inc > 0 else "")
                    + f"</div></div>",
                    unsafe_allow_html=True,
                )
            if _total_annual_income > 0:
                st.markdown(
                    f"<div style='margin-top:6px;padding:6px 12px;"
                    f"background:rgba({RGB_GREEN},0.06);border-radius:8px;"
                    f"border:1px solid rgba({RGB_GREEN},0.15);font-family:{FONT_MONO};"
                    f"font-size:0.75rem;color:{C_GREEN};'>"
                    f"Total ingreso anual: <b>${_total_annual_income:.2f}</b></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Ninguna posición paga dividendos.")

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 5: ACTIVIDAD RECIENTE (HTML auto-contenido)
    # ═══════════════════════════════════════════════════════════
    txns = transactions_df()
    if not txns.empty:
        recent = _sort_txns(txns).iloc[::-1].head(6)
        _act_style = {   # tipo: (color, rgb, icono, signo)
            "BUY":        (C_GREEN, "63,191,143",  "↑", "+"),
            "SELL":       (C_RED, "226,103,74",  "↓", "-"),
            "ADJUSTMENT": (C_GOLD, "227,178,60",  "⟳", ""),
            "DIVIDEND":   (C_CYAN, "124,196,216", "$", "+"),
            "DEPOSIT":    (C_BLUE, "111,155,216", "⇣", "+"),
            "WITHDRAW":   (C_PURPLE, "181,156,240", "⇡", "-"),
        }
        rows_html = ""
        for _, r in recent.iterrows():
            _tp     = str(r["Type"]).upper()
            clr, bg_rgb, icon, sign = _act_style.get(_tp, _act_style["BUY"])
            _sh, _px = float(r["Shares"]), float(r["Price"])
            is_cash = _tp in _CASH_TYPES
            _cs     = "MX$" if (is_mxn_ticker(r["Ticker"]) and _tp != "DEPOSIT" and _tp != "WITHDRAW") else "$"   # .MX: en pesos, como se capturó
            monto   = _txn_amount(_sh, _px) if is_cash else _sh * _px
            tipo    = TXN_LABELS.get(_tp, _tp)
            notes_s = f" · {r['Notes']}" if str(r.get("Notes","")).strip() else ""
            _detail = (tipo if is_cash else
                       f"{tipo} · {_sh:.4f} @ {_cs}{_px:.2f}" if _tp != "ADJUSTMENT" else
                       f"{tipo} · {_sh:.4f} títulos · costo {_cs}{_px:.2f}")
            if _tp == "ADJUSTMENT":
                monto = _sh * _px
            rows_html += f"""
<div style="display:flex;justify-content:space-between;align-items:center;
            padding:10px 0;border-bottom:1px solid rgba({RGB_TEXT},0.04);">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="width:30px;height:30px;border-radius:50%;flex-shrink:0;
                background:rgba({bg_rgb},0.12);display:flex;align-items:center;
                justify-content:center;font-size:1rem;color:{clr};font-weight:700;">{icon}</div>
    <div>
      <span style="font-family:{FONT_MONO};font-weight:700;color:{C_TEXT};
                   font-size:0.88rem;">{r["Ticker"]}</span>
      <span style="font-size:0.76rem;color:{C_MUTED};margin-left:8px;">
        {_detail}{notes_s}
      </span>
    </div>
  </div>
  <div style="text-align:right;flex-shrink:0;">
    <div style="font-family:{FONT_MONO};font-weight:700;color:{clr};
                font-size:0.88rem;">{sign}{_cs}{monto:,.2f}</div>
    <div style="font-size:0.7rem;color:{C_LINE};">{r["Date"].date()}</div>
  </div>
</div>"""

        st.markdown(f"""
<div style="margin-top:16px;">
  <div style="font-size:0.72rem;font-weight:700;letter-spacing:1.2px;color:{C_BLUE};
              text-transform:uppercase;font-family:{FONT_MONO};margin-bottom:12px;
              position:relative;padding-bottom:8px;border-bottom:1px solid rgba({RGB_TEXT},0.07);">
    ACTIVIDAD RECIENTE
    <div style="position:absolute;bottom:-1px;left:0;width:36px;height:2px;
                background:linear-gradient(90deg,{C_BLUE},rgba({RGB_BLUE},0));border-radius:2px;"></div>
  </div>
  <div style="background:rgba({RGB_CARD2},0.6);border:1px solid rgba({RGB_TEXT},0.07);
              border-radius:12px;padding:4px 20px 4px;
              box-shadow:0 4px 24px rgba({RGB_BLACK},0.2);">
    {rows_html}
  </div>
</div>
""", unsafe_allow_html=True)
