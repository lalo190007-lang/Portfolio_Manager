"""Página: analytics"""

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
    rsi_wilder,
    weighted_portfolio_returns,
)
from pmgr.config import (
    TRADING_DAYS,
    _today_dt,
)
from pmgr.data import (
    fetch_events_data,
    fetch_history,
    fetch_live_prices,
)
from pmgr.engine import (
    compute_performance_metrics,
    holdings_df,
)
from pmgr.insights import (
    cluster_order,
)
from pmgr.pages.risk import (
    render_concentration,
    render_historical_stress,
)
from pmgr.theme import (
    C_BG,
    C_BLUE,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_GREEN_DK,
    C_GREEN_DKR,
    C_GREEN_MD,
    C_MUTED,
    C_PANEL_HI,
    C_PURPLE,
    C_RED,
    C_RED_DK,
    C_RED_DKR,
    C_RED_STRONG,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_BLACK,
    RGB_BLUE,
    RGB_GOLD,
    RGB_GREEN,
    RGB_RED,
    RGB_TEXT,
    _pl,
    kpi_card,
    section,
    show_chart,
    empty_state,
    loading,
)


# ─────────────────────────────────────────────────────────────
# TAB 5: ANÁLISIS POR ACTIVO
# ─────────────────────────────────────────────────────────────

def tab_analytics() -> None:
    hdf = holdings_df()
    if hdf.empty:
        empty_state("Aún no hay posiciones", "Agrega tu primera compra en Portfolio para ver el análisis técnico de tus activos.", "🔍", "Portfolio → Nueva transacción")
        return

    bench   = st.session_state.get("benchmark", "SPY")
    tickers = hdf["Ticker"].unique().tolist()

    col_c, _ = st.columns([1, 3])
    with col_c:
        n_years = st.selectbox("Período:", [1, 2, 3, 5],
                               format_func=lambda y: f"{y} año{'s' if y > 1 else ''}",
                               key="analytics_years")

    end_dt   = _today_dt()
    start_dt = end_dt - timedelta(days=365 * n_years)

    with loading("Descargando histórico…", "chart"):
        prices_df = fetch_history(
            tickers + [bench],
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )

    if prices_df.empty:
        st.error("Sin datos.")
        return

    returns_df = prices_df.pct_change().dropna(how="all")

    # ── Métricas por activo ───────────────────────────────────
    section("MÉTRICAS POR ACTIVO")
    rows = []
    for t in tickers:
        if t not in returns_df.columns:
            continue
        m = compute_performance_metrics(returns_df[t].dropna(), st.session_state.get("rf_rate", 0.045))
        if not m:
            continue

        # Beta vs benchmark
        beta = np.nan
        if bench in returns_df.columns:
            aligned = returns_df[[t, bench]].dropna()
            if len(aligned) > 30:
                cov_mat = aligned.cov()
                var_b   = aligned[bench].var()
                beta    = cov_mat.loc[t, bench] / var_b if var_b > 0 else np.nan

        rows.append({
            "Ticker":        t,
            "Ret. Anual":    m.get("Retorno Anualizado", 0) * 100,
            "Volatilidad":   m.get("Volatilidad Anual", 0) * 100,
            "Sharpe":        m.get("Sharpe Ratio", 0),
            "Max DD":        m.get("Max Drawdown", 0) * 100,
            "Beta":          beta,
            "Win Rate":      m.get("Win Rate", 0) * 100,
        })

    if rows:
        df_a = pd.DataFrame(rows)
        st.dataframe(
            df_a,
            column_config={
                "Ticker":      st.column_config.TextColumn("Ticker", width="small"),
                "Ret. Anual":  st.column_config.NumberColumn("Ret. Anual", format="%.1f%%"),
                "Volatilidad": st.column_config.NumberColumn("Volatilidad", format="%.1f%%"),
                "Sharpe":      st.column_config.NumberColumn("Sharpe", format="%.2f"),
                "Max DD":      st.column_config.NumberColumn("Max DD", format="%.1f%%"),
                "Beta":        st.column_config.NumberColumn("Beta", format="%.2f"),
                "Win Rate":    st.column_config.NumberColumn("Win Rate", format="%.1f%%"),
            },
            hide_index=True,
            width="stretch",
        )

    # ── Rolling Sharpe del portafolio ────────────────────────
    section("ROLLING SHARPE — PORTAFOLIO")
    _rf_daily = st.session_state.get("rf_rate", 0.09) / 252
    _prices_live_an = fetch_live_prices(tickers)
    _nav_an = sum(
        hdf.loc[hdf["Ticker"] == t, "Shares"].sum()
        * _prices_live_an.get(t, {}).get("price", 0)
        for t in tickers if t in returns_df.columns
    )
    _port_r = pd.Series(dtype=float)  # default vacío
    if _nav_an > 0:
        _w_an = {
            t: hdf.loc[hdf["Ticker"] == t, "Shares"].sum()
               * _prices_live_an.get(t, {}).get("price", 0) / _nav_an
            for t in tickers if t in returns_df.columns
        }
        # Un activo sin dato ese día (aún no cotizaba) no cuenta y su peso se reparte entre los demás
        # (antes se tomaba como 0 %, lo que diluía el rendimiento y la volatilidad)
        _port_r = weighted_portfolio_returns(returns_df, _w_an)
        _sharpe_fig = go.Figure()
        _sharpe_colors  = {"30D": C_BLUE, "60D": C_GREEN, "90D": C_GOLD}
        _sharpe_windows = {"30D": 30, "60D": 60, "90D": 90}
        _all_sharpe_vals = []
        for _lbl, _win in _sharpe_windows.items():
            if len(_port_r) < _win + 5:
                continue
            _rs = _port_r.rolling(_win).apply(
                lambda x: (x.mean() - _rf_daily) / (x.std() + 1e-9) * np.sqrt(252),
                raw=True,
            ).dropna()
            _all_sharpe_vals.extend(_rs.values.tolist())
            _sharpe_fig.add_trace(go.Scatter(
                x=_rs.index, y=_rs.values, name=_lbl,
                line=dict(color=_sharpe_colors[_lbl], width=1.8),
                hovertemplate=f"<b>{_lbl}</b>: %{{y:.2f}}<extra></extra>",
            ))

        # Rango Y basado en datos reales + padding generoso
        if _all_sharpe_vals:
            _sh_min = min(_all_sharpe_vals)
            _sh_max = max(_all_sharpe_vals)
            _sh_pad = max((_sh_max - _sh_min) * 0.20, 0.5)
            _sh_lo  = _sh_min - _sh_pad
            _sh_hi  = _sh_max + _sh_pad
            # Asegurar que 0 y 1 siempre queden visibles
            _sh_lo  = min(_sh_lo, -0.5)
            _sh_hi  = max(_sh_hi,  1.5)
        else:
            _sh_lo, _sh_hi = -1, 2

        # Zonas con add_shape (respeta el rango del eje, no lo fuerza)
        _sharpe_fig.add_shape(type="rect", x0=0, x1=1, y0=0, y1=_sh_hi,
            xref="paper", yref="y",
            fillcolor=f"rgba({RGB_GREEN},0.04)", line_width=0)
        _sharpe_fig.add_shape(type="rect", x0=0, x1=1, y0=_sh_lo, y1=0,
            xref="paper", yref="y",
            fillcolor=f"rgba({RGB_RED},0.04)", line_width=0)

        _sharpe_fig.add_hline(y=0, line_color=f"rgba({RGB_TEXT},0.15)", line_dash="dash")
        _sharpe_fig.add_hline(y=1, line_color=f"rgba({RGB_GREEN},0.35)", line_dash="dot",
                              annotation_text="Sharpe = 1",
                              annotation_font=dict(size=9, color=C_GREEN, family=FONT_MONO_NAME),
                              annotation_position="bottom right")

        _sharpe_fig.update_layout(**_pl(), height=300,
                                  paper_bgcolor=C_BG, plot_bgcolor=C_BG)
        _sharpe_fig.update_yaxes(title_text="Sharpe (rolling)", range=[_sh_lo, _sh_hi],
                                 showgrid=True, gridcolor=f"rgba({RGB_TEXT},0.05)",
                                 tickfont=dict(size=9, color=C_DIM, family=FONT_MONO_NAME))
        _sharpe_fig.update_xaxes(showgrid=False,
                                 tickfont=dict(size=9, color=C_DIM, family=FONT_MONO_NAME))
        show_chart(_sharpe_fig, width="stretch", config=PLOTLY_CONFIG)
    else:
        st.info("Sin precios live para calcular rolling Sharpe.")

    # ── RSI + Bandas de Bollinger por acción ──────────────────
    section("RSI + BANDAS DE BOLLINGER")
    _bb_tickers = [t for t in tickers if t in prices_df.columns]
    if _bb_tickers:
        from plotly.subplots import make_subplots as _make_subplots
        _col_bb, _ = st.columns([1, 3])
        with _col_bb:
            if st.session_state.get("bb_ticker_sel") not in _bb_tickers:
                st.session_state.pop("bb_ticker_sel", None)
            _sel = st.selectbox("Acción:", _bb_tickers, key="bb_ticker_sel")
        _ps = prices_df[_sel].dropna()
        if len(_ps) >= 20:
            _sma20 = _ps.rolling(20).mean()
            _std20 = _ps.rolling(20).std()
            _bb_up = _sma20 + 2 * _std20
            _bb_lo = _sma20 - 2 * _std20
            _rsi14 = rsi_wilder(_ps, 14)

            _fig_bb = _make_subplots(rows=2, cols=1, row_heights=[0.68, 0.32],
                                     shared_xaxes=True, vertical_spacing=0.04)
            # Bollinger fill
            _fig_bb.add_trace(go.Scatter(
                x=_bb_up.index, y=_bb_up.values, name="Banda Sup.",
                line=dict(color=f"rgba({RGB_BLUE},0.35)", width=1, dash="dot"),
                showlegend=False), row=1, col=1)
            _fig_bb.add_trace(go.Scatter(
                x=_bb_lo.index, y=_bb_lo.values, name="Banda Inf.",
                fill="tonexty", fillcolor=f"rgba({RGB_BLUE},0.07)",
                line=dict(color=f"rgba({RGB_BLUE},0.35)", width=1, dash="dot"),
                showlegend=False), row=1, col=1)
            _fig_bb.add_trace(go.Scatter(
                x=_sma20.index, y=_sma20.values, name="SMA 20",
                line=dict(color=f"rgba({RGB_GOLD},0.7)", width=1.5, dash="dash")),
                row=1, col=1)
            _fig_bb.add_trace(go.Scatter(
                x=_ps.index, y=_ps.values, name=_sel,
                line=dict(color=C_BLUE, width=2),
                hovertemplate=f"<b>{_sel}</b> $%{{y:,.2f}}<extra></extra>"),
                row=1, col=1)
            # RSI — usar add_shape con yref="y2" (más fiable en subplots que add_hline)
            for _rlvl, _rclr, _rtxt, _ranch in [
                (70, C_RED, "Sobrecompra", "bottom"),
                (30, C_GREEN, "Sobreventa",  "top"),
            ]:
                _fig_bb.add_shape(
                    type="line", x0=0, x1=1, y0=_rlvl, y1=_rlvl,
                    xref="paper", yref="y2",
                    line=dict(color=_rclr, width=1.2, dash="dot"),
                )
                _fig_bb.add_annotation(
                    x=0.01, y=_rlvl, xref="paper", yref="y2",
                    text=_rtxt, showarrow=False,
                    font=dict(size=9, color=_rclr, family=FONT_MONO_NAME),
                    xanchor="left", yanchor=_ranch,
                )
            # Zonas de fondo para RSI
            _fig_bb.add_shape(type="rect", x0=0, x1=1, y0=70, y1=100,
                xref="paper", yref="y2",
                fillcolor=f"rgba({RGB_RED},0.07)", line_width=0)
            _fig_bb.add_shape(type="rect", x0=0, x1=1, y0=0, y1=30,
                xref="paper", yref="y2",
                fillcolor=f"rgba({RGB_GREEN},0.07)", line_width=0)
            _fig_bb.add_trace(go.Scatter(
                x=_rsi14.index, y=_rsi14.values, name="RSI 14",
                line=dict(color=C_PURPLE, width=1.8),
                hovertemplate="RSI: %{y:.1f}<extra></extra>"),
                row=2, col=1)
            _fig_bb.update_layout(**PLOTLY_LAYOUT, height=520)
            _fig_bb.update_layout(legend=dict(orientation="h", y=1.04, x=0,
                                              font=dict(size=10, color=C_MUTED),
                                              bgcolor=f"rgba({RGB_BLACK},0)"))
            _fig_bb.update_yaxes(title_text=f"Precio {_sel}", row=1, col=1,
                                  showgrid=True, gridcolor=f"rgba({RGB_TEXT},0.04)")
            _fig_bb.update_yaxes(title_text="RSI", row=2, col=1,
                                  range=[0,100], showgrid=False)
            _fig_bb.update_xaxes(showgrid=False)
            show_chart(_fig_bb, width="stretch", config=PLOTLY_CONFIG)

            # RSI actual
            _rsi_now = float(_rsi14.dropna().iloc[-1]) if not _rsi14.dropna().empty else None
            if _rsi_now is not None:
                _rc = C_RED if _rsi_now>70 else (C_GREEN if _rsi_now<30 else C_TEXT2)
                _rl = "Sobrecompra ↑" if _rsi_now>70 else ("Sobreventa ↓" if _rsi_now<30 else "Neutral")
                st.markdown(
                    f"<div style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_MUTED};margin-top:-8px;margin-bottom:12px;'>"
                    f"RSI actual <b style='color:{_rc};'>{_rsi_now:.1f}</b>"
                    f" — <span style='color:{_rc};'>{_rl}</span></div>",
                    unsafe_allow_html=True)

    # ── Correlaciones ─────────────────────────────────────────
    section("MATRIZ DE CORRELACIÓN")
    corr_cols = [t for t in tickers if t in returns_df.columns]
    if len(corr_cols) >= 2:
        corr = returns_df[corr_cols].corr()
        corr_cols = cluster_order(corr)          # los que se mueven parecido quedan juntos
        corr = corr.loc[corr_cols, corr_cols]
        _n = len(corr_cols)
        _z = corr.values.tolist()
        _txt = [[f"{corr.iloc[i,j]:.2f}" for j in range(_n)] for i in range(_n)]
        _tclr = [[C_TEXT if abs(corr.iloc[i,j]) > 0.3 else C_TEXT2
                  for j in range(_n)] for i in range(_n)]
        fig_corr = go.Figure(go.Heatmap(
            z=_z,
            x=corr_cols,
            y=corr_cols,
            text=_txt,
            texttemplate="%{text}",
            textfont=dict(size=11, family=FONT_MONO_NAME),
            colorscale=[
                [0.00, C_RED_STRONG],
                [0.20, C_RED_DK],
                [0.40, C_RED_DKR],
                [0.50, C_PANEL_HI],
                [0.60, C_GREEN_DKR],
                [0.80, C_GREEN_DK],
                [1.00, C_GREEN_MD],
            ],
            zmin=-1, zmax=1,
            hovertemplate="<b>%{x} — %{y}</b><br>Correlación: %{z:.3f}<extra></extra>",
            showscale=True,
            colorbar=dict(
                title=dict(text="Correlación", font=dict(size=10, color=C_MUTED),
                           side="right"),
                tickvals=[-1, -0.5, 0, 0.5, 1],
                ticktext=["-1.0", "-0.5", "0", "+0.5", "+1.0"],
                tickfont=dict(size=9, color=C_MUTED, family=FONT_MONO_NAME),
                thickness=12,
                len=0.9,
                bgcolor=f"rgba({RGB_BLACK},0)",
                borderwidth=0,
            ),
        ))
        fig_corr.update_layout(**PLOTLY_LAYOUT, height=max(340, _n * 56 + 100))
        fig_corr.update_xaxes(tickfont=dict(size=11, color=C_TEXT2, family=FONT_MONO_NAME),
                              side="bottom", showgrid=False)
        fig_corr.update_yaxes(tickfont=dict(size=11, color=C_TEXT2, family=FONT_MONO_NAME),
                              showgrid=False, autorange="reversed")
        show_chart(fig_corr, width="stretch", config=PLOTLY_CONFIG)

        # Auto-insight: par más/menos correlacionado
        _pairs = [(corr_cols[i], corr_cols[j], float(corr.iloc[i,j]))
                  for i in range(_n) for j in range(i+1, _n)]
        if _pairs:
            _top  = max(_pairs, key=lambda x: abs(x[2]))
            _div  = min(_pairs, key=lambda x: x[2])
            st.markdown(
                f"<div style='font-size:0.76rem;color:{C_MUTED};font-family:IBM Plex Mono,"
                f"monospace;margin-top:-10px;margin-bottom:16px;line-height:1.7;'>"
                f"Par más correlacionado: "
                f"<span style='color:{C_BLUE};font-weight:700;'>{_top[0]} / {_top[1]}</span>"
                f" ({_top[2]:+.2f})&nbsp;&nbsp;·&nbsp;&nbsp;"
                f"Mayor diversificador: "
                f"<span style='color:{C_GREEN};font-weight:700;'>{_div[0]} / {_div[1]}</span>"
                f" ({_div[2]:+.2f})"
                f"</div>",
                unsafe_allow_html=True
            )
            st.caption("Ordenado por grupos: los activos que se mueven parecido quedan juntos, "
                       "así se ven los bloques de riesgo repetido.")
            _hi = sorted([p for p in _pairs if p[2] >= 0.80], key=lambda x: -x[2])
            if _hi:
                st.caption("⚠️ Pares muy correlacionados (≥ 0.80), casi la misma apuesta: "
                           + " · ".join(f"**{a} / {b}** ({c:.2f})" for a, b, c in _hi[:6]))

    render_concentration(hdf, returns_df, bench, st.session_state.get("rf_rate", 0.045))

    # ── Retornos normalizados ─────────────────────────────────
    section("RENDIMIENTO COMPARADO (BASE 100)")
    fig_norm = go.Figure()
    colors_list = px.colors.qualitative.Pastel + px.colors.qualitative.Bold
    for i, t in enumerate(corr_cols):
        s = prices_df[t].dropna()
        if s.empty:
            continue
        norm = s / s.iloc[0] * 100
        fig_norm.add_trace(go.Scatter(
            x=norm.index, y=norm.values,
            name=t,
            line=dict(color=colors_list[i % len(colors_list)], width=2),
            hovertemplate=f"<b>{t}</b>: %{{y:.1f}}<extra></extra>",
        ))
    fig_norm.update_layout(**PLOTLY_LAYOUT, yaxis_title="Base 100", height=400)
    show_chart(fig_norm, width="stretch", config=PLOTLY_CONFIG)

    # ── Contribución al riesgo ────────────────────────────────
    section("CONTRIBUCIÓN AL RIESGO DEL PORTAFOLIO")
    # Excluir tickers con historial insuficiente (ej. IPOs recientes)
    tickers_with_data = [
        t for t in tickers
        if t in returns_df.columns and returns_df[t].dropna().shape[0] >= 20
    ]
    excluded_rc = [t for t in tickers if t not in tickers_with_data and t in returns_df.columns]
    if excluded_rc:
        st.caption(f"Excluidos por historial insuficiente (<20 días): {', '.join(excluded_rc)}")
    if len(tickers_with_data) >= 2:
        prices_live = fetch_live_prices(tickers_with_data)
        nav = sum(
            hdf.loc[hdf["Ticker"] == t, "Shares"].sum() * prices_live.get(t, {}).get("price", 0)
            for t in tickers_with_data
        )
        weights_arr = np.array([
            hdf.loc[hdf["Ticker"] == t, "Shares"].sum() * prices_live.get(t, {}).get("price", 0) / nav
            if nav > 0 else 1 / len(tickers_with_data)
            for t in tickers_with_data
        ])

        cov = returns_df[tickers_with_data].cov().values * TRADING_DAYS
        port_vol = np.sqrt(weights_arr @ cov @ weights_arr)
        if port_vol > 0:
            marginal_rc = (cov @ weights_arr) / port_vol
            risk_contrib = weights_arr * marginal_rc / port_vol  # % del riesgo total

            df_rc = pd.DataFrame({
                "Ticker":          tickers_with_data,
                "Peso":            weights_arr * 100,
                "Contribución %":  risk_contrib * 100,
            }).sort_values("Contribución %", ascending=False)

            fig_rc = go.Figure()
            fig_rc.add_trace(go.Bar(
                x=df_rc["Ticker"], y=df_rc["Peso"],
                name="Peso Actual", marker_color=C_BLUE,
            ))
            fig_rc.add_trace(go.Bar(
                x=df_rc["Ticker"], y=df_rc["Contribución %"],
                name="Aporte al Riesgo", marker_color=C_RED,
            ))
            fig_rc.update_layout(
                **PLOTLY_LAYOUT,
                barmode="group",
                yaxis_title="% del Total",
                height=340,
                title=f"Volatilidad del portafolio: {port_vol*100:.1f}% anual",
            )
            show_chart(fig_rc, width="stretch", config=PLOTLY_CONFIG)

    # ── DCA Calculator ────────────────────────────────────────
    section("DCA CALCULATOR — APORTACIÓN PERIÓDICA")
    st.caption("Simula el efecto de agregar capital fijo de forma periódica a tu portafolio actual.")
    _dca_c1, _dca_c2, _dca_c3 = st.columns(3)
    with _dca_c1:
        _dca_amt = st.number_input("Aportación por período ($)", min_value=0.0,
                                   value=500.0, step=100.0, key="dca_amount")
    with _dca_c2:
        _dca_freq = st.selectbox("Frecuencia", ["Mensual","Quincenal","Semanal"],
                                 key="dca_freq")
    with _dca_c3:
        _dca_years = st.slider("Horizonte (años)", 1, 20, 5, key="dca_years")

    if _dca_amt > 0:
        _freq_map = {"Mensual": 12, "Quincenal": 26, "Semanal": 52}
        _periods_per_year = _freq_map[_dca_freq]
        _total_periods = _dca_years * _periods_per_year

        # Usar retorno anualizado histórico del portafolio si está disponible
        if not _port_r.empty and len(_port_r) > 20:
            _port_ann_ret = float((1 + _port_r.mean()) ** 252 - 1)
            _port_vol_ann = float(_port_r.std() * np.sqrt(252))
        else:
            _port_ann_ret = 0.08
            _port_vol_ann = 0.15
        # Media por período compuesta (1+r)^(1/n)−1; dividir r entre n sobrestimaba el crecimiento
        # (con 80 % anual, 6.7 % mensual compone a 117 %, no a 80 %)
        _r_per_period = (1 + _port_ann_ret) ** (1 / _periods_per_year) - 1
        _vol_per_period = _port_vol_ann / np.sqrt(_periods_per_year)

        # Simulación Monte Carlo (200 paths)
        _rng = np.random.default_rng(42)          # generador propio: no altera el azar del resto de la app
        _nav_now = sum(
            hdf.loc[hdf["Ticker"] == t, "Shares"].sum()
            * _prices_live_an.get(t, {}).get("price", 0)
            for t in tickers
        ) if _nav_an > 0 else 0

        _n_paths = 200
        _paths = np.zeros((_n_paths, _total_periods + 1))
        _paths[:, 0] = _nav_now
        for _i in range(1, _total_periods + 1):
            _shocks = _rng.normal(_r_per_period, _vol_per_period, _n_paths)
            _paths[:, _i] = _paths[:, _i-1] * (1 + _shocks) + _dca_amt

        _invested = _nav_now + _dca_amt * np.arange(_total_periods + 1)
        _p10  = np.percentile(_paths, 10, axis=0)
        _p50  = np.percentile(_paths, 50, axis=0)
        _p90  = np.percentile(_paths, 90, axis=0)
        _t_ax = np.arange(_total_periods + 1) / _periods_per_year

        _fig_dca = go.Figure()
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_p90, name="Optimista (P90)",
            line=dict(color=f"rgba({RGB_GREEN},0.4)", width=1, dash="dot"),
            showlegend=True))
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_p10, name="Pesimista (P10)",
            fill="tonexty", fillcolor=f"rgba({RGB_BLUE},0.07)",
            line=dict(color=f"rgba({RGB_RED},0.4)", width=1, dash="dot"),
            showlegend=True))
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_p50, name="Mediana (P50)",
            line=dict(color=C_BLUE, width=2.5)))
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_invested, name="Capital aportado",
            line=dict(color=C_MUTED, width=1.5, dash="dash")))
        _fig_dca.update_layout(
            **PLOTLY_LAYOUT, height=360,
            xaxis_title="Años", yaxis_title="Valor portafolio ($)",
            yaxis_tickprefix="$",
        )
        show_chart(_fig_dca, width="stretch", config=PLOTLY_CONFIG)

        _v50_f = _p50[-1]
        _v10_f = _p10[-1]
        _v90_f = _p90[-1]
        _tot_in = _nav_now + _dca_amt * _total_periods
        st.markdown(
            f"<div style='display:flex;gap:28px;font-family:{FONT_MONO};"
            f"font-size:0.82rem;color:{C_MUTED};margin-top:-8px;'>"
            f"<span>Capital total aportado: <b style='color:{C_TEXT};'>${_tot_in:,.0f}</b></span>"
            f"<span>Mediana a {_dca_years}A: <b style='color:{C_BLUE};'>${_v50_f:,.0f}</b></span>"
            f"<span>Rango P10–P90: <b style='color:{C_GREEN};'>${_v10_f:,.0f} – ${_v90_f:,.0f}</b></span>"
            f"</div>", unsafe_allow_html=True)

    # ── Noticias por ticker ───────────────────────────────────
    section("NOTICIAS RECIENTES")
    st.caption("Headlines de Yahoo Finance para tus posiciones actuales.")

    @st.cache_data(ttl=1800, show_spinner=False)
    def _fetch_news(ticker_list: tuple) -> dict:
        news_map = {}
        for _nt in ticker_list:
            try:
                _tk = yf.Ticker(_nt)
                _nws = _tk.news or []
                news_map[_nt] = _nws[:4]
            except Exception:
                news_map[_nt] = []
        return news_map

    _news_data = _fetch_news(tuple(tickers))
    _news_cols = st.columns(min(3, len(tickers)))
    for _ni, _nt in enumerate(tickers):
        with _news_cols[_ni % len(_news_cols)]:
            st.markdown(
                f"<div style='font-family:{FONT_MONO};font-weight:800;"
                f"font-size:0.82rem;color:{C_BLUE};margin-bottom:8px;"
                f"padding:4px 10px;background:rgba({RGB_BLUE},.08);"
                f"border-radius:6px;display:inline-block;'>{_nt}</div>",
                unsafe_allow_html=True)
            _arts = _news_data.get(_nt, [])
            if _arts:
                for _art in _arts:
                    # yfinance >=0.2.50 anida los datos en "content"
                    _c = _art.get("content", _art)
                    _title = (_c.get("title") or _art.get("title") or "Sin título")[:80]
                    _link  = (_c.get("canonicalUrl", {}).get("url")
                              or _art.get("link") or "#")
                    _pub   = (_c.get("provider", {}).get("displayName")
                              or _art.get("publisher") or "")
                    _ts    = _art.get("providerPublishTime", 0)
                    _pd_raw = _c.get("pubDate", "")
                    try:
                        if _pd_raw:
                            _fecha = _pd_raw[:10]
                        elif _ts:
                            _fecha = datetime.fromtimestamp(_ts).strftime("%d %b")
                        else:
                            _fecha = ""
                    except Exception:
                        _fecha = ""
                    st.markdown(
                        f"<div style='margin-bottom:10px;padding:8px 10px;"
                        f"background:rgba({RGB_TEXT},0.025);border-radius:8px;"
                        f"border:1px solid rgba({RGB_TEXT},0.05);'>"
                        f"<a href='{_link}' target='_blank' style='color:{C_TEXT};"
                        f"font-size:0.78rem;text-decoration:none;line-height:1.4;"
                        f"display:block;'>{_title}</a>"
                        f"<div style='font-size:0.65rem;color:{C_DIM};"
                        f"font-family:{FONT_MONO};margin-top:4px;'>"
                        f"{_pub} · {_fecha}</div>"
                        f"</div>",
                        unsafe_allow_html=True)
            else:
                st.caption("Sin noticias disponibles.")

    # ── Stress Test ───────────────────────────────────────────
    section("STRESS TEST — ESCENARIOS DE CAÍDA")
    st.caption("Simula el impacto en tu portafolio ante distintos choques de mercado.")

    _stress_presets = {
        "Corrección leve  –10%": -0.10,
        "Corrección media –20%": -0.20,
        "Bear market      –40%": -0.40,
        "Crash severo     –60%": -0.60,
    }
    _sc1, _sc2, _sc3 = st.columns([3, 1, 1])
    with _sc1:
        _st_preset = st.select_slider(
            "Escenario:", options=list(_stress_presets.keys()),
            value="Corrección media –20%", key="stress_preset",
        )
    with _sc2:
        _st_custom = st.number_input(
            "% personalizado:", min_value=-95, max_value=-1,
            value=-20, step=5, key="stress_custom_pct",
        )
    with _sc3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        _use_custom_st = st.toggle("Usar %", key="stress_use_custom")

    _shock_pct = (_st_custom / 100) if _use_custom_st else _stress_presets[_st_preset]
    _beta_adj  = st.toggle("Ajustar por Beta (más realista)", key="stress_beta_adj", value=True)

    # Obtener precios actuales y calcular impacto
    _st_prices = fetch_live_prices(tuple(sorted(tickers)))
    _st_rows = []
    _st_curr_total = 0.0
    _st_stress_total = 0.0

    # Betas desde el caché de eventos (antes: una consulta a Yahoo por acción en cada clic)
    _st_events = fetch_events_data(tuple(sorted(tickers))) if _beta_adj else {}
    for _, _row in hdf.iterrows():
        _tk = _row["Ticker"]
        _sh = float(_row.get("Shares", 0))
        _px = _st_prices.get(_tk, {}).get("price", 0)
        if _px <= 0 or _sh <= 0:
            continue
        _curr_val = _sh * _px
        _beta = 1.0
        if _beta_adj:
            try:
                _beta = float(_st_events.get(_tk, {}).get("beta") or 1.0)
                _beta = max(0.1, min(_beta, 3.0))  # clamp
            except Exception:
                _beta = 1.0
        _adj_shock = _shock_pct * _beta
        _stress_val = _curr_val * (1 + _adj_shock)
        _loss       = _stress_val - _curr_val
        _st_curr_total   += _curr_val
        _st_stress_total += _stress_val
        _st_rows.append({
            "Ticker": _tk,
            "Valor actual": _curr_val,
            "Beta": round(_beta, 2),
            "Choque adj.": f"{_adj_shock:.1%}",
            "Valor estresado": _stress_val,
            "Impacto ($)": _loss,
            "Impacto (%)": _adj_shock,
        })

    if _st_rows:
        _st_total_loss = _st_stress_total - _st_curr_total
        _st_pct_loss   = _st_total_loss / _st_curr_total if _st_curr_total else 0

        # KPIs principales
        _sk1, _sk2, _sk3 = st.columns(3)
        with _sk1:
            kpi_card("Valor actual", f"${_st_curr_total:,.2f}")
        with _sk2:
            kpi_card("Valor estresado", f"${_st_stress_total:,.2f}", accent=C_RED)
        with _sk3:
            kpi_card("Pérdida estimada", f"${_st_total_loss:,.2f}",
                     f"{_st_pct_loss:.1%}", accent=C_RED)

        # Tabla por posición
        _st_df = pd.DataFrame(_st_rows).sort_values("Impacto ($)")
        _st_html_rows = ""
        for _, _r in _st_df.iterrows():
            _imp_clr = C_RED if _r["Impacto ($)"] < 0 else C_GREEN
            _st_html_rows += (
                f"<tr style='border-bottom:1px solid rgba({RGB_TEXT},0.04);'>"
                f"<td style='padding:7px 10px;font-family:{FONT_MONO};font-size:0.8rem;"
                f"color:{C_TEXT};font-weight:600;'>{_r['Ticker']}</td>"
                f"<td style='padding:7px 10px;text-align:right;font-family:{FONT_MONO};"
                f"font-size:0.78rem;color:{C_TEXT2};'>${_r['Valor actual']:,.2f}</td>"
                f"<td style='padding:7px 10px;text-align:center;font-family:{FONT_MONO};"
                f"font-size:0.78rem;color:{C_MUTED};'>{_r['Beta']}</td>"
                f"<td style='padding:7px 10px;text-align:right;font-family:{FONT_MONO};"
                f"font-size:0.78rem;color:{_imp_clr};font-weight:600;'>{_r['Impacto ($)']:+,.2f}</td>"
                f"<td style='padding:7px 10px;text-align:right;font-family:{FONT_MONO};"
                f"font-size:0.78rem;color:{_imp_clr};'>{_r['Impacto (%)']:.1%}</td>"
                f"</tr>"
            )
        st.markdown(
            f"<table style='width:100%;border-collapse:collapse;'>"
            f"<thead><tr style='border-bottom:1px solid rgba({RGB_TEXT},0.1);'>"
            f"<th style='padding:6px 10px;text-align:left;font-size:0.65rem;color:{C_DIM};"
            f"text-transform:uppercase;font-family:{FONT_MONO};'>Ticker</th>"
            f"<th style='padding:6px 10px;text-align:right;font-size:0.65rem;color:{C_DIM};"
            f"text-transform:uppercase;font-family:{FONT_MONO};'>Valor</th>"
            f"<th style='padding:6px 10px;text-align:center;font-size:0.65rem;color:{C_DIM};"
            f"text-transform:uppercase;font-family:{FONT_MONO};'>Beta</th>"
            f"<th style='padding:6px 10px;text-align:right;font-size:0.65rem;color:{C_DIM};"
            f"text-transform:uppercase;font-family:{FONT_MONO};'>Impacto $</th>"
            f"<th style='padding:6px 10px;text-align:right;font-size:0.65rem;color:{C_DIM};"
            f"text-transform:uppercase;font-family:{FONT_MONO};'>Impacto %</th>"
            f"</tr></thead><tbody>{_st_html_rows}</tbody></table>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Sin posiciones para calcular el stress test.")

    render_historical_stress(hdf, tickers, bench, returns_df)
