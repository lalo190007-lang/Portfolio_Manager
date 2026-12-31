"""Página: stock"""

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
)
from pmgr.ai import (
    _build_ai_prompt,
    _get_ai_analysis,
)
from pmgr.data import (
    fetch_stock_basic,
    fetch_stock_full,
)
from pmgr.engine import (
    holdings_df,
)
from pmgr.mktcal import (
    price_day_label,
)
from pmgr.pages.discover import (
    _analyst_badge,
    _fmt_big,
)
from pmgr.theme import (
    C_BLUE,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO_NAME,
    FONT_MONO_Q,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_BLACK,
    RGB_BLUE,
    RGB_GOLD,
    RGB_GREEN,
    RGB_RED,
    RGB_TEXT,
    kpi_card,
    money,
    section,
    show_chart,
    empty_state,
)


# ─────────────────────────────────────────────────────────────
# TAB: Análisis por Acción
# ─────────────────────────────────────────────────────────────

def tab_stock_deep_dive() -> None:
    hdf = holdings_df()
    if hdf.empty:
        empty_state("Aún no hay acciones que analizar", "Agrega una posición en Portfolio y podrás ver su análisis completo aquí.", "🧬", "Portfolio → Nueva transacción")
        return

    tickers = hdf["Ticker"].unique().tolist()

    # ── Selector ──────────────────────────────────────────────
    section("ANÁLISIS PROFUNDO POR ACCIÓN")
    col_sel, col_run, col_clr = st.columns([2, 1, 1])
    with col_sel:
        if st.session_state.get("deepdive_ticker") not in tickers:
            st.session_state.pop("deepdive_ticker", None)
        selected = st.selectbox(
            "Selecciona la acción a analizar:",
            tickers,
            key="deepdive_ticker",
        )
    with col_run:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("🔬 Analizar", type="primary",
                            width="stretch", key="deepdive_run")
    with col_clr:
        st.markdown("<br>", unsafe_allow_html=True)
        clear_btn = st.button("↻ Refrescar", width="stretch", key="deepdive_clear",
                              help="Limpia el caché y descarga datos frescos de Yahoo Finance")

    st.divider()

    # ── Cargar datos ──────────────────────────────────────────
    cache_key = f"deepdive_{selected}"
    if clear_btn:
        # Limpiar caché completo de fetch_stock_full y session_state de este ticker
        fetch_stock_full.clear()
        st.session_state.pop(cache_key, None)
        st.rerun()

    if run_btn or cache_key not in st.session_state:
        if run_btn:
            # Al hacer clic en Analizar, forzar datos frescos borrando el caché
            fetch_stock_full.clear()
            st.session_state.pop(cache_key, None)
        with st.spinner(f"Recopilando todos los datos de {selected}…"):
            try:
                d = fetch_stock_full(selected)
                st.session_state[cache_key] = d
            except Exception as e:
                # Yahoo no dio fundamentales: mostrar al menos precio y técnicos
                # (sin guardarlo en session_state, para reintentar los completos)
                try:
                    d = fetch_stock_basic(selected)
                except Exception as e2:
                    st.error(f"No se pudieron obtener datos de {selected}: {e2}. "
                             f"Espera unos minutos y presiona **🔬 Analizar** de nuevo.")
                    return
    else:
        d = st.session_state[cache_key]

    if d.get("degraded"):
        st.warning(
            f"⚠️ Yahoo Finance no entregó los fundamentales ni la opinión de analistas de "
            f"**{selected}** en este momento (suele pasar cuando limita las peticiones). "
            f"Se muestran precio y técnicos calculados del historial. "
            f"Presiona **🔬 Analizar** en unos minutos para reintentar."
        )

    if not d or not d.get("ok"):
        st.error(f"No se pudieron obtener datos: {d.get('error','desconocido') if d else 'sin datos'}")
        return

    if d.get("ccy") == "MXN":
        st.caption(f"🇲🇽 **{selected}** cotiza en pesos (MXN). Todos los precios y montos de esta página se muestran "
                   f"en **dólares** (tipo de cambio actual ≈ {float(d.get('fx') or 0):.2f} MXN por USD).")

    # Datos de la posición del usuario
    pos_row  = hdf[hdf["Ticker"] == selected]
    shares   = float(pos_row["Shares"].iloc[0])  if not pos_row.empty else 0.0
    avg_cost = float(pos_row["AvgCost"].iloc[0]) if not pos_row.empty else 0.0
    pl_usd   = (d["price"] - avg_cost) * shares
    pl_pct   = (d["price"] - avg_cost) / avg_cost if avg_cost > 0 else 0.0
    pos_val  = d["price"] * shares
    chg_color = C_GREEN if d["change_1d"] >= 0 else C_RED
    pl_color  = C_GREEN if pl_pct >= 0 else C_RED

    # ══════════════════════════════════════════════════════════
    # HEADER: nombre, precio, posición
    # ══════════════════════════════════════════════════════════
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba({RGB_BLUE},0.08),rgba({RGB_GREEN},0.06));
                border:1px solid rgba({RGB_TEXT},0.08); border-radius:20px;
                padding:24px 28px; margin-bottom:20px;">
      <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
        <div>
          <div style="font-size:2.2rem; font-weight:800; color:{C_TEXT};
                      font-family:{FONT_MONO_Q}; letter-spacing:-1px;">
            {selected}
          </div>
          <div style="font-size:1rem; color:{C_TEXT2}; margin-top:2px;">{d['name']}</div>
          <div style="font-size:0.8rem; color:{C_MUTED}; margin-top:4px;">
            {d['sector']} · {d['industry']} · {d.get('country','—')}
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:2.5rem; font-weight:800; color:{C_TEXT};
                      font-family:{FONT_MONO_Q};">${d['price']:,.2f}</div>
          <div style="font-size:1rem; color:{chg_color}; font-family:{FONT_MONO_Q};">
            {'▲' if d['change_1d']>=0 else '▼'} {abs(d['change_1d']):.2%} {price_day_label().lower()}
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs de posición ──────────────────────────────────────
    section("TU POSICIÓN")
    pc1, pc2, pc3, pc4, pc5, pc6 = st.columns(6)
    with pc1: kpi_card("Acciones",    f"{shares:.4f}")
    with pc2: kpi_card("Costo Prom.", f"${avg_cost:.2f}")
    with pc3: kpi_card("Valor",       f"${pos_val:,.2f}")
    with pc4: kpi_card("P&L ($)",     money(pl_usd, signed=True, dec=2), accent=pl_color)
    with pc5: kpi_card("P&L (%)",     f"{pl_pct:+.2%}",   accent=pl_color)
    with pc6:
        up = d.get("upside")
        kpi_card("Upside Analistas",
                 f"{up:+.1%}" if up is not None else "—",
                 accent=C_GREEN if up and up>0 else C_RED)

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # GRÁFICA TÉCNICA COMPLETA (candlestick + vol + SMA + BB)
    # ══════════════════════════════════════════════════════════
    section("GRÁFICA TÉCNICA (1 AÑO)")
    if d.get("hist_ok"):
        hist = d["hist"]
        close = hist["Close"]
        period_btn = st.radio("Período:", ["1M","3M","6M","1A"],
                              horizontal=True, key="dd_period")
        period_map = {"1M":21,"3M":63,"6M":126,"1A":len(hist)}
        n_bars = min(period_map[period_btn], len(hist))
        h = hist.iloc[-n_bars:].copy()
        cl = close.iloc[-n_bars:]

        # Indicadores
        sma20  = cl.rolling(20).mean()
        sma50  = cl.rolling(50).mean()
        bb_mid = cl.rolling(20).mean()
        bb_std = cl.rolling(20).std()
        bb_up  = bb_mid + 2*bb_std
        bb_lo  = bb_mid - 2*bb_std

        from plotly.subplots import make_subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            row_heights=[0.55, 0.22, 0.23],
            vertical_spacing=0.03,
        )

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=h.index, open=h["Open"], high=h["High"],
            low=h["Low"], close=h["Close"],
            name="Precio",
            increasing_line_color=C_GREEN,
            decreasing_line_color=C_RED,
            increasing_fillcolor=f"rgba({RGB_GREEN},0.6)",
            decreasing_fillcolor=f"rgba({RGB_RED},0.6)",
        ), row=1, col=1)

        # Bollinger Bands
        fig.add_trace(go.Scatter(x=h.index, y=bb_up.reindex(h.index),
                                  line=dict(color=f"rgba({RGB_GOLD},0.4)", width=1, dash="dot"),
                                  name="BB Upper", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=h.index, y=bb_lo.reindex(h.index),
                                  fill="tonexty", fillcolor=f"rgba({RGB_GOLD},0.04)",
                                  line=dict(color=f"rgba({RGB_GOLD},0.4)", width=1, dash="dot"),
                                  name="Bollinger Bands"), row=1, col=1)

        # SMA lines
        if len(cl) >= 20:
            fig.add_trace(go.Scatter(x=h.index, y=sma20.reindex(h.index),
                                      line=dict(color=C_BLUE, width=1.5),
                                      name="SMA 20"), row=1, col=1)
        if len(cl) >= 50:
            fig.add_trace(go.Scatter(x=h.index, y=sma50.reindex(h.index),
                                      line=dict(color=C_PURPLE, width=1.5),
                                      name="SMA 50"), row=1, col=1)

        # Costo promedio: la línea solo si cae cerca del rango visible; si no,
        # aplastaría las velas contra un extremo de la gráfica
        if avg_cost > 0:
            _lo, _hi = float(h["Low"].min()), float(h["High"].max())
            if _lo * 0.85 <= avg_cost <= _hi * 1.15:
                fig.add_hline(y=avg_cost, line_dash="dash",
                              line_color=f"rgba({RGB_GOLD},0.8)",
                              annotation_text=f"Tu costo ${avg_cost:.2f}",
                              annotation_position="top left", row=1, col=1)
            else:
                fig.add_annotation(
                    x=0.01, y=0.98, xref="x domain", yref="y domain", showarrow=False,
                    xanchor="left", yanchor="top",
                    text=f"Tu costo ${avg_cost:.2f} ({'abajo' if avg_cost < _lo else 'arriba'} del rango)",
                    font=dict(size=10, color=C_GOLD, family=FONT_MONO_NAME),
                    bgcolor=f"rgba({RGB_BLACK},0.6)", row=1, col=1)

        # RSI
        rsi_s   = rsi_wilder(cl, 14)

        fig.add_trace(go.Scatter(x=h.index, y=rsi_s.reindex(h.index),
                                  line=dict(color=C_ORANGE, width=2),
                                  name="RSI(14)"), row=2, col=1)
        fig.add_hline(y=70, line_color=f"rgba({RGB_RED},0.4)",
                      line_dash="dot", row=2, col=1)
        fig.add_hline(y=30, line_color=f"rgba({RGB_GREEN},0.4)",
                      line_dash="dot", row=2, col=1)

        # MACD
        ema12_s  = cl.ewm(span=12, adjust=False).mean()
        ema26_s  = cl.ewm(span=26, adjust=False).mean()
        macd_s   = ema12_s - ema26_s
        signal_s = macd_s.ewm(span=9, adjust=False).mean()
        hist_s   = macd_s - signal_s

        colors_macd = [C_GREEN if v >= 0 else C_RED
                       for v in hist_s.reindex(h.index).fillna(0)]
        fig.add_trace(go.Bar(x=h.index, y=hist_s.reindex(h.index),
                             marker_color=colors_macd, name="MACD Hist",
                             showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=h.index, y=macd_s.reindex(h.index),
                                  line=dict(color=C_BLUE, width=1.5),
                                  name="MACD"), row=3, col=1)
        fig.add_trace(go.Scatter(x=h.index, y=signal_s.reindex(h.index),
                                  line=dict(color=C_RED, width=1.5),
                                  name="Signal"), row=3, col=1)

        # Build layout without any keys we override, then merge overrides
        _base = {k: v for k, v in PLOTLY_LAYOUT.items()
                 if k not in ("xaxis", "yaxis", "legend")}
        fig.update_layout(
            **_base,
            height=620,
            xaxis_rangeslider_visible=False,
            yaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.04)", side="right"),
            yaxis2=dict(title="RSI",  gridcolor=f"rgba({RGB_TEXT},0.04)",
                        range=[0, 100], side="right"),
            yaxis3=dict(title="MACD", gridcolor=f"rgba({RGB_TEXT},0.04)", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        show_chart(fig, width="stretch", config=PLOTLY_CONFIG)

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # MÉTRICAS TÉCNICAS + FUNDAMENTALES + ANALISTAS
    # ══════════════════════════════════════════════════════════
    col_tech, col_fund, col_an = st.columns(3)

    with col_tech:
        section("TÉCNICO")
        price = d["price"]
        def _bar(label, val, lo, hi, fmt=".1f", good_high=True):
            if val is None: return
            norm = (val - lo) / (hi - lo) if hi != lo else 0.5
            norm = max(0, min(1, norm))
            c = C_GREEN if (norm > 0.6) == good_high else C_RED
            if 0.4 <= norm <= 0.6: c = C_GOLD
            st.markdown(
                f"<div style='margin-bottom:10px;'>"
                f"<div style='display:flex; justify-content:space-between; font-size:0.78rem;'>"
                f"<span style='color:{C_TEXT2}'>{label}</span>"
                f"<span style='color:{C_TEXT}; font-family:var(--mono)'>{val:{fmt}}</span></div>"
                f"<div style='background:rgba({RGB_TEXT},0.05); border-radius:4px; height:6px; margin-top:3px;'>"
                f"<div style='width:{norm*100:.0f}%; background:{c}; height:6px; border-radius:4px;'></div></div>"
                f"</div>", unsafe_allow_html=True)

        _bar("RSI (14)",  d.get("rsi"), 0, 100, ".1f",  good_high=False)
        _bar("Vol relativo", d.get("vol_ratio"), 0, 3, ".2f", good_high=True)
        _bar("BB %B",     d.get("bb_pct"), 0, 1, ".2f", good_high=False)

        st.markdown(f"""
        <div style='font-family:var(--mono); font-size:0.82rem; line-height:2.0;'>
        <span style='color:{C_MUTED}'>SMA 20</span>&emsp;
        <span style='color:{C_GREEN if d.get("sma20") and price>d.get("sma20",0) else C_RED}'>
        ${d.get("sma20",0):.2f} {"▲" if d.get("sma20") and price>d.get("sma20",0) else "▼"}</span><br>
        <span style='color:{C_MUTED}'>SMA 50</span>&emsp;
        <span style='color:{C_GREEN if d.get("sma50") and price>d.get("sma50",0) else C_RED}'>
        ${d.get("sma50",0) or 0:.2f} {"▲" if d.get("sma50") and price>d.get("sma50",0) else "▼"}</span><br>
        <span style='color:{C_MUTED}'>SMA 200</span>&emsp;
        <span style='color:{C_GREEN if d.get("sma200") and price>d.get("sma200",0) else C_RED}'>
        ${d.get("sma200",0) or 0:.2f} {"▲" if d.get("sma200") and price>d.get("sma200",0) else "▼"}</span><br>
        <span style='color:{C_MUTED}'>MACD hist</span>&emsp;
        <span style='color:{C_GREEN if (d.get("macd_hist") or 0)>0 else C_RED}'>
        {d.get("macd_hist",0) or 0:+.3f}</span><br>
        <span style='color:{C_MUTED}'>52S Máx</span>&emsp;
        <span style='color:{C_TEXT}'>${d.get("wk52_high",0):.2f}
        ({d.get("from_ath",0)*100:+.1f}%)</span><br>
        <span style='color:{C_MUTED}'>52S Mín</span>&emsp;
        <span style='color:{C_TEXT}'>${d.get("wk52_low",0):.2f}
        ({d.get("from_atl",0)*100:+.1f}%)</span><br>
        <span style='color:{C_MUTED}'>Beta</span>&emsp;
        <span style='color:{C_TEXT}'>{d.get("beta") or "N/D"}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"<br><b style='color:{C_TEXT2}; font-size:0.78rem;'>RETORNOS</b>", unsafe_allow_html=True)
        for label, key in [("1 Semana","ret_1w"),("1 Mes","ret_1m"),
                            ("3 Meses","ret_3m"),("6 Meses","ret_6m"),("1 Año","ret_1y")]:
            v = d.get(key)
            if v is not None:
                c = C_GREEN if v >= 0 else C_RED
                st.markdown(
                    f"<span style='font-family:var(--mono);font-size:0.82rem;"
                    f"color:{C_MUTED}'>{label}</span>&emsp;"
                    f"<span style='color:{c};font-weight:700;font-family:var(--mono)'>"
                    f"{v:+.2%}</span><br>", unsafe_allow_html=True)

    with col_fund:
        section("FUNDAMENTAL")
        def _row(label, val, fmt=".2f", is_pct=False, good_high=True):
            if val is None: return
            c = C_TEXT2
            try:
                if is_pct:
                    c = C_GREEN if (val > 0) == good_high else C_RED
                    disp = f"{val:.1%}"
                else:
                    disp = f"{val:{fmt}}"
            except Exception:
                disp = str(val)
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"font-size:0.82rem;margin-bottom:6px;border-bottom:1px solid "
                f"rgba({RGB_TEXT},0.04);padding-bottom:6px;'>"
                f"<span style='color:{C_MUTED}'>{label}</span>"
                f"<span style='color:{c};font-family:var(--mono);font-weight:600'>{disp}</span>"
                f"</div>", unsafe_allow_html=True)

        def _big_row(label, val):
            disp = _fmt_big(val) if val else "—"
            _row(label, 1, fmt="", is_pct=False)  # dummy to trigger
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"font-size:0.82rem;margin-bottom:6px;border-bottom:1px solid "
                f"rgba({RGB_TEXT},0.04);padding-bottom:6px;'>"
                f"<span style='color:{C_MUTED}'>{label}</span>"
                f"<span style='color:{C_TEXT};font-family:var(--mono)'>{disp}</span>"
                f"</div>", unsafe_allow_html=True)

        st.markdown(f"<span style='color:{C_MUTED};font-size:0.72rem;'>VALUACIÓN</span>", unsafe_allow_html=True)
        _row("P/E trailing",  d.get("pe"),         ".1f")
        _row("P/E forward",   d.get("forward_pe"), ".1f")
        _row("PEG",           d.get("peg"),         ".2f")
        _row("EV/EBITDA",     d.get("ev_ebitda"),  ".1f")
        _row("P/Book",        d.get("pb"),          ".2f")
        _row("P/Sales",       d.get("ps"),          ".2f")
        st.markdown(f"<br><span style='color:{C_MUTED};font-size:0.72rem;'>RENTABILIDAD</span>", unsafe_allow_html=True)
        _row("ROE",           d.get("roe"),          ".1%", True, True)
        _row("ROA",           d.get("roa"),          ".1%", True, True)
        _row("Margen Bruto",  d.get("gross_margin"), ".1%", True, True)
        _row("Margen Neto",   d.get("profit_margin"),".1%", True, True)
        _row("Margen Op.",    d.get("op_margin"),    ".1%", True, True)
        st.markdown(f"<br><span style='color:{C_MUTED};font-size:0.72rem;'>CRECIMIENTO</span>", unsafe_allow_html=True)
        _row("Crec. Ingresos",  d.get("rev_growth"),   ".1%", True, True)
        _row("Crec. Ganancias", d.get("earn_growth"),  ".1%", True, True)
        _row("Crec. Gan. QoQ",  d.get("earn_qgrowth"), ".1%", True, True)
        st.markdown(f"<br><span style='color:{C_MUTED};font-size:0.72rem;'>SALUD FINANCIERA</span>", unsafe_allow_html=True)
        _row("Deuda/Capital",   d.get("debt_equity"),   ".1f")
        _row("Current Ratio",   d.get("current_ratio"), ".2f")
        _row("Quick Ratio",     d.get("quick_ratio"),   ".2f")
        _row("Dividendo",       d.get("dividend_yield"),".2%", True, True)
        st.markdown(f"<br><span style='color:{C_MUTED};font-size:0.72rem;'>TAMAÑO</span>", unsafe_allow_html=True)
        for lbl, v in [("Market Cap",d.get("mktcap")),("EBITDA",d.get("ebitda")),
                       ("Revenue",d.get("revenue")),("FCF",d.get("fcf")),
                       ("Cash",d.get("cash")),("Deuda Total",d.get("total_debt"))]:
            if v:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"font-size:0.82rem;margin-bottom:6px;border-bottom:1px solid "
                    f"rgba({RGB_TEXT},0.04);padding-bottom:6px;'>"
                    f"<span style='color:{C_MUTED}'>{lbl}</span>"
                    f"<span style='color:{C_TEXT};font-family:var(--mono)'>{_fmt_big(v)}</span>"
                    f"</div>", unsafe_allow_html=True)

    with col_an:
        section("ANALISTAS & EVENTOS")
        emoji_k, label_k, color_k = _analyst_badge(d.get("analyst_key",""))
        st.markdown(f"""
        <div style='background:rgba({RGB_TEXT},0.04); border-radius:10px;
                    padding:16px; margin-bottom:16px; text-align:center;'>
          <div style='font-size:2rem;'>{emoji_k}</div>
          <div style='font-size:1.2rem; font-weight:700; color:{color_k};
                      font-family:var(--mono); margin-top:6px;'>{label_k}</div>
          <div style='font-size:0.8rem; color:{C_MUTED}; margin-top:4px;'>
            {d['n_analysts']} analistas</div>
        </div>
        """, unsafe_allow_html=True)

        # Price target vs actual
        if d.get("target_mean"):
            tm, tl, th = d["target_mean"], d.get("target_low",0), d.get("target_high",0)
            up = d.get("upside", 0) or 0
            c_up = C_GREEN if up > 0 else C_RED
            st.markdown(f"""
            <div style='font-family:var(--mono); font-size:0.83rem; line-height:2.0;'>
            <span style='color:{C_MUTED}'>Precio obj. medio</span>&emsp;
            <b style='color:{C_TEXT}'>${tm:.2f}</b>
            <span style='color:{c_up}; font-size:0.78rem;'> ({up:+.1%})</span><br>
            <span style='color:{C_MUTED}'>Rango objetivo</span>&emsp;
            <span style='color:{C_TEXT}'>${tl:.2f} – ${th:.2f}</span>
            </div>
            """, unsafe_allow_html=True)

        # Buy/Hold/Sell bar
        total_an = d["buy"] + d["hold"] + d["sell"]
        if total_an > 0:
            bpct = d["buy"]/total_an; hpct = d["hold"]/total_an; spct = d["sell"]/total_an
            st.markdown(
                f'<div style="display:flex; height:12px; border-radius:6px; overflow:hidden; margin:12px 0;">'
                f'<div style="width:{bpct*100:.0f}%; background:{C_GREEN};"></div>'
                f'<div style="width:{hpct*100:.0f}%; background:{C_GOLD};"></div>'
                f'<div style="width:{spct*100:.0f}%; background:{C_RED};"></div></div>'
                f'<div style="font-size:0.72rem; color:{C_MUTED}; font-family:var(--mono);">'
                f'🟢 {d["buy"]} &nbsp; 🟡 {d["hold"]} &nbsp; 🔴 {d["sell"]}</div>',
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)
        # Eventos
        st.markdown(f"<span style='color:{C_MUTED};font-size:0.72rem;font-weight:600;'>PRÓXIMOS EVENTOS</span>", unsafe_allow_html=True)
        earn_d = d.get("next_earn_date")
        div_d  = d.get("ex_div_date")
        if earn_d:
            st.markdown(f"📅 **Earnings:** `{earn_d}`")
        else:
            st.markdown("📅 **Earnings:** fecha no disponible")
        if div_d:
            st.markdown(f"💰 **Ex-Dividendo:** `{div_d}`")

        st.markdown("<br>", unsafe_allow_html=True)
        # Noticias
        st.markdown(f"<span style='color:{C_MUTED};font-size:0.72rem;font-weight:600;'>NOTICIAS RECIENTES</span>", unsafe_allow_html=True)
        for n in d.get("news", [])[:6]:
            if n["title"]:
                age_s = f" *{n['age']}*" if n.get("age") else ""
                pub_s = f" — {n['publisher']}" if n.get("publisher") else ""
                link  = n.get("link","")
                txt   = n['title'][:65] + ("…" if len(n['title'])>65 else "")
                if link:
                    st.markdown(f"• [{txt}]({link}){pub_s}{age_s}")
                else:
                    st.markdown(f"• {txt}{pub_s}{age_s}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # ANÁLISIS NARRATIVO (IA)
    # ══════════════════════════════════════════════════════════
    section("🤖 ANÁLISIS NARRATIVO (IA)")
    st.caption(
        "Claude analiza todos los datos anteriores y genera un diagnóstico "
        "en lenguaje claro sobre qué está pasando con esta acción."
    )

    ai_key   = f"ai_analysis_{selected}"
    gen_btn  = st.button("✨ Generar Análisis con IA", type="primary",
                          key=f"gen_ai_{selected}")

    if gen_btn or ai_key in st.session_state:
        if gen_btn or ai_key not in st.session_state:
            with st.spinner("Claude está analizando la acción… (15–30 segundos)"):
                prompt = _build_ai_prompt(d, avg_cost, shares)
                analysis_text = _get_ai_analysis(prompt, selected)
            st.session_state[ai_key] = analysis_text

        analysis = st.session_state[ai_key]
        # Markdown nativo (envuelto en un <div> los títulos ## salían como texto) y
        # "$" escapado: dos montos en la misma línea se interpretaban como fórmula LaTeX
        with st.container(border=True):
            st.markdown(analysis.replace("$", "\\$"))

        if st.button("🔄 Regenerar análisis", key=f"regen_{selected}", type="secondary"):
            if ai_key in st.session_state:
                del st.session_state[ai_key]
            st.rerun()
    else:
        st.info("Presiona **Generar Análisis con IA** para obtener el diagnóstico narrativo de esta acción.")
