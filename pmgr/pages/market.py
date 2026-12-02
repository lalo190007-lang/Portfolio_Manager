"""Página: market"""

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

from pmgr.alerts import (
    fetch_earnings_calendar,
)
from pmgr.config import (
    _MX_TZ,
    _today_mx,
)
from pmgr.data import (
    fetch_live_prices,
    fetch_pulse_data,
    fetch_range_data,
)
from pmgr.engine import (
    holdings_df,
)
from pmgr.mktcal import (
    _FOMC_DATES,
    _NYSE_EARLY_CLOSES,
    _NYSE_HOLIDAYS,
    _fmt_dia,
    _get_market_status,
    price_day_label,
)
from pmgr.storage import (
    save_portfolio,
)
from pmgr.theme import (
    C_BG,
    C_BLUE,
    C_CYAN,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_GREEN_LT,
    C_INDIGO,
    C_LINE,
    C_LINE_HI,
    C_MUTED,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_ROSE,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    RGB_CARD,
    RGB_GREEN,
    RGB_MUTED,
    RGB_RED,
    RGB_TEXT,
    _pl,
    section,
)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# MARKET OVERVIEW TAB
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def fetch_futures_quotes() -> dict:
    """Futuros del S&P 500 y Nasdaq: indican cómo abriría el mercado."""
    out = {}
    for sym, name in (("ES=F", "S&P fut"), ("NQ=F", "Nasdaq fut")):
        try:
            fi = yf.Ticker(sym).fast_info
            lp, pc = float(fi.last_price or 0), float(fi.previous_close or 0)
            if lp > 0 and pc > 0:
                out[name] = lp / pc - 1
        except Exception:
            pass
    return out


def _fmt_duration(td: pd.Timedelta) -> str:
    mins = max(0, int(td.total_seconds() // 60))
    d, rem = divmod(mins, 1440)
    h, m = divmod(rem, 60)
    if d:
        return f"{d} d {h} h"
    if h:
        return f"{h} h {m:02d} min"
    return f"{m} min"


def _fmt_hour_both(ts_et: pd.Timestamp) -> str:
    """'8:30 CDMX (9:30 NY)'."""
    mx = ts_et.tz_convert(_MX_TZ)
    return f"{mx.hour}:{mx.minute:02d} CDMX ({ts_et.hour}:{ts_et.minute:02d} NY)"


@st.fragment(run_every=60)
def render_market_bar() -> None:
    m = _get_market_status()
    now = m["now_et"]
    st_map = {
        "open":    ("ABIERTO",      C_GREEN, "63,191,143"),
        "pre":     ("PRE-MARKET",   C_GOLD, "227,178,60"),
        "post":    ("AFTER-HOURS",  C_ORANGE, "232,150,74"),
        "closed":  ("CERRADO",      C_MUTED, "143,139,130"),
        "weekend": ("FIN DE SEMANA", C_MUTED, "143,139,130"),
        "holiday": ("FERIADO",      C_RED, "226,103,74"),
    }
    label, clr, rgb = st_map[m["status"]]
    nxt = m["next_open_dt"]

    if m["status"] == "open":
        main = (f"Cierra en <b>{_fmt_duration(m['close_dt'] - now)}</b> · "
                f"{_fmt_hour_both(m['close_dt'])}")
        if m["early_close"]:
            main += f" · <span style='color:{C_ORANGE};'>cierre temprano ({m['early_close']})</span>"
    elif m["status"] == "pre":
        main = f"Abre en <b>{_fmt_duration(nxt - now)}</b> · {_fmt_hour_both(nxt)}"
    else:
        why = ""
        if m["status"] == "holiday":
            why = f"<b style='color:{C_RED};'>{m['holiday_name']}</b> · "
        elif m["status"] == "post":
            why = "Operaciones fuera de horario hasta 20:00 NY · "
        main = (f"{why}Abre <b>{_fmt_dia(nxt.date())}</b> en <b>{_fmt_duration(nxt - now)}</b>"
                f" · {_fmt_hour_both(nxt)}")

    prices_txt = ("Precios en vivo" if m["status"] == "open"
                  else f"Precios al cierre del {_fmt_dia(m['last_session'])}")

    up_h = sorted((d, n) for d, n in _NYSE_HOLIDAYS.items() if d > m["date"])[:1]
    nxt_hol = (f"Próximo feriado: <b>{up_h[0][1]}</b> · {_fmt_dia(up_h[0][0])}" if up_h else "")
    up_fomc = [d for d in _FOMC_DATES if d >= m["date"]][:1]
    fomc_txt = f"Fed (FOMC): <b>{_fmt_dia(up_fomc[0])}</b>" if up_fomc else ""

    fut_txt = ""
    if m["status"] != "open":
        fut = fetch_futures_quotes()
        fut_txt = " ".join(
            f"{k} <b style='color:{C_GREEN if v >= 0 else C_RED};'>"
            f"{'▲' if v >= 0 else '▼'}{abs(v):.2%}</b>" for k, v in fut.items())

    now_mx = now.tz_convert(_MX_TZ)
    seg = f"<span style='color:{C_LINE_HI};margin:0 10px;'>|</span>"
    # Cada segmento en su <span>: dentro de un flex, el texto suelto pierde los espacios
    parts = [f"<span>{p}</span>" for p in (main, prices_txt, fut_txt, nxt_hol, fomc_txt) if p]
    st.markdown(
        f"<div style='display:flex;align-items:center;flex-wrap:wrap;gap:6px 0;"
        f"background:rgba({rgb},0.06);border:1px solid rgba({rgb},0.25);border-radius:12px;"
        f"padding:9px 14px;margin:-6px 0 14px;font-family:{FONT_MONO};font-size:0.74rem;"
        f"color:{C_TEXT2};'>"
        f"<span style='display:inline-flex;align-items:center;gap:7px;color:{clr};font-weight:800;"
        f"letter-spacing:1px;margin-right:12px;'>"
        f"<span style='width:8px;height:8px;border-radius:50%;background:{clr};"
        f"box-shadow:0 0 8px {clr};display:inline-block;'></span>{label}</span>"
        + seg.join(parts)
        + f"<span style='margin-left:auto;color:{C_DIM};'>{now_mx.hour}:{now_mx.minute:02d} CDMX</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _market_calendar_rows(today: date, n: int = 10) -> list[tuple[date, str, str]]:
    ev = [(d, "Feriado (cerrado)", nm) for d, nm in _NYSE_HOLIDAYS.items() if d >= today]
    ev += [(d, "Cierre 13:00 NY", nm) for d, nm in _NYSE_EARLY_CLOSES.items() if d >= today]
    ev += [(d, "Fed (FOMC)", "Decisión de tasas 14:00 NY") for d in _FOMC_DATES if d >= today]
    return sorted(ev)[:n]


def tab_market_overview() -> None:
    """Vista rápida: índices + sector ETFs — estilo Market Pulse cards."""

    def _mkt_spark(spark: list, chg: float) -> str:
        if len(spark) < 4:
            return ""
        w, h = 180, 48
        lo, hi = min(spark), max(spark)
        rng = (hi - lo) if hi != lo else 1.0
        pts = " ".join(
            f"{i*(w/(len(spark)-1)):.1f},{h-(v-lo)/rng*(h-4):.1f}"
            for i, v in enumerate(spark)
        )
        clr = C_GREEN if chg >= 0 else C_RED
        fid = f"mf{abs(hash(str(round(spark[0],2))))%9999}"
        last_y = f"{h-(spark[-1]-lo)/rng*(h-4):.1f}"
        return (
            f'<svg width="100%" height="{h}" viewBox="0 0 {w} {h}" '
            f'preserveAspectRatio="none" style="display:block;margin:8px 0 4px;">'
            f'<defs><linearGradient id="{fid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0%" stop-color="{clr}" stop-opacity=".20"/>'
            f'<stop offset="100%" stop-color="{clr}" stop-opacity="0"/>'
            f'</linearGradient></defs>'
            f'<polyline points="0,{h} {pts} {w},{h}" fill="url(#{fid})" stroke="none"/>'
            f'<polyline points="{pts}" fill="none" stroke="{clr}" '
            f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{w}" cy="{last_y}" r="3" fill="{clr}" opacity=".9"/>'
            f'</svg>'
        )

    # Nombre y formato de precio para símbolos que no son acciones
    _MKT_NAMES = {"^VIX": "VIX · miedo", "^TNX": "Bono EE.UU. 10A", "DX-Y.NYB": "Dólar (DXY)",
                  "USDMXN=X": "USD/MXN", "BTC-USD": "Bitcoin"}
    _MKT_FMT = {"^VIX": "{:,.2f}", "^TNX": "{:,.2f}%", "DX-Y.NYB": "{:,.2f}",
                "USDMXN=X": "${:,.4f}", "BTC-USD": "${:,.0f}"}

    def _mkt_card(t: str, pd_: dict, spark_override: list | None = None,
                  range_chg: float | None = None, range_label: str = "") -> str:
        price = pd_.get("price", 0.0)
        price_txt = _MKT_FMT.get(t, "${:,.2f}").format(price)
        t_label = _MKT_NAMES.get(t, t)
        pv    = pd_.get("prev_close", 0.0)
        chg_p = (price - pv) / pv if pv > 0 else 0.0
        chg_o = pd_.get("change_vs_open", 0.0) or 0.0
        has_o = pd_.get("day_open", 0) > 0
        chg   = chg_p   # color = mismo cambio que el número grande
        rsi   = pd_.get("rsi14")
        sma   = pd_.get("above_sma20")
        vr    = pd_.get("vol_ratio")
        chg1w = pd_.get("change_1w")
        # spark_override: lista de precios del período seleccionado
        spark = spark_override if spark_override is not None else pd_.get("spark_prices", [])
        # Para sparkline de período usar el cambio del rango, no intraday
        spark_chg = range_chg if range_chg is not None else chg

        clr = C_GREEN if chg >= 0 else C_RED
        bg  = f"rgba({RGB_GREEN},0.04)" if chg >= 0 else f"rgba({RGB_RED},0.04)"
        brd = f"rgba({RGB_GREEN},0.15)" if chg >= 0 else f"rgba({RGB_RED},0.15)"
        pc  = C_GREEN if chg_p >= 0 else C_RED
        pa  = "▲" if chg_p >= 0 else "▼"

        spark_svg = _mkt_spark(spark, spark_chg)

        rsi_b = ""
        if rsi is not None:
            rc = C_RED if rsi>=70 else C_GREEN if rsi<=30 else C_MUTED
            rt = f"RSI {rsi:.0f} {'↑ OC' if rsi>=70 else '↓ OS' if rsi<=30 else ''}"
            rsi_b = (f"<span style='background:rgba({RGB_MUTED},.1);color:{rc};"
                     f"border:1px solid {rc}22;border-radius:5px;"
                     f"padding:1px 7px;font-size:0.65rem;font-family:{FONT_MONO};"
                     f"font-weight:700;'>{rt}</span>")

        sma_t = (f"<span style='color:{C_GREEN_LT};font-size:0.65rem;'>↑ SMA20</span>" if sma is True
                 else f"<span style='color:{C_RED};font-size:0.65rem;'>↓ SMA20</span>" if sma is False
                 else "")

        w1_t = ""
        if chg1w is not None:
            wc = C_GREEN if chg1w >= 0 else C_RED
            w1_t = (f"<span style='color:{wc};font-size:0.65rem;"
                    f"font-family:{FONT_MONO};'>1S: {chg1w:+.1%}</span>")

        vol_t = ""
        if vr is not None and (vr >= 1.5 or vr <= 0.5):
            vc = C_GOLD if vr >= 1.5 else C_MUTED
            vol_t = (f"<span style='color:{vc};font-size:0.65rem;font-family:{FONT_MONO};"
                     f"background:rgba({RGB_TEXT},0.04);border-radius:5px;"
                     f"padding:1px 6px;'>Vol ×{vr:.1f}</span>")

        open_r = ""
        if has_o:
            oc = C_GREEN if chg_o >= 0 else C_RED
            oa = "▲" if chg_o >= 0 else "▼"
            open_r = (f"<div style='font-size:0.62rem;color:{oc};font-family:{FONT_MONO};"
                      f"margin-top:1px;opacity:.8;'>{oa} {abs(chg_o):.2%} "
                      f"<span style='color:{C_DIM};font-size:.58rem;'>apertura</span></div>")

        # Cambio de período en esquina superior derecha si hay rango seleccionado
        if range_chg is not None and range_label:
            rc2 = C_GREEN if range_chg >= 0 else C_RED
            ra2 = "▲" if range_chg >= 0 else "▼"
            range_badge = (
                f'<div style="font-family:{FONT_MONO};font-size:1.3rem;font-weight:700;'
                f'color:{rc2};line-height:1;">{ra2} {abs(range_chg):.2%}</div>'
                f'<div style="font-size:0.6rem;color:{C_DIM};margin-top:1px;">{range_label}</div>'
            )
        else:
            range_badge = (
                f'<div style="font-family:{FONT_MONO};font-size:1.3rem;font-weight:700;'
                f'color:{pc};line-height:1;">{pa} {abs(chg_p):.2%}</div>'
                f'<div style="font-size:0.6rem;color:{C_DIM};margin-top:1px;">vs cierre anterior</div>'
                f'{open_r}'
            )
        return (
            f'<div class="mp-card" style="background:{bg};border:1px solid {brd};'
            f'border-radius:12px;padding:16px 18px 14px;display:flex;flex-direction:column;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;">'
            f'<div>'
            f'<div style="font-family:{FONT_MONO};font-weight:900;font-size:0.95rem;'
            f'color:{C_TEXT};line-height:1;">{t_label}</div>'
            f'<div style="font-family:{FONT_MONO};font-size:1.5rem;font-weight:700;'
            f'color:{C_TEXT};line-height:1.1;margin-top:3px;letter-spacing:-1px;">{price_txt}</div>'
            f'</div>'
            f'<div style="text-align:right;">{range_badge}</div></div>'
            f'{spark_svg}'
            f'<div style="height:1px;background:rgba({RGB_TEXT},0.05);margin:4px 0;"></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:4px;">'
            f'{rsi_b}{w1_t}{sma_t}{vol_t}</div></div>'
        )

    MARKET_GROUPS = {
        "Índices":     ["SPY", "QQQ", "IWM", "DIA"],
        "Macro":       ["^VIX", "^TNX", "DX-Y.NYB", "USDMXN=X", "BTC-USD"],
        "Renta Fija":  ["TLT", "AGG", "HYG"],
        "Commodities": ["GLD", "SLV", "USO"],
    }
    SECTOR_TICKERS = ["XLK","XLF","XLV","XLY","XLP","XLC","XLI","XLE","XLU","XLRE","XLB"]
    SECTOR_LABELS  = {
        "XLK":"Tech","XLF":"Finanzas","XLV":"Salud","XLY":"Consumo discrecional",
        "XLP":"Consumo básico","XLC":"Comunicación",
        "XLI":"Industrial","XLE":"Energía","XLU":"Utilities",
        "XLRE":"Real Estate","XLB":"Materiales",
    }
    _all_mkt = tuple(sorted(
        {t for g in MARKET_GROUPS.values() for t in g} | set(SECTOR_TICKERS)
    ))

    # ── Selector de rango ─────────────────────────────────────
    _RANGE_OPTS  = ["1D", "1M", "6M", "YTD", "1A"]
    _RANGE_LABEL = {"1D": "hoy", "1M": "1 mes", "6M": "6 meses", "YTD": "año actual", "1A": "1 año"}
    _range_sel = st.session_state.get("mkt_range", "1D")
    _rc1, _rc2, _rc3, _rc4, _rc5, _ = st.columns([1, 1, 1, 1, 1, 5])
    for _rcol, _ropt in zip([_rc1, _rc2, _rc3, _rc4, _rc5], _RANGE_OPTS):
        with _rcol:
            _is_active = (_range_sel == _ropt)
            _btn_style = (
                f"background:{C_BLUE};color:{C_TEXT};border:none;border-radius:20px;"
                f"padding:4px 14px;font-family:{FONT_MONO};font-size:0.75rem;"
                "font-weight:700;cursor:pointer;width:100%;"
            ) if _is_active else (
                f"background:rgba({RGB_TEXT},0.06);color:{C_MUTED};border:1px solid rgba({RGB_TEXT},0.1);"
                f"border-radius:20px;padding:4px 14px;font-family:{FONT_MONO};"
                "font-size:0.75rem;cursor:pointer;width:100%;"
            )
            if st.button(_ropt, key=f"_mkt_range_{_ropt}",
                         width="stretch",
                         type="primary" if _is_active else "secondary"):
                st.session_state["mkt_range"] = _ropt
                st.rerun()

    st.markdown("<div style='margin-bottom:8px;'></div>", unsafe_allow_html=True)

    with st.spinner("Cargando mercados…"):
        mkt_pulse = fetch_pulse_data(_all_mkt)

    # Datos históricos del rango si no es 1D
    _range_df    = pd.DataFrame()
    _spark_cache: dict[str, list] = {}
    _range_ret:   dict[str, float] = {}
    _rlabel = _RANGE_LABEL.get(_range_sel, "")
    if _range_sel != "1D":
        with st.spinner(f"Cargando histórico {_rlabel}…"):
            _range_df = fetch_range_data(_all_mkt, _range_sel)
        if not _range_df.empty:
            for _t in _all_mkt:
                if _t in _range_df.columns:
                    _ser = _range_df[_t].dropna()
                    if len(_ser) >= 2:
                        _spark_cache[_t] = _ser.tolist()
                        _range_ret[_t]   = float((_ser.iloc[-1] - _ser.iloc[0]) / _ser.iloc[0])

    section(f"MERCADO · {price_day_label().upper()}" if _range_sel == "1D" else f"MERCADO · {_range_sel}")
    for gname, gtickers in MARKET_GROUPS.items():
        st.markdown(
            f"<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
            f"color:{C_DIM};text-transform:uppercase;font-family:{FONT_MONO};"
            f"margin:14px 0 8px;'>{gname}</div>",
            unsafe_allow_html=True,
        )
        # Cuadrícula que se acomoda al ancho (columnas fijas encimaban precio y %)
        _cards = "".join(
            _mkt_card(_gt, mkt_pulse.get(_gt, {}),
                      spark_override=_spark_cache.get(_gt) if _range_sel != "1D" else None,
                      range_chg=_range_ret.get(_gt) if _range_sel != "1D" else None,
                      range_label=_rlabel)
            for _gt in gtickers)
        st.markdown(
            f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));"
            f"gap:12px;'>{_cards}</div>",
            unsafe_allow_html=True,
        )

    # ── Gráfica comparativa de rendimiento por período ─────────
    if _range_sel != "1D" and not _range_df.empty:
        st.markdown("<br>", unsafe_allow_html=True)
        section(f"RENDIMIENTO COMPARADO · {_range_sel}")

        # Colores por ticker (palette Apple)
        _COLORS = [C_BLUE,C_GREEN,C_PURPLE,C_GOLD,C_RED,
                   C_ORANGE,C_CYAN,C_ROSE,C_GREEN,C_INDIGO]

        # Selector de grupo a mostrar en la gráfica
        _chart_groups = {g: ts for g, ts in MARKET_GROUPS.items()}
        _chart_groups["Sectores"] = SECTOR_TICKERS
        _grp_opts = list(_chart_groups.keys())
        _grp_sel  = st.session_state.get("mkt_chart_group", "Índices")
        if _grp_sel not in _grp_opts:
            _grp_sel = _grp_opts[0]

        _gc1, _gc2, _gc3, _gc4, _gc5, _ = st.columns([1.2, 1.2, 1.2, 1.2, 1.2, 3])
        for _gcol2, _gopt in zip([_gc1, _gc2, _gc3, _gc4, _gc5], _grp_opts):
            with _gcol2:
                if st.button(_gopt, key=f"_mkt_grp_{_gopt}", width="stretch",
                             type="primary" if _grp_sel == _gopt else "secondary"):
                    st.session_state["mkt_chart_group"] = _gopt
                    st.rerun()

        _chart_tickers = _chart_groups.get(_grp_sel, [])
        _fig_rng = go.Figure()
        _ci = 0
        for _ct in _chart_tickers:
            if _ct not in _range_df.columns:
                continue
            _ser = _range_df[_ct].dropna()
            if len(_ser) < 2:
                continue
            _norm = (_ser / _ser.iloc[0] - 1) * 100  # % vs primer día
            _clr  = _COLORS[_ci % len(_COLORS)]
            _ci  += 1
            _fig_rng.add_trace(go.Scatter(
                x=_norm.index, y=_norm.values,
                name=_ct, mode="lines",
                line=dict(color=_clr, width=2),
                hovertemplate=f"<b>{_ct}</b>: %{{y:+.2f}}%<extra></extra>",
            ))
        # Línea de cero
        _fig_rng.add_hline(y=0, line_color=f"rgba({RGB_TEXT},0.15)", line_width=1)
        _fig_rng.update_layout(
            **_pl("xaxis", "yaxis"),
            height=340,
            paper_bgcolor=C_BG,
            plot_bgcolor=C_BG,
            xaxis=dict(
                gridcolor=f"rgba({RGB_TEXT},0.05)", showgrid=True,
                zerolinecolor=f"rgba({RGB_TEXT},0.08)",
                tickformat="%b %d" if _range_sel in ("1M",) else "%b '%y",
            ),
            yaxis=dict(
                gridcolor=f"rgba({RGB_TEXT},0.05)", showgrid=True,
                zerolinecolor=f"rgba({RGB_TEXT},0.08)",
                ticksuffix="%",
            ),
            legend=dict(
                bgcolor=f"rgba({RGB_CARD},0.85)", bordercolor=f"rgba({RGB_TEXT},0.08)",
                borderwidth=1, font=dict(color=C_TEXT2, size=11),
                orientation="h", y=-0.18,
            ),
        )
        st.plotly_chart(_fig_rng, width="stretch", config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)
    section("SECTORES S&P 500")
    _seccols = st.columns(3, gap="small")
    for _si, _stk in enumerate(SECTOR_TICKERS):
        _sd  = mkt_pulse.get(_stk, {})
        _sp  = _sd.get("price", 0.0)
        _spv = _sd.get("prev_close", 0.0)
        # Usar retorno del período si hay rango activo
        if _range_sel != "1D" and _stk in _range_ret:
            _sch = _range_ret[_stk]
            _sec_sub = f"<span style='color:{C_LINE};font-size:0.62rem;'> {_range_sel}</span>"
        else:
            _sch = (_sp - _spv) / _spv if _spv > 0 else 0.0
            _sec_sub = ""
        _rgb = "63,191,143" if _sch >= 0 else "226,103,74"
        _sc  = C_GREEN if _sch >= 0 else C_RED
        _sar = "▲" if _sch >= 0 else "▼"
        with _seccols[_si % 3]:
            st.markdown(
                f"<div style='background:rgba({_rgb},0.05);border:1px solid rgba({_rgb},0.18);"
                f"border-radius:10px;padding:10px 14px;margin-bottom:8px;"
                f"display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-size:0.8rem;color:{C_TEXT2};'>{SECTOR_LABELS[_stk]}"
                f"<span style='color:{C_LINE};font-size:0.7rem;'> {_stk}</span></span>"
                f"<span style='font-family:{FONT_MONO};font-weight:700;color:{_sc};'>"
                f"{_sar} {abs(_sch):.2%}{_sec_sub}</span></div>",
                unsafe_allow_html=True,
            )

    # ── Calendario: feriados, cierres tempranos, Fed y earnings propios ──
    st.markdown("<br>", unsafe_allow_html=True)
    section("CALENDARIO DEL MERCADO")
    _today_c = _today_mx()
    _cal = _market_calendar_rows(_today_c, n=12)
    _held_c = holdings_df()["Ticker"].tolist()
    if _held_c:
        for _t, _e in fetch_earnings_calendar(tuple(_held_c)).items():
            if 0 <= _e["days_away"] <= 60:
                _cal.append((pd.Timestamp(_e["date"]).date(), "Earnings", _t))
    _cal = sorted(_cal)[:14]
    _cal_clr = {"Feriado (cerrado)": C_RED, "Cierre 13:00 NY": C_ORANGE,
                "Fed (FOMC)": C_PURPLE, "Earnings": C_BLUE}
    _cal_rows = "".join(
        f"<tr style='border-bottom:1px solid rgba({RGB_TEXT},0.04);'>"
        f"<td style='padding:7px 14px 7px 0;color:{C_TEXT};white-space:nowrap;'>{_fmt_dia(d)} {d.year}</td>"
        f"<td style='padding:7px 14px;white-space:nowrap;'><span style='color:{_cal_clr.get(k, C_TEXT2)};"
        f"font-weight:700;'>{k}</span></td>"
        f"<td style='padding:7px 0;color:{C_TEXT2};'>{n} · en {(d - _today_c).days} d</td></tr>"
        for d, k, n in _cal
    )
    st.markdown(
        f"<div style='overflow-x:auto;'><table style='border-collapse:collapse;font-family:IBM Plex Mono,"
        f"monospace;font-size:0.78rem;width:100%;'>{_cal_rows}</table></div>"
        f"<div style='font-size:0.66rem;color:{C_DIM};margin-top:6px;'>Horarios NYSE: 9:30–16:00 NY "
        f"(7:30–14:00 CDMX en horario de verano de EE.UU., 8:30–15:00 en invierno). "
        f"Fechas de la Fed según su calendario publicado.</div>",
        unsafe_allow_html=True,
    )

    # ── Watchlist ──────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section("WATCHLIST")

    # Input para agregar tickers
    _wl_c1, _wl_c2 = st.columns([3, 1])
    with _wl_c1:
        _wl_new = st.text_input("Agregar ticker:", placeholder="AAPL, MSFT, GOOGL…",
                                 key="_wl_add_input", label_visibility="collapsed")
    with _wl_c2:
        if st.button("➕ Agregar", key="_wl_add_btn", width="stretch"):
            _wl_items = [t.strip().upper() for t in _wl_new.replace(",", " ").split() if t.strip()]
            _wl_curr  = st.session_state.get("watchlist", [])
            _added = 0
            for _wt in _wl_items:
                if _wt and _wt not in _wl_curr:
                    _wl_curr.append(_wt)
                    _added += 1
            st.session_state["watchlist"] = _wl_curr
            if _added:
                # Persistir en portafolio actual
                _wl_pname = st.session_state.get("portfolio_name", "")
                if _wl_pname:
                    save_portfolio(_wl_pname,
                                   st.session_state.get("transactions", []),
                                   st.session_state.get("target_weights", {}),
                                   st.session_state.get("benchmark", "SPY"))
                st.rerun()

    _watchlist = st.session_state.get("watchlist", [])

    if _watchlist:
        with st.spinner("Cargando watchlist…"):
            _wl_prices = fetch_live_prices(tuple(sorted(_watchlist)))

        _wl_cols = st.columns(min(len(_watchlist), 4))
        _to_remove = []
        for _wi, _wt in enumerate(_watchlist):
            _winf  = _wl_prices.get(_wt, {})
            _wpx   = _winf.get("price",      0.0)
            _wpv   = _winf.get("prev_close", 0.0)
            _wchg  = (_wpx - _wpv) / _wpv if _wpv > 0 else 0.0
            _wclr  = C_GREEN if _wchg >= 0 else C_RED
            _warr  = "▲" if _wchg >= 0 else "▼"
            with _wl_cols[_wi % 4]:
                st.markdown(
                    f"<div style='background:{C_BG};border:1px solid rgba({RGB_TEXT},0.08);"
                    f"border-radius:10px;padding:14px;margin-bottom:8px;'>"
                    f"<div style='font-family:{FONT_MONO};font-weight:700;"
                    f"font-size:0.88rem;color:{C_TEXT};margin-bottom:4px;'>{_wt}</div>"
                    f"<div style='font-family:{FONT_MONO};font-size:1.3rem;"
                    f"font-weight:700;color:{C_TEXT};'>${_wpx:,.2f}</div>"
                    f"<div style='font-family:{FONT_MONO};font-size:0.8rem;"
                    f"color:{_wclr};margin-top:2px;'>{_warr} {abs(_wchg):.2%}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button("✕", key=f"_wl_rm_{_wt}", width="stretch"):
                    _to_remove.append(_wt)

        if _to_remove:
            st.session_state["watchlist"] = [t for t in _watchlist if t not in _to_remove]
            _wl_pname = st.session_state.get("portfolio_name", "")
            if _wl_pname:
                save_portfolio(_wl_pname,
                               st.session_state.get("transactions", []),
                               st.session_state.get("target_weights", {}),
                               st.session_state.get("benchmark", "SPY"))
            st.rerun()
    else:
        st.markdown(
            f"<div style='background:rgba({RGB_TEXT},0.02);border:1px solid rgba({RGB_TEXT},0.06);"
            f"border-radius:12px;padding:16px;text-align:center;color:{C_LINE};"
            f"font-size:0.82rem;font-family:{FONT_MONO};'>"
            "Tu watchlist está vacía. Agrega tickers arriba para monitorearlos.</div>",
            unsafe_allow_html=True,
        )
