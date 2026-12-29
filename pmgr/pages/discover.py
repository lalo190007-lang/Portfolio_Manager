"""Página: discover"""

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
    ret_n,
)
from pmgr.config import (
    _today_dt,
    is_mxn_ticker,
)
from pmgr.data import (
    UNIVERSE,
    _parse_news,
    fx_now,
)
from pmgr.engine import (
    holdings_df,
)
from pmgr.mktcal import (
    price_day_label,
)
from pmgr.theme import (
    C_BLUE,
    C_GOLD,
    C_GREEN,
    C_GREEN_LT,
    C_MUTED,
    C_ORANGE,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    FONT_MONO_Q,
    RGB_BLUE,
    RGB_CARD,
    RGB_TEXT,
    section,
)


# ─────────────────────────────────────────────────────────────
# TAB 4: PERFORMANCE VS BENCHMARK
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# DEEP ANALYSIS ENGINE
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_deep_analysis(ticker: str) -> dict:
    """
    Análisis completo de un activo:
      · Fundamentales: EBITDA, EV/EBITDA, ratios clave
      · Consenso de analistas: buy/hold/sell, precio objetivo
      · Noticias recientes (últimas 5)
      · Histórico: retornos 1M/3M/6M/1Y, volatilidad, Sharpe, max DD
    """
    out = {
        "ticker": ticker, "name": ticker, "sector": "—", "industry": "—",
        "currency": "USD", "price": 0.0, "change_1d": 0.0,
        # Valuación
        "pe":  None, "forward_pe": None, "peg": None,
        "ev_ebitda": None, "pb": None, "ps": None,
        # Calidad
        "roe": None, "roa": None, "profit_margin": None,
        "op_margin": None, "rev_growth": None, "earn_growth": None,
        "ebitda": None, "fcf": None,
        # Salud financiera
        "debt_equity": None, "current_ratio": None,
        # Analistas
        "analyst_key": None, "n_analysts": 0,
        "target_mean": None, "target_high": None, "target_low": None,
        "upside": None,
        "buy": 0, "hold": 0, "sell": 0,
        # Noticias
        "news": [],
        # Histórico
        "ret_1m": None, "ret_3m": None, "ret_6m": None, "ret_1y": None,
        "vol_1y": None, "sharpe_1y": None, "max_dd_1y": None,
        # Scores
        "score_fund": 50, "score_analyst": 50, "score_hist": 50, "score_total": 50,
        "ok": False, "error": None,
    }

    try:
        tk   = yf.Ticker(ticker)
        info = tk.info or {}

        # ── Identidad y precio ───────────────────────────────
        out["name"]      = info.get("longName") or info.get("shortName") or ticker
        out["sector"]    = info.get("sector",   "—")
        out["industry"]  = info.get("industry", "—")
        out["currency"]  = info.get("currency", "USD")
        # Los .MX cotizan en pesos: el precio y los objetivos se muestran en dólares (sin TC, la tarjeta falla
        # con aviso en vez de mostrar pesos como si fueran dólares)
        _k = 1.0
        if is_mxn_ticker(ticker):
            _fx = fx_now()
            if not _fx:
                raise RuntimeError("Sin tipo de cambio USD/MXN para mostrar un ticker .MX en dólares")
            _k = 1.0 / _fx
            out["currency"] = "MXN → USD"
        out["price"]     = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0) * _k
        prev = float(info.get("regularMarketPreviousClose") or info.get("previousClose") or 0) * _k
        out["change_1d"] = (out["price"] - prev) / prev if prev > 0 else 0.0

        # ── Valuación ────────────────────────────────────────
        def _f(key): return round(float(v), 2) if (v := info.get(key)) is not None else None

        out["pe"]         = _f("trailingPE")
        out["forward_pe"] = _f("forwardPE")
        out["peg"]        = _f("pegRatio")
        out["ev_ebitda"]  = _f("enterpriseToEbitda")
        out["pb"]         = _f("priceToBook")
        out["ps"]         = _f("priceToSalesTrailing12Months")

        # ── Calidad / Rentabilidad ───────────────────────────
        out["roe"]          = _f("returnOnEquity")
        out["roa"]          = _f("returnOnAssets")
        out["profit_margin"]= _f("profitMargins")
        out["op_margin"]    = _f("operatingMargins")
        out["rev_growth"]   = _f("revenueGrowth")
        out["earn_growth"]  = _f("earningsGrowth")
        ebitda = info.get("ebitda")
        fcf    = info.get("freeCashflow")
        out["ebitda"] = int(ebitda) if ebitda else None
        out["fcf"]    = int(fcf)    if fcf    else None

        # ── Salud financiera ─────────────────────────────────
        out["debt_equity"]  = _f("debtToEquity")
        out["current_ratio"]= _f("currentRatio")

        # ── Consenso analistas ───────────────────────────────
        out["analyst_key"] = info.get("recommendationKey", "—")
        out["n_analysts"]  = int(info.get("numberOfAnalystOpinions") or 0)
        out["target_mean"] = _f("targetMeanPrice")
        out["target_high"] = _f("targetHighPrice")
        out["target_low"]  = _f("targetLowPrice")
        if _k != 1.0:
            for _tk in ("target_mean", "target_high", "target_low"):
                if out[_tk] is not None:
                    out[_tk] = round(out[_tk] * _k, 2)
        if out["target_mean"] and out["price"] > 0:
            out["upside"] = (out["target_mean"] - out["price"]) / out["price"]

        # Buy / Hold / Sell counts desde recommendations_summary
        try:
            rec = tk.recommendations
            if rec is not None and not rec.empty:
                # Tomar últimos 3 meses
                last = rec.tail(3)
                for col in last.columns:
                    cl = col.lower()
                    if "strong buy" in cl or "strongbuy" in cl:
                        out["buy"]  += int(last[col].sum())
                    elif "buy" in cl:
                        out["buy"]  += int(last[col].sum())
                    elif "hold" in cl or "neutral" in cl:
                        out["hold"] += int(last[col].sum())
                    elif "sell" in cl or "underperform" in cl:
                        out["sell"] += int(last[col].sum())
        except Exception:
            pass

        # ── Noticias ─────────────────────────────────────────
        try:
            out["news"] = _parse_news(tk.news or [], 5)
        except Exception:
            pass

        # ── Histórico 1 año ───────────────────────────────────
        try:
            hist = tk.history(period="1y", auto_adjust=True)
            if not hist.empty and len(hist) > 20:
                prices = hist["Close"]
                rets   = prices.pct_change().dropna()

                def _ret(days):
                    r_ = ret_n(prices, days)
                    return round(r_ * 100, 2) if r_ is not None else None

                out["ret_1m"]  = _ret(21)
                out["ret_3m"]  = _ret(63)
                out["ret_6m"]  = _ret(126)
                out["ret_1y"]  = _ret(252)
                vol = rets.std() * np.sqrt(252)
                out["vol_1y"]  = round(float(vol) * 100, 2)
                ann_ret = (prices.iloc[-1] / prices.iloc[0]) ** (252 / len(prices)) - 1
                out["sharpe_1y"] = round((ann_ret - 0.045) / float(vol), 2) if vol > 0 else None
                peak   = prices.cummax()
                dd     = (prices - peak) / peak
                out["max_dd_1y"] = round(float(dd.min()) * 100, 2)
        except Exception:
            pass

        # ── Scores ────────────────────────────────────────────
        out["score_fund"]     = _score_fundamental(out)
        out["score_analyst"]  = _score_analyst(out)
        out["score_hist"]     = _score_historical(out)
        out["score_total"]    = round(
            out["score_fund"]    * 0.40 +
            out["score_analyst"] * 0.35 +
            out["score_hist"]    * 0.25
        )
        out["ok"] = True

    except Exception as e:
        out["error"] = str(e)

    return out


def _score_fundamental(d: dict) -> int:
    s = 50
    # P/E
    pe = d.get("pe")
    if pe:
        if   0 < pe < 12:  s += 18
        elif 12 <= pe < 20: s += 10
        elif 20 <= pe < 30: s += 3
        elif pe > 50:       s -= 12
    # Forward P/E mejor que trailing = expectativa positiva
    fpe = d.get("forward_pe")
    if pe and fpe and fpe < pe:
        s += 5
    # PEG
    peg = d.get("peg")
    if peg:
        if   0 < peg < 1:   s += 12
        elif 1 <= peg < 2:  s += 4
        elif peg > 3:        s -= 8
    # EV/EBITDA
    ev = d.get("ev_ebitda")
    if ev:
        if   0 < ev < 10:  s += 10
        elif 10 <= ev < 20: s += 3
        elif ev > 30:        s -= 8
    # ROE
    roe = d.get("roe")
    if roe:
        if   roe > 0.30:  s += 14
        elif roe > 0.15:  s += 7
        elif roe < 0:     s -= 12
    # Margen
    mg = d.get("profit_margin")
    if mg:
        if   mg > 0.25:  s += 10
        elif mg > 0.10:  s += 4
        elif mg < 0.02:  s -= 6
    # Crecimiento ingresos
    rg = d.get("rev_growth")
    if rg:
        if   rg > 0.20:  s += 12
        elif rg > 0.08:  s += 5
        elif rg < 0:     s -= 10
    # Deuda
    de = d.get("debt_equity")
    if de:
        if   de < 30:   s += 6
        elif de < 80:   s += 2
        elif de > 200:  s -= 10
    return max(0, min(100, s))


def _score_analyst(d: dict) -> int:
    s = 50
    # Recomendación clave
    key = (d.get("analyst_key") or "").lower()
    if   "strong_buy" in key or "strongbuy" in key: s += 30
    elif "buy"        in key:                        s += 18
    elif "hold"       in key or "neutral" in key:    s +=  0
    elif "underperform" in key or "sell" in key:     s -= 20
    # Upside vs precio objetivo
    up = d.get("upside")
    if up is not None:
        if   up > 0.30:  s += 20
        elif up > 0.15:  s += 12
        elif up > 0.05:  s +=  5
        elif up < -0.15: s -= 18
        elif up < -0.05: s -= 10
    # Consenso buy/hold/sell
    total = d["buy"] + d["hold"] + d["sell"]
    if total > 0:
        buy_pct = d["buy"] / total
        if   buy_pct > 0.75: s += 10
        elif buy_pct > 0.50: s +=  4
        elif buy_pct < 0.25: s -= 10
    return max(0, min(100, s))


def _score_historical(d: dict) -> int:
    s = 50
    r1y = d.get("ret_1y")
    if r1y is not None:
        if   r1y > 40:  s += 18
        elif r1y > 15:  s += 10
        elif r1y > 0:   s +=  3
        elif r1y < -20: s -= 15
        elif r1y < -5:  s -=  7
    sh = d.get("sharpe_1y")
    if sh is not None:
        if   sh > 2.0:  s += 15
        elif sh > 1.0:  s +=  8
        elif sh > 0.5:  s +=  2
        elif sh < 0:    s -= 12
    vol = d.get("vol_1y")
    if vol is not None:
        if   vol < 20:  s += 8
        elif vol < 35:  s += 3
        elif vol > 60:  s -= 8
    r3m = d.get("ret_3m")
    if r3m is not None:
        if   r3m > 15:  s += 8
        elif r3m > 5:   s += 3
        elif r3m < -10: s -= 8
    return max(0, min(100, s))


def _fmt_big(n) -> str:
    """Formatea números grandes: 45_000_000_000 → '$45.0B'"""
    if n is None: return "—"
    if abs(n) >= 1e12: return f"${n/1e12:.1f}T"
    if abs(n) >= 1e9:  return f"${n/1e9:.1f}B"
    if abs(n) >= 1e6:  return f"${n/1e6:.1f}M"
    return f"${n:,.0f}"


def _analyst_badge(key: str) -> str:
    k = (key or "").lower()
    if "strong_buy" in k or "strongbuy" in k:
        return ("🟢", "STRONG BUY",  C_GREEN)
    elif "buy" in k:
        return ("🟢", "BUY",         C_GREEN_LT)
    elif "hold" in k or "neutral" in k:
        return ("🟡", "HOLD",        C_GOLD)
    elif "underperform" in k:
        return ("🔴", "UNDERPERFORM",C_ORANGE)
    elif "sell" in k:
        return ("🔴", "SELL",        C_RED)
    return ("⚪", "—", C_MUTED)


def _score_color(s: int) -> str:
    if s >= 70: return C_GREEN
    if s >= 50: return C_GOLD
    return C_RED


def _render_candidate_card(d: dict, idx: int) -> None:
    """Renderiza una tarjeta de candidato con análisis completo."""
    is_selected = set(_opt_extra_list())
    selected    = d["ticker"] in is_selected
    border_c    = C_GREEN if selected else f"rgba({RGB_TEXT},0.07)"
    score_c     = _score_color(d["score_total"])
    emoji_k, label_k, color_k = _analyst_badge(d.get("analyst_key",""))
    chg_color   = C_GREEN if d["change_1d"] >= 0 else C_RED
    chg_sign    = "▲" if d["change_1d"] >= 0 else "▼"

    st.markdown(f"""
    <div style="background:rgba({RGB_CARD},0.9); border:1.5px solid {border_c};
                border-radius:12px; padding:20px 22px; margin-bottom:18px;
                transition: border-color 0.2s;">

      <!-- HEADER -->
      <div style="display:flex; align-items:flex-start; justify-content:space-between;
                  margin-bottom:14px;">
        <div>
          <span style="font-size:1.4rem; font-weight:800; color:{C_TEXT};
                       font-family:{FONT_MONO_Q}; letter-spacing:-0.5px;">
            {d['ticker']}
          </span>
          <span style="font-size:0.8rem; color:{C_TEXT2}; margin-left:10px;">
            {d['name'][:35]}{"…" if len(d['name'])>35 else ""}
          </span><br>
          <span style="font-size:0.75rem; color:{C_MUTED};">{d['sector']} · {d['industry'][:30]}</span>
        </div>
        <div style="text-align:right;">
          <div style="font-size:1.3rem; font-weight:700; color:{C_TEXT};
                      font-family:{FONT_MONO_Q};">${d['price']:,.2f}</div>
          <div style="font-size:0.85rem; color:{chg_color}; font-family:{FONT_MONO_Q};">
            {chg_sign} {abs(d['change_1d']):.2%} {price_day_label().lower()}
          </div>
        </div>
      </div>

      <!-- SCORES -->
      <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px;
                  margin-bottom:16px;">
        <div style="background:rgba({RGB_TEXT},0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:{C_MUTED}; text-transform:uppercase;
                      font-family:{FONT_MONO_Q}; margin-bottom:3px;">Score Total</div>
          <div style="font-size:1.4rem; font-weight:800; color:{score_c};
                      font-family:{FONT_MONO_Q};">{d['score_total']}</div>
        </div>
        <div style="background:rgba({RGB_TEXT},0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:{C_MUTED}; text-transform:uppercase;
                      font-family:{FONT_MONO_Q}; margin-bottom:3px;">Fundamental</div>
          <div style="font-size:1.2rem; font-weight:700; color:{_score_color(d['score_fund'])};
                      font-family:{FONT_MONO_Q};">{d['score_fund']}</div>
        </div>
        <div style="background:rgba({RGB_TEXT},0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:{C_MUTED}; text-transform:uppercase;
                      font-family:{FONT_MONO_Q}; margin-bottom:3px;">Analistas</div>
          <div style="font-size:1.2rem; font-weight:700; color:{_score_color(d['score_analyst'])};
                      font-family:{FONT_MONO_Q};">{d['score_analyst']}</div>
        </div>
        <div style="background:rgba({RGB_TEXT},0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:{C_MUTED}; text-transform:uppercase;
                      font-family:{FONT_MONO_Q}; margin-bottom:3px;">Histórico</div>
          <div style="font-size:1.2rem; font-weight:700; color:{_score_color(d['score_hist'])};
                      font-family:{FONT_MONO_Q};">{d['score_hist']}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Detalles en expander ──────────────────────────────────
    with st.expander(f"Ver análisis completo de {d['ticker']}"):
        col_f, col_a, col_h = st.columns(3)

        # Fundamentales
        with col_f:
            st.markdown("**📊 Fundamentales**")
            metrics = [
                ("P/E",           d["pe"],           "{:.1f}"),
                ("P/E Forward",   d["forward_pe"],   "{:.1f}"),
                ("PEG",           d["peg"],           "{:.2f}"),
                ("EV/EBITDA",     d["ev_ebitda"],    "{:.1f}"),
                ("P/Book",        d["pb"],            "{:.2f}"),
                ("ROE",           d["roe"],           "{:.1%}" if d["roe"] else "{:.2f}"),
                ("Margen Neto",   d["profit_margin"],"{:.1%}" if d["profit_margin"] else "{:.2f}"),
                ("Crec. Ingresos",d["rev_growth"],   "{:.1%}" if d["rev_growth"] else "{:.2f}"),
                ("Deuda/Capital", d["debt_equity"],  "{:.1f}"),
                ("EBITDA",        None, ""),
                ("Free Cash Flow",None, ""),
            ]
            # Reemplazar EBITDA y FCF con formato big
            rows_f = []
            for label, val, fmt in metrics[:-2]:
                if val is not None:
                    try:
                        if "%" in fmt:
                            disp = fmt.format(val)
                        else:
                            disp = fmt.format(val)
                    except Exception:
                        disp = str(val)
                    rows_f.append(f"- **{label}**: `{disp}`")
            rows_f.append(f"- **EBITDA**: `{_fmt_big(d['ebitda'])}`")
            rows_f.append(f"- **Free Cash Flow**: `{_fmt_big(d['fcf'])}`")
            st.markdown("\n".join(rows_f))

        # Analistas
        with col_a:
            st.markdown("**🎯 Consenso Analistas**")
            total_an = d["buy"] + d["hold"] + d["sell"]
            st.markdown(f"""
- **Recomendación**: <span style="color:{color_k}; font-weight:700;">{emoji_k} {label_k}</span>
- **N° analistas**: `{d['n_analysts']}`
- **Precio objetivo**: `${d['target_mean'] or '—'}`
- **Rango**: `${d['target_low'] or '—'}` – `${d['target_high'] or '—'}`
- **Upside**: `{f"{d['upside']:+.1%}" if d['upside'] is not None else '—'}`
""", unsafe_allow_html=True)
            if total_an > 0:
                buy_w  = int(d["buy"]  / total_an * 100)
                hold_w = int(d["hold"] / total_an * 100)
                sell_w = 100 - buy_w - hold_w
                st.markdown(
                    f'<div style="display:flex; height:10px; border-radius:5px; overflow:hidden; margin-top:8px;">'
                    f'<div style="width:{buy_w}%;  background:{C_GREEN};"></div>'
                    f'<div style="width:{hold_w}%; background:{C_GOLD};"></div>'
                    f'<div style="width:{sell_w}%; background:{C_RED};"></div>'
                    f'</div>'
                    f'<div style="font-size:0.72rem; color:{C_MUTED}; margin-top:4px; font-family:var(--mono);">'
                    f'🟢 {d["buy"]} compra &nbsp; 🟡 {d["hold"]} mantener &nbsp; 🔴 {d["sell"]} vender'
                    f'</div>', unsafe_allow_html=True
                )
            # Noticias
            if d["news"]:
                st.markdown("**📰 Noticias recientes**")
                for n in d["news"]:
                    if n["title"]:
                        age_str = f" · *{n['age']}*" if n["age"] else ""
                        pub_str = f" — {n['publisher']}" if n["publisher"] else ""
                        link    = n.get("link","")
                        if link:
                            st.markdown(f"- [{n['title'][:70]}]({link}){pub_str}{age_str}")
                        else:
                            st.markdown(f"- {n['title'][:70]}{pub_str}{age_str}")

        # Histórico
        with col_h:
            st.markdown("**📈 Rendimiento Histórico**")
            def _ret_badge(v):
                if v is None: return "—"
                c = C_GREEN if v > 0 else C_RED
                return f'<span style="color:{c}; font-family:var(--mono);">{v:+.1f}%</span>'

            st.markdown(
                f"- **Retorno 1M**: {_ret_badge(d['ret_1m'])}<br>"
                f"- **Retorno 3M**: {_ret_badge(d['ret_3m'])}<br>"
                f"- **Retorno 6M**: {_ret_badge(d['ret_6m'])}<br>"
                f"- **Retorno 1A**: {_ret_badge(d['ret_1y'])}<br>"
                f"- **Volatilidad 1A**: `{d['vol_1y'] or '—'}%`<br>"
                f"- **Sharpe 1A**: `{d['sharpe_1y'] or '—'}`<br>"
                f"- **Max Drawdown**: "
                + (f'<span style="color:{C_RED};font-family:var(--mono);">'
                   f'{d["max_dd_1y"]}%</span>' if d["max_dd_1y"] is not None else "—"),
                unsafe_allow_html=True,
            )


def _opt_extra_list() -> list[str]:
    """Tickers en 'Activos adicionales a considerar' del Optimizador."""
    return list(dict.fromkeys(
        t.strip().upper() for t in str(st.session_state.get("opt_extra", "")).split(",") if t.strip()))


def _opt_extra_set(tickers: list[str]) -> None:
    # El campo de texto no está dibujado en la vista de ideas, así que se puede
    # escribir su valor directamente; aparece ya lleno al abrir el Optimizador.
    st.session_state["opt_extra"] = ", ".join(dict.fromkeys(tickers))


def _render_opt_extra_bar(key: str) -> None:
    """Muestra qué candidatos ya están en el Optimizador y un botón para ir a él."""
    extra = _opt_extra_list()
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    with c1:
        if extra:
            chips = " ".join(
                f"<span style='background:rgba({RGB_BLUE},0.15);border:1px solid rgba({RGB_BLUE},0.4);"
                f"border-radius:20px;padding:3px 12px;font-family:{FONT_MONO};font-weight:700;"
                f"font-size:0.78rem;color:{C_BLUE};'>{t}</span>" for t in extra)
            st.markdown(f"<div style='line-height:2.1;'><span style='color:{C_MUTED};font-size:0.8rem;'>"
                        f"Ya en el Optimizador ({len(extra)}):</span> {chips}</div>",
                        unsafe_allow_html=True)
        else:
            st.caption("Usa **➕ Agregar al optimizador** en las tarjetas: los activos quedan "
                       "cargados automáticamente en *Activos adicionales a considerar*.")
    with c2:
        if st.button("🧠 Ir al Optimizador →", key=f"goto_opt_{key}", width="stretch",
                     type="primary" if extra else "secondary"):
            st.session_state["_reb_goto_opt"] = True
            st.rerun()


def _render_discovery_tab() -> None:
    section("DESCUBRIMIENTO DE ACTIVOS")
    st.caption(
        "Analiza candidatos con fundamentales (EBITDA, ratios, márgenes), "
        "consenso de analistas, noticias recientes e historial de rendimiento. "
        "Elige los que más te convenzan y llévalos al optimizador."
    )

    col_cfg, col_res = st.columns([1, 3], gap="large")

    with col_cfg:
        section("CONFIGURACIÓN")
        n_show = st.slider("Mejores candidatos a mostrar:", 3, 25, 5, key="disc_n")
        pool_raw = st.text_area(
            "Tickers a analizar (uno por línea o coma):",
            placeholder="NVDA\nMETA\nMSFT\nAMZN\nGOOGL",
            height=160,
            key="disc_pool",
            help="Deja vacío para usar los primeros activos del universo S&P 500.",
        )
        # Excluir los que ya tengo
        hdf_now     = holdings_df()
        already_own = set(hdf_now["Ticker"].tolist() if not hdf_now.empty else [])
        excl = st.multiselect(
            "Excluir de candidatos:",
            sorted(already_own),
            default=sorted(already_own),
            key="disc_excl",
            help="Por defecto se excluyen activos que ya tienes.",
        )

        # Pesos del score
        st.markdown("**Ponderación del score total:**")
        w_fund = st.slider("Fundamentales %:", 10, 70, 40, 5, key="disc_wf")
        w_an   = st.slider("Analistas %:",     10, 70, 35, 5, key="disc_wa")
        w_hist = max(0, 100 - w_fund - w_an)
        st.caption(f"Histórico: {w_hist}% (calculado automáticamente)")

        run_disc = st.button("🔍 Analizar candidatos", type="primary",
                             width="stretch", key="run_disc")

    with col_res:
        if run_disc or "disc_results" in st.session_state:
            if run_disc:
                # Construir pool
                raw = [t.strip().upper().replace(",","")
                       for t in pool_raw.replace("\n"," ").split()
                       if t.strip()]
                if not raw:
                    import random as _rnd
                    _available = [t for t in UNIVERSE if t not in excl]
                    # Semilla diaria: mismo resultado durante el día, varía cada día
                    _seed = int(_today_dt().strftime("%Y%m%d"))
                    _rng  = _rnd.Random(_seed)
                    _rng.shuffle(_available)
                    raw = _available[:n_show * 8]   # pool amplio para que haya variedad

                candidates = [t for t in raw if t not in excl][:n_show * 8]

                if not candidates:
                    st.warning("Sin candidatos válidos. Revisa los tickers o quita exclusiones.")
                    st.stop()

                progress = st.progress(0, text="Iniciando análisis...")
                results  = []
                for i, ticker in enumerate(candidates):
                    progress.progress(
                        (i + 1) / len(candidates),
                        text=f"Analizando {ticker} ({i+1}/{len(candidates)})…"
                    )
                    d = fetch_deep_analysis(ticker)
                    if d["ok"]:
                        results.append(d)
                progress.empty()

                if not results:
                    st.error("No se obtuvieron datos. Verifica los tickers.")
                    st.stop()

                # Recalcular score con pesos del usuario
                for d in results:
                    d["score_total"] = round(
                        d["score_fund"]    * (w_fund / 100) +
                        d["score_analyst"] * (w_an   / 100) +
                        d["score_hist"]    * (w_hist  / 100)
                    )

                # Ordenar y tomar top N
                results.sort(key=lambda x: x["score_total"], reverse=True)
                st.session_state["disc_results"]    = results[:n_show]
                st.session_state["disc_w_fund"]     = w_fund
                st.session_state["disc_w_an"]       = w_an
                st.session_state["disc_w_hist"]     = w_hist

            results = st.session_state.get("disc_results", [])
            if not results:
                st.info("Sin resultados.")
                return

            # ── Resumen comparativo ───────────────────────────
            section(f"TOP {len(results)} CANDIDATOS (ordenados por score)")

            # Tabla rápida de comparación
            df_sum = pd.DataFrame([{
                "Ticker":    d["ticker"],
                "Nombre":    d["name"][:25],
                "Score":     d["score_total"],
                "Fund.":     d["score_fund"],
                "Analistas": d["score_analyst"],
                "Histór.":   d["score_hist"],
                "Recom.":    (d.get("analyst_key") or "—").replace("_"," ").upper(),
                "Upside":    d["upside"] * 100 if d["upside"] is not None else None,
                "Ret. 1A":   d["ret_1y"],
                "Sharpe 1A": d["sharpe_1y"],
                "P/E":       d["pe"],
                "EV/EBITDA": d["ev_ebitda"],
                "ROE":       d["roe"] * 100 if d["roe"] is not None else None,
            } for d in results])

            st.dataframe(
                df_sum,
                column_config={
                    "Ticker":    st.column_config.TextColumn("Ticker",   width="small"),
                    "Nombre":    st.column_config.TextColumn("Empresa",  width="medium"),
                    "Score":     st.column_config.ProgressColumn("Score Total", format="%d",
                                                                  min_value=0, max_value=100),
                    "Fund.":     st.column_config.NumberColumn("Fund.",  format="%d"),
                    "Analistas": st.column_config.NumberColumn("Anal.",  format="%d"),
                    "Histór.":   st.column_config.NumberColumn("Hist.",  format="%d"),
                    "Recom.":    st.column_config.TextColumn("Recom.",   width="medium"),
                    "Upside":    st.column_config.NumberColumn("Upside", format="%+.1f%%"),
                    "Ret. 1A":   st.column_config.NumberColumn("Ret. 1A",format="%+.1f%%"),
                    "Sharpe 1A": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                    "P/E":       st.column_config.NumberColumn("P/E",    format="%.1f"),
                    "EV/EBITDA": st.column_config.NumberColumn("EV/EBITDA", format="%.1f"),
                    "ROE":       st.column_config.NumberColumn("ROE",    format="%.1f%%"),
                },
                hide_index=True, width="stretch",
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Instrucción de selección ──────────────────────
            _render_opt_extra_bar("disc_top")

            # ── Tarjetas detalladas ───────────────────────────
            for i, d in enumerate(results):
                _render_candidate_card(d, i)

                # Seleccionar = agregar de una vez a "Activos adicionales" del Optimizador
                is_sel = d["ticker"] in _opt_extra_list()
                btn_label = (f"✅ En el optimizador — quitar {d['ticker']}" if is_sel
                             else f"➕ Agregar {d['ticker']} al optimizador")
                if st.button(btn_label, key=f"sel_{d['ticker']}_{i}",
                             width="stretch", type="primary" if is_sel else "secondary"):
                    _opt_extra_set([t for t in _opt_extra_list() if t != d["ticker"]] if is_sel
                                   else _opt_extra_list() + [d["ticker"]])
                    st.rerun()
                st.markdown("<br>", unsafe_allow_html=True)

            _render_opt_extra_bar("disc")
        else:
            st.info(
                "Configura el análisis en el panel izquierdo y presiona "
                "**Analizar candidatos** para ver los resultados."
            )
