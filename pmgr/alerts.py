"""Alertas, calendario de earnings y notificaciones."""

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

from pmgr.config import (
    PORTFOLIO_DIR,
    _today_mx,
)
from pmgr.data import (
    fetch_events_data,
)
from pmgr.engine import (
    adjusted_transactions_df,
)
from pmgr.mktcal import (
    _fmt_dia,
)
from pmgr.reminders import (
    last_trade_date,
    rebalance_reminders,
    reminder_config,
)
from pmgr.storage import (
    _read_credential,
)
from pmgr.theme import (
    C_TEXT,
    C_TEXT3,
)


# ─────────────────────────────────────────────────────────────
# SISTEMA DE ALERTAS
# ─────────────────────────────────────────────────────────────

ALERT_TYPES = {
    "price_above":  "Precio supera",
    "price_below":  "Precio cae bajo",
    "rsi_overbought": "RSI > 70 (sobrecompra)",
    "rsi_oversold":   "RSI < 30 (sobreventa)",
    "drawdown":     "Drawdown supera",
    "earnings_near": "Earnings en menos de X días",
}


def fetch_earnings_calendar(tickers) -> dict:
    """
    Fechas de earnings (reutiliza el caché de fetch_events_data). Los días
    restantes se calculan aquí, con la fecha de CDMX, para que no queden
    congelados dentro del caché ni desfasados por la hora UTC del servidor.
    """
    out = {}
    today = _today_mx()
    for t, ev in fetch_events_data(tuple(sorted(tickers))).items():
        ne = ev.get("next_earnings")
        if ne is None or pd.isna(ne):
            continue
        d = pd.Timestamp(ne).date()
        out[t] = {"date": d.strftime("%Y-%m-%d"), "days_away": (d - today).days}
    return out


def _native_price(info: dict) -> tuple[float, str]:
    """Precio en la moneda en que se capturan alertas y objetivos: .MX en pesos, el resto en dólares.
    Devuelve (precio, símbolo). Así el umbral y el precio siempre se comparan en la misma moneda."""
    if info.get("ccy") == "MXN":
        return float(info.get("price_native", 0) or 0), "MX$"
    return float(info.get("price", 0) or 0), "$"


def check_alerts(holdings: pd.DataFrame, prices: dict,
                 pulse: dict | None = None) -> list[dict]:
    """
    Evalúa todas las alertas activas contra precios y datos actuales.
    Retorna lista de alertas disparadas: {ticker, type, message, severity}
    """
    alerts_config = st.session_state.get("alerts", [])
    tickers       = holdings["Ticker"].tolist() if not holdings.empty else []
    triggered     = []

    # Earnings próximos: 7 días por defecto, o lo que configure una alerta del usuario
    if tickers:
        earn_window = {t: 7 for t in tickers}
        for a in alerts_config:
            if a.get("active", True) and a.get("type") == "earnings_near" and a.get("ticker") in earn_window:
                earn_window[a["ticker"]] = int(float(a.get("threshold", 7)))
        earnings = fetch_earnings_calendar(tuple(tickers))
        for t, e in earnings.items():
            da = e["days_away"]
            if 0 <= da <= earn_window.get(t, 7):
                when = "hoy" if da == 0 else "mañana" if da == 1 else f"en {da} días"
                triggered.append({
                    "ticker": t, "type": "earnings_near",
                    "message": f"📅 **{t}** reporta earnings {when} ({_fmt_dia(pd.Timestamp(e['date']).date())})",
                    "severity": "warning" if da <= 3 else "info",
                })

    # Tesis: precio objetivo alcanzado / stop loss roto (sin configurar nada extra)
    for t, th in (st.session_state.get("thesis", {}) or {}).items():
        price, sym = _native_price(prices.get(t, {}))
        if price <= 0 or t not in tickers:
            continue
        tgt, stop = float(th.get("target_price", 0) or 0), float(th.get("stop_loss", 0) or 0)
        if tgt > 0 and price >= tgt:
            triggered.append({"ticker": t, "type": "thesis_target", "severity": "success",
                              "message": f"🎯 **{t}** alcanzó tu precio objetivo {sym}{tgt:,.2f} "
                                         f"(cotiza {sym}{price:,.2f}) — revisa tu tesis"})
        if stop > 0 and price <= stop:
            triggered.append({"ticker": t, "type": "thesis_stop", "severity": "error",
                              "message": f"🛑 **{t}** rompió tu stop loss {sym}{stop:,.2f} "
                                         f"(cotiza {sym}{price:,.2f})"})

    for alert in alerts_config:
        if not alert.get("active", True):
            continue
        t         = alert.get("ticker", "")
        atype     = alert.get("type", "")
        threshold = float(alert.get("threshold", 0))

        info  = prices.get(t, {})
        price = float(info.get("price", 0))
        nprice, sym = _native_price(info)       # umbrales de precio: en la moneda de cotización del ticker

        if atype == "price_above" and nprice > 0 and nprice > threshold:
            triggered.append({
                "ticker": t, "type": atype,
                "message": f"📈 **{t}** superó {sym}{threshold:.2f} → cotiza {sym}{nprice:.2f}",
                "severity": "success",
            })
        elif atype == "price_below" and nprice > 0 and nprice < threshold:
            triggered.append({
                "ticker": t, "type": atype,
                "message": f"📉 **{t}** cayó bajo {sym}{threshold:.2f} → cotiza {sym}{nprice:.2f}",
                "severity": "error",
            })
        elif atype == "rsi_overbought" and pulse:
            rsi = pulse.get(t, {}).get("rsi14")
            if rsi and rsi > 70:
                triggered.append({
                    "ticker": t, "type": atype,
                    "message": f"⚠️ **{t}** RSI en sobrecompra: {rsi:.0f}",
                    "severity": "warning",
                })
        elif atype == "rsi_oversold" and pulse:
            rsi = pulse.get(t, {}).get("rsi14")
            if rsi and rsi < 30:
                triggered.append({
                    "ticker": t, "type": atype,
                    "message": f"🟢 **{t}** RSI en sobreventa: {rsi:.0f} (posible oportunidad)",
                    "severity": "info",
                })
        elif atype == "drawdown":
            # Calcular drawdown desde costo promedio
            pos = holdings[holdings["Ticker"] == t]
            if not pos.empty:
                avg_cost = float(pos["AvgCost"].iloc[0])
                if avg_cost > 0 and price > 0:
                    dd = (price - avg_cost) / avg_cost
                    if dd < -threshold / 100:
                        triggered.append({
                            "ticker": t, "type": atype,
                            "message": (f"🔴 **{t}** en drawdown de "
                                       f"{dd:.1%} (umbral: -{threshold:.0f}%)"),
                            "severity": "error",
                        })

    triggered.extend(_rebalance_alerts(holdings, prices))
    return triggered


def _rebalance_alerts(holdings: pd.DataFrame, prices: dict) -> list[dict]:
    """Recordatorios de rebalanceo (desviación de tus pesos objetivo y tiempo sin operar)."""
    cfg = reminder_config(st.session_state.get("reb_reminder"))
    if not cfg["enabled"] or holdings.empty:
        return []
    vals = {str(r["Ticker"]): float(r["Shares"]) * float(prices.get(r["Ticker"], {}).get("price", 0) or 0)
            for _, r in holdings.iterrows()}
    nav = sum(vals.values())
    cur_w = {t: v / nav for t, v in vals.items() if v > 0} if nav > 0 else {}
    try:
        last = last_trade_date(adjusted_transactions_df())
    except Exception:
        last = None
    out = []
    rem = rebalance_reminders(cur_w, st.session_state.get("target_weights") or {}, last, _today_mx(),
                              cfg["drift_pts"], cfg["days"])
    drift = [r for r in rem if r["kind"] == "drift"]
    if drift:
        det = ", ".join(f"{r['ticker']} {r['diff'] * 100:+.1f} pts" for r in drift[:6])
        more = f" y {len(drift) - 6} más" if len(drift) > 6 else ""
        out.append({"ticker": "PORTAFOLIO", "type": "rebalance_drift", "severity": "warning",
                    "message": f"⚖️ **Rebalanceo:** tu portafolio se desvió de tus pesos objetivo (±{cfg['drift_pts']:g} pts): "
                               f"{det}{more}. Revisa la página Rebalanceo."})
    for r in rem:
        if r["kind"] == "age":
            out.append({"ticker": "PORTAFOLIO", "type": "rebalance_age", "severity": "info",
                        "message": f"🗓 **Rebalanceo:** hace **{r['days']} días** que no compras ni vendes "
                                   f"(última operación: {_fmt_dia(r['last'])}). ¿Toca revisar el portafolio?"})
    return out


# Recordatorios de rebalanceo: informativos, van dentro de «N avisos» (pmgr/notices.py). Las demás alertas
# (precio, RSI, earnings, tesis, drawdown) son urgentes y siguen como chips visibles.
_INFO_ALERT_TYPES = ("rebalance_drift", "rebalance_age")


def render_alerts_banner(triggered: list[dict]) -> None:
    """Alertas disparadas como chips compactos (antes: una franja grande por alerta). Los recordatorios de
    rebalanceo (desviación de pesos, días sin operar) se agrupan en «N avisos». El envío a Telegram no cambia:
    sigue mandando todo lo disparado."""
    if not triggered:
        return
    import re, html as _html
    from pmgr.notices import add_notice
    from pmgr.theme import md_safe
    sev_rgb = {"error": "226,103,74", "warning": "227,178,60",
               "success": "63,191,143", "info": "111,155,216"}
    chips = ""
    for a in triggered:
        if a.get("type") in _INFO_ALERT_TYPES:
            add_notice(str(a["type"]), md_safe(a["message"]))
            continue
        rgb = sev_rgb.get(a.get("severity", "info"), sev_rgb["info"])
        msg = re.sub(r"\*\*(.+?)\*\*", rf"<b style='color:{C_TEXT};'>\1</b>", _html.escape(a["message"]))
        msg = msg.replace("$", "&#36;")   # dos "$" en una línea se interpretarían como LaTeX
        chips += (f"<span style='display:inline-block;background:rgba({rgb},0.09);"
                  f"border:1px solid rgba({rgb},0.3);border-left:3px solid rgb({rgb});"
                  f"border-radius:8px;padding:5px 11px;margin:0 6px 6px 0;font-size:0.78rem;"
                  f"color:{C_TEXT3};'>{msg}</span>")
    if chips:
        st.markdown(f"<div style='margin-bottom:8px;'>{chips}</div>", unsafe_allow_html=True)
    notify_alerts(triggered)


# ── Notificaciones por Telegram ──────────────────────────────
_TG_FILE   = os.path.join(PORTFOLIO_DIR, ".telegram")


_SENT_FILE = os.path.join(PORTFOLIO_DIR, ".alerts_sent.json")


def _telegram_config() -> tuple[str, str]:
    try:
        tok, chat = st.secrets.get("TELEGRAM_BOT_TOKEN", ""), st.secrets.get("TELEGRAM_CHAT_ID", "")
        if tok and chat:
            return str(tok), str(chat)
    except Exception:
        pass
    raw = _read_credential(_TG_FILE)
    if "|" in raw:
        tok, chat = raw.split("|", 1)
        return tok.strip(), chat.strip()
    return "", ""


def send_telegram(text: str) -> bool:
    tok, chat = _telegram_config()
    if not tok or not chat:
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          json={"chat_id": chat, "text": text, "parse_mode": "Markdown"},
                          timeout=10)
        return r.status_code == 200
    except Exception:
        return False


def notify_alerts(triggered: list[dict]) -> None:
    """Envía por Telegram cada alerta nueva una sola vez por día (si está configurado)."""
    if not triggered or not all(_telegram_config()):
        return
    today = str(_today_mx())
    try:
        sent = json.load(open(_SENT_FILE, encoding="utf-8")) if os.path.exists(_SENT_FILE) else {}
    except Exception:
        sent = {}
    sent = {k: v for k, v in sent.items() if v == today}      # olvidar días anteriores
    changed = False
    for a in triggered:
        key = f"{a.get('ticker')}|{a.get('type')}"
        if key in sent:
            continue
        if send_telegram("📊 Portfolio Manager\n" + a["message"]):
            sent[key] = today
            changed = True
    if changed:
        try:
            json.dump(sent, open(_SENT_FILE, "w", encoding="utf-8"))
        except Exception:
            pass
