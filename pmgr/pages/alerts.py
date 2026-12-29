"""Página: alerts"""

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
    ALERT_TYPES,
    _rebalance_alerts,
    fetch_earnings_calendar,
)
from pmgr.config import (
    _today_mx,
    is_mxn_ticker,
)
from pmgr.data import (
    UNIVERSE,
    fetch_live_prices,
)
from pmgr.engine import (
    holdings_df,
)
from pmgr.reminders import (
    reminder_config,
)
from pmgr.theme import (
    C_MUTED,
    C_TEXT,
    FONT_MONO,
    section,
    empty_state,
)


# ─────────────────────────────────────────────────────────────
# ALERTAS — configuración
# ─────────────────────────────────────────────────────────────

def _render_rebalance_reminder_settings(hdf, tickers: list) -> None:
    """Cuándo avisarte de que toca revisar el rebalanceo (se muestra en el Dashboard y por Telegram)."""
    section("RECORDATORIOS DE REBALANCEO")
    st.caption("Te avisa en el Dashboard (y por Telegram, si lo configuraste) cuando tu portafolio se aleja de "
               "tus pesos objetivo o llevas mucho tiempo sin operar. Los pesos objetivo se definen en "
               "Rebalanceo → Mis pesos objetivo.")
    cfg = reminder_config(st.session_state.get("reb_reminder"))
    c1, c2, c3 = st.columns([1, 1.3, 1.3], vertical_alignment="bottom")
    with c1:
        en = st.toggle("Avisarme", value=cfg["enabled"], key="rr_en")
    with c2:
        dr = st.number_input("Desviación mínima (puntos %)", min_value=0.5, max_value=30.0, step=0.5,
                             value=float(cfg["drift_pts"]), key="rr_dr",
                             help="Ej: 5 → avisa si una posición está 5 puntos porcentuales arriba o abajo de su objetivo.")
    with c3:
        dy = st.number_input("Días sin operar (0 = no avisar)", min_value=0, max_value=365, step=5,
                             value=int(cfg["days"]), key="rr_dy",
                             help="Avisa si pasan estos días sin ninguna compra ni venta.")
    new = {"enabled": bool(en), "drift_pts": float(dr), "days": int(dy)}
    if new != st.session_state.get("reb_reminder"):
        st.session_state["reb_reminder"] = new
    if not en:
        st.caption("Recordatorios desactivados.")
    elif not st.session_state.get("target_weights") and not dy:
        st.caption("Sin pesos objetivo ni días configurados, no hay nada que vigilar.")
    elif not hdf.empty:
        now = _rebalance_alerts(hdf, fetch_live_prices(tuple(sorted(tickers))))
        if now:
            for a in now:
                st.markdown(("🟠 " if a["severity"] == "warning" else "🔵 ") + a["message"])
        else:
            st.success("Todo en orden: ningún recordatorio activo hoy.")


def tab_alerts() -> None:
    """Tab de configuración y monitoreo de alertas."""
    hdf      = holdings_df()
    tickers  = hdf["Ticker"].unique().tolist() if not hdf.empty else []
    alerts   = st.session_state.get("alerts", [])

    _render_rebalance_reminder_settings(hdf, tickers)

    section("CONFIGURAR ALERTAS")
    st.caption(
        "Las alertas se evalúan automáticamente cada vez que abres el Dashboard. "
        "También puedes activar Refresh para verificarlas ahora."
    )

    # ── Nueva alerta ────────────────────────────────────────
    col_f, col_act = st.columns([2, 1], gap="large")
    with col_f:
        st.markdown("**➕ Nueva alerta:**")
        al_ticker = st.selectbox("Activo:", tickers if tickers else UNIVERSE[:20], key="al_t")
        al_type   = st.selectbox(
            "Condición:", list(ALERT_TYPES.keys()),
            format_func=lambda k: ALERT_TYPES[k], key="al_type",
        )
        al_threshold = 0.0
        if al_type in ("price_above", "price_below"):
            info    = fetch_live_prices([al_ticker]).get(al_ticker, {})
            _mx = is_mxn_ticker(al_ticker)
            current = (info.get("price_native", 0) if _mx else info.get("price", 0)) or 0   # .MX: en pesos
            al_threshold = st.number_input(
                (f"Precio umbral (MXN) — actual: MX${current:.2f}" if _mx
                 else f"Precio umbral ($) — actual: ${current:.2f}"),
                min_value=0.0, value=float(f"{current:.2f}"),
                step=1.0, key="al_thresh",
            )
        elif al_type == "drawdown":
            al_threshold = st.number_input(
                "Drawdown máximo desde costo promedio (%):",
                min_value=1.0, max_value=100.0, value=15.0, step=1.0, key="al_dd",
            )
        elif al_type == "earnings_near":
            al_threshold = st.number_input(
                "Avisar cuando falten X días:",
                min_value=1.0, max_value=30.0, value=7.0, step=1.0, key="al_earn",
            )

        if st.button("➕ Agregar alerta", type="primary", width="stretch", key="al_add"):
            alerts.append({
                "ticker":    al_ticker,
                "type":      al_type,
                "label":     ALERT_TYPES[al_type],
                "threshold": al_threshold,
                "active":    True,
                "created":   str(_today_mx()),
            })
            st.session_state["alerts"] = alerts
            st.success("Alerta agregada.")
            st.rerun()

    with col_act:
        st.markdown("**📋 Alertas activas:**")
        if not alerts:
            empty_state("Aún no tienes alertas", "Crea una con el formulario de la izquierda: precio, RSI, caída desde tu costo o earnings.", "🔔")
        else:
            for i, al in enumerate(alerts):
                active = al.get("active", True)
                st.markdown(
                    f"<div style='font-family:{FONT_MONO};font-size:0.78rem;"
                    f"color:{C_TEXT if active else C_MUTED};padding:4px 0;'>"
                    f"{'✅' if active else '⏸️'} <b>{al['ticker']}</b> — "
                    f"{al['label']}"
                    f"{((' @ ' + ('MX$' if is_mxn_ticker(al['ticker']) else '$') + str(al['threshold'])) if al['type'] in ('price_above','price_below') else '')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    tog_label = "Pausar" if active else "Activar"
                    if st.button(tog_label, key=f"al_tog_{i}", width="stretch"):
                        alerts[i]["active"] = not active
                        st.session_state["alerts"] = alerts
                        st.rerun()
                with c2:
                    if st.button("🗑️", key=f"al_del_{i}", width="stretch"):
                        alerts.pop(i)
                        st.session_state["alerts"] = alerts
                        st.rerun()

    # ── Earnings calendar ───────────────────────────────────
    if tickers:
        st.markdown("<br>", unsafe_allow_html=True)
        section("📅 PRÓXIMOS EARNINGS")
        with st.spinner("Consultando calendario de earnings…"):
            earnings = fetch_earnings_calendar(tuple(tickers))

        if earnings:
            earn_rows = sorted(
                [{"Ticker": t, "Fecha": e["date"], "En días": e["days_away"]}
                 for t, e in earnings.items() if e["days_away"] >= -5],
                key=lambda x: x["En días"],
            )
            if earn_rows:
                df_earn = pd.DataFrame(earn_rows)
                def _earn_color(days):
                    if days <= 3:  return "🔴"
                    if days <= 7:  return "🟡"
                    if days <= 30: return "🟢"
                    return "⚪"
                df_earn["Alerta"] = df_earn["En días"].apply(_earn_color)
                st.dataframe(
                    df_earn[["Alerta","Ticker","Fecha","En días"]],
                    column_config={
                        "Alerta":  st.column_config.TextColumn("", width="small"),
                        "Ticker":  st.column_config.TextColumn("Ticker", width="small"),
                        "Fecha":   st.column_config.TextColumn("Fecha"),
                        "En días": st.column_config.NumberColumn("En días", format="%d"),
                    },
                    hide_index=True, width="stretch",
                )
            else:
                st.info("Sin earnings próximos en el horizonte.")
        else:
            st.info("No se encontraron fechas de earnings disponibles.")
