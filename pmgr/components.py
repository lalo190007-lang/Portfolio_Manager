"""Piezas de interfaz que dependen del motor de cálculo (avisos)."""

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
    _today_mx,
    is_mxn_ticker,
)
from pmgr.data import (
    fetch_history_native,
)
from pmgr.notices import add_notice
from pmgr.engine import (
    _split_label,
    adjusted_transactions_df,
    transactions_df,
)


def _split_stale_levels_note(ticker: str) -> str:
    """Las alertas de precio, precios objetivo y stop loss guardados NO se ajustan solos (no tienen fecha
    de captura): si estaban en precios anteriores al split, disparan mal. Se avisa para revisarlos."""
    has_alert = any(a.get("ticker") == ticker and str(a.get("type", "")).startswith("price")
                    for a in (st.session_state.get("alerts") or []))
    th = (st.session_state.get("thesis") or {}).get(ticker) or {}
    has_levels = float(th.get("target_price", 0) or 0) > 0 or float(th.get("stop_loss", 0) or 0) > 0
    if not (has_alert or has_levels):
        return ""
    what = " y ".join(x for x, ok_ in (("tus alertas de precio", has_alert),
                                       ("tu precio objetivo / stop loss de la tesis", has_levels)) if ok_)
    return (f" ⚠️ **Revisa {what} de {ticker}**: si los pusiste antes del split están en el precio viejo "
            f"y saltarán o no saltarán cuando deberían.")


def _render_split_notice(days: int = 90) -> None:
    """Aviso cuando un split reciente cambió las unidades de transacciones anteriores."""
    try:
        info = adjusted_transactions_df().attrs.get("split_info", [])
    except Exception:
        return
    cutoff = _today_mx() - timedelta(days=days)
    for r in info:
        if r["Date"] < cutoff:
            continue
        f = r["Factor"]
        price_txt = f"precio ÷{f:g}" if f >= 1 else f"precio ×{1.0 / f:g}"
        add_notice(
            f"split:{r['Ticker']}:{r['Date']}",
            f"✂️ **{r['Ticker']}** hizo un split {_split_label(f)} el {r['Date']:%d/%m/%Y} "
            f"({'manual' if r['Source'] == 'manual' else 'detectado en yfinance'}). "
            f"Ajusté {r['Txns']} "
            f"{'transacciones anteriores' if r['Txns'] != 1 else 'transacción anterior'} "
            f"(títulos ×{f:g}, {price_txt}) solo al calcular: "
            f"tu log guardado no cambió y el costo total y el P&L realizado quedan igual. "
            f"Detalle y tabla manual en Portfolio → ✂️ Splits."
            + _split_stale_levels_note(r["Ticker"]))


def suspicious_mx_prices(tol: float = 3.0, max_rows: int = 8) -> list[dict]:
    """Transacciones .MX cuyo precio capturado no se parece al cierre de ese día en pesos (más de `tol` veces
    arriba o abajo): lo típico de haberlo capturado en dólares cuando ahora se esperan pesos. Solo lectura;
    el log nunca se modifica. Devuelve [{Ticker, Date, Type, Price, Cierre}] (vacío si no hay nada raro
    o no se pudo comparar)."""
    raw = transactions_df()
    if raw.empty:
        return []
    m = raw["Ticker"].map(is_mxn_ticker) & raw["Type"].isin(["BUY", "SELL", "ADJUSTMENT"]) & (raw["Price"] > 0)
    rows = raw[m]
    if rows.empty:
        return []
    try:
        d0 = pd.to_datetime(rows["Date"], errors="coerce").min()
        px = fetch_history_native(sorted(rows["Ticker"].unique()), (d0 - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                                  str(_today_mx() + timedelta(days=1)))
    except Exception:
        return []
    out = []
    for _, r in rows.iterrows():
        t = r["Ticker"]
        if t not in px.columns:
            continue
        s = px[t].dropna()
        d = pd.to_datetime(r["Date"], errors="coerce")
        if s.empty or pd.isna(d):
            continue
        close = s.asof(d) if d >= s.index[0] else s.iloc[0]
        if pd.isna(close) or close <= 0:
            continue
        ratio = float(r["Price"]) / float(close)
        if ratio > tol or ratio < 1 / tol:
            out.append({"Ticker": t, "Date": str(r["Date"])[:10], "Type": r["Type"],
                        "Price": float(r["Price"]), "Cierre": float(close)})
            if len(out) >= max_rows:
                break
    return out


def render_fx_notices() -> None:
    """Avisos de moneda para los tickers .MX: falta de tipo de cambio y precios capturados sospechosos.
    No hace nada (ni descarga) si el portafolio no tiene tickers .MX."""
    txns = st.session_state.get("transactions", []) or []
    if not any(is_mxn_ticker(t.get("Ticker", "")) for t in txns):
        return
    missing = adjusted_transactions_df().attrs.get("fx_info", {}).get("missing", [])
    if missing:
        st.warning("💱 No se pudo obtener el tipo de cambio USD/MXN, así que **" + ", ".join(missing) +
                   "** se excluye de los cálculos por ahora (no se mezclan pesos con dólares). "
                   "Se corrige solo cuando Yahoo vuelva a responder.")
    if st.session_state.get("_mx_price_check_key") != len(txns):
        st.session_state["_mx_price_check_key"] = len(txns)
        st.session_state["_mx_price_check"] = suspicious_mx_prices()
    bad = st.session_state.get("_mx_price_check") or []
    if bad:
        with st.expander(f"⚠️ {len(bad)} transacción(es) .MX con precio que no parece estar en pesos", expanded=False):
            st.caption("Los precios de los tickers .MX se capturan en **pesos (MXN)**. Estas operaciones tienen un "
                       "precio muy distinto al cierre de ese día en pesos; si las capturaste en dólares, corrígelas "
                       "en Portfolio → Log de transacciones (no se modifican solas).")
            st.dataframe(pd.DataFrame(bad), hide_index=True, width="stretch")
