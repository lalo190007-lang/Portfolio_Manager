"""Página: thesis"""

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
    fetch_live_prices,
)
from pmgr.engine import (
    adjusted_transactions_df,
    compute_positions,
    holdings_df,
)
from pmgr.mktcal import (
    price_day_label,
)
from pmgr.theme import (
    C_GOLD,
    C_GREEN,
    C_RED,
    C_TEXT2,
    FONT_MONO,
    RGB_BLUE,
    RGB_GREEN,
    RGB_TEXT,
    kpi_card,
    section,
    empty_state,
)


# ─────────────────────────────────────────────────────────────
# DIARIO DE TESIS
# ─────────────────────────────────────────────────────────────

def tab_thesis() -> None:
    """Tab del diario de tesis de inversión por posición."""
    hdf = holdings_df()

    section("DIARIO DE TESIS DE INVERSIÓN")
    st.caption(
        "Documenta por qué compraste cada posición, tu precio objetivo, "
        "el catalizador esperado y cuándo planeas revisar la tesis."
    )

    if hdf.empty:
        empty_state("Sin posiciones para documentar", "Agrega una posición en Portfolio y podrás escribir por qué la compraste y cuándo revisarla.", "📝", "Portfolio → Nueva transacción")
        return

    tickers  = hdf["Ticker"].unique().tolist()
    thesis   = st.session_state.get("thesis", {})
    prices   = fetch_live_prices(tickers)

    # ── Indicador de cobertura ──────────────────────────────
    covered  = sum(1 for t in tickers if thesis.get(t, {}).get("thesis","").strip())
    st.markdown(f"""
<div style="background:rgba({RGB_BLUE},0.07);border:1px solid rgba({RGB_BLUE},0.2);
            border-radius:12px;padding:12px 18px;margin-bottom:16px;
            font-family:{FONT_MONO};font-size:0.82rem;color:{C_TEXT2};">
  📝 Tesis documentadas:
  <b style="color:{C_GREEN if covered==len(tickers) else C_GOLD}">
    {covered}/{len(tickers)}</b> posiciones
  {'✓ Todas documentadas' if covered==len(tickers) else '— documenta las restantes para mejor seguimiento'}
</div>""", unsafe_allow_html=True)

    # Costo promedio en la moneda en que se captura (pesos para los .MX): solo si hay alguno
    _native_avg: dict = {}
    if any(is_mxn_ticker(t) for t in tickers):
        try:
            _nh = compute_positions(adjusted_transactions_df(native=True))
            _native_avg = {r["Ticker"]: float(r["AvgCost"]) for _, r in _nh.iterrows()}
        except Exception:
            _native_avg = {}

    # ── Una tarjeta por posición ────────────────────────────
    for t in tickers:
        info     = prices.get(t, {})
        mxn      = is_mxn_ticker(t)
        sym      = "MX$" if mxn else "$"
        price    = info.get("price", 0.0)
        price_nat = float(info.get("price_native", 0.0) or 0.0) if mxn else price   # en la moneda del ticker
        prev     = info.get("prev_close", 0.0)
        chg      = (price - prev) / prev if prev > 0 else 0.0
        pos_row  = hdf[hdf["Ticker"] == t]
        avg_cost = float(pos_row["AvgCost"].iloc[0]) if not pos_row.empty else 0.0
        pl_pct   = (price - avg_cost) / avg_cost if avg_cost > 0 else 0.0

        th = thesis.get(t, {})
        has_thesis = bool(th.get("thesis","").strip())

        clr_pl = C_GREEN if pl_pct >= 0 else C_RED
        clr_chg = C_GREEN if chg >= 0 else C_RED
        border = f"rgba({RGB_GREEN},0.2)" if has_thesis else f"rgba({RGB_TEXT},0.06)"

        with st.expander(
            f"{'✅' if has_thesis else '📝'} **{t}** — "
            f"{sym}{price_nat:,.2f}  "
            f"({chg:+.2%} {price_day_label().lower()})  ·  P&L: {pl_pct:+.1%}",
            expanded=not has_thesis,
        ):
            col_form, col_meta = st.columns([3, 1])

            with col_form:
                new_thesis = st.text_area(
                    "📌 Tesis de inversión (por qué la compraste):",
                    value=th.get("thesis", ""),
                    height=110,
                    key=f"th_text_{t}",
                    placeholder=(
                        f"Ej: Compré {t} porque... "
                        "El catalizador principal es... "
                        "La salida planificada es cuando..."
                    ),
                )
                new_catalyst = st.text_input(
                    "⚡ Catalizador esperado:",
                    value=th.get("catalyst", ""),
                    key=f"th_cat_{t}",
                    placeholder="Ej: Lanzamiento GTA 6, Q3 earnings, aprobación FDA…",
                )
                tc1, tc2, tc3 = st.columns(3)
                with tc1:
                    new_target = st.number_input(
                        f"🎯 Precio objetivo ({'MXN' if mxn else '$'}):",
                        min_value=0.0, value=float(th.get("target_price", 0)),
                        step=1.0, key=f"th_tgt_{t}", format="%.2f",
                    )
                with tc2:
                    new_stop = st.number_input(
                        f"🛑 Stop loss ({'MXN' if mxn else '$'}):",
                        min_value=0.0, value=float(th.get("stop_loss", 0)),
                        step=1.0, key=f"th_stop_{t}", format="%.2f",
                    )
                with tc3:
                    raw_rev = th.get("review_date", "")
                    try:
                        rev_default = pd.to_datetime(raw_rev).date() if raw_rev else _today_mx() + timedelta(days=90)
                    except Exception:
                        rev_default = _today_mx() + timedelta(days=90)
                    new_review = st.date_input(
                        "📅 Fecha de revisión:",
                        value=rev_default, key=f"th_rev_{t}",
                    )

                new_notes = st.text_input(
                    "💬 Notas adicionales:",
                    value=th.get("notes", ""),
                    key=f"th_notes_{t}",
                )

                if st.button(f"💾 Guardar tesis de {t}", key=f"th_save_{t}",
                             type="primary", width="stretch"):
                    thesis[t] = {
                        "thesis":       new_thesis,
                        "catalyst":     new_catalyst,
                        "target_price": new_target,
                        "stop_loss":    new_stop,
                        "review_date":  str(new_review),
                        "notes":        new_notes,
                        "added_date":   th.get("added_date", str(_today_mx())),
                        "updated_date": str(_today_mx()),
                    }
                    st.session_state["thesis"] = thesis
                    st.success(f"Tesis de {t} guardada.")
                    st.rerun()

            with col_meta:
                # Métricas de la posición
                if new_target > 0:
                    upside = (new_target - price_nat) / price_nat if price_nat > 0 else 0
                    up_c   = C_GREEN if upside > 0 else C_RED
                    kpi_card("Upside a objetivo", f"{upside:+.1%}", accent=up_c)
                avg_nat = _native_avg.get(t, 0.0) if mxn else avg_cost      # stop y costo, misma moneda
                if new_stop > 0 and avg_nat > 0:
                    risk = (new_stop - avg_nat) / avg_nat
                    kpi_card("Riesgo (stop)", f"{risk:.1%}", accent=C_RED)
                kpi_card("P&L actual", f"{pl_pct:+.1%}", accent=clr_pl)

                # Estado de la tesis
                if th.get("review_date"):
                    try:
                        rev = pd.to_datetime(th["review_date"]).date()
                        days_to_rev = (rev - _today_mx()).days
                        if days_to_rev < 0:
                            st.warning(f"⏰ Revisión vencida hace {abs(days_to_rev)}d")
                        elif days_to_rev <= 7:
                            st.warning(f"⏰ Revisión en {days_to_rev}d")
                        else:
                            st.info(f"📅 Revisión en {days_to_rev}d")
                    except Exception:
                        pass

                # Borrar tesis
                if has_thesis:
                    if st.button(f"🗑️ Borrar tesis", key=f"th_del_{t}",
                                 type="secondary", width="stretch"):
                        thesis.pop(t, None)
                        st.session_state["thesis"] = thesis
                        st.rerun()
