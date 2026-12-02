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
)
from pmgr.engine import (
    _split_label,
    adjusted_transactions_df,
)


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
        st.info(
            f"✂️ **{r['Ticker']}** hizo un split {_split_label(f)} el {r['Date']:%d/%m/%Y} "
            f"({'manual' if r['Source'] == 'manual' else 'detectado en yfinance'}). "
            f"Ajusté {r['Txns']} "
            f"{'transacciones anteriores' if r['Txns'] != 1 else 'transacción anterior'} "
            f"(títulos ×{f:g}, {price_txt}) solo al calcular: "
            f"tu log guardado no cambió y el costo total y el P&L realizado quedan igual. "
            f"Detalle y tabla manual en Portfolio → ✂️ Splits.")
