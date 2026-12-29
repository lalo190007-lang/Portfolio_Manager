"""Constantes, zona horaria y utilidades mínimas sin dependencias."""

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




PORTFOLIO_DIR = "pm_portfolios"


os.makedirs(PORTFOLIO_DIR, exist_ok=True)


_ANTHROPIC_KEY_FILE = os.path.join(PORTFOLIO_DIR, ".anthropic_key")


_BANXICO_TOKEN_FILE  = os.path.join(PORTFOLIO_DIR, ".banxico_token")


TRADING_DAYS = 252


# El servidor de Streamlit Cloud corre en UTC; el usuario vive en CDMX.
_MX_TZ = "America/Mexico_City"


_NY_TZ = "America/New_York"


def _now_mx() -> pd.Timestamp:
    return pd.Timestamp.now(tz=_MX_TZ)


def _today_mx() -> date:
    return _now_mx().date()


def _today_dt() -> datetime:
    """datetime naive con la hora actual de CDMX (para rangos de históricos)."""
    return _now_mx().tz_localize(None).to_pydatetime()


CASH_TICKER = "CASH"


def _txns_fingerprint(obj) -> str:
    import hashlib
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ─────────────────────────────────────────────────────────────
# MONEDA DE COTIZACIÓN
# ─────────────────────────────────────────────────────────────
# El portafolio se mide en USD. Los tickers de la BMV (sufijo .MX, incluidos los fondos GBM) cotizan en
# MXN: la capa de datos los convierte a USD con el tipo de cambio de cada fecha, y todo lo que se
# captura a mano para ellos (precio de compra/venta, dividendos, alertas de precio, objetivo y stop
# de la tesis) se escribe en MXN, que es la moneda en que cotiza el activo.
MXN_SUFFIX = ".MX"


def is_mxn_ticker(ticker) -> bool:
    """True si el ticker cotiza en pesos (sufijo .MX)."""
    return str(ticker or "").strip().upper().endswith(MXN_SUFFIX)


def quote_ccy(ticker) -> str:
    """Moneda en que cotiza (y en que se captura a mano) un ticker: 'MXN' o 'USD'."""
    return "MXN" if is_mxn_ticker(ticker) else "USD"
