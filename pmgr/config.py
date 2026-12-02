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
