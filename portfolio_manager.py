"""
╔══════════════════════════════════════════════════════════════╗
║          PORTFOLIO MANAGER  ·  Gestión & Rebalanceo          ║
║          Seguimiento · Comparación vs Benchmark              ║
╚══════════════════════════════════════════════════════════════╝

Uso: python -m streamlit run portfolio_manager.py
"""

import os
import sys
import json
import warnings
import traceback

# Garantiza que el paquete `pmgr/` (junto a este archivo) se encuentre sin importar desde dónde se lance.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests
from io import StringIO

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Manager",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",   # abierta en computadora, cerrada en celular
)

from pmgr.theme import (
    C_DIM,
    FONT_MONO,
    inject_css,
)
from pmgr.config import (
    _now_mx,
)
from pmgr.engine import (
    holdings_df,
    init_state,
)
from pmgr.pages.alerts import (
    tab_alerts,
)
from pmgr.pages.analytics import (
    tab_analytics,
)
from pmgr.pages.dashboard import (
    tab_dashboard,
)
from pmgr.pages.editor import (
    tab_editor,
)
from pmgr.pages.market import (
    render_market_bar,
    tab_market_overview,
)
from pmgr.pages.onboarding import (
    show_onboarding,
)
from pmgr.pages.performance import (
    tab_performance,
)
from pmgr.pages.rebalance import (
    tab_rebalance,
)
from pmgr.pages.sidebar import (
    sidebar,
)
from pmgr.pages.summarybar import (
    render_summary_bar,
)
from pmgr.clientjs import (
    inject_client_js,
)
from pmgr.privacy import (
    init_private_from_url,
    is_private,
    private_css,
    visible_pages,
)
from pmgr.pages.stock import (
    tab_stock_deep_dive,
)
from pmgr.pages.thesis import (
    tab_thesis,
)
from pmgr.storage import (
    autoload_last_portfolio,
    autosave_portfolio,
)

inject_css()   # hoja de estilos global: en cada ejecución del script


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main() -> None:
    init_state()
    init_private_from_url()
    autoload_last_portfolio()
    # Un cambio seguido de st.rerun() no llega al final de main: se guarda aquí
    autosave_portfolio()
    _flash = st.session_state.pop("_flash", None)
    if _flash:
        st.toast(_flash)
    try:
        _main_body()
    finally:
        autosave_portfolio()


def _main_body() -> None:
    sidebar()
    _keep_widget_state()
    if is_private():
        st.markdown(private_css(), unsafe_allow_html=True)
    inject_client_js(private=is_private())      # animación de cifras, barra fija y modo privado (0 px)

    if holdings_df().empty:
        nav = st.navigation([st.Page(_page_onboarding, title="Inicio", icon="👋",
                                     url_path="inicio", default=True)],
                           position="hidden")
        nav.run()
        return

    sections: dict[str, list] = {}
    for i, (section_name, title, icon, fn, path) in enumerate(visible_pages(APP_PAGES)):
        sections.setdefault(section_name, []).append(
            st.Page(fn, title=title, icon=icon, url_path=path, default=(i == 0)))
    nav = st.navigation(sections, position="sidebar")
    render_summary_bar()
    _render_masthead(nav.title)
    render_market_bar()
    nav.run()


_MESES_LARGO = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                "septiembre", "octubre", "noviembre", "diciembre"]


_DIAS_LARGO = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def _render_masthead(title: str) -> None:
    """Cabecera tipo periódico: sección, título de la página, fecha y portafolio."""
    group = next((g for g, t, *_ in APP_PAGES if t == title), "")
    now = _now_mx()
    pname = st.session_state.get("portfolio_name", "") or "sin guardar"
    st.markdown(
        f"<div class='pm-masthead'><div><div class='pm-kicker'>{group}</div>"
        f"<div class='pm-title'>{title}</div></div>"
        f"<div class='pm-date'>{_DIAS_LARGO[now.weekday()]} {now.day} de "
        f"{_MESES_LARGO[now.month - 1]} de {now.year}<br><b>{pname}</b></div></div>",
        unsafe_allow_html=True)


def _page_onboarding() -> None:
    show_onboarding()
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
        f"color:{C_DIM};text-transform:uppercase;font-family:{FONT_MONO};"
        "margin-bottom:12px;'>EMPEZAR — AÑADE TU PRIMERA POSICIÓN</div>",
        unsafe_allow_html=True)
    tab_editor()


# Solo se ejecuta la página abierta (antes st.tabs corría las 9 en cada clic).
APP_PAGES = [
    ("Monitor",  "Dashboard",   ":material/space_dashboard:", tab_dashboard,       "dashboard"),
    ("Monitor",  "Mercado",     ":material/public:", tab_market_overview, "mercado"),
    ("Análisis", "Por Acción",  ":material/query_stats:", tab_stock_deep_dive, "accion"),
    ("Análisis", "Performance", ":material/trending_up:", tab_performance,     "performance"),
    ("Análisis", "Técnico",     ":material/candlestick_chart:", tab_analytics,       "tecnico"),
    ("Gestión",  "Portfolio",   ":material/work:", tab_editor,          "portfolio"),
    ("Gestión",  "Rebalanceo",  ":material/balance:", tab_rebalance,       "rebalanceo"),
    ("Gestión",  "Tesis",       ":material/edit_note:", tab_thesis,          "tesis"),
    ("Gestión",  "Alertas",     ":material/notifications:", tab_alerts,          "alertas"),
]


# Ajustes que se conservan al cambiar de página (Streamlit borra el estado de
# los controles que no se dibujan). Valor = default inicial (None = sin default).
_KEEP_WIDGETS = {
    "rf_source": "T-Bill EE.UU. (USD)",
    "pulse_table_mode": False,
    "deepdive_ticker": None, "dd_period": "1A",
    "extra_bench_input": "",
    "analytics_years": 2, "bb_ticker_sel": None,
    "reb_view": "Rebalancear", "reb_source": "Mis pesos objetivo",
    "reb_idea": "Sugerencias de swaps",
    "reb_mode": "Comprar y vender", "reb_cap": 0.0, "reb_comm": 0.0,
    "reb_min": 10.0, "reb_drift": 0,
    "opt_strategy": "SmartCluster", "opt_maxw": 25, "opt_extra": "", "opt_locked": [],
    "opt_keep_all": True, "opt_limit_n": False, "opt_stability": "Moderado",
    "reb_min_hold": 30,
    "dash_range": "MAX", "dash_pnl_mode": "$",
}


def _keep_widget_state() -> None:
    for k, default in _KEEP_WIDGETS.items():
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
        elif default is not None:
            st.session_state[k] = default

# ─────────────────────────────────────────────────────────────
# Compatibilidad: expone en este módulo todo lo definido en pmgr, para que scripts y pruebas
# que hacen `import portfolio_manager as pm` sigan encontrando cada función.
# ─────────────────────────────────────────────────────────────
import importlib as _importlib

for _name in ['pmgr.ai', 'pmgr.alerts', 'pmgr.components', 'pmgr.config', 'pmgr.data', 'pmgr.engine', 'pmgr.mktcal', 'pmgr.optimizer', 'pmgr.pages.alerts', 'pmgr.pages.analytics', 'pmgr.pages.dashboard', 'pmgr.pages.discover', 'pmgr.pages.editor', 'pmgr.pages.market', 'pmgr.pages.onboarding', 'pmgr.pages.performance', 'pmgr.pages.rebalance', 'pmgr.pages.sidebar', 'pmgr.pages.stock', 'pmgr.pages.thesis', 'pmgr.perfcalc', 'pmgr.storage', 'pmgr.theme']:
    for _k, _v in vars(_importlib.import_module(_name)).items():
        if not _k.startswith("__") and _k not in globals():
            globals()[_k] = _v


if __name__ == "__main__":
    main()
