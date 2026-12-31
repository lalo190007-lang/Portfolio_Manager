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
from pmgr.pages.builder import (
    tab_builder,
)
from pmgr.pages.rebalance import (
    tab_rebalance,
)
from pmgr.pages.sidebar import (
    sidebar,
)
from pmgr.components import render_fx_notices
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

    # Sin posiciones y sin pesos objetivo → bienvenida. Un portafolio recién construido (solo pesos objetivo,
    # sin transacciones) sí entra a todas las páginas: Rebalanceo arma su plan de compra inicial.
    if holdings_df().empty and not (st.session_state.get("target_weights") or {}):
        # Construir también está disponible aquí: es justo para quien aún no tiene nada y quiere armar un portafolio
        # (en modo privado no: edita datos).
        first = st.Page(_page_onboarding, title="Inicio", icon="👋", url_path="inicio", default=True)
        if is_private():
            nav = st.navigation([first], position="hidden")
        else:
            nav = st.navigation({"Empezar": [first, st.Page(tab_builder, title="Construir",
                                                            icon=":material/construction:", url_path="construir")]},
                                position="sidebar")
            if nav.title == "Construir":
                _render_masthead(nav.title)
        nav.run()
        return

    sections: dict[str, list] = {}
    nav_pages: dict = {}
    for i, (section_name, title, icon, fn, path) in enumerate(visible_pages(APP_PAGES)):
        page = st.Page(fn, title=title, icon=icon, url_path=path, default=(i == 0))
        sections.setdefault(section_name, []).append(page)
        nav_pages[path] = page
    st.session_state["_nav_pages"] = nav_pages        # para enlaces entre páginas (p. ej. Performance → Portfolio)
    nav = st.navigation(sections, position="sidebar")
    render_summary_bar()
    render_fx_notices()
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
    st.caption("¿Todavía no tienes posiciones? Abre **Construir** (menú lateral) para armar un portafolio desde cero "
               "por mercados, con su lista de compra.")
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
    ("Gestión",  "Construir",   ":material/construction:", tab_builder,       "construir"),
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
    # Construir (los mercados e inclusiones/exclusiones se inicializan dentro de la página)
    "bld_profile": "Balanceado", "bld_max_assets": 12, "bld_max_w": 20, "bld_strategy": "SmartCluster",
    "bld_years": 3, "bld_cetes_manual": 9.0,
    "bld_cap_ccy": "MXN", "bld_whole": True, "bld_capital_mxn": 0.0,
    "bld_capital_usd": 0.0, "bld_new_name": "", "bld_search": "", "bld_lists": ["base"], "bld_f_sector": [],
    "bld_f_ind": [], "bld_f_cap": [], "bld_bench": "SPY", "bld_bench_custom": "", "bld_min_w": 0.0,
    "bld_max_sector": 100, "bld_max_vol": 0.0, "bld_max_beta": 0.0, "bld_min_dy": 0.0, "bld_fixed": [], "bld_fixed_w": {}, "bld_mc_sc": "Neutral", "bld_mc_manual": 8.0,
    "bld_mc_lam_Conservador": 0.0, "bld_mc_lam_Neutral": 0.20, "bld_mc_lam_Optimista": 0.40,
    "bld_est_on": False, "bld_est_w_analyst": 45, "bld_est_w_fund": 30, "bld_est_w_risk": 25, "bld_est_haircut": 30,
    "bld_est_up_cap": 60, "bld_est_g_cap": 15, "bld_est_reval": 25, "bld_est_val_cap": 8, "bld_est_sharpe": 0.20,
    "bld_est_tech_cap": 3.0, "bld_est_fx_mode": "Paridad de tasas (CETES vs T-Bill)", "bld_est_fx_manual": 0.0,
    "bld_mc_monthly": 0.0, "bld_mc_goal": 0.0, "bld_oos_years": 1,
    "bld_fee_usa_pct": 0.0, "bld_fee_usa_min": 0.0, "bld_fee_usa_fixed": 0.0, "bld_fee_usa_iva": 0.0,
    "bld_fee_mex_pct": 0.25, "bld_fee_mex_min": 0.0, "bld_fee_mex_fixed": 0.0, "bld_fee_mex_iva": 16.0, "bld_fee_warn": 1.0, "bld_f_types": [], "bld_f_dy": 0.0, "bld_f_liq": "Cualquiera", "bld_excl": [],
    **{f"bld_alloc_{m}": v for m, v in (("USA", 40), ("Mexico", 25), ("Fibras", 15), ("RentaFija", 15), ("Criptos", 5))},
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

for _name in ['pmgr.ai', 'pmgr.alerts', 'pmgr.buildcore', 'pmgr.buildlab', 'pmgr.catalog', 'pmgr.components', 'pmgr.config', 'pmgr.data', 'pmgr.engine', 'pmgr.fees', 'pmgr.mktcal', 'pmgr.optimizer', 'pmgr.pages.alerts', 'pmgr.pages.analytics', 'pmgr.pages.builder', 'pmgr.pages.builder_analysis', 'pmgr.pages.dashboard', 'pmgr.pages.discover', 'pmgr.pages.editor', 'pmgr.pages.market', 'pmgr.pages.onboarding', 'pmgr.pages.performance', 'pmgr.pages.rebalance', 'pmgr.pages.sidebar', 'pmgr.pages.stock', 'pmgr.pages.thesis', 'pmgr.perfcalc', 'pmgr.storage', 'pmgr.theme', 'pmgr.universe']:
    for _k, _v in vars(_importlib.import_module(_name)).items():
        if not _k.startswith("__") and _k not in globals():
            globals()[_k] = _v


if __name__ == "__main__":
    main()
