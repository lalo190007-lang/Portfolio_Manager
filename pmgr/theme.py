"""Paleta, fuentes, hoja de estilos global y componentes visuales básicos."""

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




# ─────────────────────────────────────────────────────────────
# PALETA Y FUENTES — única fuente de verdad (el CSS global se genera con estos valores)
# ─────────────────────────────────────────────────────────────
C_GREEN = "#3fbf8f"


C_RED = "#e2674a"


C_MUTED = "#8f8b82"


C_DIM = "#6b6861"


C_TEXT = "#f2efe8"


C_BLUE = "#6f9bd8"


C_TEXT2 = "#b4b0a6"


C_GOLD = "#e3b23c"


C_PURPLE = "#b59cf0"


C_ORANGE = "#e8964a"


C_BG = "#0c0e0d"


C_CYAN = "#7cc4d8"


C_LINE = "#4a4844"


C_GREEN_LT = "#8fd9bb"


C_PINK = "#e08fb5"


C_TEXT3 = "#d6d2c8"


C_PURPLE_LT = "#c9a8f5"


C_GREEN_MD = "#6fd0a8"


C_CARD = "#141716"


C_CARD2 = "#121514"


C_GOLD_LT = "#ecc45f"


C_CYAN_LT = "#9ad6e0"


C_ROSE = "#d9577a"


C_PANEL = "#262a28"


C_PANEL_HI = "#1c201e"


C_LINE_HI = "#3a3835"


C_INDIGO = "#8a86d8"


C_RED_STRONG = "#dc2626"


C_RED_DK = "#b91c1c"


C_RED_DKR = "#7f1d1d"


C_GREEN_DKR = "#14532d"


C_GREEN_DK = "#15803d"


RGB_TEXT = "236,232,223"


RGB_GREEN = "63,191,143"


RGB_BLUE = "111,155,216"


RGB_RED = "226,103,74"


RGB_GOLD = "227,178,60"


RGB_BLACK = "0,0,0"


RGB_CARD = "20,23,22"


RGB_MUTED = "143,139,130"


RGB_CARD2 = "18,21,20"


RGB_BG = "12,14,13"


FONT_MONO_Q = "'IBM Plex Mono',monospace"


FONT_MONO = "IBM Plex Mono,monospace"


FONT_SANS = "Instrument Sans,sans-serif"


FONT_MONO_PLOTLY = "IBM Plex Mono, monospace"


FONT_MONO_NAME = "IBM Plex Mono"


# ─────────────────────────────────────────────────────────────
# ESTILOS CSS  (Aesthetic: terminal financiero refinado)
# ─────────────────────────────────────────────────────────────
_CSS_TEMPLATE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=Instrument+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

/* ══════════════════════════════════════════════════════════
   SISTEMA DE DISEÑO — "Tinta y papel"
   Fondo tinta cálido, texto hueso, líneas finas. El color se
   reserva para el significado: jade = gana, terracota = pierde,
   talavera = dato, maíz = acento / interacción.
   ══════════════════════════════════════════════════════════ */
/*ROOT*/

/* ── Base ─────────────────────────────────────────────────── */
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, label {
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
}
.stApp {
    color: var(--text);
    background:
        radial-gradient(1100px 520px at 88% -8%, rgba(227,178,60,0.055), transparent 62%),
        radial-gradient(900px 480px at -6% 4%, rgba(111,155,216,0.045), transparent 60%),
        var(--bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.2rem; max-width: 1380px; }
h1, h2, h3, h4 { font-family: var(--serif); font-weight: 500; letter-spacing: -0.01em; color: var(--text); }
h3 { font-size: 1.25rem; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
a { color: var(--accent); }
code { font-family: var(--mono); color: var(--accent); background: rgba(227,178,60,0.08);
       border-radius: 4px; }
::selection { background: rgba(227,178,60,0.3); }

/* ── Cabecera de página (masthead editorial) ──────────────── */
.pm-masthead {
    display: flex; justify-content: space-between; align-items: flex-end; gap: 16px;
    flex-wrap: wrap; padding-bottom: 14px; margin-bottom: 16px;
    border-bottom: 1px solid var(--border-hi); position: relative;
}
.pm-masthead::after {
    content: ''; position: absolute; left: 0; bottom: -1px; width: 56px; height: 2px;
    background: var(--accent);
}
.pm-kicker {
    font-family: var(--mono); font-size: 0.64rem; font-weight: 500; letter-spacing: 0.22em;
    text-transform: uppercase; color: var(--accent); margin-bottom: 4px;
}
.pm-title {
    font-family: var(--serif); font-size: 2.35rem; font-weight: 500; line-height: 1;
    letter-spacing: -0.02em; color: var(--text); font-variation-settings: 'opsz' 144;
}
.pm-date {
    font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); text-align: right; line-height: 1.6;
}
.pm-date b { color: var(--text-2); font-weight: 500; }
@media (max-width: 640px) {
    .pm-title { font-size: 1.9rem; }
    .pm-date { text-align: left; }
}

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebarNav"]::before {
    content: 'Portfolio Manager';
    display: block; padding: 2px 1.25rem 2px;
    font-family: var(--serif); font-size: 1.32rem; font-weight: 500; letter-spacing: -0.01em;
    color: var(--text); font-variation-settings: 'opsz' 144;
}
[data-testid="stSidebarNav"]::after {
    content: 'Cuaderno de inversión';
    display: block; padding: 0 1.25rem 14px; margin-bottom: 4px;
    font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.2em; text-transform: uppercase;
    color: var(--accent); order: -1;
}
[data-testid="stSidebarNav"] { display: flex; flex-direction: column; }
[data-testid="stSidebarNav"]::before { order: -2; }
[data-testid="stSidebarNav"] > * { order: 0; }
[data-testid="stNavSectionHeader"], [data-testid="stSidebarNavSeparator"] + div header {
    font-family: var(--mono) !important; font-size: 0.6rem !important; font-weight: 500 !important;
    letter-spacing: 0.2em !important; text-transform: uppercase !important; color: var(--text-dim) !important;
}
[data-testid="stSidebarNavLink"] {
    border-radius: var(--radius-sm) !important; border-left: 2px solid transparent;
    transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebarNavLink"] span { font-size: 0.9rem; color: var(--text-2); }
[data-testid="stSidebarNavLink"]:hover { background: rgba(236,232,223,0.04) !important; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: rgba(227,178,60,0.09) !important; border-left-color: var(--accent);
}
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--text); font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    font-size: 0.82rem; line-height: 1.65; color: var(--text-2);
}

/* ── Pestañas internas ────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent; border-bottom: 1px solid var(--border);
    gap: 4px; margin-bottom: 22px; padding: 0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 0; padding: 8px 14px; background: transparent; border: none;
    color: var(--muted); font-weight: 500; font-size: 0.86rem;
}
.stTabs [aria-selected="true"] { color: var(--text) !important; font-weight: 600 !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ── Tarjetas KPI ─────────────────────────────────────────── */
.pm-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px 15px; margin-bottom: 12px; min-width: 0;
    position: relative; overflow: hidden;
    transition: border-color .2s ease, transform .2s ease;
}
.pm-card::before {
    content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 2px;
    background: var(--border-hi);
}
.pm-card:hover { border-color: var(--border-hi); transform: translateY(-1px); }
.pm-card-label {
    font-family: var(--mono); font-size: 0.6rem; font-weight: 500; text-transform: uppercase;
    letter-spacing: 0.16em; color: var(--muted); margin-bottom: 9px;
}
.pm-card-value {
    /* Se adapta al ancho: en filas de 5-6 tarjetas el número no se parte en dos líneas */
    font-family: var(--serif); font-size: clamp(1.15rem, 1.75vw, 2.05rem); font-weight: 500;
    color: var(--text); letter-spacing: -0.02em; line-height: 1.08;
    font-variant-numeric: lining-nums tabular-nums; font-variation-settings: 'opsz' 96;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.pm-card-sub { font-size: 0.74rem; color: var(--muted); margin-top: 7px; line-height: 1.35; }
.pm-card-green::before { background: var(--green); }
.pm-card-red::before   { background: var(--red); }
.pm-card-blue::before  { background: var(--blue); }
.pm-card-amber::before { background: var(--amber); }

/* ── Badges ───────────────────────────────────────────────── */
.badge-pos, .badge-neg, .badge-neu {
    border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600;
    font-family: var(--mono);
}
.badge-pos { color: var(--green); background: rgba(63,191,143,0.12); border: 1px solid rgba(63,191,143,0.25); }
.badge-neg { color: var(--red);   background: rgba(226,103,74,0.12); border: 1px solid rgba(226,103,74,0.25); }
.badge-neu { color: var(--amber); background: rgba(227,178,60,0.10); border: 1px solid rgba(227,178,60,0.22); }

/* ── Encabezado de sección ────────────────────────────────── */
.section-label {
    display: flex; align-items: center; gap: 12px;
    font-family: var(--mono); font-size: 0.66rem; font-weight: 500;
    text-transform: uppercase; letter-spacing: 0.2em; color: var(--text-2);
    margin: 34px 0 16px;
}
.section-label::before {
    content: ''; width: 7px; height: 7px; background: var(--accent); flex-shrink: 0;
    transform: rotate(45deg);
}
.section-label::after {
    content: ''; flex: 1; height: 1px; background: var(--border);
}

/* ── Filas de operaciones ─────────────────────────────────── */
.trade-buy  { color: var(--green); font-weight: 600; font-family: var(--mono); }
.trade-sell { color: var(--red);   font-weight: 600; font-family: var(--mono); }
.trade-hold { color: var(--muted); font-family: var(--mono); }

/* ── Botones ──────────────────────────────────────────────── */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button,
[data-testid="stPopover"] button, [data-testid^="stBaseButton"] {
    border-radius: var(--radius-sm) !important;
    font-family: var(--sans) !important; font-weight: 600 !important; font-size: 0.85rem !important;
    letter-spacing: 0.005em !important;
    transition: background .15s ease, border-color .15s ease, color .15s ease, transform .15s ease !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--accent) !important; color: var(--accent-ink) !important;
    border: 1px solid var(--accent) !important; box-shadow: none !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: #f0c458 !important; border-color: #f0c458 !important; transform: translateY(-1px);
}
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color: var(--accent-ink) !important; }
.stButton > button:not([kind="primary"]), .stDownloadButton > button,
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"],
[data-testid="stPopover"] button {
    background: transparent !important; border: 1px solid var(--border-hi) !important;
    color: var(--text-2) !important;
}
.stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stPopover"] button:hover {
    background: rgba(236,232,223,0.05) !important; border-color: var(--accent) !important;
    color: var(--text) !important;
}
.stButton > button:disabled, [data-testid^="stBaseButton"]:disabled { opacity: 0.4 !important; }

/* ── Campos ───────────────────────────────────────────────── */
div[data-baseweb="input"] > div, div[data-baseweb="base-input"],
div[data-baseweb="select"] > div, div[data-baseweb="textarea"] {
    background: rgba(236,232,223,0.03) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text) !important;
}
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="textarea"]:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(227,178,60,0.12) !important;
}
[data-testid="stWidgetLabel"] p, .stRadio > label p, .stSelectbox label p {
    font-size: 0.78rem !important; color: var(--text-2) !important; font-weight: 500 !important;
}
[data-testid="stNumberInput"] input, [data-testid="stDateInput"] input { font-family: var(--mono) !important; }
[data-baseweb="tag"] {
    background: rgba(227,178,60,0.14) !important; border: 1px solid rgba(227,178,60,0.3) !important;
    border-radius: 4px !important;
}
[data-baseweb="tag"] span { color: var(--text) !important; font-family: var(--mono); font-size: 0.74rem; }

/* ── Contenedores nativos ─────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: var(--radius) !important; border-color: var(--border) !important;
}
[data-testid="stExpander"] details {
    border: 1px solid var(--border) !important; border-radius: var(--radius) !important;
    background: rgba(236,232,223,0.015);
}
[data-testid="stExpander"] summary { font-weight: 500; color: var(--text-2); }
[data-testid="stExpander"] summary:hover { color: var(--text); }
[data-testid="stAlert"], .stAlert {
    border-radius: var(--radius) !important; border: 1px solid var(--border) !important;
}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    border-radius: var(--radius) !important; overflow: hidden !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stPlotlyChart"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-lg) !important;
    overflow: hidden !important;
    transition: border-color 0.2s ease;
}
[data-testid="stPlotlyChart"]:hover { border-color: var(--border-hi) !important; }
.js-plotly-plot .plotly .bg { fill: transparent !important; }
[data-testid="stMetricValue"] {
    font-family: var(--serif) !important; font-size: 1.6rem !important; font-weight: 500 !important;
    font-variant-numeric: lining-nums tabular-nums;
}
[data-testid="stMetricLabel"] {
    font-family: var(--mono) !important; font-size: 0.62rem !important; color: var(--muted) !important;
    text-transform: uppercase !important; letter-spacing: 0.16em !important;
}
hr { border-color: var(--border) !important; }

/* ── Scrollbar ────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(236,232,223,0.14); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(227,178,60,0.5); }

/* ── Punto "en vivo" ──────────────────────────────────────── */
@keyframes _lp { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.35;transform:scale(.65)} }
.live-dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--green);
    display: inline-block; vertical-align: middle; margin-right: 7px;
    animation: _lp 2.4s ease-in-out infinite;
}
.glow-green, .glow-red, .glow-blue { text-shadow: none; }

/* ── Tarjetas de mercado ──────────────────────────────────── */
@keyframes _fi2 { from{opacity:0;transform:translateY(5px)} to{opacity:1;transform:none} }
.mp-card {
    transition: transform .2s ease, border-color .2s ease;
    animation: _fi2 .28s ease-out both;
}
.mp-card:hover { transform: translateY(-2px); }

.ticker-chip {
    display: inline-flex; align-items: center;
    background: rgba(111,155,216,.12); border: 1px solid rgba(111,155,216,.28);
    border-radius: 4px; padding: 2px 8px;
    font-family: var(--mono); font-size: .7rem; font-weight: 600;
    color: var(--blue); letter-spacing: .04em;
}

/* ── Tipografía de portada ────────────────────────────────── */
.hero-title {
    font-family: var(--serif); font-size: 2rem; font-weight: 500; letter-spacing: -0.02em;
    color: var(--text); line-height: 1; margin-bottom: 4px;
}
.hero-sub {
    font-size: 0.66rem; color: var(--muted); font-family: var(--mono);
    letter-spacing: 0.18em; text-transform: uppercase;
}
.pm-serif { font-family: var(--serif) !important; font-variant-numeric: lining-nums tabular-nums;
            font-variation-settings: 'opsz' 144; }
</style>
"""


C_SURFACE = "#101312"
C_ACCENT_INK = "#1a1405"
FONT_SERIF_CSS = "'Fraunces', 'Iowan Old Style', Georgia, serif"
FONT_SANS_CSS = "'Instrument Sans', -apple-system, 'Segoe UI', sans-serif"
FONT_MONO_CSS = "'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace"

# Variables CSS (:root) generadas desde las constantes de arriba: cambiar un color aquí
# lo cambia en toda la hoja de estilos. El resto del CSS usa var(--nombre).
_ROOT_TOKENS = [
    ("--bg", C_BG), ("--surface", C_SURFACE), ("--card", C_CARD), ("--card-hi", C_PANEL_HI),
    ("--border", f"rgba({RGB_TEXT},0.09)"), ("--border-hi", f"rgba({RGB_TEXT},0.22)"),
    ("--accent", C_GOLD), ("--accent-ink", C_ACCENT_INK), ("--green", C_GREEN), ("--red", C_RED),
    ("--blue", C_BLUE), ("--amber", C_GOLD), ("--purple", C_PURPLE), ("--muted", C_MUTED),
    ("--muted-2", C_LINE), ("--text", C_TEXT), ("--text-2", C_TEXT2), ("--text-dim", C_DIM),
    ("--serif", FONT_SERIF_CSS), ("--sans", FONT_SANS_CSS), ("--mono", FONT_MONO_CSS),
    ("--radius-sm", "6px"), ("--radius", "10px"), ("--radius-lg", "14px"),
    ("--shadow", f"0 1px 0 rgba({RGB_TEXT},0.03) inset, 0 10px 30px rgba({RGB_BLACK},0.35)"),
]


def _root_css() -> str:
    return ":root {\n" + "\n".join(f"    {k}: {v};" for k, v in _ROOT_TOKENS) + "\n}"


GLOBAL_CSS = _CSS_TEMPLATE.replace("/*ROOT*/", _root_css())


def inject_css() -> None:
    """Inyecta la hoja de estilos global (se llama en cada ejecución del script)."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# COMPONENTES UI
# ─────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=f"rgba({RGB_BLACK},0)",
    plot_bgcolor=f"rgba({RGB_BLACK},0)",
    font_family=FONT_MONO_PLOTLY,
    font_color=C_MUTED,
    margin=dict(t=40, b=40, l=50, r=20),
    colorway=[C_BLUE, C_GREEN, C_GOLD, C_PURPLE, C_ORANGE, C_CYAN, C_PINK,
              C_RED, C_GREEN_LT, C_PURPLE_LT],
    legend=dict(
        bgcolor=f"rgba({RGB_CARD},0.85)",
        bordercolor=f"rgba({RGB_TEXT},0.08)",
        borderwidth=1,
        font=dict(color=C_TEXT2, size=11),
    ),
    xaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.05)", showgrid=True, zerolinecolor=f"rgba({RGB_TEXT},0.08)"),
    yaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.05)", showgrid=True, zerolinecolor=f"rgba({RGB_TEXT},0.08)"),
    hovermode="x unified",
    hoverlabel=dict(
        bgcolor=f"rgba({RGB_CARD},0.97)",
        font_color=C_TEXT,
        font_family=FONT_MONO_PLOTLY,
        font_size=12,
        bordercolor=f"rgba({RGB_TEXT},0.12)",
    ),
)


PLOTLY_CONFIG = {
    "displayModeBar": "hover",   # siempre visible tapaba los títulos de las gráficas
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> None:
    accent_style = f"color: {accent};" if accent else ""
    _cls = ""
    if accent == C_GREEN:   _cls = "pm-card-green"
    elif accent == C_RED: _cls = "pm-card-red"
    elif accent == C_BLUE: _cls = "pm-card-blue"
    elif accent == C_GOLD: _cls = "pm-card-amber"
    st.markdown(f"""
    <div class="pm-card {_cls}">
        <div class="pm-card-label">{label}</div>
        <div class="pm-card-value" style="{accent_style}">{value}</div>
        {"<div class='pm-card-sub'>" + sub + "</div>" if sub else ""}
    </div>
    """, unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section-label">{title}</div>', unsafe_allow_html=True)


def badge(value: float, fmt: str = ".2%", threshold: float = 0.0) -> str:
    s = f"{value:{fmt}}"
    if value > threshold:
        return f'<span class="badge-pos">▲ {s}</span>'
    elif value < threshold:
        return f'<span class="badge-neg">▼ {s}</span>'
    else:
        return f'<span class="badge-neu">— {s}</span>'


# ─────────────────────────────────────────────────────────────
# TAB 1: DASHBOARD EN VIVO
# ─────────────────────────────────────────────────────────────


# Keys of PLOTLY_LAYOUT that conflict when we pass custom versions
_LAYOUT_CONFLICT_KEYS = frozenset({
    "template","paper_bgcolor","plot_bgcolor","font_family","font_color",
    "margin","legend","xaxis","yaxis","hovermode","hoverlabel",
})


def _pl(*exclude):
    """Return PLOTLY_LAYOUT minus any keys we want to override."""
    skip = _LAYOUT_CONFLICT_KEYS | set(exclude)
    return {k: v for k, v in PLOTLY_LAYOUT.items() if k not in skip}


# ─────────────────────────────────────────────────────────────
# ANIMACIONES DE CARGA
# ─────────────────────────────────────────────────────────────

def loading_animation(msg: str = "Cargando…") -> None:
    """Barra de progreso animada con mensaje personalizado."""
    import time
    bar = st.progress(0, text=f"⏳ {msg}")
    for i in range(0, 101, 5):
        bar.progress(i, text=f"⏳ {msg} ({i}%)")
        time.sleep(0.02)
    bar.empty()
