"""Paleta, fuentes, hoja de estilos global y componentes visuales básicos."""

import os
import json
import contextlib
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

from pmgr.glossary import wrap as _gl_wrap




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
[data-testid="stHeader"] { background: var(--bg); }
/* Streamlit >= 1.67 bajó el texto de párrafos, botones y campos de 16 a 14 px: se conserva el tamaño anterior */
[data-testid="stMarkdownContainer"] p { font-size: 1rem; }
[data-testid="stCaptionContainer"] p { font-size: 0.875rem; }
[data-testid^="stBaseButton"] p, [data-testid="stPopover"] button p { font-size: 1rem; }
[data-testid="stTextInputField"], [data-testid="stNumberInputField"], [data-testid="stDateInputField"],
[data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input, textarea { font-size: 1rem; }
[data-testid="stIconMaterial"] { font-size: 1.25rem; }
[data-testid="stMarkdownContainer"] > hr { margin-bottom: 16px; }   /* antes el contenedor del divisor restaba 16 px (margen -16) */

[data-testid="stMainBlockContainer"], .block-container { padding-top: calc(2.2rem + 16px); max-width: 1380px; }   /* +16 px: 1.69 ya no reserva el hueco de los bloques invisibles */
h1, h2, h3, h4 { font-family: var(--serif); font-weight: 500; letter-spacing: -0.01em; color: var(--text); }
h3 { font-size: 1.25rem; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
a { color: var(--accent); }
code { font-family: var(--mono); color: var(--accent); background: rgba(227,178,60,0.08);
       border-radius: 4px; }
::selection { background: rgba(227,178,60,0.3); }

/* ── Cabecera de página (masthead editorial, UNA línea) ───── */
.pm-masthead {
    display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 12px;
    padding-bottom: 14px; margin-bottom: 16px;
    border-bottom: 1px solid var(--border-hi); position: relative;
}
.pm-masthead::after {
    content: ''; position: absolute; left: 0; bottom: -1px; width: 56px; height: 2px;
    background: var(--accent);
}
.pm-title {
    font-family: var(--serif); font-size: 2.35rem; font-weight: 500; line-height: 1;
    letter-spacing: -0.02em; color: var(--text); font-variation-settings: 'opsz' 144;
    margin-right: 2px;
}
.pm-meta {
    font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); line-height: 1.6;
}
.pm-meta b { color: var(--text-2); font-weight: 500; }
.pm-sep { color: var(--muted-2); font-family: var(--mono); font-size: 0.8rem; }
.pm-mk { display: inline-flex; align-items: center; align-self: center; white-space: nowrap; }
.pm-mkt {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 2px 10px; border-radius: 999px;
    color: var(--c); background: rgba(var(--rgb), 0.07); border: 1px solid rgba(var(--rgb), 0.28);
    font-family: var(--mono); font-size: 0.66rem; font-weight: 700; letter-spacing: 0.1em;
}
.pm-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--c); box-shadow: 0 0 7px var(--c); display: inline-block; }
/* ⓘ: el detalle del mercado se abre al pasar el cursor y, en celular, al TOCAR (clientjs.py alterna .pm-open) */
.pm-info {
    display: inline-flex; align-items: center; margin-left: -4px; padding: 6px;
    color: var(--muted); cursor: pointer; outline: none; border-radius: 50%; -webkit-tap-highlight-color: transparent;
}
.pm-info:hover, .pm-info.pm-open { color: var(--text); }
.pm-tip {
    display: none; position: absolute; left: 0; top: calc(100% + 8px); z-index: 2000;
    width: min(100%, 520px); box-sizing: border-box; padding: 10px 14px; cursor: default;
    background: var(--card-hi); border: 1px solid var(--border-hi); border-radius: var(--radius-sm);
    box-shadow: 0 10px 28px rgba(0,0,0,0.45);
    color: var(--text-2); font-family: var(--mono); font-size: 0.72rem; line-height: 1.75; letter-spacing: 0;
    text-transform: none; font-weight: 400; white-space: normal;
}
.pm-tip div { padding: 1px 0; }
.pm-tip b { color: var(--text); font-weight: 600; }
.pm-info.pm-open .pm-tip { display: block; }
@media (hover: hover) { .pm-info:hover .pm-tip { display: block; } }
html:not([data-pm-ready]) .pm-info:focus-within .pm-tip { display: block; }      /* sin script: se abre con el foco */
[data-testid="stElementContainer"]:has(.pm-masthead) { position: relative; z-index: 3000; }
@media (max-width: 640px) {
    .pm-title { font-size: 1.9rem; }
    .pm-sep { display: none; }          /* al partirse en dos líneas, el punto quedaría colgado */
    .pm-masthead { gap: 6px 14px; }
}
/* hueco de «N avisos»: vacío no ocupa espacio (si no, el hueco entre bloques agregaría altura) */
.st-key-pm_notices:empty, [data-testid="stLayoutWrapper"]:has(> .st-key-pm_notices:empty) { display: none; }
/* «N avisos»: una línea discreta, cerrada por omisión */
.st-key-pm_notices [data-testid="stExpander"] details { background: transparent; }
.st-key-pm_notices [data-testid="stExpander"] summary { padding: 6px 12px; font-size: 0.82rem; }
.st-key-pm_notices [data-testid="stExpander"] summary p { font-size: 0.82rem !important; }

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
    width: 256px !important; min-width: 256px !important;      /* el ancho por defecto pasó de 256 a 300 px en 1.69 */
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
/* Streamlit >= 1.67: el texto del menú va en <p> (heredaba la tipografía de las notas) y las secciones traen una flecha */
[data-testid="stNavSectionHeader"] p, [data-testid="stSidebarNavLink"] p {
    font-family: inherit !important; font-size: inherit !important; color: inherit !important;
    font-weight: inherit !important; letter-spacing: inherit !important; text-transform: inherit !important;
    line-height: inherit; margin: 0 !important;
}
[data-testid="stSidebarNavLink"] p { font-size: 0.9rem !important; font-family: var(--sans) !important; }
[data-testid="stNavSectionHeader"] [data-testid="stIconMaterial"] { display: none !important; }
[data-testid="stNavSectionHeader"] { pointer-events: none; }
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
/* Streamlit >= 1.67 dibuja las pestañas con react-aria (ya no existe data-baseweb="tab") */
[data-testid="stTabs"] [role="tablist"] {
    background: transparent; border-bottom: 1px solid var(--border) !important;
    gap: 4px !important; margin-bottom: 22px; padding: 0;
}
[data-testid="stTab"] {
    border-radius: 0; padding: 8px 14px !important; background: transparent; border: none;
    color: var(--muted); font-weight: 500; font-size: 0.86rem;
}
[data-testid="stTab"] p { font-size: 0.86rem !important; color: inherit !important; font-weight: inherit !important; }
[data-testid="stTab"][aria-selected="true"] { color: var(--text) !important; font-weight: 600 !important; }
[data-testid="stTab"] .react-aria-SelectionIndicator { background: var(--accent) !important; height: 2px; }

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
/* Streamlit >= 1.67 dibuja los campos con react-aria (ya no existe data-baseweb) */
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stTextAreaRootElement"],
[data-testid="stSelectbox"] [role="group"][data-rac], [data-testid="stMultiSelect"] [role="group"][data-rac] {
    background: rgba(236,232,223,0.03) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text) !important;
}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stSelectbox"] [role="group"][data-rac]:focus-within, [data-testid="stMultiSelect"] [role="group"][data-rac]:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(227,178,60,0.12) !important;
}
[data-testid="stWidgetLabel"] p, .stRadio > label p, .stSelectbox label p {
    font-size: 0.78rem !important; color: var(--text-2) !important; font-weight: 500 !important;
}
[data-testid="stNumberInput"] input, [data-testid="stDateInput"] input { font-family: var(--mono) !important; }
/* 1.69 mete las etiquetas del multiselect en una sola fila con scroll; se restituye el ajuste en varias líneas */
[data-testid="stMultiSelectTagsContainer"] { flex-wrap: wrap !important; overflow: visible !important; align-content: flex-start; padding-bottom: 5px; }
[data-testid="stMultiSelect"] [role="group"][data-rac] { height: auto !important; max-height: none !important; min-height: 40px; }
[data-testid="stNumberInputStepDown"] { border-left: 1px solid var(--border); border-radius: 0; }   /* el separador entre el campo y los botones − / + */
[data-testid="stRadioGroup"][data-orientation="horizontal"] { row-gap: 0; }   /* 1.69 separa 16 px las filas de un radio horizontal que se parte en líneas */
[data-testid="stMultiSelect"] [data-tag] {
    background: rgba(227,178,60,0.14) !important; border: 1px solid rgba(227,178,60,0.3) !important;
    border-radius: 4px !important;
}
[data-testid="stMultiSelect"] [data-tag] span { color: var(--text) !important; font-family: var(--mono); font-size: 0.74rem; }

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
    container-type: inline-size;      /* para que el precio se ajuste al ancho de la tarjeta (cqw) */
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
/* ── Glosario: explicación al pasar el cursor ─────────────── */
.pm-gl {
    position: relative; cursor: help; outline: none;
    border-bottom: 1px dotted var(--muted-2);
}
.pm-gl::after {
    content: attr(data-tip);
    position: absolute; left: 0; top: calc(100% + 8px); z-index: 2000;
    width: max-content; max-width: min(280px, 70vw);
    padding: 9px 12px; border-radius: var(--radius-sm);
    background: var(--card-hi); border: 1px solid var(--border-hi);
    box-shadow: 0 10px 28px rgba(0,0,0,0.45);
    color: var(--text); font-family: var(--sans); font-size: 0.78rem; font-weight: 400;
    line-height: 1.45; letter-spacing: 0; text-transform: none; text-align: left; white-space: normal;
    opacity: 0; transform: translateY(-3px); pointer-events: none;
    transition: opacity .15s ease, transform .15s ease;
}
.pm-gl:hover::after, .pm-gl:focus::after { opacity: 1; transform: none; }
/* el tooltip debe quedar por encima de las tarjetas vecinas (cada columna es su propio contexto de apilado) */
[data-testid="stColumn"]:has(.pm-gl:hover), [data-testid="stColumn"]:has(.pm-gl:focus),
[data-testid="stHorizontalBlock"]:has(.pm-gl:hover), [data-testid="stElementContainer"]:has(.pm-gl:hover),
[data-testid="stHorizontalBlock"]:has(.pm-gl:focus), [data-testid="stElementContainer"]:has(.pm-gl:focus) {
    position: relative; z-index: 3000;
}
.pm-card { overflow: visible; }
.pm-card::before { top: 10px; bottom: 10px; border-radius: 2px; }

/* ── Barra de resumen fija ────────────────────────────────── */
.pm-sticky {
    display: flex; align-items: center; flex-wrap: wrap; gap: 4px 18px;
    padding: 8px 14px; margin: 0 0 12px;
    background: #0c0e0d;
    border: 1px solid var(--border-hi); border-radius: var(--radius);
    font-family: var(--mono); font-size: 0.74rem; color: var(--text-2);
    box-shadow: 0 6px 20px rgba(0,0,0,0.35);
}
.pm-sticky .pm-st-k { color: var(--text-dim); font-size: 0.58rem; letter-spacing: 0.16em; text-transform: uppercase; margin-right: 6px; }
.pm-sticky .pm-st-v { color: var(--text); font-weight: 600; }
.pm-sticky .pm-st-sep { width: 1px; height: 16px; background: var(--border-hi); }
.pm-sticky .pm-st-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.pm-sticky .pm-st-r { margin-left: auto; }
@media (max-width: 640px) {
    .pm-sticky { gap: 2px 12px; padding: 6px 10px; font-size: 0.68rem; }
    .pm-sticky .pm-st-hide-sm, .pm-sticky .pm-st-sep { display: none; }
}

/* ── Tarjetas en fila de 4: en celular van de 2 en 2 ────────── */
@media (max-width: 760px) {
    [class*="st-key-kpi4"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 8px !important; }
    [class*="st-key-kpi4"] [data-testid="stColumn"] { flex: 1 1 calc(50% - 8px) !important; min-width: calc(50% - 8px) !important; width: calc(50% - 8px) !important; }
    /* tablas compactas (data_table): más angostas para que quepan sin deslizar */
    .pm-dt table { font-size: 0.7rem !important; }
    .pm-dt th, .pm-dt td { padding: 7px 6px !important; }
    .pm-dt th { white-space: normal !important; font-size: 0.56rem !important; letter-spacing: .3px !important; }
}

/* ── Estados vacíos y de carga ────────────────────────────── */
.pm-empty {
    display: flex; flex-direction: column; align-items: center; text-align: center;
    padding: 34px 20px; margin: 8px 0 16px;
    border: 1px dashed var(--border-hi); border-radius: var(--radius-lg);
    background: radial-gradient(520px 160px at 50% 0%, rgba(227,178,60,0.05), transparent 70%), var(--card);
}
.pm-empty-ic { font-size: 1.9rem; line-height: 1; margin-bottom: 10px; opacity: 0.9; }
.pm-empty-t { font-family: var(--serif); font-size: 1.25rem; font-weight: 500; color: var(--text); margin-bottom: 4px; }
.pm-empty-s { font-size: 0.86rem; color: var(--text-2); max-width: 520px; line-height: 1.5; }
.pm-empty-h { margin-top: 12px; font-family: var(--mono); font-size: 0.68rem; letter-spacing: 0.12em;
              text-transform: uppercase; color: var(--accent); }
@keyframes pm-shimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }
.pm-skel-row { display: grid; gap: 12px; margin: 6px 0 14px; }
.pm-skel {
    height: 86px; border-radius: var(--radius); border: 1px solid var(--border);
    background: linear-gradient(90deg, var(--card) 25%, var(--card-hi) 50%, var(--card) 75%);
    background-size: 200% 100%; animation: pm-shimmer 1.4s linear infinite;
}
.pm-skel.chart { height: 280px; border-radius: var(--radius-lg); }
.pm-skel-msg { font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
               color: var(--text-dim); margin: 4px 0 8px; }
[data-testid="stSpinner"] { color: var(--text-2); font-family: var(--mono); font-size: 0.8rem; }
[data-testid="stSpinner"] svg, [data-testid="stSpinner"] i { color: var(--accent); }
@media (prefers-reduced-motion: reduce) { .pm-skel { animation: none; } .pm-gl::after { transition: none; } }

/* ── Cliente: el iframe de scripts no ocupa espacio ───────── */
[data-testid="stElementContainer"]:has(iframe[height="0"]), [data-testid="stElementContainer"]:has(.pm-js-host) {
    height: 0 !important; min-height: 0 !important; margin: 0 !important; padding: 0 !important;
    overflow: hidden; line-height: 0; position: absolute;
}

/* ── Modo privado (sin montos): tablas ocultas ────────────── */
html[data-pm-private="1"] [data-testid="stDataFrame"], html[data-pm-private="1"] [data-testid="stDataEditor"] {
    filter: blur(7px); pointer-events: none; user-select: none; position: relative;
}
/* ══ Dashboard: portada, calendario, dona y barras de P&L ═══════════════════════════ */
@keyframes pm-fadeup { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes pm-draw { to { stroke-dashoffset: 0; } }
@keyframes pm-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes pm-pop { from { opacity: 0; transform: scale(0.82) rotate(-14deg); } to { opacity: 1; transform: none; } }
@keyframes pm-pulse { 0%, 100% { box-shadow: 0 0 0 0 var(--c); } 55% { box-shadow: 0 0 0 8px transparent; } }
@keyframes pm-aurora { 0% { transform: translate(0, 0) scale(1); } 50% { transform: translate(-6%, 4%) scale(1.12); } 100% { transform: translate(0, 0) scale(1); } }
@keyframes pm-gaugefill { from { width: 0; } }
@keyframes pm-wipe { from { clip-path: inset(0 100% 0 0 round 14px); } to { clip-path: inset(0 0 0 0 round 14px); } }

/* Portada */
.pm-hero2 {
    position: relative; border-radius: var(--radius-lg); padding: 18px 26px 15px; margin-bottom: 12px;
    background: linear-gradient(135deg, var(--card) 0%, var(--surface) 100%);
    border: 1px solid var(--border-hi); box-shadow: var(--shadow);
    animation: pm-fadeup .5s ease both;
}
.pm-hero2-fx { position: absolute; inset: 0; border-radius: inherit; overflow: hidden; pointer-events: none; }
.pm-hero2-fx::before {
    content: ''; position: absolute; top: -45%; right: -12%; width: 62%; height: 150%;
    background: radial-gradient(closest-side, color-mix(in srgb, var(--glow) 24%, transparent), transparent 72%);
    filter: blur(14px); animation: pm-aurora 16s ease-in-out infinite;
}
.pm-hero2-fx::after {
    content: ''; position: absolute; left: 0; right: 0; top: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--glow), transparent); opacity: .85;
}
.pm-hero2-main { position: relative; display: grid; grid-template-columns: minmax(280px, 0.95fr) minmax(260px, 1.25fr); gap: 24px; align-items: center; }
.pm-hero2-k { display: flex; align-items: center; gap: 7px; margin-bottom: 5px; font-family: var(--mono);
              font-size: .62rem; letter-spacing: .18em; color: var(--text-dim); }
.pm-hero2-nav { font-size: clamp(2.3rem, 4.2vw, 3.3rem); line-height: 1; letter-spacing: -0.03em; color: var(--text); }
.pm-hero2-sub { display: flex; flex-wrap: wrap; gap: 4px 8px; margin-top: 6px; font-family: var(--mono); font-size: .78rem; color: var(--text-dim); }
.pm-dot { color: var(--muted-2); }
.pm-movers { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; margin-top: 9px; }
.pm-mv { font-family: var(--mono); font-size: .74rem; padding: 3px 10px; border-radius: 999px; color: var(--c);
         background: color-mix(in srgb, var(--c) 12%, transparent); border: 1px solid color-mix(in srgb, var(--c) 32%, transparent); }
.pm-mv b { color: var(--text); font-weight: 600; }
.pm-mv-k { font-family: var(--mono); font-size: .58rem; letter-spacing: .12em; text-transform: uppercase; color: var(--text-dim); }
.pm-hero2-spark { min-width: 0; }
.pm-spark-lbl { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px;
                font-family: var(--mono); font-size: .58rem; letter-spacing: .14em; color: var(--text-dim); }
.pm-spark-lbl b { font-size: .86rem; letter-spacing: 0; }
.pm-spark-box { position: relative; }
.pm-spark { width: 100%; height: auto; display: block; overflow: visible; }
.pm-spark-line { stroke-dasharray: 1; stroke-dashoffset: 1; animation: pm-draw 1.7s cubic-bezier(.4, .1, .2, 1) .15s forwards; }
.pm-spark-area { animation: pm-fadeup 1.1s ease .7s both; }
.pm-spark-dot { position: absolute; right: -4px; width: 10px; height: 10px; margin-top: -5px; border-radius: 50%;
                background: var(--c); border: 2px solid var(--card); animation: pm-pulse 2.4s ease-in-out 1.8s infinite; }
.pm-tiles { position: relative; display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin-top: 12px; }
.pm-tile {
    position: relative; display: flex; flex-direction: column; gap: 4px; padding: 10px 14px 9px;
    border-radius: var(--radius); background: rgba(236,232,223,0.03); border: 1px solid var(--border);
    animation: pm-fadeup .55s cubic-bezier(.2, .7, .2, 1) var(--d) both; transition: transform .2s ease, border-color .2s ease;
}
.pm-tile::before { content: ''; position: absolute; left: 0; top: 10px; bottom: 10px; width: 3px; border-radius: 2px; background: var(--c); }
.pm-tile:hover { transform: translateY(-2px); border-color: var(--border-hi); }
.pm-tile-k { font-family: var(--mono); font-size: .6rem; letter-spacing: .16em; text-transform: uppercase; color: var(--text-dim); }
.pm-tile-v { font-size: clamp(1.3rem, 2.2vw, 1.8rem); line-height: 1.05; letter-spacing: -0.02em; }
.pm-tile-s { font-family: var(--mono); font-size: .76rem; opacity: .82; }
.pm-tile-main { display: flex; flex-direction: column; gap: 3px; }
.pm-tile-viz { display: flex; flex-direction: column; gap: 3px; margin-top: auto; padding-top: 7px; border-top: 1px dashed var(--border); }
.pm-mini { display: grid; grid-template-columns: minmax(48px, 78px) 1fr auto; align-items: center; gap: 8px; font-family: var(--mono); font-size: .66rem; color: var(--text-dim); }
.pm-mini em { font-style: normal; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pm-mini i { display: block; height: 5px; min-width: 3px; border-radius: 3px; transform-origin: left; animation: pm-grow .9s ease .5s both; }
.pm-mini b { text-align: right; font-weight: 600; }
.pm-chips { position: relative; display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 8px; margin-top: 10px; }
.pm-chip {
    display: flex; flex-direction: column; gap: 3px; padding: 7px 12px 7px; border-radius: var(--radius-sm);
    background: rgba(236,232,223,0.025); border: 1px solid var(--border); animation: pm-fadeup .5s ease var(--d) both;
}
.pm-chip-k { font-family: var(--mono); font-size: .58rem; letter-spacing: .12em; text-transform: uppercase; color: var(--text-dim); }
.pm-chip-v { font-family: var(--mono); font-size: 1rem; font-weight: 600; }
.pm-gauge { display: block; height: 3px; border-radius: 2px; background: rgba(236,232,223,0.08); overflow: hidden; }
.pm-gauge i { display: block; height: 100%; border-radius: 2px; animation: pm-gaugefill 1s cubic-bezier(.2, .7, .2, 1) .5s both; }
@media (max-width: 900px) { .pm-hero2-main { grid-template-columns: 1fr; gap: 14px; } .pm-hero2 { padding: 16px 16px 14px; } }
@media (max-width: 640px) { .pm-chips { grid-template-columns: repeat(3, 1fr); } }

/* Calendario de rendimiento */
.pm-cal { display: flex; flex-direction: column; gap: 14px; padding: 20px 22px 22px; margin: 6px 0 14px;
          border-radius: var(--radius-lg); background: var(--card); border: 1px solid var(--border); animation: pm-fadeup .55s ease both; }
.pm-cal-k { font-family: var(--mono); font-size: .6rem; letter-spacing: .18em; color: var(--text-dim); }
.pm-cal-side { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.pm-cal-st { display: flex; flex-direction: column; gap: 3px; padding: 10px 14px; border-radius: 10px;
             background: rgba(236,232,223,0.03); border: 1px solid var(--border); }
.pm-cal-st span { font-family: var(--mono); font-size: .58rem; letter-spacing: .1em; text-transform: uppercase; color: var(--text-dim); }
.pm-cal-st b { font-family: var(--serif); font-weight: 500; font-size: 1.15rem; }
.pm-cal-grid { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.pm-cal-row { display: grid; grid-template-columns: 44px 1fr 72px; align-items: center; gap: 12px; }
.pm-cal-block { display: flex; flex-direction: column; gap: 6px; }
.pm-mo.sm { padding: 8px 2px; } .pm-mo.sm b { font-size: .76rem; }
.pm-cal-y { font-family: var(--mono); font-size: .76rem; color: var(--text-dim); }
.pm-cal-t { font-family: var(--mono); font-size: .9rem; font-weight: 700; text-align: right; }
.pm-cal-tiles { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 8px; }
.pm-mo {
    position: relative; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px;
    padding: 20px 2px; border-radius: 10px; border: 1px solid transparent; cursor: default;
    background: var(--tile, rgba(236,232,223,0.03)); color: var(--ink, var(--text));
    animation: pm-fadeup .5s ease var(--d, 0ms) both; transition: transform .15s ease, border-color .15s ease;
}
.pm-mo i { font-style: normal; font-family: var(--mono); font-size: .54rem; letter-spacing: .1em; text-transform: uppercase; opacity: .78; }
.pm-mo b { font-family: var(--mono); font-size: .86rem; font-weight: 600; }
.pm-mo:not(.empty):hover { transform: translateY(-2px) scale(1.05); border-color: var(--c); z-index: 2; }
.pm-mo.empty { opacity: .3; color: var(--text-dim); }
.pm-mo.best { box-shadow: 0 0 0 1.5px var(--accent); }
.pm-mo.best::after { content: '★'; position: absolute; top: 2px; right: 4px; font-size: .5rem; color: var(--accent); }
.pm-mo.worst { box-shadow: 0 0 0 1.5px rgba(226,103,74,0.7); }
@media (max-width: 760px) {
    .pm-cal { padding: 16px; }
    .pm-cal-side { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .pm-cal-st { padding: 8px 10px; } .pm-cal-st b { font-size: .98rem; }
    .pm-cal-tiles { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
    .pm-mo { padding: 12px 2px; } .pm-mo b { font-size: .8rem; }
    .pm-cal-row { grid-template-columns: 34px 1fr; } .pm-cal-t { display: none; }
}

/* Dona de composición */
.pm-donut { display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 16px; padding: 16px 18px; box-sizing: border-box; 
            border-radius: var(--radius-lg); background: var(--card); border: 1px solid var(--border); animation: pm-fadeup .55s ease .1s both; }
.pm-donut-svg { flex: 0 0 auto; width: 40%; min-width: 170px; max-width: 230px; text-align: center; }
.pm-donut-svg svg { width: 100%; height: auto; display: block; }
.pm-seg { transform-origin: 100px 100px; animation: pm-pop .75s cubic-bezier(.2, .8, .2, 1) var(--d) both; transition: transform .18s ease, filter .18s ease; cursor: default; }
.pm-seg:hover { transform: scale(1.045); filter: brightness(1.18); }
.pm-d-nav { fill: var(--text); font: 600 15px var(--mono); }
.pm-d-sub { fill: var(--text-dim); font: 400 9px var(--mono); }
.pm-donut-top3 { margin-top: 8px; font-family: var(--mono); font-size: .66rem; color: var(--text-dim); }
.pm-donut-top3 b { color: var(--accent); }
.pm-leg-list { flex: 1 1 250px; min-width: 0; padding-right: 4px; display: flex; flex-direction: column; justify-content: center; }
.pm-leg-h { display: flex; justify-content: space-between; margin-bottom: 6px; font-family: var(--mono); font-size: .56rem; letter-spacing: .16em; color: var(--text-dim); }
.pm-leg { display: grid; grid-template-columns: 8px 22px minmax(38px, .7fr) 1.3fr 44px 50px; align-items: center; gap: 7px;
          padding: 4px 4px; border-radius: 6px; animation: pm-fadeup .5s ease var(--d) both; transition: background .15s ease; }
.pm-leg:hover { background: rgba(236,232,223,0.05); }
.pm-leg-dot { width: 8px; height: 8px; border-radius: 50%; }
.pm-leg img { border-radius: 5px; object-fit: contain; background: var(--card-hi); padding: 1px; }
.pm-leg-t { font-family: var(--mono); font-size: .72rem; color: var(--text-2); }
.pm-leg-bar { display: block; height: 5px; border-radius: 3px; background: rgba(236,232,223,0.06); overflow: hidden; }
.pm-leg-bar i { display: block; height: 100%; border-radius: 3px; transform-origin: left; animation: pm-grow .9s ease .3s both; }
.pm-leg-p { font-family: var(--mono); font-size: .7rem; color: var(--text-dim); text-align: right; }
.pm-leg-c { font-family: var(--mono); font-size: .68rem; text-align: right; }
@media (max-width: 760px) { .pm-donut { flex-direction: column; height: auto !important; } .pm-donut-svg { width: 62%; } .pm-leg-list { width: 100%; } }

/* P&L por posición */
.pm-pl { display: flex; flex-direction: column; box-sizing: border-box; padding: 16px 18px 12px;
         border-radius: var(--radius-lg); background: var(--card); border: 1px solid var(--border); animation: pm-fadeup .55s ease both; }
.pm-pl-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 14px; margin-bottom: 10px;
              font-family: var(--mono); font-size: .6rem; letter-spacing: .18em; color: var(--text-dim); }
.pm-pl-leg { display: flex; align-items: center; gap: 6px; letter-spacing: .02em; text-transform: none; }
.pm-pl-leg i { display: inline-block; width: 14px; height: 8px; border-radius: 2px; }
.pm-pl-leg i.solid { background: var(--text-dim); }
.pm-pl-leg i.hatch { background: repeating-linear-gradient(135deg, var(--text-dim) 0 2px, transparent 2px 4px); border: 1px solid var(--text-dim); }
.pm-pl-body { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; padding-right: 4px; }
.pm-pl-row { display: grid; grid-template-columns: 88px 1fr 70px; align-items: center; gap: 10px; padding: 3px 4px; border-radius: 6px; transition: background .15s ease; }
.pm-pl-row:hover { background: rgba(236,232,223,0.05); }
.pm-pl-t { display: flex; align-items: center; gap: 6px; font-family: var(--mono); font-size: .74rem; color: var(--text-2); }
.pm-pl-t img { border-radius: 4px; object-fit: contain; background: var(--card-hi); padding: 1px; }
.pm-pl-track { position: relative; display: grid; grid-template-columns: 1fr 1fr; height: 16px; align-items: center; }
.pm-pl-track::after { content: ''; position: absolute; left: 50%; top: -3px; bottom: -3px; width: 1px; background: var(--border-hi); }
.pm-pl-half { display: flex; align-items: center; min-width: 0; }
.pm-pl-half.l { justify-content: flex-end; }
.pm-pl-fill { display: block; position: relative; overflow: hidden; height: 12px; background: var(--c); opacity: .93;
              animation: pm-grow .85s cubic-bezier(.2, .8, .2, 1) var(--d) both; }
.pm-pl-fill.pos { transform-origin: left; border-radius: 0 6px 6px 0; }
.pm-pl-fill.neg { transform-origin: right; border-radius: 6px 0 0 6px; }
.pm-pl-fill u { position: absolute; left: 0; top: 0; bottom: 0; background: repeating-linear-gradient(135deg, rgba(0,0,0,0.38) 0 2px, transparent 2px 5px); }
.pm-pl-v { font-family: var(--mono); font-size: .74rem; font-weight: 600; text-align: right; }
.pm-pl-foot { display: flex; justify-content: space-between; margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border);
              font-family: var(--mono); font-size: .7rem; color: var(--text-dim); }

/* Selectores en forma de píldora */
.st-key-dash_range div[role="radiogroup"], .st-key-dash_pnl_mode div[role="radiogroup"] {
    gap: 2px; background: var(--card); border: 1px solid var(--border); border-radius: 999px; padding: 3px; width: fit-content;
}
.st-key-dash_range label, .st-key-dash_pnl_mode label { margin: 0 !important; padding: 3px 13px; border-radius: 999px; cursor: pointer; transition: background .15s ease; }
/* ocultar el circulito del radio: estructura nueva (label > div > div) y la anterior (label > div:first-child) */
.st-key-dash_range label > div > div:not([data-testid="stMarkdownContainer"]),
.st-key-dash_pnl_mode label > div > div:not([data-testid="stMarkdownContainer"]),
.st-key-dash_range label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
.st-key-dash_pnl_mode label > div:first-child:not(:has([data-testid="stMarkdownContainer"])) { display: none; }
.st-key-dash_range label[data-testid="stWidgetLabel"], .st-key-dash_pnl_mode label[data-testid="stWidgetLabel"] { display: none; }
.st-key-dash_range label p, .st-key-dash_pnl_mode label p { font-family: var(--mono); font-size: .74rem; color: var(--text-2); }
.st-key-dash_range label:has(input:checked), .st-key-dash_pnl_mode label:has(input:checked) { background: var(--accent); }
.st-key-dash_range label:has(input:checked) p, .st-key-dash_pnl_mode label:has(input:checked) p { color: var(--accent-ink); font-weight: 700; }
.pm-wstats { display: flex; flex-wrap: wrap; justify-content: flex-end; align-items: center; gap: 8px; min-height: 34px; font-family: var(--mono); font-size: .74rem; }
.pm-ws { padding: 4px 11px; border-radius: 999px; border: 1px solid var(--border); background: rgba(236,232,223,0.03); color: var(--text-dim); }
.pm-ws b { margin-left: 6px; color: var(--c); }
.st-key-dash_twr [data-testid="stPlotlyChart"] { animation: pm-wipe 1.4s cubic-bezier(.3, .1, .2, 1) both; }
[data-testid="stPlotlyChart"] { animation: pm-fadeup .6s ease both; }
@media (prefers-reduced-motion: reduce) {
    .pm-hero2, .pm-hero2-fx::before, .pm-tile, .pm-chip, .pm-gauge i, .pm-spark-line, .pm-spark-area, .pm-spark-dot, .pm-mo, .pm-seg, .pm-leg,
    .pm-leg-bar i, .pm-pl-fill, .pm-mini i, .pm-cal, .pm-donut, .pm-pl, [data-testid="stPlotlyChart"], .st-key-dash_twr [data-testid="stPlotlyChart"] { animation: none !important; }
    .pm-spark-line { stroke-dashoffset: 0; }
}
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
        <div class="pm-card-label">{_gl_wrap(label)}</div>
        <div class="pm-card-value" style="{accent_style}">{value}</div>
        {"<div class='pm-card-sub'>" + sub + "</div>" if sub else ""}
    </div>
    """, unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section-label">{_gl_wrap(title)}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Formato de montos y tablas compactas (mismas reglas en toda la app)
# ─────────────────────────────────────────────────────────────
def md_safe(text: str) -> str:
    """Escapa «$» para st.caption / st.markdown: dos «$» en la misma línea se leerían como fórmula (LaTeX)."""
    return str(text).replace("$", "\\$")


def money(v, ccy: str = "USD", signed: bool = False, dec: int = 0) -> str:
    """Un monto con el mismo formato en todas partes: «$1,234», «+$607», «−$38»; en pesos «MX$36,889».
    El signo va ANTES del símbolo (nunca «$+607»). `None` → «—»."""
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    sym = "MX$" if ccy == "MXN" else "$"
    body = f"{abs(v):,.{dec}f}"
    if float(f"{abs(v):.{dec}f}") == 0:
        return f"{sym}{body}"
    sign = ("+" if v > 0 else "−") if signed else ("−" if v < 0 else "")
    return f"{sign}{sym}{body}"


def style_money(df: pd.DataFrame, signed: tuple = (), plain: tuple = (), dec: int = 2):
    """Pinta columnas de montos de un DataFrame con `money()` sin perder el orden numérico al ordenar.
    `signed`: columnas con «+»/«−» (ganancias); `plain`: montos sin signo (lo comprado)."""
    fmt = {c: (lambda v: money(v, signed=True, dec=dec)) for c in signed if c in df.columns}
    fmt.update({c: (lambda v: money(v, dec=dec)) for c in plain if c in df.columns})
    return df.style.format(fmt, na_rep="—")


def data_table(headers: list, rows: list, first_left: bool = True) -> None:
    """Tabla compacta con el estilo de la app (la de «Rendimiento por periodo»). `rows`: lista de filas; cada celda es
    un texto o un par (texto, color). Se desliza en horizontal en pantallas angostas."""
    import html as _html
    th = (f"padding:8px 12px;font-size:0.62rem;letter-spacing:.8px;color:{C_DIM};text-transform:uppercase;"
          "font-weight:700;white-space:nowrap;")
    head = "".join(f"<th style='{th}text-align:{'left' if (i == 0 and first_left) else 'right'};'>{_html.escape(str(h))}</th>"
                   for i, h in enumerate(headers))
    body = ""
    for r in rows:
        tds = ""
        for i, c in enumerate(r):
            txt, clr = (c if isinstance(c, tuple) else (c, None))
            left = i == 0 and first_left
            style = (f"padding:8px 12px;white-space:nowrap;text-align:{'left' if left else 'right'};"
                     f"color:{clr or (C_TEXT3 if left else C_TEXT)};" + ("" if left else "font-weight:600;"))
            tds += f"<td style='{style}'>{_html.escape(str(txt))}</td>"
        body += f"<tr style='border-bottom:1px solid rgba({RGB_TEXT},0.05);'>{tds}</tr>"
    st.markdown(
        f"<div class='pm-dt' style='overflow-x:auto;border:1px solid rgba({RGB_TEXT},0.08);border-radius:10px;margin:4px 0 8px;'>"
        f"<table style='width:100%;border-collapse:collapse;font-family:{FONT_MONO};font-size:0.82rem;'>"
        f"<thead><tr style='background:rgba({RGB_TEXT},0.03);'>{head}</tr></thead><tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True)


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
# ESTADOS VACÍOS Y DE CARGA
# ─────────────────────────────────────────────────────────────

def empty_state(title: str, text: str = "", icon: str = "📂", hint: str = "") -> None:
    """Tarjeta para cuando no hay nada que mostrar: dice qué falta y qué hacer (en vez de un aviso seco)."""
    st.markdown(
        f'<div class="pm-empty"><div class="pm-empty-ic">{icon}</div><div class="pm-empty-t">{title}</div>'
        + (f'<div class="pm-empty-s">{text}</div>' if text else "")
        + (f'<div class="pm-empty-h">{hint}</div>' if hint else "")
        + '</div>', unsafe_allow_html=True)


def skeleton_html(kind: str = "cards", msg: str = "Cargando…") -> str:
    """Marcadores animados con la forma de lo que va a aparecer (tarjetas, gráfica o ambos)."""
    cards = '<div class="pm-skel-row" style="grid-template-columns:repeat(4,minmax(0,1fr));">' + \
            '<div class="pm-skel"></div>' * 4 + '</div>'
    chart = '<div class="pm-skel chart"></div>'
    body = {"cards": cards, "chart": chart, "both": cards + chart}.get(kind, cards)
    return f'<div class="pm-skel-msg">{msg}</div>{body}'


@contextlib.contextmanager
def loading(msg: str = "Cargando…", kind: str = "cards"):
    """`with loading("Descargando…"):` muestra marcadores animados mientras se calcula y los quita al terminar."""
    ph = st.empty()
    ph.markdown(skeleton_html(kind, msg), unsafe_allow_html=True)
    try:
        yield
    finally:
        ph.empty()


# ─────────────────────────────────────────────────────────────
# GRÁFICAS — un solo estilo
# ─────────────────────────────────────────────────────────────

_NO_AXIS_TRACES = ("pie", "sunburst", "treemap", "indicator", "sankey", "funnelarea")


def style_figure(fig: go.Figure) -> go.Figure:
    """
    Unifica el aspecto de CUALQUIER gráfica: fondo transparente sobre la tarjeta, tipografía, rejilla,
    título pequeño arriba a la izquierda y leyenda horizontal arriba a la derecha, con el margen
    superior necesario para que no se encimen. No toca datos, colores de series ni la altura.
    """
    lay = fig.layout
    types = {getattr(t, "type", "") for t in fig.data}
    has_axes = not (types & set(_NO_AXIS_TRACES))
    fig.update_layout(paper_bgcolor=f"rgba({RGB_BLACK},0)", plot_bgcolor=f"rgba({RGB_BLACK},0)",
                      font=dict(family=FONT_MONO_PLOTLY, color=C_MUTED),
                      hoverlabel=PLOTLY_LAYOUT["hoverlabel"])
    if lay.colorway is None:
        fig.update_layout(colorway=PLOTLY_LAYOUT["colorway"])
    if has_axes:
        ax = dict(gridcolor=f"rgba({RGB_TEXT},0.05)", zerolinecolor=f"rgba({RGB_TEXT},0.08)",
                  tickfont=dict(size=10, color=C_MUTED, family=FONT_MONO_NAME), automargin=True)
        fig.update_xaxes(**ax)
        fig.update_yaxes(**ax)

    title_txt = lay.title.text if lay.title is not None and lay.title.text else None
    if title_txt:
        fig.update_layout(title=dict(text=title_txt, x=0, xanchor="left", y=0.97, yanchor="top", yref="container",
                                     font=dict(size=12, color=C_TEXT2, family=FONT_MONO_NAME)))
    named = [t for t in fig.data if getattr(t, "showlegend", None) is not False and getattr(t, "name", None)]
    legend_on = lay.showlegend is True or (lay.showlegend is None and len(named) >= 2)
    if legend_on and has_axes:
        fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom",
                                      bgcolor=f"rgba({RGB_BLACK},0)", borderwidth=0,
                                      font=dict(size=11, color=C_TEXT2, family=FONT_MONO_NAME)))
    m = lay.margin
    need_top = 14 + (26 if title_txt else 0) + (30 if (legend_on and has_axes) else 0)
    cur = (m.t if m is not None and m.t is not None else 40)
    fig.update_layout(margin=dict(t=max(cur, need_top + (14 if title_txt or legend_on else 12))))
    return fig


def show_chart(fig: go.Figure, **kw) -> None:
    """`st.plotly_chart` con el estilo único de la app (úsalo para TODAS las gráficas)."""
    kw.setdefault("width", "stretch")
    kw.setdefault("config", PLOTLY_CONFIG)
    st.plotly_chart(style_figure(fig), **kw)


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
