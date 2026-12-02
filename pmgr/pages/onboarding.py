"""Página: onboarding"""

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

from pmgr.theme import (
    C_BLUE,
    C_MUTED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    RGB_BLUE,
    RGB_CARD,
    RGB_TEXT,
)


# ─────────────────────────────────────────────────────────────
# ONBOARDING — pantalla de bienvenida
# ─────────────────────────────────────────────────────────────

def show_onboarding() -> None:
    """Pantalla de bienvenida cuando no hay posiciones cargadas."""
    st.markdown(f"""
<style>
@keyframes _ob_fade {{
  from {{ opacity:0; transform:translateY(20px); }}
  to   {{ opacity:1; transform:translateY(0);    }}
}}
.ob-wrap {{ animation: _ob_fade .6s ease-out both; }}
.ob-step {{
    background: rgba({RGB_CARD},0.8);
    border: 1px solid rgba({RGB_TEXT},0.07);
    border-radius:12px;
    padding: 22px 24px;
    text-align: center;
    transition: border-color .2s;
}}
.ob-step:hover {{ border-color: rgba({RGB_BLUE},0.4); }}
.ob-num {{
    width: 40px; height: 40px; border-radius: 50%;
    background: rgba({RGB_BLUE},0.15);
    border: 1.5px solid rgba({RGB_BLUE},0.4);
    display: flex; align-items: center; justify-content: center;
    font-family: IBM Plex Mono, monospace; font-weight: 700;
    color: {C_BLUE}; font-size: 1rem; margin: 0 auto 14px;
}}
</style>

<div class="ob-wrap">
  <div style="text-align:center; padding: 40px 0 30px;">
    <div style="font-size:3.5rem; margin-bottom:12px;">📊</div>
    <div style="font-size:2rem; font-weight:800; color:{C_TEXT};
                font-family:{FONT_MONO}; letter-spacing:-1px;">
      Portfolio Manager
    </div>
    <div style="font-size:1rem; color:{C_MUTED}; margin-top:8px;">
      Gestión inteligente de portafolios · Análisis técnico y fundamental · Rebalanceo óptimo
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    steps = [
        ("1", "📂 Carga tu portafolio",
         "Ve a **Portfolio Editor**, sube un CSV de transacciones o agrégalas manualmente una a una.",
         "💼 Portfolio Editor"),
        ("2", "🎯 Define tus objetivos",
         "Configura los pesos objetivo de cada acción y tu benchmark de referencia.",
         "⚖️ Rebalanceo"),
        ("3", "📈 Analiza y decide",
         "Revisa el dashboard en tiempo real, analiza cada posición con IA y detecta oportunidades.",
         "🧬 Análisis por Acción"),
    ]
    for col, (num, title, desc, _) in zip([c1, c2, c3], steps):
        with col:
            st.markdown(f"""
<div class="ob-step">
  <div class="ob-num">{num}</div>
  <div style="font-weight:700;color:{C_TEXT};margin-bottom:8px;">{title}</div>
  <div style="font-size:0.82rem;color:{C_MUTED};line-height:1.6;">{desc}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick-start: demo data
    st.markdown(f"""
<div style="background:rgba({RGB_BLUE},0.06);border:1px solid rgba({RGB_BLUE},0.2);
            border-radius:10px;padding:16px 20px;text-align:center;">
  <span style="font-size:0.85rem;color:{C_TEXT2};">
  ✨ <b style="color:{C_TEXT};">Tip:</b> Puedes importar directamente desde un CSV de GBM, 
  IBKR o cualquier broker usando el importador de la pestaña <b>Portfolio Editor</b>.
  </span>
</div>""", unsafe_allow_html=True)
