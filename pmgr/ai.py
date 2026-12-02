"""Análisis con IA y utilidades técnicas."""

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

from pmgr.storage import (
    _load_anthropic_key,
)


def _tech_label(rsi, sma50, sma200, macd_hist, bb_pct):
    """Genera un resumen textual de la situación técnica."""
    signals = []
    if rsi is not None:
        if   rsi < 30: signals.append("RSI en sobreventa (oportunidad potencial)")
        elif rsi > 70: signals.append("RSI en sobrecompra (precaución)")
        elif rsi > 55: signals.append("RSI con momentum positivo")
        else:          signals.append("RSI en territorio neutral/bajista")

    price = 0  # placeholder; real comparison done in main
    if sma50 is not None:
        signals.append("cotiza por encima de SMA50 (tendencia alcista corto plazo)" if True
                       else "cotiza bajo SMA50 (tendencia bajista corto plazo)")

    if sma200 is not None:
        signals.append("sobre SMA200 (tendencia alcista largo plazo)")

    if macd_hist is not None:
        if   macd_hist > 0: signals.append("MACD positivo (impulso alcista)")
        else:                signals.append("MACD negativo (impulso bajista)")

    if bb_pct is not None:
        if   bb_pct > 0.8: signals.append("cerca del techo de Bandas de Bollinger")
        elif bb_pct < 0.2: signals.append("cerca del suelo de Bandas de Bollinger")

    return signals


def _build_ai_prompt(d: dict, avg_cost: float, shares: float) -> str:
    """Construye el prompt para el análisis narrativo de IA."""
    pos_val  = d["price"] * shares
    pl_pct   = (d["price"] - avg_cost) / avg_cost if avg_cost > 0 else 0
    pl_usd   = (d["price"] - avg_cost) * shares

    def pct(v): return f"{v:.1%}" if v is not None else "N/D"
    def num(v, fmt=".1f"): return f"{v:{fmt}}" if v is not None else "N/D"
    def big(v):
        if v is None: return "N/D"
        if abs(v)>=1e12: return f"${v/1e12:.1f}T"
        if abs(v)>=1e9:  return f"${v/1e9:.1f}B"
        if abs(v)>=1e6:  return f"${v/1e6:.1f}M"
        return f"${v:,.0f}"

    total_an = d["buy"] + d["hold"] + d["sell"]
    an_str   = f"{d['buy']} compra / {d['hold']} mantener / {d['sell']} vender" \
               if total_an > 0 else "sin datos"

    news_titles = "\n".join(f"- {n['title']} ({n['publisher']}, {n['age']})"
                            for n in d.get("news", [])[:5])

    return f"""Eres un analista financiero experto. Analiza la siguiente acción de forma EXTENSA y ÚTIL para un inversor individual en México. Responde EN ESPAÑOL en 4 secciones bien definidas:

## 1. SITUACIÓN TÉCNICA
## 2. SALUD FUNDAMENTAL DEL NEGOCIO
## 3. CATALIZADORES Y RIESGOS CLAVE
## 4. CONTEXTO PARA LA DECISIÓN DE INVERSIÓN

Sé específico, usa los datos proporcionados y da perspectivas accionables. NO repitas los datos crudos, interprétalos.

=== DATOS DE LA POSICIÓN ===
Empresa: {d['name']} ({d['ticker']})
Sector: {d['sector']} | Industria: {d['industry']}
Descripción: {d.get('description','')[:400]}

=== POSICIÓN DEL INVERSOR ===
Acciones: {shares:.4f} | Costo promedio: ${avg_cost:.2f}
Precio actual: ${d['price']:.2f} | P&L: ${pl_usd:+.2f} ({pl_pct:+.1%})
Valor de posición: ${pos_val:,.2f}

=== TÉCNICO ===
Precio: ${d['price']:.2f} | Cambio hoy: {pct(d['change_1d'])}
SMA 20: ${num(d.get('sma20'))} | SMA 50: ${num(d.get('sma50'))} | SMA 200: ${num(d.get('sma200'))}
RSI(14): {num(d.get('rsi'))} | MACD hist: {num(d.get('macd_hist'),'.3f')}
Bollinger %B: {num(d.get('bb_pct'),'.2f')} | Vol relativo: {num(d.get('vol_ratio'),'.2f')}x
Retornos: 1S={pct(d.get('ret_1w'))} | 1M={pct(d.get('ret_1m'))} | 3M={pct(d.get('ret_3m'))} | 6M={pct(d.get('ret_6m'))} | 1A={pct(d.get('ret_1y'))}
Max Drawdown 1A: {pct(d.get('max_dd'))} | Desde máx 52S: {pct(d.get('from_ath'))}
Beta: {num(d.get('beta'),'.2f')}

=== FUNDAMENTAL ===
Market Cap: {big(d.get('mktcap'))} | EBITDA: {big(d.get('ebitda'))} | Revenue: {big(d.get('revenue'))} | FCF: {big(d.get('fcf'))}
P/E trailing: {num(d.get('pe'))} | P/E forward: {num(d.get('forward_pe'))} | PEG: {num(d.get('peg'))} | EV/EBITDA: {num(d.get('ev_ebitda'))}
ROE: {pct(d.get('roe'))} | ROA: {pct(d.get('roa'))} | Margen neto: {pct(d.get('profit_margin'))} | Margen op: {pct(d.get('op_margin'))}
Crec. ingresos: {pct(d.get('rev_growth'))} | Crec. ganancias: {pct(d.get('earn_growth'))} | Crec. ganancias QoQ: {pct(d.get('earn_qgrowth'))}
Deuda/Capital: {num(d.get('debt_equity'))} | Current Ratio: {num(d.get('current_ratio'))} | EPS trailing: ${num(d.get('eps_trailing'))} | EPS forward: ${num(d.get('eps_forward'))}
Dividendo: {pct(d.get('dividend_yield'))} | Deuda total: {big(d.get('total_debt'))} | Cash: {big(d.get('cash'))}

=== CONSENSO ANALISTAS ===
Recomendación: {d.get('analyst_key','—').upper()} | {d['n_analysts']} analistas
Distribución: {an_str}
Precio objetivo: media=${num(d.get('target_mean'))} | alto=${num(d.get('target_high'))} | bajo=${num(d.get('target_low'))}
Upside vs precio actual: {pct(d.get('upside'))}
Próximo reporte de earnings: {d.get('next_earn_date','No disponible')}

=== NOTICIAS RECIENTES ===
{news_titles if news_titles else "Sin noticias disponibles"}
"""


def _call_claude(prompt: str, max_tokens: int = 4000, system: str = "") -> str:
    """
    Llama al API de Claude con la key configurada en sidebar.
    Retorna el texto de la respuesta o un mensaje de error claro.
    """
    # Siempre leer Secrets primero (fuente más fresca y segura),
    # con fallback a session_state (entrada del sidebar en local)
    api_key = (_load_anthropic_key() or st.session_state.get("anthropic_api_key", "")).strip()

    if not api_key:
        return (
            "⚠️ **Sin API Key configurada.**\n\n"
            "Para usar el análisis con IA, pega tu Anthropic API Key "
            "en el campo del sidebar (empieza con `sk-ant-...`).\n"
            "Puedes obtenerla gratis en **console.anthropic.com**."
        )

    headers = {
        "Content-Type":    "application/json",
        "x-api-key":       api_key,
        "anthropic-version": "2023-06-01",
    }
    body = {
        "model":      "claude-sonnet-4-6",
        "max_tokens": max_tokens,
        "messages":   [{"role": "user", "content": prompt}],
    }
    if system:
        body["system"] = system

    try:
        resp = __import__("requests").post(
            "https://api.anthropic.com/v1/messages",
            headers=headers, json=body, timeout=300,
        )
        if resp.status_code != 200:
            err = resp.json().get("error", {})
            return (f"❌ Error de API ({resp.status_code}): "
                    f"{err.get('message', resp.text[:300])}")
        data  = resp.json()
        texts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        out = "\n\n".join(texts) if texts else "Sin respuesta del modelo."
        if data.get("stop_reason") == "max_tokens":
            # Nunca cortar en silencio: avisar que la respuesta llegó al límite
            out += ("\n\n---\n⚠️ *La respuesta alcanzó el límite de longitud y quedó "
                    "incompleta. Presiona Regenerar para intentarlo de nuevo.*")
        return out
    except Exception as e:
        return f"❌ Error de conexión: {e}"


def _get_ai_analysis(prompt: str, ticker: str) -> str:
    """Análisis narrativo de acción individual."""
    # 2,000 tokens cortaban el análisis a la mitad (el prompt pide 4 secciones extensas)
    return _call_claude(prompt, max_tokens=12000)
