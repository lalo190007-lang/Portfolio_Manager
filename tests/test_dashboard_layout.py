"""Fase 1 · Paso 3: orden del Dashboard (portada → tus acciones → rendimiento → meses → P&L → eventos), tarjetas de acciones
con valor en USD y P&L %, tabla «Mis posiciones» fuera, y barra fija sin el estado del mercado (vive en la cabecera).
Usa un yfinance falso y determinista (tests/fake_yf.py): sin red y sin tocar portafolios guardados."""

import datetime as dt
import re

import pytest
from streamlit.testing.v1 import AppTest

_TXNS = [
    {"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0.0, "Price": 3000.0, "Date": "2026-01-02", "Notes": "", "MXN": 60000.0},
    {"Ticker": "AAA", "Type": "BUY", "Shares": 5.0, "Price": 100.0, "Date": "2026-01-05", "Notes": ""},
    {"Ticker": "BBB", "Type": "BUY", "Shares": 3.0, "Price": 150.0, "Date": "2026-01-05", "Notes": ""},
    {"Ticker": "CCC", "Type": "BUY", "Shares": 10.0, "Price": 40.0, "Date": "2026-02-10", "Notes": ""},
]


@pytest.fixture
def mundo_falso(monkeypatch):
    """Precios falsos, sin red y con la fecha congelada (mar 29 dic 2026, 11:00 CDMX = mercado abierto)."""
    import fake_yf
    import pandas as pd
    import requests
    import streamlit as st
    import yfinance as yf
    import pmgr.config as C
    import pmgr.mktcal as MK
    import pmgr.pnl as P

    def _sin_red(*a, **k):
        raise requests.ConnectionError("sin red")

    monkeypatch.setattr(yf, "download", fake_yf.fake_download)
    monkeypatch.setattr(yf, "Ticker", fake_yf.FakeTicker)
    for nombre in ("get", "post", "patch"):
        monkeypatch.setattr(requests, nombre, _sin_red)
    ahora = pd.Timestamp("2026-12-29 11:00", tz="America/Mexico_City")
    monkeypatch.setattr(C, "_now_mx", lambda: ahora)
    orig = MK._get_market_status
    monkeypatch.setattr(MK, "_get_market_status", lambda now_et=None: orig(now_et or ahora.tz_convert("America/New_York")))

    class _Fecha(dt.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 29)

    monkeypatch.setattr(P, "date", _Fecha)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _preparar(at):
    at.session_state["transactions"] = [dict(t) for t in _TXNS]
    at.session_state["portfolio_name"] = "Prueba"
    at.session_state["private_mode"] = False


def _dashboard():
    from pmgr.engine import init_state
    from pmgr.theme import inject_css
    init_state()
    inject_css()
    from pmgr.pages.dashboard import tab_dashboard
    tab_dashboard()


def _barra():
    from pmgr.engine import init_state
    init_state()
    from pmgr.pages.summarybar import render_summary_bar
    render_summary_bar()


def _bloques(at):
    """HTML de todos los st.markdown de la página, en el orden en que se dibujan (sin el bloque de CSS)."""
    return [m.value for m in at.markdown if not m.value.lstrip().startswith("<style>")]


def _correr(fn):
    at = AppTest.from_function(fn, default_timeout=180)
    _preparar(at)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_orden_del_dashboard_y_tarjetas(mundo_falso):
    at = _correr(_dashboard)
    blq = _bloques(at)

    def pos(pred):
        return next(i for i, b in enumerate(blq) if pred(b))

    i_portada = pos(lambda b: "pm-hero2" in b)
    i_acciones = pos(lambda b: "TUS ACCIONES" in b)
    i_tarjetas = pos(lambda b: 'class="mp-card"' in b)
    i_curva = pos(lambda b: "pm-wstats" in b)
    i_dona = pos(lambda b: 'class="pm-donut"' in b)
    i_meses = pos(lambda b: "RETORNOS MENSUALES" in b)
    i_pnl = pos(lambda b: 'class="pm-pl"' in b)
    i_eventos = pos(lambda b: "PRÓXIMOS EVENTOS" in b.upper())
    assert i_portada < i_acciones < i_tarjetas < i_curva < i_dona < i_meses < i_pnl < i_eventos
    assert not any("MIS POSICIONES" in b.upper() for b in blq)             # la tabla se quitó
    assert not any("MARKET PULSE" in b.upper() for b in blq)               # ahora se llama «Tus acciones»
    assert any(t.key == "pulse_table_mode" for t in at.toggle)             # el interruptor «Tabla» se queda


def test_cada_tarjeta_trae_valor_en_usd_y_pnl_pct(mundo_falso):
    at = _correr(_dashboard)
    html = next(b for b in _bloques(at) if 'class="mp-card"' in b)
    tarjetas = re.findall(r'<div class="mp-card".*?(?=<div class="mp-card"|\Z)', html, re.S)
    assert len(tarjetas) == 3
    for t in tarjetas:
        texto = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))
        m = re.search(r"P&amp;L|P&L", texto)
        assert m, texto
        # el signo va ANTES del símbolo: «+$91.97» / «−$31.65» (nunca «$+91.97»)
        assert re.search(r"P&(?:amp;)?L\s+[+\-]\d+\.\d{2}%\s+[+\u2212]\$[\d,]+\.\d{2}\s+VALOR\s+\$[\d,]+\.\d{2}\s+\d+\.\d%\s+cartera", texto), texto


def test_el_valor_de_las_tarjetas_suma_el_valor_del_portafolio(mundo_falso):
    """Misma cifra que la portada: la suma de los valores de las tarjetas es el valor del portafolio de la portada."""
    at = _correr(_dashboard)
    blq = _bloques(at)
    tarjetas = next(b for b in blq if 'class="mp-card"' in b)
    valores = [float(v.replace(",", "")) for v in re.findall(r"VALOR</div>\s*<div[^>]*>\$([\d,]+\.\d{2})", tarjetas)]
    assert len(valores) == 3 and all(v > 0 for v in valores)
    portada = next(b for b in blq if "pm-hero2-nav" in b)
    nav = float(re.search(r'pm-hero2-nav">(?:\$|&#36;)([\d,]+\.\d{2})', portada).group(1).replace(",", ""))
    assert abs(sum(valores) - nav) < 0.05, (valores, nav)


def test_modo_tabla_incluye_columna_valor(mundo_falso):
    at = AppTest.from_function(_dashboard, default_timeout=180)
    _preparar(at)
    at.session_state["pulse_table_mode"] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    tabla = next(b for b in _bloques(at) if "<table" in b)
    assert [h.strip() for h in re.findall(r"<th[^>]*>(.*?)</th>", tabla)] == ["Ticker", "Precio", "Valor", "Hoy", "P&amp;L", "RSI", "Peso"]
    assert not any('class="mp-card"' in b for b in _bloques(at))


def test_la_barra_fija_ya_no_repite_el_estado_del_mercado(mundo_falso):
    at = _correr(_barra)
    barra = next(b for b in _bloques(at) if "pm-sticky" in b)
    for etiqueta in ("ABIERTO", "CERRADO", "PRE-MARKET", "AFTER-HOURS", "FERIADO", "FIN DE SEMANA"):
        assert etiqueta not in barra
    assert "Datos en vivo" in barra or "Datos al cierre" in barra         # el estado de los datos sí se queda
    for k in ("Valor", "Hoy", "P&amp;L total"):
        assert k in barra


def test_ningun_monto_con_el_signo_despues_del_simbolo(mundo_falso):
    """«$+91.97» está mal escrito: el formato de la app es «+$91.97» y «−$31.65»."""
    at = _correr(_dashboard)
    malos = [m for b in _bloques(at) for m in re.findall(r"\$[+\-\u2212]\d[\d,.]*", re.sub(r"<[^>]+>", " ", b))]
    assert not malos, malos[:5]


def test_precio_de_4_cifras_cabe_en_una_linea_junto_al_pct(mundo_falso):
    """El precio se ajusta al ancho de la tarjeta (cqw) y el % del día no se parte: una línea, misma altura en todas."""
    at = _correr(_dashboard)
    html = next(b for b in _bloques(at) if 'class="mp-card"' in b)
    assert html.count("white-space:nowrap") >= 6                           # precio y % del día, en las 3 tarjetas
    assert html.count("cqw") == 3                                          # un ajuste por tarjeta
    from pmgr.theme import GLOBAL_CSS
    assert "container-type: inline-size" in GLOBAL_CSS


def test_refresh_y_tabla_comparten_la_misma_fila_centrada():
    import inspect
    from pmgr.pages import dashboard
    src = inspect.getsource(dashboard.tab_dashboard)
    assert 'st.columns([4, 1, 1], vertical_alignment="center")' in src
