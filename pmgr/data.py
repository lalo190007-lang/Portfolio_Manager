"""Descarga y caché de datos de mercado (yfinance, tasas)."""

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

from pmgr.indicators import (
    ret_n,
    rsi_wilder,
)
from pmgr.config import (
    CASH_TICKER,
    _today_mx,
    is_mxn_ticker,
)
from pmgr.mktcal import (
    _get_market_status,
)


# ─────────────────────────────────────────────────────────────
# TASA LIBRE DE RIESGO — CETES 28D (BANXICO SIE API)
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_cetes_rate(token: str) -> tuple[float, str]:
    """
    Retorna (tasa_decimal, descripción) de CETES 28 días desde Banxico SIE.
    Serie SF43936 — tasa de rendimiento anual en porcentaje.
    Si falla, devuelve (0.09, 'fallback').
    """
    if not token:
        return 0.09, "fallback"
    try:
        url = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF43936/datos/oportuno"
        resp = requests.get(
            url,
            headers={"Bmx-Token": token},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            series = data.get("bmx", {}).get("series", [])
            if series:
                datos = series[0].get("datos", [])
                if datos:
                    last = datos[-1]
                    fecha = last.get("fecha", "")
                    valor = float(last.get("dato", "9").replace(",", "."))
                    return round(valor / 100, 6), fecha
    except Exception:
        pass
    return 0.09, "fallback"


def fetch_cetes_checked(token: str) -> tuple[float | None, str]:
    """CETES 28d REAL de Banxico: (tasa, fecha) o (None, 'fallback') si no hay token / Banxico no respondió.
    Distingue el dato real del valor de respaldo (que `fetch_cetes_rate` devuelve como 0.09) y no deja ese
    respaldo guardado en caché una hora: el siguiente intento vuelve a consultar."""
    rate, src = fetch_cetes_rate(token)
    if src == "fallback":
        if token:
            fetch_cetes_rate.clear()
        return None, "fallback"
    return float(rate), src


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_tbill_rate() -> tuple[float, str]:
    """T-Bill 13 semanas (^IRX, cotiza en %): tasa libre de riesgo en USD."""
    try:
        h = yf.Ticker("^IRX").history(period="1mo")["Close"].dropna()
        if not h.empty and 0 < float(h.iloc[-1]) < 20:
            return round(float(h.iloc[-1]) / 100, 6), str(h.index[-1].date())
    except Exception:
        pass
    return 0.04, "fallback"


# ─────────────────────────────────────────────────────────────
# CONSTANTES DE UNIVERSO
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def get_market_universe() -> list[str]:
    """
    Obtiene el universo completo: S&P 500 desde Wikipedia + activos base.
    Caché en disco por 24h — evita request a Wikipedia en cada arranque.
    """
    import json as _json, os as _os, time as _time
    _cache_file = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                ".universe_cache.json")
    _ttl_sec    = 86400  # 24 horas

    # Leer caché local si existe y es reciente
    try:
        if _os.path.exists(_cache_file):
            with open(_cache_file, "r") as _f:
                _cached = _json.load(_f)
            if _time.time() - _cached.get("ts", 0) < _ttl_sec:
                return _cached["tickers"]
    except Exception:
        pass

    base_assets = [
        # Sector ETFs del S&P 500
        "XLK","XLF","XLV","XLY","XLI","XLE","XLU","XLRE","XLB","XLC","XLP",
        "SPY","QQQ","IWM","DIA","GLD","SLV","TLT","VXX",
        # Commodities ETFs (físicos y de futuros)
        "PSLV","PHYS","SGOL","IAU",        # oro/plata físicos Sprott/iShares
        "USO","UCO","DBO",                  # petróleo
        "DBC","PDBC","GSG",                 # commodities diversificados
        "COPX","CPER","JJC",                # cobre
        "WEAT","CORN","SOYB",               # agrícolas
        "BTC-USD","ETH-USD","SOL-USD",
        "AAPL","MSFT","AMZN","GOOGL","GOOG","META","TSLA","NVDA",
        "AMD","INTC","NFLX","ADBE","CRM","ORCL","CSCO","ACN",
        "PLTR","SOFI","NU","COIN","HOOD","DKNG","ROKU", "KR",
        "JPM","BAC","WFC","C","GS","MS","V","MA","AXP",
        "JNJ","UNH","LLY","PFE","MRK","ABBV","TMO",
        "PG","KO","PEP","COST","WMT","TGT","HD","MCD",
        "XOM","CVX","COP","SLB","EOG","SHOP",
        "BA","CAT","GE","LMT","RTX","HON", "SPCX", "MU", "WDC", "CCL",
        "DIS","CMCSA","TMUS","VZ","T","SNDK","TTWO","INCY","FIX","ALL","ALB","CBOE", "STX" , "SHOP", "RCL", 
    ]
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/91.0.4472.124 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        sp500_df = pd.read_html(StringIO(resp.text))[0]
        sp500_tickers = [t.replace(".", "-") for t in sp500_df["Symbol"].tolist()]
        result = sorted(list(set(base_assets + sp500_tickers)))
        # Guardar en caché local
        try:
            with open(_cache_file, "w") as _f:
                _json.dump({"ts": _time.time(), "tickers": result}, _f)
        except Exception:
            pass
        return result
    except Exception:
        result = sorted(list(set(base_assets)))
        try:
            with open(_cache_file, "w") as _f:
                _json.dump({"ts": _time.time(), "tickers": result}, _f)
        except Exception:
            pass
        return result


UNIVERSE: list[str] = get_market_universe()


# ─────────────────────────────────────────────────────────────
# CAPA DE DATOS
# ─────────────────────────────────────────────────────────────

def fetch_live_prices(tickers) -> dict:
    """Precios en tiempo real, SIEMPRE EN DÓLARES. Para los .MX además trae `price_native` / `prev_close_native`
    (en pesos, tal como cotiza el activo), `ccy` y `fx`: sirven para comparar contra alertas y objetivos que
    se capturan en pesos."""
    raw = _fetch_live_prices_native(tickers)
    mx = [t for t in raw if is_mxn_ticker(t)]
    if not mx:
        return raw
    fx = fx_now()
    out = dict(raw)
    for t in mx:
        p = dict(raw[t])
        nat, nat_prev = float(p.get("price", 0) or 0), float(p.get("prev_close", 0) or 0)
        p.update(price_native=nat, prev_close_native=nat_prev, ccy="MXN", fx=fx)
        if not fx:
            FX_MISSING.add(t)
            p.update(price=0.0, prev_close=0.0)
        else:
            FX_MISSING.discard(t)
            fp = _fx_before(p.get("asof")) or fx
            p["price"] = nat / fx
            p["prev_close"] = nat_prev / fp if nat_prev > 0 else 0.0
        out[t] = p
    return out


@st.cache_data(ttl=120, show_spinner=False)
def _fetch_live_prices_native(tickers) -> dict:
    """
    Precios en tiempo real (en la moneda de cotización de cada ticker).

    Descarga 5d de datos diarios y verifica la fecha del último bar:
    - Último bar = HOY  → price=hoy, prev_close=bar anterior (ayer)
    - Último bar = AYER → tenemos el prev_close; pide precio actual con fast_info
    - Último bar = HOY pero solo 1 bar → tenemos precio; pide prev_close con fast_info
    """
    prices: dict = {}
    if not tickers:
        return prices
    clean = [t for t in tickers if t and str(t).strip() not in ("", "nan")]
    if not clean:
        return prices

    # Si el mercado ya cerró (o aún no abrió), el último bar disponible es el
    # precio vigente — fast_info devolvería el mismo cierre (→ 0.00%).
    _mkt_now   = _get_market_status()
    today_date = _mkt_now["date"]
    _market_currently_open = _mkt_now["status"] == "open"

    close_df = pd.DataFrame()
    try:
        raw = yf.download(
            clean, period="5d", interval="1d",
            auto_adjust=True, prepost=False,
            progress=False, threads=True,
        )
        if not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                close_df = raw["Close"]
            elif len(clean) == 1:
                close_df = raw[["Close"]].rename(columns={"Close": clean[0]})
            else:
                close_df = raw
    except Exception:
        pass

    asof_map: dict = {}                 # fecha del último dato de cada precio (para avisar si está viejo)
    needs_today_price: list[str] = []   # tienen prev_close, les falta el precio de hoy
    needs_prev_close:  list[str] = []   # tienen precio de hoy, les falta prev_close
    needs_full:        list[str] = []   # no tienen nada del batch

    # Si hoy es feriado o fin de semana, el último bar disponible ya ES el precio correcto
    is_trading_day = _mkt_now["is_trading_day"]

    for t in clean:
        if close_df.empty or t not in close_df.columns:
            needs_full.append(t)
            continue

        vals = close_df[t].dropna()
        if vals.empty:
            needs_full.append(t)
            continue

        try:
            last_date = vals.index[-1].date()
        except Exception:
            last_date = None
        asof_map[t] = last_date

        if last_date == today_date:
            if len(vals) >= 2:
                try:
                    gap = (vals.index[-1].date() - vals.index[-2].date()).days
                except Exception:
                    gap = 1
                if gap <= 3:
                    prices[t] = {
                        "price":      float(vals.iloc[-1]),
                        "prev_close": float(vals.iloc[-2]),
                    }
                else:
                    prices[t] = {"price": float(vals.iloc[-1]), "prev_close": 0.0}
                    needs_prev_close.append(t)
            else:
                prices[t] = {"price": float(vals.iloc[-1]), "prev_close": 0.0}
                needs_prev_close.append(t)
        else:
            if not is_trading_day:
                # Feriado o fin de semana: el último bar es el cierre del último día hábil
                # — usarlo como precio actual y el bar anterior como prev_close
                if len(vals) >= 2:
                    try:
                        gap = (vals.index[-1].date() - vals.index[-2].date()).days
                    except Exception:
                        gap = 1
                    if gap <= 3:
                        prices[t] = {
                            "price":      float(vals.iloc[-1]),
                            "prev_close": float(vals.iloc[-2]),
                        }
                    else:
                        prices[t] = {"price": float(vals.iloc[-1]), "prev_close": 0.0}
                        needs_prev_close.append(t)
                else:
                    prices[t] = {"price": float(vals.iloc[-1]), "prev_close": float(vals.iloc[-1])}
            elif _market_currently_open:
                # Mercado abierto ahora: el bar de hoy aún no llegó al batch diario
                prices[t] = {"price": 0.0, "prev_close": float(vals.iloc[-1])}
                needs_today_price.append(t)
            else:
                # Antes de apertura o después de cierre: el último bar es el precio vigente
                if len(vals) >= 2:
                    try:
                        gap = (vals.index[-1].date() - vals.index[-2].date()).days
                    except Exception:
                        gap = 1
                    prices[t] = {
                        "price":      float(vals.iloc[-1]),
                        "prev_close": float(vals.iloc[-2]) if gap <= 4 else float(vals.iloc[-1]),
                    }
                else:
                    prices[t] = {"price": float(vals.iloc[-1]), "prev_close": float(vals.iloc[-1])}

    # Pedir solo lo que falta con fast_info (llamadas individuales, no batch)
    live_ok: set = set()                # precios de hoy obtenidos de verdad con fast_info
    for t in needs_today_price:
        try:
            lp = yf.Ticker(t).fast_info.last_price
            prices[t]["price"] = float(lp) if lp else prices[t]["prev_close"]
            if lp:
                live_ok.add(t)
        except Exception:
            prices[t]["price"] = prices[t]["prev_close"]

    for t in needs_prev_close:
        try:
            pc = yf.Ticker(t).fast_info.previous_close
            prices[t]["prev_close"] = float(pc) if pc else prices[t]["price"]
        except Exception:
            prices[t]["prev_close"] = prices[t]["price"]

    for t in needs_full:
        try:
            fi = yf.Ticker(t).fast_info
            prices[t] = {
                "price":      float(fi.last_price     or 0),
                "prev_close": float(fi.previous_close or 0),
            }
        except Exception:
            prices[t] = {"price": 0.0, "prev_close": 0.0}

    # Fecha del dato: con el mercado abierto el precio viene de fast_info (de hoy); si no, la del último bar
    for t, p_ in prices.items():
        p_["asof"] = today_date if t in live_ok else asof_map.get(t)
    return prices


fetch_live_prices.clear = _fetch_live_prices_native.clear      # los botones de "Actualizar" siguen funcionando


@st.cache_data(ttl=60, show_spinner=False)
def fetch_pulse_data(tickers: list[str]) -> dict:
    """
    Datos en tiempo real para las tarjetas Market Pulse.

    Fuente de verdad:
      prev_close      — último cierre diario (sin pre/post market)
      day_open        — primer bar de la sesión regular de hoy (prepost=False)
      price           — fast_info.last_price (tick más reciente)
      change_vs_prev  — (price - prev_close) / prev_close  → +9.64% como Yahoo
      change_vs_open  — (price - day_open)   / day_open    → movimiento intradiario

    Clave: prepost=False en todos los downloads para excluir pre/after market.
    """
    if not tickers:
        return {}

    result = {}

    # ── 1. Intraday sesión regular hoy (1m, sin pre/post) ─────
    # prepost=False es crítico: excluye las barras antes de 9:30am
    # que distorsionan el "open" y el sparkline
    try:
        intra_raw = yf.download(
            tickers, period="1d", interval="1m",
            auto_adjust=True, prepost=False,
            progress=False, threads=True,
        )
        if isinstance(intra_raw.columns, pd.MultiIndex):
            intra_close = intra_raw["Close"]
        else:
            intra_close = intra_raw[["Close"]].rename(
                columns={"Close": tickers[0]}) if len(tickers) == 1 else intra_raw
    except Exception:
        intra_close = pd.DataFrame()

    # ── 2. Histórico mensual → RSI / SMA20 / retorno 1S / prev_close de respaldo ──
    try:
        # 6 meses (no 1): el RSI de Wilder necesita historia para converger al mismo valor que
        # muestran Yahoo/TradingView; el volumen relativo sigue usando solo los últimos 20 días
        hist_1m = yf.download(
            tickers, period="6mo", interval="1d",
            auto_adjust=True, prepost=False,
            progress=False, threads=True,
        )
        if isinstance(hist_1m.columns, pd.MultiIndex):
            close_1m = hist_1m["Close"]
            vol_1m   = hist_1m["Volume"]
        else:
            close_1m = hist_1m[["Close"]].rename(
                columns={"Close": tickers[0]}) if len(tickers) == 1 else hist_1m
            vol_1m   = hist_1m[["Volume"]].rename(
                columns={"Volume": tickers[0]}) if len(tickers) == 1 else hist_1m
    except Exception:
        close_1m = pd.DataFrame()
        vol_1m   = pd.DataFrame()
    daily_close = close_1m

    # ── 4. Precios live via batch (reutiliza fetch_live_prices) ──
    live_prices = fetch_live_prices(tuple(sorted(tickers)))

    for t in tickers:
        # Precio y prev_close desde el batch ya cacheado
        price      = live_prices.get(t, {}).get("price",      0.0)
        prev_close = live_prices.get(t, {}).get("prev_close", 0.0)

        # Fallback: si el batch diario tiene mejor prev_close, usarlo
        if prev_close <= 0 and not daily_close.empty and t in daily_close.columns:
            dc = daily_close[t].dropna()
            if len(dc) >= 2:
                prev_close = float(dc.iloc[-2])

        # Apertura de hoy: primer bar de la sesión regular
        day_open = 0.0
        spark_p, spark_t = [], []
        if not intra_close.empty and t in intra_close.columns:
            s = intra_close[t].dropna()
            if not s.empty:
                day_open = float(s.iloc[0])       # primer bar = apertura oficial
                spark_p  = [round(float(v), 2) for v in s.values]
                spark_t  = [str(i.strftime("%H:%M")) for i in s.index]

        if is_mxn_ticker(t):                      # apertura y minigráfica salen en pesos: a dólares
            _fxp = fx_now()
            if _fxp:
                day_open = day_open / _fxp
                spark_p = [round(v / _fxp, 2) for v in spark_p]
            else:
                day_open, spark_p, spark_t = 0.0, [], []

        # Variaciones
        change_vs_prev = (price - prev_close) / prev_close if prev_close > 0 else 0.0
        change_vs_open = (price - day_open)   / day_open   if day_open   > 0 else 0.0

        # RSI / SMA20 / retorno semanal
        chg_1w = None
        rsi14  = None
        above_sma20 = None
        vol_ratio   = None

        if not close_1m.empty and t in close_1m.columns:
            cl = close_1m[t].dropna()
            if len(cl) >= 5:
                chg_1w = ret_n(cl, 5) if len(cl) >= 6 else None
            if len(cl) >= 14:
                v     = rsi_wilder(cl, 14).iloc[-1]
                rsi14 = float(v) if not (isinstance(v, float) and np.isnan(v)) else None
            if len(cl) >= 20:
                sma20       = cl.rolling(20).mean().iloc[-1]
                above_sma20 = bool(cl.iloc[-1] > sma20)

        if not vol_1m.empty and t in vol_1m.columns:
            vl = vol_1m[t].dropna()
            if len(vl) >= 5:
                avg_v     = vl.iloc[-21:-1].mean()          # promedio de los 20 días previos
                vol_ratio = float(vl.iloc[-1] / avg_v) if avg_v > 0 else None

        result[t] = {
            "price":          price,
            "prev_close":     prev_close,
            "day_open":       day_open,
            "change_vs_prev": change_vs_prev,
            "change_vs_open": change_vs_open,
            "change_1d":      change_vs_prev,   # alias
            "change_1w":      chg_1w,
            "rsi14":          rsi14,
            "above_sma20":    above_sma20,
            "vol_ratio":      vol_ratio,
            "spark_prices":   spark_p,
            "spark_times":    spark_t,
        }

    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_range_data(tickers: tuple, period: str) -> pd.DataFrame:
    """
    Cierres diarios ajustados para el período solicitado.
    period: '1M' | '6M' | 'YTD' | '1A'
    Devuelve DataFrame con columnas = tickers, índice = fecha.
    """
    _map = {"1M": "1mo", "6M": "6mo", "YTD": "ytd", "1A": "1y"}
    yf_period = _map.get(period, "1mo")
    if not tickers:
        return pd.DataFrame()
    try:
        _kw = {"period": yf_period}
        if period == "YTD":
            # El rendimiento del año se mide contra el ÚLTIMO CIERRE del año anterior; con period="ytd"
            # la base era el cierre del 2 de enero y se perdía el movimiento de ese primer día.
            _kw = {"start": f"{_today_mx().year - 1}-12-15"}
        raw = yf.download(
            list(tickers), interval="1d",
            auto_adjust=True, prepost=False, progress=False, threads=True, **_kw,
        )
        if raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            df = raw["Close"]
        else:
            df = raw[["Close"]].rename(columns={"Close": tickers[0]})
        df = df.dropna(how="all")
        # Aseguramos que el índice sea DatetimeIndex sin timezone
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        if period == "YTD":
            prev = df.index[df.index.year < _today_mx().year]
            if len(prev):
                df = df[df.index >= prev.max()]        # arranca en el último cierre del año anterior
        return frame_to_usd(df)
    except Exception:
        return pd.DataFrame()


def _dividend_info(info: dict) -> tuple[float, float]:
    """
    (rendimiento como fracción, dividendo anual por acción).
    Se calcula dividendo/precio porque Yahoo cambió `dividendYield` de fracción
    a porcentaje (0.47 ahora significa 0.47%, no 47%).
    """
    price = float(info.get("currentPrice") or info.get("regularMarketPrice")
                  or info.get("previousClose") or 0)
    rate = info.get("dividendRate") or info.get("trailingAnnualDividendRate")
    if rate and price > 0:
        return float(rate) / price, float(rate)
    etf_yield = info.get("yield")            # ETFs: ya viene como fracción
    if etf_yield:
        return float(etf_yield), float(etf_yield) * price
    dy = info.get("dividendYield")
    if dy:
        return float(dy) / 100, float(dy) / 100 * price
    return 0.0, 0.0


@st.cache_data(ttl=7200, show_spinner=False)
def fetch_events_data(tickers: tuple) -> dict:
    """
    Obtiene earnings dates y datos de dividendos para cada ticker.
    Retorna dict: {ticker: {next_earnings, div_yield, annual_div, next_ex_date, last_div}}
    TTL = 2h (los eventos no cambian con frecuencia).
    """
    result = {}
    for t in tickers:
        entry = {"next_earnings": None, "div_yield": 0.0,
                 "annual_div": 0.0, "next_ex_date": None, "last_div": 0.0}
        try:
            tk = yf.Ticker(t)
            # ── Earnings date ──────────────────────────────────────
            try:
                cal = tk.calendar
                if cal is not None:
                    ed = None
                    if isinstance(cal, dict):
                        ed = cal.get("Earnings Date")
                        if hasattr(ed, "__iter__") and not isinstance(ed, str):
                            ed = list(ed)[0] if ed else None
                    elif hasattr(cal, "columns") and "Earnings Date" in cal.columns:
                        ed = cal["Earnings Date"].iloc[0] if not cal.empty else None
                    elif hasattr(cal, "index") and "Earnings Date" in cal.index:
                        val = cal.loc["Earnings Date"]
                        ed = val.iloc[0] if hasattr(val, "iloc") else val
                    if ed is not None:
                        entry["next_earnings"] = pd.Timestamp(ed)
            except Exception:
                pass
            # ── Dividend info ──────────────────────────────────────
            try:
                info = tk.info or {}
                entry["div_yield"], entry["annual_div"] = _dividend_info(info)
                entry["beta"] = info.get("beta")
                ex_ts = info.get("exDividendDate")
                if ex_ts:
                    entry["next_ex_date"] = datetime.fromtimestamp(int(ex_ts))
            except Exception:
                pass
            try:
                divs = tk.dividends
                if not divs.empty:
                    entry["last_div"] = float(divs.iloc[-1])
            except Exception:
                pass
        except Exception:
            pass
        if is_mxn_ticker(t):                      # dividendos en pesos → dólares (rendimiento % no cambia)
            _fxe = fx_now()
            for _k in ("annual_div", "last_div"):
                entry[_k] = entry[_k] / _fxe if (_fxe and entry[_k]) else 0.0
        result[t] = entry
    return result


class _ProfilesUnavailable(Exception):
    """Menos de la mitad de los tickers devolvió perfil: no se cachea (pudo ser un bloqueo temporal)."""


def _yf_profile_raw(ticker: str) -> dict | None:
    """Perfil de un activo (sin llamadas a streamlit: corre en hilos). None si Yahoo no dio datos
    útiles (con límite de peticiones a veces devuelve un `info` casi vacío: eso cuenta como fallo)."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        return None
    if not (info.get("quoteType") or info.get("sector")):
        return None
    return {"name": info.get("shortName") or info.get("longName") or ticker,
            "sector": info.get("sector"), "industry": info.get("industry"),
            "country": info.get("country"), "type": info.get("quoteType"),
            "category": info.get("category")}


# Respaldos que NO dependen de Yahoo (desde servidores como Streamlit Cloud, Yahoo suele bloquear `info`)
_GICS_TO_YAHOO = {
    "Information Technology": "Technology", "Health Care": "Healthcare", "Financials": "Financial Services",
    "Consumer Discretionary": "Consumer Cyclical", "Consumer Staples": "Consumer Defensive",
    "Materials": "Basic Materials",
}
_KNOWN_FUNDS = {   # ETF conocidos → categoría
    "SPY": "Large Blend", "VOO": "Large Blend", "IVV": "Large Blend", "VTI": "Total Market",
    "QQQ": "Large Growth", "SCHG": "Large Growth", "VUG": "Large Growth", "IWM": "Small Blend",
    "DIA": "Large Value", "SCHD": "Dividendos", "VYM": "Dividendos", "TLT": "Bonos largos",
    "GLD": "Oro", "IAU": "Oro", "SGOL": "Oro", "PHYS": "Oro", "SLV": "Plata", "PSLV": "Plata",
    "USO": "Petróleo", "XLK": "Sector tecnología", "XLF": "Sector financiero", "XLV": "Sector salud",
    "XLE": "Sector energía", "XLY": "Sector consumo", "XLI": "Sector industrial", "XLU": "Sector servicios",
    "VXX": "Volatilidad", "BTC-USD": "Cripto", "ETH-USD": "Cripto", "SOL-USD": "Cripto",
}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sp500_sectors() -> dict:
    """{ticker: sector (nombre estilo Yahoo)} de la tabla del S&P 500 en Wikipedia (la misma fuente
    del universo de la app). Se lanza si falla, así no se cachea el fallo."""
    resp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, timeout=10)
    resp.raise_for_status()
    df = pd.read_html(StringIO(resp.text))[0]
    return {str(r["Symbol"]).replace(".", "-"): _GICS_TO_YAHOO.get(r["GICS Sector"], r["GICS Sector"])
            for _, r in df.iterrows()}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_profiles(tickers: tuple) -> dict:
    """{ticker: {name, sector, industry, country, type, category} | None} desde Yahoo. Caché de 24 h.
    Si menos de la mitad responde se lanza (no se cachea: suele ser un bloqueo temporal)."""
    from concurrent.futures import ThreadPoolExecutor
    res: dict = {}
    if tickers:
        with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as ex:
            for t, r in zip(tickers, ex.map(_yf_profile_raw, tickers)):
                res[t] = r
        if sum(v is not None for v in res.values()) * 2 < len(tickers):
            raise _ProfilesUnavailable("yfinance devolvió perfiles de menos de la mitad de los tickers")
    return res


def _catalog_profile(t: str) -> dict | None:
    """Perfil guardado en el catálogo del repositorio (sector, industria y país de la sede, tomados de Yahoo al generarlo), o None."""
    try:
        from pmgr.catalog import profile_of
        p = profile_of(t)
    except Exception:
        return None
    return p if p and (p.get("sector") or p.get("type")) else None


def get_profiles(tickers) -> dict:
    """Perfil por ticker combinando, en este orden: lo que TÚ clasificaste a mano
    (`manual_profiles`) → Yahoo → ETF conocidos → catálogo guardado en el repositorio → sector del S&P 500 (Wikipedia). Nunca lanza.
    Si Yahoo respondió pero sin país, el país se completa con el del catálogo. El país nunca se supone por pertenecer al S&P 500.
    Devuelve {ticker: {..., "source": "manual"|"yahoo"|"conocido"|"catalogo"|"sp500"} | None}."""
    tks = tuple(sorted({str(t).strip().upper() for t in tickers if str(t).strip()}))
    try:
        yh = dict(fetch_profiles(tks))
    except Exception:
        yh = {}
    out: dict = {}
    sp = None
    manual = st.session_state.get("manual_profiles") or {}
    for t in tks:
        m = manual.get(t) or {}
        p = yh.get(t)
        cat = None
        if p and (p.get("sector") or p.get("type")):
            prof = dict(p, source="yahoo")
            if not prof.get("country") and str(prof.get("type") or "").upper() == "EQUITY":
                cat = _catalog_profile(t)
                if cat and cat.get("country"):
                    prof["country"] = cat["country"]
        else:
            if t in _KNOWN_FUNDS:
                prof = {"name": t, "sector": None, "industry": None, "country": None, "type": "ETF",
                        "category": _KNOWN_FUNDS[t], "source": "conocido"}
            elif _catalog_profile(t):
                prof = dict(_catalog_profile(t), source="catalogo")
            else:
                if sp is None:
                    try:
                        sp = fetch_sp500_sectors()
                    except Exception:
                        sp = {}
                # Wikipedia solo trae el sector: el país NO se supone (hay empresas del S&P 500 con sede fuera de EE. UU.)
                prof = ({"name": t, "sector": sp[t], "industry": None, "country": None, "type": "EQUITY", "category": None,
                         "source": "sp500"} if t in sp else None)
        if m.get("sector") or m.get("country"):
            prof = dict(prof or {"name": t, "type": None, "category": None, "industry": None},
                        sector=m.get("sector") or (prof or {}).get("sector"),
                        country=m.get("country") or (prof or {}).get("country"), source="manual")
            if m.get("sector"):
                prof["type"] = "EQUITY"          # lo que tú escribes manda sobre "es un fondo"
        out[t] = prof
    return out


class _HistoryUnavailable(Exception):
    """La descarga de históricos no devolvió datos (no se guarda en caché)."""


_HIST_FAILS: dict = {}     # (tickers, start, end) → (hora del fallo, motivo)


_HIST_STATUS: dict = {}    # último motivo de fallo, para mostrarlo en pantalla


def _closes_from_download(raw, tickers: list[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["Close"].copy()
    else:
        df = raw[["Close"]].copy() if "Close" in raw.columns else raw.copy()
        if len(tickers) == 1:
            df.columns = [tickers[0]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    # Un hueco suelto de Yahoo en un activo (un día sin dato) hacía caer el valor del portafolio y
    # rebotar al día siguiente. ffill solo rellena DESPUÉS del primer dato (no inventa historia).
    return df.dropna(how="all", axis=1).ffill().dropna(how="all")


def _yf_errors_dict() -> dict | None:
    """Diccionario interno donde yfinance anota los errores (no lanza excepción).
    En yfinance ≥1.x `yf.shared` ya no es atributo del paquete: se importa el submódulo."""
    try:
        import yfinance.shared as _sh
        e = getattr(_sh, "_ERRORS", None)
        return e if isinstance(e, dict) else None
    except Exception:
        return None


def _yf_error_summary() -> str:
    """Mensaje de error que yfinance guarda internamente (no lanza excepción)."""
    errs = dict(_yf_errors_dict() or {})
    if not errs:
        return ""
    msgs = list(dict.fromkeys(str(m)[:160] for m in errs.values()))
    return f"{len(errs)} ticker(s) sin respuesta — {msgs[0]}"


def _download_history(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, str]:
    """
    Descarga cierres ajustados con reintentos: (1) lote, (2) lote sin hilos para
    lo que faltó, (3) uno por uno. Devuelve (precios, motivo si algo falló).
    """
    import time
    # yfinance trata `end` como exclusivo: sumar 1 día para incluir la fecha final
    end_incl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if pd.Timestamp(start) >= pd.Timestamp(end_incl):
        return pd.DataFrame(), f"El rango de fechas está vacío ({start} → {end})."

    frames, reason = [], ""
    missing = list(tickers)
    for attempt, threads in enumerate((True, False)):
        if not missing:
            break
        if attempt:
            time.sleep(1.5)
        try:
            got = _closes_from_download(
                yf.download(missing, start=start, end=end_incl, auto_adjust=True,
                            progress=False, threads=threads), missing)
        except Exception as e:
            got, reason = pd.DataFrame(), f"{type(e).__name__}: {str(e)[:160]}"
        if not got.empty:
            frames.append(got)
            missing = [t for t in missing if t not in got.columns]
        else:
            reason = _yf_error_summary() or reason

    if missing and len(missing) <= 30:
        for t in list(missing):
            try:
                h = yf.Ticker(t).history(start=start, end=end_incl, auto_adjust=True)["Close"].dropna()
                if not h.empty:
                    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
                    frames.append(h.rename(t).to_frame())
                    missing.remove(t)
            except Exception as e:
                reason = reason or f"{type(e).__name__}: {str(e)[:160]}"

    if not frames:
        return pd.DataFrame(), (reason or _yf_error_summary()
                                or "Yahoo Finance no devolvió datos para ese rango.")
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()].sort_index()
    df = df[[t for t in tickers if t in df.columns]]
    return df.ffill().dropna(how="all"), ""


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_history_cached(tickers: tuple, start: str, end: str) -> pd.DataFrame:
    df, reason = _download_history(list(tickers), start, end)
    if df.empty:
        # Lanzar para que st.cache_data NO guarde el resultado vacío 15 minutos
        raise _HistoryUnavailable(reason)
    return df


def fetch_history_native(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Histórico de precios de cierre (ajustados) en la MONEDA EN QUE COTIZA cada ticker (los .MX en pesos).
    Tolera fallos temporales de Yahoo:
    no guarda en caché una descarga vacía, reintenta, y si aun así falla devuelve
    la última descarga buena de esta sesión. El motivo queda en _HIST_STATUS.
    """
    import time
    clean = list(dict.fromkeys(
        str(t).strip() for t in (tickers or [])
        if t and str(t).strip() and str(t).strip().upper() not in ("NAN", "NONE", CASH_TICKER)))
    if not clean:
        return pd.DataFrame()
    key = (tuple(clean), start, end)
    good_key = (tuple(clean), start)
    try:
        last_good = st.session_state.setdefault("_hist_last_good", {})
    except Exception:
        last_good = {}

    failed = _HIST_FAILS.get(key)
    if failed and time.time() - failed[0] < 45:        # no martillar a Yahoo en cada clic
        _HIST_STATUS.update(error=failed[1], stale=good_key in last_good)
        return last_good.get(good_key, pd.DataFrame())
    try:
        df = _fetch_history_cached(*key)
        _HIST_FAILS.pop(key, None)
        _HIST_STATUS.update(error="", stale=False)
        last_good[good_key] = df
        return df
    except Exception as e:
        reason = str(e) or type(e).__name__
        _HIST_FAILS[key] = (time.time(), reason)
        _HIST_STATUS.update(error=reason, stale=good_key in last_good)
        return last_good.get(good_key, pd.DataFrame())


# ─────────────────────────────────────────────────────────────
# MONEDA: los .MX cotizan en pesos; el portafolio se mide en dólares
# ─────────────────────────────────────────────────────────────
# `fetch_history` / `fetch_live_prices` / `fetch_range_data` / `fetch_pulse_data` devuelven SIEMPRE dólares: los
# precios de los tickers .MX se dividen entre el USD/MXN de cada fecha (o el vigente, en precios en vivo). Los
# demás tickers no se tocan (el mismo objeto, bit a bit). Si no hay tipo de cambio real, el ticker .MX se
# excluye y se avisa (FX_MISSING): nunca se trata un precio en pesos como si fueran dólares.
FX_TICKER = "USDMXN=X"


FX_MISSING: set = set()          # tickers .MX excluidos por falta de tipo de cambio (los lee la pantalla)


def fx_now() -> float | None:
    """USD/MXN vigente real; el último bueno de esta sesión si Yahoo falla ahora; None si nunca hubo uno.
    (A diferencia de get_usd_mxn, jamás inventa un valor: una conversión con un TC inventado sería un error silencioso.)"""
    try:
        v = _fetch_usd_mxn()
        st.session_state["_last_fx"] = v
        return v
    except Exception:
        v = st.session_state.get("_last_fx")
        return float(v) if v else None


def fetch_fx_history(start: str, end: str) -> pd.Series:
    """Serie diaria USD/MXN (cierres, sin huecos hacia adelante). Vacía si Yahoo no responde."""
    try:
        df = fetch_history_native([FX_TICKER], start, end)
        if FX_TICKER in df.columns:
            s = df[FX_TICKER].dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, "tz", None) is not None \
                else pd.to_datetime(s.index)
            return s[(s > 5) & (s < 100)]            # un valor imposible es un dato malo, no un tipo de cambio
    except Exception:
        pass
    return pd.Series(dtype=float)


@st.cache_data(ttl=900, show_spinner=False)
def _unadjusted_close_cached(ticker: str, start: str, end: str) -> pd.Series:
    end_incl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    h = yf.Ticker(ticker).history(start=start, end=end_incl, auto_adjust=False)["Close"].dropna()
    if h.empty:
        raise _HistoryUnavailable("Yahoo no devolvió cierres sin ajustar.")      # que no se cachee el vacío
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    h = h[~h.index.duplicated(keep="last")].sort_index()
    return h.rename(ticker)


def fetch_close_unadjusted(ticker: str, start: str, end: str) -> pd.Series:
    """Cierre SIN ajustar por dividendos (Yahoo sí lo ajusta por splits). Comparado con el cierre ajustado de
    `fetch_history`, la diferencia es el efecto de los dividendos reinvertidos. Serie vacía si Yahoo falla."""
    try:
        return _unadjusted_close_cached(ticker, start, end)
    except Exception:
        return pd.Series(dtype=float)


def fx_for_index(index) -> pd.Series | None:
    """USD/MXN vigente en cada fecha de `index` (último dato hasta ese día; el primero si la fecha es anterior
    al historial). None si no hay tipo de cambio. La serie devuelta usa el mismo índice que `index`."""
    idx = pd.DatetimeIndex(index)
    if len(idx) == 0:
        return None
    day = idx.tz_localize(None) if idx.tz is not None else idx
    day = day.normalize()
    fx = fetch_fx_history((day.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
                          day.max().strftime("%Y-%m-%d"))
    if fx.empty:
        return None
    fx = fx[~fx.index.duplicated(keep="last")].sort_index()
    a = fx.reindex(fx.index.union(day.unique())).ffill().bfill().reindex(day)    # `day` puede repetir fechas
    a.index = idx
    return a


def frame_to_usd(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte a USD las columnas .MX de un DataFrame de precios (índice = fechas). Si no hay ninguna columna .MX
    devuelve el mismo objeto; si no hay tipo de cambio, quita esas columnas y las anota en FX_MISSING."""
    if df is None or df.empty:
        return df
    mx = [c for c in df.columns if is_mxn_ticker(c)]
    if not mx:
        return df
    fx = fx_for_index(df.index)
    out = df.copy()
    if fx is None:
        FX_MISSING.update(mx)
        return out.drop(columns=mx)
    FX_MISSING.difference_update(mx)
    for c in mx:
        out[c] = out[c] / fx
    return out


def _fx_before(asof, days: int = 20) -> float | None:
    """Último USD/MXN con fecha anterior a `asof` (para convertir el cierre previo)."""
    if asof is None:
        return None
    try:
        a = pd.Timestamp(asof).normalize()
        s = fetch_fx_history((a - pd.Timedelta(days=days)).strftime("%Y-%m-%d"), a.strftime("%Y-%m-%d"))
        s = s[s.index < a]
        return float(s.iloc[-1]) if len(s) else None
    except Exception:
        return None


def fetch_history(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Histórico de cierres ajustados SIEMPRE EN DÓLARES (ver `fetch_history_native` para la moneda de cotización)."""
    return frame_to_usd(fetch_history_native(tickers, start, end))


def clear_history_cache() -> None:
    _fetch_history_cached.clear()
    _HIST_FAILS.clear()
    _HIST_STATUS.clear()


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_usd_mxn() -> float:
    """Tipo de cambio actual; lanza si Yahoo no responde (así un fallo no se guarda en caché 5 min)."""
    p = yf.Ticker("USDMXN=X").fast_info.last_price
    if not p or not (5 < float(p) < 100):          # valor imposible: se trata como fallo
        raise RuntimeError("USDMXN sin dato")
    return float(p)


def get_usd_mxn() -> float:
    """USD→MXN. Si Yahoo falla usa el último valor bueno de esta sesión; solo si nunca hubo uno
    cae a 17.5 (antes siempre inventaba 17.5 aunque el dólar ya estuviera cerca de 20)."""
    try:
        v = _fetch_usd_mxn()
        st.session_state["_last_fx"] = v
        return v
    except Exception:
        return float(st.session_state.get("_last_fx", 17.5))


def _news_age(ts: int) -> str:
    if not ts:
        return ""
    try:
        delta = datetime.now() - datetime.fromtimestamp(ts)
        if delta.days == 0:
            h = delta.seconds // 3600
            return f"hace {h}h" if h > 0 else "hace menos de 1h"
        return f"hace {delta.days}d"
    except Exception:
        return ""


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# HELPERS: Fetch rich per-stock data
# ─────────────────────────────────────────────────────────────

def _hist_to_usd(hist: pd.DataFrame) -> pd.DataFrame:
    """Historial OHLCV de UN ticker .MX (en pesos) a dólares, con el USD/MXN de cada día."""
    if hist is None or hist.empty:
        return hist
    fx = fx_for_index(hist.index)
    if fx is None:
        raise RuntimeError("Sin tipo de cambio USD/MXN: no se puede mostrar un ticker .MX en dólares ahora mismo")
    out = hist.copy()
    for c in ("Open", "High", "Low", "Close", "Dividends"):
        if c in out.columns:
            out[c] = out[c] / fx
    return out


def _mx_factors(ticker: str, info: dict | None = None) -> tuple[float, float, float | None]:
    """(factor de precio, factor de estados financieros, USD/MXN) para convertir a dólares un ticker .MX.
    Para el resto: (1, 1, None). Lanza si hace falta convertir y no hay tipo de cambio (así no se guarda en caché)."""
    if not is_mxn_ticker(ticker):
        return 1.0, 1.0, None
    fx = fx_now()
    if not fx:
        raise RuntimeError("Sin tipo de cambio USD/MXN: no se puede mostrar un ticker .MX en dólares ahora mismo")
    fin = (info or {}).get("financialCurrency") or "MXN"
    return 1.0 / fx, (1.0 / fx if fin == "MXN" else 1.0), fx


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stock_full(ticker: str) -> dict:
    """
    Descarga todos los datos disponibles de un ticker:
    precios 1Y, indicadores técnicos, fundamentales,
    analistas, calendario de eventos, noticias.
    """
    out = {"ticker": ticker, "ok": False}
    try:
        tk   = yf.Ticker(ticker)
        info = tk.info or {}

        # ── Identidad ────────────────────────────────────────
        kx, kf, fxv = _mx_factors(ticker, info)    # .MX: pesos → dólares (1.0 para el resto)
        if fxv:
            out["ccy"], out["fx"] = "MXN", fxv
        _sc = lambda v, k: (v * k if isinstance(v, (int, float)) else v)
        out["name"]      = info.get("longName") or ticker
        out["sector"]    = info.get("sector",    "—")
        out["industry"]  = info.get("industry",  "—")
        out["country"]   = info.get("country",   "—")
        out["mktcap"]    = _sc(info.get("marketCap"), kx)
        out["employees"] = info.get("fullTimeEmployees")
        out["description"] = info.get("longBusinessSummary", "")

        # ── Precio ───────────────────────────────────────────
        out["price"]      = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0) * kx
        out["prev_close"] = float(info.get("regularMarketPreviousClose") or info.get("previousClose") or 0) * kx
        out["open"]       = float(info.get("regularMarketOpen") or info.get("open") or 0) * kx
        out["day_high"]   = float(info.get("dayHigh") or info.get("regularMarketDayHigh") or 0) * kx
        out["day_low"]    = float(info.get("dayLow")  or info.get("regularMarketDayLow")  or 0) * kx
        out["wk52_high"]  = float(info.get("fiftyTwoWeekHigh") or 0) * kx
        out["wk52_low"]   = float(info.get("fiftyTwoWeekLow")  or 0) * kx

        # Si Yahoo devolvió info vacío (tasa limitada, error temporal), forzar re-intento
        if out["price"] == 0 and info.get("quoteType") in ("EQUITY", "ETF", None, ""):
            raise ValueError(f"Yahoo Finance devolvió precio 0 para {ticker} — reintentando")
        out["volume"]     = info.get("regularMarketVolume") or info.get("volume") or 0
        out["avg_volume"] = info.get("averageVolume") or 1
        out["beta"]       = info.get("beta")
        out["change_1d"]  = (out["price"] - out["prev_close"]) / out["prev_close"] \
                            if out["prev_close"] > 0 else 0.0

        # ── Fundamentales ─────────────────────────────────────
        def _f(k): return round(float(v), 4) if (v := info.get(k)) is not None else None
        out["pe"]             = _f("trailingPE")
        out["forward_pe"]     = _f("forwardPE")
        out["peg"]            = _f("pegRatio")
        out["ev_ebitda"]      = _f("enterpriseToEbitda")
        out["pb"]             = _f("priceToBook")
        out["ps"]             = _f("priceToSalesTrailing12Months")
        out["roe"]            = _f("returnOnEquity")
        out["roa"]            = _f("returnOnAssets")
        out["profit_margin"]  = _f("profitMargins")
        out["op_margin"]      = _f("operatingMargins")
        out["gross_margin"]   = _f("grossMargins")
        out["rev_growth"]     = _f("revenueGrowth")
        out["earn_growth"]    = _f("earningsGrowth")
        out["earn_qgrowth"]   = _f("earningsQuarterlyGrowth")
        out["debt_equity"]    = _f("debtToEquity")
        out["current_ratio"]  = _f("currentRatio")
        out["quick_ratio"]    = _f("quickRatio")
        _dy, _ = _dividend_info(info)
        out["dividend_yield"] = round(_dy, 4) if _dy > 0 else None
        out["payout_ratio"]   = _f("payoutRatio")
        out["ebitda"]         = _sc(info.get("ebitda"), kf)
        out["revenue"]        = _sc(info.get("totalRevenue"), kf)
        out["fcf"]            = _sc(info.get("freeCashflow"), kf)
        out["cash"]           = _sc(info.get("totalCash"), kf)
        out["total_debt"]     = _sc(info.get("totalDebt"), kf)
        out["eps_trailing"]   = _sc(_f("trailingEps"), kf)
        out["eps_forward"]    = _sc(_f("forwardEps"), kf)
        out["next_earn_date"] = None
        out["ex_div_date"]    = None

        # ── Calendario ─────────────────────────────────────────
        try:
            cal = tk.calendar
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date")
                if ed:
                    out["next_earn_date"] = str(ed[0] if isinstance(ed, list) else ed)
                dd = cal.get("Ex-Dividend Date")
                if dd:
                    out["ex_div_date"] = str(dd)
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                for row_lbl in ["Earnings Date", "Earnings High", "Earnings Low"]:
                    if row_lbl in cal.index:
                        out["next_earn_date"] = str(cal.loc[row_lbl].iloc[0])
                        break
        except Exception:
            pass

        # ── Analistas ────────────────────────────────────────
        out["analyst_key"]  = info.get("recommendationKey", "—")
        out["n_analysts"]   = int(info.get("numberOfAnalystOpinions") or 0)
        out["target_mean"]  = _sc(_f("targetMeanPrice"), kx)
        out["target_high"]  = _sc(_f("targetHighPrice"), kx)
        out["target_low"]   = _sc(_f("targetLowPrice"), kx)
        out["upside"]       = (out["target_mean"] - out["price"]) / out["price"] \
                              if out["target_mean"] and out["price"] > 0 else None
        out["buy"]  = 0
        out["hold"] = 0
        out["sell"] = 0
        try:
            rec = tk.recommendations
            if rec is not None and not rec.empty:
                last = rec.tail(3)
                for col in last.columns:
                    cl = col.lower()
                    if   "strong buy" in cl or "strongbuy" in cl: out["buy"]  += int(last[col].sum())
                    elif "buy"        in cl:                       out["buy"]  += int(last[col].sum())
                    elif "hold" in cl or "neutral" in cl:          out["hold"] += int(last[col].sum())
                    elif "sell" in cl or "underperform" in cl:     out["sell"] += int(last[col].sum())
        except Exception:
            pass

        # ── Noticias ──────────────────────────────────────────
        try:
            out["news"] = _parse_news(tk.news or [], 8)
        except Exception:
            out["news"] = []

        # ── Historial 1 año + indicadores técnicos ────────────
        hist = tk.history(period="1y", auto_adjust=True)
        if fxv:
            hist = _hist_to_usd(hist)
        out["hist"] = hist
        out["hist_ok"] = not hist.empty
        _add_technicals(out, hist)

        out["ok"] = True
    except Exception as e:
        out["error"] = str(e)
        # Re-raise para que @st.cache_data NO guarde el fallo en caché —
        # así el próximo intento del usuario vuelve a llamar a Yahoo Finance
        raise RuntimeError(str(e)) from e

    return out


def _parse_news(news_raw: list, limit: int) -> list[dict]:
    """Noticias de yfinance en formato nuevo ({"content": {...}}) o el anterior."""
    out = []
    for n in news_raw:
        c = n.get("content") or n
        title = c.get("title", "")
        if not title:
            continue
        provider = (c.get("provider") or {}).get("displayName", "") or c.get("publisher", "")
        url      = (c.get("canonicalUrl") or {}).get("url", "") or c.get("link", "")
        ts       = n.get("providerPublishTime", 0)
        if c.get("pubDate"):
            try:
                ts = int(pd.Timestamp(c["pubDate"]).timestamp())
            except Exception:
                pass
        out.append({"title": title, "publisher": provider, "link": url, "age": _news_age(ts)})
        if len(out) >= limit:
            break
    return out


def _add_technicals(out: dict, hist: pd.DataFrame) -> None:
    """SMA, RSI, MACD, Bollinger, volumen relativo, retornos y drawdown (desde el histórico)."""
    if hist.empty or len(hist) < 20:
        return
    close = hist["Close"]
    vol_s = hist["Volume"]

    out["sma20"]  = close.rolling(20).mean().iloc[-1]
    out["sma50"]  = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
    out["sma200"] = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None

    _rsi = rsi_wilder(close, 14).iloc[-1]
    out["rsi"] = float(_rsi) if pd.notna(_rsi) else None

    ema12 = close.ewm(span=12, adjust=False).mean()      # EMA recursiva, como los gráficos estándar
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line   = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    out["macd"]        = float(macd_line.iloc[-1])
    out["macd_signal"] = float(signal_line.iloc[-1])
    out["macd_hist"]   = float((macd_line - signal_line).iloc[-1])

    sma20_s = close.rolling(20).mean()
    std20   = close.rolling(20).std()
    out["bb_upper"] = float((sma20_s + 2*std20).iloc[-1])
    out["bb_lower"] = float((sma20_s - 2*std20).iloc[-1])
    out["bb_pct"]   = float(
        (close.iloc[-1] - (sma20_s - 2*std20).iloc[-1]) / (4*std20.iloc[-1])
    ) if std20.iloc[-1] > 0 else 0.5

    vmean = vol_s.rolling(20).mean().iloc[-1]
    out["vol_ratio"] = float(vol_s.iloc[-1] / vmean) if vmean > 0 else 1.0

    p = close
    out["ret_1w"]  = ret_n(p, 5)        # 5 / 21 / 63 / 126 sesiones (cierre actual vs hace N sesiones)
    out["ret_1m"]  = ret_n(p, 21)
    out["ret_3m"]  = ret_n(p, 63)
    out["ret_6m"]  = ret_n(p, 126)
    out["ret_1y"]  = float(p.iloc[-1]/p.iloc[0]-1)

    cum_max = p.cummax()
    out["max_dd"] = float(((p - cum_max) / cum_max).min())

    wh, wl = out.get("wk52_high") or 0, out.get("wk52_low") or 0
    out["from_ath"] = float(p.iloc[-1]/wh - 1) if wh > 0 else 0
    out["from_atl"] = float(p.iloc[-1]/wl - 1) if wl > 0 else 0


_STOCK_TEXT_FIELDS = ("sector", "industry", "country", "description", "analyst_key")


_STOCK_NUM_FIELDS = (
    "mktcap", "employees", "beta", "pe", "forward_pe", "peg", "ev_ebitda", "pb", "ps",
    "roe", "roa", "profit_margin", "op_margin", "gross_margin", "rev_growth", "earn_growth",
    "earn_qgrowth", "debt_equity", "current_ratio", "quick_ratio", "dividend_yield",
    "ebitda", "revenue", "fcf", "cash", "total_debt", "eps_trailing", "eps_forward",
    "next_earn_date", "ex_div_date", "target_mean", "target_high", "target_low", "upside",
)


@st.cache_data(ttl=120, show_spinner=False)
def fetch_stock_basic(ticker: str) -> dict:
    """
    Respaldo cuando Yahoo no entrega `info` (límite de peticiones): precio, 52 semanas
    y técnicos salen del histórico, que casi siempre sí responde. Sin fundamentales.
    """
    tk   = yf.Ticker(ticker)
    hist = tk.history(period="1y", auto_adjust=True)
    if hist.empty:
        raise RuntimeError(f"Yahoo Finance no devolvió historial para {ticker}")
    _, _, fxv = _mx_factors(ticker)
    if fxv:
        hist = _hist_to_usd(hist)
    out = {"ticker": ticker, "name": ticker, "degraded": True,
           **{k: "—" for k in _STOCK_TEXT_FIELDS},
           **{k: None for k in _STOCK_NUM_FIELDS},
           "n_analysts": 0, "buy": 0, "hold": 0, "sell": 0, "news": []}
    close = hist["Close"]
    out["price"]      = float(close.iloc[-1])
    out["prev_close"] = float(close.iloc[-2]) if len(close) > 1 else out["price"]
    out["change_1d"]  = out["price"] / out["prev_close"] - 1 if out["prev_close"] > 0 else 0.0
    out["open"]       = float(hist["Open"].iloc[-1])
    out["day_high"]   = float(hist["High"].iloc[-1])
    out["day_low"]    = float(hist["Low"].iloc[-1])
    out["wk52_high"]  = float(hist["High"].max())
    out["wk52_low"]   = float(hist["Low"].min())
    out["volume"]     = float(hist["Volume"].iloc[-1])
    out["avg_volume"] = float(hist["Volume"].tail(60).mean() or 1)
    try:
        out["news"] = _parse_news(tk.news or [], 8)
    except Exception:
        pass
    out["hist"], out["hist_ok"] = hist, True
    if fxv:
        out["ccy"], out["fx"] = "MXN", fxv
    _add_technicals(out, hist)
    out["ok"] = True
    return out
