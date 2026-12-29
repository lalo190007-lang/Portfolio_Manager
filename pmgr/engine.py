"""Transacciones, splits, posiciones, P&L, TWR y XIRR."""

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
    downside_deviation,
    max_drawdown,
)
from pmgr.config import (
    CASH_TICKER,
    TRADING_DAYS,
    _today_mx,
    _txns_fingerprint,
    is_mxn_ticker,
)
from pmgr.data import (
    FX_MISSING,
    _yf_errors_dict,
    fx_for_index,
)
from pmgr.storage import (
    _load_anthropic_key,
    _load_banxico_token,
)


# ─────────────────────────────────────────────────────────────
# MÉTRICAS DE PERFORMANCE
# ─────────────────────────────────────────────────────────────

def compute_performance_metrics(returns: pd.Series, rf_annual: float = 0.0) -> dict:
    """
    Calcula métricas de rendimiento de una serie de retornos diarios.

    Notas sobre anualización:
    - Con < 252 días de datos la anualización es indicativa, no confiable.
    - 'Retorno Período' es siempre el retorno real acumulado sin anualizar.
    - 'Retorno Anualizado' solo se presenta si hay ≥ 180 días de datos;
      de lo contrario se devuelve None para que la UI lo marque como
      estimado.
    """
    if returns.empty or len(returns) < 5:
        return {}

    n_days   = len(returns)
    rf_daily = rf_annual / TRADING_DAYS
    excess   = returns - rf_daily

    # ── Retorno real del período (sin anualizar) ──────────────────
    period_return = (1 + returns).prod() - 1

    # ── Anualización (solo si hay datos suficientes) ──────────────
    # Con < 180 días la anualización exagera enormemente cualquier
    # retorno positivo — se marca como estimado.
    if n_days >= TRADING_DAYS:
        # Período completo de ≥ 1 año → anualización fiable
        ann_return      = (1 + returns).prod() ** (TRADING_DAYS / n_days) - 1
        ann_return_est  = False
    else:
        # Período < 1 año → anualizar matemáticamente pero avisar
        ann_return      = (1 + returns).prod() ** (TRADING_DAYS / n_days) - 1
        ann_return_est  = True   # flag: "este dato es una proyección, no histórico"

    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)

    # Sharpe — se calcula sobre retornos del período, no anualizado,
    # para evitar inflar el ratio cuando n_days es pequeño.
    # Usamos la versión estándar (anualizada) pero con el vol correcto.
    sharpe = (excess.mean() / returns.std() * np.sqrt(TRADING_DAYS)
              if returns.std() > 0 else 0.0)

    # ── Drawdown ──────────────────────────────────────────────────
    max_dd = max_drawdown(returns)       # cuenta el capital inicial como primer máximo

    # ── Calmar — solo fiable con ≥ 1 año ─────────────────────────
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

    # ── Sortino ───────────────────────────────────────────────────
    # Definición estándar: (retorno medio anualizado − tasa libre de riesgo) / desviación a la baja anual, con la tasa libre de
    # riesgo como retorno mínimo aceptable. La desviación a la baja es la raíz del promedio de min(r − rf, 0)² sobre TODOS los
    # días. El numerador es el exceso medio (aritmético) anualizado, igual que en el Sharpe, no el retorno compuesto.
    sortino_vol = downside_deviation(returns, rf_daily)
    sortino     = excess.mean() * TRADING_DAYS / sortino_vol if sortino_vol > 0 else 0.0

    # ── Win rate, VaR, CVaR ───────────────────────────────────────
    win_rate = (returns > 0).mean()
    var_95   = returns.quantile(0.05)
    cvar_95  = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95

    return {
        "Retorno Período":    period_return,    # siempre real, sin anualizar
        "Retorno Anualizado": ann_return,        # puede ser proyección si < 1 año
        "Retorno Anual Est":  ann_return_est,    # True = proyección (<1 año de datos)
        "N Días":             n_days,
        "Volatilidad Anual":  ann_vol,
        "Sharpe Ratio":       sharpe,
        "Sortino Ratio":      sortino,
        "Max Drawdown":       max_dd,
        "Calmar Ratio":       calmar,
        "Win Rate":           win_rate,
        "VaR 95%":            var_95,
        "CVaR 95%":           cvar_95,
    }


def build_portfolio_equity(holdings: pd.DataFrame, prices_df: pd.DataFrame) -> pd.Series:
    """Construye la curva de valor del portafolio a lo largo del tiempo.
    NOTA: usa posiciones actuales para TODO el historial — solo usar como fallback.
    """
    if prices_df.empty or holdings.empty:
        return pd.Series(dtype=float)

    equity = pd.Series(0.0, index=prices_df.index)
    for _, row in holdings.iterrows():
        ticker = str(row.get("Ticker", "")).strip()
        shares = float(row.get("Shares", 0))
        if ticker in prices_df.columns and shares > 0:
            equity = equity + prices_df[ticker] * shares

    return equity.dropna()


def _replay_portfolio(txns: pd.DataFrame, prices_df: pd.DataFrame) -> tuple[pd.Series, dict]:
    """
    Recorre los días hábiles de `prices_df` aplicando las transacciones en orden.
    Devuelve (NAV diario, flujos de capital por día hábil).

    · Una transacción con fecha no hábil (fin de semana/feriado) se aplica — y su
      flujo se registra — el siguiente día hábil, así el TWR no ve un salto falso.
    · ADJUSTMENT fija los títulos; su flujo se valora al cierre del día para que
      la corrección no aparezca como ganancia/pérdida.
    · DIVIDEND sale del NAV invertido como efectivo → flujo negativo (cuenta como retorno).
    """
    if txns.empty or prices_df.empty:
        return pd.Series(dtype=float), {}

    txns = _sort_txns(txns)
    positions: dict[str, float] = {}
    nav_dict: dict = {}
    cf: dict = {}
    ptr, n = 0, len(txns)
    cols = set(prices_df.columns)

    for day in prices_df.index:
        flow = 0.0
        touched = False
        while ptr < n and txns.at[ptr, "Date"] <= day:
            t  = str(txns.at[ptr, "Ticker"])
            sh = float(txns.at[ptr, "Shares"])
            px = float(txns.at[ptr, "Price"])
            tp = str(txns.at[ptr, "Type"]).upper()
            if tp == "BUY":
                positions[t] = positions.get(t, 0.0) + sh
                flow += sh * px
                touched = True
            elif tp == "SELL":
                sold = min(sh, positions.get(t, 0.0))
                positions[t] = positions.get(t, 0.0) - sold
                flow -= sold * px
                touched = True
            elif tp == "ADJUSTMENT":
                old = positions.get(t, 0.0)
                mkt = prices_df.at[day, t] if t in cols else float("nan")
                mkt = float(mkt) if pd.notna(mkt) and mkt > 0 else px
                positions[t] = sh
                flow += (sh - old) * mkt
                touched = True
            elif tp == "DIVIDEND":
                flow -= _txn_amount(sh, px)
            ptr += 1

        if flow:
            cf[day] = cf.get(day, 0.0) + flow

        if not positions:
            continue
        nav = 0.0
        for t, s in positions.items():
            if s < 1e-9 or t not in cols:
                continue
            p = prices_df.at[day, t]
            if pd.notna(p) and p > 0:
                nav += s * p
        # Registrar también NAV=0 tras liquidar todo, para no perder el flujo de esa venta
        if nav > 0 or touched or day in cf:
            nav_dict[day] = nav

    return pd.Series(nav_dict, dtype=float), cf


def build_portfolio_equity_from_transactions(
    txns: pd.DataFrame,
    prices_df: pd.DataFrame,
) -> pd.Series:
    """
    Curva de valor REAL del portafolio reconstruida desde el historial de
    transacciones: en cada día se usan los títulos que realmente se tenían.
    """
    nav, _ = _replay_portfolio(txns, prices_df)
    return nav[nav > 0]


def build_twr_series(txns: pd.DataFrame, prices_df: pd.DataFrame) -> pd.Series:
    """
    Time-Weighted Return (TWR) — retorno puro sin efecto de aportaciones.
    Los flujos ocurren al cierre del día (la posición nueva se valora al cierre):

        r(d)   = (NAV(d) − CF(d)) / NAV(d−1) − 1
        TWR(d) = TWR(d−1) × (1 + r(d))

    Serie base 100 que sube/baja solo por movimientos de precio.
    """
    nav_series, daily_cf = _replay_portfolio(txns, prices_df)
    if len(nav_series) < 2:
        return pd.Series(dtype=float)

    twr_values = [100.0]
    dates      = [nav_series.index[0]]
    for i in range(1, len(nav_series)):
        day      = nav_series.index[i]
        prev_nav = nav_series.iloc[i - 1]
        curr_nav = nav_series.iloc[i]
        cf       = daily_cf.get(day, 0.0)
        r = (curr_nav - cf) / prev_nav - 1.0 if prev_nav > 1.0 else 0.0
        r = max(-0.50, min(0.50, r))   # acotar errores de datos
        twr_values.append(twr_values[-1] * (1.0 + r))
        dates.append(day)

    return pd.Series(twr_values, index=dates)


# ─────────────────────────────────────────────────────────────
# ESTADO DE SESIÓN
# ─────────────────────────────────────────────────────────────

def init_state() -> None:
    defaults = {
        "portfolio_name": "",
        "transactions":   [],
        "target_weights": {},
        "benchmark":      "SPY",
        "rf_rate":        0.09,
        # thesis: {ticker: {thesis, target_price, exit_date, catalyst, added_date}}
        "thesis":         {},
        # alerts: [{type, ticker, condition, threshold, active}]
        "alerts":         [],
        # extra benchmarks for multi-benchmark comparison
        "extra_benchmarks": [],
        # custom performance start date (persisted per portfolio)
        "perf_custom_start": None,
        "perf_use_custom":   False,
        "watchlist":         [],
        # splits manuales (respaldo de yfinance): [{Ticker, Date, Factor}]
        "manual_splits":     [],
        # sector/país que tú clasificas a mano: {TICKER: {"sector": ..., "country": ...}}
        "manual_profiles":   {},
        # recordatorios de rebalanceo (None = valores por omisión de pmgr.reminders)
        "reb_reminder":      None,
        # ajustes con que se construyó el portafolio en Construir (None = portafolio normal)
        "build_settings":    None,
        # estimaciones de rendimiento esperado guardadas con su fecha (Construir → Rendimiento esperado)
        "estimate_log":      [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Auto-cargar credenciales persistidas
    if not st.session_state.get("anthropic_api_key"):
        loaded = _load_anthropic_key()
        if loaded:
            st.session_state["anthropic_api_key"] = loaded

    if not st.session_state.get("banxico_token"):
        loaded = _load_banxico_token()
        if loaded:
            st.session_state["banxico_token"] = loaded


TXN_TYPES = ["BUY", "SELL", "ADJUSTMENT", "DIVIDEND", "DEPOSIT", "WITHDRAW"]


TXN_LABELS = {
    "BUY": "Compra", "SELL": "Venta", "ADJUSTMENT": "Ajuste broker",
    "DIVIDEND": "Dividendo", "DEPOSIT": "Depósito", "WITHDRAW": "Retiro",
}


_CASH_TYPES = ("DIVIDEND", "DEPOSIT", "WITHDRAW")


def _txn_amount(shares: float, price: float) -> float:
    """Monto de una transacción de efectivo: se guarda en Price con Shares=0."""
    return price if shares == 0 else shares * price


def _sort_txns(txns: pd.DataFrame) -> pd.DataFrame:
    """Orden cronológico estable: dentro del mismo día respeta el orden de captura."""
    df = txns.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").fillna(pd.Timestamp(_today_mx()))
    df["_ord"] = range(len(df))
    return df.sort_values(["Date", "_ord"], kind="stable").drop(columns="_ord").reset_index(drop=True)


def transactions_df() -> pd.DataFrame:
    """Retorna el log completo de transacciones como DataFrame."""
    txns = st.session_state.get("transactions", [])
    if not txns:
        return pd.DataFrame(columns=["Ticker","Type","Shares","Price","Date","Notes"])
    df = pd.DataFrame(txns)
    for col in ["Ticker","Type","Notes","Date"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["Shares","Price"]:
        if col not in df.columns:
            df[col] = 0.0
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce").fillna(0)
    df["Price"]  = pd.to_numeric(df["Price"],  errors="coerce").fillna(0)
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Type"]   = df["Type"].astype(str).str.upper()
    df["Notes"]  = df["Notes"].fillna("").astype(str)
    return df[df["Ticker"] != ""].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# STOCK SPLITS — se ajustan AL CALCULAR; el log guardado nunca se modifica
# ─────────────────────────────────────────────────────────────
# Factor = títulos nuevos por cada título viejo (yfinance): 8.0 = split 8:1,
# 0.1 = split inverso 1:10. Una transacción ANTERIOR a la fecha del split
# (ex-date) se convierte a unidades post-split: títulos × factor, precio ÷ factor.
# El monto (títulos × precio) no cambia, así que costo promedio, P&L y flujos
# de efectivo quedan idénticos; solo cambian las unidades. Una transacción de
# la fecha del split en adelante ya está en unidades post-split y no se toca.
_SPLIT_TYPES    = ("BUY", "SELL", "ADJUSTMENT")


_SPLIT_DUP_DAYS = 5          # mismo factor a ≤5 días entre yfinance y manual = duplicado


_SPLIT_TTL      = 24 * 3600


class _SplitsUnavailable(Exception):
    """Ningún ticker devolvió datos de splits: no se cachea (pudo ser un bloqueo temporal)."""


def _yf_splits_raw(ticker: str) -> list | None:
    """[(date, factor)] de yfinance; [] si no tiene splits; None si la descarga falló.
    Sin llamadas a streamlit: se ejecuta en hilos."""
    errs = _yf_errors_dict()
    try:
        if errs is not None:
            errs.pop(ticker, None)
        s = yf.Ticker(ticker).splits
        if errs is not None and ticker in errs:
            return None
    except Exception:
        return None
    out = []
    try:
        for idx, val in (s.items() if s is not None else []):
            f = float(val)
            if not np.isfinite(f) or f <= 0 or abs(f - 1.0) < 1e-12:
                continue
            out.append((pd.Timestamp(idx).date(), f))   # fecha local de la bolsa = ex-date
    except Exception:
        return None
    return out


@st.cache_data(ttl=_SPLIT_TTL, show_spinner=False)
def _fetch_splits_batch(tickers: tuple) -> dict:
    """{ticker: [(date, factor)] | None}, en paralelo y cacheado 24 h."""
    from concurrent.futures import ThreadPoolExecutor
    res: dict = {}
    if tickers:
        with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as ex:
            for t, r in zip(tickers, ex.map(_yf_splits_raw, tickers)):
                res[t] = r
        if all(v is None for v in res.values()):
            raise _SplitsUnavailable("yfinance no devolvió splits para ningún ticker")
    return res


def _merge_splits(auto: list, manual: list) -> list:
    """Une los splits de yfinance con los manuales SIN duplicar.
    · misma fecha → gana el manual (es una corrección deliberada; factor 1 lo desactiva)
    · otra fecha ≤5 días pero mismo factor → es el mismo split: se queda el de yfinance
    Devuelve [(date, factor, fuente)] ordenado por fecha, sin los factor = 1."""
    merged = {d: (f, "yfinance") for d, f in auto}
    for d, f in manual:
        if d in merged:
            merged[d] = (f, "manual")
        elif any(src == "yfinance" and abs((k - d).days) <= _SPLIT_DUP_DAYS
                 and abs(v / f - 1.0) < 1e-6 for k, (v, src) in merged.items()):
            continue
        else:
            merged[d] = (f, "manual")
    return sorted((d, f, src) for d, (f, src) in merged.items() if abs(f - 1.0) > 1e-12)


def _manual_splits_by_ticker() -> dict:
    out: dict = {}
    for r in st.session_state.get("manual_splits") or []:
        try:
            t = str(r.get("Ticker", "")).strip().upper()
            d = pd.to_datetime(r.get("Date"), errors="coerce")
            f = float(r.get("Factor"))
            if t and pd.notna(d) and np.isfinite(f) and f > 0:
                out.setdefault(t, []).append((d.date(), f))
        except Exception:
            continue
    return out


def get_splits(tickers) -> dict:
    """{ticker: [(date, factor, fuente)]} combinando yfinance (caché 24 h) y la tabla manual.
    Nunca lanza: si yfinance falla se usa solo lo manual y se anota en _splits_unavailable."""
    import time
    tks = tuple(sorted({str(t).strip().upper() for t in tickers
                        if str(t).strip() and str(t).strip().upper() != CASH_TICKER}))
    manual = _manual_splits_by_ticker()
    auto: dict = {}
    if tks:
        ss = st.session_state
        if time.time() - ss.get("_splits_fail_ts", 0.0) < 300:      # enfriamiento tras un fallo total
            auto = dict(ss.get("_splits_last_good", {}))
        else:
            try:
                auto = _fetch_splits_batch(tks)
                ss["_splits_last_good"] = auto
            except Exception:
                ss["_splits_fail_ts"] = time.time()
                auto = dict(ss.get("_splits_last_good", {}))
        st.session_state["_splits_unavailable"] = [t for t in tks if auto.get(t) is None]
    out = {}
    for t in set(tks) | set(manual):
        lst = _merge_splits(auto.get(t) or [], manual.get(t, []))
        if lst:
            out[t] = lst
    return out


def apply_split_adjustments(txns: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Copia de `txns` en unidades post-split. Idempotente: un DataFrame ya ajustado
    (marca attrs['split_adjusted']) se devuelve tal cual, así nunca se aplica dos veces."""
    if txns.attrs.get("split_adjusted"):
        return txns
    df = txns.copy()
    info: list = []
    if not df.empty and splits:
        dates = pd.to_datetime(df["Date"], errors="coerce").fillna(pd.Timestamp(_today_mx())).dt.normalize()
        factor = pd.Series(1.0, index=df.index)
        for t, lst in splits.items():
            m = (df["Ticker"] == t) & df["Type"].isin(_SPLIT_TYPES)
            if not m.any():
                continue
            for d, f, src in lst:
                hit = m & (dates < pd.Timestamp(d))
                n = int(hit.sum())
                if n:
                    factor[hit] *= f
                    info.append({"Ticker": t, "Date": d, "Factor": f, "Source": src, "Txns": n})
        chg = factor != 1.0
        if chg.any():
            df.loc[chg, "Shares"] = df.loc[chg, "Shares"] * factor[chg]
            df.loc[chg, "Price"]  = df.loc[chg, "Price"] / factor[chg]
    df.attrs["split_adjusted"] = True
    df.attrs["split_info"] = sorted(info, key=lambda r: r["Date"], reverse=True)
    return df


# ─────────────────────────────────────────────────────────────
# MONEDA — las transacciones de tickers .MX se capturan en PESOS y se convierten AL CALCULAR
# ─────────────────────────────────────────────────────────────
# Igual que los splits: el log guardado nunca se modifica. El precio de cada compra, venta, ajuste y
# dividendo de un ticker .MX se divide entre el USD/MXN de SU FECHA, de modo que costo promedio, P&L,
# TWR, XIRR y efectivo quedan en dólares (con el efecto del tipo de cambio incluido). Depósitos y retiros
# (ticker CASH) son siempre en dólares.
_FX_TYPES = ("BUY", "SELL", "ADJUSTMENT", "DIVIDEND")


def apply_fx_conversion(txns: pd.DataFrame) -> pd.DataFrame:
    """Copia de `txns` con el Price de los tickers .MX en dólares. Idempotente (marca attrs['fx_adjusted']).
    Sin tipo de cambio disponible, esas filas se EXCLUYEN (y se anotan en FX_MISSING): nunca se tratan
    pesos como dólares."""
    if txns.attrs.get("fx_adjusted"):
        return txns
    df = txns.copy()
    info = {"rows": 0, "missing": []}
    if not df.empty:
        m = df["Ticker"].map(is_mxn_ticker) & df["Type"].isin(_FX_TYPES)
        if m.any():
            dates = pd.to_datetime(df.loc[m, "Date"], errors="coerce").fillna(pd.Timestamp(_today_mx())).dt.normalize()
            fx = fx_for_index(pd.DatetimeIndex(dates))
            if fx is None:
                bad = sorted(set(df.loc[m, "Ticker"]))
                FX_MISSING.update(bad)
                info["missing"] = bad
                df = df.loc[~m].reset_index(drop=True)
            else:
                FX_MISSING.difference_update(set(df.loc[m, "Ticker"]))
                df.loc[m, "Price"] = df.loc[m, "Price"].values / fx.values
                info["rows"] = int(m.sum())
    df.attrs["fx_adjusted"] = True
    df.attrs["fx_info"] = info
    return df


def adjusted_transactions_df(native: bool = False) -> pd.DataFrame:
    """Log de transacciones en unidades post-split y EN DÓLARES. Úsalo para TODO cálculo (posiciones,
    costo promedio, P&L, TWR…); `transactions_df()` queda para mostrar/editar el log tal cual se guardó.
    `native=True`: sin convertir a dólares (los .MX quedan en pesos, como se capturaron): solo para mostrar
    el costo en la moneda de cotización."""
    raw = transactions_df()
    if raw.empty:
        return raw
    tks = raw.loc[raw["Type"].isin(_SPLIT_TYPES), "Ticker"].unique().tolist()
    adj = apply_split_adjustments(raw, get_splits(tks))
    return adj if native else apply_fx_conversion(adj)


def _split_label(f: float) -> str:
    return f"{f:g}:1" if f >= 1 else f"1:{1.0 / f:g} (inverso)"


def compute_positions(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega el log de transacciones a posiciones actuales.
    Método: Costo Promedio Ponderado.
    Retorna DataFrame con columnas: Ticker, Shares, AvgCost
    """
    if txns.empty:
        return pd.DataFrame(columns=["Ticker","Shares","AvgCost"])

    positions: dict[str, dict] = {}
    for _, row in _sort_txns(txns).iterrows():
        t      = str(row["Ticker"])
        shares = float(row["Shares"])
        price  = float(row["Price"])
        ttype  = str(row["Type"]).upper()
        if ttype not in ("BUY", "SELL", "ADJUSTMENT"):
            continue

        if t not in positions:
            positions[t] = {"shares": 0.0, "avg_cost": 0.0}

        if ttype == "BUY":
            old_sh   = positions[t]["shares"]
            old_cost = positions[t]["avg_cost"]
            new_sh   = old_sh + shares
            if new_sh > 0:
                positions[t]["avg_cost"] = (old_cost * old_sh + price * shares) / new_sh
            positions[t]["shares"] = new_sh

        elif ttype == "SELL":
            positions[t]["shares"] = max(0.0, positions[t]["shares"] - shares)
            # El costo promedio NO cambia en ventas (método promedio ponderado)

        elif ttype == "ADJUSTMENT":
            # Sincronización con broker: Shares = títulos reales, Price = costo promedio real
            positions[t]["shares"]   = shares
            positions[t]["avg_cost"] = price

    rows = [
        {"Ticker": t, "Shares": round(p["shares"], 8), "AvgCost": p["avg_cost"]}
        for t, p in positions.items()
        if p["shares"] > 1e-8
    ]
    if not rows:
        return pd.DataFrame(columns=["Ticker","Shares","AvgCost"])
    return pd.DataFrame(rows)


def compute_realized_pnl(txns: pd.DataFrame) -> dict:
    """
    P&L realizado (costo promedio ponderado) + dividendos cobrados.
    En cada SELL: P&L = (precio_venta - avg_cost_en_ese_momento) × acciones_vendidas
    """
    if txns.empty:
        return {"by_ticker": {}, "total_realized": 0.0, "total_dividends": 0.0}

    state: dict[str, dict] = {}

    for _, row in _sort_txns(txns).iterrows():
        t      = str(row["Ticker"])
        shares = float(row["Shares"])
        price  = float(row["Price"])
        ttype  = str(row["Type"]).upper()
        if ttype in ("DEPOSIT", "WITHDRAW"):
            continue

        if t not in state:
            state[t] = {"shares": 0.0, "avg_cost": 0.0, "realized_pnl": 0.0,
                        "shares_sold": 0.0, "proceeds": 0.0, "cost_sold": 0.0,
                        "dividends": 0.0}
        s = state[t]

        if ttype == "BUY":
            new_sh = s["shares"] + shares
            if new_sh > 0:
                s["avg_cost"] = (s["avg_cost"] * s["shares"] + price * shares) / new_sh
            s["shares"] = new_sh
        elif ttype == "SELL":
            sold = min(shares, s["shares"])   # no vender más de lo que hay
            if sold > 0 and s["avg_cost"] > 0:
                s["realized_pnl"] += (price - s["avg_cost"]) * sold
                s["proceeds"]     += price * sold
                s["cost_sold"]    += s["avg_cost"] * sold
                s["shares_sold"]  += sold
            s["shares"] = max(0.0, s["shares"] - sold)
        elif ttype == "ADJUSTMENT":
            s["shares"]   = shares
            s["avg_cost"] = price
        elif ttype == "DIVIDEND":
            s["dividends"] += _txn_amount(shares, price)

    by_ticker = {}
    total_realized = total_div = 0.0
    for t, s in state.items():
        by_ticker[t] = {
            "realized_pnl":  round(s["realized_pnl"], 4),
            "shares_sold":   round(s["shares_sold"],  8),
            "proceeds":      round(s["proceeds"],     4),
            "cost_sold":     round(s["cost_sold"],    4),
            "shares_open":   round(s["shares"],       8),
            "avg_cost_open": round(s["avg_cost"],     4),
            "dividends":     round(s["dividends"],    4),
            "is_closed":     s["shares"] < 1e-8,
        }
        total_realized += s["realized_pnl"]
        total_div      += s["dividends"]

    return {"by_ticker": by_ticker, "total_realized": round(total_realized, 4),
            "total_dividends": round(total_div, 4)}


def compute_cash_balance(txns: pd.DataFrame) -> float | None:
    """
    Efectivo disponible en el broker. Solo tiene sentido si el usuario registra
    depósitos; si no hay ningún DEPOSIT devuelve None.
    """
    if txns.empty or not (txns["Type"] == "DEPOSIT").any():
        return None
    cash = 0.0
    for _, r in txns.iterrows():
        tp, amt = r["Type"], float(r["Shares"]) * float(r["Price"])
        if tp == "DEPOSIT":    cash += _txn_amount(float(r["Shares"]), float(r["Price"]))
        elif tp == "WITHDRAW": cash -= _txn_amount(float(r["Shares"]), float(r["Price"]))
        elif tp == "DIVIDEND": cash += _txn_amount(float(r["Shares"]), float(r["Price"]))
        elif tp == "BUY":      cash -= amt
        elif tp == "SELL":     cash += amt
    return cash


def _fx_rate_at(fx: "pd.Series | None", d) -> float:
    """Tipo de cambio (USD→MXN) vigente en la fecha `d`: el último dato hasta ese día
    (o el primero disponible si la fecha es anterior al historial). Sin serie → 1.0."""
    if fx is None or len(fx) == 0:
        return 1.0
    s = fx.dropna()
    if s.empty:
        return 1.0
    v = s.asof(pd.Timestamp(d))
    return float(s.iloc[0] if pd.isna(v) else v)


def compute_money_summary(txns: pd.DataFrame, current_nav: float,
                          fx: "pd.Series | None" = None, fx_now: float | None = None) -> dict:
    """Aportado, retirado, dividendos y ganancia total del portafolio.
    En USD; con `fx` (serie USD/MXN por fecha) todo se mide en PESOS: cada compra, venta y
    dividendo se convierte al tipo de cambio de SU fecha y el valor actual al de hoy, así la
    ganancia en pesos incluye lo que ganaste o perdiste por el tipo de cambio (antes se
    multiplicaba todo por el tipo de cambio de hoy, que no es lo que realmente aportaste)."""
    buys = sells = divs = 0.0
    held: dict[str, float] = {}
    for _, r in (_sort_txns(txns).iterrows() if not txns.empty else []):
        t, sh, px, tp = r["Ticker"], float(r["Shares"]), float(r["Price"]), r["Type"]
        k = _fx_rate_at(fx, r["Date"])
        if tp == "BUY":
            buys += sh * px * k; held[t] = held.get(t, 0) + sh
        elif tp == "SELL":
            sold = min(sh, held.get(t, 0.0))            # igual que el P&L realizado: no vendes más de lo que hay
            sells += sold * px * k; held[t] = held.get(t, 0.0) - sold
        elif tp == "DIVIDEND":
            divs += _txn_amount(sh, px) * k
        elif tp == "ADJUSTMENT":
            delta = (sh - held.get(t, 0)) * px * k      # corrección valorada al costo informado
            if delta >= 0: buys += delta
            else:          sells -= delta
            held[t] = sh
    nav = current_nav * ((fx_now if fx_now else _fx_rate_at(fx, _today_mx())) if fx is not None else 1.0)
    return {"buys": buys, "sells": sells, "dividends": divs,
            "net_contrib": buys - sells,
            "gain": nav + sells + divs - buys,
            "nav": nav,
            "xirr": compute_xirr(txns, current_nav, fx=fx, fx_now=fx_now)}


def compute_xirr(txns: pd.DataFrame, current_nav: float,
                 as_of: date | None = None,
                 fx: "pd.Series | None" = None, fx_now: float | None = None) -> float | None:
    """
    Rendimiento ponderado por dinero (XIRR anual): toma en cuenta CUÁNDO y
    CUÁNTO aportaste. Compras = salida de dinero, ventas/dividendos = entrada,
    valor actual del portafolio = entrada final. Con `fx`, en pesos (flujos al tipo de cambio de su fecha).
    """
    if txns.empty or current_nav <= 0:
        return None
    from scipy.optimize import brentq
    as_of = as_of or _today_mx()
    flows: list[tuple[date, float]] = []
    held: dict[str, float] = {}
    for _, r in _sort_txns(txns).iterrows():
        d, t, sh, px, tp = r["Date"].date(), r["Ticker"], float(r["Shares"]), float(r["Price"]), r["Type"]
        k = _fx_rate_at(fx, d)
        if tp == "BUY":
            flows.append((d, -sh * px * k)); held[t] = held.get(t, 0) + sh
        elif tp == "SELL":
            sold = min(sh, held.get(t, 0.0))
            flows.append((d, sold * px * k)); held[t] = held.get(t, 0.0) - sold
        elif tp == "DIVIDEND":
            flows.append((d, _txn_amount(sh, px) * k))
        elif tp == "ADJUSTMENT":
            # Corrección: los títulos agregados/quitados se valoran al costo informado
            flows.append((d, -(sh - held.get(t, 0)) * px * k)); held[t] = sh
    nav = current_nav * ((fx_now if fx_now else _fx_rate_at(fx, as_of)) if fx is not None else 1.0)
    flows.append((as_of, nav))
    if not any(f < 0 for _, f in flows):
        return None
    d0 = min(d for d, _ in flows)
    yrs = [(d - d0).days / 365.25 for d, _ in flows]
    if max(yrs) < 1 / 365.25:
        return None

    def npv(rate):
        return sum(f / (1 + rate) ** y for (_, f), y in zip(flows, yrs))
    try:
        return float(brentq(npv, -0.99, 100.0, maxiter=200))
    except Exception:
        return None


def _push_undo(what: str) -> None:
    """Guarda una copia del log antes de un cambio masivo para poder deshacerlo."""
    st.session_state["_txns_undo"] = {
        "what": what,
        "txns": [dict(t) for t in st.session_state.get("transactions", [])],
    }


def holdings_df() -> pd.DataFrame:
    """
    Posiciones actuales derivadas del log de transacciones.
    Memoizado en session_state usando un hash de las transacciones.
    Evita recalcular en cada re-render de Streamlit.
    """
    txns = st.session_state.get("transactions", [])
    adj  = adjusted_transactions_df()
    # La clave cubre TODAS las transacciones y los splits aplicados: editar una
    # intermedia, o detectar/agregar un split, también recalcula
    cache_key = "_hdf_cache_" + _txns_fingerprint(
        [txns, [(r["Ticker"], str(r["Date"]), r["Factor"], r["Txns"])
                for r in adj.attrs.get("split_info", [])],
        adj.attrs.get("fx_info", {}).get("missing", [])])      # sin USD/MXN, los .MX no entran: no cachear eso como bueno

    if cache_key not in st.session_state:
        # Invalidate any old cache entry
        for k in list(st.session_state.keys()):
            if k.startswith("_hdf_cache_"):
                del st.session_state[k]
        st.session_state[cache_key] = compute_positions(adj)

    return st.session_state[cache_key]


def all_tickers() -> list[str]:
    hdf = holdings_df()
    tw  = st.session_state.get("target_weights", {})
    tickers = list(set(
        hdf["Ticker"].astype(str).tolist() +
        list(tw.keys()) +
        [st.session_state.get("benchmark", "SPY")]
    ))
    return [t for t in tickers if t.strip()]


def portfolio_totals(hdf: pd.DataFrame, prices: dict, txns_adj: pd.DataFrame) -> dict:
    """Valor, cambio del día y P&L total del portafolio con LA MISMA fórmula del Dashboard
    (P&L total = no realizado + realizado + dividendos, medido sobre todo lo invertido)."""
    nav = cost = day = 0.0
    for _, r in hdf.iterrows():
        sh, avg = float(r["Shares"]), float(r["AvgCost"])
        p = prices.get(r["Ticker"], {})
        price, prev = float(p.get("price", 0) or 0), float(p.get("prev_close", 0) or 0)
        nav += sh * price
        cost += sh * avg
        if price > 0 and prev > 0:
            day += (price - prev) * sh
    pn = compute_realized_pnl(txns_adj)
    total_pnl = (nav - cost) + pn["total_realized"] + pn["total_dividends"]
    cost_all = cost + sum(v.get("cost_sold", 0.0) for v in pn["by_ticker"].values())
    return {"nav": nav, "cost_open": cost, "day_usd": day,
            "day_pct": day / (nav - day) if (nav - day) > 0 else 0.0,
            "total_pnl": total_pnl, "total_ret": total_pnl / cost_all if cost_all > 0 else 0.0}


def recent_purchases(txns: pd.DataFrame, held: list, days: int,
                     today: date | None = None) -> dict:
    """
    Posiciones que sigues teniendo y que COMPRASTE hace menos de `days` días.
    Sirve para la "permanencia mínima": el optimizador no las vende (así no compra un mes lo
    que vende el siguiente). Cuenta solo compras (BUY); un ajuste de broker no es una decisión.
    Devuelve {ticker: {"date": última compra, "days_ago": int, "until": fecha en que queda libre}}.
    """
    if days <= 0 or txns is None or txns.empty:
        return {}
    today = today or _today_mx()
    held_set = {str(t) for t in held}
    b = txns[(txns["Type"] == "BUY") & (txns["Ticker"].isin(held_set))].copy()
    if b.empty:
        return {}
    b["Date"] = pd.to_datetime(b["Date"], errors="coerce")
    out = {}
    for t, g in b.dropna(subset=["Date"]).groupby("Ticker"):
        last = g["Date"].max().date()
        ago = (today - last).days
        if 0 <= ago < days:
            out[str(t)] = {"date": last, "days_ago": ago, "until": last + timedelta(days=days)}
    return out
