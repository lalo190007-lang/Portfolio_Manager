"""Métricas de desempeño relativo y rendimiento por posición."""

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

from pmgr.config import (
    CASH_TICKER,
    TRADING_DAYS,
)
from pmgr.engine import (
    _sort_txns,
    _txn_amount,
)


def compute_relative_metrics(port_r: pd.Series, bench_r: pd.Series, rf_annual: float = 0.0) -> dict:
    """Riesgo y rendimiento del portafolio RELATIVO al benchmark (retornos diarios)."""
    both = pd.concat([port_r.rename("p"), bench_r.rename("b")], axis=1, join="inner").dropna()
    if len(both) < 20:
        return {}
    p, b = both["p"], both["b"]
    rf_d = rf_annual / TRADING_DAYS
    var_b = float(b.var())
    beta = float(p.cov(b) / var_b) if var_b > 0 else float("nan")
    corr = float(p.corr(b))
    active = p - b
    te = float(active.std() * np.sqrt(TRADING_DAYS))
    up, down = b > 0, b < 0

    def _capture(mask) -> float:
        if mask.sum() < 5 or abs(b[mask].mean()) < 1e-12:
            return float("nan")
        return float(p[mask].mean() / b[mask].mean())

    return {
        "Beta":             beta,
        # Alfa de Jensen: lo que rindió por encima de lo que explica su beta
        "Alpha anual":      float(((p - rf_d).mean() - beta * (b - rf_d).mean()) * TRADING_DAYS),
        "Correlación":      corr,
        "R²":               corr ** 2,
        "Tracking error":   te,
        "Information ratio": float(active.mean() * TRADING_DAYS / te) if te > 0 else float("nan"),
        "Captura alcista":  _capture(up),
        "Captura bajista":  _capture(down),
        "N":                len(both),
    }


def _extreme_stats(r: pd.Series) -> dict:
    """Mejor/peor día y mes, y % de meses positivos."""
    if r.empty:
        return {}
    monthly = (1 + r).resample("ME").prod() - 1
    return {
        "Mejor día": float(r.max()), "Peor día": float(r.min()),
        "Mejor mes": float(monthly.max()) if len(monthly) else float("nan"),
        "Peor mes":  float(monthly.min()) if len(monthly) else float("nan"),
        "Meses positivos": float((monthly > 0).mean()) if len(monthly) else float("nan"),
    }


def _period_returns(level: pd.Series, as_of: pd.Timestamp | None = None) -> dict:
    """Rendimiento de una serie de nivel (base 100) en ventanas estándar."""
    s = level.dropna()
    if len(s) < 2:
        return {}
    end = s.index[-1]
    last = float(s.iloc[-1])
    windows = {
        "1 semana":  end - pd.Timedelta(days=7),
        "1 mes":     end - pd.DateOffset(months=1),
        "3 meses":   end - pd.DateOffset(months=3),
        "6 meses":   end - pd.DateOffset(months=6),
        "Año en curso": pd.Timestamp(year=end.year, month=1, day=1) - pd.Timedelta(days=1),
        "1 año":     end - pd.DateOffset(years=1),
    }
    out = {}
    for name, cut in windows.items():
        if cut < s.index[0]:
            continue                      # la serie no cubre esa ventana completa
        base = float(s[:cut].iloc[-1])
        if base > 0:
            out[name] = last / base - 1
    out["Desde el inicio"] = last / float(s.iloc[0]) - 1
    return out


def compute_position_returns(txns: pd.DataFrame, prices_df: pd.DataFrame,
                             bench: str | None = None) -> tuple[dict, pd.DataFrame]:
    """
    Rendimiento de CADA acción mientras estuvo en cartera (abiertas y cerradas).

    Rendimiento ponderado por tiempo de la posición: mientras la tienes, cada día
    rinde lo que su precio (cierre / cierre anterior); el día que entras cuenta
    desde tu precio de compra y el día que sales, hasta tu precio de venta.
    Comprar más o vender una parte a medio camino no altera el porcentaje, y si
    vendiste todo y recompraste después, los tramos se encadenan.

    Devuelve ({ticker: serie de nivel base 100 en los días con posición}, tabla resumen).
    """
    if txns.empty or prices_df.empty:
        return {}, pd.DataFrame()
    tx = _sort_txns(txns)
    days = prices_df.index
    bench_r = prices_df[bench].pct_change() if bench and bench in prices_df.columns else None
    curves: dict[str, pd.Series] = {}
    rows = []

    for t, g in tx.groupby("Ticker", sort=False):
        if t == CASH_TICKER or t not in prices_df.columns:
            continue
        g = g.reset_index(drop=True)
        px = prices_df[t]
        ptr, n = 0, len(g)
        shares = v_prev = p_prev = 0.0
        bought = sold = divs = 0.0          # contabilidad (a tus precios / costo)
        level, bench_level = 100.0, 100.0
        lv: dict = {}
        first = last = None

        for day in days:
            p = px.at[day]
            priced = pd.notna(p) and p > 0
            buys_v = sells_v = div_v = 0.0   # flujos del día para el rendimiento
            s0 = shares                      # títulos al empezar el día
            while ptr < n and g.at[ptr, "Date"] <= day:
                sh, pr = float(g.at[ptr, "Shares"]), float(g.at[ptr, "Price"])
                tp = str(g.at[ptr, "Type"]).upper()
                if tp == "BUY":
                    shares += sh; buys_v += sh * pr; bought += sh * pr
                elif tp == "SELL":
                    s_ = min(sh, shares)
                    shares -= s_; sells_v += s_ * pr; sold += s_ * pr
                elif tp == "DIVIDEND":
                    a = _txn_amount(sh, pr); div_v += a; divs += a
                elif tp == "ADJUSTMENT":
                    # Corrección de broker: neutra para el % (se valora al cierre);
                    # en la contabilidad entra al costo que informaste
                    delta = sh - shares
                    mk = float(p) if priced else pr
                    if delta >= 0:
                        buys_v += delta * mk; bought += delta * pr
                    else:
                        sells_v += -delta * mk; sold += -delta * pr
                    shares = sh
                ptr += 1
            if not priced:
                continue
            v = shares * float(p)
            r = None
            if s0 > 1e-9 and shares > 1e-9 and p_prev > 0:
                # Ya la tenía y la sigo teniendo: rinde lo que el precio (+ dividendo)
                r = float(p) / p_prev - 1.0 + div_v / (s0 * p_prev)
            elif v_prev + buys_v > 1e-9:
                # Día de entrada (desde mi precio de compra) o de salida total
                # (hasta mi precio de venta)
                r = (v + sells_v + div_v) / (v_prev + buys_v) - 1.0
            if r is not None:
                level *= 1.0 + max(r, -0.999)
                lv[day] = level
                first = first or day
                last = day
                if bench_r is not None and v_prev > 1e-9 and pd.notna(bench_r.at[day]):
                    bench_level *= 1.0 + float(bench_r.at[day])
            v_prev, p_prev = v, float(p)

        if not lv:
            continue
        curves[t] = pd.Series(lv)
        is_open = shares > 1e-8
        gain = v_prev + sold + divs - bought
        rows.append({
            "Ticker": t,
            "Estado": "Abierta" if is_open else "Cerrada",
            "Desde": first.date(),
            "Hasta": None if is_open else last.date(),
            "Días": len(lv),
            "Invertido": bought,
            "Valor actual": v_prev,
            "Ganancia": gain,
            "Rendimiento": (level / 100.0 - 1.0) * 100,
            "Sobre invertido": gain / bought * 100 if bought > 0 else float("nan"),
            "Benchmark": (bench_level / 100.0 - 1.0) * 100 if bench_r is not None else float("nan"),
        })

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["Diferencia"] = summary["Rendimiento"] - summary["Benchmark"]
        summary = summary.sort_values("Rendimiento", ascending=False).reset_index(drop=True)
    return curves, summary
