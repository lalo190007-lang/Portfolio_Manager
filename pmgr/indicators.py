"""Fórmulas estándar de indicadores y riesgo, en un solo lugar (sin Streamlit).

Antes cada página calculaba su propia versión (RSI con promedio simple, drawdown sin contar el
capital inicial, retornos a N días con un día de menos…) y las cifras no coincidían entre páginas."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI de Wilder (el que muestran TradingView, Yahoo y StockCharts): la primera media es el
    promedio simple de los primeros `n` cambios y luego se suaviza ag = (ag·(n−1) + ganancia)/n.
    Sin pérdidas en la ventana el RSI es 100 (antes salía vacío); sin movimiento, 50."""
    c = pd.Series(close, dtype=float)
    out = pd.Series(np.nan, index=c.index)
    vals = c.values
    ok = ~np.isnan(vals)
    if ok.sum() < n + 1:
        return out
    idx = np.flatnonzero(ok)
    v = vals[idx]
    d = np.diff(v)
    gain, loss = np.clip(d, 0, None), np.clip(-d, 0, None)
    ag = gain[:n].mean()
    al = loss[:n].mean()
    res = np.full(len(v), np.nan)

    def _rsi(a, b):
        if b == 0:
            return 100.0 if a > 0 else 50.0
        return 100.0 - 100.0 / (1.0 + a / b)

    res[n] = _rsi(ag, al)
    for i in range(n, len(d)):
        ag = (ag * (n - 1) + gain[i]) / n
        al = (al * (n - 1) + loss[i]) / n
        res[i + 1] = _rsi(ag, al)
    out.iloc[idx] = res
    return out


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Caída desde el máximo previo, contando el capital inicial (1.0) como primer máximo: si el
    portafolio cae desde el primer día, esa caída cuenta (antes no se veía)."""
    cum = (1.0 + pd.Series(returns, dtype=float)).cumprod()
    peak = np.maximum(cum.cummax(), 1.0)
    return cum / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    dd = drawdown_series(returns)
    return float(dd.min()) if len(dd) else 0.0


def downside_deviation(returns: pd.Series, mar_daily: float = 0.0) -> float:
    """Desviación a la baja anual (definición de Sortino): raíz del promedio de min(r − MAR, 0)² sobre
    TODAS las observaciones, no la desviación estándar de solo los días malos."""
    r = pd.Series(returns, dtype=float).dropna()
    if r.empty:
        return 0.0
    shortfall = np.minimum(r.values - mar_daily, 0.0)
    return float(np.sqrt(np.mean(shortfall ** 2)) * np.sqrt(252))


def ret_n(prices: pd.Series, n: int) -> float | None:
    """Rendimiento a `n` sesiones: último cierre contra el de hace n sesiones (n+1 datos)."""
    p = pd.Series(prices, dtype=float).dropna()
    return float(p.iloc[-1] / p.iloc[-(n + 1)] - 1.0) if len(p) >= n + 1 and p.iloc[-(n + 1)] > 0 else None


def weighted_portfolio_returns(returns_df: pd.DataFrame, weights: dict) -> pd.Series:
    """Rendimiento diario de un portafolio con pesos constantes. Un activo sin dato ese día (aún no
    cotizaba) NO cuenta: su peso se reparte entre los demás. Antes se tomaba como 0 %, lo que
    diluía el rendimiento y la volatilidad con activos recientes."""
    cols = [t for t, w in weights.items() if w > 0 and t in returns_df.columns]
    if not cols:
        return pd.Series(dtype=float)
    R = returns_df[cols]
    W = pd.DataFrame(np.tile([weights[t] for t in cols], (len(R), 1)), index=R.index, columns=cols).where(R.notna(), 0.0)
    tot = W.sum(axis=1).replace(0, np.nan)
    return ((R.fillna(0.0) * W).sum(axis=1) / tot).dropna()
