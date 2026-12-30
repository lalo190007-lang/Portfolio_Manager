"""Análisis de un portafolio construido en «Construir»: ajustes avanzados, métricas contra un benchmark,
aporte al riesgo, Monte Carlo, estrés histórico y prueba fuera de muestra.

Reglas de este módulo:
· NO duplica fórmulas: el rendimiento/riesgo vienen de `engine.compute_performance_metrics`, las métricas contra el
  benchmark de `perfcalc.compute_relative_metrics`, y el riesgo/concentración/escenarios de `insights`.
· Es lógica pura (sin Streamlit): se puede probar desde un script.
· Lo histórico NO es un pronóstico. El Monte Carlo usa una tasa SUPUESTA (con tres escenarios) y la volatilidad y
  las caídas observadas; la prueba fuera de muestra mide qué pasó DESPUÉS de elegir, sin ver esos datos."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pmgr.config import TRADING_DAYS
from pmgr.engine import compute_performance_metrics
from pmgr.indicators import drawdown_series, weighted_portfolio_returns
from pmgr.insights import (
    SCENARIOS,
    concentration_stats,
    exposure_by,
    historical_stress,
    portfolio_risk,
)
from pmgr.perfcalc import compute_relative_metrics

# ─────────────────────────────────────────────────────────────
# BENCHMARKS
# ─────────────────────────────────────────────────────────────

# Se comparan en pesos (igual que el portafolio): EE. UU. se convierte con el USD/MXN de cada día.
BENCHMARKS = {
    "SPY": "S&P 500 (SPY)", "QQQ": "Nasdaq 100 (QQQ)", "VT": "Mundo (VT)", "NAFTRAC.MX": "IPC de la BMV (NAFTRAC)",
    "AGG": "Bonos de EE. UU. (AGG)", "IEMG": "Emergentes (IEMG)",
}
DEFAULT_BENCH = "SPY"
STRESS_BENCH = "SPY"       # los escenarios históricos se definen con el S&P 500

# Ajustes avanzados: valor "apagado" de cada uno
EXTRA_DEFAULTS = {"min_w": 0.0, "max_sector": 1.0, "max_vol": 0.0, "max_beta": 0.0, "min_dy": 0.0, "fixed": {}}


def default_extra() -> dict:
    return {**EXTRA_DEFAULTS, "fixed": {}}


def extra_active(ex: dict | None) -> bool:
    ex = ex or {}
    return bool(ex.get("min_w", 0) > 0 or ex.get("max_sector", 1) < 1 or ex.get("max_vol", 0) > 0
                or ex.get("max_beta", 0) > 0 or ex.get("min_dy", 0) > 0 or ex.get("fixed"))


def asset_betas(rets: pd.DataFrame, bench_r: pd.Series | None) -> dict:
    """Beta de cada activo contra el benchmark (cov/var sobre los días en común)."""
    if bench_r is None or len(bench_r) < 30:
        return {}
    b = bench_r.dropna()
    out = {}
    for t in rets.columns:
        j = pd.concat([rets[t].rename("a"), b.rename("b")], axis=1, join="inner").dropna()
        if len(j) >= 30 and j["b"].var() > 0:
            out[t] = float(j["a"].cov(j["b"]) / j["b"].var())
    return out


def sector_groups(tickers, sector_of: dict) -> dict:
    """{ticker: sector} para el tope por sector. Los fondos/ETF y lo que no tiene sector quedan fuera del tope
    (un ETF ya es diversificado y no hay desglose interno)."""
    return {t: sector_of[t] for t in tickers if sector_of.get(t) and not str(sector_of[t]).startswith("Fondos/ETF")}


def build_extra_limits(ex: dict | None, tickers: list[str], rets: pd.DataFrame, bench_r: pd.Series | None,
                       sector_of: dict, dy_of: dict) -> tuple[dict | None, list[str]]:
    """Ajustes del usuario → `extra_limits` del optimizador (+ avisos). None si no hay ningún ajuste activo.
    Lleva dentro `_info` (betas, dividendos, sectores) para poder comprobar después si se cumplieron."""
    notes: list[str] = []
    if not extra_active(ex):
        return None, notes
    ex = {**EXTRA_DEFAULTS, **(ex or {})}
    out: dict = {}
    if ex["min_w"] > 0:
        out["min_w"] = float(ex["min_w"])
    fixed = {t: float(w) for t, w in (ex.get("fixed") or {}).items() if t in tickers and w > 0}
    for t in (ex.get("fixed") or {}):
        if t not in tickers:
            notes.append(f"El activo fijo **{t}** no tiene datos suficientes: no se pudo fijar su peso.")
    if fixed:
        out["fixed"] = fixed
    betas = asset_betas(rets[tickers], bench_r)
    if ex["max_sector"] < 1:
        grp = sector_groups(tickers, sector_of)
        secs = sorted(set(grp.values()))
        if secs:
            out["groups"] = [{"groups": grp, "limits": {s: (0.0, float(ex["max_sector"])) for s in secs}}]
    lin = []
    if ex["max_beta"] > 0:
        if len(betas) == len(tickers):
            lin.append({"coef": betas, "max": float(ex["max_beta"])})
        else:
            notes.append("No hay historial suficiente del benchmark para limitar la beta; ese ajuste no se aplicó.")
    if ex["min_dy"] > 0:
        lin.append({"coef": {t: float(dy_of.get(t) or 0.0) for t in tickers}, "min": float(ex["min_dy"])})
        missing = [t for t in tickers if t not in dy_of]
        if missing:
            notes.append("Sin dato de dividendo (se tomó 0 %): " + ", ".join(missing[:8]) + ("…" if len(missing) > 8 else "") + ".")
    if lin:
        out["linear"] = lin
    if ex["max_vol"] > 0:
        out["max_vol"] = float(ex["max_vol"])
    out["_info"] = {"betas": betas, "dy": {t: float(dy_of.get(t) or 0.0) for t in tickers},
                    "sector_of": {t: sector_of.get(t) for t in tickers}, "spec": ex}
    return out, notes


def extra_violations(w: dict, extra: dict | None, cov: np.ndarray | None, tickers: list[str]) -> list[str]:
    """Qué ajustes NO se cumplieron (el optimizador no puede con límites incompatibles y devuelve lo más cercano)."""
    if not extra:
        return []
    bad: list[str] = []
    tol = 1e-3
    info = extra.get("_info", {})
    spec = info.get("spec", {})
    ws = {t: float(w.get(t, 0.0)) for t in tickers}
    if spec.get("min_w", 0) > 0:
        low = [t for t, v in ws.items() if 1e-6 < v < spec["min_w"] - tol]
        if low:
            bad.append(f"peso mínimo de {spec['min_w']:.1%} no se cumple en: {', '.join(low)}")
    for t, fw in (extra.get("fixed") or {}).items():
        if abs(ws.get(t, 0.0) - fw) > tol:
            bad.append(f"{t} debía quedar fijo en {fw:.1%} y quedó en {ws.get(t, 0.0):.1%}")
    if spec.get("max_sector", 1) < 1:
        grp = sector_groups(tickers, info.get("sector_of", {}))
        acc: dict = {}
        for t, s in grp.items():
            acc[s] = acc.get(s, 0.0) + ws.get(t, 0.0)
        for s, v in acc.items():
            if v > spec["max_sector"] + tol:
                bad.append(f"sector {s} pesa {v:.1%} (máximo {spec['max_sector']:.1%})")
    if spec.get("max_beta", 0) > 0 and info.get("betas"):
        b = sum(ws[t] * info["betas"].get(t, 0.0) for t in tickers)
        if b > spec["max_beta"] + tol:
            bad.append(f"beta {b:.2f} (máximo {spec['max_beta']:.2f})")
    if spec.get("min_dy", 0) > 0:
        d = sum(ws[t] * info["dy"].get(t, 0.0) for t in tickers)
        if d < spec["min_dy"] - tol / 10:
            bad.append(f"dividendo {d:.2%} (mínimo {spec['min_dy']:.2%})")
    if spec.get("max_vol", 0) > 0 and cov is not None:
        a = np.array([ws[t] for t in tickers])
        v = float(np.sqrt(a @ cov @ a))
        if v > spec["max_vol"] + tol:
            bad.append(f"volatilidad {v:.1%} (máximo {spec['max_vol']:.1%})")
    return bad


def extra_to_settings(ex: dict | None) -> dict:
    """Ajustes en formato JSON para guardarlos con el portafolio."""
    ex = {**EXTRA_DEFAULTS, **(ex or {})}
    return {"min_w": float(ex["min_w"]), "max_sector": float(ex["max_sector"]), "max_vol": float(ex["max_vol"]),
            "max_beta": float(ex["max_beta"]), "min_dy": float(ex["min_dy"]),
            "fixed": {t: float(w) for t, w in (ex.get("fixed") or {}).items()}}


# ─────────────────────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────────────────────

def portfolio_series(rets: pd.DataFrame, w: dict) -> pd.Series:
    return weighted_portfolio_returns(rets, w)


def dividend_yield(w: dict, dy_of: dict) -> float:
    """Rendimiento por dividendo del portafolio (12 m): suma ponderada del dividendo de cada activo."""
    return float(sum(v * float(dy_of.get(t) or 0.0) for t, v in w.items() if v > 0))


def risk_contribution(w: dict, rets: pd.DataFrame) -> pd.DataFrame:
    """Aporte de cada activo al riesgo (volatilidad) del portafolio: w_i·(Σw)_i / σ². Suma 100 %.
    Compara con el peso: un activo que aporta mucho más riesgo que peso es el que más mueve al portafolio."""
    cols = [t for t, v in w.items() if v > 0 and t in rets.columns]
    R = rets[cols].dropna(how="any")
    if len(R) < 30 or len(cols) < 1:
        return pd.DataFrame(columns=["Peso", "Aporte al riesgo"])
    a = np.array([w[t] for t in cols], dtype=float)
    a = a / a.sum()
    cov = R.cov().values
    pv = float(a @ cov @ a)
    rc = a * (cov @ a) / pv if pv > 0 else np.full(len(cols), np.nan)
    return pd.DataFrame({"Peso": a, "Aporte al riesgo": rc}, index=cols).sort_values("Aporte al riesgo", ascending=False)


def metrics_vs_benchmark(w: dict, rets: pd.DataFrame, bench_r: pd.Series | None, rf: float,
                         dy_of: dict | None = None, sector_of: dict | None = None) -> dict:
    """Todas las métricas del portafolio (y del benchmark, si hay) en un solo diccionario ordenado por secciones."""
    pr = portfolio_series(rets, w)
    out: dict = {"series": pr}
    if len(pr) < 30:
        return out
    perf = compute_performance_metrics(pr, rf)
    rel = compute_relative_metrics(pr, bench_r, rf) if bench_r is not None else {}
    risk = portfolio_risk(w, rets, bench_r, rf)
    conc = concentration_stats(w)
    out.update({"perf": perf, "rel": rel, "conc": conc,
                "div_ratio": risk.get("div_ratio"), "avg_corr": risk.get("avg_corr"),
                "bench_perf": compute_performance_metrics(bench_r.dropna(), rf) if bench_r is not None and len(bench_r.dropna()) > 30 else {}})
    if dy_of is not None:
        out["dy"] = dividend_yield(w, dy_of)
    if sector_of is not None:
        out["sector_exposure"] = exposure_by(w, sector_of)
    return out


# ─────────────────────────────────────────────────────────────
# MONTE CARLO
# ─────────────────────────────────────────────────────────────

MC_HORIZONS = (1, 3, 5, 10)
# La prima sobre CETES es lo que se SUPONE que el mercado paga por cada punto de riesgo (volatilidad) que se asume:
#   prima = Sharpe supuesto × volatilidad del portafolio, con tope. Así un portafolio más riesgoso supone una prima mayor y
# uno casi sin riesgo supone casi nada (antes era la misma para cualquiera). Con una volatilidad de 15 % los tres escenarios
# dan 0, 3 y 6 puntos, como antes.
MC_SHARPE = {"Conservador": 0.0, "Neutral": 0.20, "Optimista": 0.40}     # Sharpe supuesto por escenario (editable en pantalla)
MC_SHARPE_CAP = 0.60       # ningún mercado de largo plazo da más de ~0.5 de Sharpe de forma sostenida: tope al supuesto del usuario
MC_PREMIUM_CAP = 0.10      # y la prima total nunca pasa de 10 puntos sobre CETES, sin importar la volatilidad
MC_SCENARIOS = MC_SHARPE   # compatibilidad: los nombres de los escenarios
MC_HISTORICAL = "Histórico (solo referencia)"


def mc_premium(vol: float, sharpe: float) -> float:
    """Prima supuesta sobre CETES = Sharpe supuesto (0 a `MC_SHARPE_CAP`) × volatilidad, con tope `MC_PREMIUM_CAP`."""
    lam = min(max(float(sharpe), 0.0), MC_SHARPE_CAP)
    return float(min(lam * max(float(vol), 0.0), MC_PREMIUM_CAP))


def assumed_return(hist_ann: float, rf: float, scenario: str, vol: float, sharpe: float | None = None) -> float:
    """Retorno anual compuesto SUPUESTO. Los escenarios parten de CETES y suman una prima que depende del RIESGO del portafolio
    (`mc_premium`), no de lo que rindió: lo elegido por haber rendido bien en el pasado exagera lo que vendrá.
    Nunca supone MÁS de lo que rindió en el historial (si el historial fue peor, se usa el historial).
    `sharpe` reemplaza el supuesto del escenario (el usuario lo edita). «Histórico» usa todo el rendimiento pasado: solo para comparar."""
    if scenario == MC_HISTORICAL:
        return float(hist_ann)
    lam = MC_SHARPE.get(scenario, MC_SHARPE["Neutral"]) if sharpe is None else sharpe
    return float(rf + min(mc_premium(vol, lam), hist_ann - rf))


def monte_carlo(port_r: pd.Series, mu_annual: float, initial: float, monthly: float = 0.0, goal: float | None = None,
                horizons=MC_HORIZONS, n_paths: int = 3000, block: int = 21, seed: int = 7) -> dict:
    """Simulación por remuestreo en bloques de los retornos diarios del portafolio (conserva colas y rachas),
    re-centrados para que el retorno anual compuesto TÍPICO (mediana) sea `mu_annual`. Aportaciones al cierre
    de cada mes. Devuelve percentiles de valor final por horizonte, probabilidad de perder (terminar por debajo
    de lo aportado) y de llegar a la meta, y la banda mensual para el abanico."""
    x = np.log1p(port_r.dropna().values.astype(float))
    if len(x) < 60:
        return {}
    x0 = x - x.mean() + math.log1p(mu_annual) / TRADING_DAYS
    H = max(horizons)
    months = 12 * H
    days = months * 21
    rng = np.random.default_rng(seed)
    n_blk = int(math.ceil(days / block))
    n0 = len(x0)
    starts = rng.integers(0, n0, size=(n_paths, n_blk))      # bloques circulares: cada día pesa igual (sin sesgo en los extremos)
    ar = np.arange(block)
    X = np.empty((n_paths, n_blk * block))
    for j in range(n_blk):
        X[:, j * block:(j + 1) * block] = x0[(starts[:, j][:, None] + ar) % n0]
    L = X[:, :days].reshape(n_paths, months, 21).sum(axis=2)
    V = np.empty((n_paths, months + 1))
    V[:, 0] = initial
    cur = np.full(n_paths, float(initial))
    for m in range(months):
        cur = cur * np.exp(L[:, m]) + monthly
        V[:, m + 1] = cur
    invested = initial + monthly * np.arange(months + 1)
    pct = [5, 25, 50, 75, 95]
    rows = []
    for h in horizons:
        v = V[:, 12 * h]
        row = {"Horizonte": h, "Aportado": float(invested[12 * h]),
               **{f"P{p}": float(np.percentile(v, p)) for p in pct},
               "Prob. perder": float((v < invested[12 * h]).mean())}
        if goal:
            row["Prob. meta"] = float((v >= goal).mean())
        rows.append(row)
    fan = {p: np.percentile(V, p, axis=0) for p in pct}
    return {"table": pd.DataFrame(rows), "fan": fan, "invested": invested, "months": months,
            "mu": float(mu_annual), "vol_hist": float(port_r.std() * math.sqrt(TRADING_DAYS))}


# ─────────────────────────────────────────────────────────────
# ESTRÉS HISTÓRICO
# ─────────────────────────────────────────────────────────────

def stress_all(w: dict, fetch, betas: dict, bench: str = STRESS_BENCH, invested: float = 1.0) -> list[dict]:
    """Corre `insights.historical_stress` en cada crisis de `insights.SCENARIOS` (las mismas de la app).
    `fetch(tickers, inicio, fin)` devuelve precios (en la app: `data.fetch_history`). Un escenario sin datos se
    reporta como no disponible, sin romper los demás. `invested` = parte del capital realmente invertida (el resto es efectivo sin
    rendimiento); los pesos `w` son los de lo invertido."""
    out = []
    tks = [t for t, v in w.items() if v > 0]
    for name, a, b in SCENARIOS:
        try:
            px = fetch(tks + [bench], a, b)
            r = historical_stress(w, px, bench, betas, invested=invested)
        except Exception as e:
            r = {"ok": False, "reason": f"No se pudo descargar ({str(e)[:80]})"}
        out.append({"name": name, "start": a, "end": b, **r})
    return out


def stress_reweight(rows: list[dict], w: dict, invested: float = 1.0, cost: float = 0.0) -> list[dict]:
    """Las mismas crisis (`stress_all`) pero con los pesos de lo que de verdad se compra, sin volver a descargar nada: usa los rendimientos
    diarios por activo que guardó cada crisis. `w` = pesos de lo invertido (suman 1), `invested` = parte del capital invertida, `cost` =
    parte que se va en comisiones; el resto es efectivo sin rendimiento. Rendimiento y caída se miden sobre TODO el capital.
    Una crisis guardada sin los diarios (resultado de una versión anterior) se devuelve tal cual, marcada con `reweighted=False`."""
    out = []
    f = float(min(max(invested, 0.0), 1.0))
    cash = max(1.0 - f - max(cost, 0.0), 0.0)
    for r in rows:
        D = r.get("daily") if r.get("ok") else None
        if D is None or not isinstance(D, pd.DataFrame):
            out.append({**r, "reweighted": False})
            continue
        cols = [t for t in D.columns if w.get(t, 0.0) > 0]
        tot = sum(w[t] for t in cols)
        if not cols or tot <= 0:
            out.append({**r, "reweighted": False})
            continue
        wv = np.array([w[t] / tot for t in cols])
        pr = pd.Series(D[cols].values @ wv, index=D.index)
        cum = (1 + pr).cumprod()
        value = f * cum + cash                      # base: el capital completo = 1 (las comisiones ya salieron)
        start = 1.0 - max(cost, 0.0)
        end_ret = float(value.iloc[-1] - 1.0)
        arr = np.concatenate([[start], value.values])
        dd = float((arr / np.maximum.accumulate(arr) - 1.0).min())
        out.append({**r, "portfolio": end_ret, "maxdd": dd, "reweighted": True})
    return out


# ─────────────────────────────────────────────────────────────
# FUERA DE MUESTRA
# ─────────────────────────────────────────────────────────────

def split_date(index: pd.DatetimeIndex, holdout_years: float) -> pd.Timestamp:
    """Fecha de corte: la elección usa SOLO datos hasta aquí; lo posterior se reserva para medir."""
    return index[-1] - pd.Timedelta(days=int(round(365.25 * holdout_years)))


def holdout_stats(w: dict, rets: pd.DataFrame, bench_r: pd.Series | None, rf: float) -> dict:
    """Qué pasó con estos pesos (constantes) en un tramo de retornos: rendimiento anualizado, volatilidad, Sharpe,
    caída máxima y rendimiento acumulado; lo mismo para el benchmark y para el mismo universo en partes iguales."""
    pr = portfolio_series(rets, w)
    if len(pr) < 20:
        return {}
    eq = portfolio_series(rets, {t: 1.0 / len(w) for t in w})
    res = {"Portafolio": compute_performance_metrics(pr, rf), "Mismos activos en partes iguales": compute_performance_metrics(eq, rf)}
    if bench_r is not None and len(bench_r.dropna()) > 20:
        res["Benchmark"] = compute_performance_metrics(bench_r.dropna(), rf)
    res["n_days"] = len(pr)
    return res


def equity_curve(r: pd.Series, base: float = 100.0) -> pd.Series:
    return base * (1 + r.fillna(0.0)).cumprod()


def monthly_table(r: pd.Series) -> pd.DataFrame:
    """Rendimiento mensual por año (filas) y mes (columnas) para el mapa de calor."""
    m = (1 + r.dropna()).resample("ME").prod() - 1
    if m.empty:
        return pd.DataFrame()
    df = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.values})
    return df.pivot(index="y", columns="m", values="v").reindex(columns=range(1, 13))


def drawdowns(r: pd.Series) -> pd.Series:
    return drawdown_series(r)


__all__ = [n for n in dir() if not n.startswith("_")]
