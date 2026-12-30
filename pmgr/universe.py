"""Universo de inversión por mercado, perfiles de asignación y selección de los mejores activos.

Base: el universo y los perfiles de `Bueno.py`, depurados (ver STALE) y con selección propia: en cada mercado se
eligen los mejores N en proporción a su peso. Todo lo que no necesita Yahoo son funciones puras (se pueden probar
sin red). La moneda de CADA activo es la de su ticker: los .MX cotizan y se compran en pesos; el resto (acciones y
ETFs de EE. UU., REITs, ETFs cripto) en dólares. Para comparar activos entre sí se llevan todos a pesos internamente
(`mxn_price_frame`), pero un ticker de EE. UU. nunca se cambia por su versión .MX.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from pmgr import fees as fees_mod
from pmgr.config import TRADING_DAYS, is_mxn_ticker, quote_ccy

# ─────────────────────────────────────────────────────────────
# UNIVERSO (de Bueno.py, sin duplicados ni tickers vencidos)
# ─────────────────────────────────────────────────────────────

MARKETS = ["USA", "Mexico", "Fibras", "RentaFija", "Criptos"]

MARKET_LABELS = {
    "USA": "EE. UU.", "Mexico": "México", "Fibras": "FIBRAs / REITs",
    "RentaFija": "Renta fija (GBM)", "Criptos": "Cripto (ETF)",
}

UNIVERSE: dict[str, list[str]] = {
    "USA": [
        # Tecnología
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "INTC",
        "NFLX", "ADBE", "CRM", "ORCL", "CSCO", "ACN", "PLTR", "SOFI", "NU", "COIN", "HOOD",
        # Finanzas
        "JPM", "BAC", "WFC", "C", "GS", "MS", "V", "MA", "AXP", "BRK-B",
        # Salud
        "JNJ", "UNH", "LLY", "PFE", "MRK", "ABBV", "TMO", "AMGN", "GILD",
        # Consumo
        "PG", "KO", "PEP", "COST", "WMT", "TGT", "HD", "MCD", "NKE", "SBUX",
        # Energía e industria
        "XOM", "CVX", "COP", "SLB", "EOG", "BA", "CAT", "GE", "LMT", "RTX", "HON",
        # Telecom y media
        "DIS", "CMCSA", "TMUS", "VZ", "T",
        # ETFs de índices y materias primas (cotizan en USD)
        "SPY", "QQQ", "IWM", "DIA", "VTI", "GLD", "SLV", "TLT", "IEF", "AGG",
        # Semiconductores y crecimiento
        "QCOM", "AVGO", "MU", "AMAT", "LRCX", "KLAC", "MRVL", "ARM",
        "SHOP", "XYZ", "PYPL", "UBER", "LYFT", "SNAP", "PINS",
    ],
    "Mexico": [
        "AMXB.MX", "FEMSAUBD.MX", "WALMEX.MX", "CEMEXCPO.MX", "BIMBOA.MX",
        "GRUMAB.MX", "GMEXICOB.MX", "GCARSOA1.MX", "KIMBERA.MX", "PINFRA.MX",
        "ASURB.MX", "GAPB.MX", "OMAB.MX", "BOLSAA.MX", "ALSEA.MX",
        "VOLARA.MX", "MEGACPO.MX", "LABB.MX", "CUERVO.MX", "ORBIA.MX", "TLEVISACPO.MX",
    ],
    "Fibras": [
        # FIBRAs mexicanas (pesos)
        "FUNO11.MX", "FIBRAMQ12.MX", "FIBRAPL14.MX", "DANHOS13.MX", "FSHOP13.MX",
        # REITs de EE. UU. (dólares)
        "VNQ", "O", "SPG", "AMT", "PLD", "WELL", "DLR", "PSA",
    ],
    "RentaFija": ["GBMRETOBF.MX", "GBMDINTBM.MX", "GBMPDEUB.MX", "GBMGUBLBF.MX"],
    "Criptos": ["IBIT", "ETHA"],
}

# Tickers de Bueno.py que ya no sirven (verificado con Yahoo el 2026-12-29): ticker → (motivo, reemplazo o None).
# Un reemplazo solo es el MISMO emisor con otro símbolo; nunca se cambia un ticker de EE. UU. por su .MX.
STALE: dict[str, tuple[str, str | None]] = {
    "AMXL.MX": ("América Móvil ya solo cotiza la serie B (sin datos en Yahoo)", "AMXB.MX"),
    "SQ": ("Block cambió su símbolo de SQ a XYZ", "XYZ"),
    "ALFAA.MX": ("sin datos en Yahoo (deslistada)", None),
    "BACHOCOB.MX": ("sin datos en Yahoo (deslistada)", None),
    "ELEKTRA.MX": ("sin datos en Yahoo (deslistada)", None),
    "IENOVA.MX": ("sin datos en Yahoo (deslistada tras su compra)", None),
    "TERRA13.MX": ("sin datos en Yahoo (fusionada/deslistada)", None),
    "ROKU": ("Yahoo solo trae 1 operación en 3 meses (sin cotización activa)", None),
}


def market_of(ticker: str) -> str | None:
    for m, tks in UNIVERSE.items():
        if ticker in tks:
            return m
    return None


def market_map(extra_markets: dict[str, str] | None = None) -> dict[str, str]:
    """{ticker: mercado} del universo (más los tickers que el usuario agregó a mano, con su mercado)."""
    out = {t: m for m, tks in UNIVERSE.items() for t in tks}
    out.update(extra_markets or {})
    return out


# ─────────────────────────────────────────────────────────────
# PERFILES Y LÍMITES POR MERCADO
# ─────────────────────────────────────────────────────────────

# El broker de Eduardo permite comprar fracciones de acciones/ETFs de EE. UU.: lo que cotiza en dólares se compra por monto. La BMV
# (lo que cotiza en pesos) se compra en títulos completos (apagable con «Títulos enteros en México»).
FRACTIONAL_USD = True

# ETFs amplios de EE. UU. (todo el mercado o S&P 500): el ancla de «Pocos activos» (ver `select_best(diversify=)`)
BROAD_ETFS = (("VOO", "IVV", "SPY", "SPLG", "SCHX", "VV"),          # S&P 500
              ("VTI", "ITOT", "SCHB", "IWB"),                       # mercado total EE. UU.
              ("QQQ", "QQQM"))                                      # Nasdaq-100

PROFILES: dict[str, dict[str, int] | None] = {
    "Conservador": {"USA": 20, "Mexico": 25, "Fibras": 20, "RentaFija": 30, "Criptos": 5},
    "Balanceado": {"USA": 40, "Mexico": 25, "Fibras": 15, "RentaFija": 15, "Criptos": 5},
    "Agresivo": {"USA": 55, "Mexico": 20, "Fibras": 10, "RentaFija": 5, "Criptos": 10},
    "Personalizado": None,
}


def tolerance_bounds(target: float) -> tuple[float, float]:
    """Banda de un mercado con peso objetivo `target` (fracción 0-1): tolerancia = 30 % del objetivo,
    mínimo 1.5 puntos y máximo 4 (misma regla de Bueno.py). El mínimo nunca se anula."""
    tol = min(0.04, max(0.015, target * 0.30))
    return max(0.0, target - tol), min(1.0, target + tol)


def market_limits(alloc_pct: dict[str, float]) -> dict[str, tuple[float, float]]:
    """{mercado: (mín, máx)} en fracción, solo para los mercados con peso > 0."""
    return {m: tolerance_bounds(p / 100.0) for m, p in alloc_pct.items() if p and p > 0}


def alloc_total(alloc_pct: dict[str, float]) -> float:
    return float(sum(v for v in alloc_pct.values() if v))


# ─────────────────────────────────────────────────────────────
# REGLA DE LOS FONDOS GBM (retorno ligado a CETES)
# ─────────────────────────────────────────────────────────────
# ticker → (tipo, valor): "cetes" = CETES + spread · "fijo" = tasa fija anual (todo en MXN nominal)
GBM_RULE: dict[str, tuple[str, float]] = {
    "GBMRETOBF.MX": ("cetes", 0.010),      # CETES 28d + 1 %
    "GBMGUBLBF.MX": ("cetes", 0.000),      # CETES 28d
    "GBMPDEUB.MX": ("cetes", 0.005),       # CETES + 0.5 %
    "GBMDINTBM.MX": ("fijo", 0.05),        # ~5 % deuda global cubierta a MXN
}


def fixed_return_overrides(cetes: float, rule: dict | None = None,
                           tickers: list[str] | None = None) -> dict[str, float]:
    """Retorno anual declarado de los fondos GBM, dada la tasa CETES (fracción). Si se pasan `tickers`, solo
    los que estén ahí. `rule` permite usar una regla guardada (tipo, valor) en vez de la de fábrica."""
    rule = rule or GBM_RULE
    out = {}
    for t, (kind, val) in rule.items():
        if tickers is not None and t not in tickers:
            continue
        out[t] = float(cetes) + float(val) if kind == "cetes" else float(val)
    return out


# ─────────────────────────────────────────────────────────────
# CUÁNTOS ACTIVOS POR MERCADO Y FACTIBILIDAD
# ─────────────────────────────────────────────────────────────

def slots_per_market(alloc_pct: dict[str, float], max_assets: int, available: dict[str, int],
                     max_w: float) -> tuple[dict[str, int], list[str]]:
    """Reparte `max_assets` entre los mercados con peso, en proporción a su peso (método del resto mayor).
    Cada mercado recibe al menos 1 y al menos los activos que necesita para poder llegar a su mínimo con el tope
    por activo (`max_w`); nunca más de los disponibles. Devuelve ({mercado: n}, mensajes de problema)."""
    msgs: list[str] = []
    active = {m: p for m, p in alloc_pct.items() if p and p > 0}
    if not active:
        return {}, ["No hay ningún mercado con peso."]
    tot = sum(active.values())
    lims = market_limits(alloc_pct)
    need = {m: max(1, math.ceil(lims[m][0] / max_w - 1e-9)) for m in active}
    cap = {m: available.get(m, 0) for m in active}
    for m in active:
        if cap[m] == 0:
            msgs.append(f"{MARKET_LABELS.get(m, m)}: no hay activos con datos suficientes; con {active[m]:.0f}% asignado "
                        "el portafolio no se puede construir. Quita ese mercado o agrega activos.")
        elif cap[m] < need[m]:
            msgs.append(f"{MARKET_LABELS.get(m, m)}: con tope de {max_w:.0%} por activo necesita al menos {need[m]} "
                        f"activos para llegar a su mínimo de {lims[m][0]:.1%} y solo hay {cap[m]}. "
                        "Sube el peso máximo por activo o agrega activos a ese mercado.")
    if msgs:
        return {}, msgs
    if max_assets < len(active):
        return {}, [f"Con {max_assets} activos máximos no alcanza para cubrir los {len(active)} mercados con peso "
                    f"(se necesita al menos 1 por mercado). Sube el máximo de activos."]
    floor = {m: min(need[m], cap[m]) for m in active}
    if sum(floor.values()) > max_assets:
        return {}, [f"Para respetar los límites de cada mercado con peso máximo {max_w:.0%} por activo se necesitan "
                    f"al menos {sum(floor.values())} activos y el máximo es {max_assets}. "
                    "Sube el máximo de activos o el peso máximo por activo."]
    n = dict(floor)
    spare = max_assets - sum(n.values())
    # reparto proporcional del resto: método del resto mayor sobre la cuota ideal, sin pasar de lo disponible
    while spare > 0:
        room = [m for m in active if n[m] < cap[m]]
        if not room:
            break
        ideal = {m: active[m] / tot * max_assets for m in room}
        m_best = max(room, key=lambda m: (ideal[m] - n[m], active[m]))
        n[m_best] += 1
        spare -= 1
    return n, msgs


def check_limits_feasible(n_by_market: dict[str, int], limits: dict[str, tuple[float, float]],
                          max_w: float) -> list[str]:
    """Comprueba (antes de optimizar) que los límites por mercado se pueden cumplir con ese número de activos y
    ese tope por activo. Devuelve la lista de problemas (vacía = factible)."""
    out: list[str] = []
    lo_sum = sum(lo for lo, _ in limits.values())
    cap_sum = 0.0
    for m, (lo, hi) in limits.items():
        n = n_by_market.get(m, 0)
        cap = min(hi, n * max_w)
        cap_sum += cap
        if n == 0:
            out.append(f"{MARKET_LABELS.get(m, m)} no tiene activos seleccionados.")
        elif n * max_w < lo - 1e-9:
            out.append(f"{MARKET_LABELS.get(m, m)}: {n} activo(s) con tope de {max_w:.0%} suman como máximo "
                       f"{n * max_w:.1%}, menos que su mínimo de {lo:.1%}.")
    if lo_sum > 1 + 1e-9:
        out.append(f"Los mínimos de los mercados suman {lo_sum:.1%} (más de 100%).")
    if cap_sum < 1 - 1e-9:
        out.append(f"Los máximos posibles de los mercados suman solo {cap_sum:.1%}: no se puede llegar a 100%. "
                   "Sube el peso máximo por activo o los límites de los mercados.")
    return out


def market_weights(weights: dict[str, float], mkt: dict[str, str]) -> dict[str, float]:
    """Peso total por mercado de un portafolio {ticker: peso}."""
    out: dict[str, float] = {}
    for t, w in weights.items():
        m = mkt.get(t)
        if m:
            out[m] = out.get(m, 0.0) + float(w)
    return out


def limit_violations(weights: dict[str, float], mkt: dict[str, str],
                     limits: dict[str, tuple[float, float]], tol: float = 2e-3) -> list[str]:
    """Mercados cuyo peso final queda fuera de su banda. Vacío = se cumplen todos los límites."""
    mw = market_weights(weights, mkt)
    out = []
    for m, (lo, hi) in limits.items():
        w = mw.get(m, 0.0)
        if w < lo - tol or w > hi + tol:
            out.append(f"{MARKET_LABELS.get(m, m)}: {w:.1%} (debía estar entre {lo:.1%} y {hi:.1%})")
    return out


# ─────────────────────────────────────────────────────────────
# PUNTAJE Y SELECCIÓN (solo con datos que se le pasen: sin mirar el futuro)
# ─────────────────────────────────────────────────────────────

def _z(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    sd = s.std(ddof=0)
    return pd.Series(0.0, index=s.index) if not sd else (s - s.mean()) / sd


def _mean_abs_corr(rets: pd.DataFrame) -> pd.Series:
    """Correlación absoluta media de cada activo contra todos (incluido él mismo), igual a `rets.corr().abs().mean()` pero ~3
    veces más rápido: el bloque de columnas completas va con numpy y solo las que tienen huecos (pocas) usan el cálculo
    por pares de pandas. Constantes → NaN, que pandas ya omitía en la media."""
    X = rets.values.astype(float)
    n = X.shape[1]
    has_nan = np.isnan(X).any(axis=0)
    full = np.where(~has_nan)[0]
    out = np.full((n, n), np.nan)
    if len(full) >= 2:
        Z = X[:, full]
        Z = Z - Z.mean(axis=0)
        sd = np.sqrt((Z ** 2).sum(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = (Z.T @ Z) / np.outer(sd, sd)
        C[:, sd < 1e-12] = np.nan
        C[sd < 1e-12, :] = np.nan
        out[np.ix_(full, full)] = C
    if has_nan.any():
        M = (~np.isnan(X)).astype(float)
        X0 = np.nan_to_num(X, nan=0.0)
        X2 = X0 ** 2
        for j in np.where(has_nan)[0]:       # correlación por pares con solo los días en que ambos cotizan
            mj, xj = M[:, j], X0[:, j]
            n_ = M.T @ mj
            sx, sy = X0.T @ mj, M.T @ xj
            sxx, syy, sxy = X2.T @ mj, M.T @ (xj ** 2), X0.T @ xj
            with np.errstate(invalid="ignore", divide="ignore"):
                cov = sxy - sx * sy / n_
                var = (sxx - sx ** 2 / n_) * (syy - sy ** 2 / n_)
                cj = cov / np.sqrt(var)
            cj[(n_ < 2) | (var <= 1e-24)] = np.nan
            out[j, :] = cj
            out[:, j] = cj
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # una columna sin ninguna correlación definida da NaN, como en pandas
        return pd.Series(np.nanmean(np.abs(out), axis=0), index=rets.columns)


def score_assets(prices: pd.DataFrame) -> pd.DataFrame:
    """Puntaje por activo con SOLO el historial recibido: seguridad (Sharpe + menor caída máxima), diversificación
    (baja correlación media) y momentum (12 m, 3 m y precio vs. media de 200 días). Misma idea que Bueno.py
    (`compute_asset_metric_components`) pero sin liquidez inventada. Columnas: risk, diversification,
    momentum, total."""
    px = prices.ffill()
    rets = px.pct_change().dropna(how="all")
    mean_ann = rets.mean() * TRADING_DAYS
    vol_ann = rets.std() * math.sqrt(TRADING_DAYS)
    sharpe = (mean_ann / vol_ann.replace(0, np.nan)).fillna(0.0)
    mdd = (px / px.cummax() - 1.0).min()
    risk = _z(sharpe) + _z(-mdd.abs())
    div = _z(-_mean_abs_corr(rets))
    n = len(px)
    mom12 = px.pct_change(252).iloc[-1] if n > 252 else pd.Series(0.0, index=px.columns)
    mom3 = px.pct_change(63).iloc[-1] if n > 63 else pd.Series(0.0, index=px.columns)
    w = min(200, n)
    ma = px.iloc[-1] / px.rolling(w).mean().iloc[-1] - 1.0 if w > 0 else pd.Series(0.0, index=px.columns)
    mom = _z(mom12) + _z(mom3) + _z(ma)
    return pd.DataFrame({"risk": risk, "diversification": div, "momentum": mom, "total": risk + div + mom})


def _diversified_top(m: str, n: int, cands: list, valid_cols: list, score: pd.Series, mkt: dict, dv: dict) -> list:
    """Los `n` activos del mercado `m` con ETF(s) amplio(s) primero y sectores distintos después (ver `select_best`)."""
    if n > int(dv.get("max_slots", 3)):                       # con varios cupos la selección es la de siempre
        return score.reindex(cands).dropna().sort_values(ascending=False).head(n).index.tolist()
    k = min(int((dv.get("etf_markets") or {}).get(m, {}).get(n, 0)), n)
    picks: list = []
    if k:
        # el mejor ETF de cada familia (S&P 500, mercado total, Nasdaq-100) y luego los k de mejor puntaje: dos copias del mismo índice no diversifican
        best = []
        for fam in (dv.get("etf_families") or ()):
            etfs = [c for c in valid_cols if mkt.get(c) == m and c in fam]       # no dependen de `restrict`: son el ancla, no una apuesta
            s_ = score.reindex(etfs).dropna().sort_values(ascending=False)
            if len(s_):
                best.append((float(s_.iloc[0]), s_.index[0]))
        picks = [t for _, t in sorted(best, reverse=True)[:k]]
    rest = score.reindex([c for c in cands if c not in picks]).dropna().sort_values(ascending=False).index.tolist()
    if m in (dv.get("distinct") or ()):
        group_of = dv.get("group_of") or {}
        used = {group_of.get(p) for p in picks if group_of.get(p)}
        for c in list(rest):
            if len(picks) >= n:
                break
            g = group_of.get(c)
            if g is None or g not in used:
                picks.append(c)
                rest.remove(c)
                if g is not None:
                    used.add(g)
    picks += rest[:max(n - len(picks), 0)]
    return picks[:n]


def select_best(prices: pd.DataFrame, alloc_pct: dict[str, float], max_assets: int, max_w: float,
                mkt: dict[str, str], min_obs: int = 120, score_offsets: tuple = (0,), score_decay: float = 1.0,
                score_bonus: pd.Series | None = None, restrict: set | None = None, diversify: dict | None = None) -> dict:
    """Elige los mejores activos de cada mercado en proporción a su peso.

    `score_bonus` (opcional): puntos que se suman al puntaje de cada activo (p. ej. por su rendimiento esperado por análisis).
    `restrict` (opcional): solo compiten estos activos, mientras en su mercado alcancen para llenar los cupos.
    `diversify` (opcional, para pocos activos): {"etf_families": [tickers de ETF amplios por índice], "etf_markets": {mercado: {cupos: cuántos
    van a un ETF amplio}}, "group_of": {ticker: sector}, "distinct": mercados donde no se repite el sector, "max_slots": 3}. Con pocos
    cupos cada acción pesa mucho: un ETF amplio ocupa los primeros cupos del mercado y las acciones que siguen son de sectores distintos
    (si no alcanzan los sectores, se completa con las de mejor puntaje). Solo en mercados con `max_slots` cupos o menos; sin `diversify`
    la selección es la de siempre.

    `prices`: precios (en una misma moneda) de TODO el universo candidato, hasta la fecha de decisión.
    Devuelve {selected, by_market, scores, dropped (sin datos suficientes → motivo), messages}."""
    messages: list[str] = []
    dropped: dict[str, str] = {}
    valid_cols = []
    for c in prices.columns:
        n_obs = int(prices[c].notna().sum())
        if n_obs >= min_obs:
            valid_cols.append(c)
        else:
            dropped[c] = f"solo {n_obs} días de datos (mínimo {min_obs})" if n_obs else "sin datos en Yahoo"
    px = prices[valid_cols]
    available: dict[str, int] = {}
    for c in valid_cols:
        available[mkt.get(c, "")] = available.get(mkt.get(c, ""), 0) + 1
    n_by_m, msgs = slots_per_market(alloc_pct, max_assets, available, max_w)
    messages += msgs
    if msgs:
        return {"selected": [], "by_market": {}, "scores": pd.DataFrame(), "dropped": dropped, "messages": messages}
    scores = score_assets(px) if len(valid_cols) >= 2 else pd.DataFrame()
    slices = [scores["total"]] if len(scores) else []
    if len(scores) and len(score_offsets) > 1:
        # Estabilidad: el puntaje es el promedio del puntaje en varias fechas de corte (misma ventana, terminando unos días
        # antes). Un activo que solo sale bien parado por lo que pasó en los últimos días ya no gana por eso.
        slices, wts = [], []
        for i, k in enumerate(score_offsets):
            if k == 0:
                slices.append(scores["total"])
            elif len(px) - k >= min_obs:
                slices.append(score_assets(px.iloc[:len(px) - k])["total"].reindex(valid_cols))
            else:
                continue
            wts.append(score_decay ** i)           # los cortes más viejos pesan menos (no se pierde del todo la recencia)
        W_ = pd.concat(slices, axis=1)
        wv = np.array(wts)
        ok_ = W_.notna().values * wv
        avg = pd.Series((W_.fillna(0.0).values * wv).sum(axis=1) / np.where(ok_.sum(axis=1) > 0, ok_.sum(axis=1), np.nan), index=W_.index)
        scores = scores.copy()
        scores["total"] = avg.reindex(scores.index).fillna(scores["total"])
    if score_bonus is not None and len(scores):
        bonus = score_bonus.reindex(scores.index).fillna(0.0)
        scores = scores.copy()
        scores["total"] = scores["total"] + bonus
        slices = [sl + bonus.reindex(sl.index).fillna(0.0) for sl in slices]
    selected: list[str] = []
    by_market: dict[str, list[str]] = {}
    freq: dict[str, float] = {}
    for m, n in n_by_m.items():
        cands = [c for c in valid_cols if mkt.get(c) == m]
        if restrict:
            rc = [c for c in cands if c in restrict]
            if len(rc) >= n:
                cands = rc
        top = scores.loc[cands, "total"].sort_values(ascending=False).head(n).index.tolist()
        if diversify:
            top = _diversified_top(m, n, cands, valid_cols, scores["total"], mkt, diversify)
        by_market[m] = top
        selected += top
        if len(slices) > 1:       # en cuántos cortes habría entrado cada activo por su propio puntaje
            for sl in slices:
                for t in sl.reindex(cands).dropna().sort_values(ascending=False).head(n).index:
                    freq[t] = freq.get(t, 0.0) + 1.0 / len(slices)
    return {"selected": selected, "by_market": by_market, "scores": scores, "dropped": dropped,
            "messages": messages, "sel_freq": freq}


# ─────────────────────────────────────────────────────────────
# PRECIOS EN PESOS (para comparar activos de distinta moneda)
# ─────────────────────────────────────────────────────────────

def to_mxn(native: pd.DataFrame, fx: pd.Series) -> pd.DataFrame:
    """Precios nativos → pesos: los .MX ya están en pesos; los demás se multiplican por el USD/MXN de cada día
    (el tipo de cambio entra en el retorno, como le pasa a quien compra en dólares con pesos)."""
    out = native.copy()
    fx_a = fx.reindex(fx.index.union(out.index)).ffill().bfill().reindex(out.index)
    for c in out.columns:
        if not is_mxn_ticker(c):
            out[c] = out[c] * fx_a
    return out


def mxn_price_frame(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
    """Descarga los precios nativos y los lleva a pesos. Devuelve (precios en MXN, serie USD/MXN).
    Lanza RuntimeError si no hay tipo de cambio (no se inventa uno). Los tickers sin datos simplemente no
    aparecen en las columnas."""
    from pmgr.data import fetch_history_native, fetch_fx_history   # import local: este módulo se usa sin Streamlit
    fx = fetch_fx_history(start, end)
    if fx.empty:
        raise RuntimeError("No se pudo obtener el tipo de cambio USD/MXN de Yahoo: no se puede comparar "
                           "activos en pesos. Intenta de nuevo en unos minutos.")
    native = fetch_history_native(list(tickers), start, end)
    if native is None or native.empty:
        return pd.DataFrame(), fx
    native = native.copy()
    native.index = pd.to_datetime(native.index).tz_localize(None) if getattr(native.index, "tz", None) is not None \
        else pd.to_datetime(native.index)
    return to_mxn(native, fx), fx


def mxn_price_frame_batched(tickers: list[str], start: str, end: str, progress=None
                            ) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """Como `mxn_price_frame` pero para universos grandes: descarga por lotes con caché y avance, y sigue si algunos
    fallan. Devuelve (precios en MXN, serie USD/MXN, {ticker_fallido: motivo})."""
    from pmgr.catalog import batch_history
    from pmgr.data import fetch_fx_history
    fx = fetch_fx_history(start, end)
    if fx.empty:
        raise RuntimeError("No se pudo obtener el tipo de cambio USD/MXN de Yahoo: no se puede comparar "
                           "activos en pesos. Intenta de nuevo en unos minutos.")
    native, failed = batch_history(list(tickers), start, end, progress=progress)
    if native is None or native.empty:
        return pd.DataFrame(), fx, failed
    native = native.copy()
    native.index = pd.to_datetime(native.index).tz_localize(None) if getattr(native.index, "tz", None) is not None \
        else pd.to_datetime(native.index)
    return to_mxn(native, fx), fx, failed


def returns_from_prices(prices_mxn: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Retornos diarios (sin relleno hacia atrás: un activo nuevo no inventa historial)."""
    return prices_mxn[tickers].ffill(limit=5).pct_change(fill_method=None).dropna(how="all")


# ─────────────────────────────────────────────────────────────
# LISTA DE COMPRA (cada activo en SU moneda; total en ambas)
# ─────────────────────────────────────────────────────────────

def buy_list(weights: dict[str, float], prices: dict, capital_usd: float, fx: float,
             mkt: dict[str, str], whole_shares: bool = False, min_weight: float = 0.0005,
             fees: dict | None = None, limits: dict | None = None, max_w: float | None = None,
             fill_leftover: bool = True, fractional_usd: bool = False) -> pd.DataFrame:
    """Lista de compra. `prices` = salida de fetch_live_prices: para .MX se usa `price_native` (pesos) y para el
    resto `price` (dólares). Cada fila va en la moneda en que se compra el activo; además trae el monto en USD y
    en MXN. Columnas: Ticker, Mercado, Peso, Moneda, Precio, Títulos, Monto, Monto USD, Monto MXN.

    Con `fees` (ver `pmgr.fees`): el presupuesto de cada activo incluye su comisión, así que monto + comisión nunca
    pasa de lo que le toca y el total nunca pasa del capital. Agrega: Comisión (en su moneda), Comisión %, Total
    orden, Total USD, Total MXN, Comisión USD, Comisión MXN y Aviso. Sin `fees` (o todo en cero) sale igual que antes.

    Con títulos enteros sobra efectivo (lo que no alcanza para un título de cada activo). Si `fill_leftover`, ese sobrante se
    reparte comprando, uno a uno, un título del activo que más debajo de su peso objetivo esté, mientras alcance (con su
    comisión) y no se rompa el peso máximo por activo (`max_w`) ni el tope de su mercado (`limits`). Un mercado por
    debajo de su mínimo se atiende primero. Nunca se pasa del capital.

    `whole_shares` aplica a lo que cotiza en pesos (BMV). Con `fractional_usd` los activos en dólares se compran por monto
    (fracciones, como en un broker de EE. UU. que las permite) aunque `whole_shares` esté activo; lo que aún sobre después de
    los títulos enteros se reparte en esos activos fraccionados, sin romper el peso máximo ni el tope de su mercado."""
    use_fees = fees is not None and fees_mod.active(fees)
    fz = fees_mod.normalize(fees) if use_fees else None
    rows = []
    state: dict[str, dict] = {}       # solo los activos con precio: lo que se compra y se puede ajustar

    def _row(t: str, w: float, px: float, ccy: str, sh: float) -> dict:
        sched = state[t]["sched"]
        amt = sh * px
        usd = amt / fx if ccy == "MXN" else amt
        mxn = amt if ccy == "MXN" else amt * fx
        row = {"Ticker": t, "Mercado": MARKET_LABELS.get(mkt.get(t, ""), mkt.get(t, "")), "Peso": w,
               "Moneda": ccy, "Precio": px, "Títulos": sh, "Monto": amt, "Monto USD": usd, "Monto MXN": mxn}
        if use_fees:
            fee = fees_mod.fee_for_amount(amt, sched)
            tot = amt + fee
            fusd = fee / fx if ccy == "MXN" else fee
            fmxn = fee if ccy == "MXN" else fee * fx
            pct = fee / amt if amt > 0 else 0.0
            aviso = ""
            if sh <= 0:
                aviso = "No alcanza para 1 título con su parte del capital."
            elif pct * 100 >= fz["warn_pct"]:
                aviso = (f"Comisión de {pct:.1%} de la orden: es una orden pequeña; conviene juntarla con otra compra, "
                         "subir el capital o dejar este activo fuera.")
            row.update({"Comisión": fee, "Comisión %": pct, "Total orden": tot,
                        "Total USD": tot / fx if ccy == "MXN" else tot, "Total MXN": tot if ccy == "MXN" else tot * fx,
                        "Comisión USD": fusd, "Comisión MXN": fmxn, "Aviso": aviso})
        return row

    order = []
    for t, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        if w < min_weight:
            continue
        info = prices.get(t, {}) or {}
        ccy = quote_ccy(t)
        px = float(info.get("price_native" if ccy == "MXN" else "price", 0.0) or 0.0)
        target_usd = capital_usd * w
        target_native = target_usd * fx if ccy == "MXN" else target_usd
        if px <= 0:
            row_np = {"Ticker": t, "Mercado": MARKET_LABELS.get(mkt.get(t, ""), mkt.get(t, "")), "Peso": w,
                      "Moneda": ccy, "Precio": np.nan, "Títulos": np.nan, "Monto": np.nan,
                      "Monto USD": np.nan, "Monto MXN": np.nan}
            if use_fees:       # mismas columnas que una fila normal: sin ellas, una lista sin ningún precio rompía la página
                row_np.update({"Comisión": np.nan, "Comisión %": np.nan, "Total orden": np.nan, "Total USD": np.nan,
                               "Total MXN": np.nan, "Comisión USD": np.nan, "Comisión MXN": np.nan, "Aviso": ""})
            rows.append(row_np)
            order.append(None)
            continue
        sched = fees_mod.schedule_for(t, fz) if use_fees else None
        budget = fees_mod.max_amount_for_budget(target_native, sched) if use_fees else target_native
        whole_t = whole_shares and not (fractional_usd and ccy == "USD")
        sh = math.floor(budget / px + 1e-9) if whole_t else fees_mod.floor_to(budget / px, 6)     # siempre hacia abajo: nunca pasa del capital
        state[t] = {"w": w, "px": px, "ccy": ccy, "sched": sched, "sh": sh, "frac": bool(fractional_usd and ccy == "USD")}
        rows.append(_row(t, w, px, ccy, sh))
        order.append(t)

    if whole_shares and fill_leftover and state:
        _fill_leftover(state, capital_usd, fx, mkt, limits, max_w, use_fees)
        if any(v["frac"] for v in state.values()):
            _topup_fractional(state, capital_usd, fx, mkt, limits, max_w, use_fees)
        rows = [r if t is None else _row(t, state[t]["w"], state[t]["px"], state[t]["ccy"], state[t]["sh"])
                for r, t in zip(rows, order)]
    return pd.DataFrame(rows)


def _fill_leftover(state: dict, capital_usd: float, fx: float, mkt: dict, limits: dict | None, max_w: float | None,
                   use_fees: bool, tol: float = 2e-3) -> None:
    """Reparte el efectivo que sobró (ver `buy_list`). Modifica `state[t]["sh"]`. Todo se mide en USD."""
    def usd(native: float, ccy: str) -> float:
        return native / fx if ccy == "MXN" else native

    def cost_native(st_: dict, sh: float) -> float:
        amt = sh * st_["px"]
        return amt + (fees_mod.fee_for_amount(amt, st_["sched"]) if use_fees else 0.0)

    spent = sum(usd(cost_native(v, v["sh"]), v["ccy"]) for v in state.values())
    for _ in range(20000):
        remaining = capital_usd - spent
        vals = {t: usd(v["sh"] * v["px"], v["ccy"]) for t, v in state.items()}
        total = sum(vals.values())
        mw: dict[str, float] = {}
        for t, vv in vals.items():
            mw[mkt.get(t, "")] = mw.get(mkt.get(t, ""), 0.0) + vv
        best, best_key = None, None
        for t, v in state.items():
            if v.get("frac"):                  # los fraccionados se completan aparte (`_topup_fractional`)
                continue
            extra = usd(cost_native(v, v["sh"] + 1) - cost_native(v, v["sh"]), v["ccy"])
            if extra > remaining + 1e-9:       # no alcanza (con su comisión)
                continue
            add = usd(v["px"], v["ccy"])
            tot_new = total + add
            if max_w is not None and (vals[t] + add) / tot_new > max_w + tol:
                continue
            m = mkt.get(t, "")
            lo_hi = (limits or {}).get(m)
            if lo_hi is not None and (mw.get(m, 0.0) + add) / tot_new > lo_hi[1] + tol:
                continue
            below_min = bool(lo_hi is not None and total > 0 and mw.get(m, 0.0) / total < lo_hi[0] - tol)
            deficit = v["w"] - (vals[t] / total if total > 0 else 0.0)
            key = (below_min, deficit)
            if best_key is None or key > best_key:
                best, best_key = t, key
        if best is None:
            break
        spent += usd(cost_native(state[best], state[best]["sh"] + 1) - cost_native(state[best], state[best]["sh"]), state[best]["ccy"])
        state[best]["sh"] += 1


def _topup_fractional(state: dict, capital_usd: float, fx: float, mkt: dict, limits: dict | None, max_w: float | None,
                      use_fees: bool, n_steps: int = 60) -> None:
    """Reparte lo que sobró DESPUÉS de los títulos enteros entre los activos fraccionados, en pasos chicos hacia el que más
    debajo de su peso objetivo esté, sin pasar el peso máximo por activo ni el tope de su mercado ni el capital."""
    def usd(native: float, ccy: str) -> float:
        return native / fx if ccy == "MXN" else native

    def cost_native(st_: dict, sh: float) -> float:
        amt = sh * st_["px"]
        return amt + (fees_mod.fee_for_amount(amt, st_["sched"]) if use_fees else 0.0)

    for _ in range(n_steps * 4):
        spent = sum(usd(cost_native(v, v["sh"]), v["ccy"]) for v in state.values())
        remaining = capital_usd - spent
        if remaining <= max(capital_usd * 1e-4, 1e-6):
            break
        vals = {t: usd(v["sh"] * v["px"], v["ccy"]) for t, v in state.items()}
        total = sum(vals.values())
        mw: dict[str, float] = {}
        for t, vv in vals.items():
            mw[mkt.get(t, "")] = mw.get(mkt.get(t, ""), 0.0) + vv
        step = max(remaining / n_steps * 2, capital_usd * 5e-4)
        best, best_key, best_add = None, None, 0.0
        for t, v in state.items():
            if not v["frac"]:
                continue
            room = remaining
            if max_w is not None and max_w < 1:
                room = min(room, (max_w * total - vals[t]) / (1.0 - max_w))
            lo_hi = (limits or {}).get(mkt.get(t, ""))
            if lo_hi is not None and lo_hi[1] < 1:
                room = min(room, (lo_hi[1] * total - mw.get(mkt.get(t, ""), 0.0)) / (1.0 - lo_hi[1]))
            room = min(room, step)
            if room <= capital_usd * 1e-5:
                continue
            below_min = bool(lo_hi is not None and total > 0 and mw.get(mkt.get(t, ""), 0.0) / total < lo_hi[0] - 2e-3)
            key = (below_min, v["w"] - (vals[t] / total if total > 0 else 0.0))
            if best_key is None or key > best_key:
                best, best_key, best_add = t, key, room
        if best is None:
            break
        v = state[best]
        budget_native = cost_native(v, v["sh"]) + (best_add * fx if v["ccy"] == "MXN" else best_add)
        amt = fees_mod.max_amount_for_budget(budget_native, v["sched"]) if use_fees else budget_native
        new_sh = fees_mod.floor_to(amt / v["px"], 6)
        if new_sh <= v["sh"]:
            break
        v["sh"] = new_sh


def min_capital_for_limits(weights: dict[str, float], prices: dict, fx: float, mkt: dict[str, str],
                           limits: dict, max_w: float, fees: dict | None = None, start_usd: float = 100.0,
                           step: float = 1.12, max_steps: int = 70, fractional_usd: bool = False) -> float | None:
    """Capital (USD) más chico, a partir de `start_usd` y en pasos de ~12 %, con el que la lista de compra con títulos
    enteros ya cumple los límites por mercado y el peso máximo por activo. None si ni subiendo el capital ~2,000 veces."""
    cap = max(float(start_usd), 1.0)
    for _ in range(max_steps):
        bl = buy_list(weights, prices, cap, fx, mkt, whole_shares=True, fees=fees, limits=limits, max_w=max_w,
                      fractional_usd=fractional_usd)
        ok = bl.dropna(subset=["Precio"]) if len(bl) else bl
        if len(ok) and not realized_check(ok, mkt, limits, max_w)[1]:
            return cap
        cap *= step
    return None


def realized_check(bl: pd.DataFrame, mkt: dict[str, str], limits: dict[str, tuple[float, float]], max_w: float,
                   tol: float = 2e-3) -> tuple[dict[str, float], list[str]]:
    """Pesos REALES de la lista de compra (monto comprado de cada activo / total comprado) y qué límites se rompen.
    Con títulos enteros el redondeo mueve los pesos: aquí se comprueba que los límites por mercado y el peso máximo
    por activo se sigan cumpliendo de verdad en lo que se va a comprar, no solo en los pesos teóricos."""
    ok = bl.dropna(subset=["Precio"]) if len(bl) else bl
    tot = float(ok["Monto MXN"].sum()) if len(ok) else 0.0
    if tot <= 0:
        return {}, ["Con este capital no alcanza para comprar ningún título."]
    rw = {r["Ticker"]: float(r["Monto MXN"]) / tot for _, r in ok.iterrows()}
    msgs = limit_violations(rw, mkt, limits, tol)
    msgs += [f"{t} pesa {w:.1%} (máximo por activo {max_w:.0%})" for t, w in sorted(rw.items(), key=lambda kv: -kv[1])
             if w > max_w + tol]
    return rw, msgs


def simulate_plan(weights: dict[str, float], prices: dict, cap_mxn: float, fx: float, mkt: dict[str, str],
                  limits: dict, max_w: float, whole: bool = True, fractional_usd: bool = True,
                  fees: dict | None = None) -> dict:
    """Qué se compraría con `cap_mxn`: la lista (`buy_list`) más lo que importa para decidir si el plan sirve: cuánto se invierte
    (sin comisiones), cuánto sobra o se va en comisiones, pesos reales y límites que no se cumplen. Sin tocar la red."""
    use_fees = fees is not None and fees_mod.active(fees)
    cap_usd = cap_mxn / fx
    bl = buy_list(weights, prices, cap_usd, fx, mkt, whole_shares=whole, fees=fees if use_fees else None, limits=limits,
                  max_w=max_w, fractional_usd=fractional_usd)
    out: dict = {"bl": bl, "ok": bl.iloc[0:0] if bl.empty else bl.dropna(subset=["Precio"]), "cap_mxn": float(cap_mxn),
                 "use_fees": use_fees, "no_px": [] if bl.empty else bl[bl["Precio"].isna()]["Ticker"].tolist()}
    ok = out["ok"]
    if ok.empty:
        return {**out, "spent_mxn": 0.0, "spent_usd": 0.0, "fee_mxn": 0.0, "fee_usd": 0.0, "left_mxn": float(cap_mxn),
                "left_usd": cap_usd, "left_pct": 1.0, "invested_mxn": 0.0, "rw": {}, "n_buy": 0,
                "rmsgs": ["Con este capital no alcanza para comprar ningún título."]}
    if use_fees:
        spent_usd, spent_mxn = float(ok["Total USD"].sum()), float(ok["Total MXN"].sum())
        fee_usd, fee_mxn = float(ok["Comisión USD"].sum()), float(ok["Comisión MXN"].sum())
    else:
        spent_usd, spent_mxn = float(ok["Monto USD"].sum()), float(ok["Monto MXN"].sum())
        fee_usd = fee_mxn = 0.0
    rw, rmsgs = realized_check(ok, mkt, limits, max_w)
    left = max(cap_mxn - spent_mxn, 0.0)
    return {**out, "spent_mxn": spent_mxn, "spent_usd": spent_usd, "fee_mxn": fee_mxn, "fee_usd": fee_usd, "left_mxn": left,
            "left_usd": max(cap_usd - spent_usd, 0.0), "left_pct": left / cap_mxn if cap_mxn > 0 else 0.0,
            "invested_mxn": float(ok["Monto MXN"].sum()), "rw": rw, "rmsgs": rmsgs, "n_buy": int((ok["Títulos"] > 0).sum())}


def prices_from_px(px_mxn: pd.Series, fx: float, tickers: list[str]) -> dict:
    """Precio de un título de cada activo con el último dato de `px_mxn` (en pesos): `price_native` en su moneda y `price` en USD,
    con el formato que espera `buy_list`. Sirve para planear sin descargar precios actuales."""
    out = {}
    for t in tickers:
        v = px_mxn.get(t)
        if v is None or not np.isfinite(v) or v <= 0:
            continue
        out[t] = {"price": float(v) / fx, "price_native": float(v) if quote_ccy(t) == "MXN" else float(v) / fx}
    return out


# ─────────────────────────────────────────────────────────────
# ACTIVOS QUE CASI NO COTIZAN (su riesgo medido no es real)
# ─────────────────────────────────────────────────────────────

STALE_MAX_FLAT = 0.5      # más de la mitad de los días con el mismo precio
STALE_MAX_RUN = 15        # o ~3 semanas seguidas sin cambiar (los feriados duran 1–5 días)


def native_prices(px_mxn: pd.DataFrame, fx: pd.Series) -> pd.DataFrame:
    """Inverso de `to_mxn`: precios en la moneda en que cotiza cada activo (para ver si el PRECIO cambió, sin
    que el tipo de cambio de cada día lo disfrace)."""
    out = px_mxn.copy()
    fx_a = fx.reindex(fx.index.union(out.index)).ffill().bfill().reindex(out.index)
    for c in out.columns:
        if not is_mxn_ticker(c):
            out[c] = out[c] / fx_a
    return out


def stale_assets(px_mxn: pd.DataFrame, fx: pd.Series, max_flat: float = STALE_MAX_FLAT,
                 max_run: int = STALE_MAX_RUN, min_obs: int = 60) -> dict[str, str]:
    """{ticker: motivo} de los activos cuyo precio casi no se mueve porque casi no se opera (típico de algunas
    FIBRAs y emisoras ilíquidas, o de un ticker que ya no cotiza y se rellena con el último precio). Su volatilidad y su
    correlación medidas son falsas (parecen seguros y sin relación con nada) y el optimizador los premia; además un
    solo dato malo después de semanas sin cambios se ve como un salto enorme."""
    nat = native_prices(px_mxn, fx)
    r = nat.pct_change(fill_method=None)
    out: dict[str, str] = {}
    for c in nat.columns:
        x = r[c].dropna()
        if len(x) < min_obs:
            continue
        flat = (x.abs() < 1e-9).values
        frac = float(flat.mean())
        run = 0
        for v in flat[::-1]:
            if not v:
                break
            run += 1
        if frac > max_flat:
            out[c] = f"el precio no cambió en {frac:.0%} de los días (casi no cotiza): su riesgo y su correlación no se pueden medir"
        elif run > max_run:
            out[c] = f"su precio no cambia desde hace {run} días (sin cotización reciente)"
    return out


# ─────────────────────────────────────────────────────────────
# AJUSTES GUARDADOS CON EL PORTAFOLIO (los usa Rebalanceo)
# ─────────────────────────────────────────────────────────────

def make_build_settings(*, profile: str, alloc_pct: dict, mkt: dict[str, str], strategy: str, max_w: float,
                        max_assets: int, years: int, n_clusters: int, max_cluster_w: float, cetes: float,
                        cetes_source: str, gbm_enabled: bool, gbm_rule: dict, built_at: str,
                        bench: str | None = None, extra: dict | None = None, fees: dict | None = None,
                        est_mu: dict | None = None, est_date: str | None = None) -> dict:
    """Ajustes con que se construyó un portafolio. Se guardan en su JSON para que Rebalanceo optimice igual:
    en pesos (`opt_currency`), con CETES como tasa libre de riesgo, los mismos límites por mercado y la regla GBM."""
    limits = market_limits(alloc_pct)
    return {
        "version": 1, "opt_currency": "MXN", "profile": profile, "alloc_pct": dict(alloc_pct),
        "market_limits": {m: [float(lo), float(hi)] for m, (lo, hi) in limits.items()},
        "markets": dict(mkt), "strategy": strategy, "max_w": float(max_w), "max_assets": int(max_assets),
        "years": int(years), "n_clusters": int(n_clusters), "max_cluster_w": float(max_cluster_w),
        "cetes": float(cetes), "cetes_source": cetes_source, "rf": float(cetes),
        "gbm": {"enabled": bool(gbm_enabled), "rule": {t: [k, float(v)] for t, (k, v) in gbm_rule.items()}},
        "built_at": built_at,
        # Ajustes de la segunda ronda (opcionales: un portafolio guardado antes no los tiene y se comporta igual)
        **({"bench": bench} if bench else {}), **({"extra": extra} if extra else {}), **({"fees": fees} if fees else {}),
        # Rendimiento esperado por análisis con que se eligió/ponderó (solo si el usuario activó «Usar estas estimaciones»)
        **({"est_mu": {t: float(v) for t, v in est_mu.items()}, "est_date": est_date} if est_mu else {}),
    }


def group_limits_from_settings(bs: dict | None, tickers: list[str]) -> dict | None:
    """Límites por mercado guardados → formato de `optimize_to_target_weights(group_limits=...)` para esos tickers."""
    if not bs or not bs.get("market_limits"):
        return None
    lims = {m: (float(v[0]), float(v[1])) for m, v in bs["market_limits"].items()}
    mk = bs.get("markets", {})
    groups = {t: mk[t] for t in tickers if mk.get(t) in lims}
    return {"groups": groups, "limits": lims} if groups else None


def mu_overrides_from_settings(bs: dict | None, tickers: list[str]) -> dict | None:
    """Retornos fijos de los fondos GBM (con la tasa CETES guardada) para esos tickers; None si la regla está apagada."""
    g = (bs or {}).get("gbm") or {}
    out: dict[str, float] = {}
    est = (bs or {}).get("est_mu") or {}
    for t in tickers:                      # estimaciones por análisis con que se construyó (si se usaron); lo declarado GBM manda
        if t in est:
            out[t] = float(est[t])
    if g.get("enabled"):
        rule = {t: (v[0], float(v[1])) for t, v in (g.get("rule") or {}).items()}
        out.update(fixed_return_overrides(float(bs["cetes"]), rule, tickers))
    return out or None
