"""Universo de inversión por mercado, perfiles de asignación y selección de los mejores activos.

Base: el universo y los perfiles de `Bueno.py`, depurados (ver STALE) y con selección propia: en cada mercado se
eligen los mejores N en proporción a su peso. Todo lo que no necesita Yahoo son funciones puras (se pueden probar
sin red). La moneda de CADA activo es la de su ticker: los .MX cotizan y se compran en pesos; el resto (acciones y
ETFs de EE. UU., REITs, ETFs cripto) en dólares. Para comparar activos entre sí se llevan todos a pesos internamente
(`mxn_price_frame`), pero un ticker de EE. UU. nunca se cambia por su versión .MX.
"""

from __future__ import annotations

import math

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
    corr = rets.corr().abs()
    div = _z(-corr.mean())
    n = len(px)
    mom12 = px.pct_change(252).iloc[-1] if n > 252 else pd.Series(0.0, index=px.columns)
    mom3 = px.pct_change(63).iloc[-1] if n > 63 else pd.Series(0.0, index=px.columns)
    w = min(200, n)
    ma = px.iloc[-1] / px.rolling(w).mean().iloc[-1] - 1.0 if w > 0 else pd.Series(0.0, index=px.columns)
    mom = _z(mom12) + _z(mom3) + _z(ma)
    return pd.DataFrame({"risk": risk, "diversification": div, "momentum": mom, "total": risk + div + mom})


def select_best(prices: pd.DataFrame, alloc_pct: dict[str, float], max_assets: int, max_w: float,
                mkt: dict[str, str], min_obs: int = 120) -> dict:
    """Elige los mejores activos de cada mercado en proporción a su peso.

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
    selected: list[str] = []
    by_market: dict[str, list[str]] = {}
    for m, n in n_by_m.items():
        cands = [c for c in valid_cols if mkt.get(c) == m]
        top = scores.loc[cands, "total"].sort_values(ascending=False).head(n).index.tolist()
        by_market[m] = top
        selected += top
    return {"selected": selected, "by_market": by_market, "scores": scores, "dropped": dropped,
            "messages": messages}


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
             fees: dict | None = None) -> pd.DataFrame:
    """Lista de compra. `prices` = salida de fetch_live_prices: para .MX se usa `price_native` (pesos) y para el
    resto `price` (dólares). Cada fila va en la moneda en que se compra el activo; además trae el monto en USD y
    en MXN. Columnas: Ticker, Mercado, Peso, Moneda, Precio, Títulos, Monto, Monto USD, Monto MXN.

    Con `fees` (ver `pmgr.fees`): el presupuesto de cada activo incluye su comisión, así que monto + comisión nunca
    pasa de lo que le toca y el total nunca pasa del capital. Agrega: Comisión (en su moneda), Comisión %, Total
    orden, Total USD, Total MXN, Comisión USD, Comisión MXN y Aviso. Sin `fees` (o todo en cero) sale igual que antes."""
    use_fees = fees is not None and fees_mod.active(fees)
    fz = fees_mod.normalize(fees) if use_fees else None
    rows = []
    for t, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        if w < min_weight:
            continue
        info = prices.get(t, {}) or {}
        ccy = quote_ccy(t)
        px = float(info.get("price_native" if ccy == "MXN" else "price", 0.0) or 0.0)
        target_usd = capital_usd * w
        target_native = target_usd * fx if ccy == "MXN" else target_usd
        if px <= 0:
            rows.append({"Ticker": t, "Mercado": MARKET_LABELS.get(mkt.get(t, ""), mkt.get(t, "")), "Peso": w,
                         "Moneda": ccy, "Precio": np.nan, "Títulos": np.nan, "Monto": np.nan,
                         "Monto USD": np.nan, "Monto MXN": np.nan})
            continue
        sched = fees_mod.schedule_for(t, fz) if use_fees else None
        budget = fees_mod.max_amount_for_budget(target_native, sched) if use_fees else target_native
        sh = math.floor(budget / px + 1e-9) if whole_shares else (fees_mod.floor_to(budget / px, 6) if use_fees else round(budget / px, 6))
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
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# AJUSTES GUARDADOS CON EL PORTAFOLIO (los usa Rebalanceo)
# ─────────────────────────────────────────────────────────────

def make_build_settings(*, profile: str, alloc_pct: dict, mkt: dict[str, str], strategy: str, max_w: float,
                        max_assets: int, years: int, n_clusters: int, max_cluster_w: float, cetes: float,
                        cetes_source: str, gbm_enabled: bool, gbm_rule: dict, built_at: str,
                        bench: str | None = None, extra: dict | None = None, fees: dict | None = None) -> dict:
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
    if not g.get("enabled"):
        return None
    rule = {t: (v[0], float(v[1])) for t, v in (g.get("rule") or {}).items()}
    out = fixed_return_overrides(float(bs["cetes"]), rule, tickers)
    return out or None
