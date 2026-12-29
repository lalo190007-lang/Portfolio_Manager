"""Optimización de portafolio y motor de rebalanceo."""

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
    rsi_wilder,
)
from pmgr.config import (
    TRADING_DAYS,
)
from pmgr.data import (
    fetch_history,
)
from pmgr.engine import (
    all_tickers,
)


# ─────────────────────────────────────────────────────────────
# MOTOR DE REBALANCEO  (la lógica correcta y transparente)
# ─────────────────────────────────────────────────────────────

def calculate_rebalance(
    holdings: pd.DataFrame,
    target_weights: dict,
    prices: dict,
    new_capital: float = 0.0,
    mode: str = "active",
    min_trade_usd: float = 5.0,
    commission_per_trade: float = 0.0,
    drift_threshold: float = 0.0,   # no operar si |drift| < este valor (ej. 0.02 = 2%)
    fee_fn=None,                    # opcional: fee_fn(ticker, monto_usd) → comisión en USD (reemplaza la comisión fija)
) -> dict:
    """
    Calcula el rebalanceo. Retorna trades con razón por operación y detección de swaps.
    """
    result = {
        "ok": False, "error": None,
        "nav": 0.0, "total_capital": 0.0,
        "current_weights": {}, "target_weights": target_weights,
        "trades": [], "swap_pairs": [],
        "buys_total": 0.0, "sells_total": 0.0,
        "turnover": 0.0, "estimated_commissions": 0.0,
    }

    # ── 1. Valores actuales ───────────────────────────────────────────
    position_values: dict[str, float] = {}
    for _, row in holdings.iterrows():
        ticker = str(row.get("Ticker", "")).strip()
        shares = float(row.get("Shares", 0))
        price  = float(prices.get(ticker, {}).get("price", 0))
        if ticker and price > 0:
            position_values[ticker] = shares * price

    nav = sum(position_values.values())
    total_capital = nav + new_capital
    result["nav"] = nav
    result["total_capital"] = total_capital

    if total_capital <= 0:
        result["error"] = "Capital total es cero. Agrega posiciones o capital nuevo."
        return result

    # ── 2. Pesos actuales ─────────────────────────────────────────────
    current_weights = {t: v / nav for t, v in position_values.items()} if nav > 0 else {}
    result["current_weights"] = current_weights

    # ── 3. Validar y normalizar pesos objetivo ────────────────────────
    tw_sum = sum(target_weights.values())
    if abs(tw_sum - 1.0) > 0.02:
        result["error"] = f"Los pesos objetivo suman {tw_sum:.2%}, deben sumar 100%."
        return result
    target_weights = {t: w / tw_sum for t, w in target_weights.items()}

    # ── 4. Calcular deltas y acciones ─────────────────────────────────
    all_tickers = set(list(position_values.keys()) + list(target_weights.keys()))
    trades = []

    for ticker in sorted(all_tickers):
        current_val   = position_values.get(ticker, 0.0)
        curr_w        = current_weights.get(ticker, 0.0)
        target_weight = target_weights.get(ticker, 0.0)
        target_val    = target_weight * total_capital
        delta_val     = target_val - current_val
        drift         = target_weight - curr_w
        price         = float(prices.get(ticker, {}).get("price", 0))
        is_existing   = ticker in position_values

        # Modo pasivo: no vender
        if mode == "passive" and delta_val < 0:
            delta_val     = 0.0
            target_val    = current_val
            target_weight = current_val / total_capital if total_capital > 0 else 0

        # Umbral de drift: no operar si el drift es pequeño en posiciones existentes
        below_threshold = (drift_threshold > 0 and is_existing
                           and abs(drift) < drift_threshold and target_weight > 0.001)

        if below_threshold:
            action = "HOLD"
            delta_val = 0.0
        elif delta_val > min_trade_usd:
            action = "BUY"
        elif delta_val < -min_trade_usd:
            action = "SELL"
        else:
            action = "HOLD"

        # Razón por operación — explica la decisión
        if action == "BUY":
            if not is_existing:
                reason = f"Posición nueva · target {target_weight:.1%}"
            elif new_capital > 0 and delta_val <= new_capital * 1.05:
                reason = f"Subponderado {abs(drift):.1%} · {curr_w:.1%} → {target_weight:.1%} (capital nuevo)"
            else:
                reason = f"Subponderado {abs(drift):.1%} · {curr_w:.1%} → {target_weight:.1%}"
        elif action == "SELL":
            if target_weight < 0.005:
                reason = "Liquidar posición · target 0%"
            else:
                reason = f"Sobreponderado {abs(drift):.1%} · {curr_w:.1%} → {target_weight:.1%}"
        else:
            if below_threshold:
                reason = f"Drift {drift:+.1%} < umbral {drift_threshold:.1%} · sin cambio"
            elif abs(delta_val) < min_trade_usd:
                reason = f"Delta ${abs(delta_val):.0f} < mínimo ${min_trade_usd:.0f}"
            else:
                reason = f"En rango · drift {drift:+.1%}"

        shares_to_trade = delta_val / price if price > 0 else 0.0
        trades.append({
            "Ticker":        ticker,
            "Precio":        price,
            "Peso Actual":   curr_w,
            "Peso Objetivo": target_weight,
            "Drift":         drift,
            "Val. Actual":   current_val,
            "Val. Objetivo": target_val,
            "Delta USD":     delta_val,
            "Acciones":      shares_to_trade,
            "Acción":        action,
            "Razón":         reason,
        })

    # Modo pasivo: no hay ventas que financien, así que las compras no pueden
    # superar el capital nuevo → repartirlo proporcional a lo que falta en cada activo.
    if mode == "passive":
        buy_need = sum(t["Delta USD"] for t in trades if t["Acción"] == "BUY")

        def _cost(sc: float) -> float:
            return sum(t["Delta USD"] * sc + (fee_fn(t["Ticker"], t["Delta USD"] * sc) if fee_fn else 0.0)
                       for t in trades if t["Acción"] == "BUY")
        if buy_need > 0 and _cost(1.0) > new_capital + 0.01:
            if fee_fn:                       # con comisiones: la mayor escala cuyo costo (compras + comisiones) cabe en el capital
                lo_s, hi_s = 0.0, 1.0
                for _ in range(40):
                    mid = (lo_s + hi_s) / 2
                    lo_s, hi_s = (mid, hi_s) if _cost(mid) <= new_capital else (lo_s, mid)
                scale = lo_s
            else:
                scale = new_capital / buy_need if buy_need > 0 else 0.0
            for t in trades:
                if t["Acción"] != "BUY":
                    continue
                full = t["Delta USD"]
                t["Delta USD"] = full * scale
                t["Acciones"]  = t["Delta USD"] / t["Precio"] if t["Precio"] > 0 else 0.0
                if t["Delta USD"] < min_trade_usd:
                    t["Acción"] = "HOLD"
                    t["Razón"]  = (f"Sin capital suficiente · requería ${full:,.0f}"
                                   if new_capital > 0 else "Modo pasivo sin capital nuevo")
                    t["Delta USD"] = 0.0
                    t["Acciones"]  = 0.0
                else:
                    t["Razón"] += f" · {scale:.0%} de lo necesario (capital limitado)"

    # Con comisiones guardadas (modo «comprar y vender»): el efectivo necesario = compras + comisiones − ventas no puede pasar
    # del dinero nuevo. Si pasa, se achican las compras por igual hasta que quepa (las ventas no cambian).
    if fee_fn and mode != "passive":
        def _need(sc: float) -> float:
            buys_ = sum(t["Delta USD"] * sc + fee_fn(t["Ticker"], t["Delta USD"] * sc) for t in trades if t["Acción"] == "BUY")
            sells_ = sum(-t["Delta USD"] - fee_fn(t["Ticker"], -t["Delta USD"]) for t in trades if t["Acción"] == "SELL")
            return buys_ - sells_
        if any(t["Acción"] == "BUY" for t in trades) and _need(1.0) > new_capital + 0.01:
            lo_s, hi_s = 0.0, 1.0
            for _ in range(40):
                mid = (lo_s + hi_s) / 2
                lo_s, hi_s = (mid, hi_s) if _need(mid) <= new_capital else (lo_s, mid)
            for t in trades:
                if t["Acción"] != "BUY":
                    continue
                full = t["Delta USD"]
                t["Delta USD"] = full * lo_s
                t["Acciones"] = t["Delta USD"] / t["Precio"] if t["Precio"] > 0 else 0.0
                if t["Delta USD"] < min_trade_usd:
                    t["Acción"], t["Delta USD"], t["Acciones"] = "HOLD", 0.0, 0.0
                    t["Razón"] = f"Sin capital suficiente tras comisiones · requería ${full:,.0f}"
                else:
                    t["Razón"] += f" · {lo_s:.1%} de lo necesario (comisiones incluidas en el capital)"

    # Ordenar: ventas → compras → holds (dentro de cada grupo, mayor monto primero)
    _order = {"SELL": 0, "BUY": 1, "HOLD": 2}
    trades.sort(key=lambda x: (_order.get(x["Acción"], 2), -abs(x["Delta USD"])))
    result["trades"] = trades

    # ── 5. Detectar pares de swap (venta financia compra) ────────────
    sells_list = [(t["Ticker"], abs(t["Delta USD"])) for t in trades if t["Acción"] == "SELL"]
    buys_list  = [(t["Ticker"], t["Delta USD"])       for t in trades if t["Acción"] == "BUY"]
    used_s, used_b = set(), set()
    swap_pairs = []
    for s_t, s_amt in sorted(sells_list, key=lambda x: -x[1]):
        if s_t in used_s: continue
        for b_t, b_amt in sorted(buys_list, key=lambda x: -x[1]):
            if b_t in used_b: continue
            if s_amt == 0 or b_amt == 0: continue
            match_ratio = min(s_amt, b_amt) / max(s_amt, b_amt)
            if match_ratio >= 0.30:
                swap_pairs.append({
                    "sell": s_t, "buy": b_t,
                    "sell_usd": s_amt, "buy_usd": b_amt,
                    "match": match_ratio,
                })
                used_s.add(s_t); used_b.add(b_t)
                break
    result["swap_pairs"] = swap_pairs

    # ── 6. Métricas ───────────────────────────────────────────────────
    buys_tot  = sum(t["Delta USD"]       for t in trades if t["Acción"] == "BUY")
    sells_tot = abs(sum(t["Delta USD"]   for t in trades if t["Acción"] == "SELL"))
    n_trades  = sum(1                    for t in trades if t["Acción"] != "HOLD")
    result["buys_total"]             = buys_tot
    result["sells_total"]            = sells_tot
    result["turnover"]               = sells_tot / nav if nav > 0 else 0.0
    result["estimated_commissions"]  = (
        sum(fee_fn(t["Ticker"], abs(t["Delta USD"])) for t in trades if t["Acción"] != "HOLD")
        if fee_fn else n_trades * commission_per_trade)
    result["n_trades"]               = n_trades
    result["ok"] = True
    return result


# ─────────────────────────────────────────────────────────────
# MOTOR DE OPTIMIZACIÓN (MPT) — ESTRATEGIAS
# ─────────────────────────────────────────────────────────────

from scipy.optimize import minimize as _sp_minimize


STRATEGIES = ["SmartCluster", "MinVar", "MaxReturn", "ERC"]


def _portfolio_stats(w, mu, cov, rf):
    ret = float(np.dot(w, mu))
    vol = float(np.sqrt(w @ cov @ w))
    sharpe = (ret - rf) / vol if vol > 1e-9 else 0.0
    return ret, vol, sharpe


def _get_cluster_constraints(tickers: list[str], mu: np.ndarray, vol: np.ndarray,
                              returns_df: pd.DataFrame,
                              n_clusters: int = 4, max_cluster_w: float = 0.40) -> tuple:
    """
    Agrupa activos usando clustering jerárquico (complete linkage) sobre la
    MATRIZ DE CORRELACIONES, con rebalanceo forzado de clusters para evitar
    que un solo cluster absorba la mayoría de activos.

    Garantías:
      · Ningún cluster tiene más de ceil(n / n_clusters * 1.5) activos
      · Si un cluster queda vacío, se redistribuyen los excedentes
    """
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance  import squareform

    n = len(tickers)
    # Ajustar n_clusters: máximo n//2, mínimo 2
    n_clusters = min(n_clusters, max(2, n // 2))

    # ── 1. Distancia de correlación ────────────────────────────
    corr = returns_df[tickers].corr().fillna(0).values
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    dist_matrix = np.sqrt(np.clip((1 - corr) / 2, 0.0, 1.0))
    np.fill_diagonal(dist_matrix, 0.0)

    condensed = squareform(dist_matrix, checks=False)

    # ── 2. Complete linkage: más balanceado que Ward para stocks ─
    Z         = linkage(condensed, method="complete")
    labels_raw = fcluster(Z, t=n_clusters, criterion="maxclust") - 1  # 0-indexed
    labels    = labels_raw.astype(int)

    # ── 3. Rebalancear: evitar clusters con > max_per_cluster ──
    # Máximo permitido por cluster = ceil(n / n_clusters) + 1
    import math
    max_per = math.ceil(n / n_clusters) + 1
    assignment = list(labels)

    for k in range(n_clusters):
        members = [i for i, lbl in enumerate(assignment) if lbl == k]
        while len(members) > max_per:
            # Mover el miembro más alejado del centroide del cluster
            # (el que tiene mayor distancia promedio con los otros del cluster)
            avg_dists = []
            for i in members:
                others = [j for j in members if j != i]
                avg_d = np.mean([dist_matrix[i, j] for j in others]) if others else 0
                avg_dists.append((avg_d, i))
            avg_dists.sort(reverse=True)  # más alejado primero
            orphan = avg_dists[0][1]

            # Asignar al cluster más cercano que tenga espacio
            best_k, best_d = None, np.inf
            for kk in range(n_clusters):
                if kk == k: continue
                kk_members = [i for i, lbl in enumerate(assignment) if lbl == kk]
                if len(kk_members) >= max_per: continue
                # Distancia promedio al cluster candidato
                if kk_members:
                    d = np.mean([dist_matrix[orphan, j] for j in kk_members])
                else:
                    d = 0.0
                if d < best_d:
                    best_d, best_k = d, kk

            if best_k is not None:
                assignment[orphan] = best_k
                members = [i for i, lbl in enumerate(assignment) if lbl == k]
            else:
                break  # no hay espacio en ningún otro cluster

    labels = np.array(assignment, dtype=int)

    # ── 4. Construir restricciones ─────────────────────────────
    constraints = []
    for k in range(n_clusters):
        idx_k = [i for i, lbl in enumerate(labels) if lbl == k]
        if not idx_k:
            continue
        def cluster_ineq(w, idxs=idx_k, limit=max_cluster_w):
            return limit - np.sum(w[idxs])
        constraints.append({"type": "ineq", "fun": cluster_ineq})

    return constraints, labels


def _project_to_bounds(w, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Lleva un vector de pesos al conjunto factible: dentro de [lo, hi] y sumando 1."""
    w = np.clip(np.asarray(w, dtype=float), lo, hi)
    if w.sum() <= 0:
        w = np.clip(np.repeat(1.0 / len(w), len(w)), lo, hi)
    for _ in range(100):
        diff = 1.0 - w.sum()
        if abs(diff) < 1e-10:
            break
        free = (w < hi - 1e-12) if diff > 0 else (w > lo + 1e-12)
        if not free.any():
            break
        w[free] += diff / free.sum()
        w = np.clip(w, lo, hi)
    return w


def _run_optimization(mu: np.ndarray, cov: np.ndarray, returns_df: pd.DataFrame,
                      rf: float, strategy: str, max_w: float,
                      extra_constraints: list[dict] | None = None,
                      bounds: list[tuple] | None = None,
                      w_ref: np.ndarray | None = None,
                      stability: float = 0.0,
                      extra_starts: list | None = None) -> np.ndarray:
    """
    extra_starts: puntos de partida adicionales (ya factibles), p. ej. con límites por grupo.
    w_ref / stability: ancla al portafolio actual. El objetivo se mide relativo a
    su valor con los pesos actuales y se le suma stability × rotación, de modo
    que un cambio solo se propone si la mejora lo justifica (con stability=1,
    mover 10% del portafolio exige ~10% de mejora). Sin ancla el optimizador
    parte de cero en cada corrida y lo que compró un mes lo vende al siguiente
    por diferencias mínimas en las estimaciones.
    """
    n   = len(mu)
    if bounds is None:
        bounds = [(0.0, max_w)] * n
    eq_sum  = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    constrs = [eq_sum] + (extra_constraints or [])

    # base(w): objetivo clásico de cada estrategia.
    # anchored(w): el mismo objetivo en unidades fijas (Sharpe, volatilidad, …) que NO
    # dependen del portafolio actual; `unit` es cuánta mejora exige cada 100% de
    # rotación con stability=1. Con unidades relativas al portafolio actual el
    # ajuste se hacía "a plazos": un poco cada mes en la misma dirección.
    eq_w = np.repeat(1 / n, n)
    if strategy in ("MaxSharpe", "SmartCluster"):
        # SmartCluster es MaxSharpe con tope por grupo (restricciones externas)
        def base(w):
            r, v, _ = _portfolio_stats(w, mu, cov, rf)
            return -(r - rf) / v if v > 1e-9 else 1e9
        anchored, unit = base, 1.0                       # 10% de rotación ↔ 0.10 de Sharpe
    elif strategy == "MinVar":
        def base(w): return float(w @ cov @ w)
        def anchored(w): return float(np.sqrt(w @ cov @ w + 1e-14))
        unit = 0.25 * float(np.sqrt(eq_w @ cov @ eq_w))  # ↔ 2.5% de la vol. de referencia
    elif strategy == "MaxReturn":
        def base(w): return -float(np.dot(w, mu))
        anchored, unit = base, 0.25 * max(float(np.mean(np.abs(mu))), 0.02)
    elif strategy == "ERC":
        def base(w):
            pv = float(w @ cov @ w)
            rc = w * (cov @ w)
            return np.sum((rc - pv / n) ** 2)
        def anchored(w):                                 # dispersión de aportes al riesgo
            pv = float(w @ cov @ w)
            rc = w * (cov @ w) / max(pv, 1e-14)
            return float(np.sqrt(np.sum((rc - 1 / n) ** 2) + 1e-14))
        unit = 0.10
    else:
        return eq_w

    lo_arr = np.array([b[0] for b in bounds])
    hi_arr = np.array([b[1] for b in bounds])
    starts = [_project_to_bounds(eq_w, lo_arr, hi_arr)]
    for s_extra in (extra_starts or []):
        starts.append(np.clip(np.asarray(s_extra, dtype=float), lo_arr, hi_arr))
    obj = base
    if w_ref is not None and float(np.sum(w_ref)) > 0:
        ref = np.asarray(w_ref, dtype=float)
        starts.insert(0, _project_to_bounds(ref, lo_arr, hi_arr))
        if stability > 0:
            def obj(w):
                turnover = 0.5 * np.sum(np.sqrt((w - ref) ** 2 + 1e-10))
                return anchored(w) + stability * unit * turnover

    def _feasible(w) -> bool:
        return all(c["fun"](w) >= -1e-6 for c in constrs if c["type"] == "ineq")

    best, best_val = None, np.inf
    for s0 in starts:
        res = _sp_minimize(obj, s0, method="SLSQP", bounds=bounds, constraints=constrs,
                           options={"maxiter": 1000, "ftol": 1e-10})
        cand = _project_to_bounds(res.x if np.all(np.isfinite(res.x)) else s0, lo_arr, hi_arr)
        val = obj(cand) + (0.0 if _feasible(cand) else 1e6)
        if val < best_val:
            best, best_val = cand, val
    return best


def apply_mu_overrides(mu: np.ndarray, tickers: list[str], overrides: dict | None) -> np.ndarray:
    """Fija el retorno esperado de ciertos activos (p. ej. fondos de deuda GBM ligados a CETES).
    Se aplica DESPUÉS de cualquier estimación/ajuste (shrinkage y tope), así que lo declarado manda."""
    if not overrides:
        return mu
    out = np.array(mu, dtype=float, copy=True)
    for i, t in enumerate(tickers):
        if t in overrides:
            out[i] = float(overrides[t])
    return out


def _group_constraints(tkrs: list[str], group_limits: dict | None, bds: list[tuple]):
    """Restricciones de suma por grupo (mercado) → (lista de restricciones, índices por grupo, arranque factible).
    group_limits = {"groups": {ticker: grupo}, "limits": {grupo: (mín, máx)}}."""
    if not group_limits:
        return [], {}, None
    groups, limits = group_limits.get("groups", {}), group_limits.get("limits", {})
    idx_by_g: dict = {}
    for i, t in enumerate(tkrs):
        g = groups.get(t)
        if g in limits:
            idx_by_g.setdefault(g, []).append(i)
    cons = []
    start = np.zeros(len(tkrs))
    for g, idx in idx_by_g.items():
        mn, mx = limits[g]
        if mn > 0:
            cons.append({"type": "ineq", "fun": (lambda w, ix=idx, lo=mn: np.sum(w[ix]) - lo)})
        if mx < 1:
            cons.append({"type": "ineq", "fun": (lambda w, ix=idx, hi=mx: hi - np.sum(w[ix]))})
        mid = 0.5 * (mn + mx)                       # arranque: el objetivo del grupo repartido en partes iguales
        for i in idx:
            start[i] = min(mid / len(idx), bds[i][1])
    ungrouped = [i for i in range(len(tkrs)) if not any(i in v for v in idx_by_g.values())]
    if ungrouped:
        left = max(0.0, 1.0 - start.sum())
        for i in ungrouped:
            start[i] = left / len(ungrouped)
    return cons, idx_by_g, start


def _extra_limit_parts(tkrs: list[str], extra: dict | None, bds: list[tuple], cov: np.ndarray):
    """Ajustes opcionales de Construir → (cotas modificadas, restricciones).
    extra = {"min_w": peso mínimo por activo, "fixed": {ticker: peso fijo}, "groups": [{"groups","limits"}, …]
    (p. ej. tope por sector), "linear": [{"coef": {ticker: c}, "min": x, "max": y}, …] (beta, dividendo),
    "max_vol": volatilidad anual máxima del portafolio}. Con extra=None no cambia nada (Rebalanceo)."""
    if not extra:
        return bds, []
    bds = list(bds)
    fixed = extra.get("fixed") or {}
    min_w = float(extra.get("min_w") or 0.0)
    for i, t in enumerate(tkrs):
        lo, hi = bds[i]
        if t in fixed:
            bds[i] = (float(fixed[t]), float(fixed[t]))
            continue
        if min_w > 0:
            lo = max(lo, min_w)
            hi = max(hi, lo)
        bds[i] = (lo, hi)
    cons: list[dict] = []
    for gl in extra.get("groups") or []:
        c, _, _ = _group_constraints(tkrs, gl, bds)
        cons += c
    for lin in extra.get("linear") or []:
        a = np.array([float(lin["coef"].get(t, 0.0)) for t in tkrs])
        if lin.get("min") is not None:
            cons.append({"type": "ineq", "fun": (lambda w, a=a, lo=float(lin["min"]): float(a @ w) - lo)})
        if lin.get("max") is not None:
            cons.append({"type": "ineq", "fun": (lambda w, a=a, hi=float(lin["max"]): hi - float(a @ w))})
    mv = extra.get("max_vol")
    if mv:
        cons.append({"type": "ineq", "fun": (lambda w, m2=float(mv) ** 2: m2 - float(w @ cov @ w))})
    return bds, cons


def optimize_to_target_weights(tickers: list[str], returns_df: pd.DataFrame,
                                rf: float, strategy: str, max_w: float,
                                n_clusters: int = 4,
                                max_cluster_w: float = 0.40,
                                locked_tickers: list[str] | None = None,
                                min_assets: int = 1,
                                max_assets: int | None = None,
                                current_weights: dict | None = None,
                                stability: float = 0.0,
                                group_limits: dict | None = None,
                                mu_overrides: dict | None = None,
                                extra_limits: dict | None = None) -> dict[str, float]:
    """
    Corre MPT sobre los tickers dados. Retorna {ticker: weight}.

    group_limits    : (opcional) límites de peso por grupo/mercado:
                      {"groups": {ticker: grupo}, "limits": {grupo: (mín, máx)}}. Si es imposible
                      cumplirlos el resultado los viola y quien llama debe comprobarlo.
    extra_limits    : (opcional, ver `_extra_limit_parts`) peso mínimo, activos fijos, tope por sector, beta/dividendo
                      (lineales) y volatilidad máxima. Si no se pueden cumplir el resultado los viola.
    mu_overrides    : (opcional) {ticker: retorno anual fijo}; se aplica después de _robust_mu.
                      Con ambos en None el comportamiento es el de siempre (Rebalanceo).

    locked_tickers  : nunca bajan de su peso actual (o de un mínimo si son nuevos).
    min_assets      : los primeros N tickers conservan un peso mínimo.
    max_assets      : máximo de activos con peso > 0 (dos pasadas). None = sin límite.
    current_weights : pesos actuales; ancla del optimizador (ver _run_optimization).
    stability       : 0 = ignora el portafolio actual; mayor = cambia menos.
    SmartCluster    : MaxSharpe con tope por grupo de activos correlacionados.
    """
    locked_tickers = [t for t in (locked_tickers or []) if t in tickers]
    cur = current_weights or {}
    rets = returns_df[tickers].dropna(how="all")
    if len(rets) < 30 or len(tickers) < 2:
        eq = 1.0 / len(tickers)
        return {t: eq for t in tickers}

    def _single_pass(tkrs: list[str], rets_df: pd.DataFrame, locked: list[str]):
        """Una pasada de optimización → (pesos, etiquetas de cluster, tickers de la pasada)."""
        r   = rets_df[tkrs].dropna(how="all")
        mu_ = apply_mu_overrides(_robust_mu(r, tkrs), tkrs, mu_overrides)
        cov_= _robust_cov(r, tkrs)
        vol_= np.sqrt(np.diag(cov_))
        n_  = len(tkrs)

        lf   = max(1 / (2 * max(n_, 1)), 0.01)
        e_min = min(max(min_assets, 0), n_)

        bds = []
        for i_, t_ in enumerate(tkrs):
            if t_ in locked:
                # Protegido: su piso es el peso que ya tiene (dentro del optimizador,
                # no como parche posterior, para que el resto se ajuste coherente)
                lo_ = cur.get(t_, 0.0) if cur.get(t_, 0.0) > 0 else lf
            elif i_ < e_min:
                lo_ = lf
            else:
                lo_ = 0.0
            bds.append((lo_, max(max_w, lo_)))

        tlo = sum(b[0] for b in bds)
        if tlo > 0.95:
            sc_ = 0.95 / tlo
            bds = [(lo * sc_, max(hi, lo * sc_)) for lo, hi in bds]

        bds, x_cons = _extra_limit_parts(tkrs, extra_limits, bds, cov_)
        extra_ = list(x_cons)
        clabels_ = None
        g_cons, g_idx, g_start = _group_constraints(tkrs, group_limits, bds)
        extra_ += g_cons
        if strategy == "SmartCluster":
            _, clabels_ = _get_cluster_constraints(
                tkrs, mu_, vol_, r, n_clusters=n_clusters, max_cluster_w=max_cluster_w)
            for k in sorted(set(int(x) for x in clabels_)):
                idx_k = [i for i, lbl in enumerate(clabels_) if int(lbl) == k]
                # Si los pisos del grupo ya superan el tope, el tope se relaja a ese mínimo
                limit = max(max_cluster_w, sum(bds[i][0] for i in idx_k) + 0.01)
                # Un mercado completo dentro de este grupo de correlación aporta su mínimo obligatorio
                if g_idx:
                    forced = sum(group_limits["limits"][g][0] for g, ix in g_idx.items()
                                 if set(ix) <= set(idx_k))
                    limit = max(limit, forced + 0.01)
                extra_.append({"type": "ineq",
                               "fun": (lambda w, idxs=idx_k, lim=limit: lim - np.sum(w[idxs]))})

        ref_ = np.array([cur.get(t_, 0.0) for t_ in tkrs]) if cur else None
        w_ = _run_optimization(mu_, cov_, r.fillna(0), rf, strategy, max_w,
                               bounds=bds, extra_constraints=extra_,
                               w_ref=ref_, stability=stability,
                               extra_starts=[g_start] if g_start is not None else None)
        res_ = {t_: float(w_[i_]) for i_, t_ in enumerate(tkrs)}
        for t_all in tickers:
            res_.setdefault(t_all, 0.0)
        return res_, clabels_, tkrs

    # ── PASADA 1: universo completo ───────────────────────────
    result, cluster_labels, pass_tickers = _single_pass(tickers, rets, locked_tickers)
    dropped: list[str] = []

    # ── PASADA 2 (si max_assets está activo) ─────────────────
    if max_assets is not None:
        locked_set = set(locked_tickers) | set((extra_limits or {}).get("fixed") or {})
        non_zero   = [t for t in tickers if result.get(t, 0) > 0.005]
        if len(non_zero) > max_assets:
            kept = [t for t in tickers if t in locked_set]
            # Preferencia por lo que ya se tiene: un activo nuevo solo desplaza a uno
            # actual si su peso óptimo es claramente mayor (evita entrar/salir cada mes)
            ranked = sorted((t for t in tickers if t not in locked_set),
                            key=lambda t: -(result[t] + (0.03 if cur.get(t, 0) > 0 else 0.0)))
            kept += ranked[:max(0, max_assets - len(kept))]
            kept = [t for t in tickers if t in set(kept)]      # orden original
            if len(kept) >= 2:
                dropped = [t for t in non_zero if t not in kept]
                result, cluster_labels, pass_tickers = _single_pass(kept, rets, locked_tickers)

    # ── Info para visualización / explicación ─────────────────
    st.session_state["opt_dropped_by_limit"] = dropped
    if cluster_labels is not None:
        mu_full  = apply_mu_overrides(_robust_mu(rets, tickers), tickers, mu_overrides)
        vol_full = np.sqrt(np.diag(_robust_cov(rets, tickers)))
        st.session_state["smart_cluster_labels"] = {
            t: int(cluster_labels[i]) for i, t in enumerate(pass_tickers)}
        st.session_state["smart_cluster_mu"]  = {t: float(mu_full[i])  for i, t in enumerate(tickers)}
        st.session_state["smart_cluster_vol"] = {t: float(vol_full[i]) for i, t in enumerate(tickers)}

    return result


def _robust_mu(returns_df: pd.DataFrame, tickers: list[str],
               shrink: float = 0.3, cap: float = 0.60) -> np.ndarray:
    """
    Estimador de retorno esperado robusto para optimización MPT.

    Problemas del estimador naive (mean * 252):
      - Activos con historial corto (SNDK ~1 año) tienen medias infladas
      - Sin shrinkage los extremos dominan la optimización
      - Acciones con run-ups recientes extrapolados dan >90% "esperado"

    Esta función aplica:
      1. Media aritmética anualizada (base)
      2. Shrinkage de James-Stein hacia la media del grupo
         mu_shrunk = (1-k)*mu_individual + k*mu_mean_group
         k=0.3 por defecto: modera sin destruir la señal
      3. Cap simétrico: mu se limita a [-cap, +cap] (default ±60%)
         Para referencia: S&P 500 ha promediado ~10% anual históricamente.
         60% permite capturar growth stocks sin permitir extrapolaciones absurdas.
    """
    rets  = returns_df[tickers].dropna(how="all")
    # Media solo sobre los días con datos (rellenar con 0 los días previos a una
    # IPO subestimaba su retorno y su riesgo)
    mu    = rets.mean().fillna(0).values * TRADING_DAYS

    # James-Stein shrinkage hacia la media del grupo; más fuerte con poca historia:
    # un activo con 3 meses de datos se acerca más al promedio que uno con 3 años.
    n_obs  = rets.notna().sum().values
    k      = np.clip(np.maximum(shrink, 1 - n_obs / TRADING_DAYS), shrink, 0.9)
    mu_bar = mu.mean()
    mu_sh  = (1 - k) * mu + k * mu_bar

    # Cap simétrico
    mu_capped = np.clip(mu_sh, -cap, cap)

    return mu_capped


def _robust_cov(returns_df: pd.DataFrame, tickers: list[str], shrink: float = 0.10) -> np.ndarray:
    """
    Covarianza anualizada usando solo los días en que ambos activos cotizaban
    (sin rellenar con ceros), encogida hacia la diagonal y forzada a ser
    semidefinida positiva para que el optimizador sea estable.
    """
    r   = returns_df[tickers].dropna(how="all")
    cov = r.cov(min_periods=20).values * TRADING_DAYS
    var = np.nan_to_num(np.diag(cov), nan=np.nanmean(np.diag(cov)))
    cov = np.where(np.isnan(cov), 0.0, cov)
    np.fill_diagonal(cov, var)
    cov = (1 - shrink) * cov + shrink * np.diag(var)
    w, v = np.linalg.eigh((cov + cov.T) / 2)
    return (v * np.clip(w, 1e-8, None)) @ v.T


def get_frontier_points(tickers: list[str], returns_df: pd.DataFrame,
                        rf: float, max_w: float, n_pts: int = 400) -> pd.DataFrame:
    """Genera puntos de la frontera eficiente para graficar."""
    rets = returns_df[tickers].dropna(how="all")
    if len(rets) < 30: return pd.DataFrame()
    mu  = _robust_mu(rets, list(rets.columns))
    cov = _robust_cov(rets, list(rets.columns))
    rows = []
    for _ in range(n_pts):
        w = np.random.dirichlet(np.ones(len(tickers)))
        w = np.clip(w, 0, max_w); w /= w.sum()
        r, v, s = _portfolio_stats(w, mu, cov, rf)
        rows.append({"Retorno": r, "Volatilidad": v, "Sharpe": s})
    return pd.DataFrame(rows)


def get_constrained_frontier(tickers: list[str], returns_df: pd.DataFrame, rf: float, max_w: float,
                             group_limits: dict | None = None, mu_overrides: dict | None = None,
                             n_pts: int = 25, extra_limits: dict | None = None) -> pd.DataFrame:
    """Frontera eficiente REAL con las mismas restricciones que el portafolio (tope por activo y límites por
    mercado): para una malla de retornos objetivo, la mínima volatilidad que los alcanza.
    Devuelve columnas Retorno, Volatilidad, Sharpe (vacía si no se pudo calcular)."""
    rets = returns_df[tickers].dropna(how="all")
    if len(rets) < 30 or len(tickers) < 2:
        return pd.DataFrame()
    mu = apply_mu_overrides(_robust_mu(rets, tickers), tickers, mu_overrides)
    cov = _robust_cov(rets, tickers)
    n = len(tickers)
    bds = [(0.0, max(max_w, 1.0 / n + 1e-6))] * n
    bds, x_cons = _extra_limit_parts(tickers, extra_limits, bds, cov)
    g_cons, _, g_start = _group_constraints(tickers, group_limits, bds)
    g_cons = g_cons + x_cons
    lo_arr, hi_arr = np.array([b[0] for b in bds]), np.array([b[1] for b in bds])

    def _solve(target=None):
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}] + g_cons
        if target is not None:
            cons.append({"type": "ineq", "fun": lambda w, t=target: float(np.dot(w, mu)) - t})
            obj = lambda w: float(w @ cov @ w)
        else:
            obj = lambda w: -float(np.dot(w, mu))
        s0 = g_start if g_start is not None else np.repeat(1.0 / n, n)
        res = _sp_minimize(obj, np.clip(s0, lo_arr, hi_arr), method="SLSQP", bounds=bds,
                           constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
        w = res.x
        ok = res.success and all(c["fun"](w) >= -1e-6 for c in cons if c["type"] == "ineq") \
            and abs(np.sum(w) - 1) < 1e-6
        return w if ok else None

    w_max = _solve(None)                       # el mayor retorno alcanzable con las restricciones
    if w_max is None:
        return pd.DataFrame()
    r_hi = float(np.dot(w_max, mu))
    w_min = _solve(-1e9)                       # mínima varianza global (con restricciones)
    r_lo = float(np.dot(w_min, mu)) if w_min is not None else float(np.min(mu))
    rows = []
    for tgt in np.linspace(r_lo, r_hi, n_pts):
        w = _solve(float(tgt))
        if w is None:
            continue
        r, v, sh = _portfolio_stats(w, mu, cov, rf)
        rows.append({"Retorno": r, "Volatilidad": v, "Sharpe": sh})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# ANÁLISIS TÉCNICO + FUNDAMENTAL POR ACTIVO
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def score_asset(ticker: str, price_series: pd.Series) -> dict:
    """
    Calcula score técnico (0-100) y obtiene datos fundamentales básicos.
    """
    result = {
        "Ticker": ticker, "Tech Score": 50, "Señal": "—",
        "RSI": None, "Sobre SMA50": None, "Mom 3M": None,
        "PE": None, "ROE": None, "Margen": None, "Crec. Rev.": None,
        "Fund. Score": 50,
    }

    # ── Técnico ────────────────────────────────────────────
    s = price_series.dropna()
    if len(s) >= 20:
        # RSI-14
        rsi   = rsi_wilder(s, 14).iloc[-1]
        result["RSI"] = round(float(rsi), 1) if not np.isnan(rsi) else None

        # SMA 50
        if len(s) >= 50:
            sma50 = s.rolling(50).mean().iloc[-1]
            result["Sobre SMA50"] = bool(s.iloc[-1] > sma50)

        # Momentum 3M (~63 días)
        if len(s) >= 64:
            mom = (s.iloc[-1] / s.iloc[-64]) - 1
            result["Mom 3M"] = round(float(mom), 4)

        # Score técnico
        score = 50
        if result["RSI"] is not None:
            if   result["RSI"] < 30: score += 20   # sobreventa = oportunidad
            elif result["RSI"] > 70: score -= 15   # sobrecompra
            elif result["RSI"] > 55: score += 8
            else:                    score -= 5
        if result["Sobre SMA50"] is True:  score += 15
        elif result["Sobre SMA50"] is False: score -= 10
        if result["Mom 3M"] is not None:
            if result["Mom 3M"] >  0.10: score += 12
            elif result["Mom 3M"] > 0:   score +=  5
            elif result["Mom 3M"] < -0.10: score -= 12
            else:                          score -=  5

        score = max(0, min(100, score))
        result["Tech Score"] = score
        if   score >= 75: result["Señal"] = "🚀 Fuerte Compra"
        elif score >= 60: result["Señal"] = "📈 Compra"
        elif score <= 25: result["Señal"] = "🔴 Venta Fuerte"
        elif score <= 40: result["Señal"] = "📉 Venta"
        else:             result["Señal"] = "😐 Neutral"

    # ── Fundamental (yfinance info) ────────────────────────
    try:
        info = yf.Ticker(ticker).info
        pe   = info.get("trailingPE") or info.get("forwardPE")
        roe  = info.get("returnOnEquity")
        mgn  = info.get("profitMargins")
        rev  = info.get("revenueGrowth")

        result["PE"]         = round(float(pe),  2) if pe  else None
        result["ROE"]        = round(float(roe)*100, 1) if roe else None
        result["Margen"]     = round(float(mgn)*100, 1) if mgn else None
        result["Crec. Rev."] = round(float(rev)*100, 1) if rev else None

        # Score fundamental
        fs = 50
        if pe:
            if   0 < pe < 15: fs += 15
            elif 15 <= pe < 25: fs += 5
            elif pe > 40: fs -= 10
        if roe:
            if   roe > 0.20: fs += 15
            elif roe > 0.10: fs += 5
            elif roe < 0:    fs -= 10
        if mgn:
            if   mgn > 0.20: fs += 10
            elif mgn < 0.05: fs -= 5
        if rev:
            if   rev > 0.15: fs += 10
            elif rev < 0:    fs -= 8

        result["Fund. Score"] = max(0, min(100, fs))
    except Exception:
        pass

    result["Score Total"] = round(result["Tech Score"] * 0.55 + result["Fund. Score"] * 0.45)
    return result


@st.cache_data(ttl=600, show_spinner=False)
def analyze_candidates(candidates: list[str], history_start: str, history_end: str) -> pd.DataFrame:
    """Descarga historial y calcula scores para una lista de candidatos."""
    if not candidates:
        return pd.DataFrame()
    prices = fetch_history(candidates, history_start, history_end)
    rows = []
    for t in candidates:
        s = prices[t] if t in prices.columns else pd.Series(dtype=float)
        row = score_asset(t, s)
        # Rendimiento en el período
        if not s.dropna().empty and len(s.dropna()) > 1:
            row["Ret. Período"] = round((s.dropna().iloc[-1] / s.dropna().iloc[0] - 1) * 100, 2)
        else:
            row["Ret. Período"] = None
        rows.append(row)
    return pd.DataFrame(rows).set_index("Ticker")


# ─────────────────────────────────────────────────────────────
# TAB 3: REBALANCEO
# ─────────────────────────────────────────────────────────────

def _build_rebalance_explanation(
    valid_tickers: list,
    opt_weights: dict,
    current_weights: dict,
    mu_arr: np.ndarray,
    cov_arr: np.ndarray,
    rf: float,
    strategy: str,
    locked: list,
    min_assets: int,
    max_w: float | None = None,
    stability: float = 0.0,
    dropped: list | None = None,
    recent: dict | None = None,
    min_hold_days: int = 0,
) -> str:
    """
    Explica cada peso con la razón que realmente lo movió. Cada frase es
    coherente con la dirección del cambio: si un activo baja, se dice qué lo
    hizo bajar y, aparte, qué tenía a favor (antes se listaban atributos sueltos
    y salían frases contradictorias como "diversificador eficiente; peso residual").
    """
    n = len(valid_tickers)
    dropped = set(dropped or [])
    recent = {t: v for t, v in (recent or {}).items() if t in locked}
    vol_arr = np.sqrt(np.diag(cov_arr))
    w_arr   = np.array([opt_weights.get(t, 0) for t in valid_tickers])
    port_r  = float(np.dot(w_arr, mu_arr))
    port_v  = float(np.sqrt(w_arr @ cov_arr @ w_arr))
    port_sh = (port_r - rf) / port_v if port_v > 0 else 0.0
    cov_w   = cov_arr @ w_arr                      # covarianza de cada activo con el portafolio
    floor_w = max(1 / (2 * max(n, 1)), 0.01)
    turnover = 0.5 * sum(abs(opt_weights.get(t, 0) - current_weights.get(t, 0))
                         for t in set(opt_weights) | set(current_weights))
    locked_total = sum(opt_weights.get(t, 0) for t in locked)
    mu_rank = {t: r for r, t in enumerate(sorted(valid_tickers, key=lambda t: -mu_arr[valid_tickers.index(t)]), 1)}

    lines = [
        f"**Resultado:** retorno esperado **{port_r:.1%}**, volatilidad **{port_v:.1%}**, "
        f"Sharpe **{port_sh:.2f}**. Cambio total propuesto: **{turnover:.0%}** del portafolio.\n",
    ]
    if stability > 0:
        lines.append("El optimizador parte de lo que ya tienes: solo propone un cambio cuando la "
                     "mejora lo justifica, así no compra un mes lo que vende al siguiente.\n")
    else:
        lines.append("Modo **Libre**: se ignora tu portafolio actual y se calcula el ideal desde cero, "
                     "por eso los cambios pueden ser grandes y variar de un mes a otro.\n")
    if locked and locked_total > 0:
        lines.append(f"🔒 Los protegidos (**{', '.join(locked)}**) ocupan **{locked_total:.0%}** y no "
                     f"pueden bajar; el resto del portafolio se reparte en el {1 - locked_total:.0%} "
                     "restante, por eso proteger un activo puede reducir el peso de otros.\n")
    if recent:
        det = ", ".join(f"**{t}** (hace {v['days_ago']} d, libre el {v['until']:%d/%m/%Y})"
                        for t, v in sorted(recent.items()))
        lines.append(f"🛡 **Permanencia mínima de {min_hold_days} días:** no se venden las compras recientes: "
                     f"{det}. Así el plan no te hace comprar un mes lo que vendes al siguiente.\n")

    lines.append("### Por qué cada activo queda con ese peso\n")

    def _detail(i: int) -> tuple[float, float, float, float]:
        vol_t = float(vol_arr[i])
        sh_t  = (float(mu_arr[i]) - rf) / vol_t if vol_t > 0 else 0.0
        rho   = float(cov_w[i] / (vol_t * port_v)) if vol_t > 0 and port_v > 0 else 0.0
        return float(mu_arr[i]), vol_t, sh_t, max(-1.0, min(1.0, rho))

    order = sorted(range(n), key=lambda i: -abs(opt_weights.get(valid_tickers[i], 0)
                                               - current_weights.get(valid_tickers[i], 0)))
    for i in order:
        t = valid_tickers[i]
        new_w, old_w = opt_weights.get(t, 0.0), current_weights.get(t, 0.0)
        delta = new_w - old_w
        mu_t, vol_t, sh_t, rho = _detail(i)
        up, down = delta > 0.01, delta < -0.01
        diversifies = rho < 0.35

        # ── Restricciones que mandan sobre cualquier otra razón ──
        if t in dropped:
            why = ("Sale por el **límite de posiciones** que fijaste: su peso óptimo fue de los "
                   "más bajos. No es una señal de que sea mala posición; sube el límite o "
                   "protégela si quieres conservarla.")
        elif t in recent and not up:
            why = (f"Protegida por **permanencia mínima**: la compraste hace {recent[t]['days_ago']} días "
                   f"(regla de {min_hold_days} días); se mantiene en su peso actual y queda libre el "
                   f"{recent[t]['until']:%d/%m/%Y}.")
        elif t in locked and not up:
            why = "Protegida: se mantiene en su peso actual."
        elif max_w is not None and new_w >= max_w - 0.003 and up:
            why = (f"Sube hasta el **tope de {max_w:.0%}** por activo que fijaste; sin ese tope "
                   "tendría más peso.")
        elif strategy in ("SmartCluster", "MaxSharpe"):
            edge = sh_t - rho * port_sh        # >0 → aporta más retorno que el riesgo que añade
            if up:
                why = (f"Sube porque aporta más retorno del que añade en riesgo: Sharpe propio "
                       f"{sh_t:.2f} y correlación {rho:.2f} con el resto del portafolio.")
            elif down:
                if edge < 0:
                    why = (f"Baja porque su retorno esperado ({mu_t:.0%}) no compensa el riesgo que "
                           f"añade (volatilidad {vol_t:.0%}, Sharpe propio {sh_t:.2f} frente a "
                           f"{port_sh:.2f} del portafolio).")
                    if diversifies:
                        why += (f" A su favor: baja correlación con el resto ({rho:.2f}), pero "
                                "diversificar no alcanza si el retorno esperado es bajo.")
                else:
                    why = ("Baja por los límites (tope por activo o por grupo, o el espacio que "
                           "ocupan los protegidos), no porque sea mala posición.")
            else:
                why = ("Se mantiene: cambiar su peso mejoraría muy poco el portafolio."
                       if stability > 0 else "Su peso actual ya está cerca del óptimo.")
        elif strategy == "MinVar":
            adds_risk = rho * vol_t > port_v
            if up:
                why = (f"Sube porque reduce el riesgo total: volatilidad {vol_t:.0%} y correlación "
                       f"{rho:.2f} con el resto.")
            elif down:
                why = (f"Baja porque añade riesgo al conjunto: volatilidad {vol_t:.0%} "
                       f"(el portafolio queda en {port_v:.0%}) y correlación {rho:.2f}."
                       if adds_risk else
                       "Baja para dar espacio a activos que reducen más el riesgo.")
                if diversifies and adds_risk:
                    why += " Su baja correlación ayuda, pero su volatilidad pesa más."
            else:
                why = "Se mantiene: moverla casi no cambia el riesgo del portafolio."
        elif strategy == "ERC":
            if up:
                why = (f"Sube: con volatilidad {vol_t:.0%} aportaba menos riesgo que su parte "
                       "y se le da más peso para igualar.")
            elif down:
                why = (f"Baja: con volatilidad {vol_t:.0%} aportaba más riesgo que los demás.")
            else:
                why = "Se mantiene: su aporte al riesgo ya está equilibrado."
        else:   # MaxReturn
            if up:
                why = f"Sube: su retorno esperado ({mu_t:.0%}) es de los más altos (#{mu_rank[t]} de {n})."
            elif down:
                why = f"Baja: su retorno esperado ({mu_t:.0%}) es de los más bajos (#{mu_rank[t]} de {n})."
            else:
                why = "Se mantiene."

        if (min_assets > 0 and old_w > 0 and down and t not in dropped
                and new_w <= floor_w + 0.003):
            why += (f" Queda en el mínimo ({new_w:.1%}) porque activaste *Conservar todas mis "
                    "posiciones*; sin eso saldría del portafolio.")

        if old_w <= 0.0005 and new_w > 0.005:
            tag = "🆕"
        elif new_w <= 0.005 and old_w > 0.0005:
            tag = "⛔"
        else:
            tag = "🟢" if up else ("🔴" if down else "⚪")
        change = f"{delta * 100:+.1f} pts" if abs(delta) > 0.005 else "sin cambio"
        lines.append(f"{tag} **{t}** — {old_w:.1%} → **{new_w:.1%}** ({change})\n\n"
                     f"&nbsp;&nbsp;&nbsp;{why}\n")

    lines.append("### Ten en cuenta\n")
    lines.append("- Los retornos y riesgos esperados se estiman con ~3 años de historia y cambian "
                 "un poco cada mes; son una guía, no una predicción.")
    high_vol = [valid_tickers[i] for i in range(n) if vol_arr[i] > 0.5 and w_arr[i] > 0.005]
    if high_vol:
        lines.append(f"- Activos con volatilidad alta (>50% anual): **{', '.join(high_vol)}**.")
    return "\n".join(lines)


def _build_rebalance_ai_prompt(
    strategy: str, opt_weights: dict, current_weights: dict,
    mu_dict: dict, vol_dict: dict, opt_ret: float, opt_vol: float,
    opt_sharpe: float, locked: list, min_assets: int,
) -> str:
    """Prompt para explicación narrativa del rebalanceo con IA."""
    cambios = []
    for t in opt_weights:
        nw = opt_weights.get(t, 0)
        ow = current_weights.get(t, 0)
        cambios.append(
            f"{t}: {ow:.1%} → {nw:.1%} | "
            f"ret={mu_dict.get(t,0):.1%} vol={vol_dict.get(t,0):.1%}"
        )

    return f"""Eres un asesor financiero experto. Explica en español, de forma clara y útil para un inversor individual, POR QUÉ el algoritmo de optimización tomó las siguientes decisiones de rebalanceo. Usa lenguaje accesible, evita jerga técnica excesiva.

Responde en máximo 400 palabras con 3 secciones:
## ¿Qué hizo el optimizador?
## ¿Por qué estos cambios tienen sentido?
## ¿Qué deberías vigilar?

=== CONTEXTO ===
Estrategia: {strategy}
Activos protegidos (no vender): {locked if locked else 'ninguno'}
Mínimo de posiciones: {min_assets}

=== RESULTADO ===
Retorno esperado: {opt_ret:.1%} | Volatilidad: {opt_vol:.1%} | Sharpe: {opt_sharpe:.2f}

=== CAMBIOS DE PESO (actual → nuevo) ===
{chr(10).join(cambios)}
"""
