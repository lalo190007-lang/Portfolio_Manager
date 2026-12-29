"""Página: rebalance"""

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

from pmgr.ai import (
    _call_claude,
)
from pmgr.config import (
    _now_mx,
    _today_dt,
    _today_mx,
    _txns_fingerprint,
    is_mxn_ticker,
    quote_ccy,
)
from pmgr import fees as fees_mod
from pmgr.buildcore import extra_from_settings
from pmgr.buildlab import extra_violations
from pmgr.data import (
    UNIVERSE,
    fetch_history,
    fetch_live_prices,
    fx_now,
)
from pmgr.engine import (
    _push_undo,
    adjusted_transactions_df,
    holdings_df,
    recent_purchases,
)
from pmgr.optimizer import (
    apply_mu_overrides,
    get_constrained_frontier,
    STRATEGIES,
    _build_rebalance_ai_prompt,
    _build_rebalance_explanation,
    _portfolio_stats,
    _robust_cov,
    _robust_mu,
    analyze_candidates,
    calculate_rebalance,
    get_frontier_points,
    optimize_to_target_weights,
)
from pmgr.pages.discover import (
    _render_discovery_tab,
)
from pmgr.pages.simulator import (
    render_whatif,
)
from pmgr.storage import (
    _load_anthropic_key,
)
from pmgr.universe import (
    group_limits_from_settings,
    limit_violations,
    mu_overrides_from_settings,
    mxn_price_frame,
    returns_from_prices,
)
from pmgr.theme import (
    C_BLUE,
    C_CYAN,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_PINK,
    C_PURPLE,
    C_RED,
    C_TEXT,
    C_TEXT2,
    C_TEXT3,
    FONT_MONO,
    FONT_SANS,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_BLACK,
    RGB_CARD,
    RGB_CARD2,
    RGB_GOLD,
    RGB_GREEN,
    RGB_MUTED,
    RGB_RED,
    RGB_TEXT,
    _pl,
    kpi_card,
    section,
    show_chart,
    empty_state,
)


_REB_VIEWS   = ["Rebalancear", "Buscar ideas", "Simulador"]


_REB_SOURCES = ["Mis pesos objetivo", "Optimizador"]


_REB_IDEAS   = ["Sugerencias de swaps", "Descubrir activos"]


_REB_MODES   = ["Comprar y vender", "Solo comprar"]


_STABILITY_LEVELS = {"Poco": 2.0, "Moderado": 1.0, "Libre": 0.0}


_STRATEGY_INFO = {
    "SmartCluster": ("Equilibrado (SmartCluster)",
                     "Busca el mejor retorno por unidad de riesgo, limitando cuánto pesa "
                     "cada grupo de activos que se mueven parecido."),
    "MinVar":       ("Mínimo riesgo",
                     "La combinación con menor volatilidad posible."),
    "MaxReturn":    ("Máximo retorno",
                     "Concentra en los activos con mayor retorno esperado. Más riesgo."),
    "ERC":          ("Riesgo repartido (ERC)",
                     "Cada activo aporta la misma cantidad de riesgo al portafolio."),
}


def _clamp_state(key: str, lo, hi, default) -> None:
    """
    Deja el valor guardado de un control dentro de su rango ANTES de dibujarlo.
    Sin esto, cuando el rango cambia (p. ej. agregas activos al universo) el
    control se queda pegado al valor anterior o Streamlit lanza un error.
    """
    v = st.session_state.get(key, default)
    try:
        v = type(default)(v)
    except Exception:
        v = default
    st.session_state[key] = min(max(v, lo), hi)


def _reb_settings() -> dict:
    """Ajustes compartidos por todo el rebalanceo (antes duplicados en cada sub-pestaña)."""
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.6, 1], vertical_alignment="bottom")
        with c1:
            cap = st.number_input("Dinero nuevo a invertir (USD)", min_value=0.0,
                                  step=100.0, key="reb_cap")
        with c2:
            mode = st.radio(
                "¿Qué operaciones permito?", _REB_MODES, key="reb_mode", horizontal=True,
                help="Solo comprar: reparte el dinero nuevo sin vender nada.",
            )
        with c3:
            with st.popover("⚙️ Ajustes finos", width="stretch"):
                comm = st.number_input("Comisión por operación (USD)", min_value=0.0,
                                       step=0.5, key="reb_comm")
                min_t = st.number_input("No operar montos menores a (USD)", min_value=1.0,
                                        step=5.0, key="reb_min")
                drift = st.slider(
                    "Ignorar desviaciones menores a (puntos %)",
                    min_value=0, max_value=15, step=1, key="reb_drift",
                    help="Ej: 3 → una posición solo se toca si está a más de 3 puntos "
                         "porcentuales de su objetivo. Evita operaciones pequeñas.",
                )
        _bsf = st.session_state.get("build_settings") or {}
        if _bsf.get("fees") and fees_mod.active(_bsf["fees"]):
            st.caption("💳 Este portafolio guarda sus comisiones de Construir (% + IVA, mínimo y cargo fijo por mercado): se usan "
                       "para estimar el costo y para que las compras con dinero nuevo no pasen del capital. "
                       "«Comisión por operación» de arriba no aplica. Al vender se supone la misma comisión que al comprar.")
        if st.session_state.get("build_settings") and cap > 0:
            fx = fx_now()
            if fx:
                st.caption(f"Portafolio construido en pesos: este dinero se cuenta en USD (≈ MX\\${cap * fx:,.2f} al tipo "
                           f"de cambio de hoy, {fx:,.4f}). Los activos .MX se compran en pesos; los demás, en dólares.")
    return {"capital": float(cap), "passive": mode == _REB_MODES[1],
            "commission": float(comm), "min_trade": float(min_t), "drift": drift / 100.0}


def _saved_fee_fn():
    """Comisiones guardadas con un portafolio construido (% + IVA, mínimo, fijo; EE. UU. y México) → función
    fee(ticker, monto_usd) en USD, o None si no hay. Así el costo estimado y el tope del capital cuentan lo mismo que en Construir."""
    bs = st.session_state.get("build_settings")
    if not bs or not bs.get("fees") or not fees_mod.active(bs["fees"]):
        return None
    fx = fx_now()
    if not fx:
        return None
    fz = fees_mod.normalize(bs["fees"])

    def fee(ticker: str, usd: float) -> float:
        sched = fees_mod.schedule_for(ticker, fz)
        if quote_ccy(ticker) == "MXN":
            return fees_mod.fee_for_amount(usd * fx, sched) / fx
        return fees_mod.fee_for_amount(usd, sched)
    return fee


def _min_hold_control(held: list) -> tuple[int, dict]:
    """Permanencia mínima: cuántos días protege el plan una compra reciente.
    Devuelve (días, {ticker: info de la compra}) de lo que hoy está protegido."""
    days = int(st.number_input(
        "🛡 Proteger compras de los últimos (días)", min_value=0, max_value=365, step=5,
        key="reb_min_hold",
        help="Una posición que compraste hace menos de estos días no se vende en las "
             "recomendaciones. Evita el vaivén de comprar un mes lo que se vende al siguiente. "
             "0 = sin protección."))
    recent = recent_purchases(adjusted_transactions_df(), held, days)
    if recent:
        st.caption("🛡 Protegidas por compra reciente: " + ", ".join(
            f"**{t}** (hace {v['days_ago']} d · libre el {v['until']:%d/%m})"
            for t, v in sorted(recent.items())))
    return days, recent


def _current_weights(hdf: pd.DataFrame, prices: dict) -> tuple[dict, float]:
    vals = {str(r["Ticker"]): float(r["Shares"]) * float(prices.get(r["Ticker"], {}).get("price", 0) or 0)
            for _, r in hdf.iterrows()}
    nav = sum(vals.values())
    return ({t: v / nav for t, v in vals.items()} if nav > 0 else {}), nav


def _reb_reset_editor() -> None:
    st.session_state["_reb_tw_ver"] = st.session_state.get("_reb_tw_ver", 0) + 1
    st.session_state.pop("_reb_tw_base", None)


def _reb_manual_weights(hdf: pd.DataFrame, cur_w: dict) -> dict | None:
    """
    Tabla editable de pesos objetivo. Acepta cualquier número de activos
    (se agregan filas). Devuelve los pesos (suman 1) o None si aún no suman 100%.
    """
    held = hdf["Ticker"].tolist()
    tw = st.session_state.get("target_weights", {}) or {}

    def _sig(weights: dict) -> str:
        return _txns_fingerprint([sorted(held), sorted((t, round(w, 6)) for t, w in weights.items())])

    def _frame(pairs: list[tuple[str, float]]) -> pd.DataFrame:
        return pd.DataFrame({
            "Ticker":     [t for t, _ in pairs],
            "Actual %":   [round(cur_w.get(t, 0) * 100, 2) for t, _ in pairs],
            "Objetivo %": [round(w, 2) for _, w in pairs],
        })

    # La tabla base solo se reconstruye si los pesos guardados cambiaron por fuera
    # (otra página, botón rápido, operaciones registradas); mientras editas queda fija.
    if ("_reb_tw_base" not in st.session_state
            or st.session_state.get("_reb_tw_for") != _sig(tw)):
        ticks = sorted(set(held) | set(tw), key=lambda t: (-tw.get(t, 0), -cur_w.get(t, 0), t))
        st.session_state["_reb_tw_base"] = _frame([(t, tw.get(t, 0) * 100) for t in ticks])
        st.session_state["_reb_tw_for"]  = _sig(tw)
        st.session_state["_reb_tw_ver"]  = st.session_state.get("_reb_tw_ver", 0) + 1
    ver = st.session_state.get("_reb_tw_ver", 0)
    ed_key = f"reb_tw_ed_{ver}"
    base = st.session_state["_reb_tw_base"]

    col_ed, col_side = st.columns([3, 2], gap="large")
    with col_ed:
        st.caption("Edita la columna **Objetivo**. Para sumar activos usa **Agregar activos** "
                   "a la derecha — no hay límite de cantidad.")
        edited = st.data_editor(
            base, key=ed_key, num_rows="dynamic", hide_index=True, width="stretch",
            disabled=["Actual %"],
            column_config={
                "Ticker": st.column_config.TextColumn(
                    "Ticker", width="small",
                    help="Agrega una fila al final para incluir otro activo"),
                "Actual %": st.column_config.NumberColumn("Hoy", format="%.1f%%", width="small"),
                "Objetivo %": st.column_config.NumberColumn(
                    "Objetivo ✏️", format="%.1f%%", min_value=0.0, max_value=100.0, step=0.5,
                    width="small", help="Edita esta columna"),
            },
        )

    rows: dict[str, float] = {}
    listed: list[str] = []
    for _, r in edited.iterrows():
        t = str(r["Ticker"] if r["Ticker"] is not None else "").strip().upper()
        if not t or t in ("NAN", "NONE"):
            continue
        listed.append(t)
        w = r["Objetivo %"]
        if pd.notna(w) and float(w) > 0:
            rows[t] = rows.get(t, 0.0) + float(w)
    listed = list(dict.fromkeys(listed))
    total = sum(rows.values())
    ok = abs(total - 100.0) <= 0.5 and len(rows) > 0

    def _apply(new_w: dict) -> None:
        st.session_state["target_weights"] = {t: w for t, w in new_w.items() if w > 0}
        _reb_reset_editor()
        st.rerun()

    with col_side:
        clr = C_GREEN if ok else C_ORANGE
        if ok:
            msg = "✓ Suma 100%"
        elif total < 100:
            msg = f"Faltan {100 - total:.1f} puntos"
        else:
            msg = f"Sobran {total - 100:.1f} puntos"
        st.markdown(
            f"<div style='background:rgba({RGB_TEXT},0.03);border:1px solid rgba({RGB_TEXT},0.08);"
            f"border-radius:12px;padding:12px 16px;margin-bottom:10px;font-family:{FONT_MONO};'>"
            f"<div style='font-size:0.62rem;color:{C_MUTED};letter-spacing:1px;'>TOTAL ASIGNADO</div>"
            f"<div style='font-size:1.6rem;font-weight:700;color:{clr};line-height:1.2;'>{total:.1f}%</div>"
            f"<div style='font-size:0.74rem;color:{clr};'>{msg}</div>"
            f"<div style='font-size:0.7rem;color:{C_MUTED};margin-top:4px;'>{len(rows)} activos con peso</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("↔ Ajustar a 100%", width="stretch", key="reb_tw_norm",
                     disabled=(total <= 0 or ok),
                     help="Escala todos los pesos en la misma proporción para que sumen 100%"):
            _apply({t: w / total for t, w in rows.items()})
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Pesos iguales", width="stretch", key="reb_tw_equal",
                         help="Mismo peso para todos los activos de la tabla"):
                ticks = listed or held
                _apply({t: 1.0 / len(ticks) for t in ticks})
        with b2:
            if st.button("Copiar actuales", width="stretch", key="reb_tw_copy",
                         help="Usa como objetivo los pesos que tienes hoy"):
                _apply(dict(cur_w))
        with st.form("reb_tw_add_form", clear_on_submit=True, border=False):
            f1, f2 = st.columns([2, 1], vertical_alignment="bottom")
            with f1:
                add_raw = st.text_input("Agregar activos", placeholder="KO, AAPL, MSFT",
                                        key="reb_tw_add")
            with f2:
                add_go = st.form_submit_button("➕ Agregar", width="stretch")
        if add_go:
            new_t = [t for t in dict.fromkeys(x.strip().upper() for x in add_raw.split(","))
                     if t and t not in listed]
            if new_t:
                # Conserva lo ya editado y agrega los nuevos con 0% para asignarles peso
                st.session_state["_reb_tw_base"] = _frame(
                    [(t, rows.get(t, 0.0)) for t in listed] + [(t, 0.0) for t in new_t])
                st.session_state["_reb_tw_ver"] = ver + 1
                st.rerun()

    if not ok:
        st.warning("Los pesos objetivo deben sumar 100% para calcular el plan. "
                   "Edita la tabla o usa **↔ Ajustar a 100%**. "
                   "Los cambios se guardan cuando la suma es correcta.")
        return None

    weights = {t: w / total for t, w in rows.items()}
    if set(tw) != set(weights) or any(abs(tw[t] - weights[t]) > 1e-4 for t in weights):
        # Guardado automático: la tabla editada pasa a ser la nueva base
        st.session_state["target_weights"] = weights
        st.session_state["_reb_tw_base"] = _frame([(t, rows.get(t, 0.0)) for t in listed])
        st.session_state["_reb_tw_for"]  = _sig(weights)
        st.session_state["_reb_tw_ver"]  = ver + 1
        st.rerun()
    return weights


def _run_portfolio_optimization(
    hdf: pd.DataFrame, universe: list[str], extra: list[str], bench: str, rf_rate: float,
    strategy: str, max_w: float, locked: list[str], min_assets: int,
    max_assets: int | None, max_new: int | None,
    n_clusters: int, max_cluster_w: float, use_tech: bool, tech_min_score: int,
    stability: float = 1.0,
    recent: dict | None = None, min_hold: int = 0,
) -> bool:
    """Corre el optimizador y deja el resultado en session_state. True si tuvo éxito."""
    for _k in ["opt_stats", "opt_frontier", "opt_weights_generated", "opt_cov",
               "opt_valid_t", "opt_mu", "opt_vol_assets", "opt_recent_protected",
               "ai_rebalance_explanation", "opt_tech_report", "opt_notes"]:
        st.session_state.pop(_k, None)
    notes: list[str] = []
    cur_w, _ = _current_weights(hdf, fetch_live_prices(tuple(sorted(hdf["Ticker"].tolist()))))

    end_h   = _today_dt()
    start_h = end_h - timedelta(days=365 * 3)
    # Portafolio construido en Construir: se optimiza igual que ahí (en pesos, con sus límites por mercado,
    # la regla GBM y CETES como tasa libre de riesgo). Sin eso (portafolios normales) nada de esto aplica.
    bs = st.session_state.get("build_settings")
    use_bs = bool(bs) and bs.get("opt_currency") == "MXN"
    if use_bs:
        start_h = end_h - timedelta(days=int(365.25 * int(bs.get("years", 3))) + 7)
        with st.spinner("Descargando historial en pesos…"):
            try:
                hist, _fx = mxn_price_frame(universe, start_h.strftime("%Y-%m-%d"),
                                            (end_h + timedelta(days=1)).strftime("%Y-%m-%d"))
            except RuntimeError as e:
                st.error(str(e))
                return False
    else:
        with st.spinner("Descargando historial (3 años)…"):
            hist = fetch_history(universe + [bench],
                                 start_h.strftime("%Y-%m-%d"), end_h.strftime("%Y-%m-%d"))

    def _rets(cols: list[str]) -> pd.DataFrame:
        return returns_from_prices(hist, cols) if use_bs else hist[cols].pct_change().dropna(how="all")

    bench_ret: dict = {}

    def _bench_r():
        """Retornos del benchmark guardado (solo hace falta si hay un tope de beta)."""
        if "r" not in bench_ret:
            bench_ret["r"] = None
            bn = bs.get("bench") or "SPY"
            try:
                bpx, _fx2 = mxn_price_frame([bn], start_h.strftime("%Y-%m-%d"), (end_h + timedelta(days=1)).strftime("%Y-%m-%d"))
                if bn in bpx.columns:
                    bench_ret["r"] = returns_from_prices(bpx, [bn])[bn]
            except RuntimeError:
                pass
        return bench_ret["r"]

    def _extras(tk: list[str]) -> tuple:
        if not use_bs:
            return (None, None, None)
        ex = bs.get("extra") or {}
        xl = extra_from_settings(bs, tk, _rets(tk), _bench_r() if ex.get("max_beta", 0) > 0 else None)
        return (group_limits_from_settings(bs, tk), mu_overrides_from_settings(bs, tk), xl)

    valid = [t for t in universe if not hist.empty and t in hist.columns
             and hist[t].notna().sum() > 30]
    no_data = [t for t in universe if t not in valid]
    if no_data:
        notes.append(f"Sin historial suficiente, no se incluyeron: **{', '.join(no_data)}**.")
    if len(valid) < 2:
        st.error("No hay suficientes datos históricos para optimizar (se necesitan al menos 2 activos).")
        return False
    ret_df = _rets(valid)

    # ── Filtro técnico ────────────────────────────────────────
    tech_report = []
    if use_tech:
        with st.spinner("Calculando señales técnicas…"):
            end_t = _today_dt()
            scores = analyze_candidates(valid, (end_t - timedelta(days=180)).strftime("%Y-%m-%d"),
                                        end_t.strftime("%Y-%m-%d"))
        kept = []
        for t in valid:
            if t in locked:
                kept.append(t); continue
            score = 50
            if not scores.empty and t in scores.index:
                row = scores.loc[t]
                score = int(row.get("Tech Score", 50) * 0.55 + row.get("Fund. Score", 50) * 0.45)
            if score >= tech_min_score:
                kept.append(t)
            else:
                tech_report.append((t, score, scores.loc[t, "Señal"]
                                    if not scores.empty and t in scores.index else "—"))
        if len(kept) < 2:
            notes.append("El filtro técnico eliminaba demasiados activos; no se aplicó.")
            tech_report = []
        else:
            valid = kept
            ret_df = _rets(valid)

    # El peso máximo debe permitir llegar a 100% con los activos disponibles
    feasible = 1.0 / len(valid) + 0.005
    if max_w < feasible:
        notes.append(f"Con {len(valid)} activos el peso máximo por activo no puede ser menor a "
                     f"{feasible:.0%}; se usó ese valor.")
        max_w = feasible

    # ── Límite de activos nuevos (antes de optimizar) ─────────
    extra_in = [t for t in extra if t in valid]
    if max_new is not None and max_new < len(extra_in):
        with st.spinner("Eligiendo los mejores candidatos nuevos…"):
            _gl, _ov, _xl = _extras(valid)
            pre = optimize_to_target_weights(
                valid, ret_df, rf_rate, strategy, max_w, n_clusters=n_clusters,
                max_cluster_w=max_cluster_w, locked_tickers=locked, min_assets=2, max_assets=None,
                current_weights=cur_w, stability=stability, group_limits=_gl, mu_overrides=_ov, extra_limits=_xl)
        ranked = sorted(extra_in, key=lambda t: -pre.get(t, 0))
        drop = set(ranked[max_new:])
        if drop:
            valid = [t for t in valid if t not in drop]
            ret_df = _rets(valid)
            notes.append(f"Por el límite de activos nuevos se dejaron fuera: "
                         f"**{', '.join(sorted(drop))}**.")

    gl, ov, xl = _extras(valid)
    with st.spinner(f"Optimizando {len(valid)} activos…"):
        w = optimize_to_target_weights(
            valid, ret_df, rf_rate, strategy, max_w, n_clusters=n_clusters,
            max_cluster_w=max_cluster_w, locked_tickers=locked,
            min_assets=min(min_assets, len(valid)), max_assets=max_assets,
            current_weights=cur_w, stability=stability, group_limits=gl, mu_overrides=ov, extra_limits=xl)
    if use_bs and gl:
        bad = limit_violations(w, bs.get("markets", {}), {m: tuple(v) for m, v in bs["market_limits"].items()})
        if bad:
            notes.append("⚠️ No se cumplen los límites por mercado con lo que elegiste (protegidos, límite de "
                         "posiciones o peso máximo): " + "; ".join(bad) + ".")

    mu_arr  = apply_mu_overrides(_robust_mu(ret_df, valid), valid, ov)
    cov_arr = _robust_cov(ret_df, valid)
    if xl:
        bad_x = extra_violations(w, xl, cov_arr, valid)
        if bad_x:
            notes.append("⚠️ No se cumplen los ajustes con que se construyó el portafolio (límite de posiciones, protegidos o "
                         "peso máximo): " + "; ".join(bad_x) + ".")
    w_arr   = np.array([w.get(t, 0) for t in valid])
    st.session_state.update({
        "opt_weights_generated": w,
        "opt_strategy_used":     strategy,
        "opt_locked2":           list(locked),
        "opt_min_assets_used":   int(min_assets),
        "opt_tech_report":       tech_report,
        "opt_cov":               cov_arr,
        "opt_stats":             _portfolio_stats(w_arr, mu_arr, cov_arr, rf_rate),
        "opt_frontier":          (get_constrained_frontier(valid, ret_df, rf_rate, max_w, group_limits=gl,
                                                           mu_overrides=ov, extra_limits=xl)
                                  if use_bs else get_frontier_points(valid, ret_df, rf_rate, max_w)),
        "opt_valid_t":           valid,
        "opt_mu":                dict(zip(valid, mu_arr)),
        "opt_vol_assets":        dict(zip(valid, np.sqrt(np.diag(cov_arr)))),
        "opt_universe_used":     sorted(universe),
        "opt_notes":             notes,
        "opt_cur_w":             dict(cur_w),
        "opt_max_w_used":        float(max_w),
        "opt_stability_used":    float(stability),
        "opt_recent_protected":  {t: v for t, v in (recent or {}).items() if t in locked},
        "opt_min_hold_used":     int(min_hold),
        "opt_turnover":          0.5 * sum(abs(w.get(t, 0) - cur_w.get(t, 0))
                                           for t in set(w) | set(cur_w)),
    })
    return True


def _apply_build_defaults(bs: dict) -> None:
    """Una vez por portafolio construido: deja la estrategia, el peso máximo y el resto de controles como en Construir,
    para que optimizar aquí reproduzca lo construido (y no proponga cambios sin motivo)."""
    sig = f"{st.session_state.get('portfolio_name', '')}|{bs.get('built_at')}"
    if st.session_state.get("_bs_applied") == sig:
        return
    st.session_state["_bs_applied"] = sig
    st.session_state.update({
        "opt_strategy": bs.get("strategy", "SmartCluster"), "opt_maxw": int(round(float(bs.get("max_w", 0.2)) * 100)),
        "opt_nclusters": int(bs.get("n_clusters", 4)), "opt_maxcluster": int(round(float(bs.get("max_cluster_w", 0.6)) * 100)),
        "opt_keep_all": False, "opt_limit_n": False,
    })


def _reb_optimizer_panel(hdf: pd.DataFrame, bench: str, rf_rate: float) -> dict | None:
    """Configuración + resultado del optimizador. Devuelve los pesos óptimos o None."""
    import math
    held = hdf["Ticker"].unique().tolist()
    bs = st.session_state.get("build_settings")
    if bs and bs.get("opt_currency") == "MXN":
        _apply_build_defaults(bs)
        _lims = " · ".join(f"{m} {lo:.1%}–{hi:.1%}" for m, (lo, hi) in
                           ((m, tuple(v)) for m, v in bs.get("market_limits", {}).items()))
        st.info(f"🏗️ Este portafolio se construyó en **Construir**: el optimizador trabaja en **pesos**, con **CETES "
                f"{float(bs['cetes']):.2%}** como tasa libre de riesgo, respeta los límites por mercado ({_lims})"
                + (" y fija el retorno de los fondos GBM a CETES" if (bs.get('gbm') or {}).get('enabled') else "")
                + ". Los activos que agregues fuera de ese universo no tienen límite de mercado.")

    with st.container(border=True):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            strategy = st.selectbox(
                "Estrategia", STRATEGIES, key="opt_strategy",
                format_func=lambda s: _STRATEGY_INFO.get(s, (s, ""))[0])
            st.caption(_STRATEGY_INFO.get(strategy, ("", ""))[1])
            extra_raw = st.text_input(
                "Activos adicionales a considerar (separados por coma)",
                placeholder="AAPL, MSFT, GLD", key="opt_extra",
                help="Sin límite de cantidad. Se suman a tus posiciones actuales.")
        extra = [t for t in dict.fromkeys(x.strip().upper() for x in extra_raw.split(","))
                 if t and t not in held]
        universe = held + extra
        n = len(universe)
        with c2:
            lo_w = min(99, max(5, math.ceil(100 / max(n, 1)) + 1))      # con 1 activo el mínimo igualaba al máximo y el slider fallaba
            _clamp_state("opt_maxw", lo_w, 100, 25)
            max_w = st.slider("Peso máximo por activo (%)", min_value=lo_w, max_value=100,
                              key="opt_maxw") / 100
            st.session_state["opt_locked"] = [
                t for t in st.session_state.get("opt_locked", []) if t in universe]
            locked = st.multiselect(
                "🔒 No vender estos activos", options=universe, key="opt_locked",
                help="El optimizador nunca los dejará por debajo de su peso actual.")
            min_hold, recent = _min_hold_control(held)
            locked_eff = [t for t in dict.fromkeys(list(locked) + list(recent)) if t in universe]
            stab_lbl = st.radio(
                "¿Cuánto puede cambiar mi portafolio?", list(_STABILITY_LEVELS),
                key="opt_stability", horizontal=True,
                help="Poco / Moderado: parte de lo que ya tienes y solo propone cambios que "
                     "valgan la pena, así las recomendaciones no se contradicen de un mes a otro. "
                     "Libre: ignora tu portafolio y calcula el ideal desde cero.")
            stability = _STABILITY_LEVELS[stab_lbl]
        st.markdown(
            f"<div style='font-family:{FONT_MONO};font-size:0.74rem;color:{C_MUTED};'>"
            f"Universo ({n} activos): <span style='color:{C_TEXT3};'>{' · '.join(held)}</span>"
            + (f" <span style='color:{C_GREEN};'>+ {' · '.join(extra)}</span>" if extra else "")
            + "</div>", unsafe_allow_html=True)

        with st.expander("Opciones avanzadas"):
            a1, a2 = st.columns(2, gap="large")
            with a1:
                keep_all = st.toggle(
                    "Conservar todas mis posiciones actuales", key="opt_keep_all",
                    help="Activado: ninguna posición actual se liquida por completo. "
                         "Desactivado: el optimizador puede sacar activos del portafolio.")
                limit_n = st.toggle("Limitar el número de posiciones", key="opt_limit_n",
                                    help="Por defecto no hay límite: puedes tener 10, 20 o más.")
                max_assets = None
                if limit_n and n >= 2:
                    _clamp_state("opt_max_assets", 2, n, n)
                    max_assets = int(st.number_input(
                        "Máximo de posiciones en el resultado", min_value=2, max_value=n,
                        step=1, key="opt_max_assets"))
                    if max_assets >= n:
                        max_assets = None
                max_new = None
                if extra:
                    _clamp_state("opt_max_new", 0, len(extra), len(extra))
                    max_new = int(st.number_input(
                        "Máximo de activos nuevos a incorporar", min_value=0,
                        max_value=len(extra), step=1, key="opt_max_new",
                        help="De los adicionales, cuántos pueden entrar como máximo."))
            with a2:
                n_clusters, max_cluster_w = 4, 0.40
                if strategy == "SmartCluster":
                    nc_max = max(2, min(8, n // 2))
                    if nc_max > 2:
                        _clamp_state("opt_nclusters", 2, nc_max, min(4, nc_max))
                        n_clusters = st.slider("Grupos de activos parecidos", min_value=2,
                                               max_value=nc_max, key="opt_nclusters")
                    else:
                        n_clusters = 2
                    lo_c = min(100, max(20, math.ceil(100 / n_clusters) + 5))
                    _clamp_state("opt_maxcluster", lo_c, 100, max(40, lo_c))
                    max_cluster_w = st.slider("Peso máximo por grupo (%)", min_value=lo_c,
                                              max_value=100, key="opt_maxcluster") / 100
                use_tech = st.toggle(
                    "Excluir activos con señal técnica de venta", key="opt_use_tech",
                    help="Calcula RSI, momentum y fundamentales; los de peor puntaje no "
                         "entran al optimizador. Los protegidos nunca se excluyen.")
                tech_min = 35
                if use_tech:
                    tech_min = st.slider("Puntaje mínimo para incluir", min_value=10,
                                         max_value=70, value=35, step=5, key="opt_tech_score")
            min_assets = len(held) if keep_all else 0
            if max_assets is not None and keep_all and max_assets < len(held):
                st.caption("⚠️ El límite de posiciones es menor que las que tienes hoy: "
                           "se liquidarán las de menor peso óptimo.")
                min_assets = 0

        run = st.button("🧠 Calcular pesos óptimos", type="primary", key="run_opt",
                        disabled=(n < 2))
        if n < 2:
            st.caption("Se necesitan al menos 2 activos para optimizar.")

    if run:
        _run_portfolio_optimization(
            hdf, universe, extra, bench, rf_rate, strategy, max_w, list(locked_eff),
            min_assets, max_assets, max_new, n_clusters, max_cluster_w, use_tech, tech_min,
            stability=stability, recent=recent, min_hold=min_hold)

    w = st.session_state.get("opt_weights_generated")
    if not w:
        st.info("Elige la estrategia y presiona **Calcular pesos óptimos**. "
                "El plan de operaciones aparecerá abajo.")
        return None

    if (st.session_state.get("opt_universe_used") != sorted(universe)
            or st.session_state.get("opt_strategy_used") != strategy):
        st.warning("Cambiaste la estrategia o el universo: el resultado de abajo es del "
                   "cálculo anterior. Presiona **Calcular pesos óptimos** para actualizarlo.")
    for note in st.session_state.get("opt_notes", []):
        st.caption("ℹ️ " + note)
    _render_optimizer_summary(hdf, rf_rate)
    return {t: v for t, v in w.items() if v > 0.001}


def _render_optimizer_summary(hdf: pd.DataFrame, rf_rate: float) -> None:
    opt_ret, opt_vol, opt_sharpe = st.session_state["opt_stats"]
    strat   = st.session_state.get("opt_strategy_used", "")
    opt_w   = st.session_state.get("opt_weights_generated", {})
    valid_t = st.session_state.get("opt_valid_t", [])
    mu_d    = st.session_state.get("opt_mu", {})
    vol_d   = st.session_state.get("opt_vol_assets", {})
    locked  = st.session_state.get("opt_locked2", [])
    n_pos   = sum(1 for v in opt_w.values() if v > 0.005)

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("Retorno esperado", f"{opt_ret:.1%}", "anual, estimado",
                      accent=C_GREEN if opt_ret > 0 else C_RED)
    with k2: kpi_card("Volatilidad", f"{opt_vol:.1%}", "anual", accent=C_GOLD)
    with k3: kpi_card("Sharpe", f"{opt_sharpe:.2f}", "retorno por unidad de riesgo",
                      accent=C_BLUE)
    with k4: kpi_card("Cambio propuesto", f"{st.session_state.get('opt_turnover', 0):.0%}",
                      f"del portafolio · {n_pos} posiciones")
    dropped = st.session_state.get("opt_dropped_by_limit", [])
    if dropped:
        st.caption("✂️ Fuera por el límite de posiciones: **" + ", ".join(dropped) + "**. "
                   "Sube el límite o protégelas si quieres conservarlas.")

    tech_rep = st.session_state.get("opt_tech_report", [])
    if tech_rep:
        st.caption("🚫 Excluidos por señal técnica: "
                   + ", ".join(f"**{t}** (puntaje {sc})" for t, sc, _ in tech_rep))

    cb, _ = st.columns([1, 2])
    with cb:
        if st.button("💾 Guardar como mis pesos objetivo", key="adopt_opt_weights",
                     width="stretch",
                     help="Los copia a 'Mis pesos objetivo' para darles seguimiento en el Dashboard"):
            st.session_state["target_weights"] = {k: v for k, v in opt_w.items() if v > 0.001}
            _reb_reset_editor()
            st.session_state["_flash"] = "💾 Pesos óptimos guardados como tus pesos objetivo."
            st.rerun()

    with st.expander("📈 ¿Por qué estos pesos? — frontera eficiente, grupos y explicación"):
        frontier = st.session_state.get("opt_frontier", pd.DataFrame())
        show_cl = strat == "SmartCluster" and "smart_cluster_labels" in st.session_state
        g1, g2 = st.columns(2) if show_cl else (st.container(), None)
        if not frontier.empty:
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scatter(
                x=frontier["Volatilidad"] * 100, y=frontier["Retorno"] * 100, mode="markers",
                marker=dict(color=frontier["Sharpe"], colorscale="Viridis", size=4, opacity=0.5),
                name="Combinaciones posibles",
                hovertemplate="Vol: %{x:.1f}%  Ret: %{y:.1f}%<extra></extra>"))
            fig_ef.add_trace(go.Scatter(
                x=[vol_d.get(t, 0) * 100 for t in valid_t], y=[mu_d.get(t, 0) * 100 for t in valid_t],
                mode="markers+text", text=valid_t, textposition="top center",
                marker=dict(color=C_MUTED, size=8, symbol="circle-open", line=dict(width=1.5)),
                name="Activos", hovertemplate="%{text}<br>Vol:%{x:.1f}% Ret:%{y:.1f}%<extra></extra>"))
            fig_ef.add_trace(go.Scatter(
                x=[opt_vol * 100], y=[opt_ret * 100], mode="markers",
                marker=dict(color=C_GREEN, size=18, symbol="star",
                            line=dict(color="white", width=1.5)), name="Portafolio óptimo"))
            fig_ef.update_layout(
                **_pl(), title="Frontera eficiente", height=360, hovermode="closest",
                xaxis_title="Volatilidad (%)", yaxis_title="Retorno esperado (%)",
                xaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.04)"),
                yaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.04)"),
                legend=dict(bgcolor=f"rgba({RGB_BLACK},0)", orientation="h", y=-0.25))
            with g1:
                show_chart(fig_ef, width="stretch", config=PLOTLY_CONFIG)
        if show_cl:
            sc_labels = st.session_state["smart_cluster_labels"]
            sc_mu, sc_vol = st.session_state["smart_cluster_mu"], st.session_state["smart_cluster_vol"]
            ccols = [C_BLUE, C_GREEN, C_GOLD, C_RED, C_PURPLE, C_ORANGE, C_CYAN, C_PINK]
            fig_sc = go.Figure()
            for k in sorted(set(sc_labels.values())):
                tk = [t for t, lbl in sc_labels.items() if lbl == k and t in sc_mu]
                fig_sc.add_trace(go.Scatter(
                    x=[sc_vol[t] * 100 for t in tk], y=[sc_mu[t] * 100 for t in tk],
                    mode="markers+text", name=f"Grupo {k + 1}", text=tk, textposition="top center",
                    marker=dict(size=[max(12, opt_w.get(t, 0) * 200) for t in tk],
                                color=ccols[k % len(ccols)], line=dict(color="white", width=1))))
            fig_sc.update_layout(
                **_pl(), title="Grupos de activos parecidos (tamaño = peso)", height=360,
                hovermode="closest", xaxis_title="Volatilidad (%)", yaxis_title="Retorno (%)",
                xaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.04)"),
                yaxis=dict(gridcolor=f"rgba({RGB_TEXT},0.04)"),
                legend=dict(bgcolor=f"rgba({RGB_BLACK},0)", orientation="h", y=-0.25))
            with g2:
                show_chart(fig_sc, width="stretch", config=PLOTLY_CONFIG)

        cur_w, _ = _current_weights(hdf, fetch_live_prices(tuple(sorted(hdf["Ticker"].tolist()))))
        min_used = st.session_state.get("opt_min_assets_used", 0)
        t_rules, t_ai = st.tabs(["📋 Explicación por reglas", "🤖 Narrativa con IA"])
        with t_rules:
            if valid_t:
                vol_arr = np.array([vol_d.get(t, 0) for t in valid_t])
                cov = st.session_state.get("opt_cov")
                if cov is None or len(cov) != len(valid_t):
                    cov = np.diag(vol_arr ** 2)
                st.markdown(_build_rebalance_explanation(
                    valid_tickers=valid_t, opt_weights=opt_w, current_weights=cur_w,
                    mu_arr=np.array([mu_d.get(t, 0) for t in valid_t]), cov_arr=cov,
                    rf=rf_rate, strategy=strat, locked=locked, min_assets=min_used,
                    max_w=st.session_state.get("opt_max_w_used"),
                    stability=st.session_state.get("opt_stability_used", 0.0),
                    dropped=dropped,
                    recent=st.session_state.get("opt_recent_protected", {}),
                    min_hold_days=st.session_state.get("opt_min_hold_used", 0)))
        with t_ai:
            ai_key = "ai_rebalance_explanation"
            gen = st.button("✨ Generar con IA", type="primary", key="gen_reb_ai")
            if gen:
                with st.spinner("Claude analizando…"):
                    st.session_state[ai_key] = _call_claude(_build_rebalance_ai_prompt(
                        strategy=strat, opt_weights=opt_w, current_weights=cur_w,
                        mu_dict=mu_d, vol_dict=vol_d, opt_ret=opt_ret, opt_vol=opt_vol,
                        opt_sharpe=opt_sharpe, locked=locked, min_assets=min_used),
                        max_tokens=3000)
            if ai_key in st.session_state:
                st.markdown(st.session_state[ai_key].replace("$", "\\$"))
            elif not (_load_anthropic_key() or st.session_state.get("anthropic_api_key", "")):
                st.caption("Configura tu API Key en ⚙️ Configuración (barra lateral).")


def tab_rebalance() -> None:
    hdf = holdings_df()
    # Sin posiciones pero con pesos objetivo (portafolio recién construido): se arma el plan de compra inicial
    initial_plan = hdf.empty and bool(st.session_state.get("target_weights") or {})
    if hdf.empty and not initial_plan:
        empty_state("Nada que rebalancear todavía", "Agrega tus posiciones en Portfolio y aquí podrás planear compras y ventas.", "⚖️", "Portfolio → Nueva transacción")
        return

    bench   = st.session_state.get("benchmark", "SPY")
    rf_rate = st.session_state.get("rf_rate", 0.04)
    _bs = st.session_state.get("build_settings")
    if _bs and _bs.get("opt_currency") == "MXN":
        rf_rate = float(_bs.get("rf", rf_rate))          # portafolio construido: CETES guardado, no la tasa de la barra lateral

    # Tickers enviados desde "Buscar ideas" → abrir el optimizador con ellos
    pend = st.session_state.pop("_pending_opt_extra", None)
    if pend:
        cur = [t.strip().upper() for t in st.session_state.get("opt_extra", "").split(",")
               if t.strip()]
        st.session_state["opt_extra"]  = ", ".join(dict.fromkeys(cur + list(pend)))
        st.session_state["reb_view"]   = _REB_VIEWS[0]
        st.session_state["reb_source"] = _REB_SOURCES[1]

    if st.session_state.pop("_reb_goto_opt", False):
        st.session_state["reb_view"]   = _REB_VIEWS[0]
        st.session_state["reb_source"] = _REB_SOURCES[1]

    view = "" if initial_plan else st.radio("Sección", _REB_VIEWS, key="reb_view", horizontal=True,
                                            label_visibility="collapsed")
    if initial_plan:
        st.info("Todavía no tienes posiciones: este es tu **plan de compra inicial**. Indica abajo cuánto dinero "
                "vas a invertir y compra lo que sale en el plan; luego registra las compras (botón ✅ del plan).")

    if view == _REB_VIEWS[1]:
        st.caption("Encuentra candidatos y mándalos al optimizador con un clic.")
        idea = st.radio("Herramienta", _REB_IDEAS, key="reb_idea", horizontal=True,
                        label_visibility="collapsed")
        if idea == _REB_IDEAS[0]:
            _render_swap_advisor(hdf)
        else:
            _render_discovery_tab()
        return

    if view == _REB_VIEWS[2]:
        render_whatif(hdf, on_adopt=_reb_reset_editor)
        return

    held = hdf["Ticker"].tolist()
    prices_held = fetch_live_prices(tuple(sorted(held)))
    cur_w, nav = _current_weights(hdf, prices_held)
    if nav <= 0 and not initial_plan:
        st.error("No se pudieron obtener precios de tus posiciones. Intenta de nuevo en un momento.")
        return

    cfg = _reb_settings()

    section("1 · ¿A QUÉ PESOS QUIERES LLEGAR?")
    source = _REB_SOURCES[0] if initial_plan else st.radio(
        "Origen de los pesos", _REB_SOURCES, key="reb_source", horizontal=True, label_visibility="collapsed")
    if source == _REB_SOURCES[0]:
        weights = _reb_manual_weights(hdf, cur_w)
    else:
        weights = _reb_optimizer_panel(hdf, bench, rf_rate)

    section("2 · PLAN DE OPERACIONES")
    if not weights:
        st.caption("Aparecerá aquí en cuanto haya pesos objetivo válidos.")
        return

    prices = fetch_live_prices(tuple(sorted(set(held) | set(weights))))
    no_px = [t for t in weights if float(prices.get(t, {}).get("price", 0) or 0) <= 0]
    if no_px:
        st.warning(f"Sin precio disponible para **{', '.join(no_px)}** (revisa el ticker). "
                   "Se excluyeron y el resto se re-escaló a 100%.")
        weights = {t: w for t, w in weights.items() if t not in no_px}
        tot = sum(weights.values())
        if tot <= 0:
            return
        weights = {t: w / tot for t, w in weights.items()}

    result = calculate_rebalance(
        holdings=hdf, target_weights=weights, prices=prices,
        new_capital=cfg["capital"], mode="passive" if cfg["passive"] else "active",
        min_trade_usd=cfg["min_trade"], commission_per_trade=cfg["commission"],
        drift_threshold=cfg["drift"], fee_fn=_saved_fee_fn(),
    )
    if initial_plan and cfg["capital"] <= 0:
        st.info("Indica el **dinero nuevo a invertir** (arriba, en USD) para generar el plan de compra inicial.")
        return
    if cfg["passive"] and cfg["capital"] <= 0 and not initial_plan:
        st.info("En modo **Solo comprar** necesitas indicar dinero nuevo a invertir "
                "(arriba) para que haya operaciones.")
    _render_rebalance_result(result, new_capital=cfg["capital"], key_prefix="reb")


def _render_swap_advisor(hdf: pd.DataFrame) -> None:
    section("SMART SWAP ADVISOR")
    st.caption(
        "Analiza todas tus posiciones con técnico + fundamental, "
        "busca candidatos automáticamente y propone swaps específicos "
        "que puedes aprobar o rechazar uno a uno."
    )

    col_s1, col_s2 = st.columns([1, 2], gap="large")

    with col_s1:
        section("CONFIGURACIÓN")

        n_candidates = st.slider("Candidatos a escanear:", 5, 30, 12, key="sw_ncand")
        candidate_pool_raw = st.text_input(
            "Pool manual (opcional, coma):",
            placeholder="NVDA, META, AAPL…",
            key="sw_pool",
            help="Vacío = escanea automáticamente el S&P 500.",
        )
        tech_w2    = st.slider("Peso análisis técnico (%):", 20, 80, 55, key="sw_tw") / 100
        fund_w2    = 1 - tech_w2
        sell_thr   = st.slider("Score mín. para mantener:", 20, 60, 35, key="sw_sell",
                               help="Posiciones bajo este score se marcan como candidatas a venta.")
        buy_thr    = st.slider("Score mín. para comprar:", 55, 85, 62, key="sw_buy")
        max_swaps  = st.slider("Máx. swaps a proponer:", 1, 5, 1, key="sw_maxswaps")

        # Locked tickers (no vender aunque el score sea bajo)
        tickers_now = hdf["Ticker"].unique().tolist() if not hdf.empty else []
        sw_locked   = st.multiselect(
            "🔒 No vender nunca:",
            options=tickers_now,
            default=[],
            key="sw_locked",
            help="Estas posiciones NO aparecerán como candidatas a venta aunque tengan score bajo.",
        )
        _sw_hold, sw_recent = _min_hold_control(tickers_now)
        sw_locked = list(dict.fromkeys(list(sw_locked) + list(sw_recent)))

        period_days2 = st.selectbox("Período análisis:", [90, 180, 365], index=1,
                                    key="sw_days", format_func=lambda d: f"{d} días")

        run_sw = st.button("🔍 Analizar & Generar Swaps", type="primary",
                           width="stretch", key="run_sw")

    with col_s2:
        if run_sw or "sw_result" in st.session_state:
            if run_sw:
                end_sw   = _today_dt()
                start_sw = end_sw - timedelta(days=period_days2)

                # Analizar posiciones actuales
                with st.spinner("Analizando posiciones actuales…"):
                    curr_scores = analyze_candidates(
                        tickers_now,
                        start_sw.strftime("%Y-%m-%d"),
                        end_sw.strftime("%Y-%m-%d"),
                    )

                # Seleccionar candidatos a venta (bajo score, no locked)
                sells_pool = []
                if not curr_scores.empty:
                    for t in tickers_now:
                        if t in sw_locked:
                            continue
                        if t in curr_scores.index:
                            sc = curr_scores.loc[t]
                            score = (sc.get("Tech Score", 50) * tech_w2 +
                                     sc.get("Fund. Score", 50) * fund_w2)
                            if score < sell_thr:
                                sells_pool.append((t, round(score), sc))

                sells_pool.sort(key=lambda x: x[1])  # peor primero

                # Buscar candidatos de compra
                pool_raw2 = [t.strip().upper()
                             for t in candidate_pool_raw.replace("\n"," ").split(",")
                             if t.strip()]
                if not pool_raw2:
                    import random as _rnd2
                    _avail2 = [t for t in UNIVERSE if t not in tickers_now]
                    _seed2  = int(_today_dt().strftime("%Y%m%d"))
                    _rng2   = _rnd2.Random(_seed2)
                    _rng2.shuffle(_avail2)
                    pool_raw2 = _avail2[:n_candidates * 6]   # pool amplio
                candidates2 = [t for t in pool_raw2 if t not in tickers_now][:n_candidates * 3]

                with st.spinner(f"Escaneando {len(candidates2)} candidatos…"):
                    cand_scores = analyze_candidates(
                        candidates2,
                        start_sw.strftime("%Y-%m-%d"),
                        end_sw.strftime("%Y-%m-%d"),
                    )

                # Recalcular score con pesos del usuario
                if not cand_scores.empty:
                    cand_scores["_score"] = (
                        cand_scores["Tech Score"] * tech_w2 +
                        cand_scores["Fund. Score"] * fund_w2
                    )
                    top_buys = (cand_scores[cand_scores["_score"] >= buy_thr]
                                .sort_values("_score", ascending=False)
                                .head(max_swaps * 2))
                else:
                    top_buys = pd.DataFrame()

                # Recalcular score para posiciones actuales también
                if not curr_scores.empty:
                    curr_scores["_score"] = (
                        curr_scores["Tech Score"] * tech_w2 +
                        curr_scores["Fund. Score"] * fund_w2
                    )

                st.session_state["sw_result"] = {
                    "sells_pool": sells_pool,
                    "top_buys":   top_buys,
                    "curr_scores": curr_scores,
                    "cand_scores": cand_scores,
                    "max_swaps":  max_swaps,
                    "sw_locked":  sw_locked,
                    "sw_recent":  sorted(sw_recent),
                    "tech_w": tech_w2,
                    "fund_w": fund_w2,
                }
                # Reset per-swap decisions whenever a fresh analysis runs
                st.session_state["sw_decisions"] = {}

            res = st.session_state.get("sw_result", {})
            sells_pool  = res.get("sells_pool", [])
            top_buys    = res.get("top_buys", pd.DataFrame())
            curr_scores = res.get("curr_scores", pd.DataFrame())

            # ── Estado de posiciones actuales ─────────────
            section("ESTADO DE TUS POSICIONES")
            if not curr_scores.empty:
                df_curr = curr_scores.copy()
                df_curr["Mom 3M"] = pd.to_numeric(df_curr["Mom 3M"], errors="coerce") * 100
                df_curr["Score"] = df_curr["_score"].round(0).astype(int) if "_score" in df_curr.columns else 50
                df_curr["Estado"] = df_curr.apply(lambda r: (
                    "🛡 Compra reciente" if r.name in res.get("sw_recent", [])
                    else "🔒 Protegida" if r.name in res.get("sw_locked", [])
                    else ("🔴 Candidata a venta" if r["Score"] < sell_thr
                          else ("🟡 Vigilar" if r["Score"] < (sell_thr + 10)
                                else "🟢 OK"))),
                    axis=1
                )
                st.dataframe(
                    df_curr[["Score","Estado","Señal","Tech Score",
                             "Fund. Score","RSI","Mom 3M","Ret. Período"]].reset_index(),
                    column_config={
                        "Ticker":      st.column_config.TextColumn("Ticker", width="small"),
                        "Score":       st.column_config.ProgressColumn("Score", format="%d",
                                                                        min_value=0, max_value=100),
                        "Estado":      st.column_config.TextColumn("Estado"),
                        "Señal":       st.column_config.TextColumn("Señal"),
                        "Tech Score":  st.column_config.NumberColumn("Técnico", format="%d"),
                        "Fund. Score": st.column_config.NumberColumn("Fundamental", format="%d"),
                        "RSI":         st.column_config.NumberColumn("RSI", format="%.1f"),
                        "Mom 3M":      st.column_config.NumberColumn("Mom 3M", format="%.1f%%"),
                        "Ret. Período":st.column_config.NumberColumn("Ret. %", format="%.1f%%"),
                    },
                    hide_index=True, width="stretch",
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Swaps propuestos ──────────────────────────
            section("SWAPS PROPUESTOS")

            # Per-swap decisions: {swap_index: True=accepted / False=rejected}
            sw_decisions = st.session_state.get("sw_decisions", {})

            if not sells_pool and top_buys.empty:
                st.success("✅ Todas tus posiciones tienen score aceptable y no hay "
                           "candidatos superiores. No se proponen swaps.")
            else:
                # Construir pares SELL → BUY
                n_pairs   = min(res.get("max_swaps", 3), max(len(sells_pool), 1))
                sell_list = [s[0] for s in sells_pool[:n_pairs]]
                buy_list  = (top_buys.index.tolist()[:n_pairs]
                             if not top_buys.empty else [])

                if not sell_list:
                    st.info("✅ Ninguna posición está por debajo del umbral de venta — "
                            "tu portafolio tiene señales técnicas/fundamentales aceptables. "
                            "Si quieres ver más candidatas a venta, **sube** el slider "
                            "'Score mín. para mantener' (ej. a 45–55).")
                if not buy_list:
                    st.info("Sin candidatos con score alto suficiente. "
                            "Baja el umbral 'Score mín. para comprar' o amplía el pool.")

                # ── Renderizar cada par con botones de decisión ──
                for i, (sell_t, sell_score, sell_row) in enumerate(sells_pool[:n_pairs]):
                    buy_t     = buy_list[i] if i < len(buy_list) else None
                    buy_row   = (top_buys.loc[buy_t]
                                 if buy_t and buy_t in top_buys.index else None)
                    buy_score = int(buy_row["_score"]) if buy_row is not None else None

                    sell_sig   = sell_row.get("Señal","—") if hasattr(sell_row,"get") else "—"
                    sell_ret   = sell_row.get("Ret. Período") if hasattr(sell_row,"get") else None
                    sell_ret_s = f"{sell_ret:+.1f}%" if sell_ret is not None else "n/d"

                    buy_sig   = (buy_row.get("Señal","—")
                                 if buy_row is not None and hasattr(buy_row,"get") else "—")
                    buy_ret   = (buy_row.get("Ret. Período")
                                 if buy_row is not None and hasattr(buy_row,"get") else None)
                    buy_ret_s = f"{buy_ret:+.1f}%" if buy_ret is not None else "n/d"

                    decision = sw_decisions.get(i)  # None=pending, True=accepted, False=rejected

                    # Card visual state based on decision
                    if decision is True:
                        card_border  = f"rgba({RGB_GREEN},0.45)"
                        card_bg      = f"rgba({RGB_GREEN},0.04)"
                        status_badge = (f"<span style='background:rgba({RGB_GREEN},0.15);"
                                        f"color:{C_GREEN};padding:2px 10px;border-radius:20px;"
                                        "font-size:0.7rem;font-weight:700;'>✅ ACEPTADO</span>")
                    elif decision is False:
                        card_border  = f"rgba({RGB_MUTED},0.25)"
                        card_bg      = f"rgba({RGB_CARD2},0.6)"
                        status_badge = (f"<span style='background:rgba({RGB_MUTED},0.15);"
                                        f"color:{C_MUTED};padding:2px 10px;border-radius:20px;"
                                        "font-size:0.7rem;font-weight:700;'>❌ RECHAZADO</span>")
                    else:
                        card_border  = f"rgba({RGB_TEXT},0.08)"
                        card_bg      = f"rgba({RGB_CARD},0.85)"
                        status_badge = (f"<span style='background:rgba({RGB_GOLD},0.15);"
                                        f"color:{C_GOLD};padding:2px 10px;border-radius:20px;"
                                        "font-size:0.7rem;font-weight:700;'>⏳ PENDIENTE</span>")

                    # Pre-build buy panel HTML to avoid backslash in f-string
                    if buy_t:
                        buy_name_html  = (f"<div style='font-size:1.3rem;font-weight:800;"
                                          f"color:{C_TEXT};font-family:{FONT_MONO};'>"
                                          f"{buy_t}</div>")
                        buy_sig_html   = (f"<div style='font-size:0.78rem;color:{C_TEXT2};"
                                          f"margin-top:4px;'>{buy_sig}</div>")
                        buy_score_clr  = f"color:{C_GREEN};"
                        buy_score_html = (f"<div style='font-size:0.72rem;color:{C_MUTED};"
                                          f"margin-top:2px;'>Ret: {buy_ret_s} &nbsp;·&nbsp; "
                                          f"Score: <span style='{buy_score_clr}'>"
                                          f"{buy_score}</span></div>"
                                          if buy_score is not None else "")
                    else:
                        buy_name_html  = (f"<div style='font-size:0.85rem;color:{C_MUTED};'>"
                                          "Sin candidato disponible</div>")
                        buy_sig_html   = ""
                        buy_score_html = ""

                    st.markdown(f"""
<div style="background:{card_bg};border:1px solid {card_border};
        border-radius:10px;padding:18px 20px;margin-bottom:6px;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
<div style="font-size:0.62rem;font-weight:700;letter-spacing:2px;color:{C_DIM};
            text-transform:uppercase;font-family:{FONT_MONO};">SWAP #{i+1}</div>
{status_badge}
  </div>
  <div style="display:grid;grid-template-columns:1fr 40px 1fr;gap:12px;align-items:center;">
<div style="background:rgba({RGB_RED},0.07);border:1px solid rgba({RGB_RED},0.2);
            border-radius:12px;padding:14px 16px;">
  <div style="font-size:0.65rem;color:{C_RED};text-transform:uppercase;
              letter-spacing:1px;font-family:{FONT_MONO};margin-bottom:6px;">VENDER</div>
  <div style="font-size:1.3rem;font-weight:800;color:{C_TEXT};
              font-family:{FONT_MONO};">{sell_t}</div>
  <div style="font-size:0.78rem;color:{C_TEXT2};margin-top:4px;">{sell_sig}</div>
  <div style="font-size:0.72rem;color:{C_MUTED};margin-top:2px;">
    Ret: {sell_ret_s} &nbsp;·&nbsp; Score: <span style="color:{C_RED};">{sell_score}</span>
  </div>
</div>
<div style="text-align:center;font-size:1.4rem;color:{C_DIM};">→</div>
<div style="background:rgba({RGB_GREEN},0.07);border:1px solid rgba({RGB_GREEN},0.2);
            border-radius:12px;padding:14px 16px;">
  <div style="font-size:0.65rem;color:{C_GREEN};text-transform:uppercase;
              letter-spacing:1px;font-family:{FONT_MONO};margin-bottom:6px;">COMPRAR</div>
  {buy_name_html}
  {buy_sig_html}
  {buy_score_html}
</div>
  </div>
</div>""", unsafe_allow_html=True)

                    # Accept / Reject buttons (or Undo if already decided)
                    if decision is None:
                        _bc1, _bc2, _bc3 = st.columns([2, 1, 1])
                        with _bc2:
                            if st.button("✅ Aceptar", key=f"sw_accept_{i}",
                                         type="primary", width="stretch"):
                                st.session_state.setdefault("sw_decisions", {})[i] = True
                                st.rerun()
                        with _bc3:
                            if st.button("❌ Rechazar", key=f"sw_reject_{i}",
                                         width="stretch"):
                                st.session_state.setdefault("sw_decisions", {})[i] = False
                                st.rerun()
                    else:
                        _, _bundo = st.columns([5, 1])
                        with _bundo:
                            if st.button("↩️ Deshacer", key=f"sw_undo_{i}",
                                         width="stretch"):
                                st.session_state["sw_decisions"].pop(i, None)
                                st.rerun()
                    st.markdown("<div style='margin-bottom:4px;'></div>",
                                unsafe_allow_html=True)

                # Tabla completa de candidatos
                if not top_buys.empty:
                    with st.expander(f"📋 Todos los candidatos analizados ({len(top_buys)})"):
                        disp_cand = top_buys[["_score","Señal","Tech Score",
                                               "Fund. Score","RSI","Mom 3M","Ret. Período"]].copy()
                        disp_cand = disp_cand.rename(columns={"_score":"Score"})
                        disp_cand["Mom 3M"] = pd.to_numeric(disp_cand["Mom 3M"], errors="coerce") * 100
                        st.dataframe(
                            disp_cand.reset_index(),
                            column_config={
                                "Ticker":      st.column_config.TextColumn("Ticker", width="small"),
                                "Score":       st.column_config.ProgressColumn("Score", format="%.0f",
                                                                                min_value=0, max_value=100),
                                "Señal":       st.column_config.TextColumn("Señal"),
                                "Tech Score":  st.column_config.NumberColumn("Técnico", format="%d"),
                                "Fund. Score": st.column_config.NumberColumn("Fundamental", format="%d"),
                                "RSI":         st.column_config.NumberColumn("RSI", format="%.1f"),
                                "Mom 3M":      st.column_config.NumberColumn("Mom 3M", format="%.1f%%"),
                                "Ret. Período":st.column_config.NumberColumn("Ret. %", format="%.1f%%"),
                            },
                            hide_index=True, width="stretch",
                        )

                # ── Resumen y acción sobre swaps aceptados ─
                accepted_idx = [idx for idx, v in sw_decisions.items() if v is True]
                if accepted_idx:
                    st.markdown("<br>", unsafe_allow_html=True)
                    section("RESUMEN — SWAPS ACEPTADOS")

                    for idx in sorted(accepted_idx):
                        if idx >= len(sells_pool[:n_pairs]):
                            continue
                        _st, _ss, _ = sells_pool[idx]
                        _bt = buy_list[idx] if idx < len(buy_list) else None
                        if _bt:
                            st.markdown(
                                f"**Swap #{idx+1}:** Vender `{_st}` (score {_ss})"
                                f" → Comprar `{_bt}`"
                            )
                        else:
                            st.markdown(
                                f"**Swap #{idx+1}:** Vender `{_st}` (score {_ss})"
                                f" — sin candidato de compra disponible"
                            )

                    accepted_buys = [buy_list[idx] for idx in sorted(accepted_idx)
                                     if idx < len(buy_list) and buy_list[idx]]
                    if accepted_buys:
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown(
                            "<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
                            f"color:{C_DIM};text-transform:uppercase;font-family:{FONT_MONO};"
                            "margin-bottom:8px;'>LLEVAR AL OPTIMIZADOR</div>",
                            unsafe_allow_html=True)
                        st.caption(
                            "Solo los swaps **aceptados** se añaden al universo del "
                            "**🧠 Optimizador** para que el algoritmo decida "
                            "el peso óptimo de cada uno.")
                        st.code(", ".join(accepted_buys), language=None)
                        if st.button("➕ Agregar aceptados al universo de optimización",
                                     type="primary", width="stretch",
                                     key="sw_to_opt"):
                            st.session_state["_pending_opt_extra"] = list(accepted_buys)
                            st.session_state["_flash"] = (
                                f"✅ {', '.join(accepted_buys)} añadidos al universo de "
                                "🧠 Optimizador.")
                            st.rerun()
        else:
            st.info("Configura los parámetros y presiona **Analizar & Generar Swaps**.")


# ─────────────────────────────────────────────────────────────
# Plan de operaciones (resultado del rebalanceo)
# ─────────────────────────────────────────────────────────────

def _order_price(t: dict) -> tuple[float, str]:
    """Precio de una orden en la MONEDA EN QUE SE CAPTURA/OPERA: tickers .MX en pesos (como en el broker y en
    el log), el resto en dólares. Devuelve (precio, 'MXN' | 'USD'). Los montos del plan siguen en USD."""
    usd = float(t.get("Precio", 0.0) or 0.0)
    tk = t.get("Ticker", "")
    if not is_mxn_ticker(tk):
        return usd, "USD"
    lp = fetch_live_prices((tk,)).get(tk, {})
    return float(lp.get("price_native") or 0.0), "MXN"


def _render_rebalance_result(result: dict, new_capital: float = 0.0,
                             key_prefix: str = "reb") -> None:
    if not result.get("ok"):
        st.error(result.get("error", "Error desconocido."))
        return

    trades = result.get("trades", [])
    sells  = [t for t in trades if t["Acción"] == "SELL"]
    buys   = [t for t in trades if t["Acción"] == "BUY"]
    holds  = [t for t in trades if t["Acción"] == "HOLD"]
    orders = sells + buys
    D = "&#36;"   # "$" escapado: dos signos en una línea se interpretarían como fórmula

    def _why(t: dict) -> str:
        # El detalle "6.5% → 15.0%" ya está en la columna de pesos: no repetirlo
        import re
        return re.sub(r" · \d+\.\d%\s*→\s*\d+\.\d%", "", t.get("Razón", "")).replace("$", D)

    if not orders:
        st.success("✅ Tu portafolio ya está alineado con el objetivo: no hace falta operar.")
    else:
        sells_tot, buys_tot = result["sells_total"], result["buys_total"]
        comm = result.get("estimated_commissions", 0) or 0
        net = buys_tot - sells_tot + comm          # efectivo que hay que poner
        if net > 0.5:
            cash_lbl, cash_val, cash_clr = "Efectivo a aportar", f"{D}{net:,.2f}", C_BLUE
            cash_sub = (f"de tus {D}{new_capital:,.0f} nuevos" if new_capital > 0
                        else "no cubierto por las ventas")
        elif net < -0.5:
            cash_lbl, cash_val, cash_clr = "Efectivo que sobra", f"{D}{-net:,.2f}", C_GREEN
            cash_sub = "queda libre tras operar"
        else:
            cash_lbl, cash_val, cash_clr = "Efectivo neto", f"{D}0", C_MUTED
            cash_sub = "las ventas pagan las compras"

        def _stat(label, value, sub, clr):
            return (f"<div style='flex:1;min-width:150px;background:rgba({RGB_TEXT},0.03);"
                    f"border:1px solid rgba({RGB_TEXT},0.08);border-radius:12px;padding:12px 16px;'>"
                    f"<div style='font-size:0.6rem;letter-spacing:1px;color:{C_MUTED};"
                    f"text-transform:uppercase;'>{label}</div>"
                    f"<div style='font-size:1.25rem;font-weight:700;color:{clr};line-height:1.3;'>{value}</div>"
                    f"<div style='font-size:0.68rem;color:{C_DIM};'>{sub}</div></div>")

        st.markdown(
            f"<div style='display:flex;gap:10px;flex-wrap:wrap;font-family:{FONT_MONO};"
            "margin-bottom:12px;'>"
            + _stat("Vender", f"{D}{sells_tot:,.2f}",
                    f"{len(sells)} orden{'es' if len(sells) != 1 else ''}", C_RED if sells else C_MUTED)
            + _stat("Comprar", f"{D}{buys_tot:,.2f}",
                    f"{len(buys)} orden{'es' if len(buys) != 1 else ''}", C_GREEN if buys else C_MUTED)
            + _stat(cash_lbl, cash_val, cash_sub, cash_clr)
            + _stat("Rotación", f"{result['turnover']:.1%}",
                    (f"comisiones {D}{comm:,.2f}" if comm > 0 else "del portafolio que se vende"),
                    C_GOLD)
            + "</div>",
            unsafe_allow_html=True,
        )

        # ── Una sola tabla de órdenes: primero ventas, luego compras ──
        max_w = max([max(t["Peso Actual"], t["Peso Objetivo"]) for t in orders] + [0.01])
        rows_html = ""
        for i, t in enumerate(orders, 1):
            sell = t["Acción"] == "SELL"
            clr, rgb = (C_RED, "226,103,74") if sell else (C_GREEN, "63,191,143")
            wa, wo = t["Peso Actual"], t["Peso Objetivo"]
            bar = (f"<div style='position:relative;height:6px;background:rgba({RGB_TEXT},0.06);"
                   f"border-radius:3px;margin-top:4px;min-width:90px;'>"
                   f"<div style='position:absolute;left:0;top:0;height:6px;border-radius:3px;"
                   f"width:{wa / max_w * 100:.0f}%;background:rgba({RGB_MUTED},0.55);'></div>"
                   f"<div style='position:absolute;top:-2px;height:10px;width:2px;"
                   f"left:{min(wo / max_w * 100, 99):.0f}%;background:{clr};'></div></div>")
            rows_html += (
                f"<tr style='border-bottom:1px solid rgba({RGB_TEXT},0.05);'>"
                f"<td style='padding:9px 10px;color:{C_DIM};'>{i}</td>"
                f"<td style='padding:9px 10px;'><span style='background:rgba({rgb},0.14);color:{clr};"
                f"border-radius:6px;padding:3px 9px;font-weight:700;font-size:0.72rem;'>"
                f"{'VENDER' if sell else 'COMPRAR'}</span></td>"
                f"<td style='padding:9px 10px;color:{C_TEXT};font-weight:700;'>{t['Ticker']}</td>"
                f"<td style='padding:9px 10px;text-align:right;color:{clr};font-weight:700;'>"
                f"{D}{abs(t['Delta USD']):,.2f}</td>"
                f"<td style='padding:9px 10px;text-align:right;color:{C_TEXT3};'>{abs(t.get('Acciones', 0)):.4f}</td>"
                f"<td style='padding:9px 10px;text-align:right;color:{C_MUTED};'>"
                f"{('MX' + D) if _order_price(t)[1] == 'MXN' else D}{_order_price(t)[0]:,.2f}</td>"
                f"<td style='padding:9px 10px;color:{C_TEXT3};white-space:nowrap;'>"
                f"{wa:.1%} → <b style='color:{C_TEXT};'>{wo:.1%}</b>{bar}</td>"
                f"<td style='padding:9px 10px;color:{C_MUTED};font-family:{FONT_SANS};"
                f"font-size:0.74rem;'>{_why(t)}</td></tr>"
            )
        th = (f"padding:8px 10px;font-size:0.62rem;letter-spacing:.8px;color:{C_DIM};"
              "text-transform:uppercase;font-weight:700;white-space:nowrap;")
        st.markdown(
            f"<div style='overflow-x:auto;border:1px solid rgba({RGB_TEXT},0.08);border-radius:10px;'>"
            f"<table style='width:100%;border-collapse:collapse;font-family:{FONT_MONO};"
            f"font-size:0.8rem;'><thead><tr style='background:rgba({RGB_TEXT},0.03);'>"
            f"<th style='{th}text-align:left;'>#</th><th style='{th}text-align:left;'>Orden</th>"
            f"<th style='{th}text-align:left;'>Ticker</th><th style='{th}text-align:right;'>Monto USD</th>"
            f"<th style='{th}text-align:right;'>Títulos</th><th style='{th}text-align:right;'>Precio{' (MX$ si .MX)' if any(is_mxn_ticker(o['Ticker']) for o in orders) else ''}</th>"
            f"<th style='{th}text-align:left;'>Peso: hoy → objetivo</th>"
            f"<th style='{th}text-align:left;'>Motivo</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table></div>"
            f"<div style='font-size:0.68rem;color:{C_DIM};margin:6px 2px 12px;'>"
            "Ejecuta primero las ventas y luego las compras. En tu broker captura el "
            "<b>Monto USD</b> (o los títulos si no acepta montos). La marca de color en la barra "
            "es el peso objetivo.</div>",
            unsafe_allow_html=True,
        )

        swaps = result.get("swap_pairs", [])
        if swaps:
            st.caption("🔄 Swaps (la venta financia la compra): " + " · ".join(
                f"**{sp['sell']}** → **{sp['buy']}**" for sp in swaps))

        exec_df = pd.DataFrame([{
            "Ticker": t["Ticker"], "Acción": t["Acción"], "Monto $": round(abs(t["Delta USD"]), 2),
            "Títulos": round(abs(t.get("Acciones", 0)), 6), "Precio": round(_order_price(t)[0], 4),
            "Moneda": _order_price(t)[1], "Razón": t.get("Razón", ""),
        } for t in orders])
        a1, a2, _ = st.columns([1.3, 1, 1.2])
        with a2:
            st.download_button(
                "⬇️ Descargar (.csv)", data=exec_df.to_csv(index=False), width="stretch",
                file_name=f"rebalanceo_{_now_mx().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key=f"{key_prefix}_dl_plan")
        with a1:
            with st.popover("✅ Ya las ejecuté — registrar en mi log", width="stretch"):
                st.caption("Se agregan como compras/ventas. Corrige títulos o precio si tu broker "
                           "ejecutó distinto; pon 0 títulos para omitir una orden.")
                held = holdings_df().set_index("Ticker")["Shares"].to_dict()
                reg_df = pd.DataFrame([{
                    "Ticker":  t["Ticker"],
                    "Tipo":    t["Acción"],
                    "Títulos": round(min(abs(t.get("Acciones", 0)), held.get(t["Ticker"], 0.0))
                                     if t["Acción"] == "SELL" else abs(t.get("Acciones", 0)), 6),
                    "Precio":  round(_order_price(t)[0], 4),
                } for t in orders])
                reg_edit = st.data_editor(
                    reg_df, hide_index=True, width="stretch", key=f"{key_prefix}_reg_ed",
                    disabled=["Ticker", "Tipo"],
                    column_config={
                        "Títulos": st.column_config.NumberColumn(format="%.6f", min_value=0),
                        "Precio":  st.column_config.NumberColumn(
                            format="%.4f", min_value=0,
                            help="Tickers .MX en pesos (MXN); los demás en dólares (USD)."),
                    },
                )
                reg_date = st.date_input("Fecha de ejecución:", value=_today_mx(),
                                         key=f"{key_prefix}_reg_dt")
                valid_rows = reg_edit[(reg_edit["Títulos"] > 0) & (reg_edit["Precio"] > 0)]
                if st.button(f"Registrar {len(valid_rows)} operación(es)", type="primary",
                             key=f"{key_prefix}_reg_btn", disabled=valid_rows.empty):
                    _push_undo("registrar rebalanceo")
                    new_rows = [{
                        "Ticker": r["Ticker"], "Type": r["Tipo"],
                        "Shares": float(min(r["Títulos"], held.get(r["Ticker"], 0.0))
                                        if r["Tipo"] == "SELL" else r["Títulos"]),
                        "Price": float(r["Precio"]), "Date": str(reg_date),
                        "Notes": "Rebalanceo ejecutado",
                    } for _, r in valid_rows.iterrows()]
                    st.session_state["transactions"] = (
                        list(st.session_state.get("transactions", [])) + new_rows)
                    _reb_reset_editor()
                    st.session_state["_flash"] = (f"✅ {len(new_rows)} operaciones registradas. "
                                                  "Puedes deshacerlo en Portfolio → Log.")
                    st.rerun()

    if holds:
        with st.expander(f"📌 Sin cambio — {len(holds)} posición{'es' if len(holds) != 1 else ''}"):
            st.markdown("".join(
                f"<div style='display:flex;justify-content:space-between;gap:12px;padding:6px 0;"
                f"border-bottom:1px solid rgba({RGB_TEXT},0.04);font-family:{FONT_MONO};"
                f"font-size:0.8rem;'><span style='font-weight:700;color:{C_TEXT};min-width:70px;'>{t['Ticker']}</span>"
                f"<span style='color:{C_MUTED};flex:1;'>{_why(t)}</span>"
                f"<span style='color:{C_TEXT2};'>{t['Peso Actual']:.1%} → {t['Peso Objetivo']:.1%}</span></div>"
                for t in holds), unsafe_allow_html=True)

    # ── Pesos: hoy vs objetivo (barras horizontales: caben 10, 20 o más activos) ──
    cw, tw = result["current_weights"], result["target_weights"]
    all_t = sorted(set(cw) | set(tw), key=lambda t: (tw.get(t, 0), cw.get(t, 0)))
    fig_ba = go.Figure()
    fig_ba.add_trace(go.Bar(
        name="Hoy", y=all_t, x=[cw.get(t, 0) * 100 for t in all_t], orientation="h",
        marker_color=f"rgba({RGB_MUTED},0.6)",
        hovertemplate="%{y}: %{x:.1f}%<extra>Hoy</extra>"))
    fig_ba.add_trace(go.Bar(
        name="Objetivo", y=all_t, x=[tw.get(t, 0) * 100 for t in all_t], orientation="h",
        marker_color=C_BLUE,
        hovertemplate="%{y}: %{x:.1f}%<extra>Objetivo</extra>"))
    _ba_layout = dict(PLOTLY_LAYOUT)
    _ba_layout.update({
        "barmode": "group", "height": max(240, 34 * len(all_t) + 90),
        "hovermode": "y unified",
        "margin": dict(t=36, b=30, l=70, r=20),
        "legend": dict(orientation="h", y=1.0, yanchor="bottom", x=0, bgcolor=f"rgba({RGB_BLACK},0)",
                       traceorder="reversed"),
    })
    fig_ba.update_layout(**_ba_layout)
    st.caption("Pesos de cada activo: hoy vs objetivo")
    fig_ba.update_xaxes(ticksuffix="%")
    show_chart(fig_ba, width="stretch", config=PLOTLY_CONFIG)
