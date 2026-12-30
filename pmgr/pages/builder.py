"""Página Construir: arma un portafolio desde cero por mercados (EE. UU., México, FIBRAs/REITs, renta fija, cripto).

Flujo: Paso 1 (cuánto invertir) → Paso 2 (cuánto riesgo) → Construir. Todo lo demás (mercados, activos, reglas, comisiones,
experto) vive en «Ajustes avanzados», cerrado, con un contador de lo que se salió del valor de inicio. Se comparan los activos en pesos
(CETES como tasa libre de riesgo) pero CADA activo se muestra y se compra en su moneda: dólares para los de EE. UU.,
pesos para los .MX. Nada de esta página registra compras ni pisa un portafolio sin confirmación."""

import copy
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr.config import _today_dt, _today_mx, is_mxn_ticker, quote_ccy
from pmgr.data import (
    fetch_cetes_checked,
    fetch_history,
    fetch_live_prices,
    fx_now,
)
from pmgr import buildlab
from pmgr import fees as fees_mod
from pmgr.buildcore import run_pipeline
from pmgr.catalog import (
    CAP_BUCKETS,
    LIST_ORDER as LIST_ORDER_KEYS,
    LIQ_STEPS,
    apply_filters,
    catalog_frame,
    dividend_of,
    labels_for,
    load_catalog,
    market_for,
    search_catalog,
)
from pmgr.insights import cluster_order
from pmgr.pages import builder_analysis as ba
from pmgr.pages import builder_estimates as be
from pmgr.optimizer import (
    STRATEGIES,
    get_constrained_frontier,
)
from pmgr.storage import (
    _load_banxico_token,
    apply_portfolio_data,
    list_portfolios,
    load_builder_prefs,
    load_portfolio,
    save_builder_prefs,
    save_built_portfolio,
)
from pmgr.theme import (
    C_BLUE,
    C_CYAN,
    C_GOLD,
    C_GREEN,
    C_GREEN_DK,
    C_GREEN_DKR,
    C_GREEN_MD,
    C_MUTED,
    C_ORANGE,
    C_PANEL_HI,
    C_RED,
    C_RED_DK,
    C_RED_DKR,
    C_RED_STRONG,
    C_TEXT2,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    _pl,
    RGB_BLACK,
    empty_state,
    kpi_card,
    section,
    show_chart,
)
from pmgr.buildcore import LEFTOVER_MAX, min_capital_for_fit
from pmgr.universe import (
    FRACTIONAL_USD,
    GBM_RULE,
    MARKET_LABELS,
    MARKETS,
    PROFILES,
    alloc_total,
    buy_list,
    make_build_settings,
    market_limits,
    market_weights,
    market_map,
    min_capital_for_limits,
    mxn_price_frame_batched,
    realized_check,
    returns_from_prices,
)

_STRAT_LABEL = {"SmartCluster": "Equilibrada (Sharpe con tope por grupo)", "MinVar": "Mínimo riesgo",
                "MaxReturn": "Máximo retorno", "ERC": "Riesgo parejo (ERC)"}
_RISK_PROFILES = ["Conservador", "Balanceado", "Agresivo"]          # «Personalizado» no se elige: aparece solo al editar los % por mercado
# Controles que NO se muestran: se usan siempre con su valor de inicio (antes eran «Opciones avanzadas»)
_N_CLUSTERS, _MAX_CLUSTER_W, _STABLE, _GBM_ON = 4, 0.60, True, True
_FEE_KEYS = {"USA": "usa", "MEX": "mex"}
_FEE_DEFAULTS = {f"bld_fee_{_FEE_KEYS[k]}_{f}": float(fees_mod.DEFAULT_FEES[k][f])
                 for k in fees_mod.SCHEDULES for f in ("pct", "min", "fixed", "iva")} | {"bld_fee_warn": fees_mod.DEFAULT_FEES["warn_pct"]}


def _fees_from_state() -> dict:
    """Comisiones capturadas (porcentajes en %, mínimo y fijo en la moneda de cada mercado)."""
    ss = st.session_state
    out = {k: {f: float(ss.get(f"bld_fee_{_FEE_KEYS[k]}_{f}", fees_mod.DEFAULT_FEES[k][f]))
               for f in ("pct", "min", "fixed", "iva")} for k in fees_mod.SCHEDULES}
    out["warn_pct"] = float(ss.get("bld_fee_warn", fees_mod.DEFAULT_FEES["warn_pct"]))
    return fees_mod.normalize(out)


def _reset_fees() -> None:
    st.session_state.update(_FEE_DEFAULTS)


def _fees_ui() -> dict:
    st.caption("Comisión de cada orden = máx(% × monto, mínimo) + cargo fijo, más IVA sobre eso. Se guardan con el portafolio.",
               help="Los valores de inicio son solo un punto de partida (México: 0.25 % + IVA; EE. UU.: sin comisión): confírmalos con tu "
                    "casa de bolsa.")
    cu, cm = st.columns(2, gap="large")
    for col, k, title, ccy in ((cu, "usa", "EE. UU. (se paga en dólares)", "USD"), (cm, "mex", "México · .MX (se paga en pesos)", "MXN")):
        with col:
            st.markdown(f"**{title}**")
            st.number_input("Comisión (% del monto)", min_value=0.0, max_value=5.0, step=0.05, format="%.3f", key=f"bld_fee_{k}_pct")
            st.number_input(f"Mínimo por orden ({ccy})", min_value=0.0, step=1.0, key=f"bld_fee_{k}_min")
            st.number_input(f"Cargo fijo por orden ({ccy})", min_value=0.0, step=1.0, key=f"bld_fee_{k}_fixed")
            st.number_input("IVA sobre la comisión (%)", min_value=0.0, max_value=30.0, step=1.0, key=f"bld_fee_{k}_iva")
    w1, w2 = st.columns([2, 1], gap="large", vertical_alignment="bottom")
    with w1:
        st.number_input("Avisar si la comisión supera este % de la orden", min_value=0.1, max_value=20.0, step=0.1,
                        key="bld_fee_warn", help="Una orden tan chica que la comisión se come ese porcentaje se marca como poco conveniente.")
    with w2:
        st.button("Restablecer comisiones", key="bld_fee_reset", on_click=_reset_fees, width="stretch")
    return _fees_from_state()


# ─────────────────────────────────────────────────────────────
# ESTADO DE LOS CONTROLES
# ─────────────────────────────────────────────────────────────

def _apply_profile() -> None:
    """Al elegir un perfil se cargan sus % por mercado (Personalizado conserva los actuales)."""
    prof = PROFILES.get(st.session_state.get("bld_profile"))
    if prof:
        for m in MARKETS:
            st.session_state[f"bld_alloc_{m}"] = int(prof.get(m, 0))


def _alloc_edited() -> None:
    st.session_state["bld_profile"] = None            # editar un % por mercado = perfil personalizado


# Valor de inicio de cada control de «Ajustes avanzados» (lo que compara el contador y lo que restablece el botón)
_ADV_DEFAULTS: dict = {
    "bld_lists": ["base"], "bld_f_sector": [], "bld_f_ind": [], "bld_f_cap": [], "bld_f_liq": LIQ_STEPS[0][0], "bld_f_dy": 0.0,
    "bld_f_types": [], "bld_excl": [], "bld_extra": {}, "bld_fixed": [], "bld_fixed_w": {},
    "bld_max_assets": 12, "bld_max_w": 20, "bld_min_w": 0.0, "bld_max_sector": 100, "bld_max_vol": 0.0, "bld_max_beta": 0.0,
    "bld_min_dy": 0.0, "bld_strategy": "SmartCluster", "bld_bench": buildlab.DEFAULT_BENCH, "bld_bench_custom": "", "bld_years": 3,
    **_FEE_DEFAULTS, **be.UI_DEFAULTS}
# (grupo, nombre en el contador, claves)
_ADV_ITEMS = [
    ("Activos", "listas", ["bld_lists"]), ("Activos", "filtro de sector", ["bld_f_sector"]),
    ("Activos", "filtro de industria", ["bld_f_ind"]), ("Activos", "filtro de tipo", ["bld_f_types"]),
    ("Activos", "filtro de capitalización", ["bld_f_cap"]), ("Activos", "liquidez mínima", ["bld_f_liq"]),
    ("Activos", "dividendo mínimo del activo", ["bld_f_dy"]), ("Activos", "activos excluidos", ["bld_excl"]),
    ("Activos", "activos agregados a mano", ["bld_extra"]), ("Activos", "activos fijos", ["bld_fixed"]),
    ("Reglas", "máximo de activos", ["bld_max_assets"]), ("Reglas", "peso máximo por activo", ["bld_max_w"]),
    ("Reglas", "peso mínimo por activo", ["bld_min_w"]), ("Reglas", "máximo por sector", ["bld_max_sector"]),
    ("Reglas", "volatilidad máxima", ["bld_max_vol"]), ("Reglas", "beta máxima", ["bld_max_beta"]),
    ("Reglas", "dividendo mínimo del portafolio", ["bld_min_dy"]), ("Reglas", "estrategia", ["bld_strategy"]),
    ("Reglas", "benchmark", ["bld_bench"]), ("Reglas", "historial", ["bld_years"]),
    ("Comisiones", "comisiones", list(_FEE_DEFAULTS)),
    ("Experto", "usar estimaciones para elegir", ["bld_est_on"]),
    ("Experto", "supuestos de la estimación", [k for k in be.UI_DEFAULTS if k != "bld_est_on"])]


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple, set)) or isinstance(b, (list, tuple, set)):
        return sorted(map(str, a or [])) == sorted(map(str, b or []))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def _adv_changes() -> list[tuple[str, str]]:
    """[(grupo, nombre)] de los ajustes avanzados que ya no tienen su valor de inicio (nada oculto debe cambiar el resultado sin avisar)."""
    ss = st.session_state
    out = [("Mercados", "% por mercado")] if ss.get("bld_profile") is None else []
    for group, label, keys in _ADV_ITEMS:
        if any(not _same(ss.get(k, _ADV_DEFAULTS[k]), _ADV_DEFAULTS[k]) for k in keys):
            out.append((group, label))
    return out


def _reset_adv() -> None:
    """Devuelve todos los ajustes avanzados a su valor de inicio. Si el perfil era «Personalizado» vuelve a Balanceado."""
    ss = st.session_state
    for k, v in _ADV_DEFAULTS.items():
        ss[k] = copy.deepcopy(v)
    for k in [k for k in ss if str(k).startswith("bld_fw_")]:
        del ss[k]
    ss["bld_search"] = ""
    if ss.get("bld_profile") not in _RISK_PROFILES:
        ss["bld_profile"] = "Balanceado"
        _apply_profile()


# Lo que se recuerda para la próxima vez (monto, perfil y ajustes principales): clave → comprobación del valor guardado. Un valor que no pase
# se ignora (nunca se pone en un control algo que el control no acepte). Los filtros, listas y supuestos de estimación no se recuerdan.
def _is_num(v, lo: float, hi: float) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v)) and lo <= v <= hi


_FLOAT_PREFS = frozenset({"bld_capital_mxn", "bld_capital_usd", *_FEE_DEFAULTS})


def _pref_checks() -> dict:
    chk = {"bld_cap_ccy": lambda v: v in ("MXN", "USD"),
           "bld_capital_mxn": lambda v: _is_num(v, 0, 1e12), "bld_capital_usd": lambda v: _is_num(v, 0, 1e12),
           "bld_whole": lambda v: isinstance(v, bool),
           "bld_profile": lambda v: v is None or v in _RISK_PROFILES,
           "bld_max_assets": lambda v: isinstance(v, int) and not isinstance(v, bool) and 5 <= v <= 40,
           "bld_max_w": lambda v: isinstance(v, int) and not isinstance(v, bool) and 5 <= v <= 50,
           "bld_years": lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 10,
           "bld_strategy": lambda v: v in STRATEGIES}
    chk.update({f"bld_alloc_{m}": (lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 100) for m in MARKETS})
    rng = {"pct": (0, 5), "min": (0, 1e9), "fixed": (0, 1e9), "iva": (0, 30)}
    for k in _FEE_DEFAULTS:
        lo, hi = rng.get(k.rsplit("_", 1)[-1], (0.1, 20))
        chk[k] = (lambda lo, hi: lambda v: _is_num(v, lo, hi))(lo, hi)
    return chk


def _pref_defaults() -> dict:
    """Valor de inicio de cada control que se recuerda (para distinguir «sin tocar» de «ya cambiado en esta sesión»)."""
    return {**_ADV_DEFAULTS, "bld_cap_ccy": "MXN", "bld_whole": True, "bld_capital_mxn": 0.0, "bld_capital_usd": 0.0,
            "bld_profile": "Balanceado", **{f"bld_alloc_{m}": int(PROFILES["Balanceado"][m]) for m in MARKETS}}


def _prefs_from_state() -> dict:
    ss = st.session_state
    return {k: (ss[k].item() if isinstance(ss[k], np.generic) else ss[k]) for k in _pref_checks() if k in ss}


def _restore_prefs() -> None:
    """Una vez por sesión: recupera lo último que se usó (monto, perfil, ajustes principales). Sin archivo, en modo privado o con un valor
    inválido no hace nada. Va antes de los valores de inicio, así que solo llena lo que aún no existe en la sesión."""
    ss = st.session_state
    if ss.get("_bld_prefs_loaded"):
        return
    ss["_bld_prefs_loaded"] = True
    try:
        data = load_builder_prefs()
    except Exception:
        data = {}
    base = _pref_defaults()
    for k, ok in _pref_checks().items():
        # Solo se llena lo que nadie ha tocado: la app arranca con los valores de inicio ya puestos en la sesión, y esos sí se reemplazan
        if k in data and (k not in ss or _same(ss[k], base.get(k))):
            try:
                if ok(data[k]):
                    ss[k] = float(data[k]) if k in _FLOAT_PREFS else data[k]          # los controles numéricos de montos esperan decimales
            except Exception:
                pass


def _remember_prefs() -> None:
    """Guarda lo de Construir si cambió desde la última vez (nunca en modo privado)."""
    ss = st.session_state
    if ss.get("private_mode"):
        return
    now = _prefs_from_state()
    if now and now != ss.get("_bld_prefs_saved"):
        if save_builder_prefs(now):
            ss["_bld_prefs_saved"] = now


def _init_state() -> None:
    be.init_state()
    ss = st.session_state
    _restore_prefs()
    if ss.get("bld_profile") not in _RISK_PROFILES:       # «Personalizado» (o un valor viejo) = ningún perfil elegido
        ss["bld_profile"] = None if "bld_profile" in ss else "Balanceado"
    for m in MARKETS:
        ss.setdefault(f"bld_alloc_{m}", int(PROFILES["Balanceado"][m]))
    # Valores iniciales por estado (no por `value=`/`default=`): así sobreviven al cambiar de página sin avisos de Streamlit
    for k, v in (*_ADV_DEFAULTS.items(), ("bld_cap_ccy", "MXN"), ("bld_whole", True), ("bld_capital_mxn", 0.0), ("bld_capital_usd", 0.0),
                 ("bld_cetes_manual", 9.0), ("bld_search", ""), ("bld_mc_sc", "Neutral"), ("bld_mc_manual", 8.0),
                 *[(f"bld_mc_lam_{k}", v) for k, v in buildlab.MC_SHARPE.items()], ("bld_mc_monthly", 0.0), ("bld_mc_goal", 0.0),
                 ("bld_oos_years", 1)):
        ss.setdefault(k, copy.deepcopy(v))


def _alloc() -> dict[str, int]:
    return {m: int(st.session_state.get(f"bld_alloc_{m}", 0) or 0) for m in MARKETS}


@st.cache_data(show_spinner=False)
def _frame(keys: tuple) -> pd.DataFrame:
    return catalog_frame(list(keys), market_map())


def _filtered_frame() -> pd.DataFrame:
    """Catálogo de las listas elegidas, con los filtros aplicados (sin exclusiones ni agregados a mano)."""
    ss = st.session_state
    liq = dict(LIQ_STEPS).get(ss.get("bld_f_liq"), 0.0)
    return apply_filters(_frame(tuple(ss.get("bld_lists") or [])), sectors=ss.get("bld_f_sector"),
                         industries=ss.get("bld_f_ind"), caps=ss.get("bld_f_cap"), min_adv=liq,
                         min_dy=float(ss.get("bld_f_dy") or 0.0) / 100.0, types=ss.get("bld_f_types"))


def _universe_selection() -> tuple[list[str], dict[str, str]]:
    """Tickers del universo (listas elegidas + filtros − exclusiones + agregados a mano) y su mercado."""
    if not load_catalog()["meta"]:          # sin archivos de listas: universo base original, como antes
        mkt0 = market_map()
        return list(mkt0), dict(mkt0)
    df = _filtered_frame()
    excl = set(st.session_state.get("bld_excl") or [])
    df = df[~df["Ticker"].isin(excl)]
    mkt = dict(zip(df["Ticker"], df["Mercado"]))
    for t, m in (st.session_state.get("bld_extra") or {}).items():
        mkt.setdefault(t, m)
    return list(mkt), mkt


# ─────────────────────────────────────────────────────────────
# CONSTRUCCIÓN
# ─────────────────────────────────────────────────────────────

def _capital_notes(core: dict, px: pd.DataFrame, fx_last: float, mkt: dict, cfg: dict, notes: list) -> None:
    """Si con este monto no se logró (sobrar ≤ 5 % y cumplir los límites con títulos enteros en México), lo dice: por qué y desde qué monto."""
    cp = core.get("cap_plan")
    if not cp or cp.get("ok") or cp.get("left_pct") is None:
        return
    cap = cp["cap_mxn"]
    start = max(cap, 1000.0)
    need = min_capital_for_fit(core["weights"], px.ffill().iloc[-1], fx_last, mkt, core["limits"], cfg["max_w"], start,
                               whole=bool(cfg.get("whole_mx", True)), fees=cfg.get("fees"))
    why = ("no se cumplen los límites por mercado: " + "; ".join(cp["rmsgs"])) if cp["rmsgs"] else \
          f"sobraría el {cp['left_pct']:.1%} (más del {LEFTOVER_MAX:.0%}): algún título de la BMV cuesta demasiado para el peso que le toca"
    msg = (f"Con {_fmt_money(cap, 'MXN')} no se logró comprar con títulos enteros en México y sobrar menos del {LEFTOVER_MAX:.0%} cumpliendo "
           f"todos los límites: {why}. ")
    msg += (f"Con estos pesos se logra a partir de aproximadamente **{_fmt_money(need, 'MXN')}**." if need else
            "Con estos pesos no se logra ni subiendo mucho el monto; prueba con menos activos, otro peso máximo o apaga «Títulos enteros en México».")
    notes.append(msg.replace("$", "\\$"))


def _build(cfg: dict, progress=None) -> dict:
    """Descarga, selecciona, optimiza y comprueba. Devuelve un diccionario con el resultado o con `error`.
    `progress(hechos, total, texto)` es opcional (barra de avance de la descarga por lotes)."""
    tickers, mkt = cfg["tickers"], cfg["mkt"]
    bench = cfg.get("bench") or buildlab.DEFAULT_BENCH
    end = _today_dt()
    start_s = (end - timedelta(days=int(365.25 * cfg["years"]) + 7)).strftime("%Y-%m-%d")
    end_s = (end + timedelta(days=1)).strftime("%Y-%m-%d")
    dl = list(dict.fromkeys(list(tickers) + [bench, buildlab.STRESS_BENCH]))
    try:
        px_all, fx_hist, failed_dl = mxn_price_frame_batched(dl, start_s, end_s, progress=progress)
    except RuntimeError as e:
        return {"error": str(e)}
    if px_all.empty:
        return {"error": "Yahoo Finance no devolvió precios para el universo. Intenta de nuevo en unos minutos.",
                "failed": failed_dl}
    uni = set(tickers)
    px = px_all[[c for c in px_all.columns if c in uni]]
    gone = {t: failed_dl.get(t, "sin datos en Yahoo") for t in tickers if t not in px.columns}
    bench_r = returns_from_prices(px_all, [bench])[bench] if bench in px_all.columns else None
    spy_r = returns_from_prices(px_all, [buildlab.STRESS_BENCH])[buildlab.STRESS_BENCH] \
        if buildlab.STRESS_BENCH in px_all.columns else None
    sector_of, country_of, dy_of = labels_for(tickers, "sector"), labels_for(tickers, "country"), dividend_of(tickers)

    fx_last = float(fx_hist.iloc[-1])
    # El monto manda: se pasa en pesos al armado (cuántos activos caben, cuáles se pueden comprar). Sin monto, todo igual que siempre.
    cap_typed = float(cfg.get("capital") or 0.0)
    cfg = {**cfg, "capital_mxn": cap_typed if cfg.get("capital_ccy", "MXN") == "MXN" else cap_typed * fx_last}
    core = run_pipeline(px, cfg, mkt, bench_r, sector_of, dy_of, unavailable=gone, fx=fx_hist)
    if "error" in core:
        return core
    if core.get("cap_fit") is not None:
        cfg = {**cfg, "cap_fit": core["cap_fit"]}            # el mismo ajuste para estimaciones, prueba fuera de muestra y otras estrategias
    notes = core["notes"]
    _capital_notes(core, px, fx_last, mkt, cfg, notes)
    for t, why in core["unavailable"].items():
        if t in GBM_RULE and cfg["gbm_enabled"]:
            notes.append(f"**{t}** (fondo GBM) no tiene datos suficientes en Yahoo ({why}): su retorno declarado "
                         "ligado a CETES no se puede usar sin historial para medir su riesgo, así que queda fuera.")
    if bench_r is None:
        notes.append(f"No hay datos del benchmark **{bench}**: las métricas contra benchmark no están disponibles.")
    # Rendimiento esperado por análisis: baja los datos de analistas y, si se pidió, elige y pondera con ellos
    est_extra: dict = {}
    try:
        core, est_extra = be.build_stage(core, px, fx_hist, mkt, cfg, bench_r, sector_of, dy_of, gone, progress=progress)
        notes = core["notes"]
    except Exception as e:           # las estimaciones son un extra: si fallan, el resultado de siempre sale igual
        notes.append(f"No se pudo calcular el rendimiento esperado por análisis ({type(e).__name__}); se muestra solo el historial.")
        est_extra = {"est_inputs": {"data": {}, "failed": {}, "rate_limited": False, "from_cache": 0, "asof": str(_today_mx())},
                     "est_used": False, "est_pool": [], "est_baseline": None, "est_compare": None, "est_mu_used": {}}
    chosen, w, rets = core["chosen"], core["weights"], core["rets"]
    lab: dict = {}                     # las crisis históricas se calculan una sola vez, aquí (en dólares); la pantalla solo las muestra
    try:
        betas = buildlab.asset_betas(rets, spy_r) if spy_r is not None else {}
        lab["stress"] = buildlab.stress_all(w, fetch_history, betas)
    except Exception as e:
        lab["stress"], lab["stress_err"] = [], type(e).__name__
    frontier = get_constrained_frontier(chosen, rets, cfg["cetes"], cfg["max_w"], group_limits=core["gl"],
                                        mu_overrides=(core.get("mu_over") or core["overrides"]) or None, extra_limits=core["extra"])
    return {
        **core, **est_extra, "lab": lab, "frontier": frontier, "universe_used": list(chosen),
        "corr": rets[[t for t in chosen if t in w]].corr(), "mkt": mkt, "cfg": cfg, "fx_last": fx_last,
        "built_at": str(_today_mx()), "bench": bench, "bench_r": bench_r, "spy_r": spy_r, "px": px,
        "sector_of": sector_of, "country_of": country_of, "dy_of": dy_of, "dl_failed": failed_dl, "fx": fx_hist,
    }


# ─────────────────────────────────────────────────────────────
# PRESENTACIÓN
# ─────────────────────────────────────────────────────────────

# Claves que la presentación necesita; un resultado sin alguna viene de una versión anterior de la app
_RESULT_KEYS = frozenset({"weights", "stats", "rets", "chosen", "limits", "frontier", "corr", "mkt", "cfg", "bench", "bench_r",
                          "spy_r", "px", "sector_of", "country_of", "dy_of", "fx_last", "universe_used", "built_at", "mu", "overrides",
                          "violations", "vol", "extra_violations", "unavailable", "notes", "fx", "stability", "est_inputs", "est_used",
                          "est_pool", "est_baseline", "est_compare", "est_mu_used", "mu_over", "lab"})


_CFG_LABELS = {"alloc": "% por mercado", "max_assets": "máximo de activos", "max_w": "peso máximo por activo",
               "strategy": "estrategia", "years": "historial", "cetes": "CETES", "gbm_enabled": "regla GBM",
               "n_clusters": "grupos", "max_cluster_w": "peso máximo por grupo", "bench": "benchmark", "extra": "ajustes de límites",
               "stable": "estabilizar", "est_on": "usar estimaciones para elegir", "est_cfg": "supuestos de la estimación",
               "capital": "monto a invertir", "capital_ccy": "moneda del monto", "whole_mx": "títulos enteros en México",
               "fees": "comisiones"}
_CFG_NEW = frozenset({"capital", "capital_ccy", "whole_mx", "fees"})       # resultados de versiones anteriores no los traen: no cuentan como cambio


def _cfg_changes(built: dict, now: dict) -> list[str]:
    """Qué controles son distintos a los que se usaron al construir (para no tomar un resultado viejo por nuevo)."""
    out = []
    if set(built.get("tickers", [])) != set(now.get("tickers", [])):
        out.append("universo")
    for k, label in _CFG_LABELS.items():
        if k in _CFG_NEW and k not in built:
            continue
        a, b = built.get(k), now.get(k)
        if k == "cetes":
            same = abs(float(a) - float(b)) < 1e-9
        elif k == "extra":
            same = buildlab.extra_to_settings(a) == buildlab.extra_to_settings(b)
        elif k == "est_cfg":              # solo importa si se eligió con ellas (si no, la pantalla los recalcula al instante)
            same = (not built.get("est_on")) or a == b
        else:
            same = a == b
        if not same:
            out.append(label)
    return out


def _fmt_money(v: float, ccy: str) -> str:
    return f"MX${v:,.2f}" if ccy == "MXN" else f"${v:,.2f}"


def _fmt_card(v: float, ccy: str) -> str:
    """Monto corto para las tarjetas (sin centavos; millones como «1.25M») para que no se corte en 4 columnas."""
    p = "MX$" if ccy == "MXN" else "$"
    return f"{p}{v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"{p}{v:,.0f}"


def _render_market_chart(res: dict) -> None:
    mw = market_weights(res["weights"], res["mkt"])
    ms = [m for m in MARKETS if m in res["limits"] or mw.get(m, 0) > 0]
    labels = [MARKET_LABELS[m] for m in ms]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[mw.get(m, 0) * 100 for m in ms], y=labels, orientation="h", name="Peso del portafolio",
                         marker=dict(color=[C_RED if res["violations"] and any(MARKET_LABELS[m] in v for v in res["violations"])
                                            else C_BLUE for m in ms]),
                         text=[f"{mw.get(m, 0):.1%}" for m in ms], textposition="inside"))
    fig.add_trace(go.Scatter(x=[res["limits"][m][0] * 100 if m in res["limits"] else None for m in ms], y=labels,
                             mode="markers", name="Mínimo", marker=dict(symbol="line-ns", size=18, color=C_GOLD,
                                                                        line=dict(width=2, color=C_GOLD))))
    fig.add_trace(go.Scatter(x=[res["limits"][m][1] * 100 if m in res["limits"] else None for m in ms], y=labels,
                             mode="markers", name="Máximo", marker=dict(symbol="line-ns", size=18, color=C_ORANGE,
                                                                        line=dict(width=2, color=C_ORANGE))))
    fig.update_layout(**_pl(), title="Mercados vs. límites", height=300,
                      xaxis_title="% del portafolio", bargap=0.45)
    fig.update_yaxes(autorange="reversed")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _render_frontier(res: dict) -> None:
    ret, vol, _ = res["stats"]
    fr = res["frontier"]
    fig = go.Figure()
    if fr is not None and not fr.empty:
        fig.add_trace(go.Scatter(x=fr["Volatilidad"] * 100, y=fr["Retorno"] * 100, mode="lines", name="Frontera eficiente",
                                 line=dict(color=C_CYAN, width=2)))
    tks = [t for t in res["universe_used"] if t in res["vol"]]
    wts = res["weights"]
    fig.add_trace(go.Scatter(x=[res["vol"][t] * 100 for t in tks], y=[res["mu"][t] * 100 for t in tks],
                             mode="markers+text", text=tks, textposition="top center", name="Cada activo (tamaño = peso)",
                             textfont=dict(size=9, color=C_TEXT2),
                             marker=dict(color=[C_BLUE if wts.get(t, 0) > 0 else C_MUTED for t in tks],
                                         size=[8 + 70 * wts.get(t, 0) for t in tks], opacity=0.75, symbol="circle",
                                         line=dict(width=1, color=C_TEXT2)),
                             hovertemplate="<b>%{text}</b><br>Riesgo %{x:.1f}% · Retorno %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[vol * 100], y=[ret * 100], mode="markers", name="Tu portafolio",
                             marker=dict(color=C_GREEN, size=18, symbol="star", line=dict(color="white", width=1.5))))
    fig.update_layout(**_pl(), title="Frontera eficiente (en pesos)", height=360,
                      hovermode="closest", xaxis_title="Volatilidad anual (%)", yaxis_title="Retorno esperado anual (%)")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _render_corr(res: dict) -> None:
    corr = res["corr"]
    if len(corr) < 2:
        return
    order = cluster_order(corr)
    corr = corr.loc[order, order]
    n = len(order)
    fig = go.Figure(go.Heatmap(
        z=corr.values.tolist(), x=order, y=order,
        text=[[f"{corr.iloc[i, j]:.2f}" for j in range(n)] for i in range(n)], texttemplate="%{text}",
        textfont=dict(size=10 if n <= 8 else 8, family=FONT_MONO_NAME),
        colorscale=[[0.0, C_RED_STRONG], [0.2, C_RED_DK], [0.4, C_RED_DKR], [0.5, C_PANEL_HI],
                    [0.6, C_GREEN_DKR], [0.8, C_GREEN_DK], [1.0, C_GREEN_MD]],
        zmin=-1, zmax=1, hovertemplate="<b>%{x} — %{y}</b><br>Correlación: %{z:.3f}<extra></extra>",
        colorbar=dict(thickness=12, len=0.9, bgcolor=f"rgba({RGB_BLACK},0)", borderwidth=0,
                      tickfont=dict(size=9, color=C_MUTED, family=FONT_MONO_NAME))))
    fig.update_layout(**_pl(), title="Correlación (retornos diarios en pesos)", height=max(340, n * 40 + 100))
    fig.update_xaxes(showgrid=False, tickfont=dict(size=10, color=C_TEXT2, family=FONT_MONO_NAME))
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(size=10, color=C_TEXT2, family=FONT_MONO_NAME))
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _weights_table(res: dict, pv: dict | None = None) -> pd.DataFrame:
    """Pesos + rendimiento. Con estimaciones (`pv`), el esperado por análisis va primero y el histórico queda como referencia."""
    rows = []
    for t, w in sorted(res["weights"].items(), key=lambda kv: -kv[1]):
        row = {"Ticker": t, "Mercado": MARKET_LABELS.get(res["mkt"].get(t, ""), ""), "Moneda": quote_ccy(t), "Peso": w}
        if pv and t in pv["ests"]:
            e = pv["ests"][t]
            row["Esperado 12 m (análisis)"] = e["mu"]
            row["Confianza"] = e["level"]
            row["Histórico (referencia)"] = res.get("hist_mu", res["mu"]).get(t, np.nan)
        else:
            row["Retorno esp. (MXN)"] = res["mu"].get(t, np.nan)
        row["Riesgo (MXN)"] = res["vol"].get(t, np.nan)
        row["Retorno fijado"] = "CETES" if t in res["overrides"] else ""
        pa = (res.get("stability") or {}).get("per_asset", {}).get(t)
        if pa:
            row["Estabilidad"] = f"{pa['label']} · {pa['lo']:.0%}–{pa['hi']:.0%}"
            row["Se elige en"] = f"{pa['sel']:.0%} de los cortes" if pa.get("sel") is not None else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def _typed_capital() -> float:
    """El monto del Paso 1 tal como se escribió (en la moneda elegida), sin convertir."""
    ss = st.session_state
    return float(ss.get("bld_capital_mxn" if ss.get("bld_cap_ccy", "MXN") == "MXN" else "bld_capital_usd") or 0.0)


def _capital(fx_fallback: float | None = None) -> dict:
    """Lo que se va a invertir (Paso 1): en su moneda, en pesos y en dólares, al tipo de cambio vigente (`fx_fallback` si Yahoo falla ahora)."""
    ss = st.session_state
    ccy = ss.get("bld_cap_ccy", "MXN")
    cap = float(ss.get("bld_capital_mxn" if ccy == "MXN" else "bld_capital_usd") or 0.0)
    fx = fx_now() or fx_fallback
    return {"ccy": ccy, "cap": cap, "fx": fx, "cap_mxn": cap if ccy == "MXN" else (cap * fx if fx else None),
            "cap_usd": cap if ccy == "USD" else (cap / fx if fx else None)}


def _buy_plan(res: dict) -> dict:
    """Qué se compra con el monto del Paso 1. `status`: ok | nofx | nocap | empty | noprice. Aquí solo se calcula; `_render_buy_list` lo muestra."""
    cp = _capital(res.get("fx_last"))
    plan: dict = {"cp": cp, "status": "ok"}
    if not cp["fx"]:
        return {**plan, "status": "nofx"}
    if cp["cap"] <= 0:
        return {**plan, "status": "nocap"}
    whole = bool(st.session_state.get("bld_whole", True))
    fees_cfg = _fees_from_state()
    use_fees = fees_mod.active(fees_cfg)
    fx, cap_usd, cap_mxn = cp["fx"], cp["cap_usd"], cp["cap_mxn"]
    prices = fetch_live_prices(tuple(sorted(res["weights"])))
    bl = buy_list(res["weights"], prices, cap_usd, fx, res["mkt"], whole_shares=whole, fees=fees_cfg if use_fees else None,
                  limits=res["limits"], max_w=res["cfg"]["max_w"], fractional_usd=FRACTIONAL_USD)
    plan.update(whole=whole, use_fees=use_fees)
    if bl.empty:
        return {**plan, "status": "empty"}
    plan["no_px"] = bl[bl["Precio"].isna()]["Ticker"].tolist()
    ok = bl.dropna(subset=["Precio"])
    if ok.empty:
        return {**plan, "status": "noprice"}
    if use_fees:
        spent_usd, spent_mxn = float(ok["Total USD"].sum()), float(ok["Total MXN"].sum())     # con comisiones
        fee_usd, fee_mxn = float(ok["Comisión USD"].sum()), float(ok["Comisión MXN"].sum())
    else:
        spent_usd, spent_mxn = float(ok["Monto USD"].sum()), float(ok["Monto MXN"].sum())
        fee_usd = fee_mxn = 0.0
    rw, rmsgs = realized_check(ok, res["mkt"], res["limits"], res["cfg"]["max_w"])
    ms = float((res["cfg"].get("extra") or {}).get("max_sector", 1.0))
    if ms < 1 and rw:            # tope por sector del usuario, medido sobre lo que realmente se compra
        acc: dict = {}
        for t, sec in buildlab.sector_groups(list(rw), res["sector_of"]).items():
            acc[sec] = acc.get(sec, 0.0) + rw[t]
        rmsgs += [f"sector {sec} pesa {v:.1%} (máximo {ms:.0%})" for sec, v in acc.items() if v > ms + 2e-3]
    hint = ""
    if rmsgs and whole:
        mc = min_capital_for_limits(res["weights"], prices, fx, res["mkt"], res["limits"], res["cfg"]["max_w"],
                                    fees=fees_cfg if use_fees else None, start_usd=max(cap_usd, 1.0), fractional_usd=FRACTIONAL_USD)
        hint = (f"Con títulos enteros en México los límites se cumplen a partir de aproximadamente **{_fmt_money(mc * fx, 'MXN')}** "
                f"(≈ {_fmt_money(mc, 'USD')}). " if mc else
                "Con títulos enteros en México no se cumplen los límites ni subiendo mucho el capital (algún activo cuesta demasiado "
                "para su peso). ")
    return {**plan, "ok": ok, "spent_usd": spent_usd, "spent_mxn": spent_mxn, "fee_usd": fee_usd, "fee_mxn": fee_mxn,
            "left_mxn": max(cap_mxn - spent_mxn, 0.0), "left_usd": max(cap_usd - spent_usd, 0.0), "rw": rw, "rmsgs": rmsgs,
            "hint": hint, "n_buy": int((ok["Títulos"] > 0).sum()), "invested_mxn": float(ok["Monto MXN"].sum()),
            "left_pct": max(cap_mxn - spent_mxn, 0.0) / cap_mxn}


def _real_plan(plan: dict) -> dict | None:
    """Lo que de verdad se compra, para las tarjetas: pesos reales (de lo invertido), qué parte del capital se invierte y qué parte se
    va en comisiones; el sobrante es efectivo sin rendimiento. None si no hay lista de compra (sin monto, sin precios…)."""
    if plan.get("status") != "ok" or not plan.get("rw") or not plan["cp"].get("cap_mxn"):
        return None
    cap = float(plan["cp"]["cap_mxn"])
    return {"weights": dict(plan["rw"]), "invested": min(plan["invested_mxn"] / cap, 1.0), "cost": plan["fee_mxn"] / cap,
            "left": plan["left_mxn"] / cap}


def _render_buy_list(res: dict, plan: dict) -> None:
    section("LISTA DE COMPRA")
    st.toggle("Títulos enteros en México", key="bld_whole",
              help="Lo que cotiza en pesos (BMV: acciones, FIBRAs, fondos GBM) se compra en títulos completos. Lo de EE. UU. y cripto se compra "
                   "por monto, con fracciones (tu broker las permite). Apagado, también lo mexicano se compra fraccionado. "
                   "Si lo cambias después de construir, vuelve a construir para que se reelijan los activos.")
    cp, status = plan["cp"], plan["status"]
    if status == "nofx":
        st.error("No hay tipo de cambio USD/MXN disponible para convertir el capital. Intenta de nuevo en unos minutos.")
        return
    if status == "nocap":
        st.info("Indica cuánto vas a invertir en el Paso 1 (arriba) para ver cuántos títulos comprar de cada activo.")
        return
    st.caption(f"Tipo de cambio usado: {cp['fx']:,.4f} MXN por USD  ·  {_fmt_money(cp['cap_mxn'], 'MXN')} ≈ {_fmt_money(cp['cap_usd'], 'USD')}"
               .replace("$", "\\$"))      # sin escapar, Streamlit lee «$…$» como fórmula y se comen los montos
    if status == "empty":
        return
    if plan.get("no_px"):
        st.warning("Sin precio actual para: **" + ", ".join(plan["no_px"]) + "** (no entran en la lista de compra).")
    if status == "noprice":
        st.error("No se pudo obtener el precio actual de ningún activo (Yahoo no respondió). Intenta de nuevo en unos minutos.")
        return
    ok, use_fees, whole, rw, rmsgs = plan["ok"], plan["use_fees"], plan["whole"], plan["rw"], plan["rmsgs"]
    cap_mxn, cap_usd = cp["cap_mxn"], cp["cap_usd"]
    ks = st.columns(4 if use_fees else 3)
    _m = _fmt_card if use_fees else _fmt_money           # con 4 tarjetas los montos van sin centavos para que no se corten
    with ks[0]:
        kpi_card("Capital", _m(cap_mxn, "MXN"), f"≈ {_fmt_money(cap_usd, 'USD')}", accent=C_BLUE)
    with ks[1]:
        kpi_card("Total a comprar" if not use_fees else "Total con comisión", _m(plan["spent_mxn"], "MXN"),
                 f"≈ {_fmt_money(plan['spent_usd'], 'USD')}", accent=C_GREEN)
    if use_fees:
        with ks[2]:
            kpi_card("Comisiones", _m(plan["fee_mxn"], "MXN"),
                     f"≈ {_fmt_money(plan['fee_usd'], 'USD')} · {plan['fee_mxn'] / cap_mxn:.2%} del capital", accent=C_ORANGE)
    with ks[-1]:
        kpi_card("Sobrante", _m(plan["left_mxn"], "MXN"), f"≈ {_fmt_money(plan['left_usd'], 'USD')}", accent=C_GOLD)
    if rmsgs:
        st.warning("⚠️ **Con este capital NO es posible cumplir todos tus límites**" +
                   (" (ya se repartió el sobrante hacia los activos más por debajo de su peso, sin pasar el capital ni los topes)"
                    if whole else "") + ":\n- " + "\n- ".join(rmsgs).replace("$", "\\$") +
                   "\n\n" + plan["hint"].replace("$", "\\$") + "Sube el capital, apaga «Títulos enteros en México» si tu broker permite "
                   "fracciones de la BMV, o acepta la diferencia.")
    elif rw:
        st.caption("✅ Los pesos reales de esta lista, ya redondeados, cumplen los límites por mercado y el peso máximo por activo.")
    if use_fees:
        small = ok[ok["Aviso"] != ""]
        if len(small):
            st.warning(f"⚠️ {len(small)} orden(es) a revisar (comisión alta o no alcanza para 1 título):\n- " + "\n- ".join(
                f"**{r['Ticker']}**: {r['Aviso']}" for _, r in small.iterrows()))
    show = pd.DataFrame({
        "Ticker": ok["Ticker"], "Mercado": ok["Mercado"], "Peso": ok["Peso"].map(lambda v: f"{v:.1%}"),
        "Peso real": ok["Ticker"].map(lambda t: f"{rw.get(t, 0.0):.1%}"),
        "Moneda": ok["Moneda"],
        "Precio": [_fmt_money(p, c) for p, c in zip(ok["Precio"], ok["Moneda"])],
        "Títulos": [f"{v:,.0f}" if (whole and c == "MXN") or float(v).is_integer() else f"{v:,.4f}" for v, c in zip(ok["Títulos"], ok["Moneda"])],
        "Monto (su moneda)": [_fmt_money(a, c) for a, c in zip(ok["Monto"], ok["Moneda"])],
        "Monto USD": ok["Monto USD"].map(lambda v: f"${v:,.2f}"),
        "Monto MXN": ok["Monto MXN"].map(lambda v: f"MX${v:,.2f}"),
    })
    if use_fees:
        show.insert(8, "Comisión (su moneda)", [_fmt_money(a, c) for a, c in zip(ok["Comisión"], ok["Moneda"])])
        show.insert(9, "Comisión %", ok["Comisión %"].map(lambda v: f"{v:.2%}"))
        show.insert(10, "Total orden (su moneda)", [_fmt_money(a, c) for a, c in zip(ok["Total orden"], ok["Moneda"])])
        show["Aviso"] = ok["Aviso"].map(lambda v: "⚠️ " + v if v else "")
    st.dataframe(show, hide_index=True, width="stretch", height=35 * (len(show) + 1) + 3)
    st.caption("Cada activo se muestra en la moneda en que lo compras: dólares los de EE. UU. (sin .MX), pesos los .MX. "
               "No se registra nada: cuando compres, captura las operaciones en Portfolio.")
    csv = pd.DataFrame({
        "Ticker": ok["Ticker"], "Tipo": "BUY", "Mercado": ok["Mercado"], "Peso": ok["Peso"].round(6),
        "Moneda": ok["Moneda"], "Precio": ok["Precio"].round(4), "Títulos": ok["Títulos"],
        "Monto": ok["Monto"].round(2), "Monto USD": ok["Monto USD"].round(2), "Monto MXN": ok["Monto MXN"].round(2),
        "Fecha": str(_today_mx()), "Notas": "Plan de Construir",
        **({"Comisión": ok["Comisión"].round(2), "Total orden": ok["Total orden"].round(2)} if use_fees else {}),
    })
    st.download_button("⬇️ Descargar lista de compra (.csv)", data=csv.to_csv(index=False),
                       file_name=f"construir_{_today_mx():%Y%m%d}.csv", mime="text/csv", key="bld_dl")


def _actions(res: dict) -> None:
    section("USAR ESTE PORTAFOLIO")
    bs = make_build_settings(
        profile=res["cfg"]["profile"], alloc_pct=res["cfg"]["alloc"], mkt=res["mkt"], strategy=res["cfg"]["strategy"],
        max_w=res["cfg"]["max_w"], max_assets=res["cfg"]["max_assets"], years=res["cfg"]["years"],
        n_clusters=res["cfg"]["n_clusters"], max_cluster_w=res["cfg"]["max_cluster_w"], cetes=res["cfg"]["cetes"],
        cetes_source=res["cfg"]["cetes_source"], gbm_enabled=res["cfg"]["gbm_enabled"],
        gbm_rule=res["cfg"]["gbm_rule"], built_at=res["built_at"], bench=res["cfg"].get("bench"),
        extra=buildlab.extra_to_settings(res["cfg"]["extra"]) if buildlab.extra_active(res["cfg"].get("extra")) else None,
        fees=_fees_from_state() if fees_mod.active(_fees_from_state()) else None,
        est_mu=(res.get("est_mu_used") or None) if res.get("est_used") else None,
        est_date=res["built_at"] if res.get("est_used") else None)
    tw = {t: round(w, 4) for t, w in res["weights"].items() if w >= 0.001}
    s = sum(tw.values())
    tw = {t: round(w / s, 4) for t, w in tw.items()}
    if res["violations"]:
        st.error("Este resultado NO cumple los límites por mercado, así que no se puede usar ni guardar:\n- " +
                 "\n- ".join(res["violations"]))
        return
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("**Usar como pesos objetivo** de tu portafolio actual")
        cur_tw = st.session_state.get("target_weights") or {}
        name_now = st.session_state.get("portfolio_name") or "(sin nombre)"
        st.caption("Solo cambia los pesos objetivo (y cómo se construyó). No registra compras ni toca tus transacciones.")
        if cur_tw:
            with st.popover("🎯 Usar como pesos objetivo", width="stretch"):
                st.warning(f"**{name_now}** ya tiene {len(cur_tw)} pesos objetivo. Se reemplazarán por los {len(tw)} de "
                           "este resultado (tus transacciones no cambian).")
                if st.button("Sí, reemplazar mis pesos objetivo", type="primary", key="bld_use_confirm"):
                    st.session_state["target_weights"] = tw
                    st.session_state["build_settings"] = bs
                    st.session_state["_flash"] = "🎯 Pesos objetivo actualizados con el resultado de Construir."
                    st.rerun()
        elif st.button("🎯 Usar como pesos objetivo", width="stretch", key="bld_use"):
            st.session_state["target_weights"] = tw
            st.session_state["build_settings"] = bs
            st.session_state["_flash"] = "🎯 Pesos objetivo guardados."
            st.rerun()
    with a2:
        st.markdown("**Guardar como portafolio nuevo**")
        st.caption("Nace sin transacciones: solo con estos pesos objetivo. Luego, en Rebalanceo, genera el plan de compra inicial.")
        nm = st.text_input("Nombre del portafolio nuevo", key="bld_new_name", placeholder="Ej. Construido 2026")
        nm = nm.strip()
        hidden_nm = nm.startswith(".")
        if hidden_nm:
            st.caption("El nombre no puede empezar con punto (se reserva para archivos internos de la app).")
        exists = nm in list_portfolios() if nm else False
        bench = st.session_state.get("benchmark", "SPY")
        if exists:
            st.warning(f"Ya existe un portafolio llamado **{nm}**. Guardar lo reemplazaría por completo "
                       "(incluidas sus transacciones).")
            confirm = st.checkbox("Entiendo que reemplaza al existente", key="bld_over_ok")
        else:
            confirm = True
        if st.button("💾 Guardar como portafolio nuevo", width="stretch", key="bld_save", disabled=(not nm or not confirm or hidden_nm)):
            if st.session_state.get("private_mode"):
                st.warning("Modo privado: no se escribe nada.")
            elif save_built_portfolio(nm, tw, bs, bench, estimate_log=st.session_state.get("estimate_log")):
                st.session_state["_bld_saved"] = nm
                st.rerun()
        saved = st.session_state.get("_bld_saved")
        if saved:
            st.success(f"Guardado: **{saved}** (sin transacciones).")
            if st.button(f"📂 Abrir «{saved}» ahora", key="bld_open"):
                data = load_portfolio(saved)
                if data:
                    apply_portfolio_data(data, saved)
                    st.session_state.pop("_bld_saved", None)
                    st.session_state["_flash"] = f"📂 Cargado: {saved}"
                    st.rerun()


def _render_stability(res: dict) -> None:
    """Indicador de estabilidad: qué tanto cambiaría el portafolio con otras fechas de corte y ventanas."""
    stb = res.get("stability") or {}
    if not stb:
        st.caption("Este resultado sale de una sola corrida: mover unos días la fecha o quitar un activo del universo puede cambiarlo bastante.")
        return
    acc = {"Alta": C_GREEN, "Media": C_GOLD, "Baja": C_RED}[stb["label"]]
    c1, c2, c3 = st.columns([1, 1, 2.2], vertical_alignment="center")
    with c1:
        kpi_card("Estabilidad del portafolio", f"{stb['overall']:.0%}", f"{stb['label']} · {stb['n_runs']} corridas", accent=acc)
    with c2:
        if stb.get("sel_overall") is not None:
            kpi_card("Consistencia al elegir", f"{stb['sel_overall']:.0%}", "cortes en que se elegiría cada activo", accent=C_BLUE)
    with c3:
        st.caption(f"Se repitió la optimización con {stb['n_runs']} combinaciones de fecha de corte y ventana (los mismos activos).",
                   help=f"**Estabilidad** = 100 % menos lo que cambia el portafolio, en promedio, entre una corrida y el resultado "
                        f"(el peor caso mueve {stb['turnover_max']:.0%} del portafolio). Alta ≥ 85 %, Media ≥ 70 %. En la tabla, cada activo trae "
                        "el rango de su peso entre corridas y en qué parte de los cortes lo habría elegido el puntaje.")


def _render_summary(res: dict, pv: dict | None) -> None:
    """Pestaña «Resumen»: la cifra histórica de referencia, el riesgo, la estabilidad y la tabla de pesos (las tarjetas de lo esperado
    ya van arriba, en el resultado)."""
    ret, vol, sharpe = res["stats"]
    cfg = res["cfg"]
    hret = res.get("hist_stats", res["stats"])[0]       # retorno solo-historial (si se eligió con estimaciones, `ret` ya las trae)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Histórico (referencia)" if pv else "Retorno esperado", f"{hret:.1%}",
                 "retorno estimado con el historial · no es pronóstico", accent=C_MUTED if pv else (C_GREEN if hret > 0 else C_RED))
    with k2:
        kpi_card("Riesgo", f"{vol:.1%}", "volatilidad anual", accent=C_GOLD)
    with k3:
        kpi_card("Sharpe", f"{sharpe:.2f}", f"vs. CETES {cfg['cetes']:.2%}", accent=C_BLUE)
    with k4:
        kpi_card("Activos", f"{len(res['weights'])}", f"{sum(1 for m in res['by_market'] if res['by_market'][m])} mercados")
    st.caption("El retorno histórico es la estimación del optimizador con el historial (ya recortada hacia abajo), en pesos.",
               help="Sirve para comparar opciones entre sí; para ver qué tan bien funciona el método, usa «¿Funciona?» → «Fuera de muestra».")
    if res["overrides"]:
        st.caption("🏦 Retorno fijado por la regla GBM (CETES " + f"{cfg['cetes']:.2%}" + "): " +
                   ", ".join(f"{t} {v:.2%}" for t, v in res["overrides"].items()))
    _render_stability(res)
    wt = _weights_table(res, pv)
    pct_cols = [c for c in ("Peso", "Esperado 12 m (análisis)", "Histórico (referencia)", "Retorno esp. (MXN)", "Riesgo (MXN)") if c in wt]
    for c in pct_cols:
        wt[c] = wt[c] * 100
    st.dataframe(wt, hide_index=True, width="stretch", height=35 * (len(wt) + 1) + 3,
                 column_config={c: st.column_config.NumberColumn(c, format="%.1f%%") for c in pct_cols})


def _plan_sentence(res: dict, plan: dict) -> str:
    """Una frase: cuántos activos se compran, cuánto se invierte y cuánto sobra."""
    n_tot = len(res["weights"])
    if plan["status"] == "ok":
        n_buy = plan["n_buy"]
        assets = f"**{n_tot} activos**" if n_buy >= n_tot else f"**{n_buy} de los {n_tot} activos**"
        txt = (f"Con **{_fmt_money(plan['cp']['cap_mxn'], 'MXN')}** compras {assets}: se invierten "
               f"**{_fmt_money(plan['spent_mxn'], 'MXN')}**" + (" (con comisiones)" if plan["use_fees"] else "") +
               f" y sobran **{_fmt_money(plan['left_mxn'], 'MXN')}**.")
        if n_buy < n_tot:
            txt += " Los demás no alcanzan para comprar 1 título con ese monto."
    elif plan["status"] == "nocap":
        txt = f"El portafolio tiene **{n_tot} activos**. Indica cuánto vas a invertir (Paso 1, arriba) para ver cuánto comprar de cada uno."
    else:
        txt = f"El portafolio tiene **{n_tot} activos**."
    return txt.replace("$", "\\$")


def _worst_crisis(res: dict) -> dict | None:
    """La peor crisis histórica. Con lista de compra se mide con lo que de verdad se compra (pesos reales y el sobrante como efectivo
    sin rendimiento); sin ella, con los pesos teóricos."""
    rows = (res.get("lab") or {}).get("stress") or []
    rp = res.get("real_plan")
    if rp and rp.get("weights"):
        rows = buildlab.stress_reweight(rows, rp["weights"], rp["invested"], rp["cost"])
    ok = [r for r in rows if r.get("ok")]
    return min(ok, key=lambda r: r["portfolio"]) if ok else None


def _render_cards(res: dict, pv: dict | None) -> None:
    """Esperado a 12 meses · año malo · peor crisis."""
    c = st.columns(3)
    if pv:
        p = pv["port"]
        money = p.get("money") or {}
        with_cap = f"con {be._mxn(pv['cap'])}" if pv["cap_user"] else f"por cada {be._mxn(pv['cap'])}"
        inv = (pv.get("real") or {}).get("invested")
        if inv is not None and inv < 0.995:
            with_cap += f" (se invierte {inv:.0%})"
        with c[0]:
            kpi_card("Esperado a 12 meses", be._pct(p["mu"]), f"{be._mxn(money['mu'])} {with_cap}" if money else "por análisis · en pesos",
                     accent=C_GREEN if p["mu"] > 0 else C_RED)
        with c[1]:
            kpi_card("Año malo (1 de cada 10)", be._pct(p["low"]), be._mxn(money["low"]) if money else "", accent=C_RED)
    else:
        hret = res.get("hist_stats", res["stats"])[0]
        with c[0]:
            kpi_card("Histórico (referencia)", f"{hret:.1%}", "sin estimación por análisis · no es pronóstico", accent=C_MUTED)
        with c[1]:
            kpi_card("Año malo (1 de cada 10)", "—", "sin estimación por análisis", accent=C_MUTED)
    w = _worst_crisis(res)
    with c[2]:
        if w:
            kpi_card("Peor crisis", be._pct(w["portfolio"]), f"{w['name']} · en dólares · S&P 500 {be._pct(w['bench'])}",
                     accent=C_RED if w["portfolio"] < 0 else C_GREEN)
        else:
            kpi_card("Peor crisis", "—", "no se pudo calcular (ver Riesgo → Estrés)", accent=C_MUTED)
    real = res.get("real_plan")
    st.caption("Escenarios con supuestos, no pronósticos." + (" Calculados sobre lo que de verdad compras (pesos reales de la lista de "
                                                               "compra; el sobrante cuenta como efectivo sin rendimiento)." if real else ""),
               help="Esperado y año malo: estimación por análisis a 12 meses, en pesos (año malo = 1 de cada 10 años sale peor que eso). "
                    "Peor crisis: lo que habría pasado con estos pesos en la peor de las crisis históricas que usa la app, medido en "
                    "dólares; se calcula al construir." + (" Con monto, todo se mide sobre lo que realmente se compra: los pesos reales "
                                                           "tras redondear a títulos, el sobrante como efectivo que no rinde y las "
                                                           "comisiones como costo." if real else ""))


def _render_build_notes(res: dict) -> None:
    notes, gone = res.get("notes", []), res.get("unavailable") or {}
    if not notes and not gone:
        return
    with st.expander(f"Avisos de la construcción ({len(notes) + (1 if gone else 0)})"):
        for n in notes:
            st.caption("ℹ️ " + n)
        if gone:
            st.caption(f"⚠️ {len(gone)} activo(s) del universo no se pudieron usar (no se detuvo la construcción; se siguió con el resto):")
            st.dataframe(pd.DataFrame({"Ticker": list(gone), "Motivo": list(gone.values())}), hide_index=True,
                         width="stretch", height=min(35 * (len(gone) + 1) + 3, 280))


def _render_analysis(res: dict, pv: dict | None, cap_mxn: float | None) -> None:
    with st.expander("Ver análisis", expanded=False):
        t_perf, t_comp, t_risk, t_ok = st.tabs(["Rendimiento", "Composición", "Riesgo", "¿Funciona?"])
        with t_perf:
            s_sum, s_est, s_mc = st.tabs(["Resumen", "Rendimiento esperado", "Monte Carlo"])
            with s_sum:
                _render_summary(res, pv)
            with s_est:
                be.render_tab(res)
            with s_mc:
                ba.render_montecarlo(res, cap_mxn or 0.0)
        with t_comp:
            s_split, s_front = st.tabs(["Reparto", "Frontera y correlación"])
            with s_split:
                ba.render_split(res, _render_market_chart)
            with s_front:
                _render_frontier(res)
                _render_corr(res)
        with t_risk:
            s_met, s_hist, s_stress = st.tabs(["Métricas", "Historial", "Estrés"])
            with s_met:
                ba.render_metrics(res)
            with s_hist:
                ba.render_history(res)
            with s_stress:
                ba.render_stress(res)
        with t_ok:
            s_oos, s_cmp = st.tabs(["Fuera de muestra", "Estrategias"])
            with s_oos:
                ba.render_oos(res)
                if res.get("est_used"):
                    st.caption("ℹ️ Esta prueba usa solo el historial: los precios objetivo de analistas de fechas pasadas no existen, así que el "
                               "método por análisis no se puede probar hacia atrás.")
            with s_cmp:
                ba.render_compare(res)


def _render_result(res: dict) -> None:
    # Cada bloque va en su propio contenedor: Streamlit reconoce los elementos por su posición, así que si un aviso aparece o desaparece
    # arriba (p. ej. al cambiar el monto), «Ver análisis» y sus pestañas NO deben moverse de lugar ni cerrarse.
    c_warn, c_head, c_buy, c_act, c_notes, c_an = (st.container() for _ in range(6))
    with c_warn:
        if res["violations"]:
            st.error("No se lograron cumplir los límites por mercado:\n- " + "\n- ".join(res["violations"]) +
                     "\n\nAjusta los % por mercado, el peso máximo por activo o el número de activos y vuelve a construir.")
        if res.get("extra_violations"):
            st.warning("No se pudieron cumplir todos tus ajustes (probablemente se contradicen entre sí o con los límites por mercado):\n- "
                       + "\n- ".join(res["extra_violations"]) + "\n\nEl resultado es lo más cercano posible; revisa los ajustes si no te sirve.")
    plan = _buy_plan(res)
    res["real_plan"] = _real_plan(plan)          # lo que se compra de verdad: las tarjetas y el análisis lo usan (None sin monto o sin precios)
    pv = be.portfolio_view(res)
    with c_head:
        section("RESULTADO")
        st.markdown(_plan_sentence(res, plan))
        _render_cards(res, pv)
    with c_buy:
        _render_buy_list(res, plan)
    with c_act:
        _actions(res)
    with c_notes:
        _render_build_notes(res)
    with c_an:
        _render_analysis(res, pv, plan["cp"]["cap_mxn"])


# ─────────────────────────────────────────────────────────────
# PÁGINA
# ─────────────────────────────────────────────────────────────

def _universe_ui(cat: dict) -> None:
    ss = st.session_state
    if not cat["meta"]:
        st.warning("No se encontraron las listas del universo (pmgr/universe_data). Se usa el universo base original.")
        return
    labels = {k: cat["lists"][k]["label"] for k in LIST_ORDER_KEYS if k in cat["lists"]}
    st.multiselect("Listas a usar", list(labels), format_func=lambda k: f"{labels[k]} ({len(cat['lists'][k]['tickers'])})",
                   key="bld_lists", help=f"Cada lista es una foto guardada el {cat['date']}: construir no consulta "
                                         "ninguna página externa para saber qué hay en el universo.")
    try:
        from datetime import date as _d
        age = (_d.today() - _d.fromisoformat(cat["date"])).days
        if age > 120:
            st.warning(f"Las listas tienen {age} días: pueden faltar emisoras nuevas o sobrar las que salieron de un índice.")
    except Exception:
        pass
    df = _frame(tuple(ss.get("bld_lists") or []))
    st.markdown("**Filtros**")
    f1, f2 = st.columns(2, gap="large")
    with f1:
        sec_opts = sorted(df["Sector"].unique())
        ss["bld_f_sector"] = [x for x in (ss.get("bld_f_sector") or []) if x in sec_opts]
        st.multiselect("Sector", sec_opts, key="bld_f_sector")
        ind_pool = df[df["Sector"].isin(ss.get("bld_f_sector") or sec_opts)]["Industria"]
        ind_opts = sorted(x for x in ind_pool.unique() if x)
        ss["bld_f_ind"] = [x for x in (ss.get("bld_f_ind") or []) if x in ind_opts]
        st.multiselect("Industria", ind_opts, key="bld_f_ind")
        st.multiselect("Tipo", ["Acción", "ETF"], key="bld_f_types")
    with f2:
        st.multiselect("Capitalización (solo acciones)", [c for c, _ in CAP_BUCKETS], key="bld_f_cap")
        st.selectbox("Liquidez mínima", [l for l, _ in LIQ_STEPS], key="bld_f_liq",
                     help="Volumen promedio diario en dólares de los últimos ~3 meses (al generar las listas).")
        st.slider("Dividendo mínimo del activo (%)", 0.0, 8.0, step=0.5, key="bld_f_dy",
                  help="Rendimiento por dividendo de los últimos 12 meses (al generar las listas).")
    fdf = _filtered_frame()
    st.caption(f"{len(fdf):,} de {len(df):,} activos pasan los filtros.")
    st.multiselect("Excluir activos concretos", sorted(set(fdf["Ticker"]) | set(ss.get("bld_excl") or [])), key="bld_excl",
                   help="Quita de la selección los que no quieras comprar aunque pasen los filtros.")

    st.markdown("**Buscar y agregar cualquier ticker**")
    q = st.text_input("Buscar por ticker o nombre", key="bld_search", placeholder="Ej. tesla, WALMEX, VOO")
    extra = dict(ss.get("bld_extra") or {})
    if q.strip():
        hits = search_catalog(q)
        if hits.empty:
            st.caption("Sin coincidencias en el catálogo. Puedes agregar el ticker tal cual si Yahoo lo reconoce:")
            t_new = q.strip().upper()
            m_new = market_for(t_new)
            if st.button(f"➕ Agregar {t_new} ({MARKET_LABELS[m_new]})", key="bld_add_raw_btn"):
                extra[t_new] = m_new
                ss["bld_extra"] = extra
                st.rerun()
        else:
            st.dataframe(hits[["Ticker", "Nombre", "Mercado", "Sector", "Tipo"]].assign(
                Mercado=hits["Mercado"].map(MARKET_LABELS)), hide_index=True, width="stretch",
                height=min(35 * (len(hits) + 1) + 3, 300))
            pick = st.multiselect("Agregar al universo", list(hits["Ticker"]), key="bld_search_pick")
            if st.button("➕ Agregar seleccionados", key="bld_add_btn", disabled=not pick):
                for t in pick:
                    extra[t] = market_for(t)
                ss["bld_extra"] = extra
                st.rerun()
    if extra:
        st.caption("Agregados a mano: " + ", ".join(f"{t} ({MARKET_LABELS.get(m, m)})" for t, m in extra.items()))
        if st.button("Quitar los agregados", key="bld_extra_clear"):
            ss["bld_extra"] = {}
            st.rerun()
    warn_us = [t for t, m in extra.items() if m in ("USA", "Criptos") and is_mxn_ticker(t)]
    if warn_us:
        st.warning("Agregaste con .MX a mercados de EE. UU./cripto: " + ", ".join(warn_us) +
                   ". Un activo de EE. UU. se compra en dólares con su ticker original; revísalo.")


def _fixed_ui(tickers: list[str]) -> dict[str, float]:
    """Activos fijos: siempre en el portafolio, con peso fijo. Devuelve {ticker: fracción}."""
    fx_opts = sorted(set(tickers))
    st.session_state["bld_fixed"] = [t for t in (st.session_state.get("bld_fixed") or []) if t in fx_opts]
    st.markdown("**Activos fijos**")
    fixed_sel = st.multiselect("Siempre en el portafolio, con peso fijo", fx_opts, key="bld_fixed",
                               help="Entran aunque el puntaje no los elija y cuentan dentro del máximo de activos.")
    fixed_w = dict(st.session_state.get("bld_fixed_w") or {})
    fixed: dict[str, float] = {}
    if fixed_sel:
        fcols = st.columns(min(len(fixed_sel), 4))
        for i, t in enumerate(fixed_sel):
            with fcols[i % len(fcols)]:
                fixed[t] = st.number_input(f"{t} (%)", min_value=0.5, max_value=100.0, step=0.5,
                                           value=float(fixed_w.get(t, 5.0)), key=f"bld_fw_{t}")
    st.session_state["bld_fixed_w"] = {**fixed_w, **fixed}
    return {t: v / 100 for t, v in fixed.items()}


def _cetes_banxico() -> tuple[float | None, str]:
    token = st.session_state.get("banxico_token") or _load_banxico_token()
    return fetch_cetes_checked(token or "")


def _advanced_ui(cetes: float, cetes_real: float | None, cetes_date: str) -> dict:
    """Todo lo que no es monto ni riesgo, por tema. Devuelve lo que necesita la construcción."""
    ss = st.session_state
    cat = load_catalog()
    t_mkt, t_act, t_rul, t_fee, t_exp = st.tabs(["Mercados", "Activos", "Reglas", "Comisiones", "Experto"])
    with t_mkt:
        cols = st.columns(len(MARKETS))
        for c, m in zip(cols, MARKETS):
            with c:
                st.number_input(MARKET_LABELS[m] + " (%)", min_value=0, max_value=100, step=5, key=f"bld_alloc_{m}",
                                on_change=_alloc_edited)
        alloc = _alloc()
        total = alloc_total(alloc)
        limits = market_limits(alloc)
        ok_total = abs(total - 100) < 1e-9
        st.markdown(
            f"<div style='font-size:0.78rem;color:{C_GREEN if ok_total else C_ORANGE};'>Total asignado: <b>{total:.0f}%</b>"
            + ("" if ok_total else " — debe sumar exactamente 100%") + "</div>", unsafe_allow_html=True)
        if limits:
            st.caption("Bandas: " + " · ".join(f"{MARKET_LABELS[m]} {lo:.1%}–{hi:.1%}" for m, (lo, hi) in limits.items()),
                       help="Cada mercado se mueve dentro de una banda alrededor de su objetivo (30 % del objetivo, entre 1.5 y 4 puntos) "
                            "para que el optimizador tenga holgura. Si cambias un %, el perfil pasa a «Personalizado».")
    with t_act:
        _universe_ui(cat)
        tickers, mkt = _universe_selection()
        by_m = {m: sum(1 for t in tickers if mkt.get(t) == m) for m in MARKETS}
        st.caption(f"**{len(tickers):,} activos** en el universo · " + " · ".join(f"{MARKET_LABELS[m]} {n}" for m, n in by_m.items()))
        fixed = _fixed_ui(tickers)
    with t_rul:
        r1, r2, r3 = st.columns(3, gap="large")
        with r1:
            max_assets = st.slider("Máximo de activos", 5, 40, key="bld_max_assets",
                                   help="Es el tope: si tu monto es chico se arman menos activos (cada posición debe pesar al menos "
                                        "MX\\$1,000). Se reparten entre los mercados en proporción a su peso (mínimo 1 por mercado).")
            max_w = st.slider("Peso máximo por activo (%)", 5, 50, key="bld_max_w") / 100
            min_w = st.slider("Peso mínimo por activo (%)", 0.0, 10.0, step=0.5, key="bld_min_w",
                              help="Cada activo elegido recibe al menos este peso (0 = sin mínimo).")
        with r2:
            max_sector = st.slider("Máximo por sector (%)", 10, 100, step=5, key="bld_max_sector",
                                   help="Tope a la suma de las acciones de un mismo sector (100 = sin tope). Los ETF no cuentan: "
                                        "ya son diversificados.")
            max_vol = st.number_input("Volatilidad máxima del portafolio (% anual)", min_value=0.0, max_value=80.0, step=1.0,
                                      key="bld_max_vol", help="0 = sin límite. Se mide en pesos con la covarianza estimada.")
            max_beta = st.number_input("Beta máxima contra el benchmark", min_value=0.0, max_value=3.0, step=0.1,
                                       key="bld_max_beta", help="0 = sin límite.")
            min_dy = st.number_input("Dividendo mínimo del portafolio (% anual)", min_value=0.0, max_value=15.0, step=0.5,
                                     key="bld_min_dy", help="Suma ponderada del rendimiento por dividendo de los últimos 12 meses "
                                                           "(0 = sin mínimo). Es un dato pasado, no una promesa.")
        with r3:
            strategy = st.selectbox("Estrategia", STRATEGIES, key="bld_strategy", format_func=lambda s: _STRAT_LABEL.get(s, s))
            years = st.slider("Historial (años)", 1, 10, key="bld_years",
                              help="Cuántos años de precios se usan para elegir y optimizar. Más años = más estable, pero "
                                   "deja fuera a los activos jóvenes.")
            bench_sel = st.selectbox("Benchmark", list(buildlab.BENCHMARKS) + ["Otro…"], key="bld_bench",
                                     format_func=lambda k: buildlab.BENCHMARKS.get(k, "Otro ticker…"),
                                     help="Contra qué se comparan beta, alfa, tracking error y las gráficas. Se compara en pesos.")
            if bench_sel == "Otro…":
                bench = st.text_input("Ticker del benchmark", key="bld_bench_custom", placeholder="Ej. IVV (mejor un ETF)").strip().upper() \
                    or buildlab.DEFAULT_BENCH
            else:
                bench = bench_sel
        st.caption("Los ajustes de peso, sector, volatilidad, beta y dividendo son opcionales y vienen apagados. Si dos se contradicen, "
                   "el resultado te avisa cuál no se pudo cumplir.")
        st.caption((f"Tasa libre de riesgo: CETES 28d de Banxico, {cetes_real:.2%} ({cetes_date}), automática." if cetes_real is not None
                    else f"Tasa libre de riesgo: CETES 28d que capturaste, {cetes:.2%}."),
                   help="Es la tasa con la que se miden Sharpe y Sortino, y la que fija el retorno de los fondos GBM (GBMRETOBF = CETES + 1 %, "
                        "GBMGUBLBF = CETES, GBMPDEUB = CETES + 0.5 %, GBMDINTBM = 5 % fijo): en fondos de deuda el historial no sirve.")
        extra = {"min_w": min_w / 100, "max_sector": max_sector / 100, "max_vol": max_vol / 100,
                 "max_beta": float(max_beta), "min_dy": min_dy / 100, "fixed": fixed}
    with t_fee:
        _fees_ui()
    with t_exp:
        est_on = None
        est_cfg, est_on = be.settings_ui(cetes)
    return {"alloc": alloc, "ok_total": ok_total, "tickers": tickers, "mkt": mkt, "by_m": by_m, "max_assets": int(max_assets),
            "max_w": float(max_w), "strategy": strategy, "years": int(years), "bench": bench, "extra": extra, "est_on": bool(est_on),
            "est_cfg": est_cfg}


def _step_capital() -> None:
    section("PASO 1 · ¿CUÁNTO VAS A INVERTIR?")
    c_amt, c_ccy = st.columns([2, 1], vertical_alignment="bottom")
    with c_ccy:
        ccy = st.radio("Moneda", ["MXN", "USD"], key="bld_cap_ccy", horizontal=True)
    with c_amt:
        st.number_input(f"Monto a invertir ({ccy})", min_value=0.0, step=1000.0 if ccy == "MXN" else 100.0,
                        format="%.0f" if ccy == "MXN" else "%.2f", key="bld_capital_mxn" if ccy == "MXN" else "bld_capital_usd",
                        help="Con este monto se elige cuántos activos caben (cada posición debe pesar al menos MX\\$1,000), se descartan los "
                             "títulos de la BMV que no alcanzan para su lugar, se arma la lista de compra y se simula el Monte Carlo. "
                             "Si lo cambias después de construir, vuelve a construir para que se reelijan los activos.")
    cp = _capital()
    if cp["cap"] > 0:
        if cp["fx"]:
            other = _fmt_money(cp["cap_usd"], "USD") if ccy == "MXN" else _fmt_money(cp["cap_mxn"], "MXN")
            st.caption(f"≈ {other} · tipo de cambio {cp['fx']:,.4f} MXN por USD".replace("$", "\\$"))
        else:
            st.caption("No hay tipo de cambio USD/MXN disponible ahora para convertir el monto.")


def _step_risk() -> None:
    section("PASO 2 · ¿CUÁNTO RIESGO?")
    st.radio("Perfil de riesgo", _RISK_PROFILES, key="bld_profile", index=None, horizontal=True, on_change=_apply_profile,
             label_visibility="collapsed",
             help="El perfil decide cuánto del portafolio va a cada mercado: más EE. UU. y cripto = más riesgo; más renta fija y FIBRAs "
                  "= menos. Puedes afinar los % en Ajustes avanzados → Mercados.")
    prof = PROFILES.get(st.session_state.get("bld_profile"))
    if prof:
        st.caption(" · ".join(f"{MARKET_LABELS[m]} {int(prof.get(m, 0))} %" for m in MARKETS))
    else:
        st.caption("Perfil personalizado: cambiaste los % por mercado (Ajustes avanzados → Mercados). Elige un perfil para volver a los suyos.")


def tab_builder() -> None:
    _init_state()
    ss = st.session_state
    cetes_real, cetes_date = _cetes_banxico()
    cetes = float(cetes_real) if cetes_real is not None else float(ss.get("bld_cetes_manual", 9.0)) / 100
    cetes_src = "banxico" if cetes_real is not None else "manual"
    # Se dibuja primero lo avanzado (para conocer el universo y los límites) pero se muestra después del botón
    top, adv_box = st.container(), st.container()
    with adv_box:
        with st.expander("Ajustes avanzados", expanded=False):
            adv = _advanced_ui(cetes, cetes_real, cetes_date)
    tickers, mkt, alloc = adv["tickers"], adv["mkt"], adv["alloc"]
    with top:
        _step_capital()
        _step_risk()
        if cetes_real is None:           # solo si Banxico falla se pide la tasa a mano
            st.warning("No pude obtener CETES de Banxico (falta el token o Banxico no respondió). Captura la tasa 28d: se usa como tasa "
                       "libre de riesgo y para los fondos GBM.")
            st.number_input("CETES 28d (% anual)", min_value=0.0, max_value=30.0, step=0.05, key="bld_cetes_manual")
        empty = [MARKET_LABELS[m] for m in MARKETS if alloc.get(m, 0) > 0 and adv["by_m"][m] == 0]
        if empty:
            st.warning("Tienes porcentaje asignado a mercados sin ningún activo en el universo: **" + ", ".join(empty) +
                       "**. Agrega listas o quita filtros en Ajustes avanzados → Activos.")
        st.markdown("<br>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns([1.3, 2.6, 1], vertical_alignment="center")
        with b1:
            go_btn = st.button("🏗️ Construir portafolio", type="primary", key="bld_go", width="stretch",
                               disabled=(not adv["ok_total"] or len(tickers) < 2))
        changes = _adv_changes()
        with b2:
            if changes:
                by_g: dict[str, int] = {}
                for g, _ in changes:
                    by_g[g] = by_g.get(g, 0) + 1
                st.caption(("⚙️ **1 ajuste avanzado** distinto al valor de inicio: " if len(changes) == 1 else
                            f"⚙️ **{len(changes)} ajustes avanzados** distintos al valor de inicio: ")
                           + ", ".join(f"{g} ({n})" for g, n in by_g.items()),
                           help="Cuáles: " + "; ".join(f"{g} → {lab}" for g, lab in changes))
            else:
                st.caption("Ajustes avanzados: valores de inicio.")
        with b3:
            if changes:
                st.button("Restablecer", key="bld_adv_reset", on_click=_reset_adv, width="stretch",
                          help="Devuelve todos los ajustes avanzados a su valor de inicio (no toca el monto ni el perfil).")
        if not adv["ok_total"]:
            st.caption("Los % por mercado deben sumar 100 % (Ajustes avanzados → Mercados).")
    _remember_prefs()
    prof = ss.get("bld_profile") or "Personalizado"
    cfg_now = dict(tickers=tickers, mkt=mkt, alloc=alloc, max_assets=adv["max_assets"], max_w=adv["max_w"],
                   strategy=adv["strategy"], years=adv["years"], cetes=float(cetes), cetes_source=cetes_src,
                   gbm_enabled=_GBM_ON, gbm_rule=dict(GBM_RULE), n_clusters=_N_CLUSTERS,
                   max_cluster_w=_MAX_CLUSTER_W, profile=prof, bench=adv["bench"], extra=adv["extra"], stable=_STABLE,
                   est_on=adv["est_on"], est_cfg=adv["est_cfg"], capital=_typed_capital(), capital_ccy=ss.get("bld_cap_ccy", "MXN"),
                   whole_mx=bool(ss.get("bld_whole", True)), fees=(lambda f: f if fees_mod.active(f) else None)(_fees_from_state()))
    # Todo lo que aparece debajo vive en UN contenedor fijo. Durante la construcción ahí va la barra de avance (en lugar del resultado
    # anterior, que de todos modos se va a reemplazar) y al terminar se vuelve a correr la página para dibujar el resultado: sin
    # `st.empty()` ni elementos que aparezcan y desaparezcan, para que el navegador no remonte el resultado ni cierre «Ver análisis».
    out_box = st.container()
    if go_btn:
        with out_box:
            bar = st.progress(0.0, text="Descargando precios…")

            def _prog(done: int, total: int, text: str) -> None:
                bar.progress(min(done / max(total, 1), 1.0), text=text)
            try:
                st.session_state["build_result"] = _build(cfg_now, _prog)
                _r = st.session_state["build_result"]
                if _r and not _r.get("error"):
                    try:
                        be.log_current(_r, label="al construir")          # bitácora: cada estimación queda guardada con su fecha
                    except Exception:
                        pass
            except Exception as e:           # un fallo inesperado (datos raros, Yahoo a medias) no debe tumbar la página
                st.session_state["build_result"] = {"error": "No se pudo construir el portafolio por un problema con los datos "
                                                             f"({type(e).__name__}: {str(e)[:160]}). Intenta de nuevo; si se repite, "
                                                             "quita del universo los activos más raros o cambia el historial."}
        st.rerun()

    res = st.session_state.get("build_result")
    with out_box:
        if res and not res.get("error") and not _RESULT_KEYS.issubset(res):
            # Resultado guardado por una versión anterior del código (la sesión sobrevive a un despliegue): se descarta
            st.session_state.pop("build_result", None)
            res = None
            st.info("La app se actualizó y el resultado anterior ya no es compatible. Presiona **Construir portafolio** otra vez.")
        if not res:
            empty_state("Aún no has construido nada", "Indica cuánto vas a invertir y tu perfil de riesgo, y presiona Construir: se eligen "
                        "los mejores activos de cada mercado, se optimiza en pesos y obtienes la lista de compra.", "🏗️")
            return
        if res.get("error"):
            st.error(res["error"])
            for n in res.get("notes", []):
                st.caption("ℹ️ " + n)
            return
        note_slot = st.container()
        changed = _cfg_changes(res["cfg"], cfg_now)
        if changed:
            note_slot.warning("⚠️ **Cambiaste ajustes después de construir** (" + ", ".join(changed) + "). Lo que ves abajo todavía es el "
                              "resultado de la configuración anterior: presiona **Construir portafolio** para actualizarlo.")
        _render_result(res)
