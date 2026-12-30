"""«Rendimiento esperado por análisis» en Construir: supuestos editables, etapa de descarga/cálculo al construir, pestaña con la
cifra principal (portafolio y cada activo), comparación al usar las estimaciones para elegir y ponderar, y bitácora fechada.

El cálculo vive en `pmgr/estimates.py` (puro) y la descarga en `pmgr/estdata.py` (caché, límite de Yahoo); aquí solo hay pantalla
y el pegamento con el resultado de Construir. Todo es en pesos, a 12 meses, y es un escenario con supuestos visibles: no un pronóstico."""

import json

import numpy as np
import pandas as pd
import streamlit as st

from pmgr import estdata, estimates
from pmgr.buildcore import candidate_pool, compare_runs, compute_estimates, est_run_inputs, run_pipeline
from pmgr.config import _today_mx, quote_ccy
from pmgr.data import fetch_tbill_rate, fx_now
from pmgr.theme import C_BLUE, C_GOLD, C_GREEN, C_MUTED, C_RED, kpi_card, section
from pmgr.universe import MARKET_LABELS, fixed_return_overrides

FX_LABELS = {"parity": "Paridad de tasas (CETES vs T-Bill)", "none": "Sin cambio (0 %)", "manual": "Manual"}
UI_DEFAULTS = {"bld_est_on": False, "bld_est_w_analyst": 45, "bld_est_w_fund": 30, "bld_est_w_risk": 25, "bld_est_haircut": 30,
               "bld_est_up_cap": 60, "bld_est_g_cap": 15, "bld_est_reval": 25, "bld_est_val_cap": 8, "bld_est_sharpe": 0.20,
               "bld_est_tech_cap": 3.0, "bld_est_fx_mode": FX_LABELS["parity"], "bld_est_fx_manual": 0.0}
_LEVEL_COLOR = {"Alta": C_GREEN, "Media": C_GOLD, "Baja": C_RED}


def init_state() -> None:
    for k, v in UI_DEFAULTS.items():
        st.session_state.setdefault(k, v)


def settings_from_state() -> dict:
    """Supuestos capturados → dict limpio de `estimates.clean_settings` (fracciones)."""
    ss = st.session_state
    mode = next((k for k, v in FX_LABELS.items() if v == ss.get("bld_est_fx_mode")), "parity")
    return estimates.clean_settings({
        "w_analyst": ss.get("bld_est_w_analyst", 45), "w_fund": ss.get("bld_est_w_fund", 30), "w_risk": ss.get("bld_est_w_risk", 25),
        "haircut": float(ss.get("bld_est_haircut", 30)) / 100, "up_cap": float(ss.get("bld_est_up_cap", 60)) / 100,
        "g_cap": float(ss.get("bld_est_g_cap", 15)) / 100, "reval": float(ss.get("bld_est_reval", 25)) / 100,
        "val_cap": float(ss.get("bld_est_val_cap", 8)) / 100, "sharpe": float(ss.get("bld_est_sharpe", 0.20)),
        "tech_cap": float(ss.get("bld_est_tech_cap", 3.0)) / 100, "fx_mode": mode, "fx_manual": float(ss.get("bld_est_fx_manual", 0.0))})


def _tbill() -> float | None:
    """T-Bill de Yahoo; si no se pudo bajar (la función devuelve un valor de respaldo) NO se usa: no se inventa."""
    try:
        r, src = fetch_tbill_rate()
        return None if src == "fallback" else float(r)
    except Exception:
        return None


def fx_info(settings: dict, cetes: float) -> dict:
    return estimates.fx_assumption(settings, cetes, _tbill())


# ─────────────────────────────────────────────────────────────
# SUPUESTOS (antes de construir)
# ─────────────────────────────────────────────────────────────

def settings_ui(cetes: float | None = None) -> tuple[dict, bool]:
    """Interruptor + supuestos (van dentro de Ajustes avanzados → Experto). Devuelve (supuestos, usar_para_elegir).
    `cetes` = tasa CETES en uso (fracción) para mostrar el tipo de cambio supuesto."""
    on = st.toggle("Usar estimaciones para elegir y ponderar", key="bld_est_on",
                   help="Apagado (por defecto): el portafolio se elige y se pondera con el historial; el rendimiento esperado por análisis solo "
                        "se muestra. Encendido: entre los mejores candidatos se prefiere a los de mayor rendimiento esperado por análisis y el "
                        "optimizador usa esos retornos en lugar de los históricos. Al construir verás cuánto cambian los pesos y la estabilidad.")
    st.caption("Mezcla analistas, fundamentales y un ancla de riesgo (CETES + prima), más un ajuste técnico chico. Pesos y supuestos editables.",
               help="Los datos salen de Yahoo. Si faltan (ETFs, FIBRAs con pocos analistas, fondos GBM, cripto) se usa lo que haya y se dice; "
                    "nunca se inventa un dato.")
    if True:
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown("**Pesos de cada fuente** (relativos)")
            st.number_input("Analistas", 0, 100, step=5, key="bld_est_w_analyst",
                            help="Además se reduce solo si hay pocos analistas (menos de 8) o mucha dispersión entre su objetivo alto y bajo.")
            st.number_input("Fundamentales", 0, 100, step=5, key="bld_est_w_fund")
            st.number_input("Riesgo (ancla)", 0, 100, step=5, key="bld_est_w_risk",
                            help="CETES + prima por riesgo. Siempre está disponible; si no hay más datos, manda.")
            st.number_input("Ajuste técnico máximo (± puntos)", 0.0, 10.0, step=0.5, key="bld_est_tech_cap",
                            help="Momentum de 12 meses y precio contra su media de 200 días. Solo suma o resta hasta este tope.")
        with c2:
            st.markdown("**Analistas y fundamentales**")
            st.number_input("Recorte por optimismo (%)", 0, 90, step=5, key="bld_est_haircut",
                            help="Los analistas suelen ser optimistas: se descuenta este % del alza que prometen sobre el precio actual.")
            st.number_input("Tope del alza que se acepta a analistas (%)", 0, 200, step=10, key="bld_est_up_cap")
            st.number_input("Tope de crecimiento de utilidades que se acredita (%)", 0, 50, step=1, key="bld_est_g_cap",
                            help="Se acredita entre −10 % y este tope: un +795 % de un año raro no es un crecimiento sostenible.")
            st.number_input("Valuación: parte de la brecha que se cierra en 12 meses (%)", 0, 100, step=5, key="bld_est_reval")
            st.number_input("Tope del ajuste por valuación (± puntos)", 0, 30, step=1, key="bld_est_val_cap")
        with c3:
            st.markdown("**Riesgo y tipo de cambio**")
            st.number_input("Sharpe supuesto del ancla", 0.0, 0.6, step=0.05, key="bld_est_sharpe",
                            help="Prima por riesgo = Sharpe supuesto × volatilidad del activo, con el mismo tope de 10 puntos del Monte Carlo.")
            st.radio("Tipo de cambio USD/MXN a 12 meses", list(FX_LABELS.values()), key="bld_est_fx_mode",
                     help="Los activos en dólares se llevan a pesos con este supuesto. «Paridad» es lo que implica la diferencia entre CETES y "
                          "T-Bill; «Sin cambio» no acredita ese diferencial.")
            if st.session_state.get("bld_est_fx_mode") == FX_LABELS["manual"]:
                st.number_input("Cambio anual del dólar (%; + = el peso se deprecia)", -30.0, 30.0, step=0.5, key="bld_est_fx_manual")
        s = settings_from_state()
        fxa = fx_info(s, float(cetes if cetes is not None else float(st.session_state.get("bld_cetes_manual", 9.0)) / 100))
        st.caption("Supuesto de tipo de cambio ahora: " + fxa["label"])
    return settings_from_state(), bool(on)


# ─────────────────────────────────────────────────────────────
# ETAPA AL CONSTRUIR
# ─────────────────────────────────────────────────────────────

def _gbm_fixed(cfg: dict, tickers: list[str]) -> dict:
    return fixed_return_overrides(cfg["cetes"], cfg["gbm_rule"], tickers) if cfg.get("gbm_enabled") else {}


def _slim(core: dict) -> dict:
    """Lo mínimo del resultado «sin estimaciones» que se conserva para comparar (sin tablas pesadas)."""
    return {k: core.get(k) for k in ("weights", "chosen", "stats", "stability", "mu", "vol", "by_market", "violations")}


def build_stage(core: dict, px: pd.DataFrame, fx_hist: pd.Series, mkt: dict, cfg: dict, bench_r, sector_of: dict, dy_of: dict,
                gone: dict, progress=None) -> tuple[dict, dict]:
    """Después del resultado «de siempre»: baja los datos de analistas (con caché y freno de Yahoo), calcula las estimaciones y, si
    `cfg['est_on']`, rehace la selección y los pesos con ellas. Devuelve (resultado final, claves extra para el resultado)."""
    settings, on = cfg.get("est_cfg") or estimates.clean_settings({}), bool(cfg.get("est_on"))
    rf = cfg["cetes"]
    fixed = list((cfg.get("extra") or {}).get("fixed") or {})
    pool = candidate_pool(core, mkt, extra=[t for t in fixed if t in px.columns]) if on else list(core["chosen"])
    try:
        inputs = estdata.fetch_inputs(pool, progress=progress)
    except Exception as e:                                   # nunca debe tumbar la construcción
        inputs = {"data": {}, "failed": {t: f"error inesperado ({type(e).__name__})" for t in pool}, "rate_limited": False, "from_cache": 0}
    fxa = fx_info(settings, rf)
    ests = compute_estimates(px, fx_hist, pool, inputs["data"], settings, rf, fxa["d"], fixed=_gbm_fixed(cfg, pool),
                             failed=inputs["failed"], today=_today_mx())
    extras = {"est_inputs": {"data": inputs["data"], "failed": inputs["failed"], "rate_limited": inputs["rate_limited"],
                             "from_cache": inputs["from_cache"], "asof": str(_today_mx())},
              "est_used": False, "est_pool": pool, "est_baseline": None, "est_compare": None, "est_mu_used": {}}
    rl_note = ("Yahoo limitó las peticiones mientras se bajaban los datos de analistas: algunos activos quedaron solo con el "
               "ancla de riesgo (se indica en cada uno). Espera unos minutos y vuelve a construir.") if inputs["rate_limited"] else None
    if rl_note:
        core["notes"].append(rl_note)
    if not on or not ests:
        return core, extras
    est = est_run_inputs(ests, px, mkt, rf, pool)
    alt = run_pipeline(px, cfg, mkt, bench_r, sector_of, dy_of, unavailable=gone, fx=fx_hist, est=est)
    if "error" in alt:
        core["notes"].append("Con las estimaciones por análisis no se pudo construir (" + alt["error"].splitlines()[0] +
                             "): se dejó el resultado con el historial.")
        return core, extras
    n_data = sum(1 for t in alt["chosen"] if t in ests and ("analyst" in ests[t]["components"] or "fund" in ests[t]["components"]))
    alt["notes"] = list(alt["notes"]) + ([rl_note] if rl_note else []) + [
        f"Se eligió y ponderó con el **rendimiento esperado por análisis** ({n_data} de {len(alt['chosen'])} activos con datos de "
        "analistas o fundamentales; el resto, con el ancla de riesgo). Compiten los mejores candidatos por puntaje histórico de cada mercado."]
    extras.update({"est_used": True, "est_baseline": _slim(core), "est_compare": compare_runs(core, alt, ests),
                   "est_mu_used": {t: float(est["mu"][t]) for t in alt["chosen"] if t in est["mu"]}})
    return alt, extras


# ─────────────────────────────────────────────────────────────
# CÁLCULO PARA PANTALLA
# ─────────────────────────────────────────────────────────────

def capital_mxn(res: dict) -> tuple[float, bool]:
    """(capital en pesos, es_el_del_usuario). Si no ha capturado capital se usa MX$100,000 de referencia."""
    ss = st.session_state
    cap = float(ss.get("bld_capital_mxn") or 0.0) if ss.get("bld_cap_ccy", "MXN") == "MXN" else float(ss.get("bld_capital_usd") or 0.0) * float(
        fx_now() or res.get("fx_last") or 0.0)
    return (cap, True) if cap > 0 else (100_000.0, False)


def asset_estimates(res: dict, settings: dict, tickers: list[str] | None = None) -> dict:
    """Estimaciones (con los supuestos de ahora) de los activos del portafolio, desde los datos bajados al construir."""
    cfg = res["cfg"]
    tks = [t for t in (tickers if tickers is not None else res["weights"]) if t in res["px"].columns]
    inp = res.get("est_inputs") or {"data": {}, "failed": {}}
    fxa = fx_info(settings, cfg["cetes"])
    return compute_estimates(res["px"], res.get("fx"), tks, inp["data"], settings, cfg["cetes"], fxa["d"],
                             fixed=_gbm_fixed(cfg, tks) | {t: v for t, v in res["overrides"].items() if t in tks},
                             failed=inp["failed"], today=_today_mx())


def _real_vol(res: dict, w: dict) -> float | None:
    """Volatilidad anual de lo que se compra de verdad (pesos reales) con la covarianza de la construcción."""
    try:
        chosen = list(res["chosen"])
        v = np.array([float(w.get(t, 0.0)) for t in chosen])
        if v.sum() <= 0:
            return None
        v = v / v.sum()
        return float(np.sqrt(max(v @ np.asarray(res["cov"]) @ v, 0.0)))
    except Exception:
        return None


def portfolio_view(res: dict, settings: dict | None = None) -> dict | None:
    """{ests, port, fx, cap, cap_user} o None si no se pudo calcular (la página sigue con el histórico)."""
    try:
        s = settings or settings_from_state()
        ests = asset_estimates(res, s)
        if not ests:
            return None
        cap, mine = capital_mxn(res)
        # Con monto: lo que de verdad se compra (pesos reales, el sobrante como efectivo sin rendimiento y las comisiones como costo);
        # sin monto o sin lista de compra: los pesos teóricos y todo invertido.
        rp = res.get("real_plan") if mine else None
        if rp and rp.get("weights"):
            vol = _real_vol(res, rp["weights"])
            port = estimates.portfolio_estimate(rp["weights"], ests, vol if vol is not None else float(res["stats"][1]), cap,
                                                invested=rp["invested"], cost=rp["cost"])
        else:
            rp = None
            port = estimates.portfolio_estimate(res["weights"], ests, float(res["stats"][1]), cap)
        return {"ests": ests, "port": port, "fx": fx_info(s, res["cfg"]["cetes"]), "cap": cap, "cap_user": mine, "settings": s,
                "real": rp}
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# PRESENTACIÓN
# ─────────────────────────────────────────────────────────────

def _pct(v, d: int = 1) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v * 100:+.{d}f}%".replace("+-", "-")


def _mxn(v: float, esc: bool = False) -> str:
    """Monto en pesos. `esc=True` para texto de markdown (un «$» sin escapar se lee como fórmula); las tarjetas (HTML) van sin escapar."""
    sign = "-" if v < 0 else ""
    v = abs(v)
    d = "\\$" if esc else "$"
    return f"{sign}MX{d}{v / 1e6:,.2f}M" if v >= 1e6 else f"{sign}MX{d}{v:,.0f}"


def headline_cards(pv: dict) -> None:
    """Esperado + mal / normal / muy buen año, en % y en dinero."""
    p = pv["port"]
    acc = C_GREEN if p["mu"] > 0 else C_RED
    c = st.columns(4)
    money = p.get("money") or {}
    with c[0]:
        kpi_card("Rendimiento esperado · 12 meses", _pct(p["mu"]), (f"{_mxn(money['mu'])} " + (f"con {_mxn(pv['cap'])}" if pv["cap_user"] else f"por cada {_mxn(pv['cap'])}")) if money else "por análisis · en pesos", accent=acc)
    with c[1]:
        kpi_card("Año malo (1 de cada 10)", _pct(p["low"]), _mxn(money["low"]) if money else "", accent=C_RED)
    with c[2]:
        kpi_card("Año normal (mediana)", _pct(p["median"]), _mxn(money["median"]) if money else "", accent=C_BLUE)
    with c[3]:
        kpi_card("Año muy bueno (1 de cada 10)", _pct(p["high"]), _mxn(money["high"]) if money else "", accent=C_GREEN)


def _estimate_table(res: dict, pv: dict) -> pd.DataFrame:
    rows = []
    for t, w in sorted(res["weights"].items(), key=lambda kv: -kv[1]):
        e = pv["ests"].get(t)
        if not e:
            continue
        c = e["components"]
        part = lambda k: f"{c[k]['ret_mxn'] * 100:+.1f}%" if k in c else "—"     # «—» = esa fuente no tiene datos (no se inventa)
        sh = e["shares"]
        rows.append({"Ticker": t, "Peso": w * 100, "Esperado 12 m": e["mu"] * 100,
                     "Rango (mal – muy bueno)": f"{e['low'] * 100:+.0f}% a {e['high'] * 100:+.0f}%", "Confianza": e["level"],
                     "Analistas": part("analyst"), "Fundamentales": part("fund"), "Riesgo (ancla)": part("risk"),
                     "Técnico": f"{e['tech']['adj'] * 100:+.1f}" if e.get("tech") else "—",
                     "Mezcla A/F/R": " / ".join(f"{sh.get(k, 0) * 100:.0f}" for k in ("analyst", "fund", "risk")),
                     "Histórico (ref.)": res.get("hist_mu", res["mu"]).get(t, np.nan) * 100})
    return pd.DataFrame(rows)


def _data_gaps(res: dict, pv: dict) -> None:
    inp = res.get("est_inputs") or {}
    fail = inp.get("failed") or {}
    if inp.get("rate_limited"):
        st.warning("Yahoo limitó las peticiones al bajar los datos de analistas. Los activos sin datos usan solo el ancla de riesgo. "
                   "Espera unos minutos y vuelve a construir (lo que ya se bajó queda en caché 6 horas).")
    lack = [(t, pv["ests"][t]) for t in res["weights"] if t in pv["ests"] and pv["ests"][t]["missing"]]
    if lack or fail:
        with st.expander(f"Datos que faltaron ({len(lack)} activo(s))"):
            st.caption("No se inventó ningún dato: cuando falta una fuente, su peso se reparte entre las que sí hay.")
            for t, e in lack:
                st.markdown(f"- **{t}**: " + "; ".join(e["missing"]) + ".")
            for t, why in fail.items():
                if t in res["weights"]:
                    st.markdown(f"- **{t}** (descarga): {why}.")


def _reason_blocks(res: dict, pv: dict) -> None:
    section("RAZONES POR ACTIVO")
    for t, w in sorted(res["weights"].items(), key=lambda kv: -kv[1]):
        e = pv["ests"].get(t)
        if not e:
            continue
        with st.expander(f"{t} · {w:.1%} del portafolio · esperado {_pct(e['mu'])} · confianza {e['level']}"):
            st.caption(f"Rango (1 de cada 10 años peor / mejor): {_pct(e['low'], 0)} a {_pct(e['high'], 0)}  ·  mediana {_pct(e['median'], 0)}")
            for r in e["reasons"]:
                st.markdown("- " + r.replace("$", "\\$"))


def render_tab(res: dict) -> None:
    s = settings_from_state()
    pv = portfolio_view(res, s)
    if pv is None:
        st.warning("No se pudo calcular el rendimiento esperado por análisis con estos datos. Abajo sigue el histórico como referencia.")
        return
    st.caption("Escenario a 12 meses, en pesos, con los supuestos de Ajustes avanzados → Experto. **No es un pronóstico**.",
               help="Se apoya en lo que dicen los analistas, en los fundamentales y en el riesgo, y trae su propio rango.")
    headline_cards(pv)
    p, fx = pv["port"], pv["fx"]
    cap_txt = (f"con tu capital de {_mxn(pv['cap'], True)}" if pv["cap_user"] else
               f"por cada {_mxn(pv['cap'], True)} invertidos (indica cuánto vas a invertir en el Paso 1 para verlo con tu monto)")
    st.caption(f"Confianza del portafolio: **{p['level']}** · {p['data_weight']:.0%} del peso tiene datos de analistas, fundamentales o regla fija · "
               f"rango = volatilidad histórica del portafolio ({p['vol']:.1%}) más la incertidumbre de la estimación · montos {cap_txt}. "
               f"Referencia histórica (no es pronóstico): {res.get('hist_stats', res['stats'])[0]:+.1%} anual.")
    st.caption("Tipo de cambio supuesto: " + fx["label"])
    if res.get("est_used"):
        built = (res["cfg"].get("est_cfg") or {})
        if estimates.clean_settings(built) != s:
            st.warning("Cambiaste los supuestos después de construir: los pesos se calcularon con los de entonces. "
                       "Presiona **Construir portafolio** para usarlos.")
    tbl = _estimate_table(res, pv)
    if not tbl.empty:
        cfgc = {c: st.column_config.NumberColumn(c, format="%.1f%%") for c in ("Peso", "Esperado 12 m", "Histórico (ref.)")}
        cfgc["Técnico"] = st.column_config.TextColumn("Técnico (pts)")
        st.dataframe(tbl, hide_index=True, width="stretch", height=35 * (len(tbl) + 1) + 3, column_config=cfgc)
        st.caption("Cada fuente se muestra por separado en pesos (en la tabla, el ajuste técnico es solo el ajuste). **Mezcla A/F/R** = qué parte "
                   "de la estimación viene de Analistas / Fundamentales / Riesgo, ya con su confiabilidad. Lo que falta se marca en «Datos que faltaron».")
    _data_gaps(res, pv)
    _reason_blocks(res, pv)
    _render_compare(res, s)
    _render_log(res, pv)


# ─────────────────────────────────────────────────────────────
# ¿QUÉ CAMBIA AL USAR LAS ESTIMACIONES?
# ─────────────────────────────────────────────────────────────

def _simulate(res: dict, s: dict) -> dict | None:
    """Rehace la construcción con las estimaciones (sin tocar el resultado actual) y devuelve la comparación."""
    cfg = res["cfg"]
    pool = candidate_pool(res, res["mkt"], extra=list((cfg.get("extra") or {}).get("fixed") or {}))
    inputs = estdata.fetch_inputs([t for t in pool if t in res["px"].columns])
    fxa = fx_info(s, cfg["cetes"])
    ests = compute_estimates(res["px"], res.get("fx"), pool, inputs["data"], s, cfg["cetes"], fxa["d"], fixed=_gbm_fixed(cfg, pool),
                             failed=inputs["failed"], today=_today_mx())
    est = est_run_inputs(ests, res["px"], res["mkt"], cfg["cetes"], pool)
    alt = run_pipeline(res["px"], cfg, res["mkt"], res.get("bench_r"), res["sector_of"], res["dy_of"], unavailable=res.get("unavailable"),
                       fx=res.get("fx"), est=est)
    if "error" in alt:
        return {"error": alt["error"]}
    return {"cmp": compare_runs(res, alt, ests), "rate_limited": inputs["rate_limited"], "failed": inputs["failed"],
            "settings": s, "key": res["built_at"], "mu_est": {t: float(est["mu"][t]) for t in alt["chosen"] if t in est["mu"]}}


def _render_compare(res: dict, s: dict) -> None:
    section("¿QUÉ CAMBIA SI USO ESTAS ESTIMACIONES PARA ELEGIR Y PONDERAR?")
    used = bool(res.get("est_used"))
    cmp_, extra_note = None, ""
    if used:
        cmp_ = res.get("est_compare")
        st.caption("Este portafolio **ya se eligió y ponderó con las estimaciones**. Abajo, la diferencia contra el mismo portafolio con el historial.")
    else:
        st.caption("El portafolio de arriba usa el historial (interruptor apagado). Puedes ver qué cambiaría sin tocar este resultado.")
        sim = st.session_state.get("bld_est_sim")
        if st.button("Simular con las estimaciones", key="bld_est_simgo"):
            with st.spinner("Descargando datos de analistas de los candidatos y reoptimizando…"):
                try:
                    st.session_state["bld_est_sim"] = _simulate(res, s)
                except Exception as e:
                    st.session_state["bld_est_sim"] = {"error": f"{type(e).__name__}: {str(e)[:140]}"}
            sim = st.session_state.get("bld_est_sim")
        if sim and sim.get("error"):
            st.error("No se pudo simular: " + sim["error"])
        elif sim and sim.get("key") == res["built_at"]:
            cmp_ = sim["cmp"]
            if sim.get("rate_limited"):
                st.warning("Yahoo limitó las peticiones: parte de los candidatos quedó solo con el ancla de riesgo.")
            if estimates.clean_settings(sim.get("settings")) != s:
                st.caption("⚠️ Simulado con supuestos anteriores a los que ves ahora; vuelve a simular para actualizar.")
    if not cmp_:
        return
    stb, sta = cmp_["stab_base"], cmp_["stab_alt"]
    k = st.columns(4)
    with k[0]:
        kpi_card("Cambio en los pesos (rotación)", f"{cmp_['turnover']:.0%}", f"{len(cmp_['enter'])} entran · {len(cmp_['leave'])} salen · {len(cmp_['stay'])} se quedan", accent=C_GOLD)
    with k[1]:
        kpi_card("Estabilidad (nuevo)", f"{sta['overall']:.0%}" if sta else "—",
                 f"con historial: {stb['overall']:.0%} ({stb['label']}) · ahora {sta['label']}" if stb and sta else "apagada: activa «Estabilizar» para medirla",
                 accent=C_BLUE)
    with k[2]:
        kpi_card("Esperado por análisis (nuevo)", _pct(cmp_["mu_est_alt"]) if cmp_["mu_est_alt"] is not None else "—",
                 f"con historial: {_pct(cmp_['mu_est_base'])} · mismo cálculo" if cmp_["mu_est_base"] is not None else "", accent=C_GREEN)
    with k[3]:
        kpi_card("Histórico (referencia, nuevo)", _pct(cmp_["hist_alt"][0]),
                 f"con historial: {_pct(cmp_['hist_base'][0])} · riesgo {cmp_['hist_base'][1]:.1%} → {cmp_['hist_alt'][1]:.1%}", accent=C_MUTED)
    ts = sorted(set(cmp_["w_base"]) | set(cmp_["w_alt"]), key=lambda t: -(cmp_["w_alt"].get(t, 0) + cmp_["w_base"].get(t, 0)))
    df = pd.DataFrame({"Ticker": ts, "Mercado": [MARKET_LABELS.get(res["mkt"].get(t, ""), "") for t in ts],
                       "Con historial": [cmp_["w_base"].get(t, 0.0) * 100 for t in ts],
                       "Con estimaciones": [cmp_["w_alt"].get(t, 0.0) * 100 for t in ts],
                       "Cambio (pts)": [(cmp_["w_alt"].get(t, 0.0) - cmp_["w_base"].get(t, 0.0)) * 100 for t in ts]})
    st.dataframe(df, hide_index=True, width="stretch", height=min(35 * (len(df) + 1) + 3, 520), column_config={
        c: st.column_config.NumberColumn(c, format="%.1f%%" if c != "Cambio (pts)" else "%+.1f") for c in ("Con historial", "Con estimaciones", "Cambio (pts)")})
    if cmp_.get("violations_alt"):
        st.warning("Con las estimaciones no se cumplen todos los límites: " + "; ".join(cmp_["violations_alt"]))
    st.caption("⚠️ El «esperado por análisis» del portafolio nuevo sube casi por construcción: se eligieron los activos con mejor estimación "
               "(sesgo del ganador), así que no lo tomes como una mejora real; la comparación útil es cuánto cambian los pesos y la estabilidad.")
    st.caption("La prueba «Fuera de muestra» y la comparación de estrategias siguen usando solo el historial: los precios objetivo de analistas de fechas "
               "pasadas no existen en Yahoo, así que este método no se puede probar hacia atrás. Es la razón por la que el interruptor viene apagado.")


# ─────────────────────────────────────────────────────────────
# BITÁCORA
# ─────────────────────────────────────────────────────────────

def log_current(res: dict, pv: dict | None = None, label: str = "") -> bool:
    """Guarda la estimación de ahora con su fecha en `estimate_log` (se guarda con el portafolio activo)."""
    pv = pv or portfolio_view(res)
    if not pv:
        return False
    last = res["px"].ffill().iloc[-1]
    entry = estimates.make_log_entry(str(_today_mx()), res["weights"], pv["ests"], pv["port"], pv["settings"], pv["fx"],
                                     {t: float(last[t]) for t in res["weights"] if t in last.index and np.isfinite(last[t])},
                                     capital=pv["cap"] if pv["cap_user"] else None, label=label)
    st.session_state["estimate_log"] = estimates.upsert_log(st.session_state.get("estimate_log"), entry)
    return True


def _render_log(res: dict, pv: dict) -> None:
    section("ESTIMACIONES GUARDADAS Y LO QUE PASÓ")
    log = st.session_state.get("estimate_log") or []
    st.caption("Cada vez que construyes se guarda la estimación con su fecha (junto con el portafolio activo; en modo privado no se escribe). "
               "Aquí se compara con lo que ha pasado desde entonces, comprando ese día a esos pesos y sin mover nada.")
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    with c1:
        if st.button("💾 Guardar esta estimación", key="bld_est_save"):
            ok = log_current(res, pv, label="manual")
            st.session_state["_est_saved_msg"] = "Guardada." if ok else "No se pudo guardar."
            st.rerun()
    with c2:
        if st.session_state.get("_est_saved_msg"):
            st.caption(st.session_state.pop("_est_saved_msg"))
    if not log:
        st.info("Aún no hay estimaciones guardadas.")
        return
    today = _today_mx()
    rows = []
    for i, e in enumerate(reversed(log)):
        ev = estimates.evaluate_log_entry(e, res["px"], today)
        pe = e.get("portfolio", {})
        real, lo, hi = ev.get("real_port"), ev.get("low_prorated"), ev.get("high_prorated")
        verdict = "—" if real is None or lo is None else ("dentro del rango" if lo <= real <= hi else ("por debajo del rango" if real < lo else "por encima del rango"))
        rows.append({"Fecha": e["date"], "Activos": len(e.get("weights", {})), "Esperado 12 m": pe.get("mu", np.nan) * 100,
                     "Mal año": pe.get("low", np.nan) * 100, "Muy buen año": pe.get("high", np.nan) * 100,
                     "Días": ev["days"], "Esperado prorrateado": ev.get("exp_prorated", np.nan) * 100,
                     "Real a la fecha": (np.nan if real is None else real * 100), "Resultado": verdict + (" (12 m cumplidos)" if ev["done"] else "")})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch", height=min(35 * (len(df) + 1) + 3, 360), column_config={
        c: st.column_config.NumberColumn(c, format="%.1f%%") for c in ("Esperado 12 m", "Mal año", "Muy buen año", "Esperado prorrateado", "Real a la fecha")})
    st.caption("«Esperado prorrateado» = lo esperado a 12 meses llevado a los días transcurridos. Con pocos días el real es solo ruido: la comparación "
               "empieza a valer con varios meses.")
    with st.expander("Detalle por activo de una estimación guardada"):
        sel = st.selectbox("Estimación", [f"{e['date']} · {len(e.get('weights', {}))} activos" for e in reversed(log)], key="bld_est_logsel")
        e = list(reversed(log))[[f"{x['date']} · {len(x.get('weights', {}))} activos" for x in reversed(log)].index(sel)]
        ev = estimates.evaluate_log_entry(e, res["px"], today)
        det = [{"Ticker": t, "Peso": w * 100, "Esperado 12 m": a["mu"] * 100, "Confianza": a["level"],
                "Real a la fecha": (ev["per_asset"].get(t, np.nan) * 100)} for t, w in e["weights"].items() for a in [e["assets"].get(t)] if a]
        st.dataframe(pd.DataFrame(det), hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(c, format="%.1f%%") for c in ("Peso", "Esperado 12 m", "Real a la fecha")})
        if st.button("Borrar esta estimación", key="bld_est_del"):
            st.session_state["estimate_log"] = [x for x in log if not (x["date"] == e["date"] and set(x.get("weights", {})) == set(e.get("weights", {})))]
            st.rerun()
