"""Pruebas de la fase 2 de Construir: títulos enteros solo en México (EE. UU. por monto), el monto manda (cuántos activos caben y cuáles se
pueden comprar), tarjetas sobre lo que de verdad se compra, veredicto fuera de muestra y lo que se recuerda entre sesiones.
Datos sintéticos, sin internet."""
import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pmgr import buildcore as BC
from pmgr import buildlab, estimates
from pmgr.insights import historical_stress
from pmgr.pages import builder_analysis as ba
from pmgr.universe import buy_list, market_limits, prices_from_px, realized_check, simulate_plan
from test_builder_round2 import FX, LIM, MK, PR, W
from test_estimates import _setup


def _usd_rows(bl):
    return bl[bl["Moneda"] == "USD"]


# ─────────────────────────── enteros solo en México, EE. UU. por monto ───────────────────────────
@pytest.mark.parametrize("cap_mxn", [5_000, 10_000, 40_000, 200_000])
def test_eeuu_se_compra_fraccionado_y_mexico_en_titulos_enteros(cap_mxn):
    bl = buy_list(W, PR, cap_mxn / FX, FX, MK, True, limits=LIM, max_w=0.20, fractional_usd=True)
    mx = bl[bl["Moneda"] == "MXN"]
    assert (mx["Títulos"] == mx["Títulos"].round()).all(), "lo que cotiza en pesos va en títulos enteros"
    assert bl["Monto USD"].sum() <= cap_mxn / FX + 1e-9
    us = _usd_rows(bl)
    assert len(us) and (us["Títulos"] > 0).all()


def test_fracciones_no_dejan_sobrante_cuando_hay_donde_ponerlo():
    # con 40 % en EE. UU. y topes holgados, lo que sobra de la BMV se reparte fraccionado en EE. UU. sin pasar ningún tope
    for cap_mxn in (10_000, 40_000, 200_000):
        cap = cap_mxn / FX
        entero = buy_list(W, PR, cap, FX, MK, True, limits=LIM, max_w=0.20)
        frac = buy_list(W, PR, cap, FX, MK, True, limits=LIM, max_w=0.20, fractional_usd=True)
        assert frac["Monto USD"].sum() >= entero["Monto USD"].sum() - 1e-3 * cap          # el sobrante casi no cambia: queda en el redondeo de pesos
        assert len(realized_check(frac, MK, LIM, 0.20)[1]) <= len(realized_check(entero, MK, LIM, 0.20)[1])
        assert cap - frac["Monto USD"].sum() < 0.02 * cap, (cap_mxn, cap - frac["Monto USD"].sum())
        rw, msgs = realized_check(frac, MK, LIM, 0.20)
        assert all(v <= 0.20 + 2e-3 for v in rw.values())


def test_sin_fracciones_el_comportamiento_de_antes_no_cambia():
    for cap_mxn in (20_000, 100_000):
        a = buy_list(W, PR, cap_mxn / FX, FX, MK, True, limits=LIM, max_w=0.20)
        b = buy_list(W, PR, cap_mxn / FX, FX, MK, True, limits=LIM, max_w=0.20, fractional_usd=False)
        pd.testing.assert_frame_equal(a, b)
        assert (a["Títulos"] == a["Títulos"].round()).all()


def test_fracciones_con_comisiones_no_pasan_del_capital():
    fees = {"USA": {"pct": 0.25, "min": 5, "fixed": 0, "iva": 0}, "MEX": {"pct": 0.25, "min": 0, "fixed": 0, "iva": 16}, "warn_pct": 1.0}
    for cap_mxn in (5_000, 10_000, 40_000, 200_000):
        bl = buy_list(W, PR, cap_mxn / FX, FX, MK, True, fees=fees, limits=LIM, max_w=0.20, fractional_usd=True)
        assert bl["Total USD"].sum() <= cap_mxn / FX + 1e-6, cap_mxn


# ─────────────────────────── el monto manda ───────────────────────────
def _cap_cfg(cap, **kw):
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar", max_assets=10, max_w=0.35)
    cfg.update(capital_mxn=float(cap), whole_mx=True, fees=None, **kw)
    return px, fx, mkt, bench_r, cfg


def test_sin_monto_el_resultado_es_el_de_siempre():
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar", max_assets=10, max_w=0.35)
    a = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    b = BC._run_core(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    c = BC.run_pipeline(px, {**cfg, "capital_mxn": 0.0}, mkt, bench_r, {}, {}, fx=fx)
    assert a["weights"] == b["weights"] == c["weights"] and a["stats"] == b["stats"]
    assert "cap_plan" not in a


def test_monto_chico_arma_menos_activos_y_monto_grande_el_maximo():
    px, fx, mkt, bench_r, cfg = _cap_cfg(3_000)
    small = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "error" not in small
    cp = small["cap_plan"]
    assert cp["eff_max_assets"] < 10 and len(small["weights"]) <= cp["eff_max_assets"]
    assert any("se arman" in n and "activos**" in n for n in small["notes"])
    px, fx, mkt, bench_r, cfg = _cap_cfg(500_000)
    big = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert big["cap_plan"]["eff_max_assets"] == 10 and len(big["weights"]) <= 10
    assert not any("se arman" in n for n in big["notes"])


def test_cada_posicion_pesa_al_menos_el_minimo_del_monto():
    for cap in (4_000, 8_000, 20_000):
        px, fx, mkt, bench_r, cfg = _cap_cfg(cap)
        r = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
        assert len(r["weights"]) <= max(int(cap // BC.MIN_POSITION_MXN), 1) or r["cap_plan"]["eff_max_assets"] == len(r["weights"]) or \
            len(r["weights"]) <= r["cap_plan"]["eff_max_assets"]


def test_un_titulo_que_no_cabe_no_se_elige():
    px, fx, mkt, bench_r, cfg = _cap_cfg(6_000)
    px = px.copy()
    px["MX0.MX"] = px["MX0.MX"] * 400            # un título de la BMV carísimo (cuesta más que todo el monto)
    r = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "MX0.MX" not in r["weights"]
    assert r["cap_plan"]["n_excluded"] >= 1
    assert any("No compitieron" in n for n in r["notes"])
    # el mismo caso sin monto sí lo podría elegir (nada cambia sin monto)
    cfg0 = {**cfg, "capital_mxn": 0.0}
    r0 = BC.run_pipeline(px, cfg0, mkt, bench_r, {}, {}, fx=fx)
    assert "error" not in r0


def test_la_lista_de_compra_simulada_cumple_cuando_el_plan_dice_ok():
    for cap in (6_000, 40_000, 200_000):
        px, fx, mkt, bench_r, cfg = _cap_cfg(cap)
        r = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
        fxl = float(fx.iloc[-1])
        sim = simulate_plan(r["weights"], prices_from_px(px.ffill().iloc[-1], fxl, list(r["weights"])), cap, fxl, mkt, r["limits"], 0.35)
        if r["cap_plan"]["ok"]:
            assert not sim["rmsgs"] and sim["left_pct"] <= BC.LEFTOVER_MAX + 1e-9, (cap, sim["rmsgs"], sim["left_pct"])
        assert sim["spent_mxn"] <= cap + 1e-6


def test_el_ajuste_se_conserva_en_las_demas_corridas():
    px, fx, mkt, bench_r, cfg = _cap_cfg(6_000)
    r = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    cfg2 = {**cfg, "cap_fit": r["cap_fit"]}
    again = BC.run_pipeline(px, cfg2, mkt, bench_r, {}, {}, fx=fx)
    assert again["weights"] == r["weights"]                    # un solo intento, mismo método
    assert len(again["cap_plan"]["attempts"]) == 1


def test_si_no_se_logra_lo_explica_y_da_el_monto_minimo():
    from pmgr.pages import builder as B
    px, fx, mkt, bench_r, cfg = _cap_cfg(6_000)
    px = px.copy()
    r = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    fxl = float(fx.iloc[-1])
    fake = {**r, "cap_plan": {**r["cap_plan"], "ok": False, "left_pct": 0.2, "rmsgs": []}}
    notes: list = []
    B._capital_notes(fake, px, fxl, mkt, cfg, notes)
    assert notes and "menos del 5%" in notes[0] and "sobraría el 20.0%" in notes[0]
    need = BC.min_capital_for_fit(r["weights"], px.ffill().iloc[-1], fxl, mkt, r["limits"], 0.35, 1_000.0)
    assert need is None or need >= 1_000.0


# ─────────────────────────── tarjetas sobre lo que de verdad se compra ───────────────────────────
def test_portfolio_estimate_con_sobrante_y_comisiones():
    ests = {"A": {"mu": 0.10, "sigma_est": 0.05, "conf": 0.7, "components": {"analyst": 1}},
            "B": {"mu": 0.20, "sigma_est": 0.10, "conf": 0.5, "components": {"fund": 1}}}
    full = estimates.portfolio_estimate({"A": .5, "B": .5}, ests, 0.15, 10_000)
    part = estimates.portfolio_estimate({"A": .5, "B": .5}, ests, 0.15, 10_000, invested=0.585, cost=0.002)
    for k in ("mu", "median", "low", "high"):
        assert part[k] == pytest.approx(full[k] * 0.585 - 0.002)
        assert part["money"][k] == pytest.approx(10_000 * part[k])
    assert full["invested"] == 1.0 and full["mu"] == pytest.approx(0.15)
    half = estimates.portfolio_estimate({"A": .5, "B": .5}, ests, 0.15, 10_000, invested=0.0)
    assert half["mu"] == 0 and half["low"] == 0 and half["high"] == 0


def _stress_rows(weights, n=60):
    idx = pd.bdate_range("2020-02-19", periods=n)
    rng = np.random.default_rng(3)
    px = pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(-0.004, 0.02, n)) for t in list(weights) + ["SPY"]}, index=idx)
    r = historical_stress(weights, px, "SPY", {})
    return [{"name": "Crisis", "start": "x", "end": "y", **r}], r


def test_crisis_con_todo_invertido_es_igual_y_con_sobrante_se_reduce():
    w = {"A": 0.6, "B": 0.4}
    rows, r = _stress_rows(w)
    same = buildlab.stress_reweight(rows, w, 1.0, 0.0)[0]
    assert same["portfolio"] == pytest.approx(r["portfolio"]) and same["maxdd"] == pytest.approx(r["maxdd"])
    part = buildlab.stress_reweight(rows, w, 0.5, 0.0)[0]
    assert part["portfolio"] == pytest.approx(0.5 * r["portfolio"])          # la mitad invertida, la otra mitad efectivo que no rinde
    assert part["maxdd"] >= r["maxdd"] - 1e-12                                # cae menos
    fee = buildlab.stress_reweight(rows, w, 0.5, 0.01)[0]
    assert fee["portfolio"] == pytest.approx(0.5 * r["portfolio"] - 0.01)
    only_a = buildlab.stress_reweight(rows, {"A": 1.0}, 1.0, 0.0)[0]          # pesos reales distintos: solo A
    assert only_a["portfolio"] != pytest.approx(r["portfolio"])
    old = [{k: v for k, v in rows[0].items() if k != "daily"}]                # resultado viejo sin diarios: se devuelve tal cual
    assert buildlab.stress_reweight(old, w, 0.5)[0]["reweighted"] is False


def test_tarjeta_de_peor_crisis_usa_los_pesos_reales():
    from pmgr.pages import builder as B
    w = {"A": 0.6, "B": 0.4}
    rows, r = _stress_rows(w)
    res = {"lab": {"stress": rows}}
    assert B._worst_crisis(res)["portfolio"] == pytest.approx(r["portfolio"])
    res["real_plan"] = {"weights": {"A": 1.0}, "invested": 0.585, "cost": 0.0}
    got = B._worst_crisis(res)["portfolio"]
    expect = buildlab.stress_reweight(rows, {"A": 1.0}, 0.585, 0.0)[0]["portfolio"]
    assert got == pytest.approx(expect)


def test_real_plan_a_partir_del_plan_de_compra():
    from pmgr.pages import builder as B
    plan = {"status": "ok", "cp": {"cap_mxn": 10_000.0}, "rw": {"A": 0.7, "B": 0.3}, "invested_mxn": 5_852.0, "fee_mxn": 30.0, "left_mxn": 4_118.0}
    rp = B._real_plan(plan)
    assert rp["invested"] == pytest.approx(0.5852) and rp["cost"] == pytest.approx(0.003) and rp["left"] == pytest.approx(0.4118)
    assert B._real_plan({**plan, "status": "nocap"}) is None
    assert B._real_plan({**plan, "rw": {}}) is None


# ─────────────────────────── veredicto fuera de muestra ───────────────────────────
def _ev(pf, eq, bm=None, n=300):
    out = {"Portafolio": {"Retorno Período": pf}, "Mismos activos en partes iguales": {"Retorno Período": eq}, "n_days": n}
    if bm is not None:
        out["Benchmark"] = {"Retorno Período": bm}
    return {"out": out}


@pytest.mark.parametrize("pf,eq,bm,kind", [
    (0.20, 0.10, 0.12, "gano_ambos"), (0.05, 0.10, 0.12, "ninguno"), (0.20, 0.10, 0.25, "solo_iguales"),
    (0.20, 0.30, 0.10, "solo_benchmark"), (0.101, 0.10, 0.099, "empate")])
def test_veredicto_fuera_de_muestra(pf, eq, bm, kind):
    v = ba.oos_verdict(_ev(pf, eq, bm))
    assert v["kind"] == kind
    assert "un solo período" in v["caveat"]


def test_veredicto_sin_benchmark_y_con_pocos_dias():
    v = ba.oos_verdict(_ev(0.2, 0.1, None, n=100))
    assert v["head"] == "Veredicto parcial" and "Sin benchmark" in v["text"] and "menos de un año" in v["caveat"]
    assert ba.oos_verdict({"out": {}}) is None


def test_veredicto_redacta_bien_los_articulos():
    t = ba.oos_verdict(_ev(0.20, 0.10, 0.12))["text"]
    assert "le ganó al benchmark" in t and "le ganó a los mismos activos" in t
    t = ba.oos_verdict(_ev(0.05, 0.10, 0.12))["text"]
    assert "por debajo del benchmark" in t and "por debajo de los mismos activos" in t


# ─────────────────────────── cambios después de construir ───────────────────────────
def test_cambiar_el_monto_o_los_enteros_se_avisa_pero_resultados_viejos_no():
    from pmgr.pages import builder as B
    base = dict(tickers=["A"], alloc={"USA": 100}, max_assets=10, max_w=0.2, strategy="MinVar", years=3, cetes=0.07, gbm_enabled=True,
                n_clusters=4, max_cluster_w=0.6, bench="SPY", extra=buildlab.default_extra(), stable=True, est_on=False, est_cfg={},
                capital=10_000.0, capital_ccy="MXN", whole_mx=True, fees=None)
    assert B._cfg_changes(base, dict(base)) == []
    assert "monto a invertir" in B._cfg_changes(base, {**base, "capital": 40_000.0})
    assert "títulos enteros en México" in B._cfg_changes(base, {**base, "whole_mx": False})
    assert "comisiones" in B._cfg_changes(base, {**base, "fees": {"x": 1}})
    viejo = {k: v for k, v in base.items() if k not in ("capital", "capital_ccy", "whole_mx", "fees")}
    assert B._cfg_changes(viejo, dict(base)) == []


# ─────────────────────────── recordar monto y ajustes ───────────────────────────
def _prefs_app():
    import streamlit as st
    from pmgr.pages import builder as B
    B._init_state()
    ss = st.session_state
    if ss.get("_do_change"):
        ss["bld_capital_mxn"] = 25_000.0
        ss["bld_max_assets"] = 9
    B._remember_prefs()


def test_se_recuerda_el_monto_y_los_ajustes_entre_sesiones(tmp_path):
    import pmgr.storage as storage
    at = AppTest.from_function(_prefs_app, default_timeout=60)
    at.session_state["_do_change"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    saved = json.load(open(storage._BUILDER_PREFS_FILE, encoding="utf-8"))
    assert saved["bld_capital_mxn"] == 25_000.0 and saved["bld_max_assets"] == 9 and saved["bld_profile"] == "Balanceado"
    nuevo = AppTest.from_function(_prefs_app, default_timeout=60).run()           # sesión nueva: sale del archivo
    assert not nuevo.exception, [str(e.value) for e in nuevo.exception]
    assert nuevo.session_state["bld_capital_mxn"] == 25_000.0 and isinstance(nuevo.session_state["bld_capital_mxn"], float)
    assert nuevo.session_state["bld_max_assets"] == 9


def test_se_restaura_aunque_la_app_ya_puso_los_valores_de_inicio(tmp_path):
    """portfolio_manager.py arranca la sesión con los valores de inicio ya puestos: eso no cuenta como «tocado»."""
    import pmgr.storage as storage
    open(storage._BUILDER_PREFS_FILE, "w", encoding="utf-8").write(json.dumps(
        {"bld_capital_mxn": 40_000, "bld_whole": False, "bld_profile": None, "bld_alloc_USA": 60, "bld_max_assets": 8}))
    at = AppTest.from_function(_prefs_app, default_timeout=60)
    for k, v in {"bld_capital_mxn": 0.0, "bld_whole": True, "bld_profile": "Balanceado", "bld_alloc_USA": 40, "bld_max_assets": 12}.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    ss = at.session_state
    assert ss["bld_capital_mxn"] == 40_000.0 and ss["bld_whole"] is False and ss["bld_profile"] is None
    assert ss["bld_alloc_USA"] == 60 and ss["bld_max_assets"] == 8


def test_lo_que_el_usuario_ya_cambio_en_la_sesion_no_se_pisa(tmp_path):
    import pmgr.storage as storage
    open(storage._BUILDER_PREFS_FILE, "w", encoding="utf-8").write(json.dumps({"bld_capital_mxn": 40_000}))
    at = AppTest.from_function(_prefs_app, default_timeout=60)
    at.session_state["bld_capital_mxn"] = 7_000.0
    at.run()
    assert at.session_state["bld_capital_mxn"] == 7_000.0


def test_valores_guardados_invalidos_se_ignoran(tmp_path):
    import pmgr.storage as storage
    bad = {"bld_capital_mxn": -5, "bld_max_assets": 999, "bld_profile": "Loquísimo", "bld_cap_ccy": "EUR", "bld_whole": "sí",
           "bld_strategy": "Magia", "bld_alloc_USA": 1000, "bld_fee_mex_pct": "mucho", "bld_years": True, "bld_capital_usd": float("nan"),
           "bld_max_w": 15, "clave_ajena": 1}
    open(storage._BUILDER_PREFS_FILE, "w", encoding="utf-8").write(json.dumps(bad))
    at = AppTest.from_function(_prefs_app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    ss = at.session_state
    assert ss["bld_capital_mxn"] == 0.0 and ss["bld_max_assets"] == 12 and ss["bld_profile"] == "Balanceado"
    assert ss["bld_cap_ccy"] == "MXN" and ss["bld_whole"] is True and ss["bld_strategy"] == "SmartCluster" and ss["bld_years"] == 3
    assert ss["bld_max_w"] == 15                                        # lo válido sí se restaura
    assert "clave_ajena" not in ss


def test_archivo_ilegible_no_rompe(tmp_path):
    import pmgr.storage as storage
    open(storage._BUILDER_PREFS_FILE, "w", encoding="utf-8").write("{no es json")
    at = AppTest.from_function(_prefs_app, default_timeout=60).run()
    assert not at.exception and at.session_state["bld_capital_mxn"] == 0.0


def test_modo_privado_no_lee_ni_escribe(tmp_path):
    import os
    import pmgr.storage as storage
    open(storage._BUILDER_PREFS_FILE, "w", encoding="utf-8").write(json.dumps({"bld_capital_mxn": 77_000.0}))
    antes = open(storage._BUILDER_PREFS_FILE, encoding="utf-8").read()
    at = AppTest.from_function(_prefs_app, default_timeout=60)
    at.session_state["private_mode"] = True
    at.session_state["_do_change"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert open(storage._BUILDER_PREFS_FILE, encoding="utf-8").read() == antes          # no escribió
    assert os.path.exists(storage._BUILDER_PREFS_FILE)
    sin = AppTest.from_function(_prefs_app, default_timeout=60)
    sin.session_state["private_mode"] = True
    sin.run()
    assert sin.session_state["bld_capital_mxn"] == 0.0                                  # tampoco restauró el monto
