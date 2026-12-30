"""Pruebas del rediseño de Construir (fase 1): contador y «Restablecer» de los ajustes avanzados, perfil «Personalizado»,
Monte Carlo con el monto del Paso 1, crisis calculadas al construir, la fila «elegida» de Estrategias igual al resultado principal,
`rerun_core` / `oos_setup(strategy=)` y la página completa sin errores. Datos sintéticos, sin internet."""
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from pmgr import buildcore as BC
from pmgr.optimizer import STRATEGIES
from test_estimates import _res_for_ui, _setup


# ─────────────────────────── Contador y Restablecer ───────────────────────────
def _state_app():
    import streamlit as st
    from pmgr.pages import builder as B
    B._init_state()
    st.session_state["_changes"] = B._adv_changes()
    st.session_state["_profile"] = st.session_state.get("bld_profile")
    st.session_state["_alloc"] = B._alloc()


def _run(**state):
    at = AppTest.from_function(_state_app, default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def test_valores_de_inicio_no_cuentan_como_cambios():
    at = _run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_changes"] == []
    assert at.session_state["_profile"] == "Balanceado"
    assert at.session_state["_alloc"] == {"USA": 40, "Mexico": 25, "FIBRAs": 15, "RentaFija": 15, "Cripto": 5} or \
        sum(at.session_state["_alloc"].values()) == 100


def test_cada_ajuste_avanzado_se_cuenta_una_vez():
    at = _run(bld_max_assets=8, bld_max_w=10, bld_years=5, bld_bench="QQQ")
    names = {n for _, n in at.session_state["_changes"]}
    assert {"máximo de activos", "peso máximo por activo", "historial", "benchmark"} <= names
    assert len(at.session_state["_changes"]) == 4


def test_editar_un_mercado_deja_el_perfil_personalizado_y_cuenta():
    at = _run(bld_profile=None)
    assert ("Mercados", "% por mercado") in at.session_state["_changes"]
    assert at.session_state["_profile"] is None


def test_perfil_personalizado_de_sesiones_viejas_no_rompe():
    at = _run(bld_profile="Personalizado")
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_profile"] is None
    assert ("Mercados", "% por mercado") in at.session_state["_changes"]


def test_restablecer_devuelve_todo_al_inicio():
    def app():
        import streamlit as st
        from pmgr.pages import builder as B
        B._init_state()
        ss = st.session_state
        ss["bld_max_assets"] = 5
        ss["bld_f_sector"] = ["Technology"]
        ss["bld_excl"] = ["AAPL"]
        ss["bld_est_on"] = True
        ss["bld_profile"] = None
        ss["bld_alloc_USA"] = 90
        before = [n for _, n in B._adv_changes()]
        B._reset_adv()
        ss["_before"], ss["_after"] = before, B._adv_changes()
        ss["_profile"], ss["_alloc"] = ss["bld_profile"], B._alloc()
    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    b = set(at.session_state["_before"])
    assert {"máximo de activos", "filtro de sector", "activos excluidos", "usar estimaciones para elegir", "% por mercado"} <= b
    assert at.session_state["_after"] == []
    assert at.session_state["_profile"] == "Balanceado" and sum(at.session_state["_alloc"].values()) == 100


# ─────────────────────────── rerun_core / oos_setup(strategy=) ───────────────────────────
def test_rerun_core_con_la_estrategia_del_resultado_da_los_mismos_pesos():
    for strat, stable in (("MinVar", False), ("SmartCluster", True)):
        px, fx, mkt, bench_r, cfg = _setup(strategy=strat, stable=stable)
        core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
        res = {**core, "cfg": cfg, "mkt": mkt, "px": px, "fx": fx, "bench_r": bench_r, "sector_of": {}, "dy_of": {}}
        again = BC.rerun_core(res, strat)
        assert again["weights"] == core["weights"], strat
        assert set(again["chosen"]) == set(core["chosen"])


def test_rerun_core_con_otra_estrategia_cumple_los_limites():
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar", stable=True)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    res = {**core, "cfg": cfg, "mkt": mkt, "px": px, "fx": fx, "bench_r": bench_r, "sector_of": {}, "dy_of": {}}
    for strat in STRATEGIES:
        alt = BC.rerun_core(res, strat)
        assert "error" not in alt, strat
        assert sum(alt["weights"].values()) == pytest.approx(1.0, abs=1e-6)
        assert max(alt["weights"].values()) <= cfg["max_w"] + 1e-6
        assert len(alt["weights"]) <= cfg["max_assets"]


def test_oos_setup_con_estrategia_coincide_con_el_resultado_principal():
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar", stable=True)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    res = {**core, "cfg": cfg, "mkt": mkt, "px": px, "fx": fx, "bench_r": bench_r, "sector_of": {}, "dy_of": {}}
    a = BC.oos_setup(res, 1.0)
    b = BC.oos_setup(res, 1.0, strategy="MinVar")
    assert "error" not in a and "error" not in b
    assert a["core"]["weights"] == b["core"]["weights"]            # el parámetro nuevo no cambia lo de siempre
    other = BC.oos_setup(res, 1.0, strategy="MaxReturn")
    assert "error" not in other and other["core"]["weights"] != a["core"]["weights"]      # la estrategia sí se aplica


# ─────────────────────────── Análisis: Monte Carlo, crisis, Estrategias ───────────────────────────
def _res_ana(strategy="MinVar", stable=True):
    px, fx, mkt, bench_r, cfg = _setup(strategy=strategy, stable=stable)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    return {**core, "cfg": cfg, "mkt": mkt, "px": px, "fx": fx, "bench_r": bench_r, "sector_of": {}, "dy_of": {}, "lab": {}}


def _ana_app():
    import streamlit as st
    from pmgr.pages import builder_analysis as A
    from pmgr.pages import builder_estimates as be
    be.init_state()
    ss = st.session_state
    ss.setdefault("bld_mc_sc", "Neutral")
    ss.setdefault("bld_mc_monthly", 0.0)
    ss.setdefault("bld_mc_goal", 0.0)
    for k, v in A.buildlab.MC_SHARPE.items():
        ss.setdefault(f"bld_mc_lam_{k}", v)
    which = ss["_which"]
    if which == "mc":
        A.render_montecarlo(ss["_res"], ss.get("_cap", 0.0))
    elif which == "stress":
        A.render_stress(ss["_res"])
    elif which == "cmp":
        A.render_compare(ss["_res"])


def _ana(which, res, **extra):
    at = AppTest.from_function(_ana_app, default_timeout=300)
    at.session_state["_which"], at.session_state["_res"] = which, res
    for k, v in extra.items():
        at.session_state[k] = v
    return at.run()


def test_monte_carlo_usa_el_monto_del_paso_1():
    res = _res_ana()
    at = _ana("mc", res, _cap=50000.0)
    assert not at.exception, [str(e.value) for e in at.exception]
    vals = {m.label: m.value for m in at.metric}
    assert vals.get("Capital inicial") == "MX$50,000"
    assert not any(n.label.startswith("Capital inicial") for n in at.number_input)       # ya no hay un segundo «Capital inicial»
    at0 = _ana("mc", _res_ana(), _cap=0.0)
    assert not at0.exception
    assert "Capital inicial" not in {m.label for m in at0.metric}
    assert any("Paso 1" in c.value for c in at0.caption) or any("Paso 1" in i.value for i in at0.info)


def test_estres_muestra_lo_calculado_al_construir_y_avisa_si_falla():
    res = _res_ana()
    detail = __import__("pandas").DataFrame({"Activo": ["US0"], "Peso": [1.0], "Rendimiento": [-0.2], "Método": ["real"]})
    res["lab"]["stress"] = [
        {"name": "Crisis A", "start": "2020-02-19", "end": "2020-03-23", "ok": True, "bench": -0.34, "portfolio": -0.25, "maxdd": -0.30,
         "n_proxy": 0, "detail": detail},
        {"name": "Crisis B", "start": "2008-01-01", "end": "2009-03-09", "ok": False, "reason": "sin datos"}]
    at = _ana("stress", res)
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.button                                         # ya no hay botón: las crisis se calcularon al construir
    assert any("dólares" in c.value for c in at.caption)
    assert any("Crisis A" in str(d.value) for d in at.dataframe)
    res2 = _res_ana()
    res2["lab"]["stress"] = []
    res2["lab"]["stress_err"] = "Yahoo no respondió"
    at2 = _ana("stress", res2)
    assert not at2.exception
    assert any("No se pudieron calcular las crisis" in w.value for w in at2.warning)


def test_estrategias_la_fila_elegida_es_el_portafolio_principal():
    res = _res_ana(strategy="MinVar", stable=True)
    at = _ana("cmp", res)
    at.button(key="bld_cmp_go").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    cmp_ = res["lab"]["cmp"] if "cmp" in res.get("lab", {}) else at.session_state["_res"]["lab"]["cmp"]
    row = next(r for r in cmp_["rows"] if r.get("s") == "MinVar")
    assert row["n"] == len(res["weights"])                         # mismo número de activos que el resultado principal
    assert cmp_["weights"]["MinVar"] == res["weights"]            # mismos pesos (Estabilizar incluido), no una versión «cruda»
    assert max(res["weights"].values()) == pytest.approx(row["top"])
    tabla = " ".join(str(d.value) for d in at.dataframe)
    assert "← elegida" in tabla


# ─────────────────────────── La página completa ───────────────────────────
def test_la_pagina_de_construir_carga_sin_errores_y_el_monto_va_primero():
    def app():
        import streamlit as st
        from pmgr.pages import builder as B
        st.session_state.setdefault("transactions", [])
        B.tab_builder()
    at = AppTest.from_function(app, default_timeout=120).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    labels = [n.label for n in at.number_input]
    assert labels[0].startswith("Monto a invertir")              # el monto es lo primero que se ve
    assert at.radio(key="bld_profile").value is None or at.radio(key="bld_profile").value in ("Conservador", "Balanceado", "Agresivo")
    md = " ".join(m.value for m in at.markdown)
    assert "Cambios respecto a Bueno.py" not in md and "streamlit run" not in md            # sin textos de programador
    assert any(b.label.endswith("Construir portafolio") for b in at.button)


def test_llaves_nuevas_estan_en_las_que_se_conservan_y_las_muertas_ya_no():
    import os
    import re
    from conftest import ROOT
    src = open(os.path.join(ROOT, "portfolio_manager.py"), encoding="utf-8").read()
    keep = src[src.index("_KEEP_WIDGETS"):]
    for k in ("bld_capital_mxn", "bld_capital_usd", "bld_cap_ccy", "bld_profile", "bld_whole", "bld_years", "bld_max_assets"):
        assert re.search(rf'"{k}"', keep), k
    for k in ("bld_stable", "bld_gbm", "bld_nclusters", "bld_maxcluster", "bld_mc_init", "bld_cetes_auto"):
        assert not re.search(rf'"{k}"', keep), k
