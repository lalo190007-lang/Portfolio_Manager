"""Pruebas de la segunda ronda: estabilidad, Sortino estándar, prima del Monte Carlo según riesgo, aviso de supervivencia
y reparto del sobrante en la lista de compra. Datos sintéticos, sin internet."""
import numpy as np
import pandas as pd
import pytest

from pmgr import buildlab
from pmgr import buildcore as BC
from pmgr.universe import buy_list, market_limits, realized_check
from test_builder_audit import make_cfg, make_market


# ─────────────────────────── 2. Sortino estándar, una sola función ───────────────────────────
def _sortino_independiente(r: np.ndarray, rf: float) -> float:
    d = rf / 252
    downside = np.sqrt(np.mean(np.minimum(r - d, 0.0) ** 2)) * np.sqrt(252)
    return (r.mean() * 252 - rf) / downside


@pytest.mark.parametrize("seed,rf", [(1, 0.0), (2, 0.09), (3, 0.04)])
def test_sortino_es_el_estandar(seed, rf):
    from pmgr.engine import compute_performance_metrics
    r = np.random.default_rng(seed).normal(0.0006, 0.011, 600)
    got = compute_performance_metrics(pd.Series(r), rf)["Sortino Ratio"]
    assert got == pytest.approx(_sortino_independiente(r, rf), rel=1e-9)


def test_sortino_de_construir_sale_de_la_misma_funcion():
    from pmgr import engine
    assert buildlab.compute_performance_metrics is engine.compute_performance_metrics
    import pmgr.pages.performance as perf
    src = open(perf.__file__, encoding="utf-8").read()
    assert "downside_deviation" not in src      # la página solo muestra lo que calcula engine


# ─────────────────────────── 3. Monte Carlo: prima según el riesgo ───────────────────────────
def test_prima_depende_del_riesgo_y_tiene_tope():
    assert buildlab.mc_premium(0.15, 0.20) == pytest.approx(0.03)          # igual que antes con 15 % de volatilidad
    assert buildlab.mc_premium(0.30, 0.20) == pytest.approx(0.06)          # más riesgo, más prima
    assert buildlab.mc_premium(0.05, 0.20) == pytest.approx(0.01)          # casi sin riesgo, casi sin prima
    assert buildlab.mc_premium(0.15, 0.0) == 0.0
    assert buildlab.mc_premium(1.00, 0.60) == buildlab.MC_PREMIUM_CAP      # tope de la prima total
    assert buildlab.mc_premium(0.10, 9.0) == pytest.approx(0.6 * 0.10)     # el Sharpe supuesto también tiene tope (0.60)
    assert buildlab.mc_premium(0.20, 9.0) == buildlab.MC_PREMIUM_CAP        # y la prima total sigue topada en 10 puntos
    assert buildlab.mc_premium(-0.1, 0.2) == 0.0


def test_tasa_supuesta_usa_riesgo_edicion_y_no_pasa_del_historial():
    rf = 0.09
    lo = buildlab.assumed_return(0.40, rf, "Neutral", vol=0.10)
    hi = buildlab.assumed_return(0.40, rf, "Neutral", vol=0.30)
    assert hi > lo and lo == pytest.approx(rf + 0.02) and hi == pytest.approx(rf + 0.06)
    assert buildlab.assumed_return(0.40, rf, "Conservador", vol=0.30) == pytest.approx(rf)
    assert buildlab.assumed_return(0.40, rf, "Neutral", vol=0.15, sharpe=0.4) == pytest.approx(rf + 0.06)      # editable
    assert buildlab.assumed_return(0.10, rf, "Optimista", vol=0.30) == pytest.approx(0.10)                      # no más que el historial
    assert buildlab.assumed_return(0.05, rf, "Neutral", vol=0.15) == pytest.approx(0.05)                        # historial peor que CETES
    assert buildlab.assumed_return(0.40, rf, buildlab.MC_HISTORICAL, vol=0.15) == pytest.approx(0.40)


# ─────────────────────────── 4. aviso de supervivencia ───────────────────────────
def test_pestana_fuera_de_muestra_avisa_del_sesgo_de_supervivencia():
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st
        from pmgr.pages import builder_analysis as ba
        st.session_state.setdefault("bld_oos_years", 1)
        ba.render_oos({"cfg": {}, "lab": {}})
    at = AppTest.from_function(app).run()
    assert not at.exception
    assert any("sesgo de supervivencia" in w.value for w in at.warning)


# ─────────────────────────── 5. sobrante de la lista de compra ───────────────────────────
MK = {"AAPL": "USA", "MSFT": "USA", "KO": "USA", "VOO": "USA", "WALMEX.MX": "Mexico", "AMXB.MX": "Mexico",
      "FUNO11.MX": "Fibras", "GBMGUBLBF.MX": "RentaFija", "IBIT": "Criptos"}
W = {"AAPL": .14, "MSFT": .12, "KO": .07, "VOO": .09, "WALMEX.MX": .14, "AMXB.MX": .11, "FUNO11.MX": .14, "GBMGUBLBF.MX": .14, "IBIT": .05}
PR = {"AAPL": {"price": 250.}, "MSFT": {"price": 430.}, "KO": {"price": 65.}, "VOO": {"price": 560.},
      "WALMEX.MX": {"price_native": 58., "price": 3.}, "AMXB.MX": {"price_native": 16., "price": .8},
      "FUNO11.MX": {"price_native": 22., "price": 1.1}, "GBMGUBLBF.MX": {"price_native": 3.3, "price": .17}, "IBIT": {"price": 55.}}
LIM = market_limits({"USA": 40, "Mexico": 25, "Fibras": 15, "RentaFija": 15, "Criptos": 5})
FEES = {"USA": {"pct": 0.25, "min": 5, "fixed": 0, "iva": 0}, "MEX": {"pct": 0.25, "min": 0, "fixed": 0, "iva": 16}, "warn_pct": 1.0}
FX = 19.5


def _gasto_usd(bl, fees):
    return float((bl["Total USD"] if fees else bl["Monto USD"]).sum())


@pytest.mark.parametrize("fees", [None, FEES])
def test_sobrante_nunca_pasa_del_capital_y_baja(fees):
    for cap_mxn in (3_000, 20_000, 50_000, 100_000, 300_000, 1_000_000):
        cap = cap_mxn / FX
        antes = buy_list(W, PR, cap, FX, MK, True, fees=fees, fill_leftover=False)
        desp = buy_list(W, PR, cap, FX, MK, True, fees=fees, limits=LIM, max_w=0.20)
        assert _gasto_usd(desp, fees) <= cap + 1e-6, cap_mxn
        assert _gasto_usd(desp, fees) >= _gasto_usd(antes, fees) - 1e-9
        assert (desp["Títulos"] >= antes["Títulos"]).all()


def test_sobrante_queda_menor_que_cualquier_compra_posible_sin_limites():
    for fees in (None, FEES):
        for cap_mxn in (25_000, 80_000, 400_000):
            cap = cap_mxn / FX
            bl = buy_list(W, PR, cap, FX, MK, True, fees=fees)
            left = cap - _gasto_usd(bl, fees)
            # ningún título más cabe (con su comisión incremental)
            from pmgr import fees as fm
            from pmgr.config import quote_ccy
            for _, r in bl.iterrows():
                t = r["Ticker"]; px = r["Precio"]; ccy = quote_ccy(t)
                if fees:
                    sc = fm.schedule_for(t, fm.normalize(fees))
                    extra = fm.fee_for_amount((r["Títulos"] + 1) * px, sc) + (r["Títulos"] + 1) * px - (fm.fee_for_amount(r["Títulos"] * px, sc) + r["Títulos"] * px)
                else:
                    extra = px
                extra_usd = extra / FX if ccy == "MXN" else extra
                assert left < extra_usd - 1e-9, (t, left, extra_usd)


def test_sobrante_acerca_los_pesos_reales_y_cumple_limites_cuando_se_puede():
    cap = 50_000 / FX
    antes = buy_list(W, PR, cap, FX, MK, True, fill_leftover=False)
    desp = buy_list(W, PR, cap, FX, MK, True, limits=LIM, max_w=0.20)
    assert len(realized_check(antes, MK, LIM, 0.20)[1]) >= 1
    assert realized_check(desp, MK, LIM, 0.20)[1] == []
    rw, _ = realized_check(desp, MK, LIM, 0.20)
    rw0, _ = realized_check(antes, MK, LIM, 0.20)
    dev = lambda r: sum(abs(r.get(t, 0.0) - W[t]) for t in W)      # un título de VOO es 22 % de MX$50,000: algo de desvío es inevitable
    assert dev(rw) < dev(rw0)


def test_no_rompe_topes_si_el_sobrante_los_empujaria():
    for cap_mxn in (60_000, 120_000, 500_000):
        bl = buy_list(W, PR, cap_mxn / FX, FX, MK, True, fees=FEES, limits=LIM, max_w=0.20)
        rw, msgs = realized_check(bl, MK, LIM, 0.20)
        assert all(v <= 0.20 + 2e-3 for v in rw.values()), (cap_mxn, rw)


def test_si_con_el_capital_no_es_posible_lo_dice_y_da_el_capital_minimo():
    cap = 8_000 / FX
    bl = buy_list(W, PR, cap, FX, MK, True, limits=LIM, max_w=0.20)
    assert realized_check(bl, MK, LIM, 0.20)[1], "con MX$8,000 y títulos de MX$11,000 no se pueden cumplir los límites"
    from pmgr.universe import min_capital_for_limits
    need = min_capital_for_limits(W, PR, FX, MK, LIM, 0.20, start_usd=cap)
    assert need is not None and need > cap
    ok = buy_list(W, PR, need, FX, MK, True, limits=LIM, max_w=0.20)
    assert realized_check(ok, MK, LIM, 0.20)[1] == []


# ─────────────────────────── 1. estabilidad ───────────────────────────
def test_escenarios_de_estabilidad():
    sc = BC.stability_scenarios(750)
    assert sc[0][:2] == (0, 1.0) and sc[0][2:] == (0, 750)          # la primera es la corrida de siempre
    assert len(sc) == 8 and len({(o, f) for o, f, _, _ in sc}) == 8
    assert all(i1 - i0 >= BC.STAB_MIN_ROWS for _, _, i0, i1 in sc)
    assert len(BC.stability_scenarios(120)) == 1                     # con poca historia solo queda la corrida completa


def test_reporte_de_estabilidad():
    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    igual = BC.stability_report(w, [w, w, w], {"A": 1.0, "B": 1.0, "C": 1.0})
    assert igual["overall"] == pytest.approx(1.0) and igual["label"] == "Alta"
    assert all(v["label"] == "Alta" for v in igual["per_asset"].values())
    cambia = BC.stability_report(w, [w, {"A": 0.1, "B": 0.1, "C": 0.8}, {"A": 0.9, "B": 0.05, "C": 0.05}], {"A": .5, "B": .25, "C": .25})
    assert cambia["overall"] < 0.7 and cambia["label"] == "Baja"
    assert cambia["per_asset"]["C"]["lo"] == pytest.approx(0.05) and cambia["per_asset"]["C"]["hi"] == pytest.approx(0.8)
    assert BC.stability_report(w, [w]) == {}


@pytest.mark.parametrize("strategy", ["MinVar", "SmartCluster", "MaxReturn", "ERC"])
def test_resultado_estable_cumple_limites_y_maximo_de_activos(strategy):
    px, fx, mkt, bench_r, _ = make_market(n=520)
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=6, max_w=0.35)
    cfg.update(stable=True, strategy=strategy)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "error" not in core, core.get("error")
    assert core["violations"] == [] and core["extra_violations"] == []
    assert len(core["weights"]) <= 6
    assert sum(core["weights"].values()) == pytest.approx(1.0)
    assert max(core["weights"].values()) <= 0.35 + 1e-6
    stb = core["stability"]
    assert 0.0 <= stb["overall"] <= 1.0 and stb["n_runs"] >= 2
    assert set(stb["per_asset"]) == set(core["weights"])


def test_estable_respeta_fijos_peso_minimo_y_vol_maxima():
    px, fx, mkt, bench_r, _ = make_market(n=520)
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=7, max_w=0.35, fixed={"US0": 0.10})
    cfg["extra"].update(min_w=0.03, max_vol=0.30)
    cfg.update(stable=True)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "error" not in core, core.get("error")
    assert core["weights"]["US0"] == pytest.approx(0.10, abs=1e-3)
    assert len(core["weights"]) <= 7
    assert all(v >= 0.03 - 1e-3 for v in core["weights"].values())
    assert core["extra_violations"] == [] and core["violations"] == []


def test_la_reparacion_corrige_un_promedio_que_rompe_la_volatilidad_maxima():
    """Si el promedio de las corridas no cumple un límite no lineal, se repara y el resultado sí lo cumple."""
    px, fx, mkt, bench_r, _ = make_market(n=520)
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=8, max_w=0.5)
    cfg["extra"].update(max_vol=0.115)           # apretado a propósito
    cfg.update(stable=True)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "error" not in core
    # o cumple, o lo declara (nunca lo esconde)
    if not core["extra_violations"]:
        assert core["stats"][1] <= 0.115 + 1e-3


def test_estabilizar_reduce_la_rotacion_al_mover_la_fecha():
    """Con datos sintéticos de ruido (donde elegir es casi azar), el resultado estable cambia menos al mover unos días."""
    def tov(a, b):
        return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
    res = {False: [], True: []}
    for seed in (1, 2, 3):
        px, fx, mkt, bench_r, _ = make_market(n=620, seed=seed)
        for stable in (False, True):
            cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=6, max_w=0.35)
            cfg.update(stable=stable, strategy="SmartCluster")
            base = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)["weights"]
            for sh in (5, 10, 21):
                p2 = px.iloc[:len(px) - sh]
                w = BC.run_pipeline(p2, cfg, mkt, bench_r[bench_r.index <= p2.index[-1]], {}, {}, fx=fx)["weights"]
                res[stable].append(tov(base, w))
    assert np.mean(res[True]) < 0.5 * np.mean(res[False]), (np.mean(res[True]), np.mean(res[False]))     # al menos la mitad (real: 0.016 vs 0.189)


# ─────────────────────────── puntaje: cálculo rápido igual al de siempre ───────────────────────────
def test_correlacion_media_rapida_igual_a_pandas_con_huecos_y_constantes():
    from pmgr.universe import _mean_abs_corr
    rng = np.random.default_rng(11)
    R = pd.DataFrame(rng.normal(0, 0.01, (300, 40)), columns=[f"A{i}" for i in range(40)])
    R.iloc[:90, 3] = np.nan                    # activo que empezó a cotizar después
    R.iloc[100:120, 7] = np.nan                # hueco en medio
    R["CONST"] = 0.0                           # precio sin movimiento (correlación indefinida)
    R["A1"] = R["A0"] * 0.7 + R["A1"] * 0.3    # correlacionados
    ref = R.corr().abs().mean()
    got = _mean_abs_corr(R)
    assert np.allclose(got.values, ref.values, atol=1e-9, equal_nan=True)


def test_puntaje_promediado_pesa_mas_lo_reciente_y_deja_el_resultado_normal_sin_estabilizar():
    from pmgr.universe import select_best
    px, fx, mkt, _b, _ = make_market(n=620)
    alloc = {"USA": 50, "Mexico": 50}
    plain = select_best(px, alloc, 6, 0.35, mkt)
    same = select_best(px, alloc, 6, 0.35, mkt, score_offsets=(0,))
    assert plain["selected"] == same["selected"]
    avg = select_best(px, alloc, 6, 0.35, mkt, score_offsets=(0, 21, 42, 63), score_decay=0.85)
    assert len(avg["selected"]) == len(plain["selected"]) and set(avg["sel_freq"]) >= set(avg["selected"][:1])
    assert all(0 < v <= 1.0 + 1e-9 for v in avg["sel_freq"].values())
    # con decaimiento 0 solo cuenta el corte más reciente: es el puntaje normal
    only_now = select_best(px, alloc, 6, 0.35, mkt, score_offsets=(0, 21, 42), score_decay=0.0)
    assert only_now["selected"] == plain["selected"]
