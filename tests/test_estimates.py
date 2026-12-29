"""Pruebas del «Rendimiento esperado por análisis» (ronda 3): cada fuente, su combinación, los datos que faltan, el tipo de cambio,
el rango del portafolio, la descarga con caché y límite de Yahoo, el pipeline con estimaciones y la bitácora. Sin internet."""
import json
import math
import threading

import numpy as np
import pandas as pd
import pytest

from pmgr import buildcore as BC
from pmgr import buildlab, estdata, estimates as E
from test_builder_audit import make_cfg, make_market

S = E.clean_settings({})


def raw(**kw):
    base = {"ticker": "AAA", "type": "EQUITY", "ccy": "USD", "fin_ccy": "USD", "price": 100.0, "name": "AAA", "target_mean": 120.0,
            "target_high": 130.0, "target_low": 110.0, "n_analysts": 12, "dy": 0.02, "fwd_pe": None, "trailing_pe": None,
            "rev_growth": None, "sector": "Technology", "industry": None, "category": None,
            "eps_g1": 0.10, "eps_g0": None, "eps_n1": 10, "eps_q": {}, "notes": []}
    base.update(kw)
    return base


# ─────────────────────────── Analistas ───────────────────────────
def test_analistas_recorte_por_optimismo_y_dividendo():
    a = E.analyst_component(raw(), S)            # +20 % prometido → ×(1−0.30) = +14 % + dividendo 2 %
    assert a["upside"] == pytest.approx(0.20) and a["ret"] == pytest.approx(0.14 + 0.02)
    a0 = E.analyst_component(raw(), E.clean_settings({"haircut": 0.0}))
    assert a0["ret"] == pytest.approx(0.22)      # el recorte es editable


def test_analistas_tope_de_alza_y_de_baja():
    assert E.analyst_component(raw(target_mean=300.0, target_high=310.0, target_low=290.0), S)["ret"] == pytest.approx(0.60 + 0.02)
    assert E.analyst_component(raw(target_mean=30.0, target_high=35.0, target_low=25.0), S)["ret"] == pytest.approx(-0.40 + 0.02)


def test_analistas_pocos_o_dispersos_pesan_menos():
    muchos = E.analyst_component(raw(n_analysts=20), S)["rel"]
    pocos = E.analyst_component(raw(n_analysts=2, target_high=None, target_low=None), S)["rel"]
    disp = E.analyst_component(raw(n_analysts=20, target_high=200.0, target_low=60.0), S)["rel"]
    assert muchos == pytest.approx(1.0)
    assert pocos == pytest.approx(2 / 8)
    assert disp < muchos and disp >= 0.3 - 1e-9
    assert E.analyst_component(raw(n_analysts=1), S)["disp"] is None          # no se mide dispersión con menos de 3


def test_analistas_dato_absurdo_se_descarta_y_se_dice():
    a = E.analyst_component(raw(target_mean=900.0), S)                       # 9× el precio: moneda o split mal puesto
    assert a["ret"] is None and "descartó" in a["discarded"]
    e = E.estimate_asset("AAA", raw(target_mean=900.0), None, 0.25, 0.09, 0.0, S)
    assert "analyst" not in e["components"] and any("Analistas:" in n for n in e["notes"])


def test_sin_precio_objetivo_no_hay_componente_de_analistas():
    assert E.analyst_component(raw(target_mean=None), S) is None
    assert E.analyst_component(raw(n_analysts=0), S) is None


# ─────────────────────────── Fundamentales ───────────────────────────
def test_fundamentales_crecimiento_con_tope_y_piso():
    assert E.fundamental_component(raw(eps_g1=7.95, dy=0.01), S)["ret"] == pytest.approx(0.01 + 0.15)      # +795 % de MU → tope 15 %
    assert E.fundamental_component(raw(eps_g1=-0.96, dy=0.0), S)["ret"] == pytest.approx(-0.10)            # −96 % → piso −10 %
    assert E.fundamental_component(raw(eps_g1=7.95), S)["g_capped"] is True
    assert E.fundamental_component(raw(eps_g1=0.05), S)["g_capped"] is False


def test_fundamentales_cae_a_crecimiento_del_ano_y_luego_a_ingresos_con_menos_peso():
    assert E.fundamental_component(raw(eps_g1=None, eps_g0=0.08), S)["g_raw"] == pytest.approx(0.08)
    f = E.fundamental_component(raw(eps_g1=None, eps_g0=None, rev_growth=0.20), S)
    assert f["g_src"].startswith("ingresos") and f["rel"] <= 0.5
    assert E.fundamental_component(raw(eps_g1=None, eps_g0=None, rev_growth=None), S) is None            # solo dividendo no es una estimación


def test_valuacion_contra_sector_con_tope_y_se_ignora_en_fibras():
    med = {"US|Technology": {"median": 20.0, "n": 50}}
    E.sector_median_pe.__globals__["load_sector_valuation"].cache_clear()
    import pmgr.estimates as m
    orig = m.load_sector_valuation
    m.load_sector_valuation = lambda: {"medians": med}
    try:
        barata = E.fundamental_component(raw(eps_g1=0.0, dy=0.0, fwd_pe=5.0), S)          # 20/5−1 = +300 % → brecha 50 % → 25 % × 50 % = 12.5 % → tope 8
        assert barata["val_adj"] == pytest.approx(0.08)
        cara = E.fundamental_component(raw(eps_g1=0.0, dy=0.0, fwd_pe=60.0), S)           # 20/60−1 = −67 % → −50 % → ×25 % = −12.5 % → tope −8
        assert cara["val_adj"] == pytest.approx(-0.08)
        justa = E.fundamental_component(raw(eps_g1=0.0, dy=0.0, fwd_pe=20.0), S)
        assert justa["val_adj"] == pytest.approx(0.0)
        reit = E.fundamental_component(raw(eps_g1=0.05, dy=0.03, fwd_pe=5.0, sector="Real Estate"), S)
        assert reit["gaps"] == {} and reit["ret"] == pytest.approx(0.08)                  # el P/E no se usa en bienes raíces
        raro = E.fundamental_component(raw(eps_g1=0.05, dy=0.0, fwd_pe=2.0), S)           # P/E 2 (MU 3.4): fuera de 3–80, no se usa
        assert raro["gaps"] == {}
    finally:
        m.load_sector_valuation = orig


def test_mediana_del_sector_exige_muestra_y_cae_a_la_region():
    med = {"US|Energy": {"median": 11.0, "n": 3}, "US|*": {"median": 15.0, "n": 900}, "MX|*": {"median": 12.0, "n": 40}}
    assert E.sector_median_pe("XOM", "Energy", med)["key"] == "US|*"                     # 3 empresas no son un sector
    assert E.sector_median_pe("WALMEX.MX", "Consumer", med)["median"] == 12.0
    assert E.sector_median_pe("XOM", "Energy", {}) is None


def test_foto_de_valuacion_por_sector_descarta_pe_raros_y_no_acciones():
    rows = [{"ticker": f"T{i}", "sector": "Tech", "fwd_pe": 10.0 + i, "type": "EQUITY"} for i in range(8)]
    rows += [{"ticker": "BAD", "sector": "Tech", "fwd_pe": 1.0, "type": "EQUITY"}, {"ticker": "ETF", "sector": "Tech", "fwd_pe": 20.0, "type": "ETF"},
             {"ticker": "NEG", "sector": "Tech", "fwd_pe": -5.0, "type": "EQUITY"}, {"ticker": "A.MX", "sector": "Tech", "fwd_pe": 9.0, "type": "EQUITY"}]
    g = E.compute_sector_valuation(rows)
    assert g["US|Tech"]["n"] == 8 and g["US|Tech"]["median"] == pytest.approx(13.5) and g["MX|*"]["n"] == 1


def _px_series(n_days=900, last=100.0, slope=0.0):
    idx = pd.bdate_range(end="2026-12-28", periods=n_days)
    return pd.Series(last * np.exp(slope * (np.arange(n_days) - n_days + 1)), index=idx)


def test_pe_propio_exige_historia_reciente_y_8_trimestres():
    px = _px_series()
    q = {str(d.date()): 1.0 for d in pd.date_range(end="2026-11-01", periods=12, freq="91D")}
    pe = E.own_pe_history(q, px, today="2026-12-29")
    assert pe is not None and pe["n"] >= 4 and pe["gap"] == pytest.approx(pe["median"] / pe["current"] - 1)
    assert E.own_pe_history(dict(list(q.items())[:6]), px, today="2026-12-29") is None                 # menos de 8 trimestres
    viejo = {str(d.date()): 1.0 for d in pd.date_range(end="2025-06-25", periods=12, freq="91D")}      # el caso real de MU: datos de hace 18 meses
    assert E.own_pe_history(viejo, px, today="2026-12-29") is None
    assert E.own_pe_history({}, px) is None and E.own_pe_history(q, None) is None


# ─────────────────────────── Riesgo y técnico ───────────────────────────
def test_ancla_de_riesgo_es_cetes_mas_prima_con_tope():
    r = E.risk_component(0.20, 0.09, S)
    assert r["ret"] == pytest.approx(0.09 + buildlab.mc_premium(0.20, 0.20)) and r["ret"] > 0.09
    assert E.risk_component(2.0, 0.09, S)["ret"] == pytest.approx(0.09 + buildlab.MC_PREMIUM_CAP)       # tope de la prima
    assert E.risk_component(0.30, 0.09, E.clean_settings({"sharpe": 0.0}))["ret"] == pytest.approx(0.09)


def test_ajuste_tecnico_es_chico_y_con_tope():
    sube = E.technical_adjust(_px_series(400, slope=0.01), S)
    baja = E.technical_adjust(_px_series(400, slope=-0.01), S)
    assert 0 < sube["adj"] <= S["tech_cap"] + 1e-12 and -S["tech_cap"] - 1e-12 <= baja["adj"] < 0
    assert E.technical_adjust(_px_series(100), S) is None                                               # menos de 130 días
    assert E.technical_adjust(_px_series(400, slope=0.01), E.clean_settings({"tech_cap": 0.0})) is None


# ─────────────────────────── Tipo de cambio ───────────────────────────
def test_tipo_de_cambio_paridad_sin_cambio_y_manual():
    p = E.fx_assumption(S, 0.09, 0.04)
    assert p["d"] == pytest.approx(1.09 / 1.04 - 1) and p["mode"] == "parity"
    assert E.fx_assumption(E.clean_settings({"fx_mode": "none"}), 0.09, 0.04)["d"] == 0.0
    assert E.fx_assumption(E.clean_settings({"fx_mode": "manual", "fx_manual": 6.0}), 0.09, 0.04)["d"] == pytest.approx(0.06)
    sin = E.fx_assumption(S, 0.09, None)                                    # sin T-Bill no se inventa la paridad
    assert sin["d"] == 0.0 and sin.get("missing") and "no hay T-Bill" in sin["label"]


def test_conversion_a_pesos_solo_para_activos_en_dolares():
    assert E.to_mxn_return(0.10, "USD", 0.05) == pytest.approx(1.10 * 1.05 - 1)
    assert E.to_mxn_return(0.10, "MXN", 0.05) == pytest.approx(0.10)
    a = E.estimate_asset("A", raw(ccy="USD"), None, 0.2, 0.09, 0.05, S)
    b = E.estimate_asset("A", raw(ccy="USD"), None, 0.2, 0.09, 0.0, S)
    assert a["components"]["analyst"]["ret_mxn"] == pytest.approx((1.16) * 1.05 - 1)
    assert a["mu"] > b["mu"]


# ─────────────────────────── Combinación, datos faltantes, confianza ───────────────────────────
def test_los_pesos_son_editables_y_suman_100():
    e = E.estimate_asset("A", raw(), None, 0.25, 0.09, 0.0, S)
    assert sum(e["shares"].values()) == pytest.approx(1.0) and set(e["shares"]) == {"analyst", "fund", "risk"}
    solo_riesgo = E.estimate_asset("A", raw(), None, 0.25, 0.09, 0.0, E.clean_settings({"w_analyst": 0, "w_fund": 0}))
    assert solo_riesgo["shares"]["risk"] == pytest.approx(1.0) and solo_riesgo["mu"] == pytest.approx(solo_riesgo["components"]["risk"]["ret_mxn"])
    todo_cero = E.estimate_asset("A", raw(), None, 0.25, 0.09, 0.0, E.clean_settings({"w_analyst": 0, "w_fund": 0, "w_risk": 0}))
    assert todo_cero["shares"] == {"risk": 1.0}                             # no divide entre cero: queda el ancla
    puro_analista = E.estimate_asset("A", raw(), None, 0.25, 0.09, 0.0, E.clean_settings({"w_fund": 0, "w_risk": 0}))
    assert puro_analista["mu"] == pytest.approx(puro_analista["components"]["analyst"]["ret_mxn"])


def test_etf_sin_analistas_usa_el_ancla_y_lo_dice():
    etf = raw(type="ETF", target_mean=None, n_analysts=0, eps_g1=None, sector=None)
    e = E.estimate_asset("VOO", etf, None, 0.18, 0.09, 0.05, S)
    assert set(e["components"]) == {"risk"} and e["shares"] == {"risk": 1.0}
    assert any("fondo/ETF" in m for m in e["missing"]) and any(r.startswith("Dato faltante") for r in e["reasons"])
    assert e["level"] == "Baja"                                              # solo el ancla: poca confianza, y se ve


def test_sin_datos_de_yahoo_no_se_inventa_nada():
    e = E.estimate_asset("X.MX", None, None, 0.2, 0.09, 0.0, S, why_missing="Yahoo limitó las peticiones")
    assert set(e["components"]) == {"risk"} and any("limitó" in m for m in e["missing"])
    assert e["mu"] == pytest.approx(0.09 + buildlab.mc_premium(0.2, 0.2))


def test_fondo_gbm_usa_el_retorno_fijado():
    e = E.estimate_asset("GBMGUBLBF.MX", raw(type="MUTUALFUND"), None, 0.01, 0.09, 0.0, S, fixed=0.09)
    assert e["mu"] == 0.09 and e["fixed"] and e["level"] == "Alta" and e["high"] - e["low"] < 0.05


def test_confianza_sube_con_datos_y_acuerdo():
    buena = E.estimate_asset("A", raw(n_analysts=20, eps_g1=0.12, eps_n1=15), None, 0.2, 0.12, 0.0, S)
    pocos = E.estimate_asset("A", raw(n_analysts=1, target_high=None, target_low=None, eps_g1=None, eps_g0=None, eps_n1=0, rev_growth=0.1), None, 0.2, 0.12, 0.0, S)
    solo = E.estimate_asset("A", raw(type="ETF", target_mean=None), None, 0.2, 0.12, 0.0, S)
    assert buena["conf"] > pocos["conf"] > solo["conf"] - 1e-9
    assert buena["sigma_est"] < solo["sigma_est"]


def test_rango_del_activo_es_asimetrico_y_nunca_pasa_de_menos_100():
    e = E.estimate_asset("A", raw(), None, 0.9, 0.09, 0.0, S)               # volatilidad enorme
    assert -1.0 < e["low"] < e["median"] < e["mu"] < e["high"]
    assert E.MU_FLOOR <= e["mu"] <= E.MU_CEIL
    assert e["high"] - e["mu"] > e["mu"] - e["low"]                          # el buen año se aleja más que el malo


def test_el_esperado_tiene_tope_aunque_los_datos_digan_otra_cosa():
    e = E.estimate_asset("A", raw(eps_g1=50.0, target_mean=250.0, dy=0.9), None, 0.2, 0.09, 0.5, E.clean_settings({"w_risk": 0}))
    assert e["mu"] <= E.MU_CEIL


def test_razones_en_espanol_incluyen_cada_fuente():
    e = E.estimate_asset("A", raw(), _px_series(400, slope=0.001), 0.25, 0.09, 0.05, S)
    txt = " ".join(e["reasons"])
    for k in ("Analistas:", "Fundamentales:", "Riesgo (ancla):", "Técnico:", "Moneda:"):
        assert k in txt


# ─────────────────────────── Portafolio ───────────────────────────
def test_portafolio_esperado_rango_y_dinero():
    ests = {"A": E.estimate_asset("A", raw(), None, 0.2, 0.09, 0.0, S), "B": E.estimate_asset("B", raw(type="ETF", target_mean=None), None, 0.15, 0.09, 0.0, S)}
    p = E.portfolio_estimate({"A": 0.6, "B": 0.4}, ests, 0.14, 100_000)
    assert p["mu"] == pytest.approx(0.6 * ests["A"]["mu"] + 0.4 * ests["B"]["mu"])
    assert p["low"] < p["median"] < p["mu"] < p["high"] and p["low"] > -1
    assert p["money"]["mu"] == pytest.approx(100_000 * p["mu"]) and p["money"]["low"] == pytest.approx(100_000 * p["low"])
    assert p["data_weight"] == pytest.approx(0.6)                            # solo A tiene analistas/fundamentales
    assert E.portfolio_estimate({"Z": 1.0}, ests, 0.1) == {}
    assert "money" not in E.portfolio_estimate({"A": 1.0}, ests, 0.1)


def test_cambio_de_pesos():
    c = E.weights_change({"A": 0.5, "B": 0.5}, {"B": 0.3, "C": 0.7})
    assert c["turnover"] == pytest.approx(0.7) and c["enter"] == ["C"] and c["leave"] == ["A"] and c["stay"] == ["B"]
    assert E.weights_change({"A": 1.0}, {"A": 1.0})["turnover"] == 0


# ─────────────────────────── Bitácora ───────────────────────────
def _entry(date="2026-06-01", w=None):
    w = w or {"A": 0.6, "B": 0.4}
    ests = {"A": E.estimate_asset("A", raw(), None, 0.2, 0.09, 0.0, S), "B": E.estimate_asset("B", raw(type="ETF", target_mean=None), None, 0.15, 0.09, 0.0, S)}
    port = E.portfolio_estimate(w, ests, 0.14, 100_000)
    return E.make_log_entry(date, w, ests, port, S, {"d": 0.04, "label": "x"}, {"A": 100.0, "B": 50.0}, capital=100_000, label="t"), port


def test_bitacora_es_json_y_se_reemplaza_el_mismo_dia():
    e, _ = _entry()
    assert json.loads(json.dumps(e))["assets"]["A"]["parts"]["risk"] > 0
    e2, _ = _entry()
    e3, _ = _entry(date="2026-06-02")
    log = E.upsert_log(E.upsert_log(E.upsert_log(None, e), e2), e3)
    assert len(log) == 2                                                      # mismo día y mismos activos: se reemplaza
    big = None
    for i in range(40):
        big = E.upsert_log(big, _entry(date=f"2026-01-{i % 28 + 1:02d}", w={f"T{i}": 1.0})[0])
    assert len(big) == E.LOG_MAX


def test_bitacora_compara_con_lo_que_paso():
    e, port = _entry(date="2026-06-01")
    idx = pd.bdate_range("2026-05-01", "2026-12-28")
    px = pd.DataFrame({"A": np.linspace(100, 110, len(idx)), "B": np.linspace(50, 45, len(idx))}, index=idx)
    ev = E.evaluate_log_entry(e, px, "2026-12-29")
    d0 = px["A"].asof(pd.Timestamp("2026-06-01"))
    assert ev["per_asset"]["A"] == pytest.approx(px["A"].iloc[-1] / d0 - 1)
    assert ev["days"] == 211 and not ev["done"] and ev["real_port"] == pytest.approx(0.6 * ev["per_asset"]["A"] / 1.0 + 0.4 * ev["per_asset"]["B"])
    assert ev["exp_prorated"] == pytest.approx((1 + e["portfolio"]["mu"]) ** (211 / 365) - 1) and ev["low_prorated"] < ev["exp_prorated"] < ev["high_prorated"]
    hoy = E.evaluate_log_entry(e, px, "2026-06-01")
    assert hoy["days"] == 0 and hoy["exp_prorated"] == pytest.approx(0.0)
    assert E.evaluate_log_entry(e, px, "2027-07-01")["done"]
    assert E.evaluate_log_entry(e, px[["B"]], "2026-12-29")["covered"] == pytest.approx(0.4)          # un activo sin precios no se inventa


# ─────────────────────────── Descarga (Yahoo simulado) ───────────────────────────
class FakeTk:
    calls = {"info": 0, "ee": 0, "ed": 0}
    mode = {}

    def __init__(self, t):
        self.t = t

    @property
    def info(self):
        FakeTk.calls["info"] += 1
        m = FakeTk.mode.get(self.t)
        if m == "429":
            raise Exception("Too Many Requests. Rate limited. Try after a while.")
        if m == "empty":
            return {}
        if m == "boom":
            raise ValueError("kaboom")
        etf = self.t in ("VOO",)
        return {"quoteType": "ETF" if etf else "EQUITY", "currentPrice": 100.0, "currency": "USD", "targetMeanPrice": None if etf else 120.0,
                "numberOfAnalystOpinions": 0 if etf else 12, "sector": "Technology", "forwardPE": 20.0, "longName": self.t, "dividendYield": 1.5}

    @property
    def earnings_estimate(self):
        FakeTk.calls["ee"] += 1
        return pd.DataFrame({"growth": [0.1, 0.12], "numberOfAnalysts": [12, 12]}, index=["0y", "+1y"])

    def get_earnings_dates(self, limit=16):
        FakeTk.calls["ed"] += 1
        idx = pd.date_range(end="2026-11-01", periods=10, freq="91D", tz="America/New_York")
        return pd.DataFrame({"Reported EPS": np.linspace(1, 2, 10)}, index=idx)


@pytest.fixture
def fake_yahoo(monkeypatch):
    estdata.clear_cache()
    FakeTk.calls = {"info": 0, "ee": 0, "ed": 0}
    FakeTk.mode = {}
    monkeypatch.setattr(estdata, "_yf_ticker", lambda t: FakeTk(t))
    monkeypatch.setattr(estdata, "PAUSE", 0.0)
    monkeypatch.setattr(estdata.time, "sleep", lambda s: None)
    yield FakeTk
    estdata.clear_cache()


def test_descarga_usa_cache_y_no_pide_analistas_de_un_etf(fake_yahoo):
    r = estdata.fetch_inputs(["AAA", "VOO"])
    assert set(r["data"]) == {"AAA", "VOO"} and not r["failed"] and r["from_cache"] == 0
    assert fake_yahoo.calls["ee"] == 1 and fake_yahoo.calls["ed"] == 1          # solo la acción pidió utilidades; el ETF no
    assert r["data"]["AAA"]["eps_g1"] == pytest.approx(0.12) and len(r["data"]["AAA"]["eps_q"]) == 10
    assert r["data"]["AAA"]["dy"] > 0
    r2 = estdata.fetch_inputs(["AAA", "VOO"])
    assert r2["from_cache"] == 2 and fake_yahoo.calls["info"] == 2              # segunda vez: todo de caché


def test_un_fallo_nunca_se_guarda_en_cache(fake_yahoo):
    fake_yahoo.mode = {"BAD": "empty", "ERR": "boom"}
    r = estdata.fetch_inputs(["AAA", "BAD", "ERR"])
    assert "AAA" in r["data"] and set(r["failed"]) == {"BAD", "ERR"} and not r["rate_limited"]
    fake_yahoo.mode = {}
    r2 = estdata.fetch_inputs(["AAA", "BAD", "ERR"])                           # ya sanos: se vuelven a pedir y ahora sí entran
    assert set(r2["data"]) == {"AAA", "BAD", "ERR"} and r2["from_cache"] == 1


def test_limite_de_yahoo_frena_y_lo_dice(fake_yahoo):
    fake_yahoo.mode = {"T1": "429"}
    r = estdata.fetch_inputs([f"T{i}" for i in range(1, 30)], workers=1)
    assert r["rate_limited"] and "T1" in r["failed"] and len(fake_yahoo.calls) and fake_yahoo.calls["info"] < 29     # no siguió pidiendo
    assert all("limit" in why.lower() for why in r["failed"].values())
    assert "T1" not in estdata._CACHE
    fake_yahoo.mode = {}
    assert not estdata.fetch_inputs(["T1"])["failed"]                           # pasado el bloqueo, se recupera solo


def test_la_descarga_nunca_lanza_y_cuenta_el_progreso(fake_yahoo):
    seen = []
    r = estdata.fetch_inputs(["A1", "A2", "A3"], progress=lambda d, t, txt: seen.append((d, t)))
    assert seen[-1] == (3, 3) and len(r["data"]) == 3
    assert estdata.fetch_inputs([]) == {"data": {}, "failed": {}, "rate_limited": False, "from_cache": 0}
    def boom(*a): raise RuntimeError("x")
    assert len(estdata.fetch_inputs(["Z1"], progress=boom)["data"]) == 1        # un fallo del avance no tumba la descarga


# ─────────────────────────── Pipeline con estimaciones ───────────────────────────
def _setup(strategy="MinVar", stable=False, max_assets=6, max_w=0.35, **kw):
    px, fx, mkt, bench_r, native = make_market(n=520)
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=max_assets, max_w=max_w, **kw)
    cfg.update(stable=stable, strategy=strategy)
    return px, fx, mkt, bench_r, cfg


def _ests_for(px, fx, tickers, rf, boost=None):
    raws = {t: raw(ticker=t, ccy="MXN" if t.endswith(".MX") else "USD", target_mean=100.0 * (1.0 + (boost or {}).get(t, 0.05)), target_high=None,
                   target_low=None, n_analysts=12) for t in tickers}
    return BC.compute_estimates(px, fx, tickers, raws, S, rf, 0.04, today="2026-12-29")


def test_sin_estimaciones_el_resultado_es_identico():
    px, fx, mkt, bench_r, cfg = _setup()
    a = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    b = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx, est=None)
    assert a["weights"] == b["weights"] and a["stats"] == b["stats"] and a["mu"] == b["mu"]
    assert a["hist_stats"] == a["stats"] and a["hist_mu"] == a["mu"]           # sin estimaciones, el histórico ES el retorno


def test_con_estimaciones_cumple_limites_y_maximo_de_activos():
    for strat in ("MinVar", "SmartCluster"):
        for stable in (False, True):
            px, fx, mkt, bench_r, cfg = _setup(strategy=strat, stable=stable)
            core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
            pool = BC.candidate_pool(core, mkt)
            ests = _ests_for(px, fx, pool, cfg["cetes"])
            alt = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx, est=BC.est_run_inputs(ests, px, mkt, cfg["cetes"], pool))
            assert "error" not in alt, alt.get("error")
            assert alt["violations"] == [] and alt["extra_violations"] == [] and len(alt["weights"]) <= 6
            assert max(alt["weights"].values()) <= 0.35 + 1e-6 and sum(alt["weights"].values()) == pytest.approx(1.0, abs=1e-6)
            assert set(alt["weights"]) <= set(pool)                              # solo elige entre candidatos con estimación


def test_las_estimaciones_cambian_pesos_y_el_historico_queda_aparte():
    px, fx, mkt, bench_r, cfg = _setup(strategy="SmartCluster")
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    pool = BC.candidate_pool(core, mkt)
    boost = {t: (0.60 if t == "US7" else -0.30) for t in pool}                   # los analistas aman a US7 y odian al resto
    ests = _ests_for(px, fx, pool, cfg["cetes"], boost)
    alt = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx, est=BC.est_run_inputs(ests, px, mkt, cfg["cetes"], pool))
    assert alt["weights"].get("US7", 0.0) > core["weights"].get("US7", 0.0) + 0.05
    assert alt["hist_stats"] != alt["stats"] and alt["hist_mu"] != alt["mu"]
    # el mu que usó el optimizador ES la estimación, y el histórico es el de siempre para esos mismos activos
    for t in alt["chosen"]:
        assert alt["mu"][t] == pytest.approx(ests[t]["mu"], abs=1e-9)
    c = BC.compare_runs(core, alt, ests)
    assert 0 < c["turnover"] <= 1 and c["w_base"] == core["weights"] and c["w_alt"] == alt["weights"]
    assert c["mu_est_alt"] > c["mu_est_base"]                                    # con esas estimaciones, el nuevo portafolio las aprovecha
    assert c["hist_base"] == core["hist_stats"] and c["hist_alt"] == alt["hist_stats"]


def test_la_regla_gbm_gana_sobre_la_estimacion():
    px, fx, mkt, bench_r, cfg = _setup(max_w=0.5)
    px = px.copy()
    px["GBM.MX"] = px["MX0.MX"] * 1.0
    mkt = {**mkt, "GBM.MX": "Mexico"}
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=6, max_w=0.5, fixed={"GBM.MX": 0.10})
    cfg.update(stable=False, strategy="MinVar", gbm_enabled=True, gbm_rule={"GBM.MX": ("cetes", 0.0)})
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "GBM.MX" in core["chosen"]
    pool = BC.candidate_pool(core, mkt)
    ests = _ests_for(px, fx, pool, cfg["cetes"], {"GBM.MX": 0.9})
    alt = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx, est=BC.est_run_inputs(ests, px, mkt, cfg["cetes"], pool))
    assert alt["mu"]["GBM.MX"] == pytest.approx(cfg["cetes"], abs=1e-9)           # la regla fija el retorno aunque «analistas» digan otra cosa


def test_los_ajustes_guardados_llevan_las_estimaciones_para_rebalancear():
    from pmgr.universe import make_build_settings, mu_overrides_from_settings
    base = dict(profile="Balanceado", alloc_pct={"USA": 100}, mkt={"A": "USA"}, strategy="MinVar", max_w=0.3, max_assets=5, years=3, n_clusters=3,
                max_cluster_w=0.6, cetes=0.09, cetes_source="manual", gbm_enabled=False, gbm_rule={}, built_at="2026-12-29")
    sin = make_build_settings(**base)
    assert "est_mu" not in sin or not sin["est_mu"]
    assert mu_overrides_from_settings(sin, ["A"]) is None                          # sin estimaciones: igual que antes
    con = make_build_settings(**base, est_mu={"A": 0.12, "Z": 0.5}, est_date="2026-12-29")
    assert mu_overrides_from_settings(con, ["A", "B"]) == {"A": 0.12}
    json.dumps(con)
    gbm = make_build_settings(**{**base, "gbm_enabled": True, "gbm_rule": {"A": ("cetes", 0.0)}}, est_mu={"A": 0.5}, est_date="2026-12-29")
    assert mu_overrides_from_settings(gbm, ["A"])["A"] == pytest.approx(0.09)      # GBM manda


def test_etapa_de_construccion_con_yahoo_simulado(fake_yahoo, monkeypatch):
    """`build_stage`: sin interruptor deja el resultado igual; con interruptor lo rehace; si Yahoo falla no tumba nada."""
    from pmgr.pages import builder_estimates as be
    monkeypatch.setattr(be, "_tbill", lambda: 0.043)
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar")
    cfg["est_cfg"] = dict(S)
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    w0 = dict(core["weights"])
    cfg["est_on"] = False
    res, extra = be.build_stage(core, px, fx, mkt, cfg, bench_r, {}, {}, {})
    assert res["weights"] == w0 and extra["est_used"] is False and set(extra["est_inputs"]["data"]) == set(core["chosen"])
    cfg["est_on"] = True
    res2, extra2 = be.build_stage(BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx), px, fx, mkt, cfg, bench_r, {}, {}, {})
    assert extra2["est_used"] is True and extra2["est_compare"] and extra2["est_baseline"]["weights"] == w0 and res2["violations"] == []
    assert set(extra2["est_mu_used"]) == set(res2["chosen"])
    # Yahoo bloqueado: sigue con el ancla de riesgo y lo avisa, sin lanzar
    estdata.clear_cache()
    fake_yahoo.mode = {t: "429" for t in px.columns}
    res3, extra3 = be.build_stage(BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx), px, fx, mkt, cfg, bench_r, {}, {}, {})
    assert extra3["est_inputs"]["rate_limited"] and any("limitó" in n for n in res3["notes"])
    assert "error" not in res3 and res3["violations"] == []


# ─────────────────────────── Persistencia de la bitácora ───────────────────────────
def test_la_bitacora_se_guarda_y_se_carga_con_el_portafolio(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(tmp_path)

    def app():
        import os
        import streamlit as st
        from pmgr import storage
        from pmgr.engine import init_state
        init_state()
        e = {"date": "2026-06-01", "horizon_days": 365, "weights": {"A": 1.0}, "assets": {"A": {"mu": 0.1}}, "portfolio": {"mu": 0.1}}
        assert st.session_state["estimate_log"] == []
        os.makedirs("pm_portfolios", exist_ok=True)
        assert storage.save_built_portfolio("nuevo", {"A": 1.0}, {"version": 1}, "SPY", estimate_log=[e])
        data = storage.load_portfolio("nuevo")
        assert data["estimate_log"] == [e]
        storage.apply_portfolio_data(data, "nuevo")
        assert st.session_state["estimate_log"] == [e]
        assert "estimate_log" in storage._PERSISTED_KEYS and storage._persisted_state()["estimate_log"] == [e]
        storage.apply_portfolio_data({"name": "viejo", "transactions": []}, "viejo")         # portafolio guardado antes de esta versión
        assert st.session_state["estimate_log"] == []
    at = AppTest.from_function(app).run()
    assert not at.exception, [str(x.value) for x in at.exception]


# ─────────────────────────── Pantalla ───────────────────────────
def _res_for_ui():
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar")
    core = BC.run_pipeline(px, cfg, mkt, bench_r, {}, {}, fx=fx)
    raws = {t: raw(ticker=t, ccy="MXN" if t.endswith(".MX") else "USD") for t in core["chosen"]}
    return {**core, "cfg": {**cfg, "est_on": False, "est_cfg": dict(S)}, "mkt": mkt, "px": px, "fx": fx, "fx_last": float(fx.iloc[-1]), "built_at": "2026-12-29",
            "est_inputs": {"data": raws, "failed": {}, "rate_limited": False, "from_cache": 0, "asof": "2026-12-29"}, "est_used": False,
            "est_pool": list(core["chosen"]), "est_baseline": None, "est_compare": None, "est_mu_used": {}}


def test_pestana_de_rendimiento_esperado_muestra_lo_pedido():
    from streamlit.testing.v1 import AppTest
    res = _res_for_ui()

    def app():
        import streamlit as st
        from pmgr.pages import builder_estimates as be
        be.init_state()
        st.session_state.setdefault("estimate_log", [])
        be._tbill = lambda: 0.043
        be.render_tab(st.session_state["_res"])
    at = AppTest.from_function(app, default_timeout=120)
    at.session_state["_res"] = res
    at.run()
    assert not at.exception, [str(x.value) for x in at.exception]
    md = " ".join(m.value for m in at.markdown)
    for txt in ("Rendimiento esperado · 12 meses", "Año malo", "Año normal", "Año muy bueno", "RAZONES POR ACTIVO"):
        assert txt in md, txt
    cols = [list(d.value.columns) for d in at.dataframe if "Esperado 12 m" in d.value.columns]
    assert cols and {"Analistas", "Fundamentales", "Riesgo (ancla)", "Técnico", "Confianza", "Histórico (ref.)"} <= set(cols[0])
    assert any("Tipo de cambio supuesto" in c.value for c in at.caption)
    assert at.button(key="bld_est_save") is not None


def test_el_interruptor_viene_apagado_y_los_supuestos_se_pueden_editar():
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st
        from pmgr.pages import builder_estimates as be
        be.init_state()
        be._tbill = lambda: 0.043
        cfg, on = be.settings_ui()
        st.session_state["_out"] = (cfg, on)
    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception
    assert at.toggle(key="bld_est_on").value is False and at.session_state["_out"][1] is False
    at.number_input(key="bld_est_haircut").set_value(50).run()
    at.number_input(key="bld_est_w_analyst").set_value(10).run()
    at.radio(key="bld_est_fx_mode").set_value("Manual").run()
    at.number_input(key="bld_est_fx_manual").set_value(3.0).run()
    cfg, on = at.session_state["_out"]
    assert cfg["haircut"] == pytest.approx(0.5) and cfg["w_analyst"] == 10 and cfg["fx_mode"] == "manual" and cfg["fx_manual"] == 3.0
    at.toggle(key="bld_est_on").set_value(True).run()
    assert at.session_state["_out"][1] is True
