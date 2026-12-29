"""Pruebas de la auditoría de «Construir». Cada una cubre un error confirmado: falla con el código anterior y pasa con el arreglo.

Se corren desde cualquier carpeta:   python -m pytest <ruta>/tests -q
(o con `PM_REPO=<ruta del repo>` para apuntar a otra copia del código)."""
import numpy as np
import pandas as pd
import pytest

from pmgr import buildlab
from pmgr.buildcore import run_pipeline
from pmgr.fees import floor_to
from pmgr.universe import PROFILES, buy_list, to_mxn


# ─────────────────────────── datos sintéticos ───────────────────────────
def _walk(n, seed, drift=0.0004, vol=0.012, start=100.0):
    r = np.random.default_rng(seed).normal(drift, vol, n)
    return start * np.cumprod(1 + r)


def make_market(n=400, seed=1):
    """Universo chico: 8 EE. UU., 6 México, bench SPY, FX diario. Devuelve (px_mxn nativo→pesos, fx, mkt, bench_r, native)."""
    idx = pd.bdate_range("2024-01-02", periods=n)
    fx = pd.Series(18 + np.cumsum(np.random.default_rng(99).normal(0, 0.05, n)), index=idx)
    nat, mkt = {}, {}
    for i in range(8):
        t = f"US{i}"
        nat[t] = _walk(n, seed + i, drift=0.0003 + 0.00015 * i)
        mkt[t] = "USA"
    for i in range(6):
        t = f"MX{i}.MX"
        nat[t] = _walk(n, 50 + seed + i, drift=0.0002 + 0.0001 * i, vol=0.010)
        mkt[t] = "Mexico"
    nat["SPY"] = _walk(n, 777, drift=0.0004, vol=0.009)
    native = pd.DataFrame(nat, index=idx)
    px = to_mxn(native, fx)
    bench_r = px["SPY"].pct_change().dropna()
    return px.drop(columns="SPY"), fx, mkt, bench_r, native.drop(columns="SPY")


def make_cfg(mkt, alloc, max_assets=8, max_w=0.5, fixed=None):
    extra = buildlab.default_extra()
    if fixed:
        extra["fixed"] = dict(fixed)
    return dict(tickers=list(mkt), mkt=dict(mkt), alloc=dict(alloc), max_assets=max_assets, max_w=max_w,
                strategy="MinVar", years=1, cetes=0.07, cetes_source="manual", gbm_enabled=False, gbm_rule={},
                n_clusters=3, max_cluster_w=0.6, profile="Balanceado", bench="SPY", extra=extra)


# ─────────────────────────── F2: fracciones nunca pasan del capital ───────────────────────────
def test_buy_list_fraccionado_no_pasa_del_capital():
    rng = np.random.default_rng(5)
    mkt = {f"A{i}": "USA" for i in range(6)} | {f"M{i}.MX": "Mexico" for i in range(4)}
    for _ in range(300):
        raw = rng.random(len(mkt)) + 0.05
        w = dict(zip(mkt, raw / raw.sum()))
        prices = {t: {"price": float(rng.uniform(3, 900)), "price_native": float(rng.uniform(3, 900))} for t in mkt}
        capital = float(rng.uniform(50, 5000))
        bl = buy_list(w, prices, capital, 19.5, mkt, whole_shares=False)
        assert bl["Monto USD"].sum() <= capital + 1e-12, (capital, bl["Monto USD"].sum())


def test_floor_to_nunca_sube():
    for v in (0.3333335, 1.0000009, 12.9999999, 0.0000004):
        assert floor_to(v, 6) <= v + 1e-15


# ─────────────────────────── lista sin precios con comisiones ───────────────────────────
FEES = {"USA": {"pct": 0.25, "min": 5, "fixed": 0, "iva": 0}, "Mexico": {"pct": 0.25, "min": 0, "fixed": 0, "iva": 16}, "warn_pct": 1.0}


def test_buy_list_sin_ningun_precio_con_comisiones_no_truena():
    mkt = {"AAPL": "USA", "WALMEX.MX": "Mexico"}
    bl = buy_list({"AAPL": 0.5, "WALMEX.MX": 0.5}, {}, 1000.0, 19.5, mkt, whole_shares=True, fees=FEES)
    assert len(bl) == 2 and bl["Precio"].isna().all()
    for col in ("Total USD", "Total MXN", "Comisión USD", "Comisión MXN", "Aviso"):
        assert col in bl.columns            # la página los usa aunque no haya precios


# ─────────────────────────── F1: los pesos REALES se verifican ───────────────────────────
def test_realized_check_detecta_redondeo_que_rompe_limites():
    from pmgr.universe import market_limits, realized_check
    mkt = {"AAA": "USA", "BBB": "USA", "CCC.MX": "Mexico", "DDD.MX": "Mexico"}
    w = {"AAA": 0.25, "BBB": 0.25, "CCC.MX": 0.25, "DDD.MX": 0.25}
    prices = {t: {"price": 50.0, "price_native": 50.0 * (19.5 if t.endswith(".MX") else 1)} for t in mkt}
    limits = market_limits({"USA": 50, "Mexico": 50})
    # capital minúsculo: solo alcanza para algún título → los pesos reales se desvían
    bl = buy_list(w, prices, 120.0, 19.5, mkt, whole_shares=True)
    rw, msgs = realized_check(bl, mkt, limits, 0.30)
    assert msgs, "con 120 USD y títulos de 50 USD el redondeo debe romper algún límite y avisarse"
    # capital cómodo: ya cumple
    bl2 = buy_list(w, prices, 100_000.0, 19.5, mkt, whole_shares=True)
    rw2, msgs2 = realized_check(bl2, mkt, limits, 0.30)
    assert not msgs2 and abs(sum(rw2.values()) - 1) < 1e-9
    # sin nada comprado
    _, msgs3 = realized_check(buy_list(w, prices, 1.0, 19.5, mkt, whole_shares=True), mkt, limits, 0.30)
    assert msgs3


# ─────────────────────────── F3: activos que casi no cotizan ───────────────────────────
def test_stale_assets_detecta_ilíquidos_y_no_castiga_a_los_normales():
    from pmgr.universe import stale_assets
    px, fx, mkt, _b, native = make_market()
    n = len(px)
    flat = native["MX0.MX"].copy()
    flat.iloc[:] = np.repeat(np.cumprod(1 + np.random.default_rng(3).normal(0, 0.03, n // 10 + 1)) * 30, 10)[:n]   # cambia 1 de cada 10 días
    muerto = native["US1"].copy(); muerto.iloc[-40:] = muerto.iloc[-41]                                          # ya no cotiza hace 40 días
    nat2 = native.copy(); nat2["MX0.MX"] = flat; nat2["US1"] = muerto
    stale = stale_assets(to_mxn(nat2, fx), fx)
    assert set(stale) == {"MX0.MX", "US1"}, stale
    assert stale_assets(px, fx) == {}         # los demás (y feriados sueltos) no se tocan


def test_stale_assets_usa_precio_nativo_no_el_de_pesos():
    """Un ticker de EE. UU. con precio en dólares congelado se ve «vivo» en pesos porque el tipo de cambio se mueve todos los días."""
    from pmgr.universe import stale_assets
    px, fx, mkt, _b, native = make_market()
    nat2 = native.copy(); nat2["US2"] = 50.0
    assert "US2" in stale_assets(to_mxn(nat2, fx), fx)


def test_pipeline_no_elige_activos_que_casi_no_cotizan():
    px, fx, mkt, bench_r, native = make_market()
    # un activo mexicano ilíquido que aparenta riesgo casi nulo (es el que más le gusta al optimizador)
    nat2 = native.copy(); nat2["MX0.MX"] = np.repeat(np.linspace(30, 33, len(px) // 20 + 1), 20)[:len(px)]
    px2 = to_mxn(nat2, fx)
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=6, max_w=0.5)
    core = run_pipeline(px2, cfg, mkt, bench_r, {}, {}, fx=fx)
    assert "error" not in core, core.get("error")
    assert "MX0.MX" not in core["weights"]
    assert "MX0.MX" in core["unavailable"] and "cotiza" in core["unavailable"]["MX0.MX"]


# ─────────────────────────── F4: los fijos cuentan dentro del máximo de activos ───────────────────────────
def test_activos_fijos_respetan_max_assets():
    px, fx, mkt, bench_r, _ = make_market()
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=4, max_w=0.6, fixed={"US0": 0.10, "US1": 0.10, "US2": 0.10})
    core = run_pipeline(px, cfg, mkt, bench_r, {}, {})
    assert "error" not in core, core.get("error")
    assert len(core["weights"]) <= 4, sorted(core["weights"])
    for t in ("US0", "US1", "US2"):
        assert t in core["weights"], f"el fijo {t} debe seguir en el portafolio"


def test_max_assets_imposible_explica_el_motivo_real():
    px, fx, mkt, bench_r, _ = make_market()
    cfg = make_cfg(mkt, {"USA": 50, "Mexico": 50}, max_assets=1, max_w=0.6, fixed={"US0": 0.10})
    core = run_pipeline(px, cfg, mkt, bench_r, {}, {})
    assert "error" in core
    assert "no tiene activos seleccionados" not in core["error"], core["error"]     # antes: mensaje confuso de un efecto, no la causa
    assert "al menos" in core["error"] or "máximo de activos" in core["error"], core["error"]


# ─────────────────────────── F5: no mostrar un resultado viejo como nuevo ───────────────────────────
def test_cfg_changes_detecta_controles_modificados():
    from pmgr.pages.builder import _cfg_changes
    px, fx, mkt, bench_r, _ = make_market()
    a = make_cfg(mkt, {"USA": 50, "Mexico": 50})
    assert _cfg_changes(a, dict(a)) == []
    b = dict(a, max_assets=3)
    assert "máximo de activos" in _cfg_changes(a, b)
    c = dict(a, alloc={"USA": 60, "Mexico": 40})
    assert "% por mercado" in _cfg_changes(a, c)
    d = dict(a, tickers=a["tickers"][:-1])
    assert "universo" in _cfg_changes(a, d)
    e = make_cfg(mkt, {"USA": 50, "Mexico": 50}, fixed={"US0": 0.1})
    assert "ajustes de límites" in _cfg_changes(a, e)
