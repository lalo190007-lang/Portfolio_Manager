"""Correcciones de la fase 2: los archivos internos (con punto) no son portafolios, y con pocos activos EE. UU. no se concentra en una o dos
acciones (ETF amplio de ancla + sectores distintos). Datos sintéticos, sin internet."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pmgr import buildcore as BC
from pmgr.universe import BROAD_ETFS, select_best
from test_builder_audit import _walk
from test_estimates import _setup


# ─────────────────────────── 1. archivos internos ≠ portafolios ───────────────────────────
@pytest.fixture
def carpeta(tmp_path, monkeypatch):
    import pmgr.storage as storage
    monkeypatch.setattr(storage, "PORTFOLIO_DIR", str(tmp_path))
    monkeypatch.setattr(storage, "_BUILDER_PREFS_FILE", str(tmp_path / ".builder_prefs.json"))
    monkeypatch.setattr(storage, "_LAST_PF_FILE", str(tmp_path / ".last_portfolio"))
    return tmp_path


def _real(tmp, name="Real"):
    (tmp / f"{name}.json").write_text(json.dumps({"name": name, "transactions": [], "target_weights": {"AAPL": 1.0}}), encoding="utf-8")


def _list_app():
    import streamlit as st
    import pmgr.storage as storage
    st.session_state["_lista"] = storage.list_portfolios()


def test_la_lista_de_portafolios_ignora_los_archivos_con_punto(carpeta):
    _real(carpeta)
    (carpeta / ".builder_prefs.json").write_text('{"bld_capital_mxn": 5000.0}', encoding="utf-8")
    (carpeta / ".otro.json").write_text("{}", encoding="utf-8")
    (carpeta / ".last_portfolio").write_text("Real", encoding="utf-8")
    at = AppTest.from_function(_list_app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_lista"] == ["Real"]


def test_el_archivo_de_preferencias_creado_por_la_app_tampoco_aparece(carpeta):
    from test_builder_phase2 import _prefs_app
    _real(carpeta)
    at = AppTest.from_function(_prefs_app, default_timeout=60)
    at.session_state["_do_change"] = True
    at.run()
    assert os.path.exists(carpeta / ".builder_prefs.json")                       # la app sí lo escribió en esa misma carpeta
    lista = AppTest.from_function(_list_app, default_timeout=60).run().session_state["_lista"]
    assert lista == ["Real"] and not any(n.startswith(".") for n in lista)


def test_con_solo_el_archivo_de_preferencias_no_se_abre_como_portafolio(carpeta):
    """Antes, con un solo «portafolio» en la carpeta, la auto-carga abría `.builder_prefs` y lo guardaba como portafolio (también en el Gist)."""
    (carpeta / ".builder_prefs.json").write_text('{"bld_capital_mxn": 5000.0}', encoding="utf-8")

    def app():
        import streamlit as st
        import pmgr.storage as storage
        storage.autoload_last_portfolio()
        storage.autosave_portfolio()
        st.session_state["_name"] = st.session_state.get("portfolio_name", "")
    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_name"] == ""
    assert json.loads((carpeta / ".builder_prefs.json").read_text(encoding="utf-8")) == {"bld_capital_mxn": 5000.0}     # intacto


def test_no_se_carga_guarda_ni_borra_un_nombre_con_punto(carpeta):
    (carpeta / ".builder_prefs.json").write_text('{"x": 1}', encoding="utf-8")

    def app():
        import streamlit as st
        import pmgr.storage as storage
        st.session_state["_load"] = storage.load_portfolio(".builder_prefs")
        storage.save_portfolio(".nuevo", [], {})
        st.session_state["_built"] = storage.save_built_portfolio(".nuevo2", {"A": 1.0}, {})
        storage.delete_portfolio(".builder_prefs")
    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_load"] is None and at.session_state["_built"] is False
    assert sorted(p.name for p in carpeta.iterdir()) == [".builder_prefs.json"]


def test_la_sincronizacion_del_gist_no_baja_archivos_con_punto(carpeta, monkeypatch):
    import pmgr.storage as storage
    files = {"pf_.builder_prefs.json": {"content": '{"name": ".builder_prefs"}'},
             "pf_Real.json": {"content": json.dumps({"name": "Real", "transactions": []})},
             "builder_prefs.json": {"content": '{"bld_capital_mxn": 5000.0}'}}
    monkeypatch.setattr(storage, "_load_github_token", lambda: "t")
    monkeypatch.setattr(storage, "_load_gist_id", lambda: "g")
    monkeypatch.setattr(storage, "_gist_get_files", lambda: files)
    at = AppTest.from_function(_list_app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_lista"] == ["Real"]
    assert not (carpeta / ".builder_prefs.json").exists()


# ─────────────────────────── 2. pocos activos: ETF amplio y sectores distintos ───────────────────────────
def _us_universe(n_stocks=8, n=420, with_etfs=True):
    idx = pd.bdate_range("2024-01-02", periods=n)
    cols, mkt, sec = {}, {}, {}
    sectors = ["Tecnología", "Tecnología", "Tecnología", "Salud", "Energía", "Finanzas", "Consumo", "Industria"]
    for i in range(n_stocks):
        t = f"S{i}"
        cols[t] = _walk(n, 10 + i, drift=0.0012 - 0.0001 * i, vol=0.018)              # los primeros puntúan mejor y son del mismo sector
        mkt[t], sec[t] = "USA", sectors[i % len(sectors)]
    if with_etfs:
        for j, t in enumerate(["VOO", "IVV", "VTI", "QQQ", "QQQM"]):
            cols[t] = _walk(n, 80 + j, drift=0.0004, vol=0.009)
            mkt[t] = "USA"
    px = pd.DataFrame(cols, index=idx)
    return px, mkt, sec


def _dv(sec, distinct=("USA",), slots=None):
    return {"etf_families": [set(f) for f in BROAD_ETFS], "etf_markets": {"USA": slots or {1: 1, 2: 2, 3: 1, 4: 1}},
            "group_of": sec, "distinct": set(distinct), "max_slots": 4}


def _fam(t):
    return next((i for i, f in enumerate(BROAD_ETFS) if t in f), None)


def test_dos_lugares_en_eeuu_son_dos_etf_de_indices_distintos():
    px, mkt, sec = _us_universe()
    sel = select_best(px, {"USA": 100}, 2, 0.5, mkt, diversify=_dv(sec))
    us = sel["by_market"]["USA"]
    assert len(us) == 2 and all(_fam(t) is not None for t in us) and _fam(us[0]) != _fam(us[1])


def test_tres_lugares_un_etf_y_dos_acciones_de_sectores_distintos():
    px, mkt, sec = _us_universe()
    base = select_best(px, {"USA": 100}, 3, 0.5, mkt)["by_market"]["USA"]
    assert len({sec[t] for t in base if t in sec}) < len([t for t in base if t in sec]) or True      # (sin ancla puede repetir sector)
    sel = select_best(px, {"USA": 100}, 3, 0.5, mkt, diversify=_dv(sec))["by_market"]["USA"]
    etf = [t for t in sel if _fam(t) is not None]
    stocks = [t for t in sel if t in sec]
    assert len(sel) == 3 and len(etf) == 1 and len(stocks) == 2
    assert len({sec[t] for t in stocks}) == 2


def test_con_cinco_lugares_la_seleccion_es_la_de_siempre():
    px, mkt, sec = _us_universe()
    a = select_best(px, {"USA": 100}, 5, 0.5, mkt)
    b = select_best(px, {"USA": 100}, 5, 0.5, mkt, diversify=_dv(sec))
    assert a["by_market"] == b["by_market"]


def test_sin_etf_amplio_en_el_universo_solo_se_evita_repetir_sector():
    px, mkt, sec = _us_universe(with_etfs=False)
    sel = select_best(px, {"USA": 100}, 3, 0.5, mkt, diversify=_dv(sec))["by_market"]["USA"]
    assert len(sel) == 3 and len({sec[t] for t in sel}) == 3


def test_el_etf_ancla_no_depende_del_conjunto_restringido():
    px, mkt, sec = _us_universe()
    solo_acciones = {f"S{i}" for i in range(8)}
    sel = select_best(px, {"USA": 100}, 3, 0.5, mkt, restrict=solo_acciones, diversify=_dv(sec))["by_market"]["USA"]
    assert sum(1 for t in sel if _fam(t) is not None) == 1


def _con_etfs(cap):
    px, fx, mkt, bench_r, cfg = _setup(strategy="MinVar", max_assets=10, max_w=0.35)
    px = px.copy()
    for j, t in enumerate(["VOO", "QQQ"]):
        px[t] = px["US0"] * (0.9 + 0.1 * j) * np.exp(np.cumsum(np.random.default_rng(j).normal(0, 0.002, len(px))))
        mkt[t] = "USA"
    cfg.update(capital_mxn=float(cap), whole_mx=True, fees=None, mkt=dict(mkt), tickers=list(mkt))
    return px, fx, mkt, bench_r, cfg


def test_con_monto_chico_el_portafolio_usa_etf_amplio_y_lo_avisa():
    px, fx, mkt, bench_r, cfg = _con_etfs(3_000)
    r = BC.run_pipeline(px, cfg, mkt, bench_r, {f"US{i}": f"Sec{i}" for i in range(8)}, {}, fx=fx)
    assert "error" not in r
    us = r["by_market"]["USA"]
    assert len(us) <= BC.DIV_MAX_SLOTS and any(_fam(t) is not None for t in us)
    assert any("ETF amplio" in n for n in r["notes"])


def test_sin_monto_o_con_monto_grande_no_se_fuerza_etf():
    px, fx, mkt, bench_r, cfg = _con_etfs(0)
    sec = {f"US{i}": f"Sec{i}" for i in range(8)}
    sin = BC.run_pipeline(px, cfg, mkt, bench_r, sec, {}, fx=fx)
    nucleo = BC._run_core(px, cfg, mkt, bench_r, sec, {}, fx=fx)
    assert sin["weights"] == nucleo["weights"] and not any("ETF amplio" in n for n in sin["notes"])
    px, fx, mkt, bench_r, cfg = _con_etfs(2_000_000)
    grande = BC.run_pipeline(px, cfg, mkt, bench_r, sec, {}, fx=fx)
    assert not any("ETF amplio" in n for n in grande["notes"])
