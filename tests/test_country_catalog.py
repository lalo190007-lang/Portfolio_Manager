"""Países del catálogo: ninguna acción conocida queda «Sin clasificar» por un fallo de Yahoo al generarlo, el generador no pierde
lo que ya tenía, y el Riesgo de Portafolio usa el catálogo cuando Yahoo no responde (sin suponer país por estar en el S&P 500)."""
import importlib.util
import os

import pytest
from streamlit.testing.v1 import AppTest

from pmgr.catalog import labels_for, load_catalog
from pmgr.insights import exposure_by

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("build_universe_tool", os.path.join(ROOT, "tools", "build_universe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ───────────────────────── el catálogo guardado ─────────────────────────
def test_las_acciones_del_catalogo_tienen_pais_salvo_las_que_yahoo_no_da():
    meta = load_catalog()["meta"]
    acciones = {t: v for t, v in meta.items() if v.get("t") == "EQUITY"}
    sin = sorted(t for t, v in acciones.items() if not v.get("c"))
    assert len(sin) <= 3, f"demasiadas acciones sin país ({len(sin)}): {sin}"        # hoy solo FISV: Yahoo no da su país


@pytest.mark.parametrize("t", ["MPC", "SNDK", "LITE", "MU", "MRNA", "STX"])
def test_las_acciones_reportadas_ya_tienen_pais(t):
    assert load_catalog()["meta"][t]["c"]
    assert labels_for([t], "country")[t] != "Sin clasificar"


def test_el_pais_viene_de_la_sede_y_no_se_supone_por_el_indice():
    meta = load_catalog()["meta"]
    assert meta["STX"]["c"] == "Singapore"                                       # S&P 500, pero con sede en Singapur
    sp500 = load_catalog()["lists"]["sp500"]["tickers"]
    fuera = [t for t in sp500 if meta[t].get("c") and meta[t]["c"] != "United States"]
    assert len(fuera) >= 5, "el S&P 500 tiene empresas con sede fuera de EE. UU. (Irlanda, Suiza, Reino Unido…)"


def test_el_reparto_por_pais_de_las_reportadas_no_trae_sin_clasificar():
    w = {t: 1 / 6 for t in ["MPC", "SNDK", "LITE", "MU", "MRNA", "STX"]}
    ex = exposure_by(w, labels_for(list(w), "country"))
    assert "Sin clasificar" not in ex.index
    assert ex["Estados Unidos"] == pytest.approx(5 / 6) and ex["Singapur"] == pytest.approx(1 / 6)


# ───────────────────────── el generador no pierde datos ─────────────────────────
def test_carry_previous_solo_rellena_huecos(tool):
    meta = {"A": {"s": "Energy", "i": None, "c": None, "mc": None}, "B": {"s": "Tech", "i": "X", "c": "Japan", "mc": 5.0},
            "C": {"s": None, "i": None, "c": None, "mc": None}}
    prev = {"A": {"s": "OLD", "i": "Old ind", "c": "United States", "mc": 9.0}, "B": {"s": "Tech", "i": "X", "c": "United States", "mc": 1.0}}
    kept = tool.carry_previous(meta, prev)
    assert kept == ["A"]
    assert meta["A"] == {"s": "Energy", "i": "Old ind", "c": "United States", "mc": 9.0}      # lo nuevo (s) no se pisa; lo faltante se conserva
    assert meta["B"]["c"] == "Japan" and meta["B"]["mc"] == 5.0                              # un dato nuevo nunca se pisa
    assert meta["C"]["c"] is None                                                            # sin dato previo, sigue vacío


def test_fill_from_info_completa_solo_lo_que_falta_y_convierte_pesos(tool):
    e = {"t": "EQUITY", "s": "Energy", "i": None, "c": None, "mc": None}
    assert tool.fill_from_info(e, {"sector": "Otro", "industry": "Refining", "country": "Singapore", "marketCap": 200.0}, 20.0, True)
    assert e == {"t": "EQUITY", "s": "Energy", "i": "Refining", "c": "Singapore", "mc": 10.0}
    assert not tool.fill_from_info(e, {"country": "France", "marketCap": 1.0}, 20.0, False)
    assert not tool.fill_from_info(e, None, 20.0, False) and e["c"] == "Singapore"


def test_fill_gaps_reintenta_y_reporta_lo_que_sigue_incompleto(tool, monkeypatch):
    llamadas = {"MPC": 0}

    def info(t):
        if t == "MPC":
            llamadas["MPC"] += 1
            return {"country": "United States", "marketCap": 10.0} if llamadas["MPC"] >= 2 else {}     # el 1.er intento lo limita Yahoo
        return {} if t == "FISV" else {"country": "Ireland", "marketCap": 3.0, "sector": "Tech"}
    monkeypatch.setattr(tool, "_info", info)
    monkeypatch.setattr(tool.time, "sleep", lambda *_: None)
    meta = {t: {"t": "EQUITY", "s": "Energy", "i": None, "c": None, "mc": None} for t in ("MPC", "ACN", "FISV")}
    meta["SPY"] = {"t": "ETF", "s": None, "i": None, "c": None, "mc": None}
    left = tool.fill_gaps(meta, 20.0, pause=0, rounds=3)
    assert left == ["FISV"]                                                       # Yahoo no da país → se queda sin clasificar
    assert meta["MPC"]["c"] == "United States" and meta["ACN"]["c"] == "Ireland"
    assert meta["SPY"]["c"] is None                                               # los ETF no se tocan


# ───────────────────────── Riesgo de Portafolio (get_profiles) ─────────────────────────
def _profiles_app():
    import streamlit as st
    import pmgr.data as data
    from pmgr.insights import country_label
    ps = data.get_profiles(["MPC", "STX", "ACN", "SPY", "ZZZZ"])
    st.session_state["_p"] = {t: (p or {}).get("source") for t, p in ps.items()}
    st.session_state["_c"] = {t: country_label(p) for t, p in ps.items()}


def _sin_yahoo(monkeypatch, sp=None):
    import pmgr.data as data
    monkeypatch.setattr(data, "fetch_profiles", lambda tks: (_ for _ in ()).throw(RuntimeError("Yahoo bloqueado")))
    monkeypatch.setattr(data, "fetch_sp500_sectors", (lambda: sp) if sp is not None else (lambda: (_ for _ in ()).throw(RuntimeError("sin red"))))


def test_riesgo_sin_yahoo_usa_el_catalogo_para_el_pais(monkeypatch):
    _sin_yahoo(monkeypatch)
    at = AppTest.from_function(_profiles_app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    c, src = at.session_state["_c"], at.session_state["_p"]
    assert c["MPC"] == "Estados Unidos" and c["STX"] == "Singapur" and c["ACN"] == "Irlanda"
    assert src["MPC"] == "catalogo" and src["SPY"] == "conocido" and src["ZZZZ"] is None


def test_riesgo_con_yahoo_sin_pais_completa_con_el_catalogo(monkeypatch):
    import pmgr.data as data
    monkeypatch.setattr(data, "fetch_profiles", lambda tks: {t: {"name": t, "sector": "Technology", "industry": None, "country": None,
                                                                  "type": "EQUITY", "category": None} for t in tks})
    at = AppTest.from_function(_profiles_app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_c"]["STX"] == "Singapur" and at.session_state["_p"]["STX"] == "yahoo"


def test_riesgo_solo_con_sector_del_sp500_no_supone_pais(monkeypatch):
    import pmgr.catalog as catalog
    monkeypatch.setattr(catalog, "profile_of", lambda t: None)                    # fuera del catálogo: solo queda la tabla de Wikipedia
    _sin_yahoo(monkeypatch, sp={"MPC": "Energy", "STX": "Technology", "ACN": "Technology"})
    at = AppTest.from_function(_profiles_app, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["_p"]["STX"] == "sp500" and at.session_state["_c"]["STX"] is None   # antes se suponía «Estados Unidos»
