"""P&L total sobre aportaciones netas (pmgr/pnl.py). Todos los números esperados están calculados A MANO (en los
comentarios va la cuenta). Datos sintéticos: sin internet."""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from pmgr import engine as E
from pmgr import insights as I
from pmgr import pnl as P


def T(rows):
    """DataFrame de transacciones como lo entrega adjusted_transactions_df()."""
    with_mxn = any(len(r) > 5 for r in rows)
    rows = [tuple(r) + (None,) * (6 - len(r)) if with_mxn else tuple(r) for r in rows]
    df = pd.DataFrame(rows, columns=["Date", "Ticker", "Type", "Shares", "Price"] + (["MXN"] if with_mxn else []))
    df["Date"] = pd.to_datetime(df["Date"])
    df["Notes"] = ""
    return df


def FX(**by_date):
    """Serie USD/MXN diaria: FX(a='2026-01-01:20', ...) no; se arma con pares fecha → TC."""
    return pd.Series(by_date.values(), index=pd.to_datetime(list(by_date.keys())), dtype=float)


# ─────────────────────────────────────────────────────────────
# El ejemplo del plan: el dinero reciclado en un rebalanceo ya no cuenta varias veces
# ─────────────────────────────────────────────────────────────
# depósito 1,000 (= 20,000 MXN) · compra 10 a 90 (900) · venta 5 a 100 (500) · recompra 5 a 95 (475) · dividendo 2
# hoy las 10 acciones valen 110 → posiciones 1,100
# efectivo = 1000 + 2 + 500 − 900 − 475 = 127 → valor = 1,227 → P&L = 227 → 227 / 1,000 = 22.7 %
# fórmula anterior: realizado (100−90)·5 = 50; costo promedio tras la recompra (5·90 + 5·95)/10 = 92.5 → costo abierto 925;
#   P&L = (1,100 − 925) + 50 + 2 = 227 (el MISMO dólar), pero sobre 925 + 450 (costo de lo vendido) = 1,375 → 16.51 %
BASE = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0),
        ("2026-01-05", "AAA", "BUY", 10, 90.0, None),
        ("2026-02-02", "AAA", "SELL", 5, 100.0, None),
        ("2026-02-02", "AAA", "BUY", 5, 95.0, None),
        ("2026-03-02", "AAA", "DIVIDEND", 0, 2.0, None)]


def _base(**kw):
    return P.compute_pnl(T(BASE), 1100.0, as_of=date(2027, 1, 2), **kw)


def test_ejemplo_a_mano_usd():
    r = _base()
    assert r["cash"] == pytest.approx(127.0)
    assert r["value"] == pytest.approx(1227.0)
    assert r["net_usd"] == pytest.approx(1000.0)
    assert r["pnl_usd"] == pytest.approx(227.0)
    assert r["pct_usd"] == pytest.approx(0.227)
    assert not r["estimated"] and r["n_estimated"] == 0


def test_formula_anterior_daba_menos_por_contar_dos_veces_lo_reciclado():
    r = _base()
    led = P.walk_ledger(T(BASE))
    leg = P.legacy_numbers(1100.0, led["cost_open"], led["realized"], led["dividends"], led["cost_sold"])
    assert led["cost_open"] == pytest.approx(925.0) and led["cost_sold"] == pytest.approx(450.0)
    assert leg["pnl"] == pytest.approx(227.0)
    assert leg["base"] == pytest.approx(1375.0) and leg["pct"] == pytest.approx(227 / 1375)
    rc = P.reconcile(r, leg)
    assert not rc["unexplained"] and rc["other"] == pytest.approx(0.0, abs=1e-9)
    assert rc["new_pnl"] == pytest.approx(rc["legacy_pnl"])      # mismo P&L en dólares; solo cambia la base


def test_mxn_a_mano_y_suma_exacta():
    # hoy 22: valor 1,227 × 22 = 26,994 − aportado 20,000 = 6,994 → 34.97 %
    # por acciones = 227 × 22 = 4,994 · cambiaria = 1,000 × 22 − 20,000 = 2,000 → 4,994 + 2,000 = 6,994
    r = _base(fx_now=22.0)
    assert r["value_mxn"] == pytest.approx(26994.0)
    assert r["net_mxn"] == pytest.approx(20000.0)
    assert r["pnl_mxn"] == pytest.approx(6994.0)
    assert r["pct_mxn"] == pytest.approx(0.3497)
    assert r["mxn_by_stocks"] == pytest.approx(4994.0)
    assert r["mxn_by_currency"] == pytest.approx(2000.0)
    assert r["mxn_by_stocks"] + r["mxn_by_currency"] == pytest.approx(r["pnl_mxn"], abs=1e-9)


def test_retiro_reduce_el_aportado_neto():
    # depósito 1,000 (20,000 MXN) · compra 5 a 100 (500) · retiro 200 (4,400 MXN) → neto 800 USD / 15,600 MXN
    # efectivo = 1,000 − 500 − 200 = 300 · posiciones 5 × 110 = 550 → valor 850 → P&L = 850 − 800 = 50 → 6.25 %
    # MXN (hoy 22): 850 × 22 = 18,700 − 15,600 = 3,100 · por acciones 50 × 22 = 1,100 · cambiaria 800 × 22 − 15,600 = 2,000
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-01-05", "AAA", "BUY", 5, 100.0),
            ("2026-03-10", "CASH", "WITHDRAW", 0, 200.0, 4400.0)]
    r = P.compute_pnl(T(rows), 550.0, fx_now=22.0, as_of=date(2027, 1, 2))
    assert r["net_usd"] == pytest.approx(800.0) and r["net_mxn"] == pytest.approx(15600.0)
    assert r["cash"] == pytest.approx(300.0) and r["n_estimated"] == 0
    assert r["pnl_usd"] == pytest.approx(50.0) and r["pct_usd"] == pytest.approx(0.0625)
    assert r["pnl_mxn"] == pytest.approx(3100.0)
    assert r["mxn_by_stocks"] == pytest.approx(1100.0) and r["mxn_by_currency"] == pytest.approx(2000.0)


def test_retiro_sin_fondos_genera_deposito_estimado():
    # depósito 1,000; compra 10 a 90 (900) → efectivo 100; retiro de 300 el 03/10 → faltan 200 → depósito estimado de 200
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0),
            ("2026-01-05", "AAA", "BUY", 10, 90.0, None),
            ("2026-03-10", "CASH", "WITHDRAW", 0, 300.0, 6600.0)]
    r = P.compute_pnl(T(rows), 1000.0, fx_now=22.0, fx_series=FX(**{"2026-01-01": 20.0, "2026-03-09": 22.0}),
                      as_of=date(2026, 12, 31))
    assert r["n_estimated"] == 1 and r["estimated_total_usd"] == pytest.approx(200.0)
    assert r["net_usd"] == pytest.approx(1000 + 200 - 300)
    assert r["cash"] == pytest.approx(0.0, abs=1e-9)
    assert r["pnl_usd"] == pytest.approx(1000 + 0 - 900)         # posiciones 1,000 − compra 900 = +100


def test_sin_mxn_no_se_rellena_con_el_tc_de_hoy():
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, None)] + BASE[1:]
    r = P.compute_pnl(T(rows), 1100.0, fx_now=22.0, as_of=date(2027, 1, 2))
    assert r["pnl_usd"] == pytest.approx(227.0)                  # USD sí se mide
    assert r["pnl_mxn"] is None and r["pct_mxn"] is None and r["net_mxn"] is None
    assert r["xirr_mxn"] is None and r["xirr_usd"] is not None
    assert len(r["mxn_missing"]) == 1 and "pesos" in r["mxn_reason"]


def test_mxn_en_cero_cuenta_como_no_capturado():
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 0.0)] + BASE[1:]
    assert P.compute_pnl(T(rows), 1100.0, fx_now=22.0, as_of=date(2027, 1, 2))["pnl_mxn"] is None


def test_sin_tc_de_hoy_el_pnl_en_pesos_no_se_inventa():
    r = _base(fx_now=None)
    assert r["pnl_usd"] == pytest.approx(227.0) and r["pnl_mxn"] is None and r["value_mxn"] is None


def test_aportado_neto_cero_o_negativo_muestra_guion():
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 100.0, 2000.0), ("2026-02-02", "CASH", "WITHDRAW", 0, 100.0, 2000.0)]
    r = P.compute_pnl(T(rows), 0.0, fx_now=20.0, as_of=date(2026, 6, 1))
    assert r["pnl_usd"] is None and r["pct_usd"] is None and r["pnl_mxn"] is None
    assert "cero o negativo" in r["reason"]


def test_sin_depositos_ni_compras_explica_por_que():
    # posiciones armadas solo con ajustes del broker: no hay dinero aportado que medir
    rows = [("2026-01-02", "AAA", "ADJUSTMENT", 10, 100.0)]
    r = P.compute_pnl(T(rows), 1200.0, fx_now=20.0, as_of=date(2026, 6, 1))
    assert r["pct_usd"] is None and r["contribs"] == [] and "ajustes del broker" in r["reason"]
    assert r["flags"] and r["flags"][0][0] == "warn"


def test_efectivo_negativo_avisa_en_vez_de_mostrar_un_porcentaje():
    # el usuario corrigió el depósito estimado a 500 pero compró 1,000: el efectivo calculado sale −500
    rows = [("2026-01-05", "AAA", "BUY", 10, 100.0)]
    r = P.compute_pnl(T(rows), 1000.0, as_of=date(2026, 6, 1), est_override=[{"date": "2026-01-05", "usd": 500.0, "mxn": 10000.0}])
    assert r["cash"] == pytest.approx(-500.0)
    assert r["pct_usd"] is None and "negativo" in r["reason"]


# ─────────────────────────────────────────────────────────────
# estimación de depósitos
# ─────────────────────────────────────────────────────────────
def test_estimacion_primera_compra_con_el_tc_de_ese_dia():
    # sin DEPOSIT: comprar 10 a 100 el 05/01 → falta 1,000 → depósito estimado de 1,000 con el TC del 05/01 (20) = 20,000 MXN
    fx = FX(**{"2026-01-02": 19.0, "2026-01-05": 20.0, "2026-01-06": 21.0})
    r = P.compute_pnl(T([("2026-01-05", "AAA", "BUY", 10, 100.0)]), 1100.0, fx_now=22.0, fx_series=fx,
                      as_of=date(2026, 12, 31))
    (c,) = r["contribs"]
    assert c["estimated"] and c["usd"] == pytest.approx(1000.0) and c["mxn"] == pytest.approx(20000.0)
    assert r["net_usd"] == pytest.approx(1000.0) and r["pnl_usd"] == pytest.approx(100.0)
    assert r["pct_usd"] == pytest.approx(0.10) and r["estimated"]
    assert any("ESTIMADOS" in t for _, t in r["flags"])
    aviso = next(t for _, t in r["flags"] if "ESTIMADOS" in t)
    assert "Portfolio → Aportaciones" in aviso and "Tu dinero" not in aviso      # esa pantalla ya no existe en Performance


def test_estimacion_primero_las_ventas_del_mismo_dia():
    # rebalanceo en un día: la compra aparece ANTES que la venta en el log, pero la venta la financia
    # 05/01 compra A 1,000 (falta 1,000 → depósito) · 10/02: compra B 500 listada antes de vender A por 500 → NO hay depósito nuevo
    rows = [("2026-01-05", "AAA", "BUY", 10, 100.0),
            ("2026-02-10", "BBB", "BUY", 5, 100.0),
            ("2026-02-10", "AAA", "SELL", 5, 100.0)]
    r = P.compute_pnl(T(rows), 500.0, as_of=date(2026, 12, 31))
    assert r["n_estimated"] == 1 and r["net_usd"] == pytest.approx(1000.0)
    assert r["cash"] == pytest.approx(0.0, abs=1e-9)


def test_estimacion_cuenta_ventas_y_dividendos_anteriores():
    # 1) compra 1,000 → depósito 1,000 · 2) venta 5 a 120 = 600 y dividendo 50 → efectivo 650
    # 3) compra de 700 → falta 700 − 650 = 50 → segundo depósito estimado de 50
    rows = [("2026-01-05", "AAA", "BUY", 10, 100.0), ("2026-02-02", "AAA", "SELL", 5, 120.0),
            ("2026-02-03", "AAA", "DIVIDEND", 0, 50.0), ("2026-03-02", "BBB", "BUY", 7, 100.0)]
    r = P.compute_pnl(T(rows), 0.0, as_of=date(2026, 12, 31))
    assert [round(c["usd"], 2) for c in r["contribs"]] == [1000.0, 50.0]


def test_estimacion_respeta_depositos_reales_y_solo_estima_el_faltante():
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 600.0, 12000.0), ("2026-01-05", "AAA", "BUY", 10, 100.0)]
    r = P.compute_pnl(T(rows), 1000.0, as_of=date(2026, 12, 31))
    assert r["n_estimated"] == 1 and r["estimated_total_usd"] == pytest.approx(400.0)
    assert r["net_usd"] == pytest.approx(1000.0)


def test_redondeo_de_centavos_no_genera_depositos_falsos():
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-01-05", "AAA", "BUY", 10, 100.0),
            ("2026-02-02", "AAA", "SELL", 5, 100.0), ("2026-02-02", "BBB", "BUY", 5, 100.06)]   # faltan 0.30 USD
    r = P.compute_pnl(T(rows), 1000.0, as_of=date(2026, 12, 31))
    assert r["n_estimated"] == 0


def test_correccion_del_usuario_reemplaza_la_estimacion():
    rows = [("2026-01-05", "AAA", "BUY", 10, 100.0)]
    r = P.compute_pnl(T(rows), 1100.0, fx_now=22.0, as_of=date(2026, 12, 31),
                      est_override=[{"date": "2026-01-05", "usd": 1000.0, "mxn": 19500.0}])
    assert r["net_mxn"] == pytest.approx(19500.0)
    # P&L MXN = 1,100 × 22 − 19,500 = 4,700 · por acciones 100 × 22 = 2,200 · cambiaria 1,000 × 22 − 19,500 = 2,500
    assert r["pnl_mxn"] == pytest.approx(4700.0)
    assert r["mxn_by_stocks"] == pytest.approx(2200.0) and r["mxn_by_currency"] == pytest.approx(2500.0)
    assert any(c["edited"] for c in r["contribs"])


def test_el_pnl_en_dolares_no_depende_de_cuanto_se_estime():
    rows = [("2026-01-05", "AAA", "BUY", 10, 100.0)]
    a = P.compute_pnl(T(rows), 1100.0, as_of=date(2026, 12, 31))
    b = P.compute_pnl(T(rows), 1100.0, as_of=date(2026, 12, 31),
                      est_override=[{"date": "2026-01-05", "usd": 5000.0, "mxn": None}])
    assert a["pnl_usd"] == pytest.approx(100.0) and b["pnl_usd"] == pytest.approx(100.0)
    assert a["pct_usd"] != b["pct_usd"]


# ─────────────────────────────────────────────────────────────
# venta de más, ajustes, dividendos
# ─────────────────────────────────────────────────────────────
def test_venta_de_mas_no_cuenta_como_efectivo():
    # depósito 1,000 · compra 1 a 100 · venta de 2 a 120: solo 1 título existía → entran 120, no 240
    # efectivo = 1,000 − 100 + 120 = 1,020; posiciones 0 → valor 1,020 → P&L = 20
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-01-05", "AAA", "BUY", 1, 100.0),
            ("2026-02-05", "AAA", "SELL", 2, 120.0)]
    r = P.compute_pnl(T(rows), 0.0, as_of=date(2026, 12, 31))
    assert r["cash"] == pytest.approx(1020.0) and r["pnl_usd"] == pytest.approx(20.0)
    (o,) = r["oversold"]
    assert o["ticker"] == "AAA" and o["excess_shares"] == pytest.approx(1.0) and o["excess_usd"] == pytest.approx(120.0)
    assert any("Venta de más" in t for _, t in r["flags"])
    leg = P.legacy_numbers(0.0, 0.0, 20.0, 0.0, 100.0)        # realizado (120 − 100) · 1 = 20: la fórmula anterior ya lo limitaba
    assert not P.reconcile(r, leg)["unexplained"]


def test_venta_de_mas_por_redondeo_no_se_avisa():
    # el broker redondea a 8 decimales: 3.3e-07 títulos de más (≈ 0.00001 USD) no es una venta de más real
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-01-05", "AAA", "BUY", 1, 100.0),
            ("2026-02-05", "AAA", "SELL", 1.00000033, 120.0)]
    assert P.compute_pnl(T(rows), 0.0, as_of=date(2026, 12, 31))["oversold"] == []


def test_ajuste_del_broker_no_mueve_efectivo_y_la_conciliacion_lo_explica():
    # depósito 1,000 · compra 10 a 100 · ADJUSTMENT: el broker dice 12 títulos a costo 90 (+80 de efecto: 12·90 − 10·100)
    # hoy a 100 → posiciones 1,200 · efectivo 0 → P&L nuevo = 200; fórmula anterior: (1,200 − 12·90) = 120 → diferencia 80
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-01-05", "AAA", "BUY", 10, 100.0),
            ("2026-02-01", "AAA", "ADJUSTMENT", 12, 90.0)]
    r = P.compute_pnl(T(rows), 1200.0, as_of=date(2026, 12, 31))
    assert r["cash"] == pytest.approx(0.0) and r["pnl_usd"] == pytest.approx(200.0)
    assert r["adj_effect"] == pytest.approx(80.0)
    leg = P.legacy_numbers(1200.0, 12 * 90.0, 0.0, 0.0, 0.0)
    assert leg["pnl"] == pytest.approx(120.0)
    rc = P.reconcile(r, leg)
    assert dict((n, v) for n, v, _ in rc["lines"])["Ajustes del broker (ADJUSTMENT)"] == pytest.approx(80.0)
    assert rc["other"] == pytest.approx(0.0, abs=1e-9) and not rc["unexplained"]


def test_dividendos_suman_efectivo_y_estan_en_ambas_formulas():
    r = _base()
    assert r["dividends"] == pytest.approx(2.0)
    leg = P.legacy_numbers(1100.0, 925.0, 50.0, 2.0, 450.0)
    assert dict((n, v) for n, v, _ in P.reconcile(r, leg)["lines"])["Dividendos"] == 0.0


def test_faltan_precios_se_avisa():
    r = P.compute_pnl(T(BASE), 900.0, as_of=date(2027, 1, 2), missing_prices=["ZZZ"])
    assert any("ZZZ" in t for _, t in r["flags"])


# ─────────────────────────────────────────────────────────────
# XIRR
# ─────────────────────────────────────────────────────────────
def test_xirr_un_solo_deposito_un_anio_exacto():
    # −1,000 el 01/01/2025 → +1,100 el 01/01/2026 (365 días) = 10 % anual y 10 % del periodo
    x = P.xirr([(date(2025, 1, 1), -1000.0), (date(2026, 1, 1), 1100.0)])
    assert x == pytest.approx(0.10, abs=1e-9)


def test_xirr_dos_depositos():
    # −1,000 (t0), −1,000 (t0 + 365), +2,310 (t0 + 730): con x = 1 + r → 1000x² + 1000x = 2310 → x = 1.1 → 10 %
    x = P.xirr([(date(2025, 1, 1), -1000.0), (date(2026, 1, 1), -1000.0), (date(2027, 1, 1), 2310.0)])
    assert x == pytest.approx(0.10, abs=1e-9)


def test_xirr_retiro_es_flujo_positivo():
    # −1,000 (t0) · +500 retiro (t0 + 365) · +660 final (t0 + 730): 1000x² = 500x + 660 → x = 1.1 (1210 = 550 + 660) → 10 %
    x = P.xirr([(date(2025, 1, 1), -1000.0), (date(2026, 1, 1), 500.0), (date(2027, 1, 1), 660.0)])
    assert x == pytest.approx(0.10, abs=1e-9)


def test_xirr_menos_de_un_anio_exagera_y_se_avisa():
    # +5 % en 182 días: anualizada = 1.05^(365/182) − 1 ≈ 10.3 % (casi el doble) · del periodo = 5 %
    rows = [("2026-01-01", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-01-01", "AAA", "BUY", 10, 100.0, None)]
    r = P.compute_pnl(T(rows), 1050.0, as_of=date(2026, 7, 2))      # sin efectivo: valor = posiciones = 1,050
    assert r["days"] == 182 and r["short_period"]
    assert r["xirr_usd"]["period"] == pytest.approx(0.05, abs=1e-9)
    assert r["xirr_usd"]["annual"] == pytest.approx(1.05 ** (365 / 182) - 1, abs=1e-9)
    assert r["xirr_usd"]["annual"] > 0.10
    assert any("exagera" in t for _, t in r["flags"])


def test_xirr_en_pesos_incluye_el_tipo_de_cambio():
    # 1,000 USD = 20,000 MXN el 01/01/2025; un año después valen 1,000 USD pero el TC es 22 → +10 % en pesos, 0 % en dólares
    rows = [("2025-01-01", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2025-01-01", "AAA", "BUY", 10, 100.0, None)]
    r = P.compute_pnl(T(rows), 1000.0, fx_now=22.0, as_of=date(2026, 1, 1))
    assert r["xirr_usd"]["annual"] == pytest.approx(0.0, abs=1e-9)
    assert r["xirr_mxn"]["annual"] == pytest.approx(0.10, abs=1e-9)
    assert not r["short_period"]


def test_xirr_sin_flujos_validos():
    assert P.xirr([(date(2026, 1, 1), -100.0)]) is None
    assert P.xirr([(date(2026, 1, 1), -100.0), (date(2026, 1, 1), 110.0)]) is None     # mismo día


# ─────────────────────────────────────────────────────────────
# comparación con el broker
# ─────────────────────────────────────────────────────────────
def test_comparar_con_el_broker():
    c = P.compare_broker(1844.06, 1844.06, 1837.0)
    assert c["diff"] == pytest.approx(7.06) and c["pct"] == pytest.approx(7.06 / 1837.0)
    assert c["swing"] == pytest.approx(9.2203) and c["within_prices"]
    assert not P.compare_broker(1900.0, 1900.0, 1837.0)["within_prices"]


# ─────────────────────────────────────────────────────────────
# datos: portafolios guardados, MXN en el log, conservar la nota «estimado»
# ─────────────────────────────────────────────────────────────
def test_portafolios_viejos_sin_mxn_siguen_cargando(monkeypatch):
    monkeypatch.setattr(st, "session_state", {"transactions": [
        {"Ticker": "AAA", "Type": "BUY", "Shares": 1, "Price": 10.0, "Date": "2026-01-05", "Notes": ""},
        {"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0, "Price": 50.0, "Date": "2026-01-02", "Notes": ""}]})
    df = E.transactions_df()
    assert "MXN" not in df.columns and len(df) == 2
    r = P.compute_pnl(df, 12.0, as_of=date(2026, 6, 1))
    assert r["net_usd"] == pytest.approx(50.0) and r["pnl_mxn"] is None
    assert r["mxn_missing"] and r["pnl_usd"] == pytest.approx(12.0 + 40.0 - 50.0)


def test_mxn_viaja_en_el_log_y_se_lee(monkeypatch):
    monkeypatch.setattr(st, "session_state", {"transactions": [
        {"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0, "Price": 50.0, "Date": "2026-01-02", "Notes": "", "MXN": 1000.0},
        {"Ticker": "AAA", "Type": "BUY", "Shares": 1, "Price": 10.0, "Date": "2026-01-05", "Notes": ""}]})
    df = E.transactions_df()
    assert df["MXN"].iloc[0] == 1000.0 and math.isnan(df["MXN"].iloc[1])
    r = P.compute_pnl(df, 12.0, fx_now=21.0, as_of=date(2026, 6, 1))
    assert r["net_mxn"] == pytest.approx(1000.0)


def test_guardar_estimados_como_reales_conserva_la_nota_y_el_mxn(monkeypatch):
    from pmgr.pages import pnl_panel
    log = [{"Ticker": "AAA", "Type": "BUY", "Shares": 10, "Price": 100.0, "Date": "2026-01-05", "Notes": ""}]
    monkeypatch.setattr(st, "session_state", {"transactions": log})
    monkeypatch.setattr(pnl_panel, "_push_undo", lambda what: st.session_state.__setitem__("_undo", what))
    r = P.compute_pnl(E.transactions_df(), 1100.0, fx_series=FX(**{"2026-01-01": 20.0}), as_of=date(2026, 12, 31))
    pnl_panel._save_estimates_as_real(r)
    saved = st.session_state["transactions"]
    dep = [t for t in saved if t["Type"] == "DEPOSIT"]
    assert len(saved) == 2 and len(dep) == 1
    assert dep[0]["Notes"] == "estimado" and dep[0]["Price"] == 1000.0 and dep[0]["MXN"] == 20000.0
    assert dep[0]["Ticker"] == "CASH" and dep[0]["Shares"] == 0.0 and dep[0]["Date"] == "2026-01-05"
    assert st.session_state["_undo"] == "guardar depósitos estimados"
    # ya guardados, el recorrido no estima nada más y los marca como «guardado · estimado»
    r2 = P.compute_pnl(E.transactions_df(), 1100.0, fx_now=22.0, as_of=date(2026, 12, 31))
    assert r2["n_estimated"] == 0 and r2["contribs"][0]["saved_estimate"]
    assert r2["pnl_usd"] == pytest.approx(r["pnl_usd"]) and r2["net_mxn"] == pytest.approx(20000.0)


def test_csv_con_mxn_ida_y_vuelta():
    from pmgr.pages.editor import csv_to_transactions, transactions_to_csv
    log = [{"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0, "Price": 50.0, "Date": "2026-01-02", "Notes": "estimado", "MXN": 1000.0},
           {"Ticker": "AAA", "Type": "BUY", "Shares": 1, "Price": 10.0, "Date": "2026-01-05", "Notes": ""}]
    rows, errs = csv_to_transactions(transactions_to_csv(log).encode())
    assert not errs and rows[0]["MXN"] == 1000.0 and "MXN" not in rows[1]
    # sin MXN en ningún renglón el CSV es idéntico al de antes (6 columnas)
    assert transactions_to_csv(log[1:]).splitlines()[0] == "Ticker,Type,Shares,Price,Date,Notes"


# ─────────────────────────────────────────────────────────────
# lo que NO debe cambiar: TWR, retorno mensual, año del calendario, retorno del período y anualizado (el «27.7 %»)
# ─────────────────────────────────────────────────────────────
def _serie_sintetica():
    idx = pd.bdate_range("2025-11-03", "2026-12-30")
    n = len(idx)
    a = 100 * np.cumprod(1 + 0.0007 + 0.01 * np.sin(np.arange(n) / 7.0))
    b = 50 * np.cumprod(1 + 0.0004 + 0.012 * np.cos(np.arange(n) / 5.0))
    return pd.DataFrame({"AAA": a, "BBB": b}, index=idx)


def _txns_sinteticas(con_depositos: bool):
    rows = [("2025-11-03", "AAA", "BUY", 5, 100.0), ("2025-11-03", "BBB", "BUY", 10, 50.0),
            ("2026-03-02", "AAA", "SELL", 2, 130.0), ("2026-03-02", "BBB", "BUY", 6, 55.0),
            ("2026-08-03", "BBB", "SELL", 4, 60.0), ("2026-08-03", "AAA", "BUY", 1, 140.0)]
    if con_depositos:
        rows += [("2025-11-01", "CASH", "DEPOSIT", 0, 5000.0), ("2026-03-01", "CASH", "WITHDRAW", 0, 100.0),
                 ("2026-05-04", "CASH", "DEPOSIT", 0, 777.0)]
    df = pd.DataFrame(rows, columns=["Date", "Ticker", "Type", "Shares", "Price"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["Notes"] = ""
    return df


def _tres_cifras(txns):
    from pmgr.pages.dash_widgets import _compound, monthly_returns
    px = _serie_sintetica()
    twr = E.build_twr_series(txns, px)
    year = _compound(monthly_returns(twr)[2026].values())
    m = E.compute_performance_metrics(twr.pct_change().dropna())
    return year, m["Retorno Período"], m["Retorno Anualizado"], twr


# Cifras fijadas con el código ANTERIOR a este cambio (git HEAD 46454ae): deben salir idénticas ahora.
GOLD_YEAR, GOLD_PERIOD, GOLD_ANN = 0.10452602721881865, 0.15386120016805305, 0.12684256575851438


def test_las_tres_cifras_del_rendimiento_no_cambian_y_ignoran_depositos():
    y0, p0, a0, twr0 = _tres_cifras(_txns_sinteticas(False))
    y1, p1, a1, twr1 = _tres_cifras(_txns_sinteticas(True))
    # depósitos y retiros NO tocan el TWR (ni el calendario mensual): idéntico con y sin ellos
    pd.testing.assert_series_equal(twr0, twr1)
    assert (y0, p0, a0) == (y1, p1, a1)
    # valores fijados (calculados con el código de antes de este cambio)
    assert y0 == pytest.approx(GOLD_YEAR, abs=1e-12)
    assert p0 == pytest.approx(GOLD_PERIOD, abs=1e-12)
    assert a0 == pytest.approx(GOLD_ANN, abs=1e-12)


# ─────────────────────────────────────────────────────────────
# integración: la barra de arriba y el Dashboard usan LA MISMA función · modo privado
# ─────────────────────────────────────────────────────────────
def _sin_red(monkeypatch, fx_hoy=22.0):
    import pmgr.data as D
    monkeypatch.setattr(D, "fetch_fx_history", lambda a, b: pd.Series(dtype=float))
    monkeypatch.setattr(D, "fx_now", lambda: fx_hoy)


def test_portfolio_totals_usa_la_misma_funcion(monkeypatch):
    _sin_red(monkeypatch)
    log = [{"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0, "Price": 1000.0, "Date": "2026-01-02", "Notes": "", "MXN": 20000.0},
           {"Ticker": "AAA", "Type": "BUY", "Shares": 10, "Price": 90.0, "Date": "2026-01-05", "Notes": ""},
           {"Ticker": "AAA", "Type": "SELL", "Shares": 5, "Price": 100.0, "Date": "2026-02-02", "Notes": ""},
           {"Ticker": "AAA", "Type": "BUY", "Shares": 5, "Price": 95.0, "Date": "2026-02-02", "Notes": ""},
           {"Ticker": "AAA", "Type": "DIVIDEND", "Shares": 0, "Price": 2.0, "Date": "2026-03-02", "Notes": ""}]
    monkeypatch.setattr(st, "session_state", {"transactions": log})
    adj = E.transactions_df()
    hdf = E.compute_positions(adj)
    tot = E.portfolio_totals(hdf, {"AAA": {"price": 110.0, "prev_close": 108.0}}, adj)
    assert tot["nav"] == pytest.approx(1100.0)                 # el valor de la barra sigue siendo el de las posiciones
    assert tot["total_pnl"] == pytest.approx(227.0) and tot["total_ret"] == pytest.approx(0.227)
    assert tot["day_usd"] == pytest.approx(20.0)
    assert tot["pnl"]["pnl_mxn"] == pytest.approx(6994.0)
    same = E.portfolio_pnl(1100.0, adj)
    assert same["pnl_usd"] == tot["pnl"]["pnl_usd"] and same["pct_usd"] == tot["pnl"]["pct_usd"]
    leg = E.legacy_pnl_numbers(1100.0, hdf, adj)               # la fórmula anterior, para conciliar
    assert leg["pnl"] == pytest.approx(227.0) and leg["pct"] == pytest.approx(227 / 1375)


def test_los_pesos_por_posicion_no_incluyen_el_efectivo(monkeypatch):
    # holdings_df (base de los pesos y del Rebalanceo) sigue saliendo solo de las posiciones
    _sin_red(monkeypatch)
    monkeypatch.setattr(st, "session_state", {"transactions": [
        {"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0, "Price": 5000.0, "Date": "2026-01-02", "Notes": ""},
        {"Ticker": "AAA", "Type": "BUY", "Shares": 10, "Price": 100.0, "Date": "2026-01-05", "Notes": ""}]})
    hdf = E.compute_positions(E.transactions_df())
    assert list(hdf["Ticker"]) == ["AAA"] and float(hdf["Shares"].iloc[0]) == 10
    tot = E.portfolio_totals(hdf, {"AAA": {"price": 100.0, "prev_close": 100.0}}, E.transactions_df())
    assert tot["nav"] == pytest.approx(1000.0) and tot["pnl"]["value"] == pytest.approx(5000.0)


def _capturar(monkeypatch, privado: bool):
    out = []
    for fn in ("markdown", "caption", "warning", "info"):
        monkeypatch.setattr(st, fn, lambda body, *a, **k: out.append(str(body)))
    monkeypatch.setattr(st, "session_state", {"private_mode": privado})
    return out


def _gemelo_simple():
    # el mismo depósito de 1,000 en un índice que pasa de 100 a 110 → el gemelo vale 1,100 (tú: 1,227)
    px = _bench({"2026-01-02": 100.0, "2027-01-02": 110.0})
    return I.benchmark_replica([(pd.Timestamp("2026-01-02"), 1000.0)], px, 1227.0)


def test_modo_privado_no_muestra_montos(monkeypatch):
    from pmgr.pages import attribution, pnl_panel
    out = _capturar(monkeypatch, True)
    r = P.compute_pnl(T(BASE), 1100.0, fx_now=22.0, as_of=date(2027, 1, 2))
    r["flags"].append(("warn", "Venta de más: 120.00 USD no cuentan; efectivo −500.00 MXN."))
    cmp = P.compare_twin(r, _gemelo_simple())
    pnl_panel.headline(pnl=r, cmp=cmp, currency="USD", bench="SPY")
    rows = attribution._twin_rows(r, cmp, "USD", True)
    txt = "\n".join(out) + "\n" + str(rows)
    for monto in ("1,227", "1,100", "1,000", "127", "227", "26,994", "6,994", "20,000", "120.00", "500.00"):
        assert monto not in txt, monto
    assert "+22.70%" in txt and "+12.70 pts" in txt            # el % y la diferencia en puntos sí se ven
    assert P.mask_amounts("faltan 1,234.56 USD y −500 MXN") == "faltan ••• y •••"


def test_formato_de_montos():
    from pmgr.theme import money
    assert money(1234) == "$1,234" and money(607, signed=True) == "+$607" and money(-38, signed=True) == "−$38"
    assert money(36889.4, "MXN") == "MX$36,889" and money(None) == "—" and money(-0.004, signed=True) == "$0"
    assert money(-12.345, signed=True, dec=2) == "−$12.35" and "$+" not in money(5, signed=True)


def test_md_safe_evita_que_dos_dolares_se_lean_como_formula():
    from pmgr.theme import md_safe, money
    t = md_safe(f"Aportado neto: {money(407)} (depósitos {money(407)} − retiros {money(0)})")
    assert t.count("\\$") == 3 and t.replace("\\$", "") .count("$") == 0
    assert md_safe("sin dinero") == "sin dinero"


def test_tarjetas_de_arriba_en_usd_y_en_mxn(monkeypatch):
    from pmgr.pages import pnl_panel
    # valor 1,227 · aportado 1,000 (20,000 MXN) · TC hoy 22 → 26,994 MXN · P&L 227 USD (22.70 %) · 6,994 MXN (34.97 %)
    # gemelo 1,100 → ventaja +127 USD = 127 × 22 = 2,794 MXN · +12.70 pts de P&L %
    r = P.compute_pnl(T(BASE), 1100.0, fx_now=22.0, as_of=date(2027, 1, 2))
    cmp = P.compare_twin(r, _gemelo_simple())
    out = _capturar(monkeypatch, False)
    pnl_panel.headline(pnl=r, cmp=cmp, currency="USD", bench="SPY")
    usd = "\n".join(out)
    for esperado in ("$1,227", "+$227", "+22.70%", "$1,000 aportados", "+$127", "+12.70 pts"):
        assert esperado in usd, esperado
    assert "$+" not in usd
    out.clear()
    pnl_panel.headline(pnl=r, cmp=cmp, currency="MXN", bench="SPY")
    mxn = "\n".join(out)
    for esperado in ("MX$26,994", "+MX$6,994", "+34.97%", "MX$20,000 aportados", "+MX$2,794"):
        assert esperado in mxn, esperado


def test_tabla_contra_el_indice_en_la_moneda_elegida():
    from pmgr.pages import attribution
    r = P.compute_pnl(T(BASE), 1100.0, fx_now=22.0, as_of=date(2027, 1, 2))
    cmp = P.compare_twin(r, _gemelo_simple())
    usd = {row[0]: row for row in attribution._twin_rows(r, cmp, "USD", False)}
    assert usd["Aportado neto"][1:3] == ["$1,000", "$1,000"]
    assert usd["Valor hoy"][1] == "$1,227" and usd["Valor hoy"][2] == "$1,100" and usd["Valor hoy"][3][0] == "+$127"
    assert usd["P&L"][1] == "+$227" and usd["P&L"][2] == "+$100"
    assert usd["P&L %"][1] == "+22.70%" and usd["P&L %"][2] == "+10.00%" and usd["P&L %"][3][0] == "+12.70 pts"
    mxn = {row[0]: row for row in attribution._twin_rows(r, cmp, "MXN", False)}
    assert mxn["Valor hoy"][1] == "MX$26,994" and mxn["Valor hoy"][2] == "MX$24,200"
    # sin gemelo: todo «—», nunca un número inventado
    vacio = {row[0]: row for row in attribution._twin_rows(r, P.compare_twin(r, None), "USD", False)}
    assert vacio["Valor hoy"][2] == "—" and vacio["P&L %"][2] == "—"


# ─────────────────────────────────────────────────────────────
# Portafolio GEMELO: cada depósito compra el índice, cada retiro lo vende (insights.benchmark_replica)
# ─────────────────────────────────────────────────────────────

def _bench(prices: dict) -> pd.Series:
    return pd.Series(list(prices.values()), index=pd.to_datetime(list(prices.keys())), dtype=float)


# depósito 1,000 con el índice en 100 → 10 unidades · depósito 500 en 125 → 4 · retiro 300 en 150 → −2
# unidades 12 · el índice termina en 160 → gemelo 1,920 · aportado neto 1,200 · P&L 720 → 60 %
PRICES = _bench({"2026-01-02": 100.0, "2026-02-02": 125.0, "2026-03-02": 150.0, "2026-04-01": 160.0})
FLOWS = [("2026-01-02", 1000.0), ("2026-02-02", 500.0), ("2026-03-02", -300.0)]
TWIN_TX = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0), ("2026-02-02", "CASH", "DEPOSIT", 0, 500.0),
           ("2026-03-02", "CASH", "WITHDRAW", 0, 300.0)]


def test_gemelo_ejemplo_del_plan():
    t = I.benchmark_replica([(pd.Timestamp(d), a) for d, a in FLOWS], PRICES, end_value=0.0)
    assert t["units"] == pytest.approx(12.0)
    assert t["bench_value"] == pytest.approx(1920.0)
    assert t["net"] == pytest.approx(1200.0)
    assert t["bench_pnl"] == pytest.approx(720.0)
    assert t["bench_pnl"] / t["net"] == pytest.approx(0.60)
    assert not t["negative"]


def test_gemelo_usa_los_mismos_depositos_que_pnl_y_la_tabla_cuadra():
    res = P.compute_pnl(T(TWIN_TX), 0.0, as_of=date(2026, 4, 1))      # 0 posiciones, efectivo 1,200
    assert res["net_usd"] == pytest.approx(1200.0) and res["value"] == pytest.approx(1200.0)
    px = pd.DataFrame({"SPY": PRICES})
    oc = I.opportunity_cost(T(TWIN_TX), px, "SPY", None, contribs=res["contribs"], my_value=res["value"])
    tw = oc["twin_bench"]
    assert tw["bench_value"] == pytest.approx(1920.0)
    cmp = P.compare_twin(res, tw)
    assert cmp["twin"]["value"] == pytest.approx(1920.0)
    assert cmp["twin"]["pnl"] == pytest.approx(720.0) and cmp["twin"]["pct"] == pytest.approx(0.60)
    assert cmp["mine"]["pnl"] == pytest.approx(0.0)                    # sin compras: tu efectivo vale lo aportado
    assert cmp["diff"]["value"] == pytest.approx(1200.0 - 1920.0)
    assert cmp["diff"]["pct"] == pytest.approx(-0.60)


def test_gemelo_ignora_compras_ventas_y_rebalanceos():
    base = TWIN_TX + [("2026-01-05", "AAA", "BUY", 5, 100.0)]
    reb = base + [("2026-02-10", "AAA", "SELL", 2, 130.0), ("2026-02-10", "BBB", "BUY", 3, 80.0),
                  ("2026-03-10", "BBB", "SELL", 1, 90.0)]
    px = pd.DataFrame({"SPY": PRICES})
    out = []
    for rows in (base, reb):
        df = T(rows)
        res = P.compute_pnl(df, 500.0, as_of=date(2026, 4, 1))
        out.append(I.opportunity_cost(df, px, "SPY", None, contribs=res["contribs"], my_value=res["value"])["twin_bench"])
    assert out[0]["bench_value"] == pytest.approx(out[1]["bench_value"]) == pytest.approx(1920.0)


def test_gemelo_con_depositos_estimados():
    # no hay depósitos: la compra de 500 a 100 es un depósito ESTIMADO de 500 ese día → 5 unidades · hoy 160 → 800
    df = T([("2026-01-02", "AAA", "BUY", 5, 100.0)])
    res = P.compute_pnl(df, 600.0, as_of=date(2026, 4, 1))
    assert res["estimated"] and res["net_usd"] == pytest.approx(500.0)
    tw = I.opportunity_cost(df, pd.DataFrame({"SPY": PRICES}), "SPY", None, contribs=res["contribs"],
                            my_value=res["value"])["twin_bench"]
    assert tw["bench_value"] == pytest.approx(800.0) and tw["net"] == pytest.approx(500.0)


def test_gemelo_compra_el_siguiente_dia_habil():
    # sábado 2026-01-03 → el primer cierre en o después es el lunes 2026-01-05 (110): 1,100 / 110 = 10 unidades
    px = _bench({"2026-01-02": 100.0, "2026-01-05": 110.0, "2026-01-06": 121.0})
    t = I.benchmark_replica([(pd.Timestamp("2026-01-03"), 1100.0)], px, 0.0)
    assert t["units"] == pytest.approx(10.0) and t["bench_value"] == pytest.approx(1210.0)


def test_gemelo_en_negativo_no_se_muestra():
    # depósito 100 con el índice en 100 (1 unidad) y retiro de 500 con el índice en 125 (−4): vende de más
    px = _bench({"2026-01-02": 100.0, "2026-02-02": 125.0, "2026-04-01": 160.0})
    t = I.benchmark_replica([(pd.Timestamp("2026-01-02"), 100.0), (pd.Timestamp("2026-02-02"), -500.0)], px, 0.0)
    assert t["negative"] and t["bench_value"] < 0
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 100.0), ("2026-01-05", "AAA", "BUY", 1, 50.0),
            ("2026-02-02", "CASH", "WITHDRAW", 0, 500.0)]
    res = P.compute_pnl(T(rows), 0.0, as_of=date(2026, 4, 1))
    c = P.compare_twin(res, t)
    assert c["twin"] is None and "negativo" in c["twin_reason"]


def test_gemelo_sin_precios_y_sin_depositos():
    res = P.compute_pnl(T(TWIN_TX), 0.0, as_of=date(2026, 4, 1))
    assert P.compare_twin(res, None)["twin"] is None and P.compare_twin(res, None)["twin_reason"]
    adj = P.compute_pnl(T([("2026-01-02", "AAA", "ADJUSTMENT", 3, 10.0)]), 30.0, as_of=date(2026, 4, 1))
    c = P.compare_twin(adj, None)
    assert c["mine"] is None and c["twin"] is None and c["mine_reason"]


def test_gemelo_dividendos_separados():
    # precios sin ajustar por dividendos: 110, 130, 150 y hoy 155 (los ajustados son 100, 125, 150 y 160)
    # unidades sin ajustar = 1000/110 + 500/130 − 300/150 · valor = unidades · 155 · dividendos = 1,920 − ese valor
    adj = PRICES
    raw = _bench({"2026-01-02": 110.0, "2026-02-02": 130.0, "2026-03-02": 150.0, "2026-04-01": 155.0})
    t = I.benchmark_replica([(pd.Timestamp(d), a) for d, a in FLOWS], adj, 0.0, price_only=raw)
    u = 1000 / 110 + 500 / 130 - 300 / 150
    assert t["price_only_value"] == pytest.approx(u * 155.0)
    assert t["dividends_value"] == pytest.approx(1920.0 - u * 155.0)


def test_gemelo_xirr_y_mxn_con_las_mismas_aportaciones():
    rows = [("2026-01-02", "CASH", "DEPOSIT", 0, 1000.0, 20000.0), ("2026-02-02", "CASH", "DEPOSIT", 0, 500.0, 10000.0),
            ("2026-03-02", "CASH", "WITHDRAW", 0, 300.0, 6000.0)]
    res = P.compute_pnl(T(rows), 0.0, fx_now=21.0, as_of=date(2026, 4, 1))
    tw = I.benchmark_replica([(pd.Timestamp(d), a) for d, a in FLOWS], PRICES, 0.0)
    c = P.compare_twin(res, tw)["twin"]
    # MXN: valor 1,920·21 = 40,320 · aportado neto 20,000 + 10,000 − 6,000 = 24,000 · P&L 16,320 → 68 %
    assert c["value_mxn"] == pytest.approx(40320.0) and c["pnl_mxn"] == pytest.approx(16320.0)
    assert c["pct_mxn"] == pytest.approx(16320.0 / 24000.0)
    # el XIRR del gemelo es el de los mismos flujos con 1,920 al final
    exp = P.xirr([(date(2026, 1, 2), -1000.0), (date(2026, 2, 2), -500.0), (date(2026, 3, 2), 300.0),
                  (date(2026, 4, 1), 1920.0)])
    assert c["xirr_usd"]["annual"] == pytest.approx(exp)


def test_gemelo_ultimo_punto_de_la_grafica_coincide_con_la_tabla():
    res = P.compute_pnl(T(TWIN_TX + [("2026-01-05", "AAA", "BUY", 5, 100.0)]), 800.0, as_of=date(2026, 4, 1))
    tw = I.benchmark_replica([(pd.Timestamp(c["date"]), c["usd"] if c["kind"] == "DEPOSIT" else -c["usd"])
                              for c in res["contribs"]], PRICES, res["value"], with_series=True)
    ser = tw["series"]
    assert ser["net"].iloc[-1] == pytest.approx(res["net_usd"]) and ser["twin"].iloc[-1] == pytest.approx(tw["bench_value"])
    nav = pd.Series([500.0, 600.0, 700.0, 800.0], index=PRICES.index)       # posiciones por día
    path = P.my_value_path(res, nav, ser.index)
    # efectivo: depósitos 1,000 + 500 − retiro 300 − compra 500 = 700 → 800 + 700 = 1,500 = res["value"] − (diferencia ninguna)
    assert path.iloc[-1] == pytest.approx(res["value"]) == pytest.approx(1500.0)
