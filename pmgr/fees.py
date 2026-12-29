"""Comisiones de compra: % + IVA, mínimo por orden y cargo fijo, por separado para EE. UU. (USD) y México (MXN).

Modelo (por orden):  comisión = máx(% × monto, mínimo) + cargo fijo;  total de comisión = comisión × (1 + IVA).
Montos mínimo y fijo en la moneda de ese mercado (USD para EE. UU., MXN para México). Los valores por defecto son
solo un punto de partida editable: cada casa de bolsa cobra distinto, confírmalo con la tuya."""

from __future__ import annotations

import math

from pmgr.config import quote_ccy

# pct y iva en % (0.25 = 0.25 %). min/fixed en la moneda del mercado.
DEFAULT_FEES = {
    "USA": {"pct": 0.0, "min": 0.0, "fixed": 0.0, "iva": 0.0},
    "MEX": {"pct": 0.25, "min": 0.0, "fixed": 0.0, "iva": 16.0},
    "warn_pct": 1.0,          # avisar si la comisión pasa de este % de la orden
}
SCHEDULES = ("USA", "MEX")


def normalize(fees: dict | None) -> dict:
    out = {"warn_pct": float((fees or {}).get("warn_pct", DEFAULT_FEES["warn_pct"]))}
    for k in SCHEDULES:
        base, got = DEFAULT_FEES[k], (fees or {}).get(k) or {}
        out[k] = {f: max(0.0, float(got.get(f, base[f]))) for f in base}
    return out


def schedule_for(ticker: str, fees: dict) -> dict:
    return fees["MEX" if quote_ccy(ticker) == "MXN" else "USA"]


def fee_for_amount(amount: float, sched: dict) -> float:
    """Comisión total (con IVA) de comprar `amount` (monto sin comisión) con ese esquema. 0 si no hay orden."""
    if amount <= 0:
        return 0.0
    base = max(sched["pct"] / 100.0 * amount, sched["min"]) + sched["fixed"]
    return base * (1.0 + sched["iva"] / 100.0)


def max_amount_for_budget(budget: float, sched: dict) -> float:
    """Mayor monto de compra tal que monto + comisión ≤ presupuesto (inversa de `fee_for_amount`)."""
    if budget <= 0:
        return 0.0
    v = 1.0 + sched["iva"] / 100.0
    p = sched["pct"] / 100.0
    a1 = (budget - sched["fixed"] * v) / (1.0 + p * v)                    # tramo en que manda el %
    if a1 > 0 and p * a1 >= sched["min"] - 1e-12:
        return a1
    a2 = budget - (sched["min"] + sched["fixed"]) * v                     # tramo en que manda el mínimo
    return max(a2, 0.0)


def fee_percent(amount: float, sched: dict) -> float:
    return fee_for_amount(amount, sched) / amount if amount > 0 else 0.0


def active(fees: dict | None) -> bool:
    n = normalize(fees)
    return any(n[k][f] > 0 for k in SCHEDULES for f in ("pct", "min", "fixed"))


def floor_to(x: float, nd: int) -> float:
    m = 10 ** nd
    return math.floor(x * m + 1e-9) / m
