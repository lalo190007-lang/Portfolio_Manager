"""Calendario NYSE, feriados y estado del mercado."""

import os
import json
import warnings
import traceback
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests
from io import StringIO

from pmgr.config import (
    _NY_TZ,
)


# ─────────────────────────────────────────────────────────────
# CALENDARIO NYSE — FERIADOS 2025-2027
# ─────────────────────────────────────────────────────────────
_NYSE_HOLIDAYS: dict[date, str] = {
    # 2025
    date(2025, 1, 1):  "Año Nuevo",
    date(2025, 1, 20): "Día de MLK Jr.",
    date(2025, 2, 17): "Día de los Presidentes",
    date(2025, 4, 18): "Viernes Santo",
    date(2025, 5, 26): "Memorial Day",
    date(2025, 6, 19): "Juneteenth",
    date(2025, 7, 4):  "Día de la Independencia",
    date(2025, 9, 1):  "Labor Day",
    date(2025, 11, 27):"Thanksgiving",
    date(2025, 12, 25):"Navidad",
    # 2026
    date(2026, 1, 1):  "Año Nuevo",
    date(2026, 1, 19): "Día de MLK Jr.",
    date(2026, 2, 16): "Día de los Presidentes",
    date(2026, 4, 3):  "Viernes Santo",
    date(2026, 5, 25): "Memorial Day",
    date(2026, 6, 19): "Juneteenth",
    date(2026, 7, 3):  "Día de la Independencia (obs.)",
    date(2026, 9, 7):  "Labor Day",
    date(2026, 11, 26):"Thanksgiving",
    date(2026, 12, 25):"Navidad",
    # 2027
    date(2027, 1, 1):  "Año Nuevo",
    date(2027, 1, 18): "Día de MLK Jr.",
    date(2027, 2, 15): "Día de los Presidentes",
    date(2027, 3, 26): "Viernes Santo",
    date(2027, 5, 31): "Memorial Day",
    date(2027, 6, 18): "Juneteenth (obs.)",
    date(2027, 7, 5):  "Día de la Independencia (obs.)",
    date(2027, 9, 6):  "Labor Day",
    date(2027, 11, 25):"Thanksgiving",
    date(2027, 12, 24):"Navidad (obs.)",
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-ésimo `weekday` (0=lun) del mes; n=-1 → el último."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed(d: date) -> date:
    """Sábado → viernes previo, domingo → lunes siguiente (regla NYSE)."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nyse_holidays_for_year(y: int) -> dict[date, str]:
    h = {}
    ny = date(y, 1, 1)
    if ny.weekday() != 5:          # Año Nuevo en sábado NO se recorre al 31-dic
        h[_observed(ny)] = "Año Nuevo" + (" (obs.)" if _observed(ny) != ny else "")
    h[_nth_weekday(y, 1, 0, 3)]  = "Día de MLK Jr."
    h[_nth_weekday(y, 2, 0, 3)]  = "Día de los Presidentes"
    h[_easter(y) - timedelta(days=2)] = "Viernes Santo"
    h[_nth_weekday(y, 5, 0, -1)] = "Memorial Day"
    for md, name in (((6, 19), "Juneteenth"), ((7, 4), "Día de la Independencia"),
                     ((12, 25), "Navidad")):
        d = date(y, *md)
        h[_observed(d)] = name + (" (obs.)" if _observed(d) != d else "")
    h[_nth_weekday(y, 9, 0, 1)]  = "Labor Day"
    h[_nth_weekday(y, 11, 3, 4)] = "Thanksgiving"
    return h


def _nyse_early_closes_for_year(y: int) -> dict[date, str]:
    """Sesiones que cierran a las 13:00 ET."""
    e = {}
    jul3, jul4 = date(y, 7, 3), date(y, 7, 4)
    if jul3.weekday() < 4 and jul4.weekday() < 5:          # 3-jul lun-jue y 4-jul entre semana
        e[jul3] = "Víspera de Independencia"
    e[_nth_weekday(y, 11, 3, 4) + timedelta(days=1)] = "Día después de Thanksgiving"
    dec24 = date(y, 12, 24)
    if dec24.weekday() < 4:                                  # lun-jue (vie = feriado obs.)
        e[dec24] = "Nochebuena"
    return e


_THIS_YEAR = pd.Timestamp.now(tz="America/New_York").year


# La lista escrita a mano (2025-2027) manda; años siguientes se calculan por regla.
for _y in range(2025, _THIS_YEAR + 4):
    for _d, _n in _nyse_holidays_for_year(_y).items():
        _NYSE_HOLIDAYS.setdefault(_d, _n)


_NYSE_HOLIDAY_DATES = frozenset(_NYSE_HOLIDAYS.keys())


_NYSE_EARLY_CLOSES: dict[date, str] = {}


for _y in range(2025, _THIS_YEAR + 4):
    _NYSE_EARLY_CLOSES.update(_nyse_early_closes_for_year(_y))


# Reuniones de política monetaria de la Fed (anuncio el 2º día, 14:00 ET).
# Fuente: calendario publicado por la Reserva Federal — actualizar cada año.
_FOMC_DATES: list[date] = [
    date(2026, 1, 28), date(2026, 3, 18), date(2026, 4, 29), date(2026, 6, 17),
    date(2026, 7, 29), date(2026, 9, 16), date(2026, 10, 28), date(2026, 12, 9),
]


_DIAS_ES  = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


_MESES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def _fmt_dia(d) -> str:
    """date → 'vie 16 oct'."""
    return f"{_DIAS_ES[d.weekday()]} {d.day} {_MESES_ES[d.month - 1]}"


def _is_trading_date(d: date) -> bool:
    return d.weekday() < 5 and d not in _NYSE_HOLIDAY_DATES


def _session_times(d: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Apertura y cierre (hora NY) de la sesión del día d."""
    base = pd.Timestamp(d).tz_localize(_NY_TZ)
    close_h = 13 if d in _NYSE_EARLY_CLOSES else 16
    return base + pd.Timedelta(hours=9, minutes=30), base + pd.Timedelta(hours=close_h)


def _get_market_status(now_et: pd.Timestamp | None = None) -> dict:
    """
    Estado del mercado NYSE.
    status: 'open' | 'pre' (4:00–9:30) | 'post' (cierre–20:00) | 'closed' (madrugada/noche)
            | 'holiday' | 'weekend'
    Además: hora de apertura/cierre, siguiente evento y última sesión con precios.
    """
    if now_et is None:
        now_et = pd.Timestamp.now(tz=_NY_TZ)
    today = now_et.date()
    is_trading = _is_trading_date(today)

    if today.weekday() >= 5:
        status, holiday_name = "weekend", "Fin de semana"
    elif not is_trading:
        status, holiday_name = "holiday", _NYSE_HOLIDAYS[today]
    else:
        holiday_name = None
        o, c = _session_times(today)
        pre_start  = o.normalize() + pd.Timedelta(hours=4)
        post_end   = o.normalize() + pd.Timedelta(hours=20)
        if now_et < pre_start:   status = "closed"
        elif now_et < o:         status = "pre"
        elif now_et < c:         status = "open"
        elif now_et < post_end:  status = "post"
        else:                    status = "closed"

    # Próxima sesión que todavía no abre
    d = today
    for _ in range(15):
        if _is_trading_date(d) and _session_times(d)[0] > now_et:
            break
        d += timedelta(days=1)
    next_open_dt = _session_times(d)[0]

    # Última sesión que ya abrió (de ahí vienen los precios "de hoy")
    d = today
    for _ in range(15):
        if _is_trading_date(d) and _session_times(d)[0] <= now_et:
            break
        d -= timedelta(days=1)
    last_session = d

    open_dt, close_dt = _session_times(today) if is_trading else (None, None)
    return {
        "status": status,
        "holiday_name": holiday_name,
        "is_trading_day": is_trading,
        "next_open": next_open_dt.date() if not is_trading else None,
        "next_open_dt": next_open_dt,
        "open_dt": open_dt,
        "close_dt": close_dt,
        "early_close": _NYSE_EARLY_CLOSES.get(today) if is_trading else None,
        "last_session": last_session,
        "now_et": now_et,
        "date": today,
    }


def price_day_label(mkt: dict | None = None) -> str:
    """Etiqueta honesta para el cambio diario: 'Hoy' solo si la sesión es la de hoy."""
    mkt = mkt or _get_market_status()
    if mkt["status"] == "open":
        return "Hoy"
    if mkt["last_session"] == mkt["date"]:
        return "Hoy (cierre)"
    return f"Últ. cierre ({_fmt_dia(mkt['last_session'])})"
