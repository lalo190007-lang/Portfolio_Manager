"""Recordatorios de rebalanceo: cuándo conviene revisar el portafolio (cálculo puro, sin Streamlit)."""

from __future__ import annotations

from datetime import date

import pandas as pd

DEFAULT_REMINDER = {"enabled": True, "drift_pts": 5.0, "days": 30}


def reminder_config(raw: dict | None) -> dict:
    """Configuración con valores por omisión y tipos seguros (acepta lo que haya guardado)."""
    cfg = dict(DEFAULT_REMINDER)
    for k, v in (raw or {}).items():
        if k in cfg:
            cfg[k] = v
    try:
        cfg["drift_pts"] = max(0.5, float(cfg["drift_pts"]))
        cfg["days"] = max(0, int(cfg["days"]))
    except Exception:
        cfg["drift_pts"], cfg["days"] = DEFAULT_REMINDER["drift_pts"], DEFAULT_REMINDER["days"]
    cfg["enabled"] = bool(cfg["enabled"])
    return cfg


def last_trade_date(txns: pd.DataFrame) -> date | None:
    """Fecha de la última compra o venta (los dividendos y ajustes del broker no son decisiones)."""
    if txns is None or txns.empty:
        return None
    t = txns[txns["Type"].isin(["BUY", "SELL"])]
    if t.empty:
        return None
    d = pd.to_datetime(t["Date"], errors="coerce").dropna()
    return d.max().date() if len(d) else None


def rebalance_reminders(cur_w: dict, target_w: dict, last_trade: date | None, today: date,
                        drift_pts: float = 5.0, days: int = 30) -> list[dict]:
    """
    · drift: posiciones cuyo peso actual se desvía de tu peso objetivo por `drift_pts` puntos o más
      (también lo que falta comprar y lo que sobra de algo que ya no está en tu objetivo)
    · age : hace `days` días o más que no compras ni vendes (days = 0 lo desactiva)
    Devuelve [{kind, ...}], vacío si todo está en orden. Sin pesos objetivo no hay avisos de desviación.
    """
    out: list[dict] = []
    tw = {t: float(w) for t, w in (target_w or {}).items() if w and float(w) > 0}
    tot = sum(tw.values())
    if tot > 0:
        tw = {t: w / tot for t, w in tw.items()}
        rows = []
        for t in sorted(set(tw) | set(cur_w or {})):
            cur, tgt = float((cur_w or {}).get(t, 0.0)), tw.get(t, 0.0)
            diff = cur - tgt
            if abs(diff) * 100 >= drift_pts - 1e-9:
                rows.append({"kind": "drift", "ticker": t, "cur": cur, "tgt": tgt, "diff": diff})
        out.extend(sorted(rows, key=lambda r: -abs(r["diff"])))
    if days > 0 and last_trade is not None:
        n = (today - last_trade).days
        if n >= days:
            out.append({"kind": "age", "days": n, "last": last_trade})
    return out
