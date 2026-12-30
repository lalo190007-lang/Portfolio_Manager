"""P&L total sobre APORTACIONES NETAS: una sola función para el Dashboard, la barra de arriba y Performance.

Idea: el P&L se mide contra el dinero que realmente metiste de tu bolsillo (depósitos − retiros), no contra el
costo de lo comprado. Así el dinero que se recicla en un rebalanceo (vendes A, compras B) no cuenta varias
veces en el denominador.

    valor actual   = posiciones (a precio de mercado) + efectivo
    P&L USD        = valor actual − aportado neto USD
    P&L % USD      = P&L USD / aportado neto USD
    P&L MXN        = valor actual × TC hoy − aportado neto MXN
    P&L MXN %      = P&L MXN / aportado neto MXN
        por acciones = P&L USD × TC hoy
        cambiaria    = aportado USD × TC hoy − aportado MXN        (suman exacto el P&L MXN)

Módulo PURO (sin Streamlit ni red): recibe las transacciones ya ajustadas (splits y .MX en USD), el valor de las
posiciones y, opcionalmente, el USD/MXN de hoy y la serie histórica. Nunca inventa un tipo de cambio: sin dato,
lo que depende de él queda en None.

Efectivo (mismas reglas que el P&L realizado de siempre):
  · una VENTA solo suma lo que corresponde a los títulos que había (lo que excede NO es efectivo; se avisa);
  · un ADJUSTMENT del broker cambia títulos y costo pero NO mueve efectivo;
  · dentro del mismo día se acreditan primero depósitos, dividendos y ventas, y después se cobran retiros y compras
    (un rebalanceo ocurre en un día: la venta financia la compra aunque esté listada después).
Si una compra (o retiro) supera el efectivo disponible, el faltante se registra como DEPÓSITO ESTIMADO de esa fecha.
"""

from __future__ import annotations

import math
import re
from datetime import date

import pandas as pd

CASH_TOL = 1.00          # USD: faltantes menores a esto son redondeo de precios, no un depósito faltante
_EPS = 1e-9
EST_NOTE = "estimado"    # nota que conservan los depósitos estimados que el usuario guarda como reales


# ─────────────────────────────────────────────────────────────
# utilidades
# ─────────────────────────────────────────────────────────────
def _f(x, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _opt(x) -> float | None:
    """Número o None (vacío / NaN / no numérico)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _amount(shares: float, price: float) -> float:
    """Monto de una transacción de efectivo: se guarda en Price con Shares=0."""
    return price if shares == 0 else shares * price


def _day(x) -> date:
    t = pd.to_datetime(x, errors="coerce")
    if pd.isna(t):
        raise ValueError(f"fecha inválida: {x!r}")
    return t.date()


def _fx_at(fx: "pd.Series | None", d) -> float | None:
    """USD/MXN vigente en `d`: el último dato hasta ese día (el primero si la fecha es anterior al historial).
    None si no hay serie: nunca se inventa."""
    if fx is None or len(fx) == 0:
        return None
    s = fx.dropna()
    if s.empty:
        return None
    s = s[~s.index.duplicated(keep="last")].sort_index()
    v = s.asof(pd.Timestamp(d))
    v = s.iloc[0] if pd.isna(v) else v
    v = float(v)
    return v if 5 < v < 100 else None


def _prep(txns: pd.DataFrame) -> list[dict]:
    """Filas ordenadas cronológicamente (estable: dentro del día respeta el orden de captura)."""
    if txns is None or len(txns) == 0:
        return []
    rows = []
    has_mxn = "MXN" in txns.columns
    for i, (_, r) in enumerate(txns.iterrows()):
        try:
            d = _day(r["Date"])
        except ValueError:
            d = date.today()
        mxn = _opt(r["MXN"]) if has_mxn else None
        rows.append({"i": i, "date": d, "ticker": str(r["Ticker"]), "type": str(r["Type"]).upper(),
                     "shares": _f(r["Shares"]), "price": _f(r["Price"]),
                     "mxn": mxn if (mxn is not None and mxn > 0) else None,   # 0 / vacío = no capturado
                     "notes": str(r.get("Notes", "") or "")})
    rows.sort(key=lambda x: (x["date"], x["i"]))
    return rows


# ─────────────────────────────────────────────────────────────
# recorrido del log: efectivo, depósitos estimados y piezas de la conciliación
# ─────────────────────────────────────────────────────────────
def walk_ledger(txns: pd.DataFrame) -> dict:
    """Recorre las transacciones en orden. Devuelve los depósitos/retiros REALES del log, los depósitos ESTIMADOS
    (faltantes de efectivo) y los totales de compras, ventas, dividendos y ajustes."""
    held: dict[str, float] = {}
    avg: dict[str, float] = {}
    real: list[dict] = []
    est: list[dict] = []
    oversold: list[dict] = []
    buys = sells = divs = adj_effect = 0.0
    cost_sold = realized = 0.0
    cash = 0.0

    rows = _prep(txns)
    k = 0
    while k < len(rows):
        d = rows[k]["date"]
        j = k
        day_in = day_out = 0.0
        while j < len(rows) and rows[j]["date"] == d:
            r = rows[j]
            t, tp, sh, px = r["ticker"], r["type"], r["shares"], r["price"]
            if tp == "BUY":
                old = held.get(t, 0.0)
                new = old + sh
                if new > 0:
                    avg[t] = (avg.get(t, 0.0) * old + px * sh) / new
                held[t] = new
                buys += sh * px
                day_out += sh * px
            elif tp == "SELL":
                have = held.get(t, 0.0)
                sold = min(sh, have)
                if (sh - sold) * px >= 0.005:               # menos de medio centavo es redondeo del broker
                    oversold.append({"ticker": t, "date": d, "excess_shares": sh - sold,
                                     "excess_usd": (sh - sold) * px})
                if sold > 0 and avg.get(t, 0.0) > 0:
                    realized += (px - avg[t]) * sold
                    cost_sold += avg[t] * sold
                held[t] = max(0.0, have - sold)
                sells += sold * px
                day_in += sold * px
            elif tp == "ADJUSTMENT":
                adj_effect += sh * px - held.get(t, 0.0) * avg.get(t, 0.0)
                held[t] = sh
                avg[t] = px
            elif tp == "DIVIDEND":
                a = _amount(sh, px)
                divs += a
                day_in += a
            elif tp == "DEPOSIT":
                a = _amount(sh, px)
                real.append({"date": d, "kind": "DEPOSIT", "usd": a, "mxn": r["mxn"], "notes": r["notes"],
                             "estimated": False, "saved_estimate": EST_NOTE in r["notes"].lower()})
                day_in += a
            elif tp == "WITHDRAW":
                a = _amount(sh, px)
                real.append({"date": d, "kind": "WITHDRAW", "usd": a, "mxn": r["mxn"], "notes": r["notes"],
                             "estimated": False, "saved_estimate": False})
                day_out += a
            j += 1
        cash += day_in - day_out
        if cash < -CASH_TOL:                        # una compra (o retiro) superó el efectivo: depósito faltante
            est.append({"date": d, "kind": "DEPOSIT", "usd": -cash, "mxn": None, "notes": "", "estimated": True,
                        "saved_estimate": False})
            cash = 0.0
        k = j

    cost_open = sum(held[t] * avg.get(t, 0.0) for t in held if held[t] > 1e-8)
    return {"real": real, "est": est, "oversold": oversold, "buys": buys, "sells": sells, "dividends": divs,
            "adj_effect": adj_effect, "realized": realized, "cost_sold": cost_sold, "cost_open": cost_open,
            "held": {t: v for t, v in held.items() if v > 1e-8}, "first_date": rows[0]["date"] if rows else None,
            "n_txns": len(rows)}


# ─────────────────────────────────────────────────────────────
# XIRR
# ─────────────────────────────────────────────────────────────
def xirr(flows: list[tuple[date, float]]) -> float | None:
    """Tasa anual (base 365 días, igual que XIRR de Excel) que anula el valor presente de los flujos.
    None si no hay al menos un flujo negativo y uno positivo, o si el periodo es de un solo día."""
    flows = [(d, float(v)) for d, v in flows if v is not None and abs(float(v)) > 1e-12]
    if not any(v < 0 for _, v in flows) or not any(v > 0 for _, v in flows):
        return None
    d0 = min(d for d, _ in flows)
    yrs = [(d - d0).days / 365.0 for d, _ in flows]
    if max(yrs) <= 0:
        return None

    def npv(rate: float) -> float:
        return sum(v / (1.0 + rate) ** y for (_, v), y in zip(flows, yrs))

    try:
        from scipy.optimize import brentq
        return float(brentq(npv, -0.9999, 1000.0, maxiter=300))
    except Exception:
        return None


def _xirr_pack(flows: list[tuple[date, float]], as_of: date) -> dict | None:
    """XIRR anualizada y la equivalente del PERIODO ((1+r)^(días/365) − 1). None si no se puede calcular."""
    r = xirr(flows)
    if r is None:
        return None
    d0 = min(d for d, _ in flows)
    days = (as_of - d0).days
    return {"annual": r, "period": (1.0 + r) ** (days / 365.0) - 1.0, "days": days}


# ─────────────────────────────────────────────────────────────
# función principal
# ─────────────────────────────────────────────────────────────
def compute_pnl(txns: pd.DataFrame, positions_value: float, *, fx_now: float | None = None,
                fx_series: "pd.Series | None" = None, est_override: list[dict] | None = None,
                as_of: date | None = None, missing_prices: list[str] | None = None) -> dict:
    """P&L total sobre aportaciones netas (ver el docstring del módulo).

    est_override: depósitos estimados CORREGIDOS por el usuario ([{date, usd, mxn}]); sustituyen a los automáticos.
    Devuelve un dict con valor, efectivo, aportaciones, P&L en USD y MXN, XIRR, tabla de aportaciones y avisos."""
    as_of = as_of or date.today()
    led = walk_ledger(txns)
    fx_now = fx_now if (fx_now and 5 < fx_now < 100) else None

    # ── depósitos estimados: automáticos (TC de su día) o los corregidos por el usuario
    if est_override is not None:
        est = [{"date": _day(e["date"]), "kind": "DEPOSIT", "usd": _f(e.get("usd")), "mxn": _opt(e.get("mxn")),
                "notes": "", "estimated": True, "saved_estimate": False, "edited": True}
               for e in est_override if _f(e.get("usd")) > 0]
    else:
        est = []
        for e in led["est"]:
            rate = _fx_at(fx_series, e["date"])
            est.append({**e, "mxn": (e["usd"] * rate) if rate else None, "fx": rate, "edited": False})
    contribs = sorted(led["real"] + est, key=lambda c: c["date"])

    sign = lambda c: 1.0 if c["kind"] == "DEPOSIT" else -1.0
    deposited_usd = sum(c["usd"] for c in contribs if c["kind"] == "DEPOSIT")
    withdrawn_usd = sum(c["usd"] for c in contribs if c["kind"] == "WITHDRAW")
    net_usd = deposited_usd - withdrawn_usd
    mxn_missing = [c for c in contribs if c["mxn"] is None]
    net_mxn = None if mxn_missing or not contribs else sum(sign(c) * c["mxn"] for c in contribs)

    cash = net_usd + led["dividends"] + led["sells"] - led["buys"]
    value = positions_value + cash
    if abs(cash) < 0.005:                       # evita mostrar «-0.00» por restos de punto flotante
        cash = 0.0
    flags: list[tuple[str, str]] = []          # (nivel, texto) — nivel: "warn" | "info"

    # ── P&L en USD
    reason = ""
    pnl_usd = pct_usd = None
    if not contribs:
        reason = ("No hay depósitos en tu log ni compras que obliguen a estimarlos: sin dinero aportado no hay "
                  "sobre qué medir el rendimiento (¿tus posiciones vienen de ajustes del broker?).")
    elif net_usd <= 0:
        reason = ("El aportado neto es cero o negativo (retiraste tanto o más de lo que pusiste): un % sobre "
                  "ese monto no tendría sentido.")
    elif cash < -CASH_TOL:
        reason = (f"El efectivo calculado sale negativo ({cash:,.2f} USD): faltan depósitos en el log. "
                  "Un % así saldría inflado; revisa las aportaciones.")
    else:
        pnl_usd = value - net_usd
        pct_usd = pnl_usd / net_usd
    if reason:
        flags.append(("warn", reason))

    # ── P&L en MXN (solo con TC de hoy y MXN de TODAS las aportaciones)
    value_mxn = value * fx_now if fx_now else None
    pnl_mxn = pct_mxn = by_stocks = by_ccy = None
    mxn_reason = ""
    if reason:
        mxn_reason = reason
    elif fx_now is None:
        mxn_reason = "No hay tipo de cambio de hoy (Yahoo no respondió): el P&L en pesos queda sin calcular."
    elif mxn_missing:
        n = len(mxn_missing)
        mxn_reason = (f"{n} aportación(es) no tienen su monto en pesos (MXN); no se rellenan con el tipo de cambio "
                      "de hoy porque daría un P&L cambiario falso. Captúralo (Portfolio → Log → «Monto MXN»).")
    elif net_mxn is not None and net_mxn > 0:
        pnl_mxn = value_mxn - net_mxn
        pct_mxn = pnl_mxn / net_mxn
        by_stocks = pnl_usd * fx_now
        by_ccy = net_usd * fx_now - net_mxn
    else:
        mxn_reason = "El aportado neto en pesos es cero o negativo."
    if mxn_reason and mxn_reason != reason:
        flags.append(("warn", mxn_reason))

    # ── XIRR (depósitos y retiros como flujos; el valor actual, flujo final)
    xs_usd = xs_mxn = None
    if contribs and value > 0:
        fl = [(c["date"], -sign(c) * c["usd"]) for c in contribs] + [(as_of, value)]
        xs_usd = _xirr_pack(fl, as_of)
        if fx_now and not mxn_missing:
            fl_m = [(c["date"], -sign(c) * c["mxn"]) for c in contribs] + [(as_of, value * fx_now)]
            xs_mxn = _xirr_pack(fl_m, as_of)
    first = min([c["date"] for c in contribs], default=None)
    days = (as_of - first).days if first else 0
    short = bool(first) and days < 365

    # ── avisos
    if led["oversold"]:
        tk = ", ".join(sorted({o["ticker"] for o in led["oversold"]}))
        ex = sum(o["excess_usd"] for o in led["oversold"])
        flags.append(("warn", f"Venta de más títulos de los que había ({tk}): {ex:,.2f} USD no se cuentan como "
                              "efectivo (igual que en el P&L realizado). Probablemente falta una compra en el log."))
    if any(c["estimated"] for c in contribs):
        flags.append(("info", "Hay depósitos ESTIMADOS (el log no cubre todas tus compras): las cifras de "
                              "aportado, % y XIRR dependen de esa estimación. Puedes corregirlos en Performance → "
                              "Tu dinero."))
    if missing_prices:
        flags.append(("warn", "Sin precio de mercado para: " + ", ".join(sorted(missing_prices))
                              + ". Su valor cuenta como 0 y el P&L sale subestimado."))
    if short and xs_usd:
        flags.append(("info", f"Llevas {days} días (menos de 1 año): la XIRR ANUALIZADA exagera (proyecta el ritmo "
                              "de un periodo corto a 12 meses). Usa la del PERIODO como referencia."))

    return {
        "positions_value": positions_value, "cash": cash, "value": value, "value_mxn": value_mxn, "fx_now": fx_now,
        "deposited_usd": deposited_usd, "withdrawn_usd": withdrawn_usd, "net_usd": net_usd, "net_mxn": net_mxn,
        "pnl_usd": pnl_usd, "pct_usd": pct_usd, "pnl_mxn": pnl_mxn, "pct_mxn": pct_mxn,
        "mxn_by_stocks": by_stocks, "mxn_by_currency": by_ccy,
        "reason": reason, "mxn_reason": mxn_reason,
        "xirr_usd": xs_usd, "xirr_mxn": xs_mxn, "days": days, "first_date": first, "short_period": short,
        "contribs": contribs, "estimated": any(c["estimated"] for c in contribs),
        "n_estimated": sum(1 for c in contribs if c["estimated"]),
        "estimated_total_usd": sum(c["usd"] for c in contribs if c["estimated"]),
        "mxn_missing": [c for c in contribs if c["mxn"] is None and not c["estimated"]],
        "oversold": led["oversold"], "dividends": led["dividends"], "buys": led["buys"], "sells": led["sells"],
        "adj_effect": led["adj_effect"], "realized": led["realized"], "cost_sold": led["cost_sold"],
        "cost_open": led["cost_open"], "flags": flags, "auto_est": led["est"],
    }


_AMT_RE = re.compile(r"[-−+]?\d[\d,]*(?:\.\d+)?\s*(?:USD|MXN)")


def mask_amounts(text: str) -> str:
    """Oculta los montos («1,234.56 USD», «−500 MXN») de un aviso, para el modo privado."""
    return _AMT_RE.sub("•••", text)


# ─────────────────────────────────────────────────────────────
# conciliación contra el cálculo anterior
# ─────────────────────────────────────────────────────────────
def legacy_numbers(positions_value: float, cost_open: float, realized: float, dividends: float,
                   cost_sold: float) -> dict:
    """La fórmula ANTERIOR (para mostrar la diferencia): P&L = (valor − costo abierto) + realizado + dividendos,
    medido sobre costo abierto + costo de lo vendido."""
    pnl = (positions_value - cost_open) + realized + dividends
    base = cost_open + cost_sold
    return {"pnl": pnl, "base": base, "pct": pnl / base if base > 0 else 0.0}


def reconcile(new: dict, legacy: dict) -> dict:
    """Explica renglón por renglón la diferencia entre el P&L USD anterior y el nuevo. NO fuerza que cuadre:
    lo que no se explica queda como «otras diferencias» (y se resalta si es mayor a un centavo)."""
    if new.get("pnl_usd") is None:
        total_new = new["value"] - new["net_usd"]
    else:
        total_new = new["pnl_usd"]
    adj = new["adj_effect"]
    other = total_new - legacy["pnl"] - adj
    lines = [
        ("P&L actual (fórmula anterior)", legacy["pnl"], "No realizado + realizado + dividendos."),
        ("Ajustes del broker (ADJUSTMENT)", adj,
         "Cambian títulos y costo sin mover efectivo: el P&L nuevo mide su efecto contra tu aportación."),
        ("Dividendos", 0.0,
         f"Ya estaban en ambos cálculos ({new['dividends']:,.2f} USD); no generan diferencia."),
        ("Conversión de los tickers .MX", 0.0,
         "Los dos cálculos usan los mismos precios ya convertidos a USD; no hay diferencia en dólares "
         "(solo cambia cómo se reparte el P&L en pesos entre acciones y cambiaria)."),
        ("Depósitos faltantes (estimados)", 0.0,
         f"{new['estimated_total_usd']:,.2f} USD estimados: cambian el denominador (%), no el P&L en dólares."),
        ("Ventas de más títulos de los que había", 0.0,
         "No cuentan como efectivo (igual que antes): "
         + (f"{sum(o['excess_usd'] for o in new['oversold']):,.2f} USD excluidos." if new["oversold"] else "ninguna.")),
        ("Otras diferencias", other,
         "Redondeos o costos en cero; si aquí hay más de un centavo, revisa el log."),
    ]
    return {"lines": lines, "legacy_pnl": legacy["pnl"], "new_pnl": total_new, "other": other,
            "legacy_pct": legacy["pct"], "legacy_base": legacy["base"], "new_pct": new.get("pct_usd"),
            "new_base": new["net_usd"], "unexplained": abs(other) > 0.01}


# ─────────────────────────────────────────────────────────────
# comparar contra el valor que muestra el broker
# ─────────────────────────────────────────────────────────────
def compare_broker(value_app: float, positions_value: float, broker_value: float, band: float = 0.005) -> dict:
    """Diferencia entre el valor de la app (posiciones + efectivo) y el que tú ves en el broker, con cuánto
    mueve el valor un ±`band` en los precios (los precios cambian durante el día)."""
    diff = value_app - broker_value
    swing = positions_value * band
    return {"diff": diff, "pct": diff / broker_value if broker_value else None, "swing": swing,
            "within_prices": abs(diff) <= swing, "band": band}
