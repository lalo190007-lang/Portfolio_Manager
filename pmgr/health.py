"""Estado de los datos de mercado: ¿lo que ves está al día? (cálculo puro, sin Streamlit)."""

from __future__ import annotations

from datetime import date


def data_health(prices: dict, last_session: date, market_status: str = "closed",
                hist_error: str = "", hist_stale: bool = False) -> dict:
    """
    prices        : salida de fetch_live_prices ({ticker: {price, prev_close, asof}})
    last_session  : fecha de la última sesión de bolsa que ya abrió (la que debería traer el precio)
    market_status : 'open' | 'post' | 'closed' | ...
    hist_error / hist_stale : estado de la última descarga de históricos (Yahoo falló / se usaron datos viejos)

    level 'ok'   : todo al día
          'warn' : hay precios con fecha anterior a la última sesión o históricos viejos
          'bad'  : faltan precios (Yahoo no respondió para algún activo)
    """
    issues: list[str] = []
    level = "ok"
    missing = sorted(t for t, p in prices.items() if float(p.get("price") or 0) <= 0)
    if missing:
        level = "bad"
        issues.append("Sin precio de Yahoo para " + ", ".join(missing))
    stale = {}
    for t, p in prices.items():
        asof = p.get("asof")
        if asof is not None and float(p.get("price") or 0) > 0 and asof < last_session:
            stale[t] = (last_session - asof).days
    if stale:
        level = "bad" if level == "bad" else "warn"
        worst = ", ".join(f"{t} ({d} d)" for t, d in sorted(stale.items(), key=lambda kv: -kv[1])[:5])
        issues.append(f"Precios más viejos que la última sesión: {worst}")
    if hist_error:
        level = "bad" if level == "bad" else "warn"
        issues.append("Yahoo no respondió al descargar históricos" +
                      (": se muestran los últimos datos guardados de esta sesión" if hist_stale else ""))
    dates = [p["asof"] for p in prices.values() if p.get("asof") is not None]
    return {"level": level, "issues": issues, "missing": missing, "stale": stale,
            "asof": min(dates) if dates else None, "live": market_status == "open" and level == "ok"}
