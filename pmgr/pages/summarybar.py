"""Barra de resumen fija: valor, cambio del día, P&L total, estado del mercado y de los datos."""

import html

import streamlit as st

from pmgr.data import (
    _HIST_STATUS,
    clear_history_cache,
    fetch_live_prices,
)
from pmgr.engine import (
    adjusted_transactions_df,
    holdings_df,
    portfolio_totals,
)
from pmgr.health import data_health
from pmgr.mktcal import (
    _fmt_dia,
    _get_market_status,
)
from pmgr.pnl import mask_amounts
from pmgr.privacy import is_private
from pmgr.theme import (
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_RED,
)

_MKT = {"open": ("ABIERTO", C_GREEN), "pre": ("PRE-MARKET", C_GOLD), "post": ("AFTER-HOURS", C_ORANGE),
        "closed": ("CERRADO", C_MUTED), "weekend": ("FIN DE SEMANA", C_MUTED), "holiday": ("FERIADO", C_RED)}
_USD = "&#36;"          # dos "$" en una línea de markdown se interpretarían como LaTeX


def _retry_data() -> None:
    fetch_live_prices.clear()
    clear_history_cache()


def _signed(v: float, pct: bool = False, money: bool = False) -> tuple[str, str]:
    clr = C_GREEN if v >= 0 else C_RED
    arrow = "▲" if v >= 0 else "▼"
    if pct:
        return f"{arrow} {v * 100:+.2f}%", clr
    return f"{arrow} {_USD}{abs(v):,.2f}", clr


def render_summary_bar() -> None:
    hdf = holdings_df()
    if hdf.empty:
        return
    bench = st.session_state.get("benchmark", "SPY")
    tickers = hdf["Ticker"].astype(str).tolist()
    prices = fetch_live_prices(tuple(sorted(tickers + [bench])))
    tot = portfolio_totals(hdf, prices, adjusted_transactions_df())
    mkt = _get_market_status()
    health = data_health({t: prices.get(t, {"price": 0.0, "asof": None}) for t in tickers},
                         mkt["last_session"], mkt["status"],
                         _HIST_STATUS.get("error", ""), bool(_HIST_STATUS.get("stale")))
    private = is_private()

    def cell(label: str, value: str, clr: str = "", cls: str = "") -> str:
        style = f" style='color:{clr};'" if clr else ""
        return (f"<span class='{cls}'><span class='pm-st-k'>{label}</span>"
                f"<span class='pm-st-v'{style}>{value}</span></span>")

    day_txt, day_c = _signed(tot["day_pct"], pct=True)
    if not private:
        day_txt += f" · {_signed(tot['day_usd'])[0]}"
    pnl = tot["pnl"]
    if tot["total_ret"] is None:        # sin aportaciones medibles: nada de % engañoso
        ret_txt, ret_c = "—", C_MUTED
    else:
        ret_txt, ret_c = _signed(tot["total_ret"], pct=True)
        if not private:
            ret_txt += f" · {_signed(tot['total_pnl'])[0]}"
        if pnl["estimated"]:
            ret_txt += " est."
    label, mclr = _MKT[mkt["status"]]
    d_clr = {"ok": C_GREEN, "warn": C_ORANGE, "bad": C_RED}[health["level"]]
    if health["level"] == "ok":
        d_txt = "Datos en vivo" if health["live"] else f"Datos al cierre del {_fmt_dia(mkt['last_session'])}"
    else:
        d_txt = "Datos desactualizados" if health["level"] == "warn" else "Faltan datos"
    tip = html.escape(" · ".join(health["issues"]), quote=True)
    sep = "<span class='pm-st-sep'></span>"
    parts = []
    if not private:
        parts.append(cell("Valor", f"{_USD}{tot['nav']:,.2f}"))
    pnl_tip = html.escape((mask_amounts(pnl["reason"]) if private else pnl["reason"]) if tot["total_ret"] is None else
                          "P&L sobre aportaciones netas" + (" (con depósitos estimados)" if pnl["estimated"] else ""),
                          quote=True)
    parts += [cell("Hoy", day_txt, day_c),
              f"<span title='{pnl_tip}'>{cell('P&amp;L total', ret_txt, ret_c)}</span>"]
    status = (f"<span class='pm-st-r pm-st-hide-sm' title='{tip}'><span class='pm-st-dot' style='background:{mclr};'></span>"
              f"<span class='pm-st-v' style='color:{mclr};'>{label}</span></span>"
              f"<span class='pm-st-hide-sm' title='{tip}'><span class='pm-st-dot' style='background:{d_clr};'></span>"
              f"<span class='pm-st-v' style='color:{d_clr};'>{d_txt}</span></span>")
    priv = ("<span class='pm-st-v' style='color:%s;'>🕶 modo privado</span>" % C_GOLD) if private else ""
    st.markdown(f"<div class='pm-sticky'>{sep.join(parts)}{priv}{status}</div>", unsafe_allow_html=True)

    if health["level"] != "ok":
        c1, c2 = st.columns([6, 1.2], vertical_alignment="center")
        with c1:
            st.caption(("⚠️ " if health["level"] == "warn" else "🔴 ") + " · ".join(health["issues"])
                       + ". Lo que ves puede no estar al día.")
        with c2:
            if st.button("↻ Reintentar", key="health_retry", on_click=_retry_data, width="stretch"):
                st.rerun()
