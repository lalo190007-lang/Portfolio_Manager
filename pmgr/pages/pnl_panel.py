"""Dinero propio: las 4 tarjetas de arriba de Performance (valor, P&L, XIRR y ventaja contra el índice) y, en
Portfolio, la subpestaña «Aportaciones» (depósitos y retiros, estimados corregibles y comparación con el broker).

Toda la aritmética vive en `pmgr/pnl.py`; aquí solo se dibuja y se guardan las correcciones del usuario."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from pmgr import pnl as P
from pmgr.config import _txns_fingerprint
from pmgr.engine import _push_undo
from pmgr.privacy import is_private
from pmgr.theme import C_GREEN, C_MUTED, C_RED, kpi_card, md_safe, money, section


def _pct(v: float | None, signed: bool = True) -> str:
    return "—" if v is None else (f"{v:+.2%}" if signed else f"{v:.2%}")


def _contrib_frame(pnl: dict) -> pd.DataFrame:
    rows = []
    for c in pnl["contribs"]:
        if c["estimated"]:
            origen = "Estimado (corregido)" if c.get("edited") else "Estimado"
        elif c.get("saved_estimate"):
            origen = "Guardado · estimado"
        else:
            origen = "Real"
        rows.append({"Fecha": c["date"], "Tipo": "Depósito" if c["kind"] == "DEPOSIT" else "Retiro",
                     "USD": c["usd"], "MXN": c["mxn"], "TC implícito": (c["mxn"] / c["usd"]) if (c["mxn"] and c["usd"]) else None,
                     "Origen": origen})
    return pd.DataFrame(rows)


def _save_estimates_as_real(pnl: dict) -> None:
    """Escribe los depósitos estimados al log como DEPOSIT reales, conservando la nota «estimado». Solo se llama
    desde el botón (nunca automático) y se puede deshacer."""
    est = [c for c in pnl["contribs"] if c["estimated"]]
    if not est:
        return
    _push_undo("guardar depósitos estimados")
    txns = list(st.session_state.get("transactions", []))
    for c in est:
        row = {"Ticker": "CASH", "Type": "DEPOSIT", "Shares": 0.0, "Price": round(float(c["usd"]), 2),
               "Date": str(c["date"]), "Notes": P.EST_NOTE}
        if c["mxn"] is not None:
            row["MXN"] = round(float(c["mxn"]), 2)
        txns.append(row)
    st.session_state["transactions"] = txns
    st.session_state.pop("_est_dep", None)
    st.session_state.pop("est_dep_editor", None)
    st.session_state["_flash"] = f"✅ {len(est)} depósito(s) estimado(s) guardados en el log (nota «estimado»)."


SUBTAB_APORTACIONES = "💵 Aportaciones"


def _go_fix_estimates() -> None:
    """Lleva a Portfolio → Aportaciones (el botón «Corregir» de Performance)."""
    pages = st.session_state.get("_nav_pages") or {}
    if "portfolio" in pages:
        st.session_state["_portfolio_subtab"] = SUBTAB_APORTACIONES
        st.switch_page(pages["portfolio"])


def can_link_to_portfolio() -> bool:
    return (not is_private()) and "portfolio" in (st.session_state.get("_nav_pages") or {})


def headline(*, pnl: dict, cmp: dict, currency: str, bench: str) -> None:
    """Las 4 tarjetas de arriba de Performance, en la moneda elegida, y un solo aviso discreto de depósitos estimados.
    Miden desde tu primer depósito (no dependen del selector de período). El % y la XIRR no revelan montos: en modo
    privado solo se ocultan los importes."""
    private = is_private()
    mxn = currency == "MXN"
    ccy = "MXN" if mxn else "USD"
    hid = "•••"
    val = pnl["value_mxn"] if mxn else pnl["value"]
    net = pnl["net_mxn"] if mxn else pnl["net_usd"]
    pl = pnl["pnl_mxn"] if mxn else pnl["pnl_usd"]
    pc = pnl["pct_mxn"] if mxn else pnl["pct_usd"]
    xr = pnl["xirr_mxn"] if mxn else pnl["xirr_usd"]
    diff = cmp["diff"]
    d_val = None if not diff else (diff["value_mxn"] if mxn else diff["value"])
    d_pct = None if not diff else (diff["pct_mxn"] if mxn else diff["pct"])

    with st.container(key="kpi4"):
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            if private:
                sub = "posiciones + efectivo"
            elif mxn:
                sub = f"{money(pnl['value'])} al tipo de cambio de hoy ({pnl['fx_now']:.2f})" if pnl["fx_now"] else "sin tipo de cambio"
            else:
                sub = f"posiciones {money(pnl['positions_value'])} + efectivo {money(pnl['cash'])}"
            kpi_card("Valor actual", "—" if val is None else (hid if private else money(val, ccy)), sub)
        with k2:
            if pl is None:
                kpi_card("P&L total", "—", "sin medir: mira el aviso de abajo")
            else:
                kpi_card("P&L total", hid if private else money(pl, ccy, signed=True),
                         f"{_pct(pc)} sobre " + ("aportado neto" if private else f"{money(net, ccy)} aportados"),
                         accent=C_GREEN if pl >= 0 else C_RED)
        with k3:
            kpi_card("XIRR (anual)*" if pnl["short_period"] else "XIRR (anual)", _pct(xr["annual"]) if xr else "—",
                     f"del período {_pct(xr['period'])} · {pnl['days']} días" if xr else "sin medir",
                     accent=(C_GREEN if xr["annual"] >= 0 else C_RED) if xr else "")
        with k4:
            if d_val is None:
                kpi_card(f"Ventaja vs {bench}", "—", "sin gemelo: mira «Contra el índice»")
            else:
                kpi_card(f"Ventaja vs {bench}", hid if private else money(d_val, ccy, signed=True),
                         f"{d_pct * 100:+.2f} pts de P&L % frente al gemelo",
                         accent=C_GREEN if d_val >= 0 else C_RED)

    if mxn and pnl["pnl_mxn"] is not None and not private:
        st.caption(md_safe(f"P&L en pesos {money(pnl['pnl_mxn'], 'MXN', signed=True)} = por acciones "
                           f"{money(pnl['mxn_by_stocks'], 'MXN', signed=True)} + cambiaria "
                           f"{money(pnl['mxn_by_currency'], 'MXN', signed=True)} (el tipo de cambio de tus depósitos contra el de hoy)."))
    warns = [t for lvl, t in pnl["flags"] if lvl == "warn"]
    if warns:
        st.warning("\n\n".join(("• " + (P.mask_amounts(t) if private else t)) for t in warns))
    if pnl["estimated"]:
        c_txt, c_btn = st.columns([5, 2], vertical_alignment="center")
        c_txt.markdown(
            f"<div style='font-size:0.8rem;color:{C_MUTED};'>● {pnl['n_estimated']} depósito(s) <b>estimados</b>: "
            "tu log no cubre todas tus compras y las cifras de arriba dependen de esa estimación.</div>",
            unsafe_allow_html=True)
        if can_link_to_portfolio():
            if c_btn.button("Corregir →", type="tertiary", key="perf_fix_est"):
                _go_fix_estimates()


def render_broker_compare(pnl: dict) -> None:
    """Compara el valor calculado con el de tu cuenta del broker."""
    st.markdown("**Comparar con el valor de mi broker**")
    bv = st.number_input("Valor de tu cuenta hoy según el broker (USD, posiciones + efectivo):",
                         min_value=0.0, value=0.0, step=10.0, format="%.2f", key="broker_value")
    if bv <= 0:
        return
    cmpd = P.compare_broker(pnl["value"], pnl["positions_value"], bv)
    clr = C_GREEN if cmpd["within_prices"] else C_RED
    st.markdown(md_safe(f"App: **{money(pnl['value'], dec=2)}** (posiciones {money(pnl['positions_value'], dec=2)} + efectivo "
                        f"{money(pnl['cash'], dec=2)}) · Broker: **{money(bv, dec=2)}** · Diferencia: "
                        f"<b style='color:{clr};'>{money(cmpd['diff'], signed=True, dec=2)} ({_pct(cmpd['pct'])})</b>"),
                unsafe_allow_html=True)
    st.caption(f"Los precios se mueven durante el día: ±{cmpd['band']:.1%} en tus posiciones son "
               f"±{md_safe(money(cmpd['swing'], dec=2))}. "
               + ("La diferencia cabe dentro de ese margen." if cmpd["within_prices"] else
                  "La diferencia es MAYOR que ese margen: revisa las causas posibles."))
    with st.expander("Causas habituales de una diferencia"):
        st.markdown("- El precio con el que tu broker valúa (la app usa el último de Yahoo).\n"
                    "- Efectivo o movimientos pendientes de liquidar.\n"
                    "- El tipo de cambio de los .MX (la app usa el cierre de Yahoo, no el de tu broker).\n"
                    "- Dividendos no registrados.\n"
                    "- Comisiones del broker que no capturaste: no cambian el valor de las posiciones; con depósitos "
                    "REALES inflan el efectivo calculado, y con depósitos ESTIMADOS hacen que lo aportado salga de "
                    "menos (y el P&L de más).")


def render_contrib_panel(pnl: dict) -> None:
    """Subpestaña Portfolio → Aportaciones: depósitos y retiros (reales y estimados), corrección de los estimados y
    comparación con el broker."""
    section("APORTACIONES — DEPÓSITOS Y RETIROS")
    st.caption("El dinero que pusiste y sacaste. Performance mide tu P&L, tu XIRR y el gemelo en el índice con estos "
               "renglones. Los depósitos que faltan en tu log se estiman a partir de tus compras.")
    if not pnl["contribs"]:
        st.caption("No hay depósitos en el log ni compras que lo requieran.")
    else:
        cf = _contrib_frame(pnl)
        st.dataframe(
            cf.style.format({"USD": lambda v: money(v, dec=2), "MXN": lambda v: money(v, "MXN", dec=2),
                             "TC implícito": "{:.4f}"}, na_rep="—"),
            hide_index=True, width="stretch", column_config={"Fecha": st.column_config.DateColumn("Fecha")})
        st.caption(md_safe(f"Aportado neto: {money(pnl['net_usd'])} (depósitos {money(pnl['deposited_usd'])} − retiros "
                           f"{money(pnl['withdrawn_usd'])})"))
    if pnl["mxn_missing"]:
        st.warning(f"Faltan los pesos (MXN) de {len(pnl['mxn_missing'])} depósito(s)/retiro(s) reales. "
                   "No los relleno con el tipo de cambio de hoy. Captúralos en el Log de transacciones "
                   "(columna «Monto MXN»); mientras tanto el P&L y la XIRR en pesos quedan en «—».")
    est = [c for c in pnl["contribs"] if c["estimated"]]
    if est:
        st.markdown("**Depósitos estimados** — corrígelos con lo que realmente depositaste. "
                    "No se guardan en tu log hasta que lo pidas.")
        with st.expander("¿Cómo se estiman?"):
            st.markdown("La app recorre tus transacciones y, cuando una compra supera el efectivo disponible (contando "
                        "ventas y dividendos anteriores, y vendiendo primero en un mismo día), registra el faltante "
                        "como depósito de esa fecha con el tipo de cambio de ese día.")
        ed = st.data_editor(
            pd.DataFrame([{"Fecha": c["date"], "USD": round(c["usd"], 2),
                           "MXN": None if c["mxn"] is None else round(c["mxn"], 2)} for c in est]),
            column_config={"Fecha": st.column_config.DateColumn("Fecha"),
                           "USD": st.column_config.NumberColumn("USD", format="%.2f", min_value=0.0),
                           "MXN": st.column_config.NumberColumn("MXN", format="%.2f", min_value=0.0)},
            num_rows="dynamic", hide_index=True, width="stretch", key="est_dep_editor")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("✅ Usar mis correcciones", width="stretch", key="est_dep_apply"):
                rows = []
                for _, r in ed.dropna(subset=["Fecha", "USD"]).iterrows():
                    rows.append({"date": pd.to_datetime(r["Fecha"]).date(), "usd": float(r["USD"]),
                                 "mxn": None if pd.isna(r["MXN"]) else float(r["MXN"])})
                st.session_state["_est_dep"] = {"fp": _txns_fingerprint(st.session_state.get("transactions", [])),
                                                "rows": rows}
                st.rerun()
        with c2:
            if st.button("↺ Volver a la estimación", width="stretch", key="est_dep_reset"):
                st.session_state.pop("_est_dep", None)
                st.session_state.pop("est_dep_editor", None)
                st.rerun()
        with c3:
            with st.popover("💾 Guardar como reales", width="stretch"):
                st.warning("Se agregarán al log como depósitos (Ticker CASH) con la nota «estimado». "
                           "Podrás deshacerlo con ↩.")
                if st.button("Sí, guardar en el log", type="primary", key="est_dep_save"):
                    _save_estimates_as_real(pnl)
                    st.rerun()
    st.markdown("---")
    render_broker_compare(pnl)
    st.caption("Los pesos por posición y el Rebalanceo se calculan sin el efectivo.")
