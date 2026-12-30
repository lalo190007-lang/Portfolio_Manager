"""Panel «TU DINERO» (Performance): aportado neto, valor, P&L y XIRR en USD y MXN, aportaciones (reales y
estimadas, corregibles), conciliación contra la fórmula anterior y comparación con tu broker.

Toda la aritmética vive en `pmgr/pnl.py`; aquí solo se dibuja y se guardan las correcciones del usuario."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from pmgr import pnl as P
from pmgr.config import _txns_fingerprint
from pmgr.engine import _push_undo
from pmgr.privacy import is_private
from pmgr.theme import C_GREEN, C_MUTED, C_RED, kpi_card, section


def _money(v: float | None, ccy: str, signed: bool = False) -> str:
    if v is None:
        return "—"
    sym = "MX$" if ccy == "MXN" else "$"
    return f"{sym}{v:+,.0f}" if signed else f"{sym}{v:,.0f}"


def _amt(v: float | None, ccy: str, signed: bool = False) -> str:
    """Monto en texto corrido (sin «$»: dos «$» en un mismo párrafo de markdown se interpretan como LaTeX)."""
    if v is None:
        return "—"
    return f"{v:+,.0f} {ccy}" if signed else f"{v:,.0f} {ccy}"


def _pct(v: float | None, signed: bool = True) -> str:
    return "—" if v is None else (f"{v:+.2%}" if signed else f"{v:.2%}")


def _xirr_row(label: str, x: dict | None) -> str:
    if not x:
        return f"| {label} | — | — |"
    return f"| {label} | {x['annual']:+.1%} | {x['period']:+.1%} |"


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


def render_money_panel(*, pnl: dict, legacy: dict, currency: str, dividends_label: str = "Dividendos cobrados") -> None:
    """Dibuja la sección. `currency` = "USD" | "MXN" (la moneda elegida en Performance para las tarjetas)."""
    private = is_private()
    mxn = currency == "MXN"
    ccy = "MXN" if mxn else "USD"
    section("TU DINERO")

    for lvl, txt in pnl["flags"]:
        (st.warning if lvl == "warn" else st.info)(P.mask_amounts(txt) if private else txt)

    # ── tarjetas (en la moneda elegida; el % y la XIRR no revelan montos)
    net = pnl["net_mxn"] if mxn else pnl["net_usd"]
    val = pnl["value_mxn"] if mxn else pnl["value"]
    pl = pnl["pnl_mxn"] if mxn else pnl["pnl_usd"]
    pc = pnl["pct_mxn"] if mxn else pnl["pct_usd"]
    xr = pnl["xirr_mxn"] if mxn else pnl["xirr_usd"]
    est_tag = " · estimado" if pnl["estimated"] else ""
    hid = "•••"
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi_card("Aportado neto", hid if private else _money(net, ccy),
                 hid if private else f"depósitos {pnl['deposited_usd']:,.0f} − retiros "
                                     f"{pnl['withdrawn_usd']:,.0f} USD{est_tag}")
    with k2:
        kpi_card("Valor actual", hid if private else _money(val, ccy),
                 hid if private else f"posiciones {pnl['positions_value']:,.0f} + efectivo "
                                     f"{pnl['cash']:,.0f} USD")
    with k3:
        why = (pnl["mxn_reason"] if mxn else pnl["reason"])
        kpi_card("P&L total", "—" if pl is None else (hid if private else _money(pl, ccy, True)),
                 (_pct(pc) + " sobre aportado neto" + est_tag) if pc is not None else "sin medir: " + (P.mask_amounts(why) if private else why)[:70] + "…",
                 accent=(C_GREEN if (pl or 0) >= 0 else C_RED) if pl is not None else "")
    with k4:
        kpi_card(dividends_label, hid if private else _money(pnl["dividends"], "USD"), "regístralos como Dividendo")
    with k5:
        label = "XIRR (anual)*" if pnl["short_period"] else "XIRR (anual)"
        kpi_card(label, _pct(xr["annual"]) if xr else "—",
                 (f"del periodo {_pct(xr['period'])} · {ccy}" if xr else "ponderado por dinero · " + ccy),
                 accent=(C_GREEN if xr["annual"] >= 0 else C_RED) if xr else "")

    if pnl["pnl_mxn"] is not None and not private:
        st.caption(f"**P&L en pesos {_amt(pnl['pnl_mxn'], 'MXN', True)}** = por acciones "
                   f"{_amt(pnl['mxn_by_stocks'], 'MXN', True)} (P&L USD × TC hoy {pnl['fx_now']:.4f}) + cambiaria "
                   f"{_amt(pnl['mxn_by_currency'], 'MXN', True)} (aportado USD × TC hoy − aportado en pesos).")
    st.markdown("| XIRR | Anualizada | Del periodo |\n|---|---|---|\n"
                + _xirr_row("USD", pnl["xirr_usd"]) + "\n" + _xirr_row("MXN", pnl["xirr_mxn"]))
    st.caption("**XIRR** = rendimiento de TU dinero: depósitos y retiros son los flujos y el valor actual (posiciones + "
               "efectivo) es el flujo final; tiene en cuenta cuándo y cuánto aportaste. **TWR** (abajo) mide la habilidad "
               "de inversión sin importar las aportaciones. Con menos de 1 año la anualizada exagera: mira la del periodo.")

    if private:
        st.caption("🕶 Modo privado: se ocultan los montos, las aportaciones y la conciliación.")
        return

    # ── aportaciones: reales y estimadas
    with st.expander(f"Aportaciones — depósitos y retiros ({len(pnl['contribs'])})", expanded=pnl["estimated"]):
        if not pnl["contribs"]:
            st.caption("No hay depósitos en el log ni compras que lo requieran.")
        else:
            cf = _contrib_frame(pnl)
            st.dataframe(cf, hide_index=True, width="stretch", column_config={
                "Fecha": st.column_config.DateColumn("Fecha"),
                "USD": st.column_config.NumberColumn("USD", format="$%.2f"),
                "MXN": st.column_config.NumberColumn("MXN", format="MX$%.2f"),
                "TC implícito": st.column_config.NumberColumn("TC implícito", format="%.4f"),
            })
        if pnl["mxn_missing"]:
            st.warning(f"**Faltan los pesos (MXN) de {len(pnl['mxn_missing'])} depósito(s)/retiro(s) reales.** "
                       "No los relleno con el tipo de cambio de hoy. Captúralos en Portfolio → Log de transacciones "
                       "(columna «Monto MXN»); mientras tanto el P&L y la XIRR en pesos quedan en «—».")
        est = [c for c in pnl["contribs"] if c["estimated"]]
        if est:
            st.markdown("**Depósitos ESTIMADOS** — la app recorrió tus transacciones y, cuando una compra superó el "
                        "efectivo disponible (contando ventas y dividendos anteriores, y vendiendo primero en un mismo "
                        "día), registró el faltante como depósito de esa fecha con el tipo de cambio de ese día. "
                        "Corrígelos con lo que realmente depositaste; **no se guardan en tu log hasta que lo pidas.**")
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
                               "Podrás deshacerlo con ↩ en Portfolio.")
                    if st.button("Sí, guardar en el log", type="primary", key="est_dep_save"):
                        _save_estimates_as_real(pnl)
                        st.rerun()

    # ── conciliación contra la fórmula anterior
    rc = P.reconcile(pnl, legacy)
    with st.expander("Conciliación: P&L anterior vs. P&L nuevo (USD)"):
        st.markdown("| Renglón | USD | Explicación |\n|---|---:|---|\n" + "\n".join(
            f"| {html.escape(n)} | {v:+,.2f} | {html.escape(t)} |" for n, v, t in rc["lines"])
            + f"\n| **P&L nuevo (aportaciones netas)** | **{rc['new_pnl']:+,.2f}** | valor − aportado neto |")
        if rc["unexplained"]:
            st.warning(f"Quedan {rc['other']:+,.2f} USD sin explicar: revisa el log (no se forzó a cuadrar).")
        st.markdown(f"**Porcentaje:** antes {_pct(rc['legacy_pct'])} sobre {rc['legacy_base']:,.2f} USD (costo abierto + "
                    f"costo de lo vendido) · ahora {_pct(rc['new_pct'])} sobre {rc['new_base']:,.2f} USD (aportado neto).")

    # ── comparar con el broker
    with st.expander("Comparar con el valor de mi broker"):
        bv = st.number_input("Valor de tu cuenta hoy según el broker (USD, posiciones + efectivo):",
                             min_value=0.0, value=0.0, step=10.0, format="%.2f", key="broker_value")
        if bv > 0:
            cmpd = P.compare_broker(pnl["value"], pnl["positions_value"], bv)
            clr = C_GREEN if cmpd["within_prices"] else C_RED
            st.markdown(f"App: **{pnl['value']:,.2f}** (posiciones {pnl['positions_value']:,.2f} + efectivo "
                        f"{pnl['cash']:,.2f}) · Broker: **{bv:,.2f}** · Diferencia: "
                        f"<b style='color:{clr};'>{cmpd['diff']:+,.2f} USD ({_pct(cmpd['pct'])})</b>",
                        unsafe_allow_html=True)
            st.caption(f"Los precios se mueven durante el día: ±{cmpd['band']:.1%} en tus posiciones son "
                       f"±{cmpd['swing']:,.2f} USD. "
                       + ("La diferencia cabe dentro de ese margen." if cmpd["within_prices"] else
                          "La diferencia es MAYOR que ese margen: revisa lo de abajo."))
            st.caption("Otras causas habituales: el precio que usa tu broker para valuar (la app usa el último de Yahoo); "
                       "efectivo o movimientos pendientes de liquidar; el tipo de cambio de los .MX (la app usa el cierre "
                       "de Yahoo, no el de tu broker); dividendos no registrados. Las comisiones del broker que no "
                       "capturaste no cambian el valor de las posiciones: con depósitos REALES inflan el efectivo calculado, "
                       "y con depósitos ESTIMADOS hacen que lo aportado salga de menos (y el P&L de más).")
    st.markdown(f"<span style='color:{C_MUTED};font-size:0.78rem;'>Los pesos por posición y el Rebalanceo siguen "
                f"calculándose sin el efectivo.</span>", unsafe_allow_html=True)
