"""Rebalanceo — simulador "¿qué pasa si…?": prueba operaciones antes de hacerlas."""

from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr.config import _today_dt
from pmgr.data import (
    fetch_history,
    fetch_live_prices,
    get_profiles,
)
from pmgr.insights import (
    apply_trades,
    concentration_stats,
    exposure_by,
    portfolio_risk,
    sector_label,
    weights_from_values,
)
from pmgr.theme import (
    C_BLUE,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    PLOTLY_LAYOUT,
    RGB_BLACK,
    RGB_TEXT,
    section,
    show_chart,
    empty_state,
)

_OPS = ["Comprar", "Vender"]


def _max_group(weights: dict, prof: dict) -> float:
    """Mayor peso en un mismo sector (sin contar lo no clasificado ni los fondos)."""
    if not prof:
        return float("nan")
    ex = exposure_by(weights, {t: sector_label(prof.get(t)) for t in weights})
    ex = ex[[k for k in ex.index if k != "Sin clasificar" and not str(k).startswith("Fondos/ETF")]]
    return float(ex.max()) if len(ex) else float("nan")


def _metrics(weights: dict, common: pd.DataFrame, bench_r, rf: float, prof: dict) -> dict:
    rk = portfolio_risk(weights, common, bench_r, rf)
    cs = concentration_stats(weights)
    return {"vol": rk["vol"] * 100, "beta": rk["beta"], "sharpe": rk["sharpe"], "var95": rk["var95"] * 100,
            "maxdd": rk["maxdd"] * 100, "corr": rk["avg_corr"], "n": cs["n"], "n_eff": cs["n_eff"],
            "top1": cs["top1"] * 100, "sector": _max_group(weights, prof) * 100, "series": rk["series"],
            "covered": rk["covered"], "excluded": rk["excluded"]}


def _row_html(label, b, a, fmt, better, hint="") -> str:
    """Fila Antes/Después. better: +1 si subir es bueno, −1 si bajar es bueno, 0 neutral."""
    f = lambda v: "—" if v is None or not np.isfinite(v) else fmt.format(v)
    if b is None or a is None or not (np.isfinite(b) and np.isfinite(a)):
        delta, clr = "", C_MUTED
    else:
        d = a - b
        delta = "=" if abs(d) <= 1e-9 else ("+" if d > 0 else "−") + fmt.format(abs(d))
        if abs(d) <= 1e-9 or better == 0:
            clr = C_MUTED
        else:
            clr = C_GREEN if (d > 0) == (better > 0) else C_RED
    td = f"padding:7px 10px;font-family:{FONT_MONO};font-size:0.8rem;"
    return (f"<tr style='border-bottom:1px solid rgba({RGB_TEXT},0.05);'>"
            f"<td style='{td}color:{C_TEXT2};' title='{hint}'>{label}</td>"
            f"<td style='{td}text-align:right;color:{C_MUTED};'>{f(b)}</td>"
            f"<td style='{td}text-align:right;color:{C_TEXT};font-weight:600;'>{f(a)}</td>"
            f"<td style='{td}text-align:right;color:{clr};font-weight:600;'>{delta}</td></tr>")


def render_whatif(hdf: pd.DataFrame, on_adopt=None) -> None:
    section("SIMULADOR — ¿QUÉ PASA SI…?")
    st.caption(
        "Escribe compras y ventas hipotéticas y mira cómo cambiarían tu riesgo, tu concentración y tus "
        "pesos **antes** de hacerlas. No modifica tu portafolio ni tu log. Las métricas usan los últimos "
        "12 meses con pesos constantes.")
    bench = st.session_state.get("benchmark", "SPY")
    rf = float(st.session_state.get("rf_rate", 0.04))
    held = hdf["Ticker"].astype(str).tolist()
    px_held = fetch_live_prices(tuple(sorted(held)))
    values = {str(r["Ticker"]): float(r["Shares"]) * float(px_held.get(r["Ticker"], {}).get("price", 0) or 0)
              for _, r in hdf.iterrows()}
    values = {t: v for t, v in values.items() if v > 0}
    if not values:
        st.error("No se pudieron obtener precios de tus posiciones. Intenta de nuevo en un momento.")
        return
    st.markdown(
        f"<div style='font-family:{FONT_MONO};font-size:0.74rem;color:{C_MUTED};margin-bottom:6px;'>"
        "Hoy: " + " · ".join(f"<span style='color:{C_TEXT2};'>{t}</span> ${v:,.0f}"
                             for t, v in sorted(values.items(), key=lambda kv: -kv[1])) + "</div>",
        unsafe_allow_html=True)

    base = pd.DataFrame({"Ticker": pd.Series(dtype=str), "Operación": pd.Series(dtype=str),
                         "Monto (USD)": pd.Series(dtype=float)})
    ed = st.data_editor(
        base, num_rows="dynamic", width="stretch", key="sim_trades",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small",
                                                  help="Uno que ya tengas o uno nuevo (p. ej. MSFT)"),
            "Operación": st.column_config.SelectboxColumn("Operación", options=_OPS, width="small"),
            "Monto (USD)": st.column_config.NumberColumn("Monto (USD)", min_value=0.0, step=50.0, format="$%.2f"),
        })

    trades, skipped = [], []
    new_t = set()
    for _, r in ed.iterrows():
        t = str(r.get("Ticker") or "").strip().upper()
        op, amt = r.get("Operación"), r.get("Monto (USD)")
        if not t or op not in _OPS or amt is None or pd.isna(amt) or float(amt) <= 0:
            continue
        trades.append((t, float(amt) if op == _OPS[0] else -float(amt)))
        if t not in values:
            new_t.add(t)
    if not trades:
        empty_state("Arma tu simulación", "Escribe al menos una operación (ticker, compra o venta y monto) y verás cómo cambian tu riesgo y tus pesos.", "🧪")
        return

    px_new = fetch_live_prices(tuple(sorted(new_t))) if new_t else {}
    bad = sorted(t for t in new_t if float(px_new.get(t, {}).get("price", 0) or 0) <= 0)
    if bad:
        st.warning(f"Sin precio para **{', '.join(bad)}** (revisa el ticker): se ignoró en la simulación.")
        trades = [(t, a) for t, a in trades if t not in bad]
        if not trades:
            return
    after, applied, notes = apply_trades(values, trades)
    for n in notes:
        st.caption("ℹ️ " + n)
    if not applied:
        st.info("Ninguna operación se pudo aplicar.")
        return

    w_b, w_a = weights_from_values(values), weights_from_values(after)
    union = sorted(set(w_b) | set(w_a))
    end = _today_dt()
    with st.spinner("Calculando riesgo antes y después…"):
        hist = fetch_history(union + [bench], (end - timedelta(days=365)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        prof = get_profiles(union)
    if hist.empty:
        st.error("No se pudo descargar el histórico para calcular el riesgo. Intenta de nuevo en un rato.")
        return
    ret = hist.pct_change().dropna(how="all")
    cols = [t for t in union if t in ret.columns]
    common = ret[cols].dropna(how="any")
    if len(common) < 60:
        common = ret[cols]               # algún activo es muy reciente: cada portafolio usa su historia disponible
        st.caption("⚠️ Algún activo tiene poco historial; las métricas de riesgo son menos confiables.")
    bench_r = ret[bench] if bench in ret.columns else None
    mb = _metrics(w_b, common, bench_r, rf, prof)
    ma = _metrics(w_a, common, bench_r, rf, prof)
    short = sorted(set(mb.get("excluded", [])) | set(ma.get("excluded", [])))
    if short:
        st.caption(f"⚠️ Sin historial suficiente (menos de 60 días) para el riesgo: **{', '.join(short)}**. "
                   "Se dejan fuera de esas métricas y el resto se re-escala.")
    miss = [t for t in union if t not in ret.columns]
    if miss:
        st.caption(f"⚠️ Sin histórico para **{', '.join(miss)}**: no cuenta en las métricas de riesgo.")

    net = sum(a for _, a in applied)
    tot_b, tot_a = sum(values.values()), sum(after.values())
    st.markdown(
        f"<div style='font-size:0.86rem;color:{C_TEXT2};margin:8px 0 4px;'>"
        f"{len(applied)} operación(es): "
        f"<b style='color:{C_GREEN};'>compras ${sum(a for _, a in applied if a > 0):,.2f}</b> · "
        f"<b style='color:{C_RED};'>ventas ${-sum(a for _, a in applied if a < 0):,.2f}</b> → "
        f"{'necesitas aportar' if net > 0 else 'liberas'} <b>${abs(net):,.2f}</b> "
        f"{'de dinero nuevo' if net > 0 else 'en efectivo'}.</div>", unsafe_allow_html=True)

    rows = "".join([
        _row_html("Valor del portafolio", tot_b, tot_a, "${:,.2f}", 0),
        _row_html("Posiciones", mb["n"], ma["n"], "{:.0f}", 0),
        _row_html("Volatilidad anual", mb["vol"], ma["vol"], "{:.1f}%", -1, "Menor = menos oscilaciones"),
        _row_html(f"Beta vs {bench}", mb["beta"], ma["beta"], "{:.2f}", 0, "Qué tanto amplifica los movimientos del índice"),
        _row_html("Sharpe (12 m)", mb["sharpe"], ma["sharpe"], "{:.2f}", 1, "Retorno por unidad de riesgo, histórico"),
        _row_html("Pérdida diaria en un mal día (VaR 95 %)", mb["var95"], ma["var95"], "{:.2f}%", -1),
        _row_html("Peor caída de los 12 meses", mb["maxdd"], ma["maxdd"], "{:.1f}%", 1),
        _row_html("Correlación media entre posiciones", mb["corr"], ma["corr"], "{:.2f}", -1),
        _row_html("Posiciones efectivas", mb["n_eff"], ma["n_eff"], "{:.1f}", 1, "Cuántas del mismo tamaño equivaldrían"),
        _row_html("Mayor posición", mb["top1"], ma["top1"], "{:.1f}%", -1),
        _row_html("Mayor sector", mb["sector"], ma["sector"], "{:.1f}%", -1),
    ])
    th = f"padding:6px 10px;font-size:0.65rem;color:{C_DIM};text-transform:uppercase;font-family:{FONT_MONO};"
    st.markdown(
        f"<table style='width:100%;border-collapse:collapse;'><thead><tr style='border-bottom:1px solid rgba({RGB_TEXT},0.1);'>"
        f"<th style='{th}text-align:left;'>Métrica</th><th style='{th}text-align:right;'>Antes</th>"
        f"<th style='{th}text-align:right;'>Después</th><th style='{th}text-align:right;'>Cambio</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True)
    st.caption("Verde = mejora, rojo = empeora, gris = neutral. Son cifras históricas con pesos constantes, "
               "no una predicción.")

    c1, c2 = st.columns(2)
    with c1:
        order = sorted(union, key=lambda t: w_a.get(t, 0))
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Antes", y=order, x=[w_b.get(t, 0) * 100 for t in order], orientation="h",
                             marker=dict(color=C_MUTED), hovertemplate="<b>%{y}</b> antes: %{x:.1f}%<extra></extra>"))
        fig.add_trace(go.Bar(name="Después", y=order, x=[w_a.get(t, 0) * 100 for t in order], orientation="h",
                             marker=dict(color=C_GOLD), hovertemplate="<b>%{y}</b> después: %{x:.1f}%<extra></extra>"))
        lay = dict(PLOTLY_LAYOUT)
        lay.update({"height": max(260, 30 * len(order) + 90), "barmode": "group", "hovermode": "closest",
                    "margin": dict(t=36, b=24, l=8, r=12),
                    "legend": dict(orientation="h", y=1.1, x=1, xanchor="right", bgcolor=f"rgba({RGB_BLACK},0)"),
                    "title": dict(text="Pesos antes y después", font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0)})
        fig.update_layout(**lay)
        fig.update_xaxes(ticksuffix="%")
        show_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    with c2:
        sb, sa = mb["series"], ma["series"]
        if len(sb) and len(sa):
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=sb.index, y=(sb / sb.iloc[0] - 1) * 100, name="Antes",
                                      line=dict(color=C_MUTED, width=2), hovertemplate="%{y:+.1f}%<extra>Antes</extra>"))
            fig2.add_trace(go.Scatter(x=sa.index, y=(sa / sa.iloc[0] - 1) * 100, name="Después",
                                      line=dict(color=C_GOLD, width=2.4), hovertemplate="%{y:+.1f}%<extra>Después</extra>"))
            lay2 = dict(PLOTLY_LAYOUT)
            lay2.update({"height": max(260, 30 * len(order) + 90),
                         "margin": dict(t=36, b=24, l=50, r=12),
                         "legend": dict(orientation="h", y=1.1, x=1, xanchor="right", bgcolor=f"rgba({RGB_BLACK},0)"),
                         "title": dict(text="Si hubieras tenido estos pesos los últimos 12 meses",
                                       font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0)})
            fig2.update_layout(**lay2)
            fig2.update_yaxes(ticksuffix="%")
            show_chart(fig2, width="stretch", config=PLOTLY_CONFIG)

    if on_adopt is not None:
        cb, _ = st.columns([1, 2])
        with cb:
            if st.button("💾 Usar los pesos de después como mis pesos objetivo", key="sim_adopt", width="stretch",
                         help="Los copia a 'Mis pesos objetivo' del rebalanceo"):
                st.session_state["target_weights"] = {t: w for t, w in w_a.items() if w > 0.001}
                on_adopt()
                st.session_state["_flash"] = "💾 Pesos simulados guardados como tus pesos objetivo."
                st.rerun()
